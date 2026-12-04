"""Single-SKU daily lost-sales environment supporting v0, v1 perishable, and v2 promo_flag MDPs."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

import gymnasium as gym
import numpy as np

from .config import (
    EPISODE_DAYS,
    LEAD_TIME,
    MAX_ORDER,
    SCENARIO_DAYS,
    WARMUP_DAYS,
    EnvConfig,
)
from .dynamics import DemandModel, DepletionRule, GaussianPromoDemandModel, MixedLifoDepletion


MAX_QUANTITY = np.iinfo(np.int64).max // 2
MAX_DISCOUNT_MAGNITUDE = np.finfo(np.float32).max
ScenarioKey = tuple[int, int, int]
Observation = dict[str, np.ndarray | int]


@dataclass(frozen=True)
class Scenario:
    """A replay path indexed by (store, SKU, one-based scored start day)."""

    key: ScenarioKey
    demand: np.ndarray
    calendar: np.ndarray
    category: int
    daily_sales: float

    def __post_init__(self) -> None:
        demand = np.asarray(self.demand)
        if (
            demand.shape != (SCENARIO_DAYS,)
            or not np.issubdtype(demand.dtype, np.integer)
            or np.any(demand < 0)
            or np.any(demand > MAX_QUANTITY)
        ):
            raise ValueError("demand must contain 21 nonnegative integer quantities")
        calendar = np.asarray(self.calendar, dtype=np.float64)
        if calendar.shape != (SCENARIO_DAYS, 4) or not np.isfinite(calendar).all():
            raise ValueError("calendar must contain 21 rows of four finite features")
        if not np.isin(calendar[:, 0], np.arange(7)).all():
            raise ValueError("calendar weekday must be an integer from 0 to 6")
        if not np.isin(calendar[:, [1, 3]], [0, 1]).all():
            raise ValueError("calendar holiday and activity flags must be 0 or 1")
        if np.any(np.abs(calendar[:, 2]) > MAX_DISCOUNT_MAGNITUDE):
            raise ValueError("calendar discount must fit the observation space")
        if (
            isinstance(self.category, (bool, np.bool_))
            or not isinstance(self.category, (int, np.integer))
            or not 0 <= self.category <= MAX_QUANTITY
        ):
            raise ValueError("category must be a nonnegative integer in the observation space")
        if not (0 <= self.daily_sales <= MAX_QUANTITY - SCENARIO_DAYS * MAX_ORDER):
            raise ValueError("daily_sales must be nonnegative and fit the observation space")

        # The replay arrays are backed by immutable bytes, even if an input shared their dtype.
        demand = np.frombuffer(demand.astype(np.int64, copy=False).tobytes(), dtype=np.int64)
        calendar = np.frombuffer(
            calendar.astype(np.float32).tobytes(), dtype=np.float32,
        ).reshape(SCENARIO_DAYS, 4)
        object.__setattr__(self, "demand", demand)
        object.__setattr__(self, "calendar", calendar)


class ReplaySource(Protocol):
    def get(self, key: ScenarioKey) -> Scenario: ...

    def sample(self, rng: np.random.Generator) -> Scenario: ...


class InventoryEnv(gym.Env):
    """Configurable daily inventory MDP with deterministic v0 replay or stochastic perishable dynamics."""

    def __init__(
        self,
        scenarios: Iterable[Scenario] | ReplaySource,
        *,
        config: EnvConfig | str | None = None,
        demand_model: DemandModel | None = None,
        depletion_rule: DepletionRule | None = None,
        diagnostics: bool = False,
    ) -> None:
        super().__init__()
        if config is None:
            self.config = EnvConfig()
        elif isinstance(config, str):
            self.config = EnvConfig.from_preset(config)
        elif isinstance(config, EnvConfig):
            self.config = config
        else:
            raise TypeError("config must be None, a preset string, or an EnvConfig instance")

        self._demand_model: DemandModel = demand_model or GaussianPromoDemandModel()
        self._depletion_rule: DepletionRule = depletion_rule or MixedLifoDepletion()
        self._diagnostics = diagnostics

        if hasattr(scenarios, "sample") and hasattr(scenarios, "get"):
            self._source = scenarios
        else:
            self._source = None
            paths = tuple(scenarios)
            self._scenarios = {path.key: path for path in paths}
            if not self._scenarios or len(paths) != len(self._scenarios):
                raise ValueError("Provide at least one scenario with a unique scenario ID")
            self._keys = tuple(self._scenarios)

        cfg = self.config
        inv_high = cfg.capacity if cfg.capacity is not None else MAX_QUANTITY
        history_high = np.tile([MAX_QUANTITY, inv_high, 1], (cfg.warmup_days, 1))
        calendar_low = np.tile(
            np.array([0, 0, -MAX_DISCOUNT_MAGNITUDE, 0], dtype=np.float32), (cfg.lead_time + 1, 1),
        )
        calendar_high = np.tile(
            np.array([6, 1, MAX_DISCOUNT_MAGNITUDE, 1], dtype=np.float32), (cfg.lead_time + 1, 1),
        )
        self.action_space = gym.spaces.Discrete(cfg.num_actions)

        obs_spaces: dict[str, gym.Space] = {
            "inventory": gym.spaces.Box(0, inv_high, (1,), np.int64),
            "next_arrival": gym.spaces.Box(0, cfg.max_order, (1,), np.int64),
            "history": gym.spaces.Box(
                np.zeros_like(history_high), history_high, dtype=np.int64,
            ),
            "category": gym.spaces.Box(0, MAX_QUANTITY, (1,), np.int64),
            "days_remaining": gym.spaces.Box(0, cfg.episode_days, (1,), np.int64),
            "calendar": gym.spaces.Box(calendar_low, calendar_high, dtype=np.float32),
            "order_allowed": gym.spaces.Discrete(2),
        }
        if not cfg.is_v0_compat:
            n_cohorts = cfg.shelf_life if cfg.shelf_life is not None else 1
            aux_high = np.tile([inv_high, 1], (cfg.warmup_days, 1))
            obs_spaces["inventory_by_age"] = gym.spaces.Box(0, inv_high, (n_cohorts,), np.int64)
            obs_spaces["aux_history"] = gym.spaces.Box(
                np.zeros_like(aux_high), aux_high, dtype=np.int64,
            )
            obs_spaces["action_mask"] = gym.spaces.Box(0, 1, (cfg.num_actions,), np.int8)
        self.observation_space = gym.spaces.Dict(obs_spaces)

        self._scenario: Scenario | None = None
        self._day = cfg.scenario_days
        self._cohorts = np.zeros(cfg.shelf_life if cfg.shelf_life is not None else 1, dtype=np.int64)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[Observation, dict]:
        super().reset(seed=seed)
        cfg = self.config
        key = (options or {}).get("scenario_id")
        if self._source is not None:
            path = self._source.sample(self.np_random) if key is None else self._source.get(key)
        else:
            if key is None:
                key = self._keys[self.np_random.integers(len(self._keys))]
            path = self._scenarios[key]

        self._demand_model.reset(self.np_random, cfg.scenario_days, cfg)
        self._scenario = path
        self._day = 0
        self._history: deque[tuple[int, int, int]] = deque(maxlen=cfg.warmup_days)
        self._aux_history: deque[tuple[int, int]] = deque(maxlen=cfg.warmup_days)

        init_stock = int(np.floor(path.daily_sales + 0.5))
        if cfg.capacity is not None:
            init_stock = min(cfg.capacity, init_stock)
        n_cohorts = cfg.shelf_life if cfg.shelf_life is not None else 1
        self._cohorts = np.zeros(n_cohorts, dtype=np.int64)
        self._cohorts[0] = init_stock
        self._inventory = init_stock
        self._next_arrival = min(cfg.max_order, int(np.floor(path.daily_sales + 0.5)))

        target = int(np.floor(3 * path.daily_sales + 0.5))
        if cfg.capacity is not None:
            target = min(cfg.capacity, target)
        for _ in range(cfg.warmup_days):
            order = max(0, min(cfg.max_order, target - self._inventory - self._next_arrival))
            self._advance_day(order, promo_flag=0)
        return self._observation(), {"scenario_id": path.key}

    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict]:
        cfg = self.config
        if self._day >= cfg.scenario_days:
            raise gym.error.ResetNeeded("Reset the environment before taking another step")
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            raise ValueError(f"Action must be an integer in [0, {cfg.num_actions - 1}]")
        order, promo_flag = cfg.decode_action(int(action))
        if not self._can_order and order != 0:
            raise ValueError("Only zero-order actions are allowed during the final lead-time days")

        info = self._advance_day(order, promo_flag)
        reward = -float(info["total_cost"])
        terminated = self._day == cfg.scenario_days
        return self._observation(), reward, terminated, False, info if self._diagnostics else {}

    @property
    def _can_order(self) -> bool:
        return self._day < self.config.scenario_days - self.config.lead_time

    def _advance_day(self, order: int, promo_flag: int) -> dict[str, int | float]:
        assert self._scenario is not None
        cfg = self.config
        base_demand = int(self._scenario.demand[self._day])
        organic_demand = self._demand_model.sample_demand(
            self._day, base_demand, 0, self._scenario.category, cfg,
        )
        if promo_flag == 1:
            raw_promo = self._demand_model.sample_demand(
                self._day, base_demand, 1, self._scenario.category, cfg,
            )
            cal_row = self._scenario.calendar[self._day]
            already_promo = (float(cal_row[3]) == 1.0) or (float(cal_row[2]) < 0.92)
            if (
                self._day >= cfg.warmup_days
                and cfg.historical_promo_attenuation < 1.0
                and already_promo
            ):
                incremental = max(
                    0,
                    int(np.floor(cfg.historical_promo_attenuation * (raw_promo - organic_demand) + 0.5)),
                )
                demand = organic_demand + incremental
            else:
                demand = raw_promo
        else:
            demand = organic_demand

        if cfg.shelf_life is None:
            sold = min(self._inventory, demand)
            sold_fresh = 0
            sold_older = sold
            ending = self._inventory - sold
            spoiled = 0
            overflow = 0
            if cfg.capacity is not None and ending + self._next_arrival > cfg.capacity:
                overflow = (ending + self._next_arrival) - cfg.capacity
                next_inv = cfg.capacity
            else:
                next_inv = ending + self._next_arrival
            self._cohorts[0] = next_inv
        else:
            if hasattr(self._depletion_rule, "deplete_with_cohorts"):
                remaining_cohorts, sold, sold_fresh, sold_older = self._depletion_rule.deplete_with_cohorts(
                    self._cohorts, demand, promo_flag, cfg,
                )
            else:
                remaining_cohorts, sold = self._depletion_rule.deplete(
                    self._cohorts, demand, promo_flag, cfg,
                )
                sold_fresh = 0
                sold_older = sold
            next_cohorts, spoiled, overflow = self._depletion_rule.roll_day(
                remaining_cohorts, self._next_arrival, cfg.capacity,
            )
            ending = int(remaining_cohorts.sum()) - spoiled
            self._cohorts = next_cohorts
            next_inv = int(next_cohorts.sum())

        # Proportional intraday stockout allocation between organic and promo-induced shoppers.
        if not cfg.is_v0_compat and promo_flag == 1 and demand > 0 and sold < demand:
            organic_sold = min(sold, int(np.floor(sold * (organic_demand / demand) + 0.5)))
        else:
            organic_sold = min(sold, organic_demand)
        lost_sales = max(0, organic_demand - organic_sold)
        self._history.append((sold, ending, int(lost_sales > 0)))
        self._aux_history.append((spoiled, promo_flag))

        # Yesterday's order arrives the next morning; today's moves into its slot.
        self._inventory = next_inv
        self._next_arrival = order
        self._day += 1

        if cfg.is_v0_compat:
            holding = ending
            shortage = 9 * lost_sales
            total_cost: int | float = holding + shortage
            spoilage = order_cost = promo_cost = overflow_cost = 0
        else:
            holding = cfg.holding_cost * ending
            shortage = cfg.shortage_cost * lost_sales
            spoilage = cfg.spoilage_cost * spoiled
            order_cost = cfg.fixed_order_cost if order > 0 else 0.0
            if promo_flag == 1:
                if cfg.shelf_life is not None:
                    promo_units = float(sold_older) + cfg.promo_fresh_cost_share * float(sold_fresh)
                else:
                    promo_units = float(sold)
                promo_cost = cfg.promo_fixed_cost + cfg.promo_unit_cost * promo_units
            else:
                promo_cost = 0.0
            overflow_cost = cfg.overflow_cost * overflow
            total_cost = holding + shortage + spoilage + order_cost + promo_cost + overflow_cost

        return {
            "order": order,
            "promo_flag": promo_flag,
            "organic_demand": organic_demand,
            "realized_demand": demand,
            "sold": sold,
            "sold_fresh": sold_fresh,
            "sold_older": sold_older,
            "lost_sales": lost_sales,
            "ending_inventory": ending,
            "spoiled": spoiled,
            "overflow": overflow,
            "holding_cost": holding,
            "shortage_cost": shortage,
            "spoilage_cost": spoilage,
            "order_cost": order_cost,
            "promo_cost": promo_cost,
            "overflow_cost": overflow_cost,
            "total_cost": total_cost,
        }

    def _observation(self) -> Observation:
        assert self._scenario is not None
        cfg = self.config
        upcoming = self._scenario.calendar[self._day : self._day + cfg.lead_time + 1]
        calendar = np.zeros((cfg.lead_time + 1, 4), dtype=np.float32)
        calendar[: len(upcoming)] = upcoming
        obs: Observation = {
            "inventory": np.array([self._inventory], dtype=np.int64),
            "next_arrival": np.array([self._next_arrival], dtype=np.int64),
            "history": np.array(self._history, dtype=np.int64),
            "category": np.array([self._scenario.category], dtype=np.int64),
            "days_remaining": np.array([cfg.scenario_days - self._day], dtype=np.int64),
            "calendar": calendar,
            "order_allowed": int(self._can_order),
        }
        if not cfg.is_v0_compat:
            obs["inventory_by_age"] = self._cohorts.copy()
            obs["aux_history"] = np.array(self._aux_history, dtype=np.int64)
            obs["action_mask"] = cfg.valid_action_mask(self._can_order)
        return obs
