"""Single-SKU, daily lost-sales environment with deterministic scenario replay."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

import gymnasium as gym
import numpy as np


WARMUP_DAYS = 7
EPISODE_DAYS = 14
LEAD_TIME = 2
MAX_ORDER = 40
SCENARIO_DAYS = WARMUP_DAYS + EPISODE_DAYS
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
    """Twelve decisions and two final no-order steps, with an optional evaluator ledger."""

    def __init__(
        self, scenarios: Iterable[Scenario] | ReplaySource, *, diagnostics: bool = False,
    ) -> None:
        super().__init__()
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

        history_high = np.tile([MAX_QUANTITY, MAX_QUANTITY, 1], (WARMUP_DAYS, 1))
        calendar_low = np.tile(
            np.array([0, 0, -MAX_DISCOUNT_MAGNITUDE, 0], dtype=np.float32), (3, 1),
        )
        calendar_high = np.tile(
            np.array([6, 1, MAX_DISCOUNT_MAGNITUDE, 1], dtype=np.float32), (3, 1),
        )
        self.action_space = gym.spaces.Discrete(MAX_ORDER + 1)
        self.observation_space = gym.spaces.Dict({
            "inventory": gym.spaces.Box(0, MAX_QUANTITY, (1,), np.int64),
            "next_arrival": gym.spaces.Box(0, MAX_ORDER, (1,), np.int64),
            "history": gym.spaces.Box(
                np.zeros_like(history_high), history_high, dtype=np.int64,
            ),
            "category": gym.spaces.Box(0, MAX_QUANTITY, (1,), np.int64),
            "days_remaining": gym.spaces.Box(0, EPISODE_DAYS, (1,), np.int64),
            "calendar": gym.spaces.Box(calendar_low, calendar_high, dtype=np.float32),
            "order_allowed": gym.spaces.Discrete(2),
        })
        self._scenario: Scenario | None = None
        self._day = SCENARIO_DAYS

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[Observation, dict]:
        super().reset(seed=seed)
        key = (options or {}).get("scenario_id")
        if self._source is not None:
            path = self._source.sample(self.np_random) if key is None else self._source.get(key)
        else:
            if key is None:
                key = self._keys[self.np_random.integers(len(self._keys))]
            path = self._scenarios[key]

        self._scenario = path
        self._day = 0
        self._history: deque[tuple[int, int, int]] = deque(maxlen=WARMUP_DAYS)
        self._inventory = int(np.floor(path.daily_sales + 0.5))
        self._next_arrival = min(MAX_ORDER, self._inventory)
        target = int(np.floor(3 * path.daily_sales + 0.5))
        for _ in range(WARMUP_DAYS):
            order = max(0, min(MAX_ORDER, target - self._inventory - self._next_arrival))
            self._advance_day(order)
        return self._observation(), {"scenario_id": path.key}

    def step(self, action: int) -> tuple[Observation, float, bool, bool, dict]:
        if self._day >= SCENARIO_DAYS:
            raise gym.error.ResetNeeded("Reset the environment before taking another step")
        if isinstance(action, (bool, np.bool_)) or not self.action_space.contains(action):
            raise ValueError(f"Order must be an integer in [0, {MAX_ORDER}]")
        if not self._can_order and action != 0:
            raise ValueError("Only action 0 is allowed during the final two days")

        info = self._advance_day(int(action))
        reward = -float(info["holding_cost"] + info["shortage_cost"])
        terminated = self._day == SCENARIO_DAYS
        return self._observation(), reward, terminated, False, info if self._diagnostics else {}

    @property
    def _can_order(self) -> bool:
        return self._day < SCENARIO_DAYS - LEAD_TIME

    def _advance_day(self, order: int) -> dict[str, int]:
        assert self._scenario is not None
        demand = int(self._scenario.demand[self._day])
        sold = min(self._inventory, demand)
        ending = self._inventory - sold
        lost_sales = demand - sold
        self._history.append((sold, ending, int(lost_sales > 0)))

        # Yesterday's order arrives the next morning; today's moves into its slot.
        self._inventory = ending + self._next_arrival
        self._next_arrival = order
        self._day += 1
        return {
            "order": order,
            "sold": sold,
            "lost_sales": lost_sales,
            "ending_inventory": ending,
            "holding_cost": ending,
            "shortage_cost": 9 * lost_sales,
        }

    def _observation(self) -> Observation:
        assert self._scenario is not None
        upcoming = self._scenario.calendar[self._day:self._day + LEAD_TIME + 1]
        calendar = np.zeros((LEAD_TIME + 1, 4), dtype=np.float32)
        calendar[:len(upcoming)] = upcoming
        return {
            "inventory": np.array([self._inventory], dtype=np.int64),
            "next_arrival": np.array([self._next_arrival], dtype=np.int64),
            "history": np.array(self._history, dtype=np.int64),
            "category": np.array([self._scenario.category], dtype=np.int64),
            "days_remaining": np.array([SCENARIO_DAYS - self._day], dtype=np.int64),
            "calendar": calendar,
            "order_allowed": int(self._can_order),
        }
