"""Baseline registry, feature extraction, and supervised GBDT newsvendor baselines."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import ceil, floor
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .baselines import CappedBaseStock, FixedOrder, PerishableCappedBaseStock
from .config import MAX_ORDER, EnvConfig
from .env import InventoryEnv, ReplaySource, Scenario


BASELINE_REGISTRY: dict[str, type] = {}

_GBDT_KWARG_NAMES = frozenset({
    "learning_rate",
    "max_iter",
    "max_leaf_nodes",
    "max_depth",
    "min_samples_leaf",
    "l2_regularization",
    "max_bins",
    "early_stopping",
    "validation_fraction",
    "n_iter_no_change",
    "tol",
})


def register_baseline(name: str):
    """Class decorator registering a baseline policy under a canonical string name."""
    if not isinstance(name, str) or not name:
        raise ValueError("baseline name must be a non-empty string")

    def decorator(cls: type) -> type:
        if name in BASELINE_REGISTRY and BASELINE_REGISTRY[name] is not cls:
            raise ValueError(f"Baseline {name!r} is already registered to {BASELINE_REGISTRY[name]!r}")
        BASELINE_REGISTRY[name] = cls
        return cls

    return decorator


def build_baseline(name: str, **kwargs: Any):
    """Instantiate a registered baseline policy by name."""
    if name not in BASELINE_REGISTRY:
        raise ValueError(
            f"Unknown baseline {name!r}; expected one of {tuple(BASELINE_REGISTRY)}"
        )
    return BASELINE_REGISTRY[name](**kwargs)


register_baseline("fixed_order")(FixedOrder)
register_baseline("cbs")(CappedBaseStock)
register_baseline("perishable_cbs")(PerishableCappedBaseStock)


def extract_ml_features(observation: dict) -> np.ndarray:
    """Extract causal demand features strictly from public observation fields."""
    history = np.asarray(observation["history"], dtype=np.float64)
    if history.ndim != 2 or history.shape[0] == 0 or history.shape[1] < 3:
        raise ValueError("observation['history'] must be a non-empty (W, 3) array")

    sales = history[:, 0]
    stockouts = history[:, 2]
    in_stock = stockouts == 0
    hist_mean = float(sales.mean())
    non_stockout_mean = float(sales[in_stock].mean()) if in_stock.any() else hist_mean
    hist_std = float(sales.std())
    last_3_mean = float(sales[-3:].mean())
    last_1 = float(sales[-1])
    stockout_rate = float(stockouts.mean())

    calendar = np.asarray(observation["calendar"], dtype=np.float64)
    cal_feats: list[float] = []
    for offset in range(3):
        if calendar.ndim == 2 and offset < calendar.shape[0] and calendar.shape[1] >= 4:
            row = calendar[offset, :4]
            cal_feats.extend((float(row[0]), float(row[1]), float(row[2]), float(row[3])))
        else:
            cal_feats.extend((0.0, 0.0, 0.0, 0.0))

    days_remaining = float(np.asarray(observation["days_remaining"]).reshape(-1)[0])
    category = float(np.asarray(observation.get("category", 0)).reshape(-1)[0])

    return np.array(
        [
            non_stockout_mean,
            hist_mean,
            hist_std,
            last_3_mean,
            last_1,
            stockout_rate,
            *cal_feats,
            days_remaining,
            category,
        ],
        dtype=np.float64,
    )


def _critical_ratio(config: EnvConfig) -> float:
    denom = float(config.shortage_cost) + float(config.holding_cost)
    if denom <= 0.0:
        return 0.5
    return float(np.clip(config.shortage_cost / denom, 1e-4, 1.0 - 1e-4))


@register_baseline("ml_gbdt_newsvendor")
@dataclass(frozen=True)
class GBDTNewsvendorPolicy:
    """Predict-then-optimize quantile GBDT newsvendor baseline."""

    config: EnvConfig
    q_model: HistGradientBoostingRegressor
    d1_model: HistGradientBoostingRegressor

    def __post_init__(self) -> None:
        if isinstance(self.config, str):
            object.__setattr__(self, "config", EnvConfig.from_preset(self.config))

    @classmethod
    def fit_from_source(
        cls,
        source: Iterable[Scenario] | ReplaySource,
        config: EnvConfig,
        *,
        max_samples: int = 15000,
        seed: int = 42,
        **kwargs: Any,
    ) -> "GBDTNewsvendorPolicy":
        """Fit 3-day quantile and 1-day median GBDT demand models via warmup rollouts."""
        if max_samples < 1:
            raise ValueError("max_samples must be >= 1")
        if isinstance(config, str):
            config = EnvConfig.from_preset(config)

        replay_source: Iterable[Scenario] | ReplaySource
        if hasattr(source, "sample") and hasattr(source, "get"):
            replay_source = source
        else:
            replay_source = tuple(source)

        steps_per_ep = max(1, config.episode_days - config.lead_time)
        n_scenarios = max(1, ceil(max_samples / steps_per_ep))
        rng = np.random.default_rng(seed)

        env = InventoryEnv(replay_source, config=config, diagnostics=False)
        warmup_policy = CappedBaseStock(order_cap=min(MAX_ORDER, config.max_order))

        x_q_rows: list[np.ndarray] = []
        y_q_rows: list[float] = []
        x_d1_rows: list[np.ndarray] = []
        y_d1_rows: list[float] = []

        for _ in range(n_scenarios):
            ep_seed = int(rng.integers(0, 2**31 - 1))
            obs, _ = env.reset(seed=ep_seed)
            scenario = env._scenario
            assert scenario is not None
            while True:
                day = env._day
                rem = config.scenario_days - day
                feats = extract_ml_features(obs)

                x_d1_rows.append(feats)
                y_d1_rows.append(float(scenario.demand[day]))

                if obs["order_allowed"]:
                    horizon = min(3, rem)
                    x_q_rows.append(feats)
                    y_q_rows.append(float(scenario.demand[day : day + horizon].sum()))

                obs, _, terminated, truncated, _ = env.step(warmup_policy(obs))
                if terminated or truncated:
                    break

        x_q = np.asarray(x_q_rows[:max_samples], dtype=np.float64)
        y_q = np.asarray(y_q_rows[:max_samples], dtype=np.float64)
        x_d1 = np.asarray(x_d1_rows[:max_samples], dtype=np.float64)
        y_d1 = np.asarray(y_d1_rows[:max_samples], dtype=np.float64)

        gbdt_kwargs: dict[str, Any] = {
            "max_iter": 150,
            "max_depth": 6,
            "random_state": seed,
        }
        policy_kwargs: dict[str, Any] = {}
        for key, val in kwargs.items():
            if key in _GBDT_KWARG_NAMES:
                gbdt_kwargs[key] = val
            else:
                policy_kwargs[key] = val

        q_model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=_critical_ratio(config),
            **gbdt_kwargs,
        ).fit(x_q, y_q)

        d1_model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.5,
            **gbdt_kwargs,
        ).fit(x_d1, y_d1)

        return cls(config=config, q_model=q_model, d1_model=d1_model, **policy_kwargs)

    def _predict_demands(self, observation: dict) -> tuple[float, float]:
        feats = extract_ml_features(observation).reshape(1, -1)
        q_pred = max(0.0, float(self.q_model.predict(feats)[0]))
        d1_pred = max(0.0, float(self.d1_model.predict(feats)[0]))
        return q_pred, d1_pred

    def _useful_order(
        self,
        effective_inventory: float,
        arrival: int,
        remaining: int,
        d1_pred: float,
        *,
        d_today: float | None = None,
    ) -> int:
        today_demand = d1_pred if d_today is None else d_today
        stock_at_arrival = max(0.0, max(0.0, effective_inventory - today_demand) + arrival - d1_pred)
        return max(0, ceil((remaining - self.config.lead_time) * d1_pred - stock_at_arrival))

    def __call__(self, observation: dict) -> int:
        if not observation["order_allowed"]:
            return self.config.encode_action(0, 0)

        q_pred, d1_pred = self._predict_demands(observation)
        inventory = int(np.asarray(observation["inventory"]).item())
        arrival = int(np.asarray(observation["next_arrival"]).item())
        remaining = int(np.asarray(observation["days_remaining"]).item())

        order = int(np.clip(round(q_pred - inventory - arrival), 0, self.config.max_order))
        useful = self._useful_order(float(inventory), arrival, remaining, d1_pred)
        order = min(order, useful)
        return self.config.encode_action(order, 0)


@register_baseline("ml_gbdt_shelf_aware")
@dataclass(frozen=True)
class GBDTShelfAwarePolicy(GBDTNewsvendorPolicy):
    """Shelf-aware GBDT baseline handling fixed order cost, capacity, spoilage, and promo_flag."""

    @classmethod
    def from_newsvendor(cls, policy: GBDTNewsvendorPolicy) -> "GBDTShelfAwarePolicy":
        """Construct a shelf-aware policy reusing fitted GBDT models from GBDTNewsvendorPolicy."""
        return cls(config=policy.config, q_model=policy.q_model, d1_model=policy.d1_model)

    def _should_promote(self, observation: dict, d1_pred: float) -> int:
        if not self.config.promo_enabled:
            return 0
        action_mask = observation.get("action_mask")
        if action_mask is not None and len(action_mask) <= self.config.max_order + 1:
            return 0
        cohorts = observation.get("inventory_by_age")
        if cohorts is None or len(cohorts) == 0:
            return 0
        if self.config.shelf_life is None and len(cohorts) < 2:
            return 0
        expiring = float(cohorts[-1])
        threshold = max(1.0, (1.0 - self.config.lifo_share) * d1_pred)
        return 1 if expiring > threshold else 0

    def __call__(self, observation: dict) -> int:
        q_pred, d1_pred = self._predict_demands(observation)
        promo_flag = self._should_promote(observation, d1_pred)

        if not observation["order_allowed"]:
            return self.config.encode_action(0, promo_flag)

        inventory = int(np.asarray(observation["inventory"]).item())
        arrival = int(np.asarray(observation["next_arrival"]).item())
        remaining = int(np.asarray(observation["days_remaining"]).item())
        category = int(np.asarray(observation.get("category", 0)).item())

        d_today = d1_pred * (self.config.category_lift(category) if promo_flag == 1 else 1.0)

        cohorts = observation.get("inventory_by_age")
        effective_inventory = float(inventory)
        if cohorts is not None and len(cohorts) >= 2:
            expiring = float(cohorts[-1])
            fresher = float(np.sum(cohorts[:-1]))
            share = self.config.promo_lifo_share if promo_flag == 1 else self.config.lifo_share
            expected_expiring_sold = min(
                expiring,
                (1.0 - share) * d_today + max(0.0, share * d_today - fresher),
            )
            expected_spoilage = max(0.0, expiring - expected_expiring_sold)
            effective_inventory = max(0.0, float(inventory) - expected_spoilage)

        order = int(np.clip(round(q_pred - effective_inventory - arrival), 0, self.config.max_order))
        useful = self._useful_order(
            effective_inventory,
            arrival,
            remaining,
            d1_pred,
            d_today=d_today,
        )
        order = min(order, useful)

        if self.config.capacity is not None:
            stock_at_arrival = max(0.0, max(0.0, effective_inventory - d_today) + arrival - d1_pred)
            max_fit = max(0, int(floor(self.config.capacity - stock_at_arrival)))
            order = min(order, max_fit)

        if self.config.fixed_order_cost > 0.0 and order > 0:
            critical_ratio = _critical_ratio(self.config)
            expected_3d = min(3, remaining) * d1_pred
            inv_position = effective_inventory + arrival
            deficit = max(0.0, expected_3d - inv_position)
            core_units = min(float(order), deficit)
            buffer_units = max(0.0, float(order) - core_units)
            tail_prob = 0.5 * (0.5 + max(0.0, 1.0 - critical_ratio))
            marginal_savings = (0.75 * core_units + tail_prob * buffer_units) * self.config.shortage_cost
            if (order < 3 and inventory > d1_pred) or marginal_savings < self.config.fixed_order_cost:
                order = 0

        return self.config.encode_action(order, promo_flag)
