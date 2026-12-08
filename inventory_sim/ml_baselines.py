"""Baseline registry, feature extraction, and supervised GBDT newsvendor baselines."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import ceil, floor
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .baselines import CappedBaseStock, FixedOrder, PerishableCappedBaseStock, evaluate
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


def _collect_gbdt_training_rows(
    replay_source: Iterable[Scenario] | ReplaySource,
    config: EnvConfig,
    *,
    max_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    steps_per_ep = max(1, config.episode_days - config.lead_time)
    n_scenarios = max(1, ceil(max_samples / steps_per_ep))
    rng = np.random.default_rng(seed)

    env = InventoryEnv(replay_source, config=config, diagnostics=False)
    warmup_policy = CappedBaseStock(order_cap=min(MAX_ORDER, config.max_order))

    x_q_rows: list[np.ndarray] = []
    y_q_rows: list[float] = []
    x_d1_rows: list[np.ndarray] = []
    y_d1_rows: list[float] = []

    try:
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
    finally:
        env.close()

    return (
        np.asarray(x_q_rows[:max_samples], dtype=np.float64),
        np.asarray(y_q_rows[:max_samples], dtype=np.float64),
        np.asarray(x_d1_rows[:max_samples], dtype=np.float64),
        np.asarray(y_d1_rows[:max_samples], dtype=np.float64),
    )


def _sample_tune_keys(replay_source: Iterable[Scenario] | ReplaySource, tune_cases: int, seed: int) -> list:
    if hasattr(replay_source, "keys"):
        all_keys = list(replay_source.keys())
    else:
        all_keys = [s.key for s in replay_source]
    if tune_cases <= 0 or tune_cases >= len(all_keys):
        return all_keys
    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(len(all_keys), size=tune_cases, replace=False))
    return [all_keys[i] for i in selected]


@register_baseline("ml_gbdt_newsvendor")
@dataclass(frozen=True)
class GBDTNewsvendorPolicy:
    """Predict-then-optimize naive textbook quantile (s/(s+h)) GBDT baseline."""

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
        quantile: float | None = None,
        **kwargs: Any,
    ) -> "GBDTNewsvendorPolicy":
        """Fit 3-day quantile and 1-day median GBDT demand models via warmup rollouts."""
        if max_samples < 1:
            raise ValueError("max_samples must be >= 1")
        if isinstance(config, str):
            config = EnvConfig.from_preset(config)

        replay_source: Iterable[Scenario] | ReplaySource = (
            source if (hasattr(source, "sample") and hasattr(source, "get")) else tuple(source)
        )
        x_q, y_q, x_d1, y_d1 = _collect_gbdt_training_rows(
            replay_source, config, max_samples=max_samples, seed=seed,
        )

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

        tau = _critical_ratio(config) if quantile is None else float(quantile)
        q_model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=tau,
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


@register_baseline("ml_gbdt_tuned")
@dataclass(frozen=True)
class GBDTTunedNewsvendorPolicy(GBDTNewsvendorPolicy):
    """Train-calibrated quantile + batching GBDT baseline (no private env transition formulas)."""

    quantile_tau: float = 0.50
    min_batch: int = 1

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
        if self.config.fixed_order_cost > 0.0 and 0 < order < self.min_batch:
            order = 0
        return self.config.encode_action(order, 0)


@register_baseline("ml_gbdt_shelf_aware")
@dataclass(frozen=True)
class GBDTShelfAwarePolicy(GBDTNewsvendorPolicy):
    """Black-box shelf-aware GBDT baseline using train-tuned thresholds (no private env peeking)."""

    quantile_tau: float = 0.50
    promo_expiring_threshold: int = 4
    min_batch: int = 3
    assumed_fifo_share: float = 0.25
    assumed_promo_fifo_share: float = 0.90
    assumed_promo_lift: float = 1.35

    @classmethod
    def from_newsvendor(
        cls,
        policy: GBDTNewsvendorPolicy,
        *,
        quantile_tau: float | None = None,
        promo_expiring_threshold: int = 4,
        min_batch: int = 3,
    ) -> "GBDTShelfAwarePolicy":
        """Construct a shelf-aware policy reusing fitted GBDT models from GBDTNewsvendorPolicy."""
        tau = _critical_ratio(policy.config) if quantile_tau is None else float(quantile_tau)
        return cls(
            config=policy.config,
            q_model=policy.q_model,
            d1_model=policy.d1_model,
            quantile_tau=tau,
            promo_expiring_threshold=promo_expiring_threshold,
            min_batch=min_batch,
        )

    @classmethod
    def fit_tuned(
        cls,
        source: Iterable[Scenario] | ReplaySource,
        config: EnvConfig,
        *,
        max_samples: int = 15000,
        tune_cases: int = 64,
        seed: int = 42,
        tau_grid: tuple[float, ...] = (0.35, 0.50, 0.65, 0.80, 0.90),
        min_batch_grid: tuple[int, ...] = (1, 3, 5),
        **kwargs: Any,
    ) -> tuple[GBDTTunedNewsvendorPolicy, "GBDTShelfAwarePolicy"]:
        """Fit and select (tau, promo_threshold, min_batch) strictly on in-split training cases."""
        if max_samples < 1:
            raise ValueError("max_samples must be >= 1")
        if isinstance(config, str):
            config = EnvConfig.from_preset(config)

        replay_source: Iterable[Scenario] | ReplaySource = (
            source if (hasattr(source, "sample") and hasattr(source, "get")) else tuple(source)
        )
        x_q, y_q, x_d1, y_d1 = _collect_gbdt_training_rows(
            replay_source, config, max_samples=max_samples, seed=seed,
        )

        gbdt_kwargs: dict[str, Any] = {
            "max_iter": 150,
            "max_depth": 6,
            "random_state": seed,
        }
        for key, val in kwargs.items():
            if key in _GBDT_KWARG_NAMES:
                gbdt_kwargs[key] = val

        d1_model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.5,
            **gbdt_kwargs,
        ).fit(x_d1, y_d1)

        q_models = {
            float(tau): HistGradientBoostingRegressor(
                loss="quantile",
                quantile=float(tau),
                **gbdt_kwargs,
            ).fit(x_q, y_q)
            for tau in tau_grid
        }

        mb_grid = min_batch_grid if config.fixed_order_cost > 0.0 else (1,)
        pt_grid = (3, 5, 8) if config.promo_enabled else (0,)
        tune_keys = _sample_tune_keys(replay_source, tune_cases, seed + 991)

        nv_candidates: dict[str, GBDTTunedNewsvendorPolicy] = {}
        sa_candidates: dict[str, GBDTShelfAwarePolicy] = {}
        for tau, q_model in q_models.items():
            for mb in mb_grid:
                nv_name = f"nv_{tau:.2f}_{mb}"
                nv_candidates[nv_name] = GBDTTunedNewsvendorPolicy(
                    config=config,
                    q_model=q_model,
                    d1_model=d1_model,
                    quantile_tau=tau,
                    min_batch=mb,
                )
                for pt in pt_grid:
                    sa_name = f"sa_{tau:.2f}_{pt}_{mb}"
                    sa_candidates[sa_name] = cls(
                        config=config,
                        q_model=q_model,
                        d1_model=d1_model,
                        quantile_tau=tau,
                        promo_expiring_threshold=pt,
                        min_batch=mb,
                    )

        env = InventoryEnv(replay_source, config=config, diagnostics=True)
        try:
            all_candidates = {**nv_candidates, **sa_candidates}
            report = evaluate(env, tune_keys, all_candidates, eval_seed=seed + 17)
        finally:
            env.close()

        best_nv_name = min(nv_candidates, key=lambda name: report[name]["mean_cost"])
        best_sa_name = min(sa_candidates, key=lambda name: report[name]["mean_cost"])
        return nv_candidates[best_nv_name], sa_candidates[best_sa_name]

    def _should_promote(self, observation: dict) -> int:
        if not self.config.promo_enabled or self.promo_expiring_threshold <= 0:
            return 0
        action_mask = observation.get("action_mask")
        if action_mask is not None and len(action_mask) <= self.config.max_order + 1:
            return 0
        cohorts = observation.get("inventory_by_age")
        if cohorts is None or len(cohorts) < 2:
            return 0
        return 1 if int(cohorts[-1]) >= self.promo_expiring_threshold else 0

    def __call__(self, observation: dict) -> int:
        q_pred, d1_pred = self._predict_demands(observation)
        promo_flag = self._should_promote(observation)

        if not observation["order_allowed"]:
            return self.config.encode_action(0, promo_flag)

        inventory = int(np.asarray(observation["inventory"]).item())
        arrival = int(np.asarray(observation["next_arrival"]).item())
        remaining = int(np.asarray(observation["days_remaining"]).item())

        d_today = d1_pred * (self.assumed_promo_lift if promo_flag == 1 else 1.0)

        cohorts = observation.get("inventory_by_age")
        effective_inventory = float(inventory)
        if cohorts is not None and len(cohorts) >= 2:
            expiring = float(cohorts[-1])
            fresher = float(np.sum(cohorts[:-1]))
            fifo_share = self.assumed_promo_fifo_share if promo_flag == 1 else self.assumed_fifo_share
            lifo_share = 1.0 - fifo_share
            expected_expiring_sold = min(
                expiring,
                fifo_share * d_today + max(0.0, lifo_share * d_today - fresher),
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

        if self.config.fixed_order_cost > 0.0 and 0 < order < self.min_batch:
            order = 0

        return self.config.encode_action(order, promo_flag)
