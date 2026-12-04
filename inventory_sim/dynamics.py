"""Pluggable demand stochasticity and age-cohort depletion rules."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .config import EnvConfig


class DemandModel(Protocol):
    """Generates realized daily demand given replay base demand and promo_flag."""

    def reset(self, rng: np.random.Generator, scenario_days: int, config: EnvConfig) -> None: ...

    def sample_demand(
        self,
        day: int,
        base_demand: int,
        promo_flag: int,
        category: int,
        config: EnvConfig,
    ) -> int: ...


class DepletionRule(Protocol):
    """Defines how demand depletes age cohorts and how stock ages across days."""

    def deplete(
        self,
        cohorts: np.ndarray,
        demand: int,
        promo_flag: int,
        config: EnvConfig,
    ) -> tuple[np.ndarray, int]: ...

    def roll_day(
        self,
        cohorts: np.ndarray,
        next_arrival: int,
        capacity: int | None,
    ) -> tuple[np.ndarray, int, int]: ...


class GaussianPromoDemandModel:
    """Stochastic demand with calibrated Gaussian shock and endogenous promo_flag lift."""

    def __init__(self) -> None:
        self._z_base: np.ndarray | None = None
        self._z_promo: np.ndarray | None = None

    def reset(self, rng: np.random.Generator, scenario_days: int, config: EnvConfig) -> None:
        # Preserve exact RNG state for deterministic v0 compatibility.
        self._z_base = (
            rng.standard_normal(scenario_days) if config.demand_noise_std > 0.0 else None
        )
        self._z_promo = (
            rng.standard_normal(scenario_days)
            if config.promo_enabled and config.promo_lift_std > 0.0
            else None
        )

    def sample_demand(
        self,
        day: int,
        base_demand: int,
        promo_flag: int,
        category: int,
        config: EnvConfig,
    ) -> int:
        if day < config.warmup_days:
            return int(base_demand)
        if config.demand_noise_std == 0.0 and promo_flag == 0:
            return int(base_demand)

        base_mult = 1.0
        if config.demand_noise_std > 0.0:
            assert self._z_base is not None
            raw_base = 1.0 + config.demand_noise_std * float(self._z_base[day])
            low, high = config.demand_noise_clip
            base_mult = float(np.clip(raw_base, low, high))

        promo_mult = 1.0
        if promo_flag == 1:
            mean_lift = config.category_lift(category)
            z_p = float(self._z_promo[day]) if self._z_promo is not None else 0.0
            raw_promo = mean_lift + config.promo_lift_std * z_p
            p_low, p_high = config.promo_lift_clip
            promo_mult = float(np.clip(raw_promo, p_low, p_high))

        return max(0, int(np.floor(base_demand * base_mult * promo_mult + 0.5)))


class MixedLifoDepletion:
    """Mixed LIFO (freshest-first) and FIFO (oldest-first) cohort depletion."""

    def deplete_with_cohorts(
        self,
        cohorts: np.ndarray,
        demand: int,
        promo_flag: int,
        config: EnvConfig,
    ) -> tuple[np.ndarray, int, int, int]:
        remaining = cohorts.copy()
        if demand <= 0 or int(remaining.sum()) == 0:
            return remaining, 0, 0, 0

        share = config.promo_lifo_share if promo_flag == 1 else config.lifo_share
        lifo_req = int(np.floor(demand * share + 0.5))
        fifo_req = demand - lifo_req

        for idx in range(len(remaining)):
            if lifo_req <= 0:
                break
            take = min(int(remaining[idx]), lifo_req)
            remaining[idx] -= take
            lifo_req -= take

        # Unmet LIFO demand spills over to older cohorts, then FIFO pulls oldest-first.
        fifo_total = fifo_req + lifo_req
        for idx in range(len(remaining) - 1, -1, -1):
            if fifo_total <= 0:
                break
            take = min(int(remaining[idx]), fifo_total)
            remaining[idx] -= take
            fifo_total -= take

        taken = cohorts - remaining
        sold_fresh = int(taken[0])
        sold_older = int(taken[1:].sum()) if len(taken) > 1 else 0
        sold = sold_fresh + sold_older
        return remaining, sold, sold_fresh, sold_older

    def deplete(
        self,
        cohorts: np.ndarray,
        demand: int,
        promo_flag: int,
        config: EnvConfig,
    ) -> tuple[np.ndarray, int]:
        remaining, sold, _, _ = self.deplete_with_cohorts(cohorts, demand, promo_flag, config)
        return remaining, sold

    def roll_day(
        self,
        cohorts: np.ndarray,
        next_arrival: int,
        capacity: int | None,
    ) -> tuple[np.ndarray, int, int]:
        if len(cohorts) == 1:
            spoiled = 0
            next_cohorts = np.array([int(cohorts[0]) + next_arrival], dtype=np.int64)
        else:
            spoiled = int(cohorts[-1])
            next_cohorts = np.empty_like(cohorts)
            next_cohorts[0] = next_arrival
            next_cohorts[1:] = cohorts[:-1]

        overflow = 0
        if capacity is not None:
            excess = int(next_cohorts.sum()) - capacity
            if excess > 0:
                overflow = excess
                # Trim overflow from oldest cohorts first so fresh arrivals are preserved.
                for idx in range(len(next_cohorts) - 1, -1, -1):
                    if excess <= 0:
                        break
                    trim = min(int(next_cohorts[idx]), excess)
                    next_cohorts[idx] -= trim
                    excess -= trim
        return next_cohorts, spoiled, overflow
