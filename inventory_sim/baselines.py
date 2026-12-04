"""Deterministic policies and paired rollout metrics for the inventory simulator."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from math import ceil, floor
from numbers import Integral

import numpy as np

from .env import LEAD_TIME, MAX_ORDER


@dataclass(frozen=True)
class FixedOrder:
    quantity: int

    def __post_init__(self):
        if not isinstance(self.quantity, Integral) or not 0 <= self.quantity <= MAX_ORDER:
            raise ValueError(f"fixed order must be an integer in 0..{MAX_ORDER}")

    def __call__(self, observation) -> int:
        return int(self.quantity) if observation["order_allowed"] else 0


@dataclass(frozen=True)
class CappedBaseStock:
    """Target based on recent sales, limited by the remaining selling days."""

    multiplier: float = 3.0
    order_cap: int = MAX_ORDER

    def __post_init__(self):
        if not np.isfinite(self.multiplier) or self.multiplier < 0:
            raise ValueError("base-stock multiplier must be finite and nonnegative")
        if not isinstance(self.order_cap, Integral) or not 0 <= self.order_cap <= MAX_ORDER:
            raise ValueError(f"order cap must be an integer in 0..{MAX_ORDER}")

    def __call__(self, observation) -> int:
        if not observation["order_allowed"]:
            return 0
        history = observation["history"]
        in_stock = history[:, 2] == 0
        mean = float(history[in_stock, 0].mean() if in_stock.any() else history[:, 0].mean())
        inventory = int(observation["inventory"].item())
        arrival = int(observation["next_arrival"].item())
        remaining = int(observation["days_remaining"].item())
        order_up_to = max(0, floor(self.multiplier * mean + 0.5) - inventory - arrival)
        stock_at_arrival = max(0, max(0, inventory - mean) + arrival - mean)
        useful_order = max(0, ceil((remaining - LEAD_TIME) * mean - stock_at_arrival))
        return min(order_up_to, useful_order, self.order_cap)


@dataclass(frozen=True)
class PerishableCappedBaseStock:
    """Shelf-aware base-stock heuristic handling spoilage, fixed order costs, and promo_flag."""

    multiplier: float = 2.5
    order_cap: int = MAX_ORDER
    fixed_order_cost: float = 0.0
    promo_enabled: bool = False
    promo_expiring_threshold: int = 3
    lifo_share: float = 0.0
    max_order: int = MAX_ORDER

    def __post_init__(self) -> None:
        if not np.isfinite(self.multiplier) or self.multiplier < 0:
            raise ValueError("base-stock multiplier must be finite and nonnegative")
        if (
            isinstance(self.max_order, (bool, np.bool_))
            or not isinstance(self.max_order, Integral)
            or self.max_order < 1
        ):
            raise ValueError("max_order must be an integer >= 1")
        if (
            isinstance(self.order_cap, (bool, np.bool_))
            or not isinstance(self.order_cap, Integral)
            or not 0 <= self.order_cap <= self.max_order
        ):
            raise ValueError(f"order cap must be an integer in 0..{self.max_order}")
        if not np.isfinite(self.fixed_order_cost) or self.fixed_order_cost < 0:
            raise ValueError("fixed_order_cost must be finite and nonnegative")
        if (
            isinstance(self.promo_expiring_threshold, (bool, np.bool_))
            or not isinstance(self.promo_expiring_threshold, Integral)
            or self.promo_expiring_threshold < 0
        ):
            raise ValueError("promo_expiring_threshold must be a nonnegative integer")
        if not np.isfinite(self.lifo_share) or not 0.0 <= self.lifo_share <= 1.0:
            raise ValueError("lifo_share must be in [0.0, 1.0]")

    def _has_expiring_stock(self, observation: dict) -> bool:
        cohorts = observation.get("inventory_by_age")
        return (
            cohorts is not None
            and len(cohorts) > 0
            and int(cohorts[-1]) >= self.promo_expiring_threshold
        )

    def _promo_action_supported(self, observation: dict) -> bool:
        action_mask = observation.get("action_mask")
        return action_mask is None or len(action_mask) > self.max_order + 1

    def __call__(self, observation: dict) -> int:
        stride = self.max_order + 1
        if not observation["order_allowed"]:
            can_promo = self.promo_enabled or len(observation.get("action_mask", ())) > stride
            if can_promo and self._promo_action_supported(observation) and self._has_expiring_stock(observation):
                return stride
            return 0

        history = observation["history"]
        in_stock = history[:, 2] == 0
        mean = float(history[in_stock, 0].mean() if in_stock.any() else history[:, 0].mean())
        inventory = int(np.asarray(observation["inventory"]).item())
        arrival = int(np.asarray(observation["next_arrival"]).item())
        remaining = int(np.asarray(observation["days_remaining"]).item())

        cohorts = observation.get("inventory_by_age")
        effective_inventory = float(inventory)
        if cohorts is not None and len(cohorts) >= 2:
            expiring = int(cohorts[-1])
            fresher = int(np.sum(cohorts[:-1]))
            expected_expiring_sold = min(
                float(expiring),
                (1.0 - self.lifo_share) * mean + max(0.0, self.lifo_share * mean - fresher),
            )
            expected_spoilage = max(0.0, expiring - expected_expiring_sold)
            effective_inventory = max(0.0, float(inventory) - expected_spoilage)

        order_up_to = max(0, floor(self.multiplier * mean + 0.5 - effective_inventory) - arrival)
        stock_at_arrival = max(0.0, max(0.0, effective_inventory - mean) + arrival - mean)
        useful_order = max(0, ceil((remaining - LEAD_TIME) * mean - stock_at_arrival))
        order = min(order_up_to, useful_order, self.order_cap, self.max_order)
        if self.fixed_order_cost > 0.0 and order < 3 and inventory > mean:
            order = 0

        promo_flag = (
            1
            if (
                self.promo_enabled
                and self._promo_action_supported(observation)
                and self._has_expiring_stock(observation)
            )
            else 0
        )
        return promo_flag * stride + order


def evaluate(env, scenario_ids, policies, *, eval_seed: int = 0, return_case_costs: bool = False) -> dict:
    """Evaluate every policy on the exact same scenario IDs with CRN stochastic shocks."""
    if not policies:
        raise ValueError("at least one policy is required")

    max_order_val = getattr(getattr(env, "config", None), "max_order", MAX_ORDER)
    # Accumulators per policy:
    # 0: total_cost, 1: holding_cost, 2: shortage_cost, 3: spoilage_cost,
    # 4: order_cost, 5: promo_cost, 6: overflow_cost, 7: sold, 8: lost_sales,
    # 9: ending_inventory, 10: spoiled_units, 11: days, 12: max_orders,
    # 13: order_days, 14: promo_days
    totals = {name: np.zeros(15, dtype=np.float64) for name in policies}
    store_costs = {name: defaultdict(lambda: [0.0, 0]) for name in policies}
    case_costs: dict[str, list[float]] = {name: [] for name in policies}
    episodes = 0

    for idx, key in enumerate(scenario_ids):
        episodes += 1
        case_seed = int(
            np.random.SeedSequence([eval_seed, idx, *(int(x) for x in key)]).generate_state(1)[0]
        )
        for name, policy in policies.items():
            observation, _ = env.reset(seed=case_seed, options={"scenario_id": key})
            totals_for_policy = totals[name]
            episode_cost = 0.0
            while True:
                observation, reward, terminated, truncated, info = env.step(policy(observation))
                holding = float(info["holding_cost"])
                shortage = float(info["shortage_cost"])
                spoilage = float(info.get("spoilage_cost", 0.0))
                order_cost = float(info.get("order_cost", 0.0))
                promo_cost = float(info.get("promo_cost", 0.0))
                overflow_cost = float(info.get("overflow_cost", 0.0))
                step_cost = float(info.get("total_cost", holding + shortage))
                if not math.isclose(reward, -step_cost, abs_tol=1e-5):
                    raise RuntimeError("environment reward and cost ledger disagree")
                episode_cost += step_cost
                order_qty = int(info["order"])
                promo_flag = int(info.get("promo_flag", 0))
                totals_for_policy += (
                    step_cost,
                    holding,
                    shortage,
                    spoilage,
                    order_cost,
                    promo_cost,
                    overflow_cost,
                    float(info["sold"]),
                    float(info["lost_sales"]),
                    float(info["ending_inventory"]),
                    float(info.get("spoiled", 0)),
                    1.0,
                    float(int(order_qty == max_order_val)),
                    float(int(order_qty > 0)),
                    float(int(promo_flag == 1)),
                )
                if terminated or truncated:
                    break
            store = store_costs[name][key[0]]
            store[0] += episode_cost
            store[1] += 1
            if return_case_costs:
                case_costs[name].append(float(episode_cost))

    if episodes == 0:
        raise ValueError("no scenarios to evaluate")

    first_name = next(iter(policies))
    base_total = float(totals[first_name][0])
    report = {}
    for name, vals in totals.items():
        (
            total_cost,
            holding,
            shortage,
            spoilage,
            order_cost,
            promo_cost,
            overflow_cost,
            sold,
            lost,
            inventory,
            spoiled_units,
            days,
            max_orders,
            order_days,
            promo_days,
        ) = vals
        entry = {
            "episodes": episodes,
            "stores": len(store_costs[name]),
            "mean_cost": float(total_cost / episodes),
            "mean_holding_cost": float(holding / episodes),
            "mean_shortage_cost": float(shortage / episodes),
            "mean_spoilage_cost": float(spoilage / episodes),
            "mean_order_cost": float(order_cost / episodes),
            "mean_promo_cost": float(promo_cost / episodes),
            "mean_overflow_cost": float(overflow_cost / episodes),
            "mean_ending_inventory": float(inventory / days),
            "mean_spoiled_units": float(spoiled_units / episodes),
            "fill_rate": float(sold / (sold + lost)) if (sold + lost) > 0 else None,
            "mean_cost_difference_vs_first": float((total_cost - base_total) / episodes),
            "store_macro_mean_cost": float(
                np.mean([store_cost / count for store_cost, count in store_costs[name].values()])
            ),
            "max_orders": int(max_orders),
            "order_rate": float(order_days / days),
            "promo_rate": float(promo_days / days),
        }
        if return_case_costs:
            entry["case_costs"] = case_costs[name]
        report[name] = entry
    return report


def profile_daily_behavior(env, scenario_ids, policies, *, eval_seed: int = 0) -> dict[str, list[dict[str, float]]]:
    """Collect day-by-day behavioral averages (order, conditional promo_flag, spoilage, inventory)."""
    if not policies:
        raise ValueError("at least one policy is required")

    cfg = getattr(env, "config", None)
    episode_days = int(getattr(cfg, "episode_days", 14))
    scenario_list = list(scenario_ids)
    n_cases = len(scenario_list)
    if n_cases == 0:
        raise ValueError("no scenarios to profile")

    # Per policy, per day accumulators:
    # 0: order, 1: order_day, 2: promo_day, 3: expiring_cases, 4: promo_when_expiring,
    # 5: fresh_cases, 6: promo_when_fresh, 7: spoiled, 8: ending_inv, 9: lost_sales, 10: total_cost
    acc = {name: np.zeros((episode_days, 11), dtype=np.float64) for name in policies}

    for idx, key in enumerate(scenario_list):
        case_seed = int(
            np.random.SeedSequence([eval_seed, idx, *(int(x) for x in key)]).generate_state(1)[0]
        )
        for name, policy in policies.items():
            obs, _ = env.reset(seed=case_seed, options={"scenario_id": key})
            day_idx = 0
            while True:
                cohorts = obs.get("inventory_by_age")
                has_expiring = cohorts is not None and len(cohorts) >= 2 and int(cohorts[-1]) > 0
                obs, _, terminated, truncated, info = env.step(policy(obs))
                order_qty = float(info["order"])
                promo_flag = float(info.get("promo_flag", 0))
                row = acc[name][day_idx]
                row[0] += order_qty
                row[1] += 1.0 if order_qty > 0 else 0.0
                row[2] += promo_flag
                if has_expiring:
                    row[3] += 1.0
                    row[4] += promo_flag
                else:
                    row[5] += 1.0
                    row[6] += promo_flag
                row[7] += float(info.get("spoiled", 0))
                row[8] += float(info["ending_inventory"])
                row[9] += float(info["lost_sales"])
                row[10] += float(info.get("total_cost", 0.0))
                day_idx += 1
                if terminated or truncated:
                    break

    profiles: dict[str, list[dict[str, float]]] = {}
    for name, mat in acc.items():
        day_rows: list[dict[str, float]] = []
        for d in range(episode_days):
            r = mat[d]
            day_rows.append({
                "day": d + 1,
                "mean_order": float(r[0] / n_cases),
                "order_rate": float(r[1] / n_cases),
                "promo_rate": float(r[2] / n_cases),
                "promo_rate_expiring": float(r[4] / r[3]) if r[3] > 0 else 0.0,
                "promo_rate_no_expiring": float(r[6] / r[5]) if r[5] > 0 else 0.0,
                "expiring_fraction": float(r[3] / n_cases),
                "mean_spoiled": float(r[7] / n_cases),
                "mean_ending_inventory": float(r[8] / n_cases),
                "mean_lost_sales": float(r[9] / n_cases),
                "mean_total_cost": float(r[10] / n_cases),
            })
        profiles[name] = day_rows
    return profiles
