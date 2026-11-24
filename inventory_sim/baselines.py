"""Deterministic policies and paired rollout metrics for the inventory simulator."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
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


def evaluate(env, scenario_ids, policies) -> dict:
    """Evaluate every policy on the exact same deterministic scenario IDs."""
    if not policies:
        raise ValueError("at least one policy is required")
    totals = {name: np.zeros(7, dtype=np.int64) for name in policies}
    store_costs = {name: defaultdict(lambda: [0, 0]) for name in policies}
    episodes = 0
    for key in scenario_ids:
        episodes += 1
        for name, policy in policies.items():
            observation, _ = env.reset(options={"scenario_id": key})
            totals_for_policy = totals[name]
            episode_cost = 0
            while True:
                observation, reward, terminated, truncated, info = env.step(policy(observation))
                holding = info["holding_cost"]
                shortage = info["shortage_cost"]
                episode_cost += holding + shortage
                if reward != -(holding + shortage):
                    raise RuntimeError("environment reward and cost ledger disagree")
                totals_for_policy += (
                    holding, shortage, info["sold"], info["lost_sales"],
                    info["ending_inventory"], 1, int(info["order"] == MAX_ORDER),
                )
                if terminated or truncated:
                    break
            store = store_costs[name][key[0]]
            store[0] += episode_cost
            store[1] += 1
    if episodes == 0:
        raise ValueError("no scenarios to evaluate")
    base_total = sum(totals[next(iter(policies))][:2])
    report = {}
    for name, (holding, shortage, sold, lost, inventory, days, max_orders) in totals.items():
        cost = holding + shortage
        report[name] = {
            "episodes": episodes,
            "stores": len(store_costs[name]),
            "mean_cost": float(cost / episodes),
            "mean_holding_cost": float(holding / episodes),
            "mean_shortage_cost": float(shortage / episodes),
            "mean_ending_inventory": float(inventory / days),
            "fill_rate": float(sold / (sold + lost)) if sold + lost else None,
            "mean_cost_difference_vs_first": float((cost - base_total) / episodes),
            "store_macro_mean_cost": float(np.mean([
                store_cost / count for store_cost, count in store_costs[name].values()
            ])),
            "max_orders": int(max_orders),
        }
    return report
