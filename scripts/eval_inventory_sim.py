"""Run paired fixed-order and capped base-stock policies on a frozen replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from inventory_sim.baselines import CappedBaseStock, FixedOrder, evaluate
from inventory_sim.env import InventoryEnv
from inventory_sim.scenarios import ScenarioSource


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--stage", choices=("validation", "final", "unseen"), required=True)
    parser.add_argument("--limit", type=int, help="Seeded paired subset for a smoke run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixed-order", type=int, default=6)
    parser.add_argument("--multiplier", type=float, default=3.0)
    parser.add_argument("--order-cap", type=int, default=40)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    source = ScenarioSource.from_parquet(args.replay, args.stage)
    keys = list(source.keys())
    if args.limit is not None and args.limit < len(keys):
        rng = np.random.default_rng(args.seed)
        sample = np.sort(rng.choice(len(keys), size=args.limit, replace=False))
        keys = [keys[index] for index in sample]
    env = InventoryEnv(source, diagnostics=True)
    try:
        report = evaluate(env, keys, {
            "fixed_order": FixedOrder(args.fixed_order),
            "capped_base_stock": CappedBaseStock(args.multiplier, args.order_cap),
        })
    finally:
        env.close()
    print(json.dumps({
        "stage": args.stage, "replay": str(args.replay),
        "fixed_order": args.fixed_order, "multiplier": args.multiplier,
        "order_cap": args.order_cap, "results": report,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
