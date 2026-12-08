"""Run paired heuristic and optional GBDT ML baselines on a frozen replay."""

from __future__ import annotations

import os

for _env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
import json
from pathlib import Path

import numpy as np

from inventory_sim.baselines import (
    CappedBaseStock,
    FixedOrder,
    PerishableCappedBaseStock,
    evaluate,
)
from inventory_sim.calibration import calibrate_env_config
from inventory_sim.config import EnvConfig
from inventory_sim.env import InventoryEnv
from inventory_sim.ml_baselines import GBDTNewsvendorPolicy, GBDTShelfAwarePolicy
from inventory_sim.oracle import evaluate_hindsight_oracle
from inventory_sim.scenarios import ScenarioSource


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--stage", choices=("validation", "final", "unseen"), required=True)
    parser.add_argument("--preset", choices=("v0", "v1", "v2"), default="v0")
    parser.add_argument("--calibrate-promo-lifts", action="store_true")
    parser.add_argument("--include-ml", action="store_true")
    parser.add_argument("--ml-max-samples", type=int, default=15000)
    parser.add_argument("--limit", type=int, help="Seeded paired subset for a smoke run")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixed-order", type=int, default=6)
    parser.add_argument("--multiplier", type=float, default=3.0)
    parser.add_argument("--order-cap", type=int, default=40)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.ml_max_samples < 1:
        parser.error("--ml-max-samples must be positive")

    cfg = EnvConfig.from_preset(args.preset)
    fit_days = 49 if args.stage == "validation" else 70
    if args.calibrate_promo_lifts and cfg.promo_enabled:
        cfg = calibrate_env_config(cfg, args.replay, fit_days=fit_days)

    source = ScenarioSource.from_parquet(args.replay, args.stage)
    keys = list(source.keys())
    if args.limit is not None and args.limit < len(keys):
        rng = np.random.default_rng(args.seed)
        sample = np.sort(rng.choice(len(keys), size=args.limit, replace=False))
        keys = [keys[index] for index in sample]

    policies: dict = {
        "fixed_order": FixedOrder(args.fixed_order),
        "capped_base_stock": CappedBaseStock(args.multiplier, args.order_cap),
    }
    if not cfg.is_v0_compat:
        policies["perishable_cbs"] = PerishableCappedBaseStock(
            order_cap=args.order_cap,
            fixed_order_cost=cfg.fixed_order_cost,
            promo_enabled=cfg.promo_enabled,
            lifo_share=cfg.lifo_share,
            max_order=cfg.max_order,
        )
    if args.include_ml:
        train_stage = "train" if args.stage == "validation" else "refit"
        train_source = ScenarioSource.from_parquet(args.replay, train_stage)
        gbdt_nv = GBDTNewsvendorPolicy.fit_from_source(
            train_source,
            cfg,
            max_samples=args.ml_max_samples,
            seed=args.seed,
        )
        # Same tuning budget and min-batch grid as scripts/run_local_campaign.py.
        gbdt_tuned, gbdt_sa = GBDTShelfAwarePolicy.fit_tuned(
            train_source,
            cfg,
            max_samples=args.ml_max_samples,
            tune_cases=256,
            seed=args.seed,
            min_batch_grid=(1, 3, 5, 8, 12),
        )
        policies["ml_gbdt_newsvendor"] = gbdt_nv
        policies["ml_gbdt_tuned"] = gbdt_tuned
        policies["ml_gbdt_shelf_aware"] = gbdt_sa

    env = InventoryEnv(source, config=cfg, diagnostics=True)
    try:
        report = evaluate(env, keys, policies, eval_seed=args.seed)
        report["hindsight_oracle"] = evaluate_hindsight_oracle(env, keys, eval_seed=args.seed)
    finally:
        env.close()
    print(
        json.dumps(
            {
                "stage": args.stage,
                "preset": cfg.name,
                "replay": str(args.replay),
                "fixed_order": args.fixed_order,
                "multiplier": args.multiplier,
                "order_cap": args.order_cap,
                "results": report,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
