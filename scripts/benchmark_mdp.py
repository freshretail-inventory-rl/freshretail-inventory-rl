"""Paired ablation benchmark across MDP presets (v0/v1/v2), heuristics, GBDT ML, and RL."""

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
from functools import partial
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from inventory_sim.baselines import (
    CappedBaseStock,
    PerishableCappedBaseStock,
    evaluate,
)
from inventory_sim.calibration import calibrate_env_config
from inventory_sim.config import EnvConfig
from inventory_sim.env import InventoryEnv
from inventory_sim.ml_baselines import GBDTNewsvendorPolicy, GBDTShelfAwarePolicy
from inventory_sim.rl.dqn import greedy_q_action
from inventory_sim.rl.policy import ObservationEncoder, greedy_action
from inventory_sim.rl.registry import build_experiment
from inventory_sim.scenarios import ScenarioSource
from scripts.train_inventory_ppo import run as run_rl_training


def _format_markdown_table(preset_results: dict[str, dict]) -> str:
    lines = [
        "| Preset | Policy | Mean Cost | vs CBS | vs ML-NV | Hold | Short | Spoil | Order | Promo | Fill Rate | Promo Rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for preset, payload in preset_results.items():
        metrics = payload["metrics"]
        cbs_cost = metrics["capped_base_stock"]["mean_cost"]
        ml_cost = metrics["ml_gbdt_newsvendor"]["mean_cost"]
        for name, m in metrics.items():
            vs_cbs = 100.0 * (cbs_cost - m["mean_cost"]) / cbs_cost if cbs_cost else 0.0
            vs_ml = 100.0 * (ml_cost - m["mean_cost"]) / ml_cost if ml_cost else 0.0
            fill = f"{100.0 * m['fill_rate']:.1f}%" if m["fill_rate"] is not None else "-"
            lines.append(
                f"| {preset} | {name} | {m['mean_cost']:.2f} | {vs_cbs:+.1f}% | {vs_ml:+.1f}% "
                f"| {m['mean_holding_cost']:.2f} | {m['mean_shortage_cost']:.2f} "
                f"| {m['mean_spoilage_cost']:.2f} | {m['mean_order_cost']:.2f} "
                f"| {m['mean_promo_cost']:.2f} | {fill} | {100.0 * m['promo_rate']:.1f}% |"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="Path to inventory_replay_*.parquet")
    parser.add_argument("--presets", nargs="+", choices=("v0", "v1", "v2"), default=["v0", "v1", "v2"])
    parser.add_argument("--algos", nargs="+", default=["ppo_gae", "ppo_mc", "grpo"])
    parser.add_argument("--arch", choices=("mlp", "res_mlp", "factored_mlp", "joint_mlp", "hurdle_mlp"), default="hurdle_mlp")
    parser.add_argument("--stage", choices=("validation", "final", "unseen"), default="validation")
    parser.add_argument("--updates", type=int, default=250)
    parser.add_argument("--episodes-per-update", type=int, default=32)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--ml-max-samples", type=int, default=12000)
    parser.add_argument("--validation-limit", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-seed", type=int, default=43)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--calibrate-promo-lifts", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is unavailable")

    torch.set_num_threads(1)
    train_stage = "train" if args.stage == "validation" else "refit"
    fit_days = 49 if args.stage == "validation" else 70

    print(f"[benchmark] loading {train_stage} & {args.stage} sources...", file=sys.stderr, flush=True)
    train_source = ScenarioSource.from_parquet(args.replay, train_stage)
    eval_source = ScenarioSource.from_parquet(args.replay, args.stage)
    eval_keys = list(eval_source.keys())
    if 0 < args.validation_limit < len(eval_keys):
        rng = np.random.default_rng(args.validation_seed)
        selected = np.sort(rng.choice(len(eval_keys), size=args.validation_limit, replace=False))
        eval_keys = [eval_keys[i] for i in selected]

    all_results: dict[str, dict] = {}
    for preset_idx, preset in enumerate(args.presets):
        t_preset = time.perf_counter()
        cfg = EnvConfig.from_preset(preset)
        if args.calibrate_promo_lifts and cfg.promo_enabled:
            cfg = calibrate_env_config(cfg, args.replay, fit_days=fit_days)

        print(f"[benchmark] preset={preset}: fitting ML GBDT baselines...", file=sys.stderr, flush=True)
        gbdt_nv = GBDTNewsvendorPolicy.fit_from_source(
            train_source,
            cfg,
            max_samples=args.ml_max_samples,
            seed=args.seed,
        )
        gbdt_tuned, gbdt_sa = GBDTShelfAwarePolicy.fit_tuned(
            train_source,
            cfg,
            max_samples=args.ml_max_samples,
            seed=args.seed,
        )
        policies: dict = {
            "capped_base_stock": CappedBaseStock(order_cap=cfg.max_order),
            "perishable_cbs": PerishableCappedBaseStock(
                order_cap=cfg.max_order,
                fixed_order_cost=cfg.fixed_order_cost,
                promo_enabled=cfg.promo_enabled,
                lifo_share=cfg.lifo_share,
                max_order=cfg.max_order,
            ),
            "ml_gbdt_newsvendor": gbdt_nv,
            "ml_gbdt_tuned": gbdt_tuned,
            "ml_gbdt_shelf_aware": gbdt_sa,
        }

        encoder = ObservationEncoder(train_source.categories, config=cfg)
        train_timings: dict[str, float] = {}
        for algo_idx, algo in enumerate(args.algos):
            t_algo = time.perf_counter()
            run_seed = args.seed + 100 * preset_idx + algo_idx
            torch.manual_seed(run_seed)
            arch = "factored_mlp" if (args.arch == "factored_mlp" and cfg.promo_enabled) else (
                "mlp" if args.arch == "factored_mlp" else args.arch
            )
            policy, estimator, updater, sampler = build_experiment(
                arch,
                algo,
                observation_size=encoder.size,
                hidden_size=args.hidden_size,
                config=cfg,
                learning_rate=args.learning_rate,
                group_size=args.group_size,
            )
            policy = policy.to(args.device)
            print(
                f"[benchmark] preset={preset}: training rl_{algo} ({arch}, {args.updates} updates)...",
                file=sys.stderr,
                flush=True,
            )
            run_rl_training(
                train_source,
                encoder,
                policy,
                estimator,
                updater,
                updates=args.updates,
                episodes_per_update=args.episodes_per_update,
                seed=run_seed,
                config=cfg,
                sampler=sampler,
            )
            policy.eval()
            eval_fn = greedy_q_action if hasattr(policy, "q_values") else greedy_action
            policies[f"rl_{algo}"] = partial(eval_fn, policy, encoder)
            train_timings[f"rl_{algo}"] = round(time.perf_counter() - t_algo, 2)

        eval_env = InventoryEnv(eval_source, config=cfg, diagnostics=True)
        try:
            metrics = evaluate(eval_env, eval_keys, policies, eval_seed=args.validation_seed)
        finally:
            eval_env.close()

        cbs_cost = metrics["capped_base_stock"]["mean_cost"]
        ml_cost = metrics["ml_gbdt_newsvendor"]["mean_cost"]
        for m in metrics.values():
            m["savings_vs_cbs_pct"] = 100.0 * (cbs_cost - m["mean_cost"]) / cbs_cost if cbs_cost else 0.0
            m["savings_vs_ml_newsvendor_pct"] = (
                100.0 * (ml_cost - m["mean_cost"]) / ml_cost if ml_cost else 0.0
            )

        all_results[preset] = {
            "env_config": cfg.to_dict(),
            "wall_seconds": round(time.perf_counter() - t_preset, 2),
            "rl_train_seconds": train_timings,
            "metrics": metrics,
        }

    report = {
        "replay": str(args.replay),
        "stage": args.stage,
        "cases": len(eval_keys),
        "updates": args.updates,
        "episodes_per_update": args.episodes_per_update,
        "group_size": args.group_size,
        "arch": args.arch,
        "algos": args.algos,
        "presets": all_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(_format_markdown_table(all_results))


if __name__ == "__main__":
    main()
