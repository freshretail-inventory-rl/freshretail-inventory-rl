"""Capped base-stock baselines with the multiplier chosen on training-period cases.

The official baseline stays CappedBaseStock(multiplier=3.0) (docs/training.md); this script
adds train-tuned CBS and Perishable CBS as separate reference rows. For each preset the
multiplier is chosen on cases from the training stage only (train, days 1-49, before the
validation evaluation; refit, days 1-70, before evaluation on training, new and held-out stores) and then
evaluated once on the campaign's fixed evaluation cases.
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from inventory_sim.baselines import CappedBaseStock, PerishableCappedBaseStock, evaluate
from inventory_sim.env import InventoryEnv
from inventory_sim.ml_baselines import _sample_tune_keys
from scripts import run_local_campaign as campaign
from scripts.seed_confidence_intervals import load_final_costs, seed_interval

# phase -> (training stage, fit days, evaluation stages), as in run_local_campaign.main
PHASES = {"validation_49": ("train", 49, ["validation"]), "refit_70": ("refit", 70, ["final", "unseen", "unseen_val"])}
DEFAULT_MULTIPLIERS = {"capped_base_stock": 3.0, "perishable_cbs": 2.5}
TUNED_MODELS = tuple(f"{name}_tuned" for name in DEFAULT_MULTIPLIERS)


def make_policy(name: str, multiplier: float, cfg):
    if name == "capped_base_stock":
        return CappedBaseStock(multiplier, cfg.max_order)
    return PerishableCappedBaseStock(multiplier, order_cap=cfg.max_order, fixed_order_cost=cfg.fixed_order_cost,
                                     promo_enabled=cfg.promo_enabled, lifo_share=cfg.lifo_share,
                                     max_order=cfg.max_order)


def evaluate_multipliers(cfg, source, keys, multipliers: dict[str, list[float]], eval_seed: int) -> dict:
    """{(policy name, multiplier): mean cost} on the given cases."""
    policies = {(name, m): make_policy(name, m, cfg) for name, values in multipliers.items() for m in values}
    env = InventoryEnv(source, config=cfg, diagnostics=True)  # evaluate() reads the cost breakdown
    try:
        report = evaluate(env, keys, policies, eval_seed=eval_seed)
    finally:
        env.close()
    return {key: metrics["mean_cost"] for key, metrics in report.items()}


def run_job(task: dict) -> dict:
    train_stage, fit_days, eval_stages = PHASES[task["phase"]]
    replay = task["replay_path"]
    eval_seed = campaign._WORKER_CTX["cfg"]["eval_seed"]
    cfg = campaign._get_env_config(task["preset"], replay, fit_days)

    train_source = campaign._get_source(replay, train_stage)
    tune_keys = _sample_tune_keys(train_source, task["tune_cases"], task["tune_seed"])
    tune_grid = {name: task["grid"] for name in DEFAULT_MULTIPLIERS}
    tune_costs = evaluate_multipliers(cfg, train_source, tune_keys, tune_grid, eval_seed)
    chosen = {name: min(task["grid"], key=lambda m: tune_costs[name, m]) for name in DEFAULT_MULTIPLIERS}

    eval_grid = {name: [DEFAULT_MULTIPLIERS[name], chosen[name]] for name in DEFAULT_MULTIPLIERS}
    rows = []
    for stage in eval_stages:
        costs = evaluate_multipliers(cfg, campaign._get_source(replay, stage),
                                     campaign._get_eval_keys(replay, stage), eval_grid, eval_seed)
        for name in DEFAULT_MULTIPLIERS:
            for model, m in ((name, DEFAULT_MULTIPLIERS[name]), (f"{name}_tuned", chosen[name])):
                rows.append({"phase": task["phase"], "preset": task["preset"], "stage": stage,
                             "model": model, "multiplier": m, "mean_cost": costs[name, m]})
    curve = [{"phase": task["phase"], "preset": task["preset"], "model": name, "multiplier": m, "train_cost": cost}
             for (name, m), cost in tune_costs.items()]
    return {"rows": rows, "tune_curve": curve}


def compare_with_campaign(rows: list[dict], campaign_dir: Path, rl_model: str, ml_model: str) -> list[dict]:
    """Seed mean of the campaign's RL and ML models, and RL - each tuned baseline as a 95% t-interval
    over RL training seeds, per evaluation stage. A tuned baseline is a single run (one tuning sample),
    so the interval covers RL seed variance only."""
    meta = json.loads((campaign_dir / "validation_49_results.json").read_text(encoding="utf-8"))
    campaign_costs = load_final_costs(campaign_dir / "all_trials.csv", meta["updates"])
    costs = {(r["phase"], r["preset"], r["stage"], r["model"]): r["mean_cost"] for r in rows}

    comparison = []
    for key in sorted({(phase, preset, stage) for phase, preset, stage, _ in costs}):
        # Same cases and config as the campaign: the default baselines must match exactly
        # (perishable_cbs also covers the promo and spoilage settings that plain CBS ignores).
        for model in DEFAULT_MULTIPLIERS:
            if not np.isclose(costs[(*key, model)], campaign_costs[(*key, model)][0]):
                raise SystemExit(f"default {model} differs from the campaign at {key}; cases or config do not match")
        rl = list(campaign_costs[(*key, rl_model)].values())
        entry = {"phase": key[0], "preset": key[1], "stage": key[2],
                 **{model: costs[(*key, model)] for model in (*DEFAULT_MULTIPLIERS, *TUNED_MODELS)},
                 ml_model: seed_interval(list(campaign_costs[(*key, ml_model)].values())),
                 rl_model: seed_interval(rl)}
        for model in TUNED_MODELS:
            entry[f"{rl_model}_minus_{model}"] = seed_interval([c - costs[(*key, model)] for c in rl])
        comparison.append(entry)
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-49", type=Path, required=True)
    parser.add_argument("--replay-70", type=Path, required=True)
    parser.add_argument("--presets", nargs="+", default=["v0", "v1", "v2"])
    parser.add_argument("--multipliers", nargs="+", type=float, default=np.arange(1.0, 6.01, 0.25).tolist())
    parser.add_argument("--tune-cases", type=int, default=4096)
    parser.add_argument("--tune-seed", type=int, default=7)
    parser.add_argument("--campaign-dir", type=Path, help="run_local_campaign.py output to compare against")
    parser.add_argument("--rl-model", default="rl_rloo_ppo")
    parser.add_argument("--ml-model", default="ml_gbdt_shelf_aware")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    grid = sorted(set(args.multipliers) | set(DEFAULT_MULTIPLIERS.values()))
    replays = {"validation_49": str(args.replay_49.resolve()), "refit_70": str(args.replay_70.resolve())}
    tasks = [{"phase": phase, "preset": preset, "replay_path": replays[phase], "grid": grid,
              "tune_cases": args.tune_cases, "tune_seed": args.tune_seed}
             for phase, preset in itertools.product(PHASES, args.presets)]
    # Same evaluation cases as the campaign (512 cases, selection seed 43).
    config = {"eval_cases": 512, "eval_seed": 43}
    with ProcessPoolExecutor(len(tasks), mp_context=mp.get_context("spawn"),
                             initializer=campaign._init_worker, initargs=(config,)) as pool:
        results = list(pool.map(run_job, tasks))

    rows = [row for result in results for row in result["rows"]]
    report = {"config": {**config, "multipliers": grid, "tune_cases": args.tune_cases, "tune_seed": args.tune_seed},
              "rows": rows, "tune_curve": [point for result in results for point in result["tune_curve"]]}
    for row in rows:
        print(f"{row['preset']} {row['stage']:<10} {row['model']:<24} x{row['multiplier']:<5g} {row['mean_cost']:8.2f}")
    if args.campaign_dir:
        report["comparison"] = compare_with_campaign(rows, args.campaign_dir, args.rl_model, args.ml_model)
        for c, model in itertools.product(report["comparison"], TUNED_MODELS):
            diff = c[f"{args.rl_model}_minus_{model}"]
            print(f"{c['preset']} {c['stage']:<10} {args.rl_model} - {model:<22} {diff['mean']:8.2f} "
                  f"[{diff['ci_low']:8.2f}, {diff['ci_high']:8.2f}]")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
