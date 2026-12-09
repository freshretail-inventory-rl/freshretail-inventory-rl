"""Replay the released refit policies or recompute paired store-cluster intervals from their case costs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from inventory_sim.ml_baselines import GBDTNewsvendorPolicy, GBDTShelfAwarePolicy
from inventory_sim.rl.checkpoint import load_policy
from inventory_sim.rl.dqn import greedy_q_action
from inventory_sim.rl.policy import greedy_action
from scripts import run_local_campaign as campaign

RESULTS = Path("docs/results/main-20261208")
STAGES = ("final", "unseen", "unseen_val")
PRESETS = ("v0", "v1", "v2")
ALGOS = ("rloo_ppo", "grpo", "ppo_mc", "ppo_gae", "dqn", "a2c")
GBDT = "ml_gbdt_shelf_aware"
SEEDS = tuple(range(42, 47))
CASE_KEY = ["store_id", "product_id", "start_day"]


def fit_selected_gbdt(source, cfg, seed, row):
    tau = row["selected_tau"]
    fitted = GBDTNewsvendorPolicy.fit_from_source(source, cfg, seed=seed, max_samples=15000, quantile=tau)
    return GBDTShelfAwarePolicy.from_newsvendor(fitted, quantile_tau=tau, min_batch=row["selected_min_batch"],
                                               promo_expiring_threshold=row["selected_promo_threshold"])


def evaluate_model(job, models, replay, official):
    preset, model, seed = job
    cfg = campaign._get_env_config(preset, replay, 70)
    if model == GBDT:
        choices = [next(r for r in official[preset][stage]["per_seed_final"] if r["seed"] == seed and r["model"] == model)
                   for stage in STAGES]
        parameters = ("selected_tau", "selected_min_batch", "selected_promo_threshold")
        if len({tuple(r[k] for k in parameters) for r in choices}) != 1:
            raise ValueError(f"Inconsistent refit settings for {job}")
        policy = fit_selected_gbdt(campaign._get_source(replay, "refit"), cfg, seed, choices[0])
    else:
        net, encoder = load_policy(models / "refit_70" / preset / f"{model[3:]}_seed{seed}.pt", expected_fit_days=70)
        action = greedy_q_action if hasattr(net, "q_values") else greedy_action
        policy = partial(action, net, encoder)
    metrics = campaign._evaluate_on_stages(model, policy, replay, STAGES, cfg, 43, return_case_costs=True)
    frames = []
    for stage, result in metrics.items():
        frame = pd.DataFrame(campaign._get_eval_keys(replay, stage), columns=CASE_KEY)
        frames.append(frame.assign(preset=preset, stage=stage, model=model, seed=seed, cost=result["case_costs"]))
    return pd.concat(frames, ignore_index=True)


def verify_cases(cases, official):
    for preset in PRESETS:
        for stage in STAGES:
            rows = official[preset][stage]["per_seed_final"]
            for model in [GBDT, *("rl_" + a for a in ALGOS)]:
                for seed in SEEDS:
                    part = cases.loc[(preset, stage, model, seed)]
                    keys = part[CASE_KEY].to_numpy(dtype=int).tolist()
                    ref, = (r for r in rows if r["model"] == model and r["seed"] == seed)
                    digest = hashlib.sha256(json.dumps(keys).encode()).hexdigest()
                    if len(part) != 512 or digest != ref["case_ids_sha256"] or not np.isclose(
                            part.cost.mean(), ref["mean_cost"], atol=1e-8, rtol=0):
                        raise ValueError(f"Campaign mismatch: {preset} {stage} {model} {seed}, "
                                         f'{part.cost.mean()} vs {ref["mean_cost"]}, cases {digest}')


def intervals(cases, repeats, rng):
    rows = []
    for (preset, stage), block in cases.groupby(["preset", "stage"]):
        pivot = block.pivot(index=CASE_KEY, columns=["model", "seed"], values="cost")
        if pivot.isna().any().any():
            raise ValueError("Unpaired scenarios")
        stores = pivot.groupby(level="store_id")
        totals = stores.sum()
        n = len(totals)
        draws = rng.multinomial(n, np.full(n, 1/n), size=repeats)
        sample_costs = (draws @ totals.to_numpy()) / (draws @ stores.size().to_numpy())[:, None]
        # Common store draws for both policies; separately resample the five training seeds of each.
        gbdt = sample_costs[:, totals.columns.get_loc(GBDT)]
        sampled_gbdt = np.take_along_axis(gbdt, rng.integers(len(SEEDS), size=gbdt.shape), axis=1).mean(axis=1)
        for algo in ALGOS:
            model = "rl_" + algo
            rl = sample_costs[:, totals.columns.get_loc(model)]
            sampled_rl = np.take_along_axis(rl, rng.integers(len(SEEDS), size=rl.shape), axis=1).mean(axis=1)
            fixed = rl.mean(axis=1) - gbdt.mean(axis=1)
            combined = sampled_rl - sampled_gbdt
            rows.append(dict(preset=preset, stage=stage, model=model, stores=n, cases=len(pivot),
                             mean_diff=float(pivot[model].mean().mean() - pivot[GBDT].mean().mean()),
                             store_ci=np.percentile(fixed, [2.5, 97.5]).tolist(),
                             store_and_seed_ci=np.percentile(combined, [2.5, 97.5]).tolist()))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, help="Release extraction directory. Omit to read saved case costs.")
    p.add_argument("--replay", type=Path, default=Path("data/processed/inventory_replay_70.parquet"))
    p.add_argument("--case-file", type=Path, default=RESULTS / "refit_case_costs.parquet")
    p.add_argument("--output", type=Path, default=RESULTS / "store_cluster_intervals.json")
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    official = json.loads((RESULTS / "final_unseen_70_results.json").read_text())["results"]
    if args.models:
        jobs = [(preset, model, seed) for preset in PRESETS for model in [GBDT, *("rl_" + a for a in ALGOS)]
                for seed in SEEDS]
        run = partial(evaluate_model, models=args.models, replay=str(args.replay.resolve()), official=official)
        with ProcessPoolExecutor(args.workers, initializer=campaign._init_worker,
                                 initargs=({"eval_cases": 512, "eval_seed": 43},)) as pool:
            cases = pd.concat(pool.map(run, jobs), ignore_index=True)
    else:
        cases = pd.read_parquet(args.case_file)
    verify_cases(cases.set_index(["preset", "stage", "model", "seed"]).sort_index(kind="stable"), official)
    if args.models:
        cases.to_parquet(args.case_file, index=False)
    seed, repeats = 43, 20000
    report = dict(bootstrap_seed=seed, repeats=repeats, training_seeds=SEEDS,
                  rows=intervals(cases, repeats, np.random.default_rng(seed)))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
