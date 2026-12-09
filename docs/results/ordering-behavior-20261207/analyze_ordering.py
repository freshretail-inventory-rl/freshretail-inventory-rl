"""Ordering behaviour of v2 RLOO-PPO vs GBDT Shelf-Aware, split by scenario demand level.

Replays the saved RLOO-PPO policies (750 collections, seeds 42-46) and refits GBDT Shelf-Aware
with the campaign settings on the same 512 evaluation scenarios of the validation (days 57-70)
and future (days 78-91, training stores) periods, then prints the README tables.
Use --periods heldout for the refit policies on stores reserved for final evaluation.

Run from the repository root (CPU only, about 2 minutes with 10 workers):
    PYTHONPATH=. OMP_NUM_THREADS=1 python docs/results/ordering-behavior-20261207/analyze_ordering.py \
        --models runs/final_models_750/models --replay-dir data/processed
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from inventory_sim.env import InventoryEnv
from inventory_sim.ml_baselines import GBDTShelfAwarePolicy
from inventory_sim.rl.checkpoint import load_policy
from inventory_sim.rl.policy import greedy_action
from scripts.evaluate_store_clusters import fit_selected_gbdt
from scripts.run_local_campaign import _get_env_config, _get_eval_keys, _get_source, _init_worker
from scripts.seed_confidence_intervals import welch_interval

SEEDS = (42, 43, 44, 45, 46)
EVAL = {"eval_cases": 512, "eval_seed": 43}  # run_local_campaign defaults
GBDT_FIT = {"max_samples": 15000, "tune_cases": 256, "min_batch_grid": (1, 3, 5, 8, 12)}  # run_local_campaign defaults
# period label -> (phase, replay file, fit days, GBDT training stage, evaluation stage)
PERIODS = {
    "validation": ("validation_49", "inventory_replay_49.parquet", 49, "train", "validation"),
    "heldout": ("refit_70", "inventory_replay_70.parquet", 70, "refit", "unseen_val"),
    "future": ("refit_70", "inventory_replay_70.parquet", 70, "refit", "final"),
}
BIN_EDGES = [0, 6, 9, 14, 30, np.inf]
BIN_LABELS = ["<=6", "6-9", "9-14", "14-30", ">30"]
COSTS = ["shortage_cost", "holding_cost", "spoilage_cost", "order_cost", "overflow_cost", "promo_cost"]


def rollout(env, source, keys, policy, eval_seed: int) -> list[dict]:
    """One row per scenario, using the same per-case seeds as inventory_sim.baselines.evaluate."""
    rows = []
    for idx, key in enumerate(keys):
        seed = int(np.random.SeedSequence([eval_seed, idx, *(int(x) for x in key)]).generate_state(1)[0])
        obs, _ = env.reset(seed=seed, options={"scenario_id": key})
        row = dict.fromkeys(["total_cost", *COSTS, "orders", "order_units", "lost", "overflow",
                             "position_sum", "decision_days", "max_orders"], 0.0)
        row["store_id"], row["product_id"], row["start_day"] = map(int, key)
        done = False
        while not done:
            action = policy(obs)
            if obs["order_allowed"]:
                order, _ = env.config.decode_action(int(action))
                row["position_sum"] += int(obs["inventory"][0]) + int(obs["next_arrival"][0]) + order
                row["decision_days"] += 1
            obs, _, terminated, truncated, info = env.step(action)
            for name in ("total_cost", *COSTS):
                row[name] += float(info[name])
            row["orders"] += info["order"] > 0
            row["max_orders"] += info["order"] == env.config.max_order
            row["order_units"] += info["order"]
            row["lost"] += info["lost_sales"]
            row["overflow"] += info["overflow"]
            done = terminated or truncated
        row["base_demand"] = float(source.get(key).demand[env.config.warmup_days:].mean())
        rows.append(row)
    return rows


def evaluate_seed(period: str, seed: int, models: Path, replay_dir: Path, settings: Path | None) -> pd.DataFrame:
    phase, replay_file, fit_days, train_stage, stage = PERIODS[period]
    replay = str(replay_dir / replay_file)
    cfg = _get_env_config("v2", replay, fit_days)
    train_source = _get_source(replay, train_stage)
    if settings is None:
        _, gbdt = GBDTShelfAwarePolicy.fit_tuned(train_source, cfg, seed=seed, **GBDT_FIT)
    else:
        recorded = json.loads(settings.read_text())["results"]["v2"][stage]["per_seed_final"]
        row, = (r for r in recorded if r["model"] == "ml_gbdt_shelf_aware" and r["seed"] == seed)
        gbdt = fit_selected_gbdt(train_source, cfg, seed, row)
    rl = partial(greedy_action, *load_policy(models / phase / "v2" / f"rloo_ppo_seed{seed}.pt"))
    source = _get_source(replay, stage)
    env = InventoryEnv(source, config=cfg, diagnostics=True)
    keys = _get_eval_keys(replay, stage)
    frames = [pd.DataFrame(rollout(env, source, keys, policy, EVAL["eval_seed"])).assign(policy=name)
              for name, policy in (("rl", rl), ("gbdt", gbdt))]
    env.close()
    return pd.concat(frames).assign(period=period, seed=seed)


def per_seed(cases: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Seed-level summaries; orders and units are per 14-day episode."""
    g = cases.groupby(["period", "policy", "seed", *by], observed=True)
    sums = g[["orders", "order_units", "position_sum", "decision_days"]].sum()
    out = g[["total_cost", *COSTS, "orders", "lost", "overflow"]].mean()
    out["n"] = g.size()
    out["order_size"] = sums.order_units / sums.orders
    out["position"] = sums.position_sum / sums.decision_days
    return out


def diff(seed_table: pd.DataFrame, period: str, column: str, **level) -> str:
    rl = seed_table.xs(("rl", period, *level.values()), level=("policy", "period", *level))[column]
    gbdt = seed_table.xs(("gbdt", period, *level.values()), level=("policy", "period", *level))[column]
    r = welch_interval(list(rl), list(gbdt))
    return f"{r['diff']:+.1f} [{r['ci_low']:+.1f}, {r['ci_high']:+.1f}]"


def print_tables(cases: pd.DataFrame) -> None:
    n_cases = cases.groupby(["period", "policy", "seed"]).size().iloc[0]
    cases["bin"] = pd.cut(cases.base_demand, BIN_EDGES, labels=BIN_LABELS)

    by_bin = per_seed(cases, ["bin"])
    means = by_bin.groupby(["period", "bin", "policy"], observed=True).mean()
    print("## Ordering by base-demand bin (seed mean; RL / GBDT Shelf-Aware)")
    for period in cases.period.unique():
        print(f"\n### {period}\n\n| bin | n | orders/episode | units/order | position | overflow units "
              "| lost units | cost | RL - GBDT cost |")
        print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for b in BIN_LABELS:
            rl, gb = means.loc[(period, b, "rl")], means.loc[(period, b, "gbdt")]
            cells = [f"{rl[c]:.{d}f} / {gb[c]:.{d}f}" for c, d in
                     (("orders", 2), ("order_size", 1), ("position", 1), ("overflow", 2), ("lost", 1),
                      ("total_cost", 1))]
            print(f"| {b} | {rl.n:.0f} | " + " | ".join(cells) + f" | {diff(by_bin, period, 'total_cost', bin=b)} |")

    overall = per_seed(cases, [])
    print("\n## Cost components per episode (seed mean, RL - GBDT Welch 95%)")
    for period in cases.period.unique():
        print(f"\n### {period}\n\n| component | RL | GBDT | RL - GBDT |")
        print("| --- | --- | --- | --- |")
        for c in ["total_cost", *COSTS, "orders", "lost", "overflow"]:
            rl = overall.xs(("rl", period), level=("policy", "period"))[c].mean()
            gb = overall.xs(("gbdt", period), level=("policy", "period"))[c].mean()
            print(f"| {c} | {rl:.1f} | {gb:.1f} | {diff(overall, period, c)} |")

    # Contribution of each bin to the all-scenario mean: bin sum / number of scenarios.
    contrib = by_bin.total_cost * by_bin.n / n_cases
    high = (contrib.index.get_level_values("bin") == ">30")
    parts = {">30": contrib[high], "<=30": contrib[~high]}
    print("\n## Contribution to the all-scenario RL - GBDT mean cost (Welch 95%)")
    for period in cases.period.unique():
        share = (cases[cases.period == period].base_demand > 30).mean()
        cells = [f"{name}: {diff(part.groupby(['period', 'policy', 'seed']).sum().to_frame('cost'), period, 'cost')}"
                 for name, part in parts.items()]
        print(f"{period} (share of scenarios > 30: {share:.3f}) " + ", ".join(cells))

    if "future" in set(cases.period):
        high = cases[(cases.period == "future") & (cases.base_demand > 30)]
        totals = high.groupby("policy")[["max_orders", "decision_days", "orders"]].sum()
        print("\n## High-demand order cap (future, base demand > 30)\n")
        print("| Policy | Orders of 40 | Eligible decision days | Share at cap | Nonzero orders |")
        print("| --- | ---: | ---: | ---: | ---: |")
        for key, name in (("rl", "RLOO-PPO"), ("gbdt", "GBDT Shelf-Aware")):
            row = totals.loc[key]
            print(f"| {name} | {row.max_orders:.0f} | {row.decision_days:.0f} | "
                  f"{row.max_orders / row.decision_days:.1%} | {row.orders:.0f} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, default=Path("runs/final_models_750/models"))
    parser.add_argument("--replay-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--workers", type=int, default=10)
    # The GitHub Release holds only refit_70 models, which cover the future period.
    parser.add_argument("--periods", nargs="+", choices=list(PERIODS), default=["validation", "future"])
    parser.add_argument("--selected-settings", type=Path, help="Campaign results JSON with selected GBDT settings for the requested periods")
    parser.add_argument("--case-output", type=Path, help="Optional per-scenario CSV (.csv.gz for gzip)")
    args = parser.parse_args()

    jobs = [(period, seed) for period in args.periods for seed in SEEDS]
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(EVAL,)) as pool:
        frames = pool.map(evaluate_seed, *zip(*jobs), [args.models] * len(jobs), [args.replay_dir] * len(jobs),
                          [args.selected_settings] * len(jobs))
        cases = pd.concat(list(frames), ignore_index=True)
    if args.case_output:
        columns = ["period", "policy", "seed", "store_id", "product_id", "start_day", "total_cost",
                   "base_demand", "decision_days", "orders", "max_orders"]
        cases[columns].to_csv(args.case_output, index=False)
    print_tables(cases)


if __name__ == "__main__":
    main()
