"""Compare the 750- and 1500-collection campaigns, and the v2 RLOO-PPO 15-seed sensitivity check.

Run from the repository root:
    PYTHONPATH=. python docs/results/budget-1500-20261207/compare_budgets.py
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev

from scripts.seed_confidence_intervals import load_final_costs, seed_interval, welch_interval

HERE = Path(__file__).parent
BASE_CSV = HERE.parent / "reproduction-20261206" / "all_trials.csv"
LONG_CSV = HERE / "all_trials.csv"
EXTRA_SEEDS_CSV = HERE.parent / "reproduction-20261206" / "extra_seeds_v2_rloo_ppo.csv"
TUNED_JSON = HERE.parent / "cbs-tuning-20261206" / "cbs_tuned.json"

ALGOS = ["rl_grpo", "rl_rloo_ppo", "rl_ppo_gae", "rl_ppo_mc", "rl_dqn", "rl_a2c"]
STAGES = {"validation": "validation_49", "final": "refit_70", "unseen": "refit_70"}
GBDT = "ml_gbdt_shelf_aware"


def fmt(result: dict, center: str = "diff") -> str:
    return f"{result[center]:+.1f} [{result['ci_low']:+.1f}, {result['ci_high']:+.1f}]"


def costs(table: dict, preset: str, stage: str, model: str) -> list[float]:
    return list(table[STAGES[stage], preset, stage, model].values())


def budget_table(base: dict, long: dict) -> None:
    print("## 1500 - 750, mean cost per RL algorithm (Welch 95%)")
    for stage in STAGES:
        print(f"\n### {stage}\n| preset | algo | 750 mean (SD) | 1500 mean (SD) | 1500 - 750 |")
        for preset in ("v0", "v1", "v2"):
            for algo in ALGOS:
                a, b = costs(base, preset, stage, algo), costs(long, preset, stage, algo)
                print(f"| {preset} | {algo} | {mean(a):.1f} ({stdev(a):.1f}) | {mean(b):.1f} ({stdev(b):.1f}) "
                      f"| {fmt(welch_interval(b, a))} |")


def best_rl_table(base: dict, long: dict) -> None:
    """Best RL per preset is the lowest validation mean of that budget; never chosen on test periods."""
    tuned = {}
    for row in json.loads(TUNED_JSON.read_text())["rows"]:
        if row["model"].endswith("_tuned"):
            key = row["preset"], row["stage"]
            tuned[key] = min(tuned.get(key, float("inf")), row["mean_cost"])
    print("\n## Best RL - GBDT Shelf-Aware (Welch 95%) and - strongest tuned heuristic (t 95%)")
    print("| preset | stage | budget | best RL | RL mean | RL - GBDT SA | RL - tuned heuristic |")
    for preset in ("v0", "v1", "v2"):
        for budget, table in (("750", base), ("1500", long)):
            best = min(ALGOS, key=lambda algo: mean(costs(table, preset, "validation", algo)))
            for stage in STAGES:
                rl = costs(table, preset, stage, best)
                vs_heuristic = seed_interval([c - tuned[preset, stage] for c in rl])
                print(f"| {preset} | {stage} | {budget} | {best} | {mean(rl):.1f} "
                      f"| {fmt(welch_interval(rl, costs(table, preset, stage, GBDT)))} | {fmt(vs_heuristic, center="mean")} |")


def seed_sensitivity(base: dict) -> None:
    """v2 RLOO-PPO - GBDT SA with seeds 42-46 against 42-56 (seeds 47-56 were added after seeing 42-46)."""
    extra = load_final_costs(EXTRA_SEEDS_CSV, 750)
    print("\n## v2 RLOO-PPO - GBDT Shelf-Aware, 5 vs 15 training seeds (Welch 95%)")
    print("| stage | 5 seeds | 15 seeds |")
    for stage in STAGES:
        five = [costs(base, "v2", stage, model) for model in ("rl_rloo_ppo", GBDT)]
        fifteen = [a + costs(extra, "v2", stage, model) for a, model in zip(five, ("rl_rloo_ppo", GBDT))]
        print(f"| {stage} | {fmt(welch_interval(*five))} | {fmt(welch_interval(*fifteen))} |")


if __name__ == "__main__":
    base, long = load_final_costs(BASE_CSV, 750), load_final_costs(LONG_CSV, 1500)
    budget_table(base, long)
    best_rl_table(base, long)
    seed_sensitivity(base)
