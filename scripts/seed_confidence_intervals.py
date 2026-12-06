"""95% t-intervals over training seeds for a campaign's all_trials.csv.

Each seed's mean cost over the shared evaluation cases is one sample. The interval for a
difference uses Welch's t-test, because the seeds of two policies are independent runs.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scipy import stats


def seed_interval(costs: list[float]) -> dict:
    ci = stats.ttest_1samp(costs, 0.0).confidence_interval()
    return {"n": len(costs), "mean": mean(costs), "ci_low": float(ci.low), "ci_high": float(ci.high)}


def welch_interval(costs: list[float], reference_costs: list[float]) -> dict:
    """Interval for mean(costs) - mean(reference_costs)."""
    test = stats.ttest_ind(costs, reference_costs, equal_var=False)
    ci = test.confidence_interval()
    return {"diff": mean(costs) - mean(reference_costs), "ci_low": float(ci.low),
            "ci_high": float(ci.high), "df": float(test.df), "p_value": float(test.pvalue)}


def load_final_costs(path: Path, updates: int) -> dict:
    """{(phase, preset, stage, model): {seed: mean_cost}} for trained policies at the final budget
    and for fixed baselines, which are stored with collections = 0."""
    costs = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["collections"]) in (0, updates):
                key = (row["phase"], row["preset"], row["stage"], row["model"])
                costs[key][int(row["seed"])] = float(row["mean_cost"])
    return costs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dir", type=Path, help="Output directory of run_local_campaign.py")
    parser.add_argument("--reference", default="ml_gbdt_shelf_aware")
    parser.add_argument("--models", nargs="+", default=["rl_rloo_ppo", "rl_grpo"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    meta = json.loads((args.campaign_dir / "validation_49_results.json").read_text(encoding="utf-8"))
    costs = load_final_costs(args.campaign_dir / "all_trials.csv", meta["updates"])

    print(f"preset stage model: mean cost vs {args.reference}, model - reference [95% Welch CI], p")
    report = []
    for (phase, preset, stage, model), by_seed in sorted(costs.items()):
        reference = costs.get((phase, preset, stage, args.reference), {})
        if model not in args.models or len(by_seed) < 2 or len(reference) < 2:
            continue
        model_costs, reference_costs = list(by_seed.values()), list(reference.values())
        model_ci = seed_interval(model_costs)
        reference_ci = seed_interval(reference_costs)
        diff = welch_interval(model_costs, reference_costs)
        report.append({"phase": phase, "preset": preset, "stage": stage, "model": model,
                       "reference": args.reference, "model_ci": model_ci,
                       "reference_ci": reference_ci, "difference": diff})
        print(f"{preset} {stage:<10} {model:<12} {model_ci['mean']:8.2f} vs {reference_ci['mean']:8.2f}  "
              f"{diff['diff']:7.2f} [{diff['ci_low']:7.2f}, {diff['ci_high']:7.2f}]  p={diff['p_value']:.4f}")
    if not report:
        raise SystemExit(f"No {args.models} vs {args.reference} pairs with at least 2 seeds each.")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
