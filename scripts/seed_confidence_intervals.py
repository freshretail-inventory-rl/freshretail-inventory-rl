"""95% t-intervals over training seeds for a campaign's all_trials.csv.

Each seed's mean cost over the fixed evaluation cases is one sample. The interval for a
difference uses Welch's t-test, because the seeds of two methods are independent runs.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from scipy import stats


def seed_interval(costs: list[float]) -> dict:
    n = len(costs)
    half = stats.t.ppf(0.975, n - 1) * stdev(costs) / n**0.5
    return {"n": n, "mean": mean(costs), "ci_low": mean(costs) - half, "ci_high": mean(costs) + half}


def welch_interval(a: list[float], b: list[float]) -> dict:
    """Interval for mean(a) - mean(b)."""
    va, vb = stdev(a) ** 2 / len(a), stdev(b) ** 2 / len(b)
    se = (va + vb) ** 0.5
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    diff = mean(a) - mean(b)
    half = stats.t.ppf(0.975, df) * se
    return {"diff": diff, "ci_low": diff - half, "ci_high": diff + half, "df": df,
            "p_value": float(2 * stats.t.sf(abs(diff) / se, df))}


def load_final_costs(path: Path, updates: int) -> dict:
    """{(phase, preset, stage, model): {seed: mean_cost}} at the final budget or for fixed baselines."""
    costs = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["collections"]) in (0, updates):
                key = (row["phase"], row["preset"], row["stage"], row["model"])
                costs[key][int(row["seed"])] = float(row["mean_cost"])
    return costs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dir", type=Path)
    parser.add_argument("--updates", type=int, default=750)
    parser.add_argument("--reference", default="ml_gbdt_shelf_aware")
    parser.add_argument("--models", nargs="+", default=["rl_rloo_ppo", "rl_grpo"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    costs = load_final_costs(args.campaign_dir / "all_trials.csv", args.updates)
    report = []
    for (phase, preset, stage, model), by_seed in sorted(costs.items()):
        if model not in args.models or len(by_seed) < 2:
            continue
        ref = costs.get((phase, preset, stage, args.reference), {})
        if len(ref) < 2:
            continue
        a, b = list(by_seed.values()), list(ref.values())
        report.append({
            "phase": phase, "preset": preset, "stage": stage, "model": model,
            "reference": args.reference, "model_ci": seed_interval(a),
            "reference_ci": seed_interval(b), "difference": welch_interval(a, b),
        })
    for r in report:
        d = r["difference"]
        print(f"{r['preset']} {r['stage']:<10} {r['model']:<12} {r['model_ci']['mean']:8.2f} vs "
              f"{r['reference_ci']['mean']:8.2f}  diff {d['diff']:7.2f} "
              f"[{d['ci_low']:7.2f}, {d['ci_high']:7.2f}]  p={d['p_value']:.4f}")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    # Self-check: identical samples give a zero difference centred interval.
    same = welch_interval([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert abs(same["diff"]) < 1e-12 and same["ci_low"] < 0 < same["ci_high"]
    main()
