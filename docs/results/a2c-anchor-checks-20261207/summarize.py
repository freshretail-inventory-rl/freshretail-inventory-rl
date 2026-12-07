"""Tables for the full-batch A2C rerun and the hurdle-anchor ablation (2026-12-07).

Run from the repository root:
    PYTHONPATH=. python docs/results/a2c-anchor-checks-20261207/summarize.py
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from scripts.seed_confidence_intervals import welch_interval

HERE = Path(__file__).parent
ARCHIVE = HERE.parent / "campaigns" / "campaign_results_20261204.zip"
OFFICIAL = "optimized_rl_campaign_20261204/"
FINAL = 750
CHECKPOINTS = (50, 150, 300, 500, 750)
COST_PARTS = ("holding", "shortage", "spoilage", "order", "promo", "overflow")


def read_rows(source: Path | str) -> list[dict]:
    if isinstance(source, Path):
        return list(csv.DictReader(source.open(newline="", encoding="utf-8")))
    with zipfile.ZipFile(ARCHIVE) as archive:
        return list(csv.DictReader(io.TextIOWrapper(archive.open(source), encoding="utf-8")))


def by_seed(rows: list[dict], preset: str, model: str, collections: int, field: str = "mean_cost") -> list[float]:
    return [float(r[field]) for r in rows if r["phase"] == "validation_49" and r["stage"] == "validation"
            and r["preset"] == preset and r["model"] == model and int(r["collections"]) == collections]


def baseline(rows: list[dict], preset: str, model: str) -> list[float]:
    return by_seed(rows, preset, model, 0)


def fmt(values: list[float]) -> str:
    return f"{mean(values):.2f} ± {stdev(values):.2f}" if len(values) > 1 else f"{mean(values):.2f}"


def fmt_diff(values: list[float], reference: list[float]) -> str:
    w = welch_interval(values, reference)
    return f"{w['diff']:+.1f} [{w['ci_low']:+.1f}, {w['ci_high']:+.1f}]"


def telemetry(path: Path, preset: str, model: str) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["curves"][preset][model]


def environment_check(official: list[dict], here: list[dict]) -> None:
    print("## Same policies, this environment vs the 2026-12-04 campaign (validation, mean over seeds)")
    print("| preset | policy | this environment | 2026-12-04 |")
    for preset in ("v0", "v1", "v2"):
        for model in ("hindsight_oracle", "capped_base_stock", "perishable_cbs", "ml_gbdt_shelf_aware"):
            print(f"| {preset} | {model} | {mean(baseline(here, preset, model)):.2f} "
                  f"| {mean(baseline(official, preset, model)):.2f} |")


def a2c_tables(official: list[dict], fixed: list[dict], old: list[dict]) -> None:
    print("\n## A2C validation cost at 750 collections (mean ± seed SD)")
    print("| preset | 2026-12-04 A2C (2 epochs, M5) | old A2C rerun here | full-batch A2C here "
          "| full-batch - old (Welch 95%) | basic CBS here | GBDT Shelf-Aware here |")
    for preset in ("v0", "v1", "v2"):
        new = by_seed(fixed, preset, "rl_a2c", FINAL)
        rerun = by_seed(old, preset, "rl_a2c", FINAL)
        print(f"| {preset} | {fmt(by_seed(official, preset, 'rl_a2c', FINAL))} | {fmt(rerun) if rerun else '-'} "
              f"| {fmt(new)} | {fmt_diff(new, rerun) if rerun else '-'} "
              f"| {fmt(baseline(fixed, preset, 'capped_base_stock'))} "
              f"| {fmt(baseline(fixed, preset, 'ml_gbdt_shelf_aware'))} |")

    print("\n## A2C validation cost by collections (mean over seeds)")
    print("| run | preset | " + " | ".join(str(c) for c in CHECKPOINTS) + " |")
    for name, rows, presets in (("full-batch", fixed, ("v0", "v1", "v2")), ("old rerun", old, ("v2",))):
        for preset in presets:
            cells = " | ".join(f"{mean(by_seed(rows, preset, 'rl_a2c', c)):.1f}" for c in CHECKPOINTS)
            print(f"| {name} | {preset} | {cells} |")

    print("\n## v2 A2C training telemetry (seed mean): first step, minimum, last step")
    print("| run | entropy | rollout promo rate | explained variance | rollout cost |")
    for name, path in (("full-batch", HERE / "a2c_fullbatch" / "telemetry_curves.json"),
                       ("old rerun", HERE / "a2c_old_rerun" / "telemetry_curves.json")):
        pts = telemetry(path, "v2", "rl_a2c")
        cells = []
        for key in ("entropy", "rollout_promo_rate", "explained_variance", "rollout_mean_cost"):
            values = [p[f"{key}_mean"] for p in pts]
            cells.append(f"{values[0]:.3f} / {min(values):.3f} / {values[-1]:.3f}")
        print(f"| {name} | " + " | ".join(cells) + " |")

    print("\n## v2 A2C behaviour at 750 collections (validation, seed mean)")
    print("| run | promo rate | order rate | fill rate |")
    for name, rows in (("full-batch", fixed), ("old rerun", old)):
        cells = [f"{mean(by_seed(rows, 'v2', 'rl_a2c', FINAL, k)):.3f}" for k in ("promo_rate", "order_rate", "fill_rate")]
        print(f"| {name} | " + " | ".join(cells) + " |")


def anchor_tables(on: list[dict], off: list[dict], fixed: list[dict], official: list[dict]) -> None:
    with_anchor = by_seed(on, "v2", "rl_rloo_ppo", FINAL)
    without = by_seed(off, "v2", "rl_rloo_ppo", FINAL)
    sa = baseline(fixed, "v2", "ml_gbdt_shelf_aware")
    print("\n## v2 RLOO-PPO with and without the heuristic anchor (validation, 750 collections)")
    print("| policy | mean ± seed SD | - with anchor (Welch 95%) | - GBDT Shelf-Aware here (Welch 95%) |")
    print(f"| RLOO-PPO, anchor (2026-12-04, M5) | {fmt(by_seed(official, 'v2', 'rl_rloo_ppo', FINAL))} | - | - |")
    print(f"| RLOO-PPO, anchor (here) | {fmt(with_anchor)} | - | {fmt_diff(with_anchor, sa)} |")
    print(f"| RLOO-PPO, no anchor (here) | {fmt(without)} | {fmt_diff(without, with_anchor)} | {fmt_diff(without, sa)} |")
    print(f"| GBDT Shelf-Aware (here) | {fmt(sa)} | - | - |")
    print(f"| basic CBS (here) | {fmt(baseline(fixed, 'v2', 'capped_base_stock'))} | - | - |")

    print("\n## v2 RLOO-PPO validation cost by collections (mean ± seed SD)")
    print("| run | " + " | ".join(str(c) for c in CHECKPOINTS) + " |")
    for name, rows in (("anchor", on), ("no anchor", off)):
        print(f"| {name} | " + " | ".join(fmt(by_seed(rows, 'v2', 'rl_rloo_ppo', c)) for c in CHECKPOINTS) + " |")

    print("\n## v2 cost components at 750 collections (validation, seed mean)")
    print("| policy | " + " | ".join(COST_PARTS) + " | order rate | promo rate | fill rate |")
    for name, rows, model, cols in (("RLOO-PPO, anchor", on, "rl_rloo_ppo", FINAL),
                                    ("RLOO-PPO, no anchor", off, "rl_rloo_ppo", FINAL),
                                    ("GBDT Shelf-Aware", fixed, "ml_gbdt_shelf_aware", 0)):
        parts = [f"{mean(by_seed(rows, 'v2', model, cols, f'mean_{p}_cost')):.1f}" for p in COST_PARTS]
        rates = [f"{mean(by_seed(rows, 'v2', model, cols, k)):.3f}" for k in ("order_rate", "promo_rate", "fill_rate")]
        print(f"| {name} | " + " | ".join(parts + rates) + " |")


def main() -> None:
    official = read_rows(OFFICIAL + "all_trials.csv")
    fixed = read_rows(HERE / "a2c_fullbatch" / "all_trials.csv")
    old = read_rows(HERE / "a2c_old_rerun" / "all_trials.csv")
    on = read_rows(HERE / "anchor_on" / "all_trials.csv")
    off = read_rows(HERE / "anchor_off" / "all_trials.csv")
    environment_check(official, fixed)
    a2c_tables(official, fixed, old)
    anchor_tables(on, off, fixed, official)


if __name__ == "__main__":
    main()
