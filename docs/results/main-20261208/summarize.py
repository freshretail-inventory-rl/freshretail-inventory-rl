"""Print every table of the 2026-12-08 main campaign and its checks (README.md, report deck).

Run from the repository root:
    PYTHONPATH=. python docs/results/main-20261208/summarize.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, stdev

from scripts.seed_confidence_intervals import load_final_costs, welch_interval

HERE = Path(__file__).parent
ALGOS = ["rl_grpo", "rl_rloo_ppo", "rl_ppo_gae", "rl_ppo_mc", "rl_dqn", "rl_a2c"]
PG = ALGOS[:4]
PRESETS = ("v0", "v1", "v2")
STAGES = {"validation": "validation_49", "final": "refit_70", "unseen": "refit_70", "unseen_val": "refit_70"}
LADDER = ["v0", "S1_noise", "S2a_fixed_cost", "S2b_capacity", "S2_batch_cap", "v1", "v2"]
GBDT = "ml_gbdt_shelf_aware"
COMPONENTS = ["mean_shortage_cost", "mean_holding_cost", "mean_spoilage_cost", "mean_order_cost",
              "mean_overflow_cost", "mean_promo_cost"]


def fmt(result: dict) -> str:
    return f"{result['diff']:+.1f} [{result['ci_low']:+.1f}, {result['ci_high']:+.1f}]"


def msd(values: list[float]) -> str:
    return f"{mean(values):.2f} ({stdev(values):.2f})" if len(values) > 1 else f"{values[0]:.2f}"


def costs(table: dict, preset: str, stage: str, model: str, phase: str | None = None) -> list[float]:
    phase = phase or ("ablation_49" if preset not in PRESETS else STAGES[stage])
    return list(table[phase, preset, stage, model].values())


def best_rl(table: dict, preset: str) -> str:
    """Best RL per preset is the lowest validation mean; never chosen on test periods."""
    return min(ALGOS, key=lambda algo: mean(costs(table, preset, "validation", algo)))


def tuned_heuristic() -> dict:
    tuned = {}
    for row in json.loads((HERE / "cbs_tuned.json").read_text())["rows"]:
        if row["model"].endswith("_tuned"):
            key = row["preset"], row["stage"]
            tuned[key] = min(tuned.get(key, float("inf")), row["mean_cost"])
    return tuned


def main_table(base: dict) -> None:
    tuned = tuned_heuristic()
    print("## Main table: mean cost over 512 scenarios (training-seed mean (SD))")
    print("| preset | stage | Oracle | best RL | RL mean (SD) | GBDT SA (SD) | tuned heuristic | base CBS "
          "| saving vs GBDT SA | saving vs tuned |")
    for preset in PRESETS:
        best = best_rl(base, preset)
        for stage in STAGES:
            rl, sa = costs(base, preset, stage, best), costs(base, preset, stage, GBDT)
            oracle = costs(base, preset, stage, "hindsight_oracle")[0]
            cbs = costs(base, preset, stage, "capped_base_stock")[0]
            heur = tuned.get((preset, stage))
            heur_s = f"{heur:.2f}" if heur else "-"
            save_h = f"{(heur - mean(rl)) / heur:.1%}" if heur else "-"
            print(f"| {preset} | {stage} | {oracle:.2f} | {best} | {msd(rl)} | {msd(sa)} | {heur_s} | {cbs:.2f} "
                  f"| {(mean(sa) - mean(rl)) / mean(sa):.1%} | {save_h} |")


def all_algos(base: dict) -> None:
    print("\n## Every policy: mean (SD); RL - GBDT SA (Welch 95%, no multiplicity correction)")
    for preset in PRESETS:
        for stage in STAGES:
            print(f"\n### {preset} {stage}\n| model | mean (SD) | - GBDT SA |")
            sa = costs(base, preset, stage, GBDT)
            for model in ALGOS + [GBDT, "ml_gbdt_tuned", "ml_gbdt_newsvendor", "capped_base_stock",
                                  "perishable_cbs", "hindsight_oracle"]:
                c = costs(base, preset, stage, model)
                diff = fmt(welch_interval(c, sa)) if model in ALGOS else ""
                print(f"| {model} | {msd(c)} | {diff} |")


def ladder(base: dict) -> None:
    print("\n## Factor ablation (validation, 5 seeds each)")
    print("| stage | best RL | RL mean | GBDT SA | best RL - GBDT SA | RLOO-PPO - GBDT SA | GRPO - GBDT SA |")
    for preset in LADDER:
        best = best_rl(base, preset)
        sa = costs(base, preset, "validation", GBDT)
        row = [fmt(welch_interval(costs(base, preset, "validation", m), sa)) for m in (best, "rl_rloo_ppo", "rl_grpo")]
        print(f"| {preset} | {best} | {mean(costs(base, preset, 'validation', best)):.2f} | {mean(sa):.2f} | "
              + " | ".join(row) + " |")


def components(rows: list[dict]) -> None:
    print("\n## v2 cost components per episode (seed mean), Oracle and best RL")
    for stage in ("validation", "final"):
        print(f"\n### {stage}\n| model | total | " + " | ".join(c[5:-5] for c in COMPONENTS) + " | order_rate | promo_rate |")
        for model in ("hindsight_oracle", "rl_rloo_ppo", GBDT):
            sel = [r for r in rows if (r["phase"], r["preset"], r["stage"], r["model"]) == (STAGES[stage], "v2", stage, model)
                   and int(r["collections"]) in (0, 750)]
            vals = [mean(float(r[c]) for r in sel) for c in ["mean_cost", *COMPONENTS, "order_rate", "promo_rate"]]
            print(f"| {model} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")


def budget(base: dict, long: dict) -> None:
    print("\n## 1500 - 750 collections, validation mean (SD) and Welch 95%")
    print("| preset | algo | 750 | 1500 | 1500 - 750 | change |")
    changes = []
    for preset in PRESETS:
        for algo in ALGOS:
            a, b = costs(base, preset, "validation", algo), costs(long, preset, "validation", algo)
            change = mean(b) / mean(a) - 1
            if algo in PG:
                changes.append(change)
            print(f"| {preset} | {algo} | {msd(a)} | {msd(b)} | {fmt(welch_interval(b, a))} | {change:+.1%} |")
    print(f"policy gradient mean change: {mean(changes):+.1%}, decreases {sum(c < 0 for c in changes)}/{len(changes)}")
    for preset in PRESETS:
        order = sorted(ALGOS, key=lambda algo: mean(costs(long, preset, "validation", algo)))
        print(f"1500 ranking {preset}: {order}")
    print("\n| preset | stage | budget | best RL | RL - GBDT SA |")
    for preset in PRESETS:
        for name, table in (("750", base), ("1500", long)):
            best = best_rl(table, preset)
            for stage in STAGES:
                diff = welch_interval(costs(table, preset, stage, best), costs(table, preset, stage, GBDT))
                print(f"| {preset} | {stage} | {name} | {best} | {fmt(diff)} |")


def seed_sensitivity(base: dict) -> None:
    """Seeds 47-56 were planned after the first five; the main table keeps seeds 42-46."""
    extra = load_final_costs(HERE / "extra_seeds_v2_trials.csv", 750)
    print("\n## v2 RLOO-PPO - GBDT Shelf-Aware, 5 vs 15 training seeds (Welch 95%)")
    print("| stage | 5 seeds | 15 seeds | GBDT SA 42-46 vs 47-56 | RLOO-PPO 42-46 vs 47-56 |")
    for stage in STAGES:
        five = [costs(base, "v2", stage, m) for m in ("rl_rloo_ppo", GBDT)]
        ten = [costs(extra, "v2", stage, m) for m in ("rl_rloo_ppo", GBDT)]
        fifteen = [a + b for a, b in zip(five, ten)]
        print(f"| {stage} | {fmt(welch_interval(*five))} | {fmt(welch_interval(*fifteen))} "
              f"| {mean(five[1]):.1f} vs {mean(ten[1]):.1f} | {mean(five[0]):.1f} vs {mean(ten[0]):.1f} |")


def supplementary(base: dict) -> None:
    supp = load_final_costs(HERE / "supplementary_trials.csv", 750)
    print("\n## Promotion-assumption sensitivity (v2 validation, 5 seeds)")
    print("| setting | Oracle | base CBS | GBDT SA | RLOO-PPO | RLOO-PPO - GBDT SA |")
    settings = [("v2 (campaign)", base, "v2", None)] + [
        (preset, supp, preset, "promo_sensitivity_49")
        for preset in ("v2_lift_x0.5", "v2_lift_x1.5", "v2_atten_0", "v2_atten_1")]
    for label, table, preset, phase in settings:
        oracle, cbs, gbdt, rl = (costs(table, preset, "validation", m, phase=phase)
                                 for m in ("hindsight_oracle", "capped_base_stock", GBDT, "rl_rloo_ppo"))
        print(f"| {label} | {oracle[0]:.2f} | {cbs[0]:.2f} | {msd(gbdt)} | {msd(rl)} | {fmt(welch_interval(rl, gbdt))} |")
    print("\n## Architecture and CRN checks (v2 validation, 5 seeds; variant - campaign setting)")
    print("| variant | variant mean (SD) | campaign mean (SD) | variant - campaign | variant - GBDT SA |")
    sa = costs(base, "v2", "validation", GBDT)
    for phase, model, ref in (("arch_ablation_49", "rl_rloo_ppo_no_anchor", "rl_rloo_ppo"),
                              ("crn_ablation_49", "rl_rloo_ppo_no_crn", "rl_rloo_ppo"),
                              ("crn_ablation_49", "rl_grpo_no_crn", "rl_grpo")):
        var, camp = costs(supp, "v2", "validation", model, phase=phase), costs(base, "v2", "validation", ref)
        print(f"| {model} | {msd(var)} | {msd(camp)} | {fmt(welch_interval(var, camp))} | {fmt(welch_interval(var, sa))} |")


def hparams() -> None:
    summary = json.loads((HERE / "hparam_sweep_summary.json").read_text())["summary"]
    final = [s for s in summary if s["collections"] == 750]
    print("\n## Hyperparameter sweep (v2 validation, 750 collections, seeds 42-44)")
    print("| algo | lr | group | epochs | mean | SD |")
    for s in sorted(final, key=lambda s: (s["algo"], s["mean"])):
        print(f"| {s['algo']} | {s['learning_rate']:g} | {s['group_size']} | {s['epochs']} | {s['mean']:.2f} "
              f"| {s['std_cost']:.2f} |")


def telemetry() -> None:
    curves = json.loads((HERE / "validation_49_results.json").read_text())["results"]
    print("\n## Validation learning curves (mean cost by collections)")
    for preset in PRESETS:
        for algo in ALGOS:
            pts = sorted(curves[preset]["validation"]["learning_curves"][algo], key=lambda p: p["collections"])
            print(f"{preset} {algo}: " + ", ".join(f"{p['collections']}:{p['mean_cost']:.1f}" for p in pts))


if __name__ == "__main__":
    base, long = load_final_costs(HERE / "all_trials.csv", 750), load_final_costs(HERE / "budget_1500_trials.csv", 1500)
    with (HERE / "all_trials.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    main_table(base)
    all_algos(base)
    ladder(base)
    components(rows)
    budget(base, long)
    seed_sensitivity(base)
    supplementary(base)
    hparams()
    telemetry()
