"""Plot the final validation cost of a hyperparameter sweep (scripts/sweep_rl_hparams.py)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1-4 of a CVD-checked palette. Markers give a colour-free second encoding;
# the README table carries the exact values.
SERIES_STYLE = [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^"), ("#f2a600", "D")]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
DODGE = 0.035  # log-scale x offset between series so the interval bars do not overlap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_json", type=Path)
    parser.add_argument("--reference-cost", type=float, help="Horizontal reference, e.g. a baseline's cost")
    parser.add_argument("--reference-label", default="GBDT Shelf-Aware")
    parser.add_argument("--algo", default="rloo_ppo", help="Algorithm to plot when the sweep holds several")
    parser.add_argument("--selected", nargs=2, type=float, metavar=("LR", "GROUP"),
                        help="Setting used in the campaign (default: the sweep's base setting)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    sweep = json.loads(args.sweep_json.read_text(encoding="utf-8"))
    updates = sweep["config"]["updates"]
    final = [p for p in sweep["summary"]
             if p["collections"] == updates and p.get("algo", args.algo) == args.algo]
    learning_rates = sorted({p["learning_rate"] for p in final})
    group_sizes = sorted({p["group_size"] for p in final})
    default = ((args.selected[0], int(args.selected[1])) if args.selected
               else (sweep["config"]["learning_rate"], sweep["config"]["group_size"]))
    if len(group_sizes) > len(SERIES_STYLE):
        raise SystemExit(f"{len(group_sizes)} group sizes but only {len(SERIES_STYLE)} series styles")

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    for index, ((color, marker), group) in enumerate(zip(SERIES_STYLE, group_sizes)):
        points = sorted((p for p in final if p["group_size"] == group), key=lambda p: p["learning_rate"])
        shift = 10 ** (DODGE * (index - (len(group_sizes) - 1) / 2))
        x = [p["learning_rate"] * shift for p in points]
        y = [p["mean"] for p in points]
        err = [[p["mean"] - p["ci_low"] for p in points], [p["ci_high"] - p["mean"] for p in points]]
        ax.errorbar(x, y, yerr=err, color=color, marker=marker, markersize=6, linewidth=2,
                    capsize=3, elinewidth=1, label=f"group size {group}")
        for p in points:
            if (p["learning_rate"], group) == default:
                marked = (p["learning_rate"] * shift, p["mean"])
                ax.scatter(*marked, s=180, facecolors="none", edgecolors=TEXT, linewidths=1.2)
                ax.annotate("campaign setting", marked, xytext=(-12, -16),
                            textcoords="offset points", ha="right", fontsize=8, color=TEXT)

    if args.reference_cost is not None:
        ax.axhline(args.reference_cost, color=MUTED, linestyle="--", linewidth=1)
        ax.annotate(f"{args.reference_label} {args.reference_cost:.1f}", (1, args.reference_cost),
                    xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
                    ha="right", fontsize=8, color=MUTED)

    ax.set_xscale("log")
    ax.set_xticks(learning_rates, [f"{lr:g}" for lr in learning_rates])
    ax.minorticks_off()
    ax.set_xlim(learning_rates[0] / 1.4, learning_rates[-1] * 1.4)
    ax.set_xlabel("Learning rate", color=TEXT)
    ax.set_ylabel(f"Validation cost at {updates} collections (lower is better)", color=TEXT)
    ax.set_title(f"{args.algo.upper().replace('_', '-')} on {sweep['config']['preset']}: mean of "
                 f"{len(sweep['config']['seeds'])} seeds, 95% t-interval", fontsize=10, color=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=len(group_sizes))
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
