"""Forest plot of RL - GBDT Shelf-Aware cost differences (Welch 95% over training seeds 42-46).

Values come from docs/results/main-20261208/seed_ci_vs_gbdt_sa.json.
Run from the repository root:
    python docs/report/plot_seed_ci.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

SOURCE = Path(__file__).resolve().parents[1] / "results" / "main-20261208" / "seed_ci_vs_gbdt_sa.json"
PERIODS = {"validation": "검증 기간", "final": "미래 기간", "unseen": "새 매장", "unseen_val": "보류 매장"}
NAMES = {"rl_rloo_ppo": "RLOO-PPO", "rl_grpo": "GRPO"}


def load_rows() -> list:
    """[(preset, period, {algorithm: (difference, ci_low, ci_high)})] in v2, v1, v0 order."""
    by_key = {}
    for r in json.loads(SOURCE.read_text(encoding="utf-8")):
        if r["model"] in NAMES:
            d = r["difference"]
            by_key.setdefault((r["preset"], r["stage"]), {})[NAMES[r["model"]]] = (d["diff"], d["ci_low"], d["ci_high"])
    return [(preset, label, by_key[preset, stage]) for preset in ("v2", "v1", "v0") for stage, label in PERIODS.items()]


STYLE = {"RLOO-PPO": ("#D96C1E", "o", -0.15), "GRPO": ("#F0A46A", "s", 0.15)}


def main() -> None:
    rows = load_rows()
    fonts = font_manager.get_font_names()
    korean_font = "Noto Sans KR" if "Noto Sans KR" in fonts else "NanumGothic"
    plt.rcParams.update({"font.family": [korean_font, "DejaVu Sans"], "font.size": 12, "axes.unicode_minus": True})
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    for i, (_, _, algos) in enumerate(rows):
        for name, (diff, low, high) in algos.items():
            color, marker, offset = STYLE[name]
            ax.errorbar(diff, i + offset, xerr=[[diff - low], [high - diff]], fmt=marker, color=color,
                        markersize=5, markeredgecolor="#743E19", markeredgewidth=0.8,
                        capsize=3, linewidth=1.4, label=name if i == 0 else None)
    ax.axvline(0, color="0.35", linestyle="--", linewidth=1)
    for boundary in (len(PERIODS) - 0.5, 2 * len(PERIODS) - 0.5):
        ax.axhline(boundary, color="0.85", linewidth=0.8)
    ax.set_yticks(range(len(rows)), [f"{preset} {period}" for preset, period, _ in rows])
    ax.invert_yaxis()
    ax.set_xlabel("RL 비용 − GBDT Shelf-Aware 비용 (Welch 95% 구간)")
    ax.text(0.02, 0.01, "← RL 비용이 낮음", transform=ax.transAxes, fontsize=11, color="0.3")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = Path(__file__).with_name("fig_seed_ci.png")
    fig.savefig(out, dpi=300)
    print(out)


if __name__ == "__main__":
    main()
