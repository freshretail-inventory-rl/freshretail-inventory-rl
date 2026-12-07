"""Forest plot of RL - GBDT Shelf-Aware cost differences (Welch 95% over training seeds 42-46).

Values come from docs/results/reproduction-20261206/README.md (seed 95% 신뢰구간 table).
Run from the repository root:
    python docs/report/plot_seed_ci.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

# (preset, period) -> {algorithm: (difference, ci_low, ci_high)}
ROWS = [
    ("v2", "검증 기간", {"RLOO-PPO": (-37.9, -47.4, -28.4), "GRPO": (-27.6, -36.8, -18.4)}),
    ("v2", "미래 기간", {"RLOO-PPO": (-18.4, -36.4, -0.4), "GRPO": (-9.8, -18.9, -0.6)}),
    ("v2", "새 매장", {"RLOO-PPO": (-32.4, -50.7, -14.1), "GRPO": (-19.3, -28.3, -10.4)}),
    ("v1", "검증 기간", {"RLOO-PPO": (-26.4, -39.0, -13.8), "GRPO": (-18.2, -27.6, -8.8)}),
    ("v1", "미래 기간", {"RLOO-PPO": (-16.4, -25.3, -7.5), "GRPO": (-13.9, -23.6, -4.1)}),
    ("v1", "새 매장", {"RLOO-PPO": (-23.0, -32.0, -13.9), "GRPO": (-21.8, -30.8, -12.9)}),
    ("v0", "검증 기간", {"RLOO-PPO": (9.2, 3.7, 14.7), "GRPO": (4.8, -0.9, 10.6)}),
    ("v0", "미래 기간", {"RLOO-PPO": (2.2, -3.3, 7.7), "GRPO": (-6.7, -10.1, -3.2)}),
    ("v0", "새 매장", {"RLOO-PPO": (5.4, -5.6, 16.3), "GRPO": (-1.9, -12.9, 9.0)}),
]
STYLE = {"RLOO-PPO": ("#D96C1E", "o", -0.15), "GRPO": ("#F0A46A", "s", 0.15)}


def main() -> None:
    plt.rcParams.update({"font.family": "Noto Sans KR", "font.size": 12, "axes.unicode_minus": True})
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for i, (_, _, algos) in enumerate(ROWS):
        for name, (diff, low, high) in algos.items():
            color, marker, offset = STYLE[name]
            ax.errorbar(diff, i + offset, xerr=[[diff - low], [high - diff]], fmt=marker, color=color,
                        markersize=5, capsize=3, linewidth=1.4, label=name if i == 0 else None)
    ax.axvline(0, color="0.35", linestyle="--", linewidth=1)
    for boundary in (2.5, 5.5):
        ax.axhline(boundary, color="0.85", linewidth=0.8)
    ax.set_yticks(range(len(ROWS)), [f"{preset} {period}" for preset, period, _ in ROWS])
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
