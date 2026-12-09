"""Plot the six RL policies' costs relative to GBDT Shelf-Aware on the v2 held-out stores.

The Welch 95% intervals vary the five training seeds (42–46) on the fixed 78–91 day scenarios.
Run from the repository root:
    python docs/report/plot_seed_ci.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MultipleLocator

SOURCE = Path(__file__).resolve().parents[1] / "results" / "main-20261208" / "seed_ci_vs_gbdt_sa.json"
POLICIES = {
    "rl_rloo_ppo": ("RLOO-PPO", "#D96C1E"),
    "rl_grpo": ("GRPO", "#F0A46A"),
    "rl_ppo_mc": ("PPO-MC", "#1E4D3A"),
    "rl_ppo_gae": ("PPO-GAE", "#4C9A5E"),
    "rl_dqn": ("Double DQN", "#5B6670"),
    "rl_a2c": ("A2C", "#5B6670"),
}


def main() -> None:
    comparisons = json.loads(SOURCE.read_text(encoding="utf-8"))
    differences = {
        row["model"]: row["difference"]
        for row in comparisons
        if row["preset"] == "v2" and row["stage"] == "unseen_val" and row["reference"] == "ml_gbdt_shelf_aware"
    }
    fonts = font_manager.get_font_names()
    korean_font = "Noto Sans KR" if "Noto Sans KR" in fonts else "NanumGothic"
    plt.rcParams.update({"font.family": [korean_font, "DejaVu Sans"], "font.size": 13, "axes.unicode_minus": True})
    fig, ax = plt.subplots(figsize=(6.4, 6.2))
    ax.axvline(0, color="0.4", linestyle="--", linewidth=1.1)
    for i, (model, (_, color)) in enumerate(POLICIES.items()):
        row = differences[model]
        mean = row["diff"]
        ax.errorbar(mean, i, xerr=[[mean - row["ci_low"]], [row["ci_high"] - mean]],
                    fmt="o", color=color, markersize=7, capsize=4, linewidth=2, capthick=1.5)
        ax.annotate(f"{mean:+.1f}".replace("-", "−"), (mean, i), xytext=(0, 9),
                    textcoords="offset points", ha="center", va="bottom", fontsize=12,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3})

    ax.set_title("v2 보류 매장 · 학습 시드 Welch 95% 구간", loc="left", color="#1E4D3A", fontsize=16, pad=10)
    ax.set_yticks(range(len(POLICIES)), [name for name, _ in POLICIES.values()])
    ax.set_ylim(len(POLICIES) - 0.5, -0.6)
    ax.set_xlabel("14일 평균 비용 차이 (RL − GBDT Shelf-Aware)", labelpad=8)
    ax.xaxis.set_major_locator(MultipleLocator(25))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="0.9", linewidth=0.8)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    out = Path(__file__).with_name("fig_seed_ci.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
