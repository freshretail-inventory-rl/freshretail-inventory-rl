"""Plot v2 validation costs by training collection and compare the final checkpoint with baselines.

Values come from docs/results/main-20261208/validation_49_results.json (seeds 42–46, 512 scenarios).
Run from the repository root:
    python docs/report/plot_learning_curves.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "results" / "main-20261208" / "validation_49_results.json"
CURVES = {
    "rl_rloo_ppo": ("RLOO-PPO", "#D96C1E", "o"),
    "rl_grpo": ("GRPO", "#F0A46A", "s"),
    "rl_ppo_gae": ("PPO-GAE", "#4C9A5E", "^"),
    "rl_ppo_mc": ("PPO-MC", "#1E4D3A", "D"),
}
REFERENCES = {
    "ml_gbdt_shelf_aware": ("GBDT Shelf-Aware", "#2F6FA8"),
    "capped_base_stock": ("기본 CBS", "#A9B3BA"),
    "hindsight_oracle": ("Hindsight Oracle", "#5B6670"),
}


def main() -> None:
    stage = json.loads(SOURCE.read_text(encoding="utf-8"))["results"]["v2"]["validation"]
    final_costs = stage["final_comparison"]
    fonts = font_manager.get_font_names()
    korean_font = "Noto Sans KR" if "Noto Sans KR" in fonts else "NanumGothic"
    plt.rcParams.update({"font.family": [korean_font, "DejaVu Sans"], "font.size": 12, "axes.unicode_minus": True})

    fig, (curve_ax, final_ax) = plt.subplots(1, 2, figsize=(13, 4.6), width_ratios=[1.8, 1],
                                           layout="constrained")
    for key, (label, color, marker) in CURVES.items():
        points = sorted(stage["learning_curves"][key], key=lambda p: p["collections"])
        x = [p["collections"] for p in points]
        y = np.array([p["mean_cost"] for p in points])
        sd = np.array([p["std_cost"] for p in points])
        curve_ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.13, linewidth=0)
        curve_ax.plot(x, y, marker=marker, markersize=5, linewidth=2.3, color=color, label=label)
    gbdt_name, gbdt_color = REFERENCES["ml_gbdt_shelf_aware"]
    curve_ax.axhline(final_costs["ml_gbdt_shelf_aware"]["mean_cost"], color=gbdt_color,
                     linestyle="--", linewidth=1.8, label=gbdt_name)
    curve_ax.set_title("v2 검증 기간(57~70일) · 음영은 시드 간 표준편차", fontsize=14, loc="left")
    curve_ax.set_xlabel("수집 회차 (회차당 에피소드 64개)")
    curve_ax.set_ylabel("평균 14일 총비용")
    curve_ax.set_xticks(sorted({p["collections"] for p in stage["learning_curves"]["rl_rloo_ppo"]}))
    curve_ax.grid(axis="y", color="0.9")
    curve_ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=11)

    policies = [(key, name, color) for key, (name, color, _) in CURVES.items()]
    policies.extend((key, name, color) for key, (name, color) in REFERENCES.items())
    for i, (key, label, color) in enumerate(policies):
        cost = final_costs[key]["mean_cost"]
        final_ax.barh(i, cost, height=0.50, color=color)
        final_ax.annotate(f"{cost:.2f}", (cost, i), xytext=(4, 0), textcoords="offset points",
                          ha="left", va="center", fontsize=11.5)
    final_ax.axhline(len(CURVES) - 0.5, color="0.82", linewidth=0.9)
    final_ax.set_yticks(range(len(policies)), [label for _, label, _ in policies])
    final_ax.invert_yaxis()
    final_ax.set_xlim(0, max(final_costs[key]["mean_cost"] for key, _, _ in policies) * 1.22)
    final_ax.set_title("수집 750회에서의 정책별 비용과 기준선", fontsize=14, loc="left")
    final_ax.set_xlabel("평균 14일 총비용")
    final_ax.grid(axis="x", color="0.9")
    final_ax.tick_params(axis="y", length=0)
    for ax in (curve_ax, final_ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    out = Path(__file__).with_name("fig_learning_curves.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
