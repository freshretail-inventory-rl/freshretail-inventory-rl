"""Validation learning curves of the four policy gradient algorithms for the report deck.

Values come from docs/results/main-20261208/validation_49_results.json (training seeds 42-46,
512 scenarios).
Run from the repository root:
    python docs/report/plot_learning_curves.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs" / "results" / "main-20261208" / "validation_49_results.json"

PANELS = {"v0": "v0 결정론적 수요", "v1": "v1 유통기한·고정 발주비·수요 노이즈", "v2": "v2 + promo_flag"}
CURVES = {"rl_rloo_ppo": ("RLOO-PPO", "#D96C1E"), "rl_grpo": ("GRPO", "#F0A46A"),
          "rl_ppo_gae": ("PPO-GAE", "#4C9A5E"), "rl_ppo_mc": ("PPO-MC", "#1E4D3A")}
REFERENCES = {"ml_gbdt_shelf_aware": ("GBDT Shelf-Aware", "#2F6FA8", "--"),
              "capped_base_stock": ("기본 CBS", "#A9B3BA", "--"),
              "hindsight_oracle": ("Hindsight Oracle", "#5B6670", ":")}


def main() -> None:
    results = json.loads(SOURCE.read_text(encoding="utf-8"))["results"]
    fonts = font_manager.get_font_names()
    korean_font = "Noto Sans KR" if "Noto Sans KR" in fonts else "NanumGothic"
    plt.rcParams.update({"font.family": [korean_font, "DejaVu Sans"], "font.size": 12, "axes.unicode_minus": True})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, (preset, title) in zip(axes, PANELS.items()):
        stage = results[preset]["validation"]
        for key, (label, color, style) in REFERENCES.items():
            ax.axhline(stage["final_comparison"][key]["mean_cost"], color=color, linestyle=style, linewidth=1.4,
                       label=label)
        for key, (label, color) in CURVES.items():
            pts = sorted(stage["learning_curves"][key], key=lambda p: p["collections"])
            x = np.array([p["collections"] for p in pts])
            y = np.array([p["mean_cost"] for p in pts])
            sd = np.array([p["std_cost"] for p in pts])
            ax.plot(x, y, marker="o", markersize=3.5, linewidth=2, color=color, label=label)
            ax.fill_between(x, y - sd, y + sd, color=color, alpha=0.15)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("수집 회차 (회차당 에피소드 64개)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.9")
    axes[0].set_ylabel("검증 기간 평균 14일 총비용", labelpad=10)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [3, 4, 5, 6, 0, 1, 2]  # RL curves first, then reference lines
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center", ncol=7,
               frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = Path(__file__).with_name("fig_learning_curves.png")
    fig.savefig(out, dpi=300)
    print(out)


if __name__ == "__main__":
    main()
