"""Render step-by-step RL telemetry, ablation, cost breakdown, and behavior plots (300 DPI)."""

from __future__ import annotations

import os

for _env_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_META = {
    "hindsight_oracle": {"label": "Hindsight Oracle (MILP)", "color": "#111827", "ls": ":"},
    "capped_base_stock": {"label": "Capped Base-Stock", "color": "#6B7280", "ls": "--"},
    "perishable_cbs": {"label": "Perishable CBS", "color": "#4B5563", "ls": "-."},
    "ml_gbdt_newsvendor": {"label": "GBDT Naive (tau=0.90)", "color": "#DC2626", "ls": "--"},
    "ml_gbdt_tuned": {"label": "GBDT Tuned (No Promo)", "color": "#EA580C", "ls": "-."},
    "ml_gbdt_shelf_aware": {"label": "GBDT Shelf-Aware (Tuned)", "color": "#D97706", "ls": "--"},
    "rl_rloo_ppo": {"label": "RLOO-PPO", "color": "#0284C7", "ls": "-"},
    "rl_grpo": {"label": "GRPO", "color": "#7C3AED", "ls": "-"},
    "rl_ppo_gae": {"label": "PPO-GAE", "color": "#059669", "ls": "-"},
    "rl_ppo_mc": {"label": "PPO-MC", "color": "#0D9488", "ls": "-"},
    "rl_dqn": {"label": "Double DQN", "color": "#DB2777", "ls": "-"},
    "rl_a2c": {"label": "A2C", "color": "#65A30D", "ls": "-"},
}

RL_ORDER = ("rl_rloo_ppo", "rl_grpo", "rl_ppo_gae", "rl_ppo_mc", "rl_dqn", "rl_a2c")


def _style_matplotlib() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#FCFCFD",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def _plot_fig1_learning_curves(val_data: dict, out_path: Path) -> None:
    presets = [p for p in ("v0", "v1", "v2") if p in val_data["results"]]
    titles = {
        "v0": "v0 (Deterministic Stationary)",
        "v1": "v1 (Perishable + Fixed Cost + Noise)",
        "v2": "v2 (Perishable + Endogenous promo_flag)",
    }
    fig, axes = plt.subplots(1, len(presets), figsize=(5.2 * len(presets), 4.4), sharex=True)
    if len(presets) == 1:
        axes = [axes]

    for ax, preset in zip(axes, presets, strict=True):
        stage_res = val_data["results"][preset]["validation"]
        final = stage_res["final_comparison"]
        curves = stage_res["learning_curves"]

        for ref_key in ("capped_base_stock", "ml_gbdt_tuned", "ml_gbdt_shelf_aware", "hindsight_oracle"):
            if ref_key in final:
                meta = MODEL_META[ref_key]
                ax.axhline(
                    final[ref_key]["mean_cost"],
                    color=meta["color"],
                    linestyle=meta["ls"],
                    linewidth=1.5,
                    label=f"{meta['label']} ({final[ref_key]['mean_cost']:.1f})",
                )

        for model in RL_ORDER:
            if model not in curves:
                continue
            pts = sorted(curves[model], key=lambda x: x["collections"])
            x = np.array([pt["collections"] for pt in pts])
            y = np.array([pt["mean_cost"] for pt in pts])
            s = np.array([pt["std_cost"] for pt in pts])
            meta = MODEL_META[model]
            ax.plot(x, y, marker="o", markersize=3.5, linewidth=2.0, color=meta["color"], label=meta["label"])
            ax.fill_between(x, y - s, y + s, color=meta["color"], alpha=0.12)

        ep_per = val_data.get("episodes_per_update", 32)
        ax.set_title(titles.get(preset, preset))
        ax.set_xlabel(f"Collection Updates (x {ep_per} Episodes)")
        if ax is axes[0]:
            ax.set_ylabel("Validation Mean Episode Cost (Lower = Better)")
        # Below the axes so it cannot cover a curve (the A2C curves run through the upper right).
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=7.5)

    fig.suptitle("Step-by-Step Validation Learning Curves (5 Seeds Mean +/- SD, 512 Scenarios)", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_tel_series(ax, curves: dict, models: tuple[str, ...], key: str) -> None:
    for model in models:
        if model not in curves:
            continue
        pts = curves[model]
        x = np.array([p["step"] for p in pts])
        y = np.array([p[f"{key}_mean"] for p in pts])
        s = np.array([p[f"{key}_std"] for p in pts])
        meta = MODEL_META[model]
        ax.plot(x, y, linewidth=1.8, color=meta["color"], label=meta["label"])
        ax.fill_between(x, y - s, y + s, color=meta["color"], alpha=0.12)


def _plot_fig2_policy_diagnostics(tel_data: dict, out_path: Path) -> None:
    preset = "v2" if "v2" in tel_data["curves"] else next(iter(tel_data["curves"]))
    curves = tel_data["curves"][preset]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True)
    pg_models = ("rl_rloo_ppo", "rl_grpo", "rl_ppo_gae", "rl_ppo_mc", "rl_a2c")
    ppo_models = ("rl_rloo_ppo", "rl_grpo", "rl_ppo_gae", "rl_ppo_mc")

    _plot_tel_series(axes[0, 0], curves, pg_models, "entropy")
    axes[0, 0].set_title(f"Policy Entropy Across Updates ({preset})")
    axes[0, 0].set_ylabel("Mean Categorical Entropy (nats)")
    axes[0, 0].legend(loc="best", frameon=True, framealpha=0.9)

    _plot_tel_series(axes[0, 1], curves, ppo_models, "approx_kl")
    axes[0, 1].set_title(f"Approximate KL Divergence D_KL(old || new) ({preset})")
    axes[0, 1].set_ylabel("Schulman Approx KL")
    axes[0, 1].legend(loc="best", frameon=True, framealpha=0.9)

    _plot_tel_series(axes[1, 0], curves, ppo_models, "clip_fraction")
    axes[1, 0].set_title(f"PPO Surrogate Clipped Ratio Fraction ({preset})")
    axes[1, 0].set_xlabel("Collection Update Step")
    axes[1, 0].set_ylabel("Fraction |ratio - 1| > 0.2")
    axes[1, 0].legend(loc="best", frameon=True, framealpha=0.9)

    _plot_tel_series(axes[1, 1], curves, RL_ORDER, "rollout_promo_rate")
    axes[1, 1].set_title(f"Rollout Endogenous promo_flag Rate ({preset})")
    axes[1, 1].set_xlabel("Collection Update Step")
    axes[1, 1].set_ylabel("Mean P(promo_flag = 1)")
    axes[1, 1].legend(loc="best", frameon=True, framealpha=0.9)

    fig.suptitle(f"RL Policy Optimization Diagnostics on {preset} (Mean +/- SD Across Seeds)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_fig3_gradient_and_critic(tel_data: dict, out_path: Path) -> None:
    preset = "v2" if "v2" in tel_data["curves"] else next(iter(tel_data["curves"]))
    curves = tel_data["curves"][preset]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True)
    critic_models = ("rl_ppo_gae", "rl_ppo_mc", "rl_a2c", "rl_dqn")

    _plot_tel_series(axes[0, 0], curves, RL_ORDER, "grad_norm")
    axes[0, 0].set_title(f"Pre-Clip Total Gradient L2 Norm ({preset})")
    axes[0, 0].set_ylabel("L2 Gradient Norm")
    axes[0, 0].legend(loc="best", frameon=True, framealpha=0.9)

    _plot_tel_series(axes[0, 1], curves, critic_models, "critic_loss")
    axes[0, 1].set_title(f"Value / Q-Function Huber Loss ({preset})")
    axes[0, 1].set_ylabel("Smooth L1 Loss (beta=5.0)")
    axes[0, 1].legend(loc="best", frameon=True, framealpha=0.9)

    _plot_tel_series(axes[1, 0], curves, ("rl_ppo_gae", "rl_ppo_mc", "rl_a2c"), "explained_variance")
    axes[1, 0].axhline(0.0, color="#9CA3AF", linestyle=":", linewidth=1.0)
    axes[1, 0].set_title(f"Critic Value Explained Variance ({preset})")
    axes[1, 0].set_xlabel("Collection Update Step")
    axes[1, 0].set_ylabel("1 - Var(R - V) / Var(R)")
    axes[1, 0].set_ylim(-0.3, 1.02)
    axes[1, 0].legend(loc="best", frameon=True, framealpha=0.9)

    if "rl_dqn" in curves:
        ax = axes[1, 1]
        pts = curves["rl_dqn"]
        x = np.array([p["step"] for p in pts])
        eps = np.array([p["epsilon_mean"] for p in pts])
        mq = np.array([p["mean_q_value_mean"] for p in pts])
        mq_s = np.array([p["mean_q_value_std"] for p in pts])
        l1 = ax.plot(x, mq, color="#DB2777", linewidth=2.0, label="Mean Q-Value (scaled /100)")
        ax.fill_between(x, mq - mq_s, mq + mq_s, color="#DB2777", alpha=0.14)
        ax.set_title(f"Double DQN Epsilon Schedule & Q-Value ({preset})")
        ax.set_xlabel("Collection Update Step")
        ax.set_ylabel("Mean Q-Value (scaled / 100)", color="#DB2777")
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        l2 = ax2.plot(x, eps, color="#374151", linestyle="--", linewidth=1.6, label="Epsilon")
        ax2.set_ylabel("Exploration Epsilon", color="#374151")
        lines = l1 + l2
        labels = [ln.get_label() for ln in lines]
        ax.legend(lines, labels, loc="center right", frameon=True, framealpha=0.9)
    else:
        axes[1, 1].set_visible(False)

    fig.suptitle(f"Gradient Stability & Value Critic Learning Dynamics on {preset}", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_fig4_ablation_ladder(ab_data: dict, out_path: Path) -> None:
    ladder = ab_data["ladder"]
    rungs = [
        ("S0_v0", "S0: v0\n(Base)"),
        ("S1_noise", "S1: +Noise\n(sigma=0.15)"),
        ("S2_batch_cap", "S2: +K=12,\nCap=50"),
        ("S3_v1_perish", "S3: v1\n(+Spoil+LIFO)"),
        ("S4_v2_promo", "S4: v2\n(+promo_flag)"),
    ]
    present = [(k, lbl) for k, lbl in rungs if k in ladder and ladder[k]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6))

    x = np.arange(len(present))
    x_labels = [lbl for _, lbl in present]

    track_keys = [
        "capped_base_stock",
        "ml_gbdt_newsvendor",
        "ml_gbdt_tuned",
        "ml_gbdt_shelf_aware",
        "rl_ppo_gae",
        "rl_rloo_ppo",
        "hindsight_oracle",
    ]
    for model in track_keys:
        ys = []
        valid_x = []
        for idx, (rung_key, _) in enumerate(present):
            final = ladder[rung_key].get("final_comparison", {})
            if model in final:
                valid_x.append(idx)
                ys.append(final[model]["mean_cost"])
        if ys:
            meta = MODEL_META[model]
            ax1.plot(valid_x, ys, marker="o", linewidth=2.0, color=meta["color"], linestyle=meta["ls"], label=meta["label"])

    ax1.set_ylim(top=1.22 * max(line.get_ydata().max() for line in ax1.get_lines()))  # room above the lines for the legend
    ax1.set_xticks(x, x_labels)
    ax1.set_title("Cost Escalation Across MDP Complexity Rungs")
    ax1.set_ylabel("Validation Mean Cost (512 Scenarios)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=8)

    # Gap % of best RL vs ML Tuned and ML Shelf-Aware
    gap_vs_tuned = []
    gap_vs_sa = []
    gap_vs_nv = []
    for rung_key, _ in present:
        final = ladder[rung_key].get("final_comparison", {})
        rl_cands = [final[m]["mean_cost"] for m in RL_ORDER if m in final]
        best_rl = min(rl_cands)
        nv = final["ml_gbdt_newsvendor"]["mean_cost"]
        tu = final["ml_gbdt_tuned"]["mean_cost"]
        sa = final["ml_gbdt_shelf_aware"]["mean_cost"]
        gap_vs_nv.append(100.0 * (nv - best_rl) / nv)
        gap_vs_tuned.append(100.0 * (tu - best_rl) / tu)
        gap_vs_sa.append(100.0 * (sa - best_rl) / sa)

    w = 0.25
    ax2.bar(x - w, gap_vs_nv, width=w, color="#DC2626", label="vs GBDT Naive (tau=0.90)")
    ax2.bar(x, gap_vs_tuned, width=w, color="#EA580C", label="vs GBDT Tuned (No Promo)")
    ax2.bar(x + w, gap_vs_sa, width=w, color="#0284C7", label="vs GBDT Shelf-Aware (Tuned)")
    ax2.axhline(0.0, color="#111827", linewidth=1.0)
    for idx, values in enumerate(zip(gap_vs_nv, gap_vs_tuned, gap_vs_sa, strict=True)):
        for offset, v in zip((-w, 0.0, w), values, strict=True):
            # Vertical labels: horizontal ones are wider than a bar and run into their neighbours.
            ax2.text(idx + offset, v + (0.6 if v >= 0 else -0.6), f"{v:+.1f}%", ha="center",
                     va="bottom" if v >= 0 else "top", rotation=90, fontsize=7.0)
    all_bars = gap_vs_nv + gap_vs_tuned + gap_vs_sa
    ax2.set_ylim(min(-9.0, min(all_bars) - 7.0), max(all_bars) + 9.0)
    ax2.set_xticks(x, x_labels)
    for ax in (ax1, ax2):
        ax.tick_params(axis="x", labelsize=8.5)
    ax2.set_title("Best RL Cost Reduction Over Supervised ML Baselines (%)")
    ax2.set_ylabel("RL Savings Over ML Baseline (%)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=8)

    fig.suptitle("Factor Ablation Ladder: Validation Cost as Environment Factors Are Added", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_fig5_cost_and_holdout(val_data: dict, final_data: dict, out_path: Path) -> None:
    preset = "v2" if "v2" in val_data["results"] else next(iter(val_data["results"]))
    v_final = val_data["results"][preset]["validation"]["final_comparison"]
    f_final = final_data["results"].get(preset, {}).get("final", {}).get("final_comparison", {})
    u_final = final_data["results"].get(preset, {}).get("unseen", {}).get("final_comparison", {})

    order_models = [
        m for m in (
            "hindsight_oracle",
            "rl_rloo_ppo",
            "rl_grpo",
            "rl_ppo_gae",
            "rl_ppo_mc",
            "rl_dqn",
            "rl_a2c",
            "ml_gbdt_shelf_aware",
            "ml_gbdt_tuned",
            "perishable_cbs",
            "capped_base_stock",
            "ml_gbdt_newsvendor",
        )
        if m in v_final
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    y = np.arange(len(order_models))
    comp_specs = [
        ("mean_holding_cost", "Holding", "#60A5FA"),
        ("mean_shortage_cost", "Shortage", "#F87171"),
        ("mean_spoilage_cost", "Spoilage", "#FBBF24"),
        ("mean_order_cost", "Fixed Order", "#A78BFA"),
        ("mean_promo_cost", "Promo", "#34D399"),
        ("mean_overflow_cost", "Overflow", "#9CA3AF"),
    ]
    left = np.zeros(len(order_models))
    for field, lbl, col in comp_specs:
        vals = np.array([v_final[m][field] for m in order_models])
        ax1.barh(y, vals, left=left, color=col, label=lbl, height=0.68)
        left += vals

    for idx, m in enumerate(order_models):
        tot = v_final[m]["mean_cost"]
        ax1.text(tot + 8, idx, f"{tot:.1f}", va="center", fontsize=8.5, fontweight="bold")

    ax1.set_yticks(y, [MODEL_META[m]["label"] for m in order_models])
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean Episode Cost Decomposition (Validation 512)")
    ax1.set_title(f"Cost Structure on {preset} Validation")
    ax1.set_xlim(0, max(left) * 1.16)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=True, framealpha=0.95, ncol=3, fontsize=8.5)

    # Right: Validation -> Final -> Unseen comparison for key models
    comp_models = [
        m for m in (
            "hindsight_oracle",
            "rl_rloo_ppo",
            "rl_grpo",
            "rl_ppo_gae",
            "rl_dqn",
            "ml_gbdt_shelf_aware",
            "ml_gbdt_tuned",
            "capped_base_stock",
        )
        if m in v_final and m in f_final and m in u_final
    ]
    x = np.arange(len(comp_models))
    w = 0.26
    stages = [
        ("Validation (57-70)", v_final, "#3B82F6", -w),
        ("Final Future (78-91)", f_final, "#10B981", 0.0),
        ("Unseen Stores (78-91)", u_final, "#8B5CF6", w),
    ]
    for st_lbl, src_dict, col, offset in stages:
        vals = [src_dict[m]["mean_cost"] for m in comp_models]
        ax2.bar(x + offset, vals, width=w, color=col, label=st_lbl)
    ax2.set_xticks(x, [MODEL_META[m]["label"] for m in comp_models], rotation=25, ha="right", fontsize=8.5)
    ax2.set_ylabel("Mean Episode Cost")
    ax2.set_title(f"Out-of-Sample Temporal & Cross-Store Generalization ({preset})")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.suptitle(f"Cost Decomposition and Generalization to Future Days and New Stores ({preset})", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_fig6_daily_behavior(daily_data: dict, out_path: Path) -> None:
    profiles = daily_data["profiles"]
    show_models = [
        m for m in (
            "hindsight_oracle",
            "rl_rloo_ppo",
            "rl_ppo_gae",
            "rl_grpo",
            "rl_dqn",
            "ml_gbdt_shelf_aware",
            "capped_base_stock",
        )
        if m in profiles
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.4))

    for model in show_models:
        rows = profiles[model]
        days = np.array([r["day"] for r in rows])
        meta = MODEL_META[model]
        axes[0, 0].plot(days, [r["mean_order"] for r in rows], marker="o", markersize=3, linewidth=1.8, color=meta["color"], linestyle=meta["ls"], label=meta["label"])
        axes[0, 1].plot(days, [100.0 * r["promo_rate"] for r in rows], marker="o", markersize=3, linewidth=1.8, color=meta["color"], linestyle=meta["ls"], label=meta["label"])
        axes[1, 1].plot(days, [r["mean_spoiled"] for r in rows], marker="o", markersize=3, linewidth=1.8, color=meta["color"], linestyle=meta["ls"], label=meta["label"])

    for day_ax in (axes[0, 0], axes[0, 1], axes[1, 1]):
        day_ax.set_xticks(range(1, 15))
        day_ax.set_xlabel("Scored Episode Day (1..14)")

    axes[0, 0].set_title("Mean Order Quantity by Episode Day (Zero on Days 13-14)")
    axes[0, 0].set_ylabel("Mean Units Ordered")
    axes[0, 0].legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.5)

    axes[0, 1].set_title("Daily Endogenous promo_flag Activation Rate (%)")
    axes[0, 1].set_ylabel("P(promo_flag = 1) (%)")
    axes[0, 1].legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.5)

    # Bottom-left: Conditional promo rate (Expiring > 0 vs Fresh Only Expiring == 0) across promo policies
    cond_models = [
        m for m in ("hindsight_oracle", "rl_rloo_ppo", "rl_ppo_gae", "rl_grpo", "rl_dqn", "ml_gbdt_shelf_aware")
        if m in profiles
    ]
    bar_x = np.arange(len(cond_models))
    exp_rates = []
    fresh_rates = []
    for m in cond_models:
        rows = profiles[m]
        exp_rates.append(100.0 * np.mean([r["promo_rate_expiring"] for r in rows[1:]]))
        fresh_rates.append(100.0 * np.mean([r["promo_rate_no_expiring"] for r in rows[1:]]))
    w = 0.35
    axes[1, 0].bar(bar_x - w / 2, exp_rates, width=w, color="#DC2626", label="Expiring Stock > 0")
    axes[1, 0].bar(bar_x + w / 2, fresh_rates, width=w, color="#60A5FA", label="No Expiring Stock (= 0)")
    for idx, (e, f) in enumerate(zip(exp_rates, fresh_rates, strict=True)):
        axes[1, 0].text(idx - w / 2, e + 1.2, f"{e:.1f}%", ha="center", fontsize=7.5)
        axes[1, 0].text(idx + w / 2, f + 1.2, f"{f:.1f}%", ha="center", fontsize=7.5)
    axes[1, 0].set_ylim(0, max(exp_rates + fresh_rates) * 1.16)
    axes[1, 0].set_xticks(bar_x, [MODEL_META[m]["label"] for m in cond_models], rotation=20, ha="right", fontsize=8)
    axes[1, 0].set_title("State-Conditional promo_flag Targeting (Days 2-14)")
    axes[1, 0].set_ylabel("Conditional P(promo_flag = 1) (%)")
    axes[1, 0].legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8)

    axes[1, 1].set_title("Mean Daily Spoiled Units by Episode Day")
    axes[1, 1].set_ylabel("Mean Spoiled Units / SKU-Day")
    axes[1, 1].legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=7.5)

    fig.suptitle("Day-by-Day Operational Policy Behavior on v2 Validation (512 Scenarios)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", type=Path, required=True)
    parser.add_argument("--docs-assets-dir", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    args = parser.parse_args()

    _style_matplotlib()
    args.docs_assets_dir.mkdir(parents=True, exist_ok=True)
    if args.artifact_dir is not None:
        args.artifact_dir.mkdir(parents=True, exist_ok=True)

    val_data = json.loads((args.campaign_dir / "validation_49_results.json").read_text(encoding="utf-8"))
    final_data = json.loads((args.campaign_dir / "final_unseen_70_results.json").read_text(encoding="utf-8"))
    tel_data = json.loads((args.campaign_dir / "telemetry_curves.json").read_text(encoding="utf-8"))

    rendered: list[Path] = []

    p1 = args.docs_assets_dir / "fig1_step_learning_curves.png"
    _plot_fig1_learning_curves(val_data, p1)
    rendered.append(p1)

    p2 = args.docs_assets_dir / "fig2_ppo_policy_diagnostics.png"
    _plot_fig2_policy_diagnostics(tel_data, p2)
    rendered.append(p2)

    p3 = args.docs_assets_dir / "fig3_gradient_and_critic_dynamics.png"
    _plot_fig3_gradient_and_critic(tel_data, p3)
    rendered.append(p3)

    ab_path = args.campaign_dir / "ablation_ladder.json"
    if ab_path.exists():
        ab_data = json.loads(ab_path.read_text(encoding="utf-8"))
        p4 = args.docs_assets_dir / "fig4_factor_ablation_ladder.png"
        _plot_fig4_ablation_ladder(ab_data, p4)
        rendered.append(p4)

    p5 = args.docs_assets_dir / "fig5_cost_decomposition_and_holdout.png"
    _plot_fig5_cost_and_holdout(val_data, final_data, p5)
    rendered.append(p5)

    daily_path = args.campaign_dir / "daily_profiles_v2.json"
    if daily_path.exists():
        daily_data = json.loads(daily_path.read_text(encoding="utf-8"))
        p6 = args.docs_assets_dir / "fig6_episode_day_behavior_v2.png"
        _plot_fig6_daily_behavior(daily_data, p6)
        rendered.append(p6)

    if args.artifact_dir is not None:
        for path in rendered:
            shutil.copy2(path, args.artifact_dir / path.name)

    print(json.dumps({"rendered": [str(p) for p in rendered]}, indent=2))


if __name__ == "__main__":
    main()
