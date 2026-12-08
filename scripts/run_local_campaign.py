"""Multi-core local experiment campaign across v0/v1/v2, ablation ladder, oracle, GBDT ML, and 6 RL algos."""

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
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import partial
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

from inventory_sim.baselines import (
    CappedBaseStock,
    PerishableCappedBaseStock,
    evaluate,
    profile_daily_behavior,
)
from inventory_sim.calibration import calibrate_env_config
from inventory_sim.config import EnvConfig
from inventory_sim.env import InventoryEnv
from inventory_sim.ml_baselines import GBDTNewsvendorPolicy, GBDTShelfAwarePolicy
from inventory_sim.oracle import evaluate_hindsight_oracle
from inventory_sim.rl.checkpoint import save_policy
from inventory_sim.rl.dqn import DoubleDQNTrainer, greedy_q_action
from inventory_sim.rl.policy import ObservationEncoder, greedy_action
from inventory_sim.rl.ppo import apply_cosine_schedule
from inventory_sim.rl.registry import build_experiment
from inventory_sim.rl.rollout import DecisionEnv, UniformBatchSampler, collect_rollouts
from inventory_sim.scenarios import ScenarioSource


DEFAULT_PRESETS = ("v0", "v1", "v2")
DEFAULT_ALGOS = ("grpo", "rloo_ppo", "ppo_gae", "ppo_mc", "dqn", "a2c")
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
DEFAULT_CHECKPOINTS = (50, 100, 200, 350, 500, 750, 1000)

TELEMETRY_KEYS = (
    "rollout_mean_cost",
    "actor_loss",
    "critic_loss",
    "entropy",
    "approx_kl",
    "clip_fraction",
    "grad_norm",
    "actor_grad_norm",
    "critic_grad_norm",
    "explained_variance",
    "rollout_order_rate",
    "rollout_mean_order",
    "rollout_promo_rate",
    "epsilon",
    "mean_q_value",
)

ABLATION_PRESETS = ("S1_noise", "S2a_fixed_cost", "S2b_capacity", "S2_batch_cap")
# v2 variants for the promotion-assumption sensitivity check (scripts/run_supplementary.py).
PROMO_SENSITIVITY = {
    "v2_lift_x0.5": {"lift_scale": 0.5},
    "v2_lift_x1.5": {"lift_scale": 1.5},
    "v2_atten_0": {"historical_promo_attenuation": 0.0},
    "v2_atten_1": {"historical_promo_attenuation": 1.0},
}

_WORKER_CTX: dict = {}


def _build_preset_config(preset: str, replay_path: str, fit_days: int) -> EnvConfig:
    if preset in PROMO_SENSITIVITY:
        cfg = _build_preset_config("v2", replay_path, fit_days)
        change = dict(PROMO_SENSITIVITY[preset])
        scale = change.pop("lift_scale", 1.0)
        lifts = {cat: 1.0 + scale * (lift - 1.0) for cat, lift in cfg.category_promo_lifts}
        return replace(cfg, name=preset, promo_lift_mean=1.0 + scale * (cfg.promo_lift_mean - 1.0),
                       **change).with_category_promo_lifts(lifts)
    if preset in ("v0", "v1", "v2"):
        cfg = EnvConfig.from_preset(preset)
    elif preset == "S1_noise":
        cfg = EnvConfig(name="S1_noise", demand_noise_std=0.15)
    elif preset == "S2a_fixed_cost":
        cfg = EnvConfig(name="S2a_fixed_cost", demand_noise_std=0.15, fixed_order_cost=12.0)
    elif preset == "S2b_capacity":
        cfg = EnvConfig(name="S2b_capacity", demand_noise_std=0.15, capacity=50, overflow_cost=12.0)
    elif preset == "S2_batch_cap":
        cfg = EnvConfig(
            name="S2_batch_cap",
            demand_noise_std=0.15,
            fixed_order_cost=12.0,
            capacity=50,
            overflow_cost=12.0,
        )
    else:
        raise ValueError(f"Unknown preset/ablation {preset!r}")

    if cfg.promo_enabled:
        cfg = calibrate_env_config(cfg, replay_path, fit_days=fit_days)
    return cfg


def _init_worker(cfg_dict: dict) -> None:
    torch.set_num_threads(1)
    _WORKER_CTX.clear()
    _WORKER_CTX["cfg"] = cfg_dict
    _WORKER_CTX["sources"] = {}
    _WORKER_CTX["eval_keys"] = {}
    _WORKER_CTX["env_configs"] = {}


def _get_source(replay_path: str, stage: str) -> ScenarioSource:
    key = (replay_path, stage)
    if key not in _WORKER_CTX["sources"]:
        _WORKER_CTX["sources"][key] = ScenarioSource.from_parquet(replay_path, stage)
    return _WORKER_CTX["sources"][key]


def _get_eval_keys(replay_path: str, stage: str) -> list:
    key = (replay_path, stage)
    if key not in _WORKER_CTX["eval_keys"]:
        source = _get_source(replay_path, stage)
        all_keys = list(source.keys())
        limit = _WORKER_CTX["cfg"]["eval_cases"]
        eval_seed = _WORKER_CTX["cfg"]["eval_seed"]
        if 0 < limit < len(all_keys):
            rng = np.random.default_rng(eval_seed)
            selected = np.sort(rng.choice(len(all_keys), size=limit, replace=False))
            all_keys = [all_keys[i] for i in selected]
        _WORKER_CTX["eval_keys"][key] = all_keys
    return _WORKER_CTX["eval_keys"][key]


def _get_env_config(preset: str, replay_path: str, fit_days: int) -> EnvConfig:
    key = (preset, replay_path, fit_days)
    if key not in _WORKER_CTX["env_configs"]:
        _WORKER_CTX["env_configs"][key] = _build_preset_config(preset, replay_path, fit_days)
    return _WORKER_CTX["env_configs"][key]


def _evaluate_on_stages(
    policy_name: str,
    policy_fn,
    replay_path: str,
    eval_stages: tuple[str, ...],
    env_cfg: EnvConfig,
    eval_seed: int,
    *,
    return_case_costs: bool = False,
) -> dict[str, dict]:
    stage_metrics: dict[str, dict] = {}
    for stage in eval_stages:
        eval_source = _get_source(replay_path, stage)
        eval_keys = _get_eval_keys(replay_path, stage)
        env = InventoryEnv(eval_source, config=env_cfg, diagnostics=True)
        try:
            report = evaluate(
                env,
                eval_keys,
                {policy_name: policy_fn},
                eval_seed=eval_seed,
                return_case_costs=return_case_costs,
            )
        finally:
            env.close()
        metrics = dict(report[policy_name])
        metrics["case_ids_sha256"] = hashlib.sha256(json.dumps(eval_keys).encode()).hexdigest()
        stage_metrics[stage] = metrics
    return stage_metrics


def _run_oracle_job(task: dict) -> dict:
    t0 = time.perf_counter()
    preset = task["preset"]
    phase = task["phase"]
    replay_path = task["replay_path"]
    fit_days = task["fit_days"]
    eval_stages = tuple(task["eval_stages"])
    eval_seed = _WORKER_CTX["cfg"]["eval_seed"]
    env_cfg = _get_env_config(preset, replay_path, fit_days)

    rows: list[dict] = []
    daily_profiles: list[dict] = []
    for stage in eval_stages:
        eval_source = _get_source(replay_path, stage)
        eval_keys = _get_eval_keys(replay_path, stage)
        need_daily = preset == "v2" and phase == "validation_49" and stage == "validation"
        env = InventoryEnv(eval_source, config=env_cfg, diagnostics=True)
        try:
            metrics = evaluate_hindsight_oracle(
                env,
                eval_keys,
                eval_seed=eval_seed,
                return_case_costs=True,
                return_daily_profile=need_daily,
            )
        finally:
            env.close()
        if need_daily:
            daily_profiles.append({
                "model": "hindsight_oracle",
                "seed": 0,
                "profile": metrics.pop("daily_profile"),
            })
        metrics["case_ids_sha256"] = hashlib.sha256(json.dumps(eval_keys).encode()).hexdigest()
        rows.append({
            "phase": phase,
            "preset": preset,
            "stage": stage,
            "model": "hindsight_oracle",
            "family": "oracle",
            "seed": 0,
            "collections": 0,
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "metrics": metrics,
        })
    return {"rows": rows, "telemetry": [], "daily_profiles": daily_profiles}


def _run_heuristic_job(task: dict) -> dict:
    t0 = time.perf_counter()
    preset = task["preset"]
    phase = task["phase"]
    replay_path = task["replay_path"]
    fit_days = task["fit_days"]
    eval_stages = tuple(task["eval_stages"])
    eval_seed = _WORKER_CTX["cfg"]["eval_seed"]
    env_cfg = _get_env_config(preset, replay_path, fit_days)

    policies = {
        "capped_base_stock": CappedBaseStock(order_cap=env_cfg.max_order),
        "perishable_cbs": PerishableCappedBaseStock(
            order_cap=env_cfg.max_order,
            fixed_order_cost=env_cfg.fixed_order_cost,
            promo_enabled=env_cfg.promo_enabled,
            lifo_share=env_cfg.lifo_share,
            max_order=env_cfg.max_order,
        ),
    }
    rows: list[dict] = []
    daily_profiles: list[dict] = []
    for stage in eval_stages:
        eval_source = _get_source(replay_path, stage)
        eval_keys = _get_eval_keys(replay_path, stage)
        env = InventoryEnv(eval_source, config=env_cfg, diagnostics=True)
        try:
            report = evaluate(env, eval_keys, policies, eval_seed=eval_seed, return_case_costs=True)
            if preset == "v2" and phase == "validation_49" and stage == "validation":
                prof = profile_daily_behavior(env, eval_keys, policies, eval_seed=eval_seed)
                for pname, p_rows in prof.items():
                    daily_profiles.append({"model": pname, "seed": 0, "profile": p_rows})
        finally:
            env.close()
        case_hash = hashlib.sha256(json.dumps(eval_keys).encode()).hexdigest()
        wall = round(time.perf_counter() - t0, 2)
        for name, metrics in report.items():
            m = dict(metrics)
            m["case_ids_sha256"] = case_hash
            rows.append({
                "phase": phase,
                "preset": preset,
                "stage": stage,
                "model": name,
                "family": "heuristic",
                "seed": 0,
                "collections": 0,
                "wall_seconds": wall,
                "metrics": m,
            })
    return {"rows": rows, "telemetry": [], "daily_profiles": daily_profiles}


def _run_ml_job(task: dict) -> dict:
    t0 = time.perf_counter()
    preset = task["preset"]
    phase = task["phase"]
    seed = task["seed"]
    replay_path = task["replay_path"]
    train_stage = task["train_stage"]
    fit_days = task["fit_days"]
    eval_stages = tuple(task["eval_stages"])
    eval_seed = _WORKER_CTX["cfg"]["eval_seed"]
    ml_max_samples = _WORKER_CTX["cfg"]["ml_max_samples"]
    ml_tune_cases = _WORKER_CTX["cfg"]["ml_tune_cases"]
    ml_min_batch_grid = tuple(_WORKER_CTX["cfg"]["ml_min_batch_grid"])

    env_cfg = _get_env_config(preset, replay_path, fit_days)
    train_source = _get_source(replay_path, train_stage)
    gbdt_nv = GBDTNewsvendorPolicy.fit_from_source(
        train_source,
        env_cfg,
        max_samples=ml_max_samples,
        seed=seed,
    )
    gbdt_tuned, gbdt_sa = GBDTShelfAwarePolicy.fit_tuned(
        train_source,
        env_cfg,
        max_samples=ml_max_samples,
        tune_cases=ml_tune_cases,
        seed=seed,
        min_batch_grid=ml_min_batch_grid,
    )
    selected = {
        "ml_gbdt_tuned": {"selected_tau": gbdt_tuned.quantile_tau, "selected_min_batch": gbdt_tuned.min_batch},
        "ml_gbdt_shelf_aware": {
            "selected_tau": gbdt_sa.quantile_tau,
            "selected_min_batch": gbdt_sa.min_batch,
            "selected_promo_threshold": gbdt_sa.promo_expiring_threshold,
        },
    }
    policies = {
        "ml_gbdt_newsvendor": gbdt_nv,
        "ml_gbdt_tuned": gbdt_tuned,
        "ml_gbdt_shelf_aware": gbdt_sa,
    }
    rows: list[dict] = []
    daily_profiles: list[dict] = []
    for stage in eval_stages:
        eval_source = _get_source(replay_path, stage)
        eval_keys = _get_eval_keys(replay_path, stage)
        env = InventoryEnv(eval_source, config=env_cfg, diagnostics=True)
        try:
            report = evaluate(env, eval_keys, policies, eval_seed=eval_seed, return_case_costs=True)
            if preset == "v2" and phase == "validation_49" and stage == "validation":
                prof = profile_daily_behavior(env, eval_keys, policies, eval_seed=eval_seed)
                for pname, p_rows in prof.items():
                    daily_profiles.append({"model": pname, "seed": seed, "profile": p_rows})
        finally:
            env.close()
        case_hash = hashlib.sha256(json.dumps(eval_keys).encode()).hexdigest()
        wall = round(time.perf_counter() - t0, 2)
        for name, metrics in report.items():
            m = dict(metrics)
            m["case_ids_sha256"] = case_hash
            m.update(selected.get(name, {}))
            rows.append({
                "phase": phase,
                "preset": preset,
                "stage": stage,
                "model": name,
                "family": "ml",
                "seed": seed,
                "collections": 0,
                "wall_seconds": wall,
                "metrics": m,
            })
    return {"rows": rows, "telemetry": [], "daily_profiles": daily_profiles}


def _run_rl_job(task: dict) -> dict:
    t0 = time.perf_counter()
    preset = task["preset"]
    phase = task["phase"]
    algo = task["algo"]
    seed = task["seed"]
    replay_path = task["replay_path"]
    train_stage = task["train_stage"]
    fit_days = task["fit_days"]
    eval_stages = tuple(task["eval_stages"])
    checkpoints = tuple(task["checkpoints"])
    collect_telemetry = bool(task.get("collect_telemetry", False))

    cfg_dict = _WORKER_CTX["cfg"]
    eval_seed = cfg_dict["eval_seed"]
    updates = cfg_dict["updates"]
    episodes_per_update = cfg_dict["episodes_per_update"]
    hidden_size = cfg_dict["hidden_size"]
    # A task may override these values: per-algorithm settings, the hyperparameter sweep and
    # the supplementary ablations (architecture, CRN, A2C epochs) rely on it.
    learning_rate = task.get("learning_rate", cfg_dict["learning_rate"])
    group_size = task.get("group_size", cfg_dict["group_size"])
    arch = task.get("arch", cfg_dict["arch"])
    epochs = task.get("epochs")
    minibatch_size = cfg_dict["minibatch_size"]
    telemetry_stride = cfg_dict["telemetry_stride"]

    env_cfg = _get_env_config(preset, replay_path, fit_days)
    train_source = _get_source(replay_path, train_stage)
    encoder = ObservationEncoder(train_source.categories, config=env_cfg)

    torch.manual_seed(seed)
    policy, estimator, updater, sampler = build_experiment(
        arch,
        algo,
        observation_size=encoder.size,
        hidden_size=hidden_size,
        config=env_cfg,
        learning_rate=learning_rate,
        group_size=group_size,
        minibatch_size=minibatch_size,
        epochs=epochs,
        crn=task.get("crn", True),
        grouped_collection=task.get("grouped_collection", False),
    )
    eval_fn = greedy_q_action if hasattr(policy, "q_values") else greedy_action
    checkpoint_set = set(checkpoints)
    rows: list[dict] = []
    telemetry_records: list[dict] = []
    daily_profiles: list[dict] = []

    def _record_telemetry(step: int, stats: dict[str, float]) -> None:
        if not collect_telemetry:
            return
        if step == 1 or step % telemetry_stride == 0 or step == updates:
            telemetry_records.append({
                "preset": preset,
                "model": f"rl_{algo}",
                "seed": seed,
                "step": step,
                **{k: float(stats.get(k, 0.0)) for k in TELEMETRY_KEYS},
            })

    def _record_checkpoint(step: int) -> None:
        if step not in checkpoint_set:
            return
        is_final = step == updates
        policy.eval()
        stage_metrics = _evaluate_on_stages(
            f"rl_{algo}",
            partial(eval_fn, policy, encoder),
            replay_path,
            eval_stages,
            env_cfg,
            eval_seed,
            return_case_costs=is_final,
        )
        # Only campaign runs set model_dir; the hyperparameter sweep reuses this job without saving.
        if is_final and cfg_dict.get("model_dir"):
            save_policy(
                Path(cfg_dict["model_dir"]) / phase / preset / f"{algo}_seed{seed}.pt",
                policy, encoder, arch=arch, algo=algo, hidden_size=hidden_size,
                run={"phase": phase, "preset": preset, "seed": seed, "fit_days": fit_days, "updates": updates,
                     "learning_rate": learning_rate, "group_size": group_size, "epochs": epochs},
            )
        if is_final and preset == "v2" and phase == "validation_49" and "validation" in eval_stages:
            val_source = _get_source(replay_path, "validation")
            val_keys = _get_eval_keys(replay_path, "validation")
            env_p = InventoryEnv(val_source, config=env_cfg, diagnostics=True)
            try:
                prof = profile_daily_behavior(
                    env_p, val_keys, {f"rl_{algo}": partial(eval_fn, policy, encoder)}, eval_seed=eval_seed,
                )
            finally:
                env_p.close()
            daily_profiles.append({
                "model": f"rl_{algo}",
                "seed": seed,
                "profile": prof[f"rl_{algo}"],
            })
        policy.train()
        elapsed = round(time.perf_counter() - t0, 2)
        for stage, metrics in stage_metrics.items():
            rows.append({
                "phase": phase,
                "preset": preset,
                "stage": stage,
                "model": f"rl_{algo}",
                "family": "rl",
                "seed": seed,
                "collections": step,
                "wall_seconds": elapsed,
                "metrics": metrics,
            })

    if isinstance(updater, DoubleDQNTrainer):
        def _dqn_cb(step: int, stats: dict[str, float]) -> None:
            _record_telemetry(step, stats)
            _record_checkpoint(step)

        updater.train(
            train_source,
            encoder,
            updates=updates,
            episodes_per_update=episodes_per_update,
            seed=seed,
            config=env_cfg,
            checkpoint_callback=_dqn_cb,
        )
        return {"rows": rows, "telemetry": telemetry_records, "daily_profiles": daily_profiles}

    scenario_rng = np.random.default_rng(seed)
    action_rng = torch.Generator(device="cpu").manual_seed(seed)
    update_rng = torch.Generator(device="cpu").manual_seed(seed + 1)
    batch_sampler = sampler or UniformBatchSampler(seeded=True)
    sampler_group = getattr(batch_sampler, "group_size", 1)
    envs = [
        DecisionEnv(InventoryEnv(train_source, config=env_cfg))
        for _ in range(episodes_per_update)
    ]
    try:
        for update in range(1, updates + 1):
            apply_cosine_schedule(updater, update, updates, base_lr=learning_rate)
            keys, ep_seeds = batch_sampler.sample(train_source, episodes_per_update, scenario_rng)
            rollout = collect_rollouts(
                envs,
                keys,
                policy,
                encoder,
                action_rng,
                episode_seeds=ep_seeds,
                group_size=sampler_group,
            )
            stats = updater.update(rollout, estimator.estimate(rollout), update_rng)
            _record_telemetry(update, stats)
            if update in checkpoint_set:
                _record_checkpoint(update)
    finally:
        for env in envs:
            env.close()
    return {"rows": rows, "telemetry": telemetry_records, "daily_profiles": daily_profiles}


def _execute_task(task: dict) -> dict:
    kind = task["kind"]
    if kind == "oracle":
        return _run_oracle_job(task)
    if kind == "heuristic":
        return _run_heuristic_job(task)
    if kind == "ml":
        return _run_ml_job(task)
    if kind == "rl":
        return _run_rl_job(task)
    raise ValueError(f"Unknown task kind {kind!r}")


def _trimmed_mean_1pct(arr: np.ndarray) -> float:
    n = len(arr)
    if n < 20:
        return float(arr.mean())
    k = max(1, int(0.01 * n))
    s = np.sort(arr)
    return float(s[k:-k].mean()) if 2 * k < n else float(s.mean())


def _paired_se(diffs: np.ndarray) -> float:
    if len(diffs) < 2:
        return 0.0
    return float(diffs.std(ddof=1) / np.sqrt(len(diffs)))


def _aggregate_rows(rows: list[dict], *, phase: str, updates: int) -> dict:
    phase_rows = [r for r in rows if r["phase"] == phase]
    grouped: dict[tuple[str, str, str, int], list[dict]] = {}
    for row in phase_rows:
        key = (row["preset"], row["stage"], row["model"], row["collections"])
        grouped.setdefault(key, []).append(row)

    ref_costs: dict[tuple[str, str, str], float] = {}
    ref_case_vectors: dict[tuple[str, str, str], np.ndarray] = {}
    for (preset, stage, model, col), items in grouped.items():
        if model in ("capped_base_stock", "ml_gbdt_newsvendor", "ml_gbdt_shelf_aware", "hindsight_oracle") and col == 0:
            ref_costs[(preset, stage, model)] = statistics.mean(
                it["metrics"]["mean_cost"] for it in items
            )
            vecs = [it["metrics"].get("case_costs") for it in items if "case_costs" in it["metrics"]]
            if vecs:
                ref_case_vectors[(preset, stage, model)] = np.mean(np.asarray(vecs, dtype=np.float64), axis=0)

    summary: dict[str, dict] = {}
    for preset in sorted({r["preset"] for r in phase_rows}):
        summary[preset] = {}
        stages = sorted({r["stage"] for r in phase_rows if r["preset"] == preset})
        for stage in stages:
            cbs_ref = ref_costs.get((preset, stage, "capped_base_stock"), 0.0)
            ml_ref = ref_costs.get((preset, stage, "ml_gbdt_newsvendor"), 0.0)
            sa_ref = ref_costs.get((preset, stage, "ml_gbdt_shelf_aware"), 0.0)
            or_ref = ref_costs.get((preset, stage, "hindsight_oracle"), 0.0)
            cbs_vec = ref_case_vectors.get((preset, stage, "capped_base_stock"))
            sa_vec = ref_case_vectors.get((preset, stage, "ml_gbdt_shelf_aware"))
            or_vec = ref_case_vectors.get((preset, stage, "hindsight_oracle"))

            final_models: dict[str, dict] = {}
            learning_curves: dict[str, list[dict]] = {}

            models_in_stage = sorted({
                r["model"] for r in phase_rows if r["preset"] == preset and r["stage"] == stage
            })
            for model in models_in_stage:
                cols = sorted({
                    r["collections"]
                    for r in phase_rows
                    if r["preset"] == preset and r["stage"] == stage and r["model"] == model
                })
                for col in cols:
                    items = sorted(grouped[(preset, stage, model, col)], key=lambda x: x["seed"])
                    costs = [it["metrics"]["mean_cost"] for it in items]
                    mean_cost = statistics.mean(costs)
                    sd_cost = statistics.stdev(costs) if len(costs) > 1 else 0.0
                    agg: dict = {
                        "seeds": [it["seed"] for it in items],
                        "n_seeds": len(items),
                        "collections": col,
                        "mean_cost": mean_cost,
                        "std_cost": sd_cost,
                        "min_cost": min(costs),
                        "max_cost": max(costs),
                        "savings_vs_cbs_pct": (100.0 * (cbs_ref - mean_cost) / cbs_ref) if cbs_ref else 0.0,
                        "savings_vs_ml_nv_pct": (100.0 * (ml_ref - mean_cost) / ml_ref) if ml_ref else 0.0,
                        "savings_vs_ml_sa_pct": (100.0 * (sa_ref - mean_cost) / sa_ref) if sa_ref else 0.0,
                        "gap_to_oracle_pct": (100.0 * (mean_cost - or_ref) / or_ref) if or_ref else 0.0,
                        "mean_holding_cost": statistics.mean(it["metrics"]["mean_holding_cost"] for it in items),
                        "mean_shortage_cost": statistics.mean(it["metrics"]["mean_shortage_cost"] for it in items),
                        "mean_spoilage_cost": statistics.mean(it["metrics"]["mean_spoilage_cost"] for it in items),
                        "mean_order_cost": statistics.mean(it["metrics"]["mean_order_cost"] for it in items),
                        "mean_promo_cost": statistics.mean(it["metrics"]["mean_promo_cost"] for it in items),
                        "mean_overflow_cost": statistics.mean(it["metrics"]["mean_overflow_cost"] for it in items),
                        "fill_rate": statistics.mean(it["metrics"]["fill_rate"] for it in items),
                        "order_rate": statistics.mean(it["metrics"]["order_rate"] for it in items),
                        "promo_rate": statistics.mean(it["metrics"]["promo_rate"] for it in items),
                        "wall_seconds_mean": statistics.mean(it["wall_seconds"] for it in items),
                    }
                    case_vecs = [it["metrics"].get("case_costs") for it in items if "case_costs" in it["metrics"]]
                    if case_vecs:
                        mean_case_vec = np.mean(np.asarray(case_vecs, dtype=np.float64), axis=0)
                        q25, med, q75 = np.percentile(mean_case_vec, [25.0, 50.0, 75.0])
                        agg["median_cost"] = float(med)
                        agg["iqr_cost"] = float(q75 - q25)
                        agg["trimmed_mean_1pct"] = _trimmed_mean_1pct(mean_case_vec)
                        if cbs_vec is not None:
                            agg["paired_se_vs_cbs"] = _paired_se(mean_case_vec - cbs_vec)
                            agg["pct_cases_beating_cbs"] = float(100.0 * np.mean(mean_case_vec < cbs_vec))
                        if sa_vec is not None:
                            agg["paired_se_vs_ml_sa"] = _paired_se(mean_case_vec - sa_vec)
                            agg["pct_cases_beating_ml_sa"] = float(100.0 * np.mean(mean_case_vec < sa_vec))
                        if or_vec is not None:
                            agg["paired_se_vs_oracle"] = _paired_se(mean_case_vec - or_vec)
                    if col > 0:
                        learning_curves.setdefault(model, []).append(agg)
                    if col == 0 or col == updates:
                        final_models[model] = agg

            per_seed_final = []
            for r in phase_rows:
                if r["preset"] == preset and r["stage"] == stage and r["collections"] in (0, updates):
                    m_copy = {k: v for k, v in r["metrics"].items() if k != "case_costs"}
                    per_seed_final.append({
                        "model": r["model"],
                        "seed": r["seed"],
                        "collections": r["collections"],
                        "wall_seconds": r["wall_seconds"],
                        **m_copy,
                    })

            summary[preset][stage] = {
                "final_comparison": final_models,
                "learning_curves": learning_curves,
                "per_seed_final": per_seed_final,
            }
    return summary


def _aggregate_telemetry(records: list[dict]) -> dict:
    grouped: dict[tuple[str, str, int], list[dict]] = {}
    for rec in records:
        grouped.setdefault((rec["preset"], rec["model"], rec["step"]), []).append(rec)
    out: dict[str, dict[str, list[dict]]] = {}
    for (preset, model, step), items in sorted(grouped.items()):
        row: dict = {"step": step, "n_seeds": len(items)}
        for k in TELEMETRY_KEYS:
            vals = [float(it[k]) for it in items]
            row[f"{k}_mean"] = statistics.mean(vals)
            row[f"{k}_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        out.setdefault(preset, {}).setdefault(model, []).append(row)
    return out


def _aggregate_daily_profiles(records: list[dict]) -> dict:
    grouped: dict[str, list[list[dict]]] = {}
    for rec in records:
        grouped.setdefault(rec["model"], []).append(rec["profile"])
    out: dict[str, list[dict]] = {}
    metrics = (
        "mean_order",
        "order_rate",
        "promo_rate",
        "promo_rate_expiring",
        "promo_rate_no_expiring",
        "expiring_fraction",
        "mean_spoiled",
        "mean_ending_inventory",
        "mean_lost_sales",
        "mean_total_cost",
    )
    for model, prof_list in sorted(grouped.items()):
        n_days = len(prof_list[0])
        merged: list[dict] = []
        for d in range(n_days):
            day_entry: dict = {"day": d + 1, "n_seeds": len(prof_list)}
            for m in metrics:
                vals = [float(p[d][m]) for p in prof_list]
                day_entry[m] = statistics.mean(vals)
            merged.append(day_entry)
        out[model] = merged
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "phase",
        "preset",
        "stage",
        "model",
        "family",
        "seed",
        "collections",
        "wall_seconds",
        "episodes",
        "stores",
        "mean_cost",
        "mean_holding_cost",
        "mean_shortage_cost",
        "mean_spoilage_cost",
        "mean_order_cost",
        "mean_promo_cost",
        "mean_overflow_cost",
        "mean_ending_inventory",
        "mean_spoiled_units",
        "fill_rate",
        "order_rate",
        "promo_rate",
        "store_macro_mean_cost",
        "case_ids_sha256",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in sorted(
            rows,
            key=lambda x: (x["phase"], x["preset"], x["stage"], x["model"], x["collections"], x["seed"]),
        ):
            m = r["metrics"]
            writer.writerow({
                "phase": r["phase"],
                "preset": r["preset"],
                "stage": r["stage"],
                "model": r["model"],
                "family": r["family"],
                "seed": r["seed"],
                "collections": r["collections"],
                "wall_seconds": r["wall_seconds"],
                **{k: m.get(k) for k in fieldnames[8:]},
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-49", type=Path, required=True)
    parser.add_argument("--replay-70", type=Path, required=True)
    parser.add_argument("--presets", nargs="+", choices=DEFAULT_PRESETS, default=list(DEFAULT_PRESETS))
    parser.add_argument("--algos", nargs="+", default=list(DEFAULT_ALGOS))
    parser.add_argument("--arch", default="hurdle_mlp")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--episodes-per-update", type=int, default=64)
    parser.add_argument("--checkpoints", nargs="+", type=int, default=list(DEFAULT_CHECKPOINTS))
    parser.add_argument("--telemetry-stride", type=int, default=10)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1.5e-3)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--ml-max-samples", type=int, default=15000)
    parser.add_argument("--ml-tune-cases", type=int, default=256)
    parser.add_argument("--ml-min-batch-grid", nargs="+", type=int, default=[1, 3, 5, 8, 12])
    parser.add_argument(
        "--algo-settings", type=Path, default=None,
        help="JSON {algo: {learning_rate, group_size, epochs}} chosen on the validation period",
    )
    parser.add_argument("--eval-cases", type=int, default=512)
    parser.add_argument("--eval-seed", type=int, default=43)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--include-ablation", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    t_campaign = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    val_checkpoints = sorted({c for c in args.checkpoints if 1 <= c <= args.updates} | {args.updates})
    replay_49_str = str(args.replay_49.resolve())
    replay_70_str = str(args.replay_70.resolve())

    algo_settings = json.loads(args.algo_settings.read_text(encoding="utf-8")) if args.algo_settings else {}
    if unknown := set(algo_settings) - set(DEFAULT_ALGOS):
        parser.error(f"--algo-settings names unknown algorithms: {sorted(unknown)}")
    tasks: list[dict] = []
    phases = [
        ("validation_49", replay_49_str, "train", 49, ["validation"], val_checkpoints),
        ("refit_70", replay_70_str, "refit", 70, ["final", "unseen", "unseen_val"], [args.updates]),
    ]
    for phase, replay_path, train_stage, fit_days, eval_stages, cps in phases:
        collect_tel = phase == "validation_49"
        for preset in args.presets:
            tasks.append({
                "kind": "oracle",
                "phase": phase,
                "preset": preset,
                "replay_path": replay_path,
                "fit_days": fit_days,
                "eval_stages": eval_stages,
            })
            tasks.append({
                "kind": "heuristic",
                "phase": phase,
                "preset": preset,
                "replay_path": replay_path,
                "fit_days": fit_days,
                "eval_stages": eval_stages,
            })
            for seed in args.seeds:
                tasks.append({
                    "kind": "ml",
                    "phase": phase,
                    "preset": preset,
                    "seed": seed,
                    "replay_path": replay_path,
                    "train_stage": train_stage,
                    "fit_days": fit_days,
                    "eval_stages": eval_stages,
                })
                for algo in args.algos:
                    tasks.append({
                        "kind": "rl",
                        "phase": phase,
                        "preset": preset,
                        "algo": algo,
                        "seed": seed,
                        "replay_path": replay_path,
                        "train_stage": train_stage,
                        "fit_days": fit_days,
                        "eval_stages": eval_stages,
                        "checkpoints": cps,
                        "collect_telemetry": collect_tel,
                        **algo_settings.get(algo, {}),
                    })

    if args.include_ablation:
        for ab_preset in ABLATION_PRESETS:
            tasks.append({
                "kind": "oracle",
                "phase": "ablation_49",
                "preset": ab_preset,
                "replay_path": replay_49_str,
                "fit_days": 49,
                "eval_stages": ["validation"],
            })
            tasks.append({
                "kind": "heuristic",
                "phase": "ablation_49",
                "preset": ab_preset,
                "replay_path": replay_49_str,
                "fit_days": 49,
                "eval_stages": ["validation"],
            })
            for seed in args.seeds:
                tasks.append({
                    "kind": "ml",
                    "phase": "ablation_49",
                    "preset": ab_preset,
                    "seed": seed,
                    "replay_path": replay_49_str,
                    "train_stage": "train",
                    "fit_days": 49,
                    "eval_stages": ["validation"],
                })
                for algo in args.algos:
                    tasks.append({
                        "kind": "rl",
                        "phase": "ablation_49",
                        "preset": ab_preset,
                        "algo": algo,
                        "seed": seed,
                        "replay_path": replay_49_str,
                        "train_stage": "train",
                        "fit_days": 49,
                        "eval_stages": ["validation"],
                        "checkpoints": [args.updates],
                        "collect_telemetry": False,
                        **algo_settings.get(algo, {}),
                    })

    cfg_dict = {
        "eval_cases": args.eval_cases,
        "eval_seed": args.eval_seed,
        "updates": args.updates,
        "episodes_per_update": args.episodes_per_update,
        "hidden_size": args.hidden_size,
        "learning_rate": args.learning_rate,
        "group_size": args.group_size,
        "arch": args.arch,
        "minibatch_size": args.minibatch_size,
        "ml_max_samples": args.ml_max_samples,
        "ml_tune_cases": args.ml_tune_cases,
        "ml_min_batch_grid": list(args.ml_min_batch_grid),
        "telemetry_stride": args.telemetry_stride,
        "model_dir": str(args.output_dir / "models"),
    }
    print(
        f"[campaign] dispatching {len(tasks)} jobs across {args.workers} workers "
        f"(presets={args.presets}, algos={args.algos}, seeds={args.seeds}, updates={args.updates}, hidden={args.hidden_size})",
        file=sys.stderr,
        flush=True,
    )

    all_rows: list[dict] = []
    all_telemetry: list[dict] = []
    all_daily_profiles: list[dict] = []
    cache_dir = args.output_dir / ".job_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    pending_tasks: list[tuple[dict, Path]] = []
    cached_hits = 0
    for task in tasks:
        task_id = hashlib.sha1(
            json.dumps({"task": task, "cfg": cfg_dict}, sort_keys=True).encode(),
        ).hexdigest()[:16]
        cache_file = cache_dir / f"{task_id}.json"
        if cache_file.exists():
            res = json.loads(cache_file.read_text(encoding="utf-8"))
            all_rows.extend(res["rows"])
            all_telemetry.extend(res["telemetry"])
            all_daily_profiles.extend(res["daily_profiles"])
            cached_hits += 1
        else:
            pending_tasks.append((task, cache_file))

    completed = cached_hits
    if cached_hits > 0:
        print(
            f"[campaign] restored {cached_hits}/{len(tasks)} cached jobs; submitting {len(pending_tasks)} remaining",
            file=sys.stderr,
            flush=True,
        )

    if pending_tasks:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(cfg_dict,),
        ) as pool:
            futures = {pool.submit(_execute_task, task): cache_file for task, cache_file in pending_tasks}
            for fut in as_completed(futures):
                cache_file = futures[fut]
                res = fut.result()
                tmp_file = cache_file.with_suffix(".tmp")
                tmp_file.write_text(json.dumps(res, allow_nan=False), encoding="utf-8")
                tmp_file.replace(cache_file)
                all_rows.extend(res["rows"])
                all_telemetry.extend(res["telemetry"])
                all_daily_profiles.extend(res["daily_profiles"])
                completed += 1
                if completed % 15 == 0 or completed == len(tasks):
                    elapsed = time.perf_counter() - t_campaign
                    print(
                        f"[campaign] {completed}/{len(tasks)} jobs finished ({elapsed:.1f}s elapsed)",
                        file=sys.stderr,
                        flush=True,
                    )

    total_wall = round(time.perf_counter() - t_campaign, 2)
    meta = {
        "replay_49": str(args.replay_49),
        "replay_70": str(args.replay_70),
        "presets": list(args.presets),
        "algos": list(args.algos),
        "arch": args.arch,
        "hidden_size": args.hidden_size,
        "minibatch_size": args.minibatch_size,
        "group_size": args.group_size,
        "learning_rate": args.learning_rate,
        "algo_settings": algo_settings,
        "ml_tune_cases": args.ml_tune_cases,
        "ml_min_batch_grid": list(args.ml_min_batch_grid),
        "seeds": list(args.seeds),
        "updates": args.updates,
        "episodes_per_update": args.episodes_per_update,
        "checkpoints": val_checkpoints,
        "eval_cases": args.eval_cases,
        "eval_seed": args.eval_seed,
        "workers": args.workers,
        "total_wall_seconds": total_wall,
    }
    val_summary = {
        **meta,
        "phase": "validation_49",
        "results": _aggregate_rows(all_rows, phase="validation_49", updates=args.updates),
    }
    final_summary = {
        **meta,
        "phase": "refit_70",
        "results": _aggregate_rows(all_rows, phase="refit_70", updates=args.updates),
    }
    (args.output_dir / "validation_49_results.json").write_text(
        json.dumps(val_summary, indent=2, allow_nan=False), encoding="utf-8",
    )
    (args.output_dir / "final_unseen_70_results.json").write_text(
        json.dumps(final_summary, indent=2, allow_nan=False), encoding="utf-8",
    )

    if args.include_ablation:
        ab_raw = _aggregate_rows(all_rows, phase="ablation_49", updates=args.updates)
        ladder = {
            "S0_v0": val_summary["results"].get("v0", {}).get("validation", {}),
            **{name: ab_raw.get(name, {}).get("validation", {}) for name in ABLATION_PRESETS},
            "S3_v1_perish": val_summary["results"].get("v1", {}).get("validation", {}),
            "S4_v2_promo": val_summary["results"].get("v2", {}).get("validation", {}),
        }
        (args.output_dir / "ablation_ladder.json").write_text(
            json.dumps({**meta, "ladder": ladder}, indent=2, allow_nan=False),
            encoding="utf-8",
        )

    telemetry_payload = {
        **meta,
        "telemetry_stride": args.telemetry_stride,
        "curves": _aggregate_telemetry(all_telemetry),
    }
    (args.output_dir / "telemetry_curves.json").write_text(
        json.dumps(telemetry_payload, indent=2, allow_nan=False), encoding="utf-8",
    )

    if all_daily_profiles:
        daily_payload = {
            **meta,
            "preset": "v2",
            "stage": "validation",
            "profiles": _aggregate_daily_profiles(all_daily_profiles),
        }
        (args.output_dir / "daily_profiles_v2.json").write_text(
            json.dumps(daily_payload, indent=2, allow_nan=False), encoding="utf-8",
        )

    _write_csv(args.output_dir / "all_trials.csv", all_rows)
    print(json.dumps({
        "status": "completed",
        "jobs": len(tasks),
        "rows": len(all_rows),
        "telemetry_points": len(all_telemetry),
        "total_wall_seconds": total_wall,
        "output_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
