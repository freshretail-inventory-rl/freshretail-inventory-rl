"""Train a shared RL policy on replay scenarios across v0/v1/v2 MDPs and plug-and-play algorithms."""

from __future__ import annotations

import argparse
from copy import deepcopy
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from inventory_sim.baselines import CappedBaseStock, PerishableCappedBaseStock, evaluate
from inventory_sim.calibration import calibrate_env_config
from inventory_sim.config import EnvConfig
from inventory_sim.env import InventoryEnv
from inventory_sim.rl.advantages import GAE
from inventory_sim.rl.dqn import DoubleDQNTrainer, greedy_q_action
from inventory_sim.rl.policy import ActorCritic, ObservationEncoder, greedy_action
from inventory_sim.rl.ppo import PPO
from inventory_sim.rl.registry import build_experiment
from inventory_sim.rl.rollout import DECISIONS, DecisionEnv, UniformBatchSampler, collect_rollouts
from inventory_sim.scenarios import ScenarioSource


def run(
    source,
    encoder,
    policy,
    estimator,
    optimizer,
    *,
    updates,
    episodes_per_update,
    seed,
    config: EnvConfig | None = None,
    sampler=None,
):
    cfg = config or EnvConfig()
    if isinstance(optimizer, DoubleDQNTrainer):
        def _log_dqn(update: int, stats: dict[str, float]) -> None:
            if update == 1 or update % max(1, updates // 10) == 0 or update == updates:
                print(json.dumps({"update": update, **stats}), file=sys.stderr, flush=True)

        optimizer.train(
            source,
            encoder,
            updates=updates,
            episodes_per_update=episodes_per_update,
            seed=seed,
            config=cfg,
            checkpoint_callback=_log_dqn,
        )
        return

    batch_sampler = sampler or UniformBatchSampler()
    group_size = getattr(batch_sampler, "group_size", 1)

    scenario_rng = np.random.default_rng(seed)
    device = next(policy.parameters()).device
    action_rng = torch.Generator(device=device).manual_seed(seed)
    update_rng = torch.Generator(device=device).manual_seed(seed + 1)
    envs = [DecisionEnv(InventoryEnv(source, config=cfg)) for _ in range(episodes_per_update)]
    try:
        for update in range(1, updates + 1):
            keys, episode_seeds = batch_sampler.sample(source, episodes_per_update, scenario_rng)
            rollout = collect_rollouts(
                envs,
                keys,
                policy,
                encoder,
                action_rng,
                episode_seeds=episode_seeds,
                group_size=group_size,
            )
            losses = optimizer.update(rollout, estimator.estimate(rollout), update_rng)
            if update == 1 or update % max(1, updates // 10) == 0 or update == updates:
                print(
                    json.dumps(
                        {
                            "update": update,
                            "rollout_mean_cost": -rollout.rewards.sum(dim=1).mean().item(),
                            **losses,
                        }
                    ),
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        for env in envs:
            env.close()


def save_checkpoint(path: Path, model, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
        torch.save({"model_state": model.state_dict(), "report": report}, temp)
        temp.flush()
        os.link(temp.name, path)


def _optimizer_metadata(optimizer, learning_rate: float) -> dict:
    meta = {
        "name": type(optimizer).__name__.lower(),
        "learning_rate": learning_rate,
        "entropy_weight": optimizer.entropy_weight,
        "value_weight": optimizer.value_weight,
        "normalize_advantages": optimizer.normalize_advantages,
    }
    if hasattr(optimizer, "epochs"):
        meta["epochs"] = optimizer.epochs
    if hasattr(optimizer, "minibatch_size"):
        meta["minibatch_size"] = optimizer.minibatch_size
    if hasattr(optimizer, "clip"):
        meta["clip"] = optimizer.clip
    return meta


def _estimator_metadata(estimator, algo: str) -> dict:
    meta: dict = {
        "name": algo,
        "gamma": 1.0,
        "reward_scale": getattr(estimator, "reward_scale", 100.0),
    }
    if hasattr(estimator, "lam"):
        meta["lambda"] = estimator.lam
    if hasattr(estimator, "group_size"):
        meta["group_size"] = estimator.group_size
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="inventory_replay_49.parquet")
    parser.add_argument("--output", type=Path, required=True, help="Path for a new .pt checkpoint")
    parser.add_argument("--preset", choices=("v0", "v1", "v2"), default="v0")
    parser.add_argument(
        "--algo",
        choices=("ppo_gae", "ppo_mc", "grpo", "rloo", "rloo_ppo", "reinforce", "a2c", "dqn"),
        default="ppo_gae",
    )
    parser.add_argument("--arch", choices=("mlp", "res_mlp", "factored_mlp", "joint_mlp", "hurdle_mlp", "q_net", "hurdle_q_net"), default="mlp")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--calibrate-promo-lifts", action="store_true")
    parser.add_argument("--updates", type=int, default=30)
    parser.add_argument("--episodes-per-update", type=int, default=32)
    parser.add_argument(
        "--validation-limit",
        type=int,
        default=512,
        help="Size of the seeded paired subset. Use 0 to evaluate all cases.",
    )
    parser.add_argument(
        "--validation-seed",
        type=int,
        default=43,
        help="Fixed subset seed shared across training runs",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Use one visible GPU with --device cuda; CPU remains the default",
    )
    args = parser.parse_args()
    if min(args.updates, args.episodes_per_update, args.hidden_size, args.group_size) < 1:
        parser.error("updates, episodes per update, hidden size and group size must be positive")
    if args.validation_limit < 0 or not all(
        0 <= seed < 2**32 - 1 for seed in (args.seed, args.validation_seed)
    ):
        parser.error("validation limit must be nonnegative and seeds must be in [0, 2**32-2]")
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"checkpoint already exists: {args.output}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is unavailable")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)

    cfg = EnvConfig.from_preset(args.preset)
    if args.calibrate_promo_lifts and cfg.promo_enabled:
        cfg = calibrate_env_config(cfg, args.replay, fit_days=49)

    source = ScenarioSource.from_parquet(args.replay, "train")
    encoder = ObservationEncoder(source.categories, config=cfg)

    if args.preset == "v0" and args.algo == "ppo_gae" and args.arch == "mlp":
        policy = ActorCritic(encoder.size, args.hidden_size, num_actions=cfg.num_actions).to(args.device)
        estimator = GAE()
        optimizer = PPO(policy, learning_rate=args.learning_rate)
        sampler = UniformBatchSampler()
    else:
        policy, estimator, optimizer, sampler = build_experiment(
            args.arch,
            args.algo,
            observation_size=encoder.size,
            hidden_size=args.hidden_size,
            config=cfg,
            learning_rate=args.learning_rate,
            group_size=args.group_size,
        )
        policy = policy.to(args.device)

    initial = deepcopy(policy).eval()
    run(
        source,
        encoder,
        policy,
        estimator,
        optimizer,
        updates=args.updates,
        episodes_per_update=args.episodes_per_update,
        seed=args.seed,
        config=cfg,
        sampler=sampler,
    )
    del source

    validation = ScenarioSource.from_parquet(args.replay, "validation")
    keys = list(validation.keys())
    if 0 < args.validation_limit < len(keys):
        rng = np.random.default_rng(args.validation_seed)
        selected = np.sort(rng.choice(len(keys), size=args.validation_limit, replace=False))
        keys = [keys[index] for index in selected]
    policy.eval()
    env = InventoryEnv(validation, config=cfg, diagnostics=True)
    eval_fn = greedy_q_action if hasattr(policy, "q_values") else greedy_action
    eval_policies = {
        "initial_ppo": partial(eval_fn, initial, encoder),
        "trained_ppo": partial(eval_fn, policy, encoder),
        "capped_base_stock": CappedBaseStock(order_cap=cfg.max_order),
    }
    if not cfg.is_v0_compat:
        eval_policies["perishable_cbs"] = PerishableCappedBaseStock(
            order_cap=cfg.max_order,
            fixed_order_cost=cfg.fixed_order_cost,
            promo_enabled=cfg.promo_enabled,
            lifo_share=cfg.lifo_share,
            max_order=cfg.max_order,
        )
    try:
        metrics = evaluate(env, keys, eval_policies, eval_seed=args.validation_seed)
    finally:
        env.close()

    with args.replay.open("rb") as replay_file:
        replay_hash = hashlib.file_digest(replay_file, "sha256").hexdigest()
    validation_hash = hashlib.sha256(json.dumps(keys).encode()).hexdigest()
    decisions_per_ep = cfg.episode_days if cfg.promo_enabled else DECISIONS
    report = {
        "checkpoint_version": 2 if not cfg.is_v0_compat else 1,
        "preset": cfg.name,
        "arch": args.arch,
        "algo": args.algo,
        "env_config": cfg.to_dict(),
        "replay": str(args.replay),
        "replay_sha256": replay_hash,
        "seed": args.seed,
        "versions": {"torch": str(torch.__version__), "numpy": np.__version__},
        "device": str(next(policy.parameters()).device),
        "gpu_name": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "hidden_size": args.hidden_size,
        "categories": encoder.categories,
        "optimizer": _optimizer_metadata(optimizer, args.learning_rate),
        "estimator": _estimator_metadata(
            estimator, "gae" if args.algo == "ppo_gae" else args.algo,
        ),
        "updates": args.updates,
        "episodes_per_update": args.episodes_per_update,
        "training_episodes": args.updates * args.episodes_per_update,
        "training_decisions": args.updates * args.episodes_per_update * decisions_per_ep,
        "evaluation": {
            "stage": "validation",
            "selection_seed": args.validation_seed,
            "policy_action_selection": "argmax",
            "cases": len(keys),
            "case_ids_sha256": validation_hash,
            "metrics": metrics,
        },
    }
    save_checkpoint(args.output, policy, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
