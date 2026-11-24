"""Train a shared PPO-GAE policy on the 49-day replay and compare on validation."""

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

from inventory_sim.baselines import CappedBaseStock, evaluate
from inventory_sim.env import InventoryEnv
from inventory_sim.rl.advantages import GAE
from inventory_sim.rl.policy import ActorCritic, ObservationEncoder, greedy_action
from inventory_sim.rl.ppo import PPO
from inventory_sim.rl.rollout import DECISIONS, DecisionEnv, collect_rollouts
from inventory_sim.scenarios import ScenarioSource


def run(source, encoder, policy, estimator, optimizer, *, updates, episodes_per_update, seed):
    scenario_rng = np.random.default_rng(seed)
    device = next(policy.parameters()).device
    action_rng = torch.Generator(device=device).manual_seed(seed)
    update_rng = torch.Generator(device=device).manual_seed(seed + 1)
    envs = [DecisionEnv(InventoryEnv(source)) for _ in range(episodes_per_update)]
    try:
        for update in range(1, updates + 1):
            keys = [source.sample_key(scenario_rng) for _ in envs]
            rollout = collect_rollouts(envs, keys, policy, encoder, action_rng)
            losses = optimizer.update(rollout, estimator.estimate(rollout), update_rng)
            if update == 1 or update % max(1, updates // 10) == 0 or update == updates:
                print(json.dumps({
                    "update": update,
                    "rollout_mean_cost": -rollout.rewards.sum(dim=1).mean().item(),
                    **losses,
                }), file=sys.stderr, flush=True)
    finally:
        for env in envs:
            env.close()


def save_checkpoint(path: Path, model, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
        torch.save({"model_state": model.state_dict(), "report": report}, temp)
        temp.flush()
        os.link(temp.name, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="inventory_replay_49.parquet")
    parser.add_argument("--output", type=Path, required=True, help="Path for a new .pt checkpoint")
    parser.add_argument("--updates", type=int, default=30)
    parser.add_argument("--episodes-per-update", type=int, default=32)
    parser.add_argument("--validation-limit", type=int, default=512,
                        help="Size of the seeded paired subset. Use 0 to evaluate all cases.")
    parser.add_argument("--validation-seed", type=int, default=43,
                        help="Fixed subset seed shared across training runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Use one visible GPU with --device cuda; CPU remains the default")
    args = parser.parse_args()
    if min(args.updates, args.episodes_per_update, args.hidden_size) < 1:
        parser.error("updates, episodes per update and hidden size must be positive")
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
    source = ScenarioSource.from_parquet(args.replay, "train")
    encoder = ObservationEncoder(source.categories)
    policy = ActorCritic(encoder.size, args.hidden_size).to(args.device)
    initial = deepcopy(policy).eval()
    estimator = GAE()
    optimizer = PPO(policy, learning_rate=args.learning_rate)
    run(source, encoder, policy, estimator, optimizer,
        updates=args.updates, episodes_per_update=args.episodes_per_update, seed=args.seed)
    del source

    validation = ScenarioSource.from_parquet(args.replay, "validation")
    keys = list(validation.keys())
    if 0 < args.validation_limit < len(keys):
        rng = np.random.default_rng(args.validation_seed)
        selected = np.sort(rng.choice(len(keys), size=args.validation_limit, replace=False))
        keys = [keys[index] for index in selected]
    policy.eval()
    env = InventoryEnv(validation, diagnostics=True)
    try:
        metrics = evaluate(env, keys, {
            "initial_ppo": partial(greedy_action, initial, encoder),
            "trained_ppo": partial(greedy_action, policy, encoder),
            "capped_base_stock": CappedBaseStock(),
        })
    finally:
        env.close()

    with args.replay.open("rb") as replay_file:
        replay_hash = hashlib.file_digest(replay_file, "sha256").hexdigest()
    validation_hash = hashlib.sha256(json.dumps(keys).encode()).hexdigest()
    report = {
        "checkpoint_version": 1,
        "replay": str(args.replay),
        "replay_sha256": replay_hash,
        "seed": args.seed,
        "versions": {"torch": str(torch.__version__), "numpy": np.__version__},
        "device": str(next(policy.parameters()).device),
        "gpu_name": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "hidden_size": args.hidden_size,
        "categories": encoder.categories,
        "optimizer": {
            "learning_rate": args.learning_rate, "epochs": optimizer.epochs,
            "minibatch_size": optimizer.minibatch_size, "clip": optimizer.clip,
            "entropy_weight": optimizer.entropy_weight, "value_weight": optimizer.value_weight,
            "normalize_advantages": optimizer.normalize_advantages,
        },
        "estimator": {"name": "gae", "gamma": 1.0, "lambda": estimator.lam,
                      "reward_scale": estimator.reward_scale},
        "updates": args.updates,
        "episodes_per_update": args.episodes_per_update,
        "training_episodes": args.updates * args.episodes_per_update,
        "training_decisions": args.updates * args.episodes_per_update * DECISIONS,
        "evaluation": {"stage": "validation", "selection_seed": args.validation_seed,
                       "policy_action_selection": "argmax", "cases": len(keys),
                       "case_ids_sha256": validation_hash, "metrics": metrics},
    }
    save_checkpoint(args.output, policy, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
