"""Undiscounted decision steps and on-policy collection of complete episodes."""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch

from inventory_sim.env import EPISODE_DAYS, LEAD_TIME, ScenarioKey

DECISIONS = EPISODE_DAYS - LEAD_TIME


class DecisionEnv(gym.Wrapper):
    """Fold tail rewards for training. Use the raw environment for daily diagnostics."""

    def step(self, action):
        obs, reward, terminated, truncated, _ = self.env.step(action)
        while not (terminated or truncated) and not obs["order_allowed"]:
            obs, tail_reward, terminated, truncated, _ = self.env.step(0)
            reward += tail_reward
        return obs, reward, terminated, truncated, {}


@dataclass(frozen=True)
class Rollout:
    """Tensors indexed by episode then decision, with one ID per episode."""

    scenario_ids: tuple[ScenarioKey, ...]
    observations: torch.Tensor
    actions: torch.Tensor
    log_probs: torch.Tensor
    rewards: torch.Tensor
    values: torch.Tensor


@torch.no_grad()
def collect_rollouts(envs, scenario_ids, policy, encode, generator) -> Rollout:
    """Collect one fresh trajectory per key. Repeated keys share replay, not actions."""
    keys = tuple(scenario_ids)
    if len(envs) != len(keys) or not keys:
        raise ValueError("provide one environment per scenario ID")
    device = next(policy.parameters()).device
    observations = [
        env.reset(options={"scenario_id": key})[0]
        for env, key in zip(envs, keys, strict=True)
    ]
    features_by_step, actions_by_step, log_probs_by_step = [], [], []
    rewards_by_step, values_by_step = [], []
    for step in range(DECISIONS):
        if not all(obs["order_allowed"] for obs in observations):
            raise RuntimeError("rollout attempted to sample a forced no-order action")
        features = torch.as_tensor(np.stack([encode(obs) for obs in observations]), device=device)
        distribution, values = policy.distribution(features)
        actions = torch.multinomial(distribution.probs, 1, generator=generator).squeeze(-1)
        transitions = [
            env.step(action) for env, action in zip(envs, actions.tolist(), strict=True)
        ]
        observations, rewards, terminated, truncated, _ = zip(*transitions, strict=True)
        if any(truncated) or not all(done == (step == DECISIONS - 1) for done in terminated):
            raise RuntimeError("rollout did not finish exactly at the last inventory decision")

        features_by_step.append(features)
        actions_by_step.append(actions)
        log_probs_by_step.append(distribution.log_prob(actions))
        rewards_by_step.append(torch.tensor(rewards, dtype=torch.float32, device=device))
        values_by_step.append(values)

    return Rollout(
        scenario_ids=keys,
        observations=torch.stack(features_by_step, dim=1),
        actions=torch.stack(actions_by_step, dim=1),
        log_probs=torch.stack(log_probs_by_step, dim=1),
        rewards=torch.stack(rewards_by_step, dim=1),
        values=torch.stack(values_by_step, dim=1),
    )
