"""Undiscounted decision steps, batch samplers, and on-policy episode rollouts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch

from inventory_sim.env import EPISODE_DAYS, LEAD_TIME, ScenarioKey

DECISIONS = EPISODE_DAYS - LEAD_TIME


def _forced_action(obs) -> int | None:
    if "action_mask" in obs:
        mask = obs["action_mask"]
        if int(np.sum(mask)) == 1:
            return int(np.flatnonzero(mask)[0])
        return None
    if not obs["order_allowed"]:
        return 0
    return None


def _sample_key(source, rng: np.random.Generator) -> ScenarioKey:
    if hasattr(source, "sample_key"):
        return source.sample_key(rng)
    return source.sample(rng).key


class DecisionEnv(gym.Wrapper):
    """Fold tail rewards for training. Use the raw environment for daily diagnostics."""

    def step(self, action):
        obs, reward, terminated, truncated, _ = self.env.step(action)
        while not (terminated or truncated):
            forced = _forced_action(obs)
            if forced is None:
                break
            obs, tail_reward, terminated, truncated, _ = self.env.step(forced)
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
    action_masks: torch.Tensor | None = None
    group_size: int = 1


@dataclass(frozen=True)
class UniformBatchSampler:
    """Sample independent scenario keys with deterministic per-episode CRN-independent seeds."""

    seeded: bool = True

    def sample(
        self,
        source,
        batch_episodes: int,
        rng: np.random.Generator,
    ) -> tuple[list[ScenarioKey], list[int | None] | None]:
        if batch_episodes < 1:
            raise ValueError("batch_episodes must be positive")
        keys = [_sample_key(source, rng) for _ in range(batch_episodes)]
        seeds: list[int | None] | None = (
            [int(rng.integers(0, 2**31 - 1)) for _ in range(batch_episodes)]
            if self.seeded
            else None
        )
        return keys, seeds


@dataclass(frozen=True)
class GroupedBatchSampler:
    """Sample repeated scenario groups with optional shared CRN episode seeds."""

    group_size: int = 4
    crn: bool = True

    def __post_init__(self) -> None:
        if self.group_size < 1:
            raise ValueError("group_size must be at least 1")

    def sample(
        self,
        source,
        batch_episodes: int,
        rng: np.random.Generator,
    ) -> tuple[list[ScenarioKey], list[int | None] | None]:
        if batch_episodes < 1 or batch_episodes % self.group_size != 0:
            raise ValueError("batch_episodes must be a positive multiple of group_size")
        num_groups = batch_episodes // self.group_size
        keys: list[ScenarioKey] = []
        seeds: list[int | None] | None = [] if self.crn else None
        for _ in range(num_groups):
            key = _sample_key(source, rng)
            keys.extend([key] * self.group_size)
            if seeds is not None:
                seed = int(rng.integers(0, 2**31 - 1))
                seeds.extend([seed] * self.group_size)
        return keys, seeds


@torch.no_grad()
def collect_rollouts(
    envs,
    scenario_ids,
    policy,
    encode,
    generator,
    *,
    episode_seeds: Sequence[int | None] | None = None,
    group_size: int = 1,
) -> Rollout:
    """Collect one fresh trajectory per key. Repeated keys share replay, not actions."""
    keys = tuple(scenario_ids)
    if len(envs) != len(keys) or not keys:
        raise ValueError("provide one environment per scenario ID")
    if group_size < 1:
        raise ValueError("group_size must be at least 1")
    if episode_seeds is not None and len(episode_seeds) != len(keys):
        raise ValueError("provide one episode seed per scenario ID")

    device = next(policy.parameters()).device
    observations = []
    for index, (env, key) in enumerate(zip(envs, keys, strict=True)):
        reset_kwargs: dict = {"options": {"scenario_id": key}}
        if episode_seeds is not None and episode_seeds[index] is not None:
            reset_kwargs["seed"] = episode_seeds[index]
        observations.append(env.reset(**reset_kwargs)[0])

    has_masks = "action_mask" in observations[0]
    features_by_step, actions_by_step, log_probs_by_step = [], [], []
    rewards_by_step, values_by_step = [], []
    masks_by_step = [] if has_masks else None

    while True:
        if any(_forced_action(obs) is not None for obs in observations):
            raise RuntimeError("rollout attempted to sample a forced single-choice action")
        features = torch.as_tensor(np.stack([encode(obs) for obs in observations]), device=device)
        if masks_by_step is not None:
            masks = torch.as_tensor(
                np.stack([obs["action_mask"] for obs in observations]),
                dtype=torch.bool,
                device=device,
            )
            distribution, values = policy.distribution(features, action_mask=masks)
            masks_by_step.append(masks)
        else:
            distribution, values = policy.distribution(features)
        actions = torch.multinomial(distribution.probs, 1, generator=generator).squeeze(-1)
        transitions = [
            env.step(action) for env, action in zip(envs, actions.tolist(), strict=True)
        ]
        observations, rewards, terminated, truncated, _ = zip(*transitions, strict=True)
        if any(truncated):
            raise RuntimeError("rollout truncated unexpectedly before episode termination")
        if any(terminated) and not all(terminated):
            raise RuntimeError("rollout environments terminated on different decision steps")

        features_by_step.append(features)
        actions_by_step.append(actions)
        log_probs_by_step.append(distribution.log_prob(actions))
        rewards_by_step.append(torch.tensor(rewards, dtype=torch.float32, device=device))
        values_by_step.append(values)
        if all(terminated):
            break

    return Rollout(
        scenario_ids=keys,
        observations=torch.stack(features_by_step, dim=1),
        actions=torch.stack(actions_by_step, dim=1),
        log_probs=torch.stack(log_probs_by_step, dim=1),
        rewards=torch.stack(rewards_by_step, dim=1),
        values=torch.stack(values_by_step, dim=1),
        action_masks=torch.stack(masks_by_step, dim=1) if masks_by_step is not None else None,
        group_size=group_size,
    )
