"""Convert the collected rewards and value predictions into optimizer targets."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch

from .rollout import Rollout


def _reward_to_go(scaled_rewards: torch.Tensor) -> torch.Tensor:
    returns = torch.empty_like(scaled_rewards)
    running = torch.zeros_like(scaled_rewards[:, 0])
    for step in reversed(range(scaled_rewards.shape[1])):
        running = scaled_rewards[:, step] + running
        returns[:, step] = running
    return returns


@dataclass(frozen=True)
class AdvantageTargets:
    advantages: torch.Tensor
    returns: torch.Tensor | None


@dataclass(frozen=True)
class GAE:
    lam: float = 0.95
    reward_scale: float = 100.0

    def __post_init__(self):
        if not 0 <= self.lam <= 1 or not (isfinite(self.reward_scale) and self.reward_scale > 0):
            raise ValueError("GAE requires lambda in [0, 1] and positive finite reward scale")

    @torch.no_grad()
    def estimate(self, rollout: Rollout) -> AdvantageTargets:
        """Use gamma=1 and zero terminal bootstrap on complete episode rows."""
        rewards, values = rollout.rewards, rollout.values
        if rewards.ndim != 2 or rewards.shape != values.shape or rewards.numel() == 0:
            raise ValueError("expected matching, nonempty episode-by-decision tensors")
        scaled_rewards = rewards / self.reward_scale
        advantages = torch.empty_like(values)
        trace = next_value = torch.zeros_like(values[:, 0])
        for step in reversed(range(rewards.shape[1])):
            delta = scaled_rewards[:, step] + next_value - values[:, step]
            trace = delta + self.lam * trace
            advantages[:, step] = trace
            next_value = values[:, step]
        return AdvantageTargets(advantages, advantages + values)


@dataclass(frozen=True)
class MonteCarloReturn:
    """Undiscounted Monte-Carlo reward-to-go targets with optional value baseline."""

    use_critic: bool = True
    reward_scale: float = 100.0

    def __post_init__(self):
        if not (isfinite(self.reward_scale) and self.reward_scale > 0):
            raise ValueError("MonteCarloReturn requires positive finite reward scale")

    @torch.no_grad()
    def estimate(self, rollout: Rollout) -> AdvantageTargets:
        rewards, values = rollout.rewards, rollout.values
        if rewards.ndim != 2 or rewards.shape != values.shape or rewards.numel() == 0:
            raise ValueError("expected matching, nonempty episode-by-decision tensors")
        returns = _reward_to_go(rewards / self.reward_scale)
        if self.use_critic:
            return AdvantageTargets(returns - values, returns)
        return AdvantageTargets(returns, None)


@dataclass(frozen=True)
class GroupRelativeAdvantage:
    """Critic-free leave-one-out group baseline for GRPO and RLOO."""

    group_size: int = 4
    step_level: bool = False
    normalize_std: bool = True
    reward_scale: float = 100.0

    def __post_init__(self):
        if self.group_size < 2 or not (isfinite(self.reward_scale) and self.reward_scale > 0):
            raise ValueError(
                "GroupRelativeAdvantage requires group_size >= 2 and positive finite reward scale",
            )

    @torch.no_grad()
    def estimate(self, rollout: Rollout) -> AdvantageTargets:
        rewards = rollout.rewards
        if rewards.ndim != 2 or rewards.numel() == 0:
            raise ValueError("expected nonempty 2D episode-by-decision rewards tensor")
        num_episodes, _ = rewards.shape
        rollout_group_size = getattr(rollout, "group_size", 1)
        group_size = rollout_group_size if rollout_group_size > 1 else self.group_size
        if group_size < 2 or num_episodes % group_size != 0:
            raise ValueError(
                f"num_episodes ({num_episodes}) must be divisible by group_size ({group_size}) >= 2",
            )

        scaled_rewards = rewards / self.reward_scale
        num_groups = num_episodes // group_size
        if self.step_level:
            signal = _reward_to_go(scaled_rewards)
            grouped = signal.view(num_groups, group_size, -1)
        else:
            signal = scaled_rewards.sum(dim=1, keepdim=True)
            grouped = signal.view(num_groups, group_size, 1)

        group_sum = grouped.sum(dim=1, keepdim=True)
        loo_mean = (group_sum - grouped) / (group_size - 1)
        advantages = grouped - loo_mean
        if self.normalize_std:
            group_std = grouped.std(dim=1, unbiased=False, keepdim=True)
            advantages = advantages / (group_std + 1e-8)

        advantages = advantages.reshape(num_episodes, -1).expand_as(scaled_rewards).clone()
        return AdvantageTargets(advantages, returns=None)
