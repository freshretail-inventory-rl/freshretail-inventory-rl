"""Convert the collected rewards and value predictions into optimizer targets."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import torch

from .rollout import Rollout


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
