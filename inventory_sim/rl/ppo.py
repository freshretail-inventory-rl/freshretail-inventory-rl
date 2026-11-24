"""Clipped categorical policy updates with optional supervision for the critic."""

from __future__ import annotations

from math import isfinite

import torch
from torch import nn

from .advantages import AdvantageTargets
from .rollout import Rollout


class PPO:
    def __init__(
        self, policy, *, learning_rate: float = 3e-4, epochs: int = 4,
        minibatch_size: int = 128, clip: float = 0.2,
        entropy_weight: float = 0.01, value_weight: float = 0.5,
        normalize_advantages: bool = True,
    ):
        if not (isfinite(learning_rate) and learning_rate > 0 and epochs > 0
                and minibatch_size > 0 and 0 < clip < 1):
            raise ValueError("invalid PPO optimizer or clipping settings")
        if not all(isfinite(weight) and weight >= 0 for weight in (entropy_weight, value_weight)):
            raise ValueError("PPO loss weights must be finite and nonnegative")
        self.policy = policy
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate, eps=1e-5)
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.clip = clip
        self.entropy_weight = entropy_weight
        self.value_weight = value_weight
        self.normalize_advantages = normalize_advantages

    def update(self, rollout: Rollout, targets: AdvantageTargets, generator) -> dict[str, float]:
        shape = rollout.actions.shape
        if targets.advantages.shape != shape or (
            targets.returns is not None and targets.returns.shape != shape
        ):
            raise ValueError("learning targets must align with each sampled decision")
        observations = rollout.observations.flatten(0, 1)
        actions = rollout.actions.flatten()
        old_log_probs = rollout.log_probs.flatten().detach()
        advantages = targets.advantages.flatten().detach()
        if self.normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        returns = None if targets.returns is None else targets.returns.flatten().detach()
        total_policy_loss = total_value_loss = total_entropy = 0.0
        for _ in range(self.epochs):
            order = torch.randperm(len(actions), device=actions.device, generator=generator)
            for indices in order.split(self.minibatch_size):
                policy, values = self.policy.distribution(observations[indices])
                log_ratio = policy.log_prob(actions[indices]) - old_log_probs[indices]
                ratio = log_ratio.exp()
                raw = ratio * advantages[indices]
                clipped = ratio.clamp(1 - self.clip, 1 + self.clip) * advantages[indices]
                actor_loss = -torch.minimum(raw, clipped).mean()
                entropy = policy.entropy().mean()
                loss = actor_loss - self.entropy_weight * entropy
                if returns is not None and self.value_weight > 0:
                    value_loss = nn.functional.mse_loss(values, returns[indices])
                    loss = loss + self.value_weight * value_loss
                    total_value_loss += value_loss.item() * len(indices)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("nonfinite PPO loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5, error_if_nonfinite=True)
                self.optimizer.step()
                total_policy_loss += actor_loss.item() * len(indices)
                total_entropy += entropy.item() * len(indices)
        seen = len(actions) * self.epochs
        return {
            "actor_loss": total_policy_loss / seen,
            "critic_loss": total_value_loss / seen,
            "entropy": total_entropy / seen,
        }
