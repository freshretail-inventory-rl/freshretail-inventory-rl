"""Clipped PPO and single-pass REINFORCE/Actor-Critic policy updates."""

from __future__ import annotations

from math import isfinite

import torch
from torch import nn
from torch.distributions import kl_divergence

from .advantages import AdvantageTargets
from .rollout import Rollout


def _prepare_batch(
    rollout: Rollout,
    targets: AdvantageTargets,
    normalize_advantages: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    shape = rollout.actions.shape
    if targets.advantages.shape != shape or (
        targets.returns is not None and targets.returns.shape != shape
    ):
        raise ValueError("learning targets must align with each sampled decision")
    observations = rollout.observations.flatten(0, 1)
    actions = rollout.actions.flatten()
    advantages = targets.advantages.flatten().detach()
    if normalize_advantages:
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    returns = None if targets.returns is None else targets.returns.flatten().detach()
    action_masks = None if rollout.action_masks is None else rollout.action_masks.flatten(0, 1)
    return observations, actions, advantages, returns, action_masks


def _optimizer_step(
    optimizer: torch.optim.Optimizer,
    policy: nn.Module,
    loss: torch.Tensor,
    label: str,
    max_grad_norm: float = 1.0,
) -> None:
    if not torch.isfinite(loss).item():
        raise FloatingPointError(f"nonfinite {label} loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm, error_if_nonfinite=True)
    optimizer.step()


class PPO:
    """Clipped surrogate PPO updater with optional critic and reference-KL penalty."""

    def __init__(
        self,
        policy,
        *,
        learning_rate: float = 3e-4,
        epochs: int = 4,
        minibatch_size: int = 128,
        clip: float = 0.2,
        entropy_weight: float = 0.01,
        value_weight: float = 0.5,
        normalize_advantages: bool = True,
        kl_weight: float = 0.0,
        reference_policy=None,
        huber_beta: float | None = 5.0,
        max_grad_norm: float = 1.0,
    ):
        if not (
            isfinite(learning_rate)
            and learning_rate > 0
            and epochs > 0
            and minibatch_size > 0
            and 0 < clip < 1
            and isfinite(max_grad_norm)
            and max_grad_norm > 0
        ):
            raise ValueError("invalid PPO optimizer or clipping settings")
        if huber_beta is not None and not (isfinite(huber_beta) and huber_beta > 0):
            raise ValueError("huber_beta must be None or positive finite")
        if not all(
            isfinite(weight) and weight >= 0
            for weight in (entropy_weight, value_weight, kl_weight)
        ):
            raise ValueError("PPO loss weights must be finite and nonnegative")
        self.policy = policy
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate, eps=1e-5)
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.clip = clip
        self.entropy_weight = entropy_weight
        self.value_weight = value_weight
        self.normalize_advantages = normalize_advantages
        self.kl_weight = kl_weight
        self.reference_policy = reference_policy
        self.huber_beta = huber_beta
        self.max_grad_norm = max_grad_norm

    def update(self, rollout: Rollout, targets: AdvantageTargets, generator) -> dict[str, float]:
        observations, actions, advantages, returns, action_masks = _prepare_batch(
            rollout, targets, self.normalize_advantages,
        )
        old_log_probs = rollout.log_probs.flatten().detach()
        total_policy_loss = total_value_loss = total_entropy = 0.0
        for _ in range(self.epochs):
            order = torch.randperm(len(actions), device=actions.device, generator=generator)
            for indices in order.split(self.minibatch_size):
                batch_mask = None if action_masks is None else action_masks[indices]
                policy, values = self.policy.distribution(
                    observations[indices], action_mask=batch_mask,
                )
                log_ratio = policy.log_prob(actions[indices]) - old_log_probs[indices]
                ratio = log_ratio.exp()
                raw = ratio * advantages[indices]
                clipped = ratio.clamp(1 - self.clip, 1 + self.clip) * advantages[indices]
                actor_loss = -torch.minimum(raw, clipped).mean()
                entropy = policy.entropy().mean()
                loss = actor_loss - self.entropy_weight * entropy
                if returns is not None and self.value_weight > 0:
                    if self.huber_beta is not None:
                        value_loss = nn.functional.smooth_l1_loss(
                            values, returns[indices], beta=self.huber_beta,
                        )
                    else:
                        value_loss = nn.functional.mse_loss(values, returns[indices])
                    loss = loss + self.value_weight * value_loss
                    total_value_loss += value_loss.item() * len(indices)
                if self.kl_weight > 0 and self.reference_policy is not None:
                    with torch.no_grad():
                        ref_policy, _ = self.reference_policy.distribution(
                            observations[indices], action_mask=batch_mask,
                        )
                    loss = loss + self.kl_weight * kl_divergence(policy, ref_policy).mean()
                _optimizer_step(
                    self.optimizer, self.policy, loss, "PPO", max_grad_norm=self.max_grad_norm,
                )
                total_policy_loss += actor_loss.item() * len(indices)
                total_entropy += entropy.item() * len(indices)
        seen = len(actions) * self.epochs
        return {
            "actor_loss": total_policy_loss / seen,
            "critic_loss": total_value_loss / seen,
            "entropy": total_entropy / seen,
        }


class VanillaPG:
    """Single-pass REINFORCE / Actor-Critic policy gradient updater."""

    def __init__(
        self,
        policy,
        *,
        learning_rate: float = 3e-4,
        entropy_weight: float = 0.01,
        value_weight: float = 0.5,
        normalize_advantages: bool = True,
    ):
        if not (isfinite(learning_rate) and learning_rate > 0):
            raise ValueError("VanillaPG requires positive finite learning rate")
        if not all(isfinite(weight) and weight >= 0 for weight in (entropy_weight, value_weight)):
            raise ValueError("VanillaPG loss weights must be finite and nonnegative")
        self.policy = policy
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate, eps=1e-5)
        self.entropy_weight = entropy_weight
        self.value_weight = value_weight
        self.normalize_advantages = normalize_advantages

    def update(
        self,
        rollout: Rollout,
        targets: AdvantageTargets,
        generator=None,
    ) -> dict[str, float]:
        del generator
        observations, actions, advantages, returns, action_masks = _prepare_batch(
            rollout, targets, self.normalize_advantages,
        )
        policy, values = self.policy.distribution(observations, action_mask=action_masks)
        actor_loss = -(policy.log_prob(actions) * advantages).mean()
        entropy = policy.entropy().mean()
        loss = actor_loss - self.entropy_weight * entropy
        critic_loss = 0.0
        if returns is not None and self.value_weight > 0:
            value_loss = nn.functional.mse_loss(values, returns)
            loss = loss + self.value_weight * value_loss
            critic_loss = value_loss.item()
        _optimizer_step(self.optimizer, self.policy, loss, "VanillaPG")
        return {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss,
            "entropy": entropy.item(),
        }
