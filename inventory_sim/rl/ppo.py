"""Clipped PPO and minibatch REINFORCE/Actor-Critic updates with rich step telemetry."""

from __future__ import annotations

from math import cos, isfinite, pi

import torch
from torch import nn
from torch.distributions import kl_divergence

from inventory_sim.config import MAX_ORDER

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


def _rollout_action_stats(rollout: Rollout) -> dict[str, float]:
    actions = rollout.actions
    promo_enabled = (
        rollout.action_masks is not None
        and rollout.action_masks.shape[-1] > MAX_ORDER + 1
    )
    if promo_enabled:
        assert rollout.action_masks is not None
        stride = rollout.action_masks.shape[-1] // 2
        orders = (actions % stride).float()
        promo = (actions >= stride).float()
        promo_rate = float(promo.mean().item())
    else:
        orders = actions.float()
        promo_rate = 0.0
    return {
        "rollout_mean_cost": float(-rollout.rewards.sum(dim=1).mean().item()),
        "rollout_order_rate": float((orders > 0).float().mean().item()),
        "rollout_mean_order": float(orders.mean().item()),
        "rollout_promo_rate": promo_rate,
    }


def _explained_variance(values: torch.Tensor, returns: torch.Tensor | None) -> float:
    if returns is None or returns.numel() < 2:
        return 0.0
    var_y = float(returns.var(unbiased=False).item())
    if var_y <= 1e-12:
        return 0.0
    var_err = float((returns - values).var(unbiased=False).item())
    return float(max(-1.0, min(1.0, 1.0 - var_err / (var_y + 1e-8))))


def _grad_norms_and_clip(
    optimizer: torch.optim.Optimizer,
    policy: nn.Module,
    loss: torch.Tensor,
    label: str,
    max_grad_norm: float = 1.0,
) -> tuple[float, float, float]:
    if not torch.isfinite(loss).item():
        raise FloatingPointError(f"nonfinite {label} loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    actor_sq = 0.0
    critic_sq = 0.0
    for name, param in policy.named_parameters():
        if param.grad is None:
            continue
        sq = float(param.grad.detach().pow(2).sum().item())
        if "critic" in name:
            critic_sq += sq
        else:
            actor_sq += sq
    total_norm = float(
        nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm, error_if_nonfinite=True).item(),
    )
    optimizer.step()
    return total_norm, actor_sq**0.5, critic_sq**0.5


def _optimizer_step(
    optimizer: torch.optim.Optimizer,
    policy: nn.Module,
    loss: torch.Tensor,
    label: str,
    max_grad_norm: float = 1.0,
) -> float:
    total_norm, _, _ = _grad_norms_and_clip(optimizer, policy, loss, label, max_grad_norm=max_grad_norm)
    return total_norm


class PPO:
    """Clipped surrogate PPO updater with optional critic, reference-KL penalty, and telemetry."""

    def __init__(
        self,
        policy,
        *,
        learning_rate: float = 3e-4,
        epochs: int = 4,
        minibatch_size: int = 128,
        clip: float = 0.2,
        entropy_weight: float = 0.003,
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
        self.learning_rate = learning_rate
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
        total_kl = total_clip = 0.0
        total_gn = total_agn = total_cgn = 0.0

        for _ in range(self.epochs):
            order = torch.randperm(len(actions), device=actions.device, generator=generator)
            for indices in order.split(self.minibatch_size):
                n_mb = len(indices)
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
                    total_value_loss += float(value_loss.item()) * n_mb
                if self.kl_weight > 0 and self.reference_policy is not None:
                    with torch.no_grad():
                        ref_policy, _ = self.reference_policy.distribution(
                            observations[indices], action_mask=batch_mask,
                        )
                    loss = loss + self.kl_weight * kl_divergence(policy, ref_policy).mean()

                with torch.no_grad():
                    # Schulman's non-negative k3 approx KL estimator & clipped surrogate ratio.
                    mb_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    mb_clip = float(((ratio - 1.0).abs() > self.clip).float().mean().item())

                gn, agn, cgn = _grad_norms_and_clip(
                    self.optimizer, self.policy, loss, "PPO", max_grad_norm=self.max_grad_norm,
                )
                total_policy_loss += float(actor_loss.item()) * n_mb
                total_entropy += float(entropy.item()) * n_mb
                total_kl += mb_kl * n_mb
                total_clip += mb_clip * n_mb
                total_gn += gn * n_mb
                total_agn += agn * n_mb
                total_cgn += cgn * n_mb

        seen = len(actions) * self.epochs
        ev = _explained_variance(rollout.values.flatten().detach(), returns)
        return {
            "actor_loss": total_policy_loss / seen,
            "critic_loss": total_value_loss / seen,
            "entropy": total_entropy / seen,
            "approx_kl": total_kl / seen,
            "clip_fraction": total_clip / seen,
            "grad_norm": total_gn / seen,
            "actor_grad_norm": total_agn / seen,
            "critic_grad_norm": total_cgn / seen,
            "explained_variance": ev,
            "rollout_promo_rate": float(_rollout_action_stats(rollout)["rollout_promo_rate"]),
            **{k: v for k, v in _rollout_action_stats(rollout).items() if k != "rollout_promo_rate"},
        }


def apply_cosine_schedule(
    updater,
    step: int,
    total_steps: int,
    *,
    base_lr: float,
    min_lr_ratio: float = 0.08,
    base_entropy: float = 0.004,
    final_entropy: float = 0.0006,
) -> None:
    """Smoothly anneal optimizer LR and policy entropy across training collection updates."""
    if not hasattr(updater, "optimizer"):
        return
    prog = min(1.0, max(0.0, (step - 1) / max(1, total_steps)))
    lr_factor = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + cos(pi * prog))
    lr_now = base_lr * lr_factor
    for pg in updater.optimizer.param_groups:
        pg["lr"] = lr_now
    if hasattr(updater, "entropy_weight"):
        updater.entropy_weight = final_entropy + (base_entropy - final_entropy) * (1.0 - prog)


class VanillaPG:
    """Single-pass or minibatch REINFORCE / Actor-Critic policy gradient updater."""

    def __init__(
        self,
        policy,
        *,
        learning_rate: float = 3e-4,
        epochs: int = 1,
        minibatch_size: int | None = 128,
        entropy_weight: float = 0.003,
        value_weight: float = 0.5,
        normalize_advantages: bool = True,
        huber_beta: float | None = 5.0,
        max_grad_norm: float = 1.0,
    ):
        if not (isfinite(learning_rate) and learning_rate > 0 and epochs > 0):
            raise ValueError("VanillaPG requires positive finite learning rate and positive epochs")
        if minibatch_size is not None and minibatch_size < 1:
            raise ValueError("minibatch_size must be None or positive")
        if huber_beta is not None and not (isfinite(huber_beta) and huber_beta > 0):
            raise ValueError("huber_beta must be None or positive finite")
        if not (isfinite(max_grad_norm) and max_grad_norm > 0):
            raise ValueError("max_grad_norm must be positive finite")
        if not all(isfinite(weight) and weight >= 0 for weight in (entropy_weight, value_weight)):
            raise ValueError("VanillaPG loss weights must be finite and nonnegative")
        self.policy = policy
        self.learning_rate = learning_rate
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate, eps=1e-5)
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.entropy_weight = entropy_weight
        self.value_weight = value_weight
        self.normalize_advantages = normalize_advantages
        self.huber_beta = huber_beta
        self.max_grad_norm = max_grad_norm

    def update(
        self,
        rollout: Rollout,
        targets: AdvantageTargets,
        generator=None,
    ) -> dict[str, float]:
        observations, actions, advantages, returns, action_masks = _prepare_batch(
            rollout, targets, self.normalize_advantages,
        )
        n_items = len(actions)
        mb_size = n_items if self.minibatch_size is None else self.minibatch_size
        total_policy_loss = total_value_loss = total_entropy = 0.0
        total_gn = total_agn = total_cgn = 0.0

        for _ in range(self.epochs):
            order = (
                torch.randperm(n_items, device=actions.device, generator=generator)
                if generator is not None
                else torch.arange(n_items, device=actions.device)
            )
            for indices in order.split(mb_size):
                n_mb = len(indices)
                batch_mask = None if action_masks is None else action_masks[indices]
                policy, values = self.policy.distribution(
                    observations[indices], action_mask=batch_mask,
                )
                actor_loss = -(policy.log_prob(actions[indices]) * advantages[indices]).mean()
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
                    total_value_loss += float(value_loss.item()) * n_mb
                gn, agn, cgn = _grad_norms_and_clip(
                    self.optimizer, self.policy, loss, "VanillaPG", max_grad_norm=self.max_grad_norm,
                )
                total_policy_loss += float(actor_loss.item()) * n_mb
                total_entropy += float(entropy.item()) * n_mb
                total_gn += gn * n_mb
                total_agn += agn * n_mb
                total_cgn += cgn * n_mb

        seen = n_items * self.epochs
        ev = _explained_variance(rollout.values.flatten().detach(), returns)
        return {
            "actor_loss": total_policy_loss / seen,
            "critic_loss": total_value_loss / seen,
            "entropy": total_entropy / seen,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
            "grad_norm": total_gn / seen,
            "actor_grad_norm": total_agn / seen,
            "critic_grad_norm": total_cgn / seen,
            "explained_variance": ev,
            "rollout_promo_rate": float(_rollout_action_stats(rollout)["rollout_promo_rate"]),
            **{k: v for k, v in _rollout_action_stats(rollout).items() if k != "rollout_promo_rate"},
        }


def apply_cosine_schedule(
    updater,
    step: int,
    total_steps: int,
    *,
    base_lr: float,
    min_lr_ratio: float = 0.08,
    base_entropy: float = 0.004,
    final_entropy: float = 0.0006,
) -> None:
    """Smoothly anneal optimizer LR and policy entropy across training collection updates."""
    if not hasattr(updater, "optimizer"):
        return
    prog = min(1.0, max(0.0, (step - 1) / max(1, total_steps)))
    lr_factor = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + cos(pi * prog))
    lr_now = base_lr * lr_factor
    for pg in updater.optimizer.param_groups:
        pg["lr"] = lr_now
    if hasattr(updater, "entropy_weight"):
        updater.entropy_weight = final_entropy + (base_entropy - final_entropy) * (1.0 - prog)
