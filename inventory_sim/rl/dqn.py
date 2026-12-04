"""Structured and conditional Double DQN networks, replay buffer, and trainer."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from math import cos, isfinite, pi

import numpy as np
import torch
from torch import nn

from inventory_sim.config import MAX_ORDER, EnvConfig
from inventory_sim.env import InventoryEnv

from .rollout import DecisionEnv, UniformBatchSampler, _forced_action


def _mask_q_values(q_vals: torch.Tensor, action_mask: torch.Tensor | None) -> torch.Tensor:
    if action_mask is not None and not bool(torch.all(action_mask).item()):
        return q_vals.masked_fill(~action_mask.bool(), -1e9)
    return q_vals


class FactoredQNetwork(nn.Module):
    """LayerNorm Q-network with conditional Q(s, order | promo_flag) heads when promo is enabled."""

    def __init__(
        self,
        observation_size: int,
        hidden_size: int = 64,
        num_actions: int = MAX_ORDER + 1,
        max_order: int = MAX_ORDER,
    ) -> None:
        super().__init__()
        self.obs_size = observation_size
        self.num_actions = num_actions
        self.max_order = max_order
        self.encoder = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self._factored = num_actions == 2 * (max_order + 1)
        if self._factored:
            self.promo_head = nn.Linear(hidden_size, 2)
            self.order_head_0 = nn.Linear(hidden_size, max_order + 1)
            self.order_head_1 = nn.Linear(hidden_size, max_order + 1)
            heads: tuple[nn.Linear, ...] = (self.promo_head, self.order_head_0, self.order_head_1)
        else:
            self.q_head = nn.Linear(hidden_size, num_actions)
            heads = (self.q_head,)

        for layer in (self.encoder[0], self.encoder[3], *heads):
            nn.init.orthogonal_(layer.weight, gain=1.0)
            nn.init.zeros_(layer.bias)
        if self._factored:
            with torch.no_grad():
                self.promo_head.bias[1] = -0.5

    def q_values(
        self,
        observations: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.encoder(observations)
        if self._factored:
            promo_q = self.promo_head(hidden)
            o_q = torch.stack((self.order_head_0(hidden), self.order_head_1(hidden)), dim=-2)
            q_vals = (promo_q[..., :, None] + o_q).flatten(-2)
        else:
            q_vals = self.q_head(hidden)
        return _mask_q_values(q_vals, action_mask)


class HurdleQNetwork(nn.Module):
    """Dueling hurdle + concave quadratic + residual Q-network scaled by demand unit."""

    def __init__(
        self,
        observation_size: int,
        hidden_size: int = 128,
        num_actions: int = MAX_ORDER + 1,
        max_order: int = MAX_ORDER,
    ) -> None:
        super().__init__()
        self.obs_size = observation_size
        self.num_actions = num_actions
        self.max_order = max_order
        self._factored = num_actions == 2 * (max_order + 1)
        n_modes = 2 if self._factored else 1

        self.encoder = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
        )
        self.val_head = nn.Linear(hidden_size, 1)
        self.promo_adv_head = nn.Linear(hidden_size, 1) if self._factored else None
        self.param_head = nn.Linear(hidden_size, n_modes * 3)
        self.res_head = nn.Linear(hidden_size, n_modes * max_order)

        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.orthogonal_(mod.weight, gain=0.5)
                nn.init.zeros_(mod.bias)
        nn.init.orthogonal_(self.res_head.weight, gain=0.02)
        if self.promo_adv_head is not None:
            with torch.no_grad():
                self.promo_adv_head.bias.fill_(-0.35)
        self.register_buffer("order_grid", torch.arange(1, max_order + 1, dtype=torch.float32))

    def q_values(
        self,
        observations: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        squeeze = observations.ndim == 1
        if squeeze:
            observations = observations.unsqueeze(0)
            if action_mask is not None:
                action_mask = action_mask.unsqueeze(0)

        h = self.encoder(observations)
        n_modes = 2 if self._factored else 1
        if observations.shape[-1] >= 14:
            free_cap = (observations[:, -4] * 40.0).clamp(min=0.0).unsqueeze(-1)
            proj_t2 = (observations[:, -3] * 40.0).clamp(min=0.0).unsqueeze(-1)
            sellable_days = (observations[:, -2] * 3.0).clamp(min=0.0).unsqueeze(-1)
            mu_est = (observations[:, -1] * 40.0).clamp(min=0.5).unsqueeze(-1)
            prior_anchor = torch.minimum((1.15 * sellable_days * mu_est - proj_t2).clamp(min=0.0), free_cap + 4.0)
            v_scale = (observations[:, -1].clamp(min=0.0) * 8.0 + 0.5).unsqueeze(-1)
        else:
            prior_anchor = observations.new_full((observations.shape[0], 1), 8.0)
            v_scale = observations.new_ones((observations.shape[0], 1))

        v = self.val_head(h) * v_scale
        p = self.param_head(h).view(-1, n_modes, 3)
        res = self.res_head(h).view(-1, n_modes, self.max_order)

        zero_q = p[:, :, 0:1]
        center = torch.nn.functional.softplus(prior_anchor + 10.0 * p[:, :, 1])
        curv = 0.02 * torch.nn.functional.softplus(p[:, :, 2] + 1.0) + 0.002
        diff = self.order_grid.view(1, 1, -1) - center.unsqueeze(-1)
        pos_q = -curv.unsqueeze(-1) * diff.pow(2) + 0.15 * res
        ord_q = torch.cat((zero_q, pos_q), dim=-1)
        ord_q = ord_q - ord_q[:, :, 0:1]
        ord_q = ord_q - ord_q.mean(dim=-1, keepdim=True)

        if self._factored:
            assert self.promo_adv_head is not None
            p1 = self.promo_adv_head(h)
            prm_q = torch.cat((-0.5 * p1, 0.5 * p1), dim=-1)
            q_vals = (v.unsqueeze(-1) + prm_q.unsqueeze(-1) + ord_q).flatten(-2)
        else:
            q_vals = v + ord_q.squeeze(1)

        if squeeze:
            q_vals = q_vals.squeeze(0)
            if action_mask is not None:
                action_mask = action_mask.squeeze(0)
        return _mask_q_values(q_vals, action_mask)


@torch.no_grad()
def greedy_q_action(q_net: nn.Module, encode, observation: dict) -> int:
    """Select the valid action with highest Q-value for evaluation."""
    if "action_mask" in observation:
        device = next(q_net.parameters()).device
        features = torch.as_tensor(encode(observation), device=device)
        mask = torch.as_tensor(observation["action_mask"], device=device)
        return int(q_net.q_values(features, action_mask=mask).argmax().item())
    if not observation["order_allowed"]:
        return 0
    device = next(q_net.parameters()).device
    features = torch.as_tensor(encode(observation), device=device)
    return int(q_net.q_values(features).argmax().item())


class ReplayBuffer:
    """Fixed-capacity ring buffer storing vectorized transition tensors."""

    def __init__(
        self,
        capacity: int,
        obs_size: int,
        num_actions: int,
        *,
        use_masks: bool = True,
        device: torch.device | str = "cpu",
    ) -> None:
        if capacity < 1:
            raise ValueError("ReplayBuffer capacity must be >= 1")
        self.capacity = capacity
        self.device = torch.device(device)
        self.obs = torch.empty((capacity, obs_size), dtype=torch.float32, device=self.device)
        self.actions = torch.empty(capacity, dtype=torch.int64, device=self.device)
        self.rewards = torch.empty(capacity, dtype=torch.float32, device=self.device)
        self.next_obs = torch.empty((capacity, obs_size), dtype=torch.float32, device=self.device)
        self.dones = torch.empty(capacity, dtype=torch.bool, device=self.device)
        self.next_masks = (
            torch.empty((capacity, num_actions), dtype=torch.bool, device=self.device)
            if use_masks
            else None
        )
        self._ptr = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add_batch(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_obs: torch.Tensor,
        dones: torch.Tensor,
        next_masks: torch.Tensor | None = None,
    ) -> None:
        n = obs.shape[0]
        if n == 0:
            return
        if n >= self.capacity:
            obs = obs[-self.capacity :]
            actions = actions[-self.capacity :]
            rewards = rewards[-self.capacity :]
            next_obs = next_obs[-self.capacity :]
            dones = dones[-self.capacity :]
            if next_masks is not None:
                next_masks = next_masks[-self.capacity :]
            n = self.capacity
        indices = (torch.arange(n, device=self.device) + self._ptr) % self.capacity
        self.obs[indices] = obs
        self.actions[indices] = actions
        self.rewards[indices] = rewards
        self.next_obs[indices] = next_obs
        self.dones[indices] = dones
        if self.next_masks is not None and next_masks is not None:
            self.next_masks[indices] = next_masks
        self._ptr = (self._ptr + n) % self.capacity
        self._size = min(self.capacity, self._size + n)

    def sample(
        self,
        batch_size: int,
        generator: torch.Generator,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        indices = torch.randint(0, self._size, (batch_size,), generator=generator, device=self.device)
        next_masks = None if self.next_masks is None else self.next_masks[indices]
        return (
            self.obs[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_obs[indices],
            self.dones[indices],
            next_masks,
        )


class DoubleDQNTrainer:
    """Off-policy Double DQN aligned to collection-level episode budgets with cosine LR."""

    def __init__(
        self,
        q_net: nn.Module,
        *,
        learning_rate: float = 1e-3,
        buffer_capacity: int = 100_000,
        minibatch_size: int = 256,
        grad_steps_per_collection: int = 8,
        reward_scale: float = 100.0,
        gamma: float = 1.0,
        tau: float = 0.02,
        eps_start: float = 0.5,
        eps_end: float = 0.02,
        eps_decay_fraction: float = 0.6,
        huber_beta: float = 5.0,
        max_grad_norm: float = 1.0,
    ) -> None:
        if not (isfinite(learning_rate) and learning_rate > 0 and minibatch_size > 0):
            raise ValueError("DoubleDQNTrainer requires positive learning_rate and minibatch_size")
        self.policy = q_net
        self.target_net = deepcopy(q_net).to(next(q_net.parameters()).device)
        self.target_net.eval()

        self.learning_rate = learning_rate
        self.optimizer = torch.optim.Adam(q_net.parameters(), lr=learning_rate, eps=1e-5)
        self.buffer_capacity = buffer_capacity
        self.minibatch_size = minibatch_size
        self.grad_steps_per_collection = grad_steps_per_collection
        self.reward_scale = reward_scale
        self.gamma = gamma
        self.tau = tau
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_fraction = eps_decay_fraction
        self.huber_beta = huber_beta
        self.max_grad_norm = max_grad_norm
        # Compatibility metadata fields
        self.entropy_weight = 0.0
        self.value_weight = 1.0
        self.normalize_advantages = False

    def _update_step(self, buffer: ReplayBuffer, generator: torch.Generator) -> tuple[float, float, float]:
        obs, actions, rewards, next_obs, dones, next_masks = buffer.sample(
            self.minibatch_size, generator,
        )
        current_q = self.policy.q_values(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_actions = self.policy.q_values(next_obs, action_mask=next_masks).argmax(dim=1)
            target_next_q = (
                self.target_net.q_values(next_obs, action_mask=next_masks)
                .gather(1, next_actions.unsqueeze(1))
                .squeeze(1)
            )
            targets = rewards + (~dones).float() * self.gamma * target_next_q

        loss = nn.functional.smooth_l1_loss(current_q, targets, beta=self.huber_beta)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("nonfinite DoubleDQN loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(
            nn.utils.clip_grad_norm_(
                self.policy.parameters(), self.max_grad_norm, error_if_nonfinite=True,
            ).item(),
        )
        self.optimizer.step()

        with torch.no_grad():
            for param, target_param in zip(
                self.policy.parameters(), self.target_net.parameters(), strict=True,
            ):
                target_param.data.mul_(1.0 - self.tau).add_(param.data, alpha=self.tau)
        return float(loss.item()), grad_norm, float(current_q.mean().item())

    def train(
        self,
        source,
        encode,
        *,
        updates: int,
        episodes_per_update: int,
        seed: int,
        config: EnvConfig | None = None,
        checkpoint_callback: Callable[[int, dict[str, float]], None] | None = None,
    ) -> None:
        cfg = config or EnvConfig()
        device = next(self.policy.parameters()).device
        scenario_rng = np.random.default_rng(seed)
        action_rng = torch.Generator(device=device).manual_seed(seed)
        sample_rng = torch.Generator(device=device).manual_seed(seed + 1)
        sampler = UniformBatchSampler(seeded=True)

        envs = [DecisionEnv(InventoryEnv(source, config=cfg)) for _ in range(episodes_per_update)]
        obs_size = int(getattr(self.policy, "obs_size", self.policy.encoder[0].in_features))
        use_masks = not cfg.is_v0_compat
        buffer = ReplayBuffer(
            self.buffer_capacity,
            obs_size,
            cfg.num_actions,
            use_masks=use_masks,
            device=device,
        )
        decay_updates = max(1, int(self.eps_decay_fraction * updates))
        stride = cfg.max_order + 1

        try:
            for update in range(1, updates + 1):
                prog_lr = (update - 1) / max(1, updates)
                lr_now = self.learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + cos(pi * prog_lr)))
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr_now

                frac = min(1.0, (update - 1) / decay_updates)
                eps = self.eps_start + frac * (self.eps_end - self.eps_start)
                keys, ep_seeds = sampler.sample(source, episodes_per_update, scenario_rng)
                assert ep_seeds is not None
                observations = [
                    env.reset(seed=ep_seed, options={"scenario_id": key})[0]
                    for env, key, ep_seed in zip(envs, keys, ep_seeds, strict=True)
                ]

                episode_returns = torch.zeros(episodes_per_update, dtype=torch.float32, device=device)
                order_sum = 0.0
                order_count = 0.0
                promo_count = 0.0
                decision_count = 0.0
                while True:
                    if any(_forced_action(obs) is not None for obs in observations):
                        raise RuntimeError("DQN rollout encountered a forced single-choice step")
                    features = torch.as_tensor(
                        np.stack([encode(obs) for obs in observations]),
                        dtype=torch.float32,
                        device=device,
                    )
                    masks = (
                        torch.as_tensor(
                            np.stack([obs["action_mask"] for obs in observations]),
                            dtype=torch.bool,
                            device=device,
                        )
                        if use_masks
                        else None
                    )
                    with torch.no_grad():
                        q_vals = self.policy.q_values(features, action_mask=masks)
                        greedy = q_vals.argmax(dim=-1)
                        rand_scores = torch.rand(
                            (episodes_per_update, cfg.num_actions),
                            generator=action_rng,
                            device=device,
                        )
                        if masks is not None:
                            rand_scores = rand_scores.masked_fill(~masks, -1.0)
                        if cfg.promo_enabled and cfg.num_actions == 2 * stride:
                            # Bias random exploration (80% promo=0, 20% promo=1) over valid options.
                            want_promo = torch.rand(episodes_per_update, generator=action_rng, device=device) < 0.20
                            can_0 = (masks[:, :stride].any(dim=-1)) if masks is not None else torch.ones(episodes_per_update, dtype=torch.bool, device=device)
                            can_1 = (masks[:, stride:].any(dim=-1)) if masks is not None else torch.ones(episodes_per_update, dtype=torch.bool, device=device)
                            force_0 = (~want_promo) & can_0
                            force_1 = want_promo & can_1
                            rand_scores[force_0, stride:] = -1.0
                            rand_scores[force_1, :stride] = -1.0
                        rand_actions = rand_scores.argmax(dim=-1)
                        explore = (
                            torch.rand(episodes_per_update, generator=action_rng, device=device)
                            < eps
                        )
                        actions = torch.where(explore, rand_actions, greedy)

                    action_list = actions.tolist()
                    decision_count += len(action_list)
                    for act in action_list:
                        ord_qty = act % stride if cfg.promo_enabled else act
                        prm = 1 if (cfg.promo_enabled and act >= stride) else 0
                        order_sum += ord_qty
                        order_count += 1.0 if ord_qty > 0 else 0.0
                        promo_count += float(prm)

                    transitions = [
                        env.step(act) for env, act in zip(envs, action_list, strict=True)
                    ]
                    next_observations, rewards, terminated, truncated, _ = zip(
                        *transitions, strict=True,
                    )
                    if any(truncated):
                        raise RuntimeError("DQN rollout truncated unexpectedly")
                    if any(terminated) and not all(terminated):
                        raise RuntimeError("DQN environments terminated on different steps")

                    rewards_t = torch.tensor(rewards, dtype=torch.float32, device=device)
                    episode_returns += rewards_t
                    next_features = torch.as_tensor(
                        np.stack([encode(obs) for obs in next_observations]),
                        dtype=torch.float32,
                        device=device,
                    )
                    dones_t = torch.tensor(terminated, dtype=torch.bool, device=device)
                    next_masks = (
                        torch.as_tensor(
                            np.stack([obs["action_mask"] for obs in next_observations]),
                            dtype=torch.bool,
                            device=device,
                        )
                        if use_masks
                        else None
                    )
                    buffer.add_batch(
                        features,
                        actions,
                        rewards_t / self.reward_scale,
                        next_features,
                        dones_t,
                        next_masks=next_masks,
                    )
                    observations = next_observations
                    if all(terminated):
                        break

                q_loss = grad_norm = mean_q = 0.0
                if len(buffer) >= self.minibatch_size:
                    total_loss = total_gn = total_q = 0.0
                    for _ in range(self.grad_steps_per_collection):
                        step_loss, step_gn, step_q = self._update_step(buffer, sample_rng)
                        total_loss += step_loss
                        total_gn += step_gn
                        total_q += step_q
                    q_loss = total_loss / self.grad_steps_per_collection
                    grad_norm = total_gn / self.grad_steps_per_collection
                    mean_q = total_q / self.grad_steps_per_collection

                if checkpoint_callback is not None:
                    denom = max(1.0, decision_count)
                    checkpoint_callback(
                        update,
                        {
                            "rollout_mean_cost": float(-episode_returns.mean().item()),
                            "critic_loss": q_loss,
                            "grad_norm": grad_norm,
                            "actor_grad_norm": 0.0,
                            "critic_grad_norm": grad_norm,
                            "mean_q_value": mean_q,
                            "epsilon": float(eps),
                            "entropy": 0.0,
                            "approx_kl": 0.0,
                            "clip_fraction": 0.0,
                            "explained_variance": 0.0,
                            "rollout_order_rate": float(order_count / denom),
                            "rollout_mean_order": float(order_sum / denom),
                            "rollout_promo_rate": float(promo_count / denom),
                        },
                    )
        finally:
            for env in envs:
                env.close()
