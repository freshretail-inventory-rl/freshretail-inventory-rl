"""Feature conversion and structured/categorical actor-critic policies with action masking."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from inventory_sim.config import EnvConfig
from inventory_sim.env import EPISODE_DAYS, LEAD_TIME, MAX_ORDER, WARMUP_DAYS

WEEKDAYS = np.eye(7, dtype=np.float32)
CALENDAR_DAYS = LEAD_TIME + 1


def _init_linear_layers(layers: tuple[nn.Linear, ...], actor_layers: set[nn.Linear]) -> None:
    for layer in layers:
        gain = 0.01 if layer in actor_layers else 1.0
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.zeros_(layer.bias)


def _mask_logits(logits: torch.Tensor, action_mask: torch.Tensor | None) -> torch.Tensor:
    if action_mask is not None and not bool(torch.all(action_mask).item()):
        return logits.masked_fill(~action_mask.bool(), -1e9)
    return logits


class ObservationEncoder:
    """Encode public observations using a training-only category vocabulary and causal tail features."""

    TAIL_DIM = 14

    def __init__(
        self,
        categories,
        config: EnvConfig | None = None,
        *,
        rich_features: bool | None = None,
    ):
        self.categories = tuple(sorted(set(categories)))
        self._category_to_index = {category: index for index, category in enumerate(self.categories)}
        self.config = config
        self._v0_compat = config is None or config.is_v0_compat
        self._rich = (config is not None) if rich_features is None else bool(rich_features)
        if self._v0_compat:
            self.size = 3 + 3 * WARMUP_DAYS + 10 * CALENDAR_DAYS + len(self.categories) + 1
        else:
            assert config is not None
            n_cohorts = config.shelf_life if config.shelf_life is not None else 1
            calendar_days = config.lead_time + 1
            self.size = (
                12
                + n_cohorts
                + 5 * config.warmup_days
                + 10 * calendar_days
                + len(self.categories)
                + 1
            )
        if self._rich:
            self.size += self.TAIL_DIM

    def _causal_tail(self, observation, raw_history: np.ndarray) -> np.ndarray:
        cfg = self.config or EnvConfig()
        sales = raw_history[:, 0]
        stockouts = raw_history[:, 2]
        in_stock = stockouts == 0
        raw_mean = float(sales.mean())
        stockout_rate = float(stockouts.mean())
        if in_stock.any():
            mu = float(sales[in_stock].mean())
            if stockout_rate >= 0.5:
                mu = max(mu, raw_mean * (1.0 + 0.5 * stockout_rate))
        else:
            mu = max(1.0, raw_mean * 1.6)
        denom = max(1.0, mu)

        last3 = float(sales[-3:].mean())
        last1 = float(sales[-1])
        inv = float(np.asarray(observation["inventory"]).item())
        arr = float(np.asarray(observation["next_arrival"]).item())
        rem = float(np.asarray(observation["days_remaining"]).item())
        sellable_days = float(min(3.0, max(0.0, rem - float(cfg.lead_time))))

        cal = np.asarray(observation["calendar"], dtype=np.float32)
        p_t0 = 1.0 if (cal.shape[0] > 0 and (cal[0, 3] == 1.0 or cal[0, 2] < 0.92)) else 0.0
        p_t1 = 1.0 if (cal.shape[0] > 1 and (cal[1, 3] == 1.0 or cal[1, 2] < 0.92)) else 0.0
        p_t2 = 1.0 if (cal.shape[0] > 2 and (cal[2, 3] == 1.0 or cal[2, 2] < 0.92)) else 0.0
        disc_3d = float(1.0 - cal[:, 2].mean())

        cohorts = observation.get("inventory_by_age")
        if cohorts is not None and len(cohorts) >= 2:
            fresh = float(cohorts[0])
            exp = float(cohorts[-1])
            exp_excess = max(0.0, exp - 0.25 * mu)
        else:
            fresh = inv
            exp = 0.0
            exp_excess = 0.0

        after_t0 = max(0.0, inv - exp_excess - mu * (1.2 if p_t0 else 1.0))
        proj_t2 = max(0.0, after_t0 + arr - mu * (1.2 if p_t1 else 1.0))
        cap = float(cfg.capacity) if cfg.capacity is not None else 200.0
        free_cap = max(0.0, cap - proj_t2)

        return np.array([
            last3 / denom,
            last1 / denom,
            stockout_rate,
            p_t0,
            p_t1,
            p_t2,
            disc_3d,
            fresh / denom,
            exp / denom,
            exp_excess / denom,
            min(2.0, free_cap / 40.0),
            min(2.0, proj_t2 / 40.0),
            sellable_days / 3.0,
            mu / 40.0,
        ], dtype=np.float32)

    def __call__(self, observation) -> np.ndarray:
        calendar = observation["calendar"]
        weekday = WEEKDAYS[calendar[:, 0].astype(np.int64)]
        category = np.zeros(len(self.categories) + 1, dtype=np.float32)
        category[self._category_to_index.get(int(observation["category"].item()), -1)] = 1
        raw_history = observation["history"].astype(np.float32)
        history = raw_history.copy()
        history[:, :2] = np.log1p(history[:, :2])

        if self._v0_compat:
            stock = np.concatenate((observation["inventory"], observation["next_arrival"]))
            base = np.concatenate((
                np.log1p(stock), observation["days_remaining"] / EPISODE_DAYS,
                history.ravel(), weekday.ravel(), calendar[:, 1:].ravel(), category,
            ), dtype=np.float32)
            if self._rich:
                return np.concatenate((base, self._causal_tail(observation, raw_history)), dtype=np.float32)
            return base

        assert self.config is not None
        inventory = observation["inventory"].astype(np.float32)
        inv_scalar = float(observation["inventory"].item())
        inventory_by_age = observation["inventory_by_age"].astype(np.float32)
        next_arrival = observation["next_arrival"].astype(np.float32)
        arr_scalar = float(observation["next_arrival"].item())
        exp_scalar = float(inventory_by_age[-1]) if len(inventory_by_age) >= 2 else 0.0
        expiring_ratio = np.array(
            [float(inventory_by_age[-1]) / max(1.0, inv_scalar)], dtype=np.float32,
        )
        capacity = self.config.capacity
        capacity_ratio = np.array(
            [inv_scalar / float(capacity) if capacity else 0.0], dtype=np.float32,
        )
        days_remaining = observation["days_remaining"].astype(np.float32) / self.config.episode_days
        order_allowed = np.array([float(observation["order_allowed"])], dtype=np.float32)
        aux_history = observation["aux_history"].astype(np.float32)
        aux_history[:, 0] = np.log1p(aux_history[:, 0])

        sales = raw_history[:, 0]
        in_stock = raw_history[:, 2] == 0
        non_stockout_mean = float(sales[in_stock].mean()) if in_stock.any() else float(sales.mean())
        sales_std = float(sales.std())
        denom = max(1.0, non_stockout_mean)
        scale_features = np.array([
            np.log1p(non_stockout_mean),
            np.log1p(sales_std),
            min(10.0, inv_scalar / denom),
            min(10.0, arr_scalar / denom),
            min(10.0, (inv_scalar + arr_scalar) / denom),
            min(10.0, exp_scalar / denom),
        ], dtype=np.float32)

        parts = [
            np.log1p(inventory),
            np.log1p(inventory_by_age),
            np.log1p(next_arrival),
            expiring_ratio,
            capacity_ratio,
            days_remaining,
            order_allowed,
            scale_features,
            history.ravel(),
            aux_history.ravel(),
            weekday.ravel(),
            calendar[:, 1:].ravel(),
            category,
        ]
        if self._rich:
            parts.append(self._causal_tail(observation, raw_history))
        return np.concatenate(parts, dtype=np.float32)


class ActorCritic(nn.Module):
    """Shared two-layer tanh MLP actor-critic."""

    def __init__(
        self,
        observation_size: int,
        hidden_size: int = 64,
        num_actions: int = MAX_ORDER + 1,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(observation_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, num_actions)
        self.critic = nn.Linear(hidden_size, 1)
        _init_linear_layers(
            (self.encoder[0], self.encoder[2], self.actor, self.critic),
            {self.actor},
        )

    def distribution(
        self,
        observations: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[Categorical, torch.Tensor]:
        hidden = self.encoder(observations)
        logits = _mask_logits(self.actor(hidden), action_mask)
        return Categorical(logits=logits), self.critic(hidden).squeeze(-1)


class ResidualActorCritic(nn.Module):
    """Residual actor-critic with decoupled actor and critic trunks."""

    def __init__(
        self,
        observation_size: int,
        hidden_size: int = 64,
        num_actions: int = MAX_ORDER + 1,
    ):
        super().__init__()
        self.actor_proj = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.Tanh(),
        )
        self.res_norm = nn.LayerNorm(hidden_size)
        self.res_block = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.actor = nn.Linear(hidden_size, num_actions)
        self.critic_encoder = nn.Sequential(
            nn.Linear(observation_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        )
        self.critic = nn.Linear(hidden_size, 1)
        _init_linear_layers(
            (
                self.actor_proj[0],
                self.res_block[0],
                self.res_block[2],
                self.actor,
                self.critic_encoder[0],
                self.critic_encoder[2],
                self.critic,
            ),
            {self.actor},
        )

    def distribution(
        self,
        observations: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[Categorical, torch.Tensor]:
        hidden = self.actor_proj(observations)
        hidden = hidden + self.res_block(self.res_norm(hidden))
        logits = _mask_logits(self.actor(hidden), action_mask)
        values = self.critic(self.critic_encoder(observations)).squeeze(-1)
        return Categorical(logits=logits), values


class FactoredActorCritic(nn.Module):
    """Decoupled actor-critic with conditional P(order | promo_flag, s) heads when promo is enabled."""

    def __init__(
        self,
        observation_size: int,
        hidden_size: int = 64,
        num_actions: int = MAX_ORDER + 1,
        max_order: int = MAX_ORDER,
    ):
        super().__init__()
        self.num_actions = num_actions
        self.max_order = max_order
        self.actor_encoder = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.critic_encoder = nn.Sequential(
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
            actor_layers: tuple[nn.Linear, ...] = (
                self.promo_head,
                self.order_head_0,
                self.order_head_1,
            )
        else:
            self.actor = nn.Linear(hidden_size, num_actions)
            actor_layers = (self.actor,)
        self.critic = nn.Linear(hidden_size, 1)
        _init_linear_layers(
            (
                self.actor_encoder[0],
                self.actor_encoder[3],
                *actor_layers,
                self.critic_encoder[0],
                self.critic_encoder[3],
                self.critic,
            ),
            set(actor_layers),
        )
        if self._factored:
            with torch.no_grad():
                self.promo_head.bias[1] = -1.2

    def distribution(
        self,
        observations: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[Categorical, torch.Tensor]:
        hidden = self.actor_encoder(observations)
        if self._factored:
            p_logp = torch.log_softmax(self.promo_head(hidden), dim=-1)
            o0_logp = torch.log_softmax(self.order_head_0(hidden), dim=-1)
            o1_logp = torch.log_softmax(self.order_head_1(hidden), dim=-1)
            o_logp = torch.stack((o0_logp, o1_logp), dim=-2)
            logits = (p_logp[..., :, None] + o_logp).flatten(-2)
        else:
            logits = self.actor(hidden)
        logits = _mask_logits(logits, action_mask)
        values = self.critic(self.critic_encoder(observations)).squeeze(-1)
        return Categorical(logits=logits), values


class JointActorCritic(nn.Module):
    """Decoupled LayerNorm actor-critic directly parameterizing all joint actions."""

    def __init__(
        self,
        observation_size: int,
        hidden_size: int = 64,
        num_actions: int = MAX_ORDER + 1,
        max_order: int = MAX_ORDER,
    ):
        super().__init__()
        self.num_actions = num_actions
        self.max_order = max_order
        self.actor_encoder = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.critic_encoder = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, num_actions)
        self.critic = nn.Linear(hidden_size, 1)
        _init_linear_layers(
            (
                self.actor_encoder[0],
                self.actor_encoder[3],
                self.actor,
                self.critic_encoder[0],
                self.critic_encoder[3],
                self.critic,
            ),
            {self.actor},
        )
        if num_actions == 2 * (max_order + 1):
            with torch.no_grad():
                self.actor.bias[max_order + 1 :] = -1.2

    def distribution(
        self,
        observations: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[Categorical, torch.Tensor]:
        hidden = self.actor_encoder(observations)
        logits = _mask_logits(self.actor(hidden), action_mask)
        values = self.critic(self.critic_encoder(observations)).squeeze(-1)
        return Categorical(logits=logits), values


class HurdleGaussianActorCritic(nn.Module):
    """Structured (s, S) hurdle + discretized Gaussian + residual Categorical actor-critic."""

    def __init__(
        self,
        observation_size: int,
        hidden_size: int = 128,
        num_actions: int = MAX_ORDER + 1,
        max_order: int = MAX_ORDER,
        prior_anchor: bool = True,
    ):
        super().__init__()
        self.obs_size = observation_size
        self.num_actions = num_actions
        self.max_order = max_order
        self.prior_anchor = prior_anchor
        self._factored = num_actions == 2 * (max_order + 1)
        n_modes = 2 if self._factored else 1

        self.actor_net = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
        )
        self.critic_net = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.SiLU(),
        )
        self.promo_head = nn.Linear(hidden_size, 2) if self._factored else None
        self.param_head = nn.Linear(hidden_size, n_modes * 3)
        self.res_head = nn.Linear(hidden_size, n_modes * max_order)
        self.critic = nn.Linear(hidden_size, 1)

        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.orthogonal_(mod.weight, gain=1.0)
                nn.init.zeros_(mod.bias)
        nn.init.orthogonal_(self.param_head.weight, gain=0.08)
        nn.init.orthogonal_(self.res_head.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=0.5)
        if self.promo_head is not None:
            nn.init.orthogonal_(self.promo_head.weight, gain=0.08)
            with torch.no_grad():
                self.promo_head.bias[1] = -1.4
        with torch.no_grad():
            for mode in range(n_modes):
                self.param_head.bias[3 * mode + 0] = 0.8
                self.param_head.bias[3 * mode + 1] = 0.0
                self.param_head.bias[3 * mode + 2] = 1.1

        self.register_buffer("order_grid", torch.arange(1, max_order + 1, dtype=torch.float32))

    def actor_logits(
        self,
        observations: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        squeeze = observations.ndim == 1
        if squeeze:
            observations = observations.unsqueeze(0)
            if action_mask is not None:
                action_mask = action_mask.unsqueeze(0)

        h = self.actor_net(observations)
        n_modes = 2 if self._factored else 1
        params = self.param_head(h).view(-1, n_modes, 3)
        res = self.res_head(h).view(-1, n_modes, self.max_order)

        # The anchor is a heuristic order quantity; without it the Gaussian centre starts at a fixed 8 units.
        if self.prior_anchor and observations.shape[-1] >= ObservationEncoder.TAIL_DIM:
            free_cap = (observations[:, -4] * 40.0).clamp(min=0.0).unsqueeze(-1)
            proj_t2 = (observations[:, -3] * 40.0).clamp(min=0.0).unsqueeze(-1)
            sellable_days = (observations[:, -2] * 3.0).clamp(min=0.0).unsqueeze(-1)
            mu_est = (observations[:, -1] * 40.0).clamp(min=0.5).unsqueeze(-1)
            prior_need = (1.15 * sellable_days * mu_est - proj_t2).clamp(min=0.0)
            prior_anchor = torch.minimum(prior_need, free_cap + 4.0)
        else:
            prior_anchor = observations.new_full((observations.shape[0], 1), 8.0)

        buy_logit = params[:, :, 0]
        center = torch.nn.functional.softplus(prior_anchor + 10.0 * params[:, :, 1])
        sigma = torch.nn.functional.softplus(params[:, :, 2]) + 1.0

        diff = self.order_grid.view(1, 1, -1) - center.unsqueeze(-1)
        pos_raw = -0.5 * (diff / sigma.unsqueeze(-1)).pow(2) + 0.35 * res
        pos_logp = torch.log_softmax(pos_raw, dim=-1)

        log_p_zero = -torch.nn.functional.softplus(buy_logit).unsqueeze(-1)
        log_p_pos = -torch.nn.functional.softplus(-buy_logit).unsqueeze(-1)
        order_logp = torch.cat((log_p_zero, log_p_pos + pos_logp), dim=-1)

        if self._factored:
            assert self.promo_head is not None
            promo_logp = torch.log_softmax(self.promo_head(h), dim=-1)
            logits = (promo_logp.unsqueeze(-1) + order_logp).flatten(-2)
        else:
            logits = order_logp.squeeze(1)

        if squeeze:
            logits = logits.squeeze(0)
            if action_mask is not None:
                action_mask = action_mask.squeeze(0)
        return _mask_logits(logits, action_mask)

    def distribution(
        self,
        observations: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[Categorical, torch.Tensor]:
        logits = self.actor_logits(observations, action_mask=action_mask)
        squeeze = observations.ndim == 1
        obs_batch = observations.unsqueeze(0) if squeeze else observations
        v_scale = (
            obs_batch[:, -1].clamp(min=0.0) * 8.0 + 0.5
            if obs_batch.shape[-1] >= ObservationEncoder.TAIL_DIM
            else obs_batch.new_ones(obs_batch.shape[0])
        )
        values = self.critic(self.critic_net(obs_batch)).squeeze(-1) * v_scale
        if squeeze:
            values = values.squeeze(0)
        return Categorical(logits=logits), values


@torch.no_grad()
def greedy_action(policy, encode, observation) -> int:
    """Select the highest-logit valid action for evaluation."""
    device = next(policy.parameters()).device
    features = torch.as_tensor(encode(observation), device=device)
    if "action_mask" in observation:
        mask = torch.as_tensor(observation["action_mask"], device=device)
        if hasattr(policy, "actor_logits"):
            return int(policy.actor_logits(features, action_mask=mask).argmax().item())
        distribution, _ = policy.distribution(features, action_mask=mask)
        return int(distribution.logits.argmax().item())
    if not observation["order_allowed"]:
        return 0
    if hasattr(policy, "actor_logits"):
        return int(policy.actor_logits(features).argmax().item())
    distribution, _ = policy.distribution(features)
    return int(distribution.logits.argmax().item())
