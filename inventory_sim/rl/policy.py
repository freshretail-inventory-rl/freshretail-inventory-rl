"""Feature conversion and categorical actor-critic policies with action masking."""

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
    """Encode the public observation using a training-only category vocabulary."""

    def __init__(self, categories, config: EnvConfig | None = None):
        self.categories = tuple(sorted(set(categories)))
        self._category_to_index = {category: index for index, category in enumerate(self.categories)}
        self.config = config
        self._v0_compat = config is None or config.is_v0_compat
        if self._v0_compat:
            self.size = 3 + 3 * WARMUP_DAYS + 10 * CALENDAR_DAYS + len(self.categories) + 1
        else:
            assert config is not None
            n_cohorts = config.shelf_life if config.shelf_life is not None else 1
            calendar_days = config.lead_time + 1
            self.size = (
                6
                + n_cohorts
                + 5 * config.warmup_days
                + 10 * calendar_days
                + len(self.categories)
                + 1
            )

    def __call__(self, observation) -> np.ndarray:
        calendar = observation["calendar"]
        weekday = WEEKDAYS[calendar[:, 0].astype(np.int64)]
        category = np.zeros(len(self.categories) + 1, dtype=np.float32)
        category[self._category_to_index.get(int(observation["category"].item()), -1)] = 1
        history = observation["history"].astype(np.float32)
        history[:, :2] = np.log1p(history[:, :2])

        if self._v0_compat:
            stock = np.concatenate((observation["inventory"], observation["next_arrival"]))
            return np.concatenate((
                np.log1p(stock), observation["days_remaining"] / EPISODE_DAYS,
                history.ravel(), weekday.ravel(), calendar[:, 1:].ravel(), category,
            ), dtype=np.float32)

        assert self.config is not None
        inventory = observation["inventory"].astype(np.float32)
        inv_scalar = float(observation["inventory"].item())
        inventory_by_age = observation["inventory_by_age"].astype(np.float32)
        next_arrival = observation["next_arrival"].astype(np.float32)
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
        return np.concatenate((
            np.log1p(inventory),
            np.log1p(inventory_by_age),
            np.log1p(next_arrival),
            expiring_ratio,
            capacity_ratio,
            days_remaining,
            order_allowed,
            history.ravel(),
            aux_history.ravel(),
            weekday.ravel(),
            calendar[:, 1:].ravel(),
            category,
        ), dtype=np.float32)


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
    """Decoupled actor-critic factoring joint (promo_flag, order) logits when promo is enabled."""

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
            nn.Linear(observation_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        )
        self.critic_encoder = nn.Sequential(
            nn.Linear(observation_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        )
        self._factored = num_actions == 2 * (max_order + 1)
        if self._factored:
            self.order_head = nn.Linear(hidden_size, max_order + 1)
            self.promo_head = nn.Linear(hidden_size, 2)
            actor_layers: tuple[nn.Linear, ...] = (self.order_head, self.promo_head)
        else:
            self.actor = nn.Linear(hidden_size, num_actions)
            actor_layers = (self.actor,)
        self.critic = nn.Linear(hidden_size, 1)
        _init_linear_layers(
            (
                self.actor_encoder[0],
                self.actor_encoder[2],
                *actor_layers,
                self.critic_encoder[0],
                self.critic_encoder[2],
                self.critic,
            ),
            set(actor_layers),
        )

    def distribution(
        self,
        observations: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[Categorical, torch.Tensor]:
        hidden = self.actor_encoder(observations)
        if self._factored:
            order_logits = self.order_head(hidden)
            promo_logits = self.promo_head(hidden)
            logits = (promo_logits[..., :, None] + order_logits[..., None, :]).flatten(-2)
        else:
            logits = self.actor(hidden)
        logits = _mask_logits(logits, action_mask)
        values = self.critic(self.critic_encoder(observations)).squeeze(-1)
        return Categorical(logits=logits), values


@torch.no_grad()
def greedy_action(policy, encode, observation) -> int:
    """Select the highest-logit valid action for evaluation."""
    if "action_mask" in observation:
        device = next(policy.parameters()).device
        features = torch.as_tensor(encode(observation), device=device)
        mask = torch.as_tensor(observation["action_mask"], device=device)
        distribution, _ = policy.distribution(features, action_mask=mask)
        return int(distribution.logits.argmax().item())
    if not observation["order_allowed"]:
        return 0
    device = next(policy.parameters()).device
    features = torch.as_tensor(encode(observation), device=device)
    distribution, _ = policy.distribution(features)
    return int(distribution.logits.argmax().item())
