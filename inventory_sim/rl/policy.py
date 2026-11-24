"""Feature conversion and a shared categorical MLP actor with a scalar critic."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from inventory_sim.env import EPISODE_DAYS, LEAD_TIME, MAX_ORDER, WARMUP_DAYS

WEEKDAYS = np.eye(7, dtype=np.float32)
CALENDAR_DAYS = LEAD_TIME + 1


class ObservationEncoder:
    """Encode the public observation using a training-only category vocabulary."""

    def __init__(self, categories):
        self.categories = tuple(sorted(set(categories)))
        self._category_to_index = {category: index for index, category in enumerate(self.categories)}
        self.size = 3 + 3 * WARMUP_DAYS + 10 * CALENDAR_DAYS + len(self.categories) + 1

    def __call__(self, observation) -> np.ndarray:
        stock = np.concatenate((observation["inventory"], observation["next_arrival"]))
        history = observation["history"].astype(np.float32)
        history[:, :2] = np.log1p(history[:, :2])
        calendar = observation["calendar"]
        weekday = WEEKDAYS[calendar[:, 0].astype(np.int64)]
        category = np.zeros(len(self.categories) + 1, dtype=np.float32)
        category[self._category_to_index.get(int(observation["category"].item()), -1)] = 1
        return np.concatenate((
            np.log1p(stock), observation["days_remaining"] / EPISODE_DAYS,
            history.ravel(), weekday.ravel(), calendar[:, 1:].ravel(), category,
        ), dtype=np.float32)


class ActorCritic(nn.Module):
    def __init__(self, observation_size: int, hidden_size: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(observation_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, MAX_ORDER + 1)
        self.critic = nn.Linear(hidden_size, 1)
        for layer in (self.encoder[0], self.encoder[2], self.actor, self.critic):
            gain = 0.01 if layer is self.actor else 1.0
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)

    def distribution(self, observations: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        hidden = self.encoder(observations)
        return Categorical(logits=self.actor(hidden)), self.critic(hidden).squeeze(-1)


@torch.no_grad()
def greedy_action(policy, encode, observation) -> int:
    if not observation["order_allowed"]:
        return 0
    device = next(policy.parameters()).device
    features = torch.as_tensor(encode(observation), device=device)
    distribution, _ = policy.distribution(features)
    return int(distribution.logits.argmax().item())
