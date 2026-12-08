"""MDP configuration presets, action encoding, and validation for InventoryEnv."""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np


WARMUP_DAYS = 7
EPISODE_DAYS = 14
LEAD_TIME = 2
MAX_ORDER = 40
SCENARIO_DAYS = WARMUP_DAYS + EPISODE_DAYS


@dataclass(frozen=True)
class EnvConfig:
    """Immutable configuration controlling inventory MDP dynamics and rewards."""

    name: str = "v0"
    warmup_days: int = WARMUP_DAYS
    episode_days: int = EPISODE_DAYS
    lead_time: int = LEAD_TIME
    max_order: int = MAX_ORDER

    holding_cost: float = 1.0
    shortage_cost: float = 9.0
    spoilage_cost: float = 0.0
    fixed_order_cost: float = 0.0
    promo_fixed_cost: float = 0.0
    promo_unit_cost: float = 0.0
    overflow_cost: float = 0.0

    shelf_life: int | None = None
    capacity: int | None = None
    lifo_share: float = 0.0

    promo_enabled: bool = False
    promo_lifo_share: float = 0.15
    historical_promo_attenuation: float = 1.0
    promo_fresh_cost_share: float = 1.0
    demand_noise_std: float = 0.0
    demand_noise_clip: tuple[float, float] = (0.35, 2.25)
    promo_lift_mean: float = 1.35
    promo_lift_std: float = 0.25
    # Lower bound 1.0: a promotion never lowers demand below the organic draw, so lost sales
    # (organic demand minus organic units sold) stay zero whenever there is no stockout.
    promo_lift_clip: tuple[float, float] = (1.0, 2.50)
    category_promo_lifts: tuple[tuple[int, float], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        for field_name, minimum in (
            ("warmup_days", 1),
            ("episode_days", 1),
            ("lead_time", 1),
            ("max_order", 1),
        ):
            val = getattr(self, field_name)
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, Integral) or val < minimum:
                raise ValueError(f"{field_name} must be an integer >= {minimum}")
        if self.episode_days <= self.lead_time:
            raise ValueError("episode_days must exceed lead_time")

        for cost_name in (
            "holding_cost",
            "shortage_cost",
            "spoilage_cost",
            "fixed_order_cost",
            "promo_fixed_cost",
            "promo_unit_cost",
            "overflow_cost",
        ):
            val = float(getattr(self, cost_name))
            if not np.isfinite(val) or val < 0:
                raise ValueError(f"{cost_name} must be finite and nonnegative")

        if self.shelf_life is not None:
            if (
                isinstance(self.shelf_life, (bool, np.bool_))
                or not isinstance(self.shelf_life, Integral)
                or self.shelf_life < 2
            ):
                raise ValueError("shelf_life must be None or an integer >= 2")
        if self.capacity is not None:
            if (
                isinstance(self.capacity, (bool, np.bool_))
                or not isinstance(self.capacity, Integral)
                or self.capacity < 1
            ):
                raise ValueError("capacity must be None or a positive integer")

        for share_name in (
            "lifo_share",
            "promo_lifo_share",
            "historical_promo_attenuation",
            "promo_fresh_cost_share",
        ):
            val = float(getattr(self, share_name))
            if not np.isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError(f"{share_name} must be in [0.0, 1.0]")

        for std_name in ("demand_noise_std", "promo_lift_std"):
            val = float(getattr(self, std_name))
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"{std_name} must be finite and nonnegative")

        if not np.isfinite(self.promo_lift_mean) or self.promo_lift_mean <= 0.0:
            raise ValueError("promo_lift_mean must be finite and positive")

        for clip_name in ("demand_noise_clip", "promo_lift_clip"):
            low, high = getattr(self, clip_name)
            if not (np.isfinite(low) and np.isfinite(high) and 0.0 <= low <= high):
                raise ValueError(f"{clip_name} must satisfy 0 <= low <= high")

        lifts_map: dict[int, float] = {}
        for cat, lift in self.category_promo_lifts:
            if isinstance(cat, (bool, np.bool_)) or not isinstance(cat, Integral) or cat < 0:
                raise ValueError("category_promo_lifts keys must be nonnegative integers")
            if not np.isfinite(lift) or lift <= 0.0:
                raise ValueError("category_promo_lifts values must be finite and positive")
            lifts_map[int(cat)] = float(lift)
        object.__setattr__(
            self,
            "category_promo_lifts",
            tuple(sorted(lifts_map.items())),
        )

    @property
    def scenario_days(self) -> int:
        return self.warmup_days + self.episode_days

    @property
    def num_actions(self) -> int:
        base = self.max_order + 1
        return 2 * base if self.promo_enabled else base

    @property
    def is_v0_compat(self) -> bool:
        return (
            self.warmup_days == WARMUP_DAYS
            and self.episode_days == EPISODE_DAYS
            and self.lead_time == LEAD_TIME
            and self.max_order == MAX_ORDER
            and self.holding_cost == 1.0
            and self.shortage_cost == 9.0
            and self.spoilage_cost == 0.0
            and self.fixed_order_cost == 0.0
            and self.promo_fixed_cost == 0.0
            and self.promo_unit_cost == 0.0
            and self.overflow_cost == 0.0
            and self.shelf_life is None
            and self.capacity is None
            and self.lifo_share == 0.0
            and not self.promo_enabled
            and self.historical_promo_attenuation == 1.0
            and self.promo_fresh_cost_share == 1.0
            and self.demand_noise_std == 0.0
        )

    def encode_action(self, order: int, promo_flag: int = 0) -> int:
        if isinstance(order, (bool, np.bool_)) or not isinstance(order, Integral):
            raise ValueError("order must be an integer")
        if not 0 <= int(order) <= self.max_order:
            raise ValueError(f"order must be in [0, {self.max_order}]")
        if isinstance(promo_flag, (bool, np.bool_)) or not isinstance(promo_flag, Integral):
            raise ValueError("promo_flag must be 0 or 1")
        flag = int(promo_flag)
        if flag not in (0, 1):
            raise ValueError("promo_flag must be 0 or 1")
        if flag == 1 and not self.promo_enabled:
            raise ValueError("promo_flag=1 requires promo_enabled=True")
        return flag * (self.max_order + 1) + int(order)

    def decode_action(self, action: int) -> tuple[int, int]:
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, Integral):
            raise ValueError("action must be an integer")
        idx = int(action)
        if not 0 <= idx < self.num_actions:
            raise ValueError(f"action must be in [0, {self.num_actions - 1}]")
        stride = self.max_order + 1
        return idx % stride, idx // stride

    def valid_action_mask(self, order_allowed: bool) -> np.ndarray:
        mask = np.zeros(self.num_actions, dtype=np.int8)
        if order_allowed:
            mask[:] = 1
        else:
            mask[0] = 1
            if self.promo_enabled:
                mask[self.max_order + 1] = 1
        return mask

    def category_lift(self, category: int) -> float:
        for cat, lift in self.category_promo_lifts:
            if cat == category:
                return lift
        return float(self.promo_lift_mean)

    def with_category_promo_lifts(self, lifts: dict[int, float] | tuple[tuple[int, float], ...]) -> "EnvConfig":
        items = tuple(sorted((int(k), float(v)) for k, v in (lifts.items() if isinstance(lifts, dict) else lifts)))
        return replace(self, category_promo_lifts=items)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "warmup_days": self.warmup_days,
            "episode_days": self.episode_days,
            "lead_time": self.lead_time,
            "max_order": self.max_order,
            "holding_cost": self.holding_cost,
            "shortage_cost": self.shortage_cost,
            "spoilage_cost": self.spoilage_cost,
            "fixed_order_cost": self.fixed_order_cost,
            "promo_fixed_cost": self.promo_fixed_cost,
            "promo_unit_cost": self.promo_unit_cost,
            "overflow_cost": self.overflow_cost,
            "shelf_life": self.shelf_life,
            "capacity": self.capacity,
            "lifo_share": self.lifo_share,
            "promo_enabled": self.promo_enabled,
            "promo_lifo_share": self.promo_lifo_share,
            "historical_promo_attenuation": self.historical_promo_attenuation,
            "promo_fresh_cost_share": self.promo_fresh_cost_share,
            "demand_noise_std": self.demand_noise_std,
            "demand_noise_clip": list(self.demand_noise_clip),
            "promo_lift_mean": self.promo_lift_mean,
            "promo_lift_std": self.promo_lift_std,
            "promo_lift_clip": list(self.promo_lift_clip),
            "category_promo_lifts": [[cat, lift] for cat, lift in self.category_promo_lifts],
        }

    @classmethod
    def from_preset(cls, preset: str, **overrides) -> "EnvConfig":
        if preset not in PRESET_REGISTRY:
            raise ValueError(f"Unknown preset {preset!r}; expected one of {tuple(PRESET_REGISTRY)}")
        base = PRESET_REGISTRY[preset]
        return replace(base, **overrides) if overrides else base


PRESET_REGISTRY: dict[str, EnvConfig] = {
    "v0": EnvConfig(name="v0"),
    "v1": EnvConfig(
        name="v1",
        holding_cost=1.0,
        shortage_cost=9.0,
        spoilage_cost=12.0,
        fixed_order_cost=12.0,
        overflow_cost=12.0,
        shelf_life=3,
        capacity=50,
        lifo_share=0.75,
        promo_enabled=False,
        demand_noise_std=0.15,
    ),
    "v2": EnvConfig(
        name="v2",
        holding_cost=1.0,
        shortage_cost=9.0,
        spoilage_cost=12.0,
        fixed_order_cost=12.0,
        promo_fixed_cost=2.0,
        promo_unit_cost=1.2,
        overflow_cost=12.0,
        shelf_life=3,
        capacity=50,
        lifo_share=0.75,
        promo_enabled=True,
        promo_lifo_share=0.10,
        historical_promo_attenuation=0.35,
        promo_fresh_cost_share=0.25,
        demand_noise_std=0.15,
        promo_lift_mean=1.40,
        promo_lift_std=0.25,
    ),
}
