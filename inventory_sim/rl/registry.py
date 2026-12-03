"""Component registries and factory for plug-and-play RL experiments."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import inspect
from typing import Any

from inventory_sim.config import EnvConfig

from .advantages import GAE, GroupRelativeAdvantage, MonteCarloReturn
from .policy import ActorCritic, FactoredActorCritic, ResidualActorCritic
from .ppo import PPO, VanillaPG
from .rollout import GroupedBatchSampler, UniformBatchSampler

POLICY_REGISTRY: dict[str, Callable[..., Any]] = {}
ESTIMATOR_REGISTRY: dict[str, Callable[..., Any]] = {}
UPDATER_REGISTRY: dict[str, Callable[..., Any]] = {}


def _register(registry: dict[str, Any], name: str):
    def decorator(obj):
        if name in registry:
            raise ValueError(f"Duplicate registration for {name!r}")
        registry[name] = obj
        return obj

    return decorator


def register_policy(name: str):
    """Register a policy constructor under `name`."""
    return _register(POLICY_REGISTRY, name)


def register_estimator(name: str):
    """Register an advantage estimator constructor under `name`."""
    return _register(ESTIMATOR_REGISTRY, name)


def register_updater(name: str):
    """Register a policy updater constructor under `name`."""
    return _register(UPDATER_REGISTRY, name)


register_policy("mlp")(ActorCritic)
register_policy("res_mlp")(ResidualActorCritic)
register_policy("factored_mlp")(FactoredActorCritic)

register_estimator("gae")(GAE)
register_estimator("mc")(MonteCarloReturn)


@register_estimator("grpo")
def _build_grpo(group_size: int = 4, **kwargs) -> GroupRelativeAdvantage:
    return GroupRelativeAdvantage(group_size=group_size, step_level=False, **kwargs)


@register_estimator("rloo")
def _build_rloo(group_size: int = 4, **kwargs) -> GroupRelativeAdvantage:
    return GroupRelativeAdvantage(group_size=group_size, step_level=True, **kwargs)


register_updater("ppo")(PPO)
register_updater("reinforce")(VanillaPG)


@dataclass(frozen=True)
class _AlgoSpec:
    estimator: str
    updater: str
    grouped: bool
    estimator_kwargs: tuple[tuple[str, Any], ...] = ()


_ALGO_SPECS: dict[str, _AlgoSpec] = {
    "ppo": _AlgoSpec(estimator="gae", updater="ppo", grouped=False),
    "ppo_gae": _AlgoSpec(estimator="gae", updater="ppo", grouped=False),
    "ppo_mc": _AlgoSpec(
        estimator="mc", updater="ppo", grouped=False, estimator_kwargs=(("use_critic", True),),
    ),
    "reinforce": _AlgoSpec(
        estimator="mc", updater="reinforce", grouped=False, estimator_kwargs=(("use_critic", False),),
    ),
    "a2c": _AlgoSpec(estimator="gae", updater="reinforce", grouped=False),
    "grpo": _AlgoSpec(estimator="grpo", updater="ppo", grouped=True),
    "rloo": _AlgoSpec(estimator="rloo", updater="reinforce", grouped=True),
    "rloo_ppo": _AlgoSpec(estimator="rloo", updater="ppo", grouped=True),
}


def build_experiment(
    arch: str,
    algo: str,
    *,
    observation_size: int,
    hidden_size: int,
    config: EnvConfig | str | None,
    learning_rate: float,
    group_size: int = 4,
):
    """Build `(policy, estimator, updater, sampler)` from registered RL components."""
    if arch not in POLICY_REGISTRY:
        raise ValueError(f"Unknown policy architecture {arch!r}; expected one of {tuple(POLICY_REGISTRY)}")
    if algo not in _ALGO_SPECS:
        raise ValueError(f"Unknown RL algorithm {algo!r}; expected one of {tuple(_ALGO_SPECS)}")

    if config is None:
        cfg = EnvConfig()
    elif isinstance(config, str):
        cfg = EnvConfig.from_preset(config)
    else:
        cfg = config

    policy_cls = POLICY_REGISTRY[arch]
    policy_kwargs: dict[str, Any] = {
        "hidden_size": hidden_size,
        "num_actions": cfg.num_actions,
    }
    if "max_order" in inspect.signature(policy_cls).parameters:
        policy_kwargs["max_order"] = cfg.max_order
    policy = policy_cls(observation_size, **policy_kwargs)

    spec = _ALGO_SPECS[algo]
    est_kwargs = dict(spec.estimator_kwargs)
    if spec.grouped:
        est_kwargs["group_size"] = group_size
    estimator = ESTIMATOR_REGISTRY[spec.estimator](**est_kwargs)
    updater = UPDATER_REGISTRY[spec.updater](policy, learning_rate=learning_rate)
    sampler = GroupedBatchSampler(group_size=group_size) if spec.grouped else UniformBatchSampler()
    return policy, estimator, updater, sampler
