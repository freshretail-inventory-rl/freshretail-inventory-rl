"""Component registries and factory for plug-and-play RL experiments."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import inspect
from typing import Any

from inventory_sim.config import EnvConfig

from .advantages import GAE, GroupRelativeAdvantage, MonteCarloReturn
from .dqn import DoubleDQNTrainer, FactoredQNetwork, HurdleQNetwork
from .policy import (
    ActorCritic,
    FactoredActorCritic,
    HurdleGaussianActorCritic,
    JointActorCritic,
    ResidualActorCritic,
)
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
register_policy("joint_mlp")(JointActorCritic)
register_policy("hurdle_mlp")(HurdleGaussianActorCritic)
register_policy("q_net")(FactoredQNetwork)
register_policy("hurdle_q_net")(HurdleQNetwork)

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
register_updater("dqn")(DoubleDQNTrainer)


@dataclass(frozen=True)
class _AlgoSpec:
    estimator: str | None
    updater: str
    grouped: bool
    estimator_kwargs: tuple[tuple[str, Any], ...] = ()
    default_arch: str | None = None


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
    "dqn": _AlgoSpec(estimator=None, updater="dqn", grouped=False, default_arch="q_net"),
}


def build_policy(
    arch: str,
    algo: str,
    *,
    observation_size: int,
    hidden_size: int,
    config: EnvConfig | str | None,
):
    """Build the untrained policy network that `build_experiment` trains for `arch` and `algo`."""
    if algo not in _ALGO_SPECS:
        raise ValueError(f"Unknown RL algorithm {algo!r}; expected one of {tuple(_ALGO_SPECS)}")
    spec = _ALGO_SPECS[algo]
    if algo == "dqn":
        resolved_arch = "hurdle_q_net" if arch in ("hurdle_mlp", "hurdle_q_net") else "q_net"
    else:
        resolved_arch = spec.default_arch if spec.default_arch is not None else arch
    if resolved_arch not in POLICY_REGISTRY:
        raise ValueError(
            f"Unknown policy architecture {resolved_arch!r}; expected one of {tuple(POLICY_REGISTRY)}",
        )

    if config is None:
        cfg = EnvConfig()
    elif isinstance(config, str):
        cfg = EnvConfig.from_preset(config)
    else:
        cfg = config

    policy_cls = POLICY_REGISTRY[resolved_arch]
    policy_kwargs: dict[str, Any] = {
        "hidden_size": hidden_size,
        "num_actions": cfg.num_actions,
    }
    if "max_order" in inspect.signature(policy_cls).parameters:
        policy_kwargs["max_order"] = cfg.max_order
    return policy_cls(observation_size, **policy_kwargs)


def build_experiment(
    arch: str,
    algo: str,
    *,
    observation_size: int,
    hidden_size: int,
    config: EnvConfig | str | None,
    learning_rate: float,
    group_size: int = 4,
    minibatch_size: int | None = None,
    entropy_weight: float | None = None,
    epochs: int | None = None,
    crn: bool = True,
    grouped_collection: bool = False,
):
    """Build `(policy, estimator, updater, sampler)` from registered RL components.

    `epochs` overrides the updater's epoch count; `crn=False` gives grouped episodes their own noise seeds.
    `grouped_collection=True` collects a non-grouped algorithm's episodes in scenario groups as well.
    """
    policy = build_policy(arch, algo, observation_size=observation_size, hidden_size=hidden_size, config=config)
    spec = _ALGO_SPECS[algo]
    if spec.estimator is None:
        estimator = None
    else:
        est_kwargs = dict(spec.estimator_kwargs)
        if spec.grouped:
            est_kwargs["group_size"] = group_size
        estimator = ESTIMATOR_REGISTRY[spec.estimator](**est_kwargs)
    updater_cls = UPDATER_REGISTRY[spec.updater]
    upd_kwargs: dict[str, Any] = {"learning_rate": learning_rate}
    upd_sig = inspect.signature(updater_cls).parameters
    if minibatch_size is not None and "minibatch_size" in upd_sig:
        upd_kwargs["minibatch_size"] = minibatch_size
    if entropy_weight is not None and "entropy_weight" in upd_sig:
        upd_kwargs["entropy_weight"] = entropy_weight
    if epochs is not None and "epochs" in upd_sig:
        upd_kwargs["epochs"] = epochs
    elif spec.updater == "reinforce" and algo == "a2c" and arch == "hurdle_mlp" and "epochs" in upd_sig:
        upd_kwargs["epochs"] = 2
    updater = updater_cls(policy, **upd_kwargs)
    grouped = spec.grouped or grouped_collection
    sampler = GroupedBatchSampler(group_size=group_size, crn=crn) if grouped else UniformBatchSampler()
    return policy, estimator, updater, sampler
