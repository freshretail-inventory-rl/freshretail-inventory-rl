"""Save a trained policy with everything needed to rebuild it, and load it back for evaluation."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch

from inventory_sim.config import EnvConfig

from .policy import ObservationEncoder
from .registry import build_policy


def save_policy(
    path: Path,
    policy: torch.nn.Module,
    encoder: ObservationEncoder,
    *,
    arch: str,
    algo: str,
    hidden_size: int,
    run: dict,
) -> None:
    """Write weights, the encoder's category vocabulary and env config, and `run` provenance."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": policy.state_dict(),
        "arch": arch,
        "algo": algo,
        "hidden_size": hidden_size,
        "categories": list(encoder.categories),
        "env_config": asdict(encoder.config),
        "run": run,
    }, path)


def load_policy(path: Path, *, expected_fit_days: int | None = None) -> tuple[torch.nn.Module, ObservationEncoder]:
    """Rebuild a saved policy in eval mode together with the encoder it was trained with."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    fit_days = checkpoint.get("run", {}).get("fit_days")
    if expected_fit_days is not None and fit_days is not None and fit_days != expected_fit_days:
        raise ValueError(f"this stage requires day {expected_fit_days} (checkpoint fit day {fit_days})")
    config = EnvConfig(**checkpoint["env_config"])
    encoder = ObservationEncoder(checkpoint["categories"], config=config)
    policy = build_policy(
        checkpoint["arch"], checkpoint["algo"],
        observation_size=encoder.size, hidden_size=checkpoint["hidden_size"], config=config,
    )
    policy.load_state_dict(checkpoint["model_state"])
    return policy.eval(), encoder
