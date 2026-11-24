"""Run real Kev decisions against paired CBS episodes; synthetic data by default."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from inventory_sim.baselines import CappedBaseStock, evaluate
from inventory_sim.env import EPISODE_DAYS, InventoryEnv, Scenario
from inventory_sim.kev_policy import KEV_RUN, KevPolicy
from inventory_sim.scenarios import ScenarioSource


def synthetic_scenarios() -> list[Scenario]:
    """Explicit fixtures, not recovered FreshRetailNet demand or a performance test."""
    calendar = np.array([[day % 7, 0, 1.0, 0] for day in range(21)], dtype=np.float32)
    promotion = calendar.copy()
    promotion[11:14, 2:] = [0.8, 1]
    spike = np.full(21, 6, dtype=np.int64)
    spike[11:14] = 15
    return [
        Scenario((1, 1, 57), np.full(21, 6, dtype=np.int64), calendar, 1, 6.0),
        Scenario((1, 2, 57), np.zeros(21, dtype=np.int64), calendar, 1, 0.0),
        Scenario((1, 3, 57), spike, promotion, 1, 6.0),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18009")
    parser.add_argument("--replay", type=Path, help="Optional 49-day-fit replay, validation only")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.output.exists() or args.output.with_suffix(".failed.json").exists():
        parser.error("output or failure record already exists; use a new run path")
    if args.replay:
        source = ScenarioSource.from_parquet(args.replay, "validation")
        keys = list(source.keys())
        rng = np.random.default_rng(args.seed)
        indices = np.sort(rng.choice(len(keys), min(args.limit, len(keys)), replace=False))
        keys = [keys[i] for i in indices]
        data_kind = "freshretail_validation"
    else:
        source = synthetic_scenarios()[:args.limit]
        keys = [scenario.key for scenario in source]
        data_kind = "synthetic_fixtures"
    policy = KevPolicy(args.base_url, timeout=args.timeout)
    env = InventoryEnv(source, diagnostics=True)
    started = time.perf_counter()
    server_metadata = None
    ledgers = []
    trajectory = []
    current_key = None
    phase = "server_identity"
    try:
        server_metadata = policy.verify_server()
        phase = "paired_evaluation"
        results = evaluate(env, keys, {"capped_base_stock": CappedBaseStock(), "kev_4b": policy})
        # Preserve a complete Kev ledger, including costs on forced-zero days.
        phase = "repeat_evaluation"
        for key in keys:
            current_key = key
            decisions_before = len(policy.decisions)
            observation, _ = env.reset(options={"scenario_id": key})
            trajectory = []
            for day in range(1, EPISODE_DAYS + 1):
                allowed = bool(observation["order_allowed"])
                action = policy(observation)
                observation, reward, done, truncated, info = env.step(action)
                trajectory.append({"day": day, "order_allowed": allowed, "reward": reward, **info})
                if done != (day == EPISODE_DAYS) or truncated:
                    raise RuntimeError("Episode did not terminate exactly after day 14")
            if len(policy.decisions) - decisions_before != 12:
                raise RuntimeError("Expected exactly 12 model decisions per episode")
            if any(row["order"] != 0 for row in trajectory[-2:]):
                raise RuntimeError("Orders must be zero on the last two days")
            ledgers.append({"scenario_id": key, "days": trajectory})
        # Every scenario was run twice with real model decisions; require repeat parity.
        first = policy.decisions[:12 * len(keys)]
        repeat = policy.decisions[12 * len(keys):]
        repeat_actions_match = [x["action"] for x in first] == [x["action"] for x in repeat]
        if not repeat_actions_match:
            raise RuntimeError("Kev action sequence changed on an identical repeated rollout")
    except Exception as exc:
        if phase == "paired_evaluation":
            current_key = keys[min(len(policy.decisions) // 12, len(keys) - 1)]
        failure_path = args.output.with_suffix(".failed.json")
        failure_path.parent.mkdir(parents=True, exist_ok=True)
        with failure_path.open("x", encoding="utf-8") as handle:
            json.dump({
                "status": "failed", "error_type": type(exc).__name__, "error": str(exc),
                "expected_run": KEV_RUN, "server": server_metadata, "phase": phase,
                "data_kind": data_kind, "scenario_ids": keys, "current_scenario": current_key,
                "model_calls": len(policy.decisions), "decisions": policy.decisions,
                "completed_repeat_trajectories": ledgers, "current_trajectory": trajectory,
                "elapsed_seconds": time.perf_counter() - started,
            }, handle, indent=2, allow_nan=False)
        raise
    finally:
        env.close()
    report = {
        "status": "passed", "expected_run": KEV_RUN,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "server": server_metadata,
        "data_kind": data_kind, "replay": str(args.replay) if args.replay else None,
        "stage": "validation" if args.replay else "synthetic", "seed": args.seed,
        "scenario_ids": keys, "results": results,
        "checks": {"complete_14_day_episodes": True, "model_calls_per_episode": 12,
                   "last_two_orders_zero": True, "repeat_actions_match": repeat_actions_match,
                   "all_41_probabilities_validated": True},
        "model_calls": len(policy.decisions), "elapsed_seconds": time.perf_counter() - started,
        "mean_request_latency_seconds": float(np.mean([d["latency_seconds"] for d in policy.decisions])),
        "trajectories": ledgers, "decisions": policy.decisions,
        "note": "Smoke test only; a small subset or synthetic fixtures do not establish policy quality.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k not in ("decisions", "trajectories")}, indent=2))


if __name__ == "__main__":
    main()
