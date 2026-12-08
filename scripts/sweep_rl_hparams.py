"""Validation-only hyperparameter grid for RL algorithms.

Every algorithm gets the learning-rate grid; grouped algorithms (GRPO, RLOO-PPO) also get the
group-size grid and A2C also gets the epoch grid. Each job is the campaign's own RL training
job (scripts/run_local_campaign.py) with the grid values set on the task. Training uses train
stores on days 1-49 and evaluation uses the fixed 57-70 validation cases; the final 78-91
period is never evaluated, so the grid can be used to choose settings.
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import stdev

from scripts import run_local_campaign as campaign
from scripts.seed_confidence_intervals import seed_interval

# Campaign settings shared by every grid point (scripts/run_local_campaign.py defaults).
BASE_CONFIG = {
    "eval_cases": 512, "eval_seed": 43, "episodes_per_update": 64, "hidden_size": 128,
    "arch": "hurdle_mlp", "minibatch_size": 256, "learning_rate": 1.5e-3, "group_size": 8,
    "telemetry_stride": 10,
}


def run_grid_point(task: dict) -> list[dict]:
    rows = campaign._run_rl_job(task)["rows"]
    for row in rows:
        row["metrics"].pop("case_costs", None)
        row.update(algo=task["algo"], learning_rate=task["learning_rate"], group_size=task["group_size"],
                   epochs=task["epochs"])
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    costs = defaultdict(list)
    for row in rows:
        key = (row["algo"], row["learning_rate"], row["group_size"], row["epochs"] or 0, row["collections"])
        costs[key].append(row["metrics"]["mean_cost"])
    return [{"algo": algo, "learning_rate": lr, "group_size": group, "epochs": epochs or None,
             "collections": step, **seed_interval(values), "std_cost": stdev(values)}
            for (algo, lr, group, epochs, step), values in sorted(costs.items())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-49", type=Path, required=True)
    parser.add_argument("--preset", default="v2")
    parser.add_argument("--algos", nargs="+", default=["rloo_ppo"],
                        choices=campaign.DEFAULT_ALGOS)
    parser.add_argument("--learning-rates", nargs="+", type=float, default=[5e-4, 1.5e-3, 3e-3, 6e-3])
    parser.add_argument("--group-sizes", nargs="+", type=int, default=[2, 4, 8, 16],
                        help="grid for GRPO and RLOO-PPO; other algorithms do not group episodes")
    parser.add_argument("--a2c-epochs", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--updates", type=int, default=750)
    parser.add_argument("--checkpoints", nargs="+", type=int, default=[50, 100, 200, 350, 500, 750])
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    episodes = BASE_CONFIG["episodes_per_update"]
    if bad := [g for g in args.group_sizes if g < 2 or episodes % g]:
        parser.error(f"group sizes {bad} must be >= 2 and divide {episodes} episodes per update")
    if len(args.seeds) < 2:
        parser.error("at least 2 seeds are needed for a confidence interval")

    config = {**BASE_CONFIG, "updates": args.updates}
    task_template = {
        # Not "validation_49": that phase also runs a daily-behaviour pass the sweep does not use.
        "phase": "hparam_sweep_49", "preset": args.preset,
        "replay_path": str(args.replay_49.resolve()), "train_stage": "train", "fit_days": 49,
        "eval_stages": ["validation"],
        "checkpoints": sorted({c for c in args.checkpoints if 1 <= c <= args.updates} | {args.updates}),
    }
    tasks = []
    for algo in args.algos:
        groups = args.group_sizes if algo in ("grpo", "rloo_ppo") else [BASE_CONFIG["group_size"]]
        epoch_grid = args.a2c_epochs if algo == "a2c" else [None]
        for lr, group, epochs, seed in itertools.product(args.learning_rates, groups, epoch_grid, args.seeds):
            tasks.append({**task_template, "algo": algo, "learning_rate": lr, "group_size": group,
                          "epochs": epochs, "seed": seed})

    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                             initializer=campaign._init_worker, initargs=(config,)) as pool:
        futures = [pool.submit(run_grid_point, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            print(f"[sweep] {done}/{len(tasks)} jobs finished", flush=True)

    summary = summarize(rows)
    run_config = {**config, **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"config": run_config, "summary": summary, "rows": rows},
                                      indent=2, allow_nan=False), encoding="utf-8")
    for point in summary:
        if point["collections"] == args.updates:
            print(f"{point['algo']:<8} lr={point['learning_rate']:.1e} group={point['group_size']:>2} "
                  f"epochs={point['epochs']}  {point['mean']:7.2f} "
                  f"[{point['ci_low']:7.2f}, {point['ci_high']:7.2f}]  sd {point['std_cost']:.2f}")


if __name__ == "__main__":
    main()
