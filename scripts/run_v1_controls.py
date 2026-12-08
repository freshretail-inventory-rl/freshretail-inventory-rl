"""v1 control runs reported in docs/results/v1-controls-20261208.

1. grouped: PPO-GAE and PPO-MC that collect episodes in groups of 8 sharing one scenario and its
   demand noise, as RLOO-PPO does, next to ordinary PPO-GAE, PPO-MC and RLOO-PPO
   (train stores, days 1-49; the 57-70 validation cases).
2. window: RLOO-PPO, GRPO and GBDT Shelf-Aware trained on days 1-35 and evaluated on days 43-56
   of the train stores. Needs `scripts.build_inventory_replay --fit-days 35`.

Every job uses one setting (learning rate 1.5e-3, group size 8, GBDT tuned on 48 training cases),
not the main campaign's per-algorithm settings. Writes the two trial tables, the window's per-case
costs and the evaluation manifest that docs/results/v1-controls-20261208/summarize.py reads.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from inventory_sim.ml_baselines import _sample_tune_keys
from scripts import run_local_campaign as campaign
from scripts.sweep_rl_hparams import BASE_CONFIG

CONFIG = {**BASE_CONFIG, "updates": 750, "ml_max_samples": 15000, "ml_tune_cases": 48, "ml_min_batch_grid": [1, 3, 5]}
WINDOW_MODELS = ("ml_gbdt_shelf_aware", "rl_rloo_ppo", "rl_grpo")


def run_task(task: dict) -> list[dict]:
    rows = campaign._execute_task(task)["rows"]
    if task.get("grouped_collection"):
        for row in rows:
            row["model"] += "_grouped"
    return rows


def build_tasks(args) -> list[dict]:
    rl = {"kind": "rl", "preset": "v1", "checkpoints": [CONFIG["updates"]], "collect_telemetry": False}
    grouped = {**rl, "phase": "validation_49", "replay_path": str(args.replay_49.resolve()),
               "train_stage": "train", "fit_days": 49, "eval_stages": ["validation"]}
    window = {"phase": "window_35", "preset": "v1", "replay_path": str(args.replay_35.resolve()),
              "train_stage": "train_35", "fit_days": 35, "eval_stages": ["early_43"]}
    tasks = []
    for seed in args.seeds:
        tasks += [{**grouped, "algo": algo, "seed": seed} for algo in ("ppo_gae", "ppo_mc", "rloo_ppo")]
        tasks += [{**grouped, "algo": algo, "seed": seed, "grouped_collection": True} for algo in ("ppo_gae", "ppo_mc")]
        tasks.append({**window, "kind": "ml", "seed": seed})
        tasks += [{**window, **rl, "algo": algo, "seed": seed} for algo in ("rloo_ppo", "grpo")]
    return tasks


def write_case_costs(path: Path, rows: list[dict], keys: list) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["phase", "preset", "stage", "model", "seed", "collections", "case", "store", "product", "cost"])
        for r in sorted(rows, key=lambda r: (r["model"], r["seed"])):
            costs = r["metrics"]["case_costs"]
            assert len(costs) == len(keys), "every case needs a cost"
            for case, (key, cost) in enumerate(zip(keys, costs)):
                writer.writerow([r["phase"], r["preset"], r["stage"], r["model"], r["seed"], r["collections"],
                                 case, key[0], key[1], cost])


def write_manifest(path: Path, args) -> None:
    name = {args.replay_49: args.replay_49.name, args.replay_35: args.replay_35.name}
    eval_keys = {
        f"{name[args.replay_49]}:validation": campaign._get_eval_keys(str(args.replay_49.resolve()), "validation"),
        f"{name[args.replay_35]}:early_43": campaign._get_eval_keys(str(args.replay_35.resolve()), "early_43"),
    }
    train_35 = campaign._get_source(str(args.replay_35.resolve()), "train_35")
    # Same draw as GBDTShelfAwarePolicy.fit_tuned in the window's ML jobs.
    tune_keys = {f"{name[args.replay_35]}:train_35:seed{seed}": _sample_tune_keys(train_35, CONFIG["ml_tune_cases"], seed + 991)
                 for seed in args.seeds}
    manifest = {
        "key_fields": ["store_id", "product_id", "start_day"],
        "eval_seed": CONFIG["eval_seed"],
        "eval_cases": CONFIG["eval_cases"],
        "ml_tune_cases": CONFIG["ml_tune_cases"],
        "replay_sha256": {name[p]: hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.replay_35, args.replay_49)},
        "eval_keys": {k: [list(map(int, key)) for key in v] for k, v in eval_keys.items()},
        "gbdt_tune_keys": {k: [list(map(int, key)) for key in v] for k, v in tune_keys.items()},
    }
    path.write_text(json.dumps(manifest, allow_nan=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-49", type=Path, required=True)
    parser.add_argument("--replay-35", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(campaign.DEFAULT_SEEDS))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    tasks = build_tasks(args)
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                             initializer=campaign._init_worker, initargs=(CONFIG,)) as pool:
        futures = [pool.submit(run_task, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            print(f"[v1-controls] {done}/{len(tasks)} jobs finished", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    campaign._init_worker(CONFIG)
    window = [r for r in rows if r["phase"] == "window_35" and r["model"] in WINDOW_MODELS]
    campaign._write_csv(args.output_dir / "grouped_trials.csv", [r for r in rows if r["phase"] == "validation_49"])
    campaign._write_csv(args.output_dir / "early_trials.csv", window)
    write_case_costs(args.output_dir / "early_case_costs.csv.gz", window,
                     campaign._get_eval_keys(str(args.replay_35.resolve()), "early_43"))
    write_manifest(args.output_dir / "eval_manifest.json", args)


if __name__ == "__main__":
    main()
