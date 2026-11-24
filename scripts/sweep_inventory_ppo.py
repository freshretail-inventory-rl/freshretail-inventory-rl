"""Run independent seed x update PPO trials, with one process per physical GPU."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import statistics
import subprocess
import sys
import time


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def aggregate(root: Path, jobs: list[dict]) -> dict:
    rows, errors = [], []
    hashes, replay_hashes, cbs_costs = set(), set(), set()
    initial_costs = {}
    for job in jobs:
        directory = root / f"updates-{job['updates']:04d}-seed-{job['seed']}"
        timing = json.loads((directory / "timing.json").read_text())
        if timing["exit_code"] != 0:
            errors.append({**job, "exit_code": timing["exit_code"], "directory": str(directory)})
            continue
        report = json.loads((directory / "report.json").read_text())
        if (report["updates"] != job["updates"] or report["seed"] != job["seed"]
                or not report["device"].startswith("cuda")):
            raise RuntimeError(f"Trial identity or device mismatch: {directory}")
        evaluation = report["evaluation"]
        hashes.add(evaluation["case_ids_sha256"])
        replay_hashes.add(report["replay_sha256"])
        initial = evaluation["metrics"]["initial_ppo"]["mean_cost"]
        if job["seed"] in initial_costs and initial_costs[job["seed"]] != initial:
            raise RuntimeError("Initial policy metrics changed within a seed")
        initial_costs[job["seed"]] = initial
        policy = evaluation["metrics"]["trained_ppo"]
        cbs = evaluation["metrics"]["capped_base_stock"]
        cbs_costs.add(cbs["mean_cost"])
        rows.append({
            **job, "physical_gpu": timing["physical_gpu"],
            "reused": bool(timing.get("reused", False)),
            "wall_seconds": timing["wall_seconds"], "mean_cost": policy["mean_cost"],
            "cbs_mean_cost": cbs["mean_cost"],
            "cbs_savings_percent": 100 * (cbs["mean_cost"] - policy["mean_cost"]) / cbs["mean_cost"],
            "fill_rate": policy["fill_rate"], "holding_cost": policy["mean_holding_cost"],
            "shortage_cost": policy["mean_shortage_cost"],
            "store_macro_cost": policy["store_macro_mean_cost"],
            "training_decisions": report["training_decisions"],
            "report": str(directory / "report.json"),
        })
    if rows and (len(hashes) != 1 or len(replay_hashes) != 1 or len(cbs_costs) != 1):
        raise RuntimeError("Trials do not share the same replay, validation cases and CBS baseline")
    groups = []
    for updates in sorted({row["updates"] for row in rows}):
        group = [row for row in rows if row["updates"] == updates]
        costs = [row["mean_cost"] for row in group]
        savings = [row["cbs_savings_percent"] for row in group]
        groups.append({
            "updates": updates, "seeds": len(group),
            "cost_mean": statistics.mean(costs),
            "cost_std_between_seeds": statistics.stdev(costs) if len(costs) > 1 else None,
            "cost_min": min(costs), "cost_max": max(costs),
            "cbs_savings_mean_percent": statistics.mean(savings),
            "cbs_savings_std_between_seeds_pp": statistics.stdev(savings) if len(savings) > 1 else None,
            "seeds_beating_cbs": sum(value > 0 for value in savings),
            "fill_rate_mean": statistics.mean(row["fill_rate"] for row in group),
            "wall_seconds_mean": statistics.mean(row["wall_seconds"] for row in group),
        })
    summary = {
        "status": "passed" if not errors and len(rows) == len(jobs) else "incomplete",
        "expected_trials": len(jobs), "completed_trials": len(rows), "failed_trials": errors,
        "validation_case_hashes": sorted(hashes), "replay_hashes": sorted(replay_hashes),
        "cbs_mean_cost": next(iter(cbs_costs)) if cbs_costs else None,
        "groups": groups, "trials": sorted(rows, key=lambda row: (row["updates"], row["seed"])),
        "note": "Validation sweep only. Seed SD is not a confidence interval; final evaluation is untouched.",
    }
    write_json(root / "summary.json", summary)
    import csv
    if rows:
        with (root / "trials.csv").open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(summary["trials"])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path, default=Path("data/processed/inventory_replay_49.parquet"))
    parser.add_argument("--gpus", nargs="+", type=int, default=list(range(8)))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(42, 47)))
    parser.add_argument("--updates", nargs="+", type=int, default=list(range(100, 1001, 100)))
    parser.add_argument("--reuse-from", type=Path,
                        help="Reuse completed identical trials from a verified prior campaign")
    args = parser.parse_args()
    if (len(set(args.gpus)) != len(args.gpus) or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.updates)) != len(args.updates) or min(args.gpus) < 0
            or min(args.updates) < 1):
        parser.error("GPU, seed and update lists must be unique and valid")
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [{"updates": updates, "seed": seed}
            for updates in sorted(args.updates, reverse=True) for seed in args.seeds]
    source_files = [Path("scripts/train_inventory_ppo.py"), *Path("inventory_sim").rglob("*.py")]
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "jobs": jobs,
        "gpus": args.gpus, "replay": str(args.replay.resolve()), "validation_limit": 512,
        "validation_seed": 43, "episodes_per_update": 32,
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        "execution": "Independent from-scratch trials; one visible GPU and one active trial per worker",
    }
    reused = set()
    if args.reuse_from:
        prior = json.loads((args.reuse_from / "manifest.json").read_text())
        prior_summary = json.loads((args.reuse_from / "summary.json").read_text())
        if (prior_summary["status"] != "passed" or prior["source_sha256"] != manifest["source_sha256"]
                or prior["replay"] != manifest["replay"]
                or any(prior[key] != manifest[key] for key in (
                    "validation_limit", "validation_seed", "episodes_per_update"))):
            raise RuntimeError("Prior campaign code, data path or evaluation settings do not match")
        with args.replay.open("rb") as replay_file:
            replay_hash = hashlib.file_digest(replay_file, "sha256").hexdigest()
        if prior_summary["replay_hashes"] != [replay_hash]:
            raise RuntimeError("Prior replay contents differ")
        available = {(row["updates"], row["seed"]) for row in prior_summary["trials"]}
        for job in jobs:
            key = (job["updates"], job["seed"])
            if key not in available:
                continue
            name = f"updates-{job['updates']:04d}-seed-{job['seed']}"
            origin = args.reuse_from / name
            destination = args.output / name
            report = json.loads((origin / "report.json").read_text())
            timing = json.loads((origin / "timing.json").read_text())
            if (timing["exit_code"] != 0 or report["updates"] != job["updates"]
                    or report["seed"] != job["seed"] or report["replay_sha256"] != replay_hash):
                raise RuntimeError(f"Prior trial is invalid: {origin}")
            destination.mkdir()
            for filename in ("checkpoint.pt", "report.json", "training.log"):
                shutil.copy2(origin / filename, destination / filename)
            write_json(destination / "timing.json", {
                **timing, "reused": True, "reused_from": str(origin.resolve()),
            })
            reused.add(key)
        manifest["reuse_from"] = str(args.reuse_from.resolve())
        manifest["reused_jobs"] = [{"updates": u, "seed": s} for u, s in sorted(reused)]
    write_json(args.output / "manifest.json", manifest)
    pending = queue.Queue()
    for job in jobs:
        if (job["updates"], job["seed"]) not in reused:
            pending.put(job)
    campaign_start = time.perf_counter()

    def worker(gpu):
        while True:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            directory = args.output / f"updates-{job['updates']:04d}-seed-{job['seed']}"
            directory.mkdir()
            command = [sys.executable, "-u", "-m", "scripts.train_inventory_ppo", str(args.replay),
                       "--updates", str(job["updates"]), "--seed", str(job["seed"]),
                       "--episodes-per-update", "32", "--validation-limit", "512",
                       "--validation-seed", "43", "--device", "cuda",
                       "--output", str(directory / "checkpoint.pt")]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
            started = datetime.now(timezone.utc).isoformat()
            start = time.perf_counter()
            with (directory / "report.json").open("x") as report, (directory / "training.log").open("x") as log:
                result = subprocess.run(command, env=env, stdout=report, stderr=log)
            timing = {"physical_gpu": gpu, "started_at_utc": started,
                      "wall_seconds": time.perf_counter() - start,
                      "exit_code": result.returncode, "command": command}
            write_json(directory / "timing.json", timing)
            print(json.dumps({**job, "gpu": gpu, "exit_code": result.returncode,
                              "seconds": round(timing["wall_seconds"], 2)}), flush=True)
            pending.task_done()

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        list(pool.map(worker, args.gpus))
    summary = aggregate(args.output, jobs)
    write_json(args.output / "campaign-timing.json", {
        "wall_seconds": time.perf_counter() - campaign_start,
        "completed_trials": summary["completed_trials"], "expected_trials": len(jobs),
        "reused_trials": len(reused), "new_trials": len(jobs) - len(reused),
    })
    print(json.dumps({key: value for key, value in summary.items() if key != "trials"}, indent=2))
    if summary["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
