"""Validation-period checks that the main campaign does not cover.

1. promo_sensitivity: v2 with the promotion lift halved or 1.5x (scripts/run_local_campaign.py
   PROMO_SENSITIVITY) and with the historical-promo attenuation set to 0 or 1, for the main RL
   method, GBDT Shelf-Aware, CBS and the Hindsight Oracle.
2. arch_ablation: RLOO-PPO with `factored_mlp`, i.e. without the base-stock anchor of `hurdle_mlp`.
3. crn_ablation: GRPO and RLOO-PPO with independent noise seeds inside each scenario group.

Every job is a campaign job (train stores, days 1-49; the 57-70 validation cases), so its rows
compare directly with the campaign's v2 validation rows for the same seeds and settings.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from scripts import run_local_campaign as campaign
from scripts.sweep_rl_hparams import BASE_CONFIG


def run_task(task: dict) -> list[dict]:
    rows = campaign._execute_task(task)["rows"]
    for row in rows:
        row["metrics"].pop("case_costs", None)
        if task.get("variant"):
            row["model"] = f"{row['model']}_{task['variant']}"
    return rows


def build_tasks(args, algo_settings: dict) -> list[dict]:
    base = {"replay_path": str(args.replay_49.resolve()), "fit_days": 49, "eval_stages": ["validation"]}
    rl = {**base, "kind": "rl", "train_stage": "train", "checkpoints": [args.updates], "collect_telemetry": False}
    tasks = []
    for preset in campaign.PROMO_SENSITIVITY:
        sens = {**base, "phase": "promo_sensitivity_49", "preset": preset}
        tasks += [{**sens, "kind": "oracle"}, {**sens, "kind": "heuristic"}]
        for seed in args.seeds:
            tasks.append({**sens, "kind": "ml", "seed": seed, "train_stage": "train"})
            tasks.append({**rl, "phase": "promo_sensitivity_49", "preset": preset, "algo": "rloo_ppo",
                          "seed": seed, **algo_settings.get("rloo_ppo", {})})
    for seed in args.seeds:
        tasks.append({**rl, "phase": "arch_ablation_49", "preset": "v2", "algo": "rloo_ppo", "seed": seed,
                      **algo_settings.get("rloo_ppo", {}), "arch": "factored_mlp", "variant": "no_anchor"})
        for algo in ("grpo", "rloo_ppo"):
            tasks.append({**rl, "phase": "crn_ablation_49", "preset": "v2", "algo": algo, "seed": seed,
                          **algo_settings.get(algo, {}), "crn": False, "variant": "no_crn"})
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-49", type=Path, required=True)
    parser.add_argument("--algo-settings", type=Path, required=True, help="Same file as the campaign's")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(campaign.DEFAULT_SEEDS))
    parser.add_argument("--updates", type=int, default=750)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    algo_settings = json.loads(args.algo_settings.read_text(encoding="utf-8"))
    # BASE_CONFIG holds the campaign RL defaults; the ML values match run_local_campaign.py's argparse defaults.
    config = {**BASE_CONFIG, "updates": args.updates, "ml_max_samples": 15000, "ml_tune_cases": 256,
              "ml_min_batch_grid": [1, 3, 5, 8, 12]}
    tasks = build_tasks(args, algo_settings)
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                             initializer=campaign._init_worker, initargs=(config,)) as pool:
        futures = [pool.submit(run_task, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            print(f"[supplementary] {done}/{len(tasks)} jobs finished", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    campaign._write_csv(args.output_dir / "all_trials.csv", rows)
    (args.output_dir / "config.json").write_text(
        json.dumps({**config, "seeds": args.seeds, "algo_settings": algo_settings}, indent=2), encoding="utf-8",
    )


if __name__ == "__main__":
    main()
