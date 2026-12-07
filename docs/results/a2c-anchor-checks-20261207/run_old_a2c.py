"""Re-run the 2026-12-04 A2C update (2 epochs x 256-decision minibatches) on v2 validation in this environment.

Run from a checkout of d4db74d (PYTHONPATH=<that checkout>) so scripts.run_local_campaign is the old code.
"""
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import run_local_campaign as c

CFG = {"eval_cases": 512, "eval_seed": 43, "updates": 750, "episodes_per_update": 64, "hidden_size": 128,
       "learning_rate": 1.5e-3, "group_size": 8, "arch": "hurdle_mlp", "minibatch_size": 256,
       "ml_max_samples": 15000, "ml_tune_cases": 48, "telemetry_stride": 10, "model_dir": None}

if __name__ == "__main__":
    out, replay = Path(sys.argv[1]), sys.argv[2]
    from inventory_sim.rl.registry import build_experiment
    _, _, upd, _ = build_experiment("hurdle_mlp", "a2c", observation_size=200, hidden_size=8, config="v2",
                                    learning_rate=1e-3, minibatch_size=256)
    assert (upd.epochs, upd.minibatch_size) == (2, 256), "not the old A2C update"
    tasks = [{"kind": "rl", "phase": "validation_49", "preset": "v2", "algo": "a2c", "seed": s,
              "replay_path": replay, "train_stage": "train", "fit_days": 49, "eval_stages": ["validation"],
              "checkpoints": [50, 150, 300, 500, 750], "collect_telemetry": True} for s in (42, 43, 44, 45, 46)]
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn"), initializer=c._init_worker,
                             initargs=(CFG,)) as pool:
        results = list(pool.map(c._run_rl_job, tasks))
    out.mkdir(parents=True, exist_ok=True)
    c._write_csv(out / "all_trials.csv", [r for res in results for r in res["rows"]])
    tel = [t for res in results for t in res["telemetry"]]
    (out / "telemetry_curves.json").write_text(json.dumps({"curves": c._aggregate_telemetry(tel)}, indent=2))
    print("done", out)
