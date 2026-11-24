"""Import saved PPO trials into W&B without changing running training processes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    root = args.campaign.resolve()
    target = json.loads((root / "wandb-target.json").read_text())
    os.environ["WANDB_BASE_URL"] = target["base_url"]
    import wandb
    manifest = json.loads((root / "manifest.json").read_text())
    state_path = root / "wandb-sync.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"trials": {}}
    def settings():
        # The SDK can populate run-specific fields on Settings; never reuse it across runs.
        return wandb.Settings(base_url=target["base_url"], console="off", x_disable_stats=True,
                              disable_code=True, save_code=False, init_timeout=30)
    group = root.name

    def save_state():
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
        temporary.replace(state_path)

    def trial(directory):
        timing = json.loads((directory / "timing.json").read_text())
        if timing["exit_code"] != 0:
            raise RuntimeError(f"Training failed: {directory.name}")
        report = json.loads((directory / "report.json").read_text())
        ident = hashlib.sha256(f"{group}/{directory.name}/metrics-v2".encode()).hexdigest()[:16]
        # Metrics and hyperparameters only. Raw logs, checkpoints, source and manifests stay local.
        config = {k: report[k] for k in (
            "seed", "updates", "episodes_per_update", "training_episodes", "training_decisions",
            "hidden_size", "optimizer", "estimator", "versions", "device", "gpu_name",
        )}
        config.update({"campaign": group, "physical_gpu": timing["physical_gpu"],
                       "reused_from_prior_campaign": bool(timing.get("reused", False)),
                       "original_training_started_at_utc": timing["started_at_utc"],
                       "validation_case_hash": report["evaluation"]["case_ids_sha256"],
                       "validation_cases": report["evaluation"]["cases"],
                       "posthoc_import": True})
        run = wandb.init(entity=target["entity"], project=target["project"], id=ident,
                         name=directory.name, group=group, job_type="ppo-trial",
                         config=config, resume="allow", mode="online", settings=settings(),
                         dir=str(root), tags=["ppo", "gpu", "posthoc", "validation"])
        exit_code = 1
        try:
            run.define_metric("update")
            run.define_metric("train_*", step_metric="update")
            run.define_metric("validation_*", step_metric="update")
            # Preserve the original logging cadence; no invented intermediate points.
            records = []
            for line in (directory / "training.log").read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "update" not in row:
                    continue
                records.append(row)
            # Explicit history indexes make a retry resume after the last committed point.
            resume_step = run.step
            for index, row in enumerate(records):
                if index < resume_step:
                    continue
                run.log({"update": row["update"],
                         "environment_decisions": row["update"] * report["episodes_per_update"] * 12,
                         **{f"train_{k}": v for k, v in row.items() if k != "update"}}, step=index)
            metrics = report["evaluation"]["metrics"]
            policy = metrics["trained_ppo"]
            cbs = metrics["capped_base_stock"]
            final = {"update": report["updates"],
                     "validation_cbs_savings_percent": 100 * (cbs["mean_cost"] - policy["mean_cost"]) / cbs["mean_cost"],
                     "validation_cbs_mean_cost": cbs["mean_cost"],
                     "validation_initial_mean_cost": metrics["initial_ppo"]["mean_cost"],
                     **{f"validation_{k}": v for k, v in policy.items() if v is not None},
                     "runtime_wall_seconds": timing["wall_seconds"]}
            if len(records) >= resume_step:
                run.log(final, step=len(records))
            run.summary.update(final)
            url = run.url
            exit_code = 0
        finally:
            run.finish(exit_code=exit_code)
        return {"id": ident, "url": url, "status": "synced"}

    while True:
        for directory in sorted(root.glob("updates-*-seed-*")):
            if directory.name in state["trials"] or not (directory / "timing.json").exists():
                continue
            try:
                state["trials"][directory.name] = trial(directory)
                save_state()
                print(f"synced {directory.name}", flush=True)
            except Exception as exc:
                print(f"sync failed {directory.name}: {type(exc).__name__}: {exc}", flush=True)
        if len(state["trials"]) == len(manifest["jobs"]) and (root / "summary.json").exists():
            break
        if not args.watch:
            break
        time.sleep(5)
    if len(state["trials"]) == len(manifest["jobs"]) and "aggregate" not in state:
        summary = json.loads((root / "summary.json").read_text())
        run = wandb.init(entity=target["entity"], project=target["project"], group=group,
                         name=group + "-summary", job_type="sweep-summary", mode="online",
                         id=hashlib.sha256(f"{group}/summary".encode()).hexdigest()[:16], resume="allow",
                         config={"posthoc_import": True, "seeds": sorted({j["seed"] for j in manifest["jobs"]})},
                         settings=settings(), dir=str(root))
        exit_code = 1
        try:
            run.define_metric("update_budget")
            run.define_metric("sweep_*", step_metric="update_budget")
            resume_step = run.step
            for index, row in enumerate(summary["groups"]):
                if index < resume_step:
                    continue
                run.log({"update_budget": row["updates"],
                         **{f"sweep_{k}": v for k, v in row.items() if k != "updates"}}, step=index)
            state["aggregate"] = {"url": run.url, "id": run.id}
            exit_code = 0
        finally:
            run.finish(exit_code=exit_code)
        save_state()
    print(json.dumps({"synced_trials": len(state["trials"]), "expected_trials": len(manifest["jobs"]),
                      "aggregate": state.get("aggregate")}), flush=True)


if __name__ == "__main__":
    main()
