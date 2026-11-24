"""Upload the explicitly approved PPO checkpoints, logs and experiment reports."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    root = args.campaign.resolve()
    target = json.loads((root / "wandb-target.json").read_text())
    state = json.loads((root / "wandb-sync.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    expected = len(manifest["jobs"])
    if summary["status"] != "passed" or summary["completed_trials"] != expected:
        raise RuntimeError("Expected a completed campaign")
    # Explicit allowlist: never walk SDK caches, credentials, source trees or raw datasets.
    files = []
    for trial in summary["trials"]:
        directory = root / f"updates-{trial['updates']:04d}-seed-{trial['seed']}"
        files.extend(directory / name for name in (
            "checkpoint.pt", "training.log", "report.json", "timing.json",
        ))
    for name in ("manifest.json", "summary.json", "trials.csv", "seed-aggregate.csv",
                 "campaign-timing.json", "wandb-verified.json", "entropy-diagnostics.json"):
        path = root / name
        if path.exists():
            files.append(path)
    files.extend(sorted(root.glob("ppo-*-curve.png")))
    files.extend(sorted(root.glob("ppo-*-curve.svg")))
    files.extend(sorted(root.glob("ppo-*-curve.pdf")))
    if not all(path.is_file() for path in files):
        raise FileNotFoundError("An approved experiment file is missing")
    os.environ["WANDB_BASE_URL"] = target["base_url"]
    import wandb
    settings = wandb.Settings(base_url=target["base_url"], console="off", x_disable_stats=True,
                              disable_code=True, save_code=False, init_timeout=30)
    run = wandb.init(entity=target["entity"], project=target["project"],
                     id=state["aggregate"]["id"], resume="must", mode="online",
                     group=root.name, job_type="sweep-summary", settings=settings, dir=str(root))
    exit_code = 1
    try:
        artifact = wandb.Artifact(root.name + "-approved-files", type="ppo-experiment",
                                  description=f"{expected} PPO checkpoints, original logs, reports, timing, source hash manifest and presentation figures. Uploaded after explicit user approval.",
                                  metadata={"trials": expected, "file_count": len(files),
                                            "validation_only": True,
                                            "seeds": sorted({row['seed'] for row in summary['trials']})})
        for path in files:
            artifact.add_file(str(path), name=str(path.relative_to(root)))
        logged = run.log_artifact(artifact)
        logged.wait(timeout=120)
        receipt = {"artifact": logged.qualified_name, "id": logged.id, "url": logged.url,
                   "file_count": len(files), "bytes": sum(p.stat().st_size for p in files),
                   "files_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in files}}
        (root / "artifact-upload.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in receipt.items() if k != "files_sha256"}, indent=2), flush=True)
        exit_code = 0
    finally:
        run.finish(exit_code=exit_code)


if __name__ == "__main__":
    main()
