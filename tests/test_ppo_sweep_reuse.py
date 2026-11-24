import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.sweep_inventory_ppo import main


class SweepReuseTest(unittest.TestCase):
    def prepare(self, root):
        prior = root / "prior"
        prior.mkdir()
        replay = root / "replay.parquet"
        replay.write_bytes(b"replay-content-for-copy-test")
        digest = hashlib.sha256(replay.read_bytes()).hexdigest()
        files = [Path("scripts/train_inventory_ppo.py"), *Path("inventory_sim").rglob("*.py")]
        source_hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        jobs = [{"updates": 200, "seed": seed} for seed in (42, 43)]
        manifest = {"jobs": jobs, "replay": str(replay.resolve()), "source_sha256": source_hashes,
                    "validation_limit": 512, "validation_seed": 43, "episodes_per_update": 32}
        (prior / "manifest.json").write_text(json.dumps(manifest))
        (prior / "summary.json").write_text(json.dumps({
            "status": "passed", "replay_hashes": [digest], "trials": jobs,
        }))
        for job, cost in zip(jobs, (80, 90)):
            directory = prior / f"updates-0200-seed-{job['seed']}"
            directory.mkdir()
            policy = {"mean_cost": cost, "fill_rate": .8, "mean_holding_cost": 10,
                      "mean_shortage_cost": cost-10, "store_macro_mean_cost": cost}
            report = {**job, "device": "cuda:0", "replay_sha256": digest,
                      "training_decisions": 200 * 32 * 12,
                      "evaluation": {"case_ids_sha256": "same-cases", "metrics": {
                          "initial_ppo": {"mean_cost": 150}, "trained_ppo": policy,
                          "capped_base_stock": {"mean_cost": 100}}}}
            (directory / "report.json").write_text(json.dumps(report))
            (directory / "checkpoint.pt").write_bytes(b"frozen-checkpoint")
            (directory / "training.log").write_text('{"update":200}\n')
            (directory / "timing.json").write_text(json.dumps({
                "exit_code": 0, "physical_gpu": 0, "wall_seconds": 1,
            }))
        return prior, replay

    def test_identical_trials_are_copied_without_launching_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prior, replay = self.prepare(root)
            output = root / "new"
            argv = ["sweep", "--output", str(output), "--replay", str(replay),
                    "--reuse-from", str(prior), "--updates", "200", "--seeds", "42", "43", "--gpus", "0"]
            with patch("sys.argv", argv), patch("scripts.sweep_inventory_ppo.subprocess.run") as launch:
                main()
            launch.assert_not_called()
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["completed_trials"], 2)
            self.assertTrue(all(row["reused"] for row in summary["trials"]))
            self.assertEqual(summary["groups"][0]["cost_mean"], 85)
            timing = json.loads((output / "campaign-timing.json").read_text())
            self.assertEqual((timing["reused_trials"], timing["new_trials"]), (2, 0))
            self.assertEqual((output / "updates-0200-seed-42/checkpoint.pt").read_bytes(), b"frozen-checkpoint")

    def test_changed_replay_is_rejected_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prior, replay = self.prepare(root)
            replay.write_bytes(b"different-content")
            argv = ["sweep", "--output", str(root / "new"), "--replay", str(replay),
                    "--reuse-from", str(prior), "--updates", "200", "--seeds", "42", "--gpus", "0"]
            with patch("sys.argv", argv), patch("scripts.sweep_inventory_ppo.subprocess.run") as launch:
                with self.assertRaisesRegex(RuntimeError, "replay contents differ"):
                    main()
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
