import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from scripts.sync_ppo_wandb import main


class TrackingSyncTest(unittest.TestCase):
    def test_trial_and_summary_have_distinct_explicit_ids_and_settings(self):
        initializations = []
        def initialize(**kwargs):
            initializations.append(kwargs)
            return SimpleNamespace(
                step=0, summary={}, url="test-url", id=kwargs["id"],
                define_metric=lambda *a, **k: None, log=lambda *a, **k: None,
                finish=lambda exit_code: None,
            )
        sdk = SimpleNamespace(Settings=lambda **kw: dict(kw), init=initialize)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            (root / "manifest.json").write_text(json.dumps({"jobs": [{"seed": 42}]}))
            (root / "summary.json").write_text(json.dumps({"groups": [{"updates": 100, "cost_mean": 80}]}))
            with patch.dict("sys.modules", {"wandb": sdk}), patch.dict(os.environ), \
                    patch("sys.argv", ["sync", str(root)]):
                main()
        self.assertEqual(len(initializations), 2)
        self.assertEqual(len({row["id"] for row in initializations}), 2)
        self.assertIsNot(initializations[0]["settings"], initializations[1]["settings"])

    def fixture(self, root):
        def save(path, value):
            path.write_text(json.dumps(value), encoding="utf-8")
        save(root / "manifest.json", {"jobs": [{"seed": 42}, {"seed": 43}]})
        save(root / "wandb-target.json", {"base_url": "https://api.wandb.ai",
                                       "entity": "test", "project": "test"})
        trial = root / "updates-0100-seed-42"
        trial.mkdir()
        save(trial / "timing.json", {"exit_code": 0, "physical_gpu": 0, "wall_seconds": 1,
                                     "started_at_utc": "2026-11-24T00:00:00+00:00"})
        report = {"seed": 42, "updates": 100, "episodes_per_update": 32,
                  "training_episodes": 3200, "training_decisions": 38400, "hidden_size": 64,
                  "optimizer": {}, "estimator": {}, "versions": {}, "device": "cuda:0",
                  "gpu_name": "test", "evaluation": {"case_ids_sha256": "case-hash", "cases": 1,
                  "metrics": {"trained_ppo": {"mean_cost": 80},
                              "capped_base_stock": {"mean_cost": 100},
                              "initial_ppo": {"mean_cost": 150}}}}
        save(trial / "report.json", report)
        (trial / "training.log").write_text(
            '{"update":1,"actor_loss":0.1}\n{"update":100,"actor_loss":0.2}\n', encoding="utf-8")

    def test_resume_skips_already_committed_history(self):
        calls, finishes = [], []
        run = SimpleNamespace(step=1, summary={}, url="test-url",
                              define_metric=lambda *a, **k: None,
                              log=lambda value, step: calls.append((step, value)),
                              finish=lambda exit_code: finishes.append(exit_code))
        sdk = SimpleNamespace(Settings=lambda **kw: kw, init=lambda **kw: run)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            with patch.dict("sys.modules", {"wandb": sdk}), patch.dict(os.environ), \
                    patch("sys.argv", ["sync", str(root)]):
                main()
                main()  # A fully imported trial is not imported again.
            self.assertEqual([step for step, _ in calls], [1, 2])
            self.assertEqual(finishes, [0])
            self.assertEqual(calls[-1][1]["validation_cbs_savings_percent"], 20)

    def test_import_exception_marks_run_failed(self):
        finishes = []
        def fail(*args, **kwargs):
            raise RuntimeError("simulated connection failure")
        run = SimpleNamespace(step=0, summary={}, url="test-url",
                              define_metric=lambda *a, **k: None, log=fail,
                              finish=lambda exit_code: finishes.append(exit_code))
        sdk = SimpleNamespace(Settings=lambda **kw: kw, init=lambda **kw: run)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            with patch.dict("sys.modules", {"wandb": sdk}), patch.dict(os.environ), \
                    patch("sys.argv", ["sync", str(root)]):
                main()
            self.assertEqual(finishes, [1])
            self.assertFalse((root / "wandb-sync.json").exists())


if __name__ == "__main__":
    unittest.main()
