import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from inventory_sim.config import EnvConfig
from inventory_sim.rl.checkpoint import save_policy
from inventory_sim.rl.policy import ObservationEncoder
from inventory_sim.rl.registry import build_policy
from scripts import eval_inventory_sim
from test_inventory_data import panel


class EvalInventoryCheckpointTest(unittest.TestCase):
    def test_saved_policy_uses_its_preset_and_shared_evaluation_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            replay = Path(tmp) / "inventory_replay_49.parquet"
            checkpoint = Path(tmp) / "policy.pt"
            panel().to_parquet(replay, index=False)
            config = EnvConfig.from_preset("v2")
            encoder = ObservationEncoder([4], config=config)
            keys = [(1, 11, 57), (2, 12, 57)]
            for algo, arch in (("rloo_ppo", "hurdle_mlp"), ("dqn", "hurdle_q_net")):
                with self.subTest(algo=algo):
                    policy = build_policy(
                        arch, algo, observation_size=encoder.size, hidden_size=16, config=config,
                    )
                    save_policy(
                        checkpoint, policy, encoder, arch=arch, algo=algo, hidden_size=16, run={"fit_days": 49},
                    )
                    argv = [
                        "eval_inventory_sim", str(replay), "--stage", "validation",
                        "--checkpoint", str(checkpoint), "--seed", "43",
                    ]
                    stdout = io.StringIO()
                    with (
                        patch("sys.argv", argv),
                        patch.object(eval_inventory_sim, "evaluate_hindsight_oracle") as oracle,
                        contextlib.redirect_stdout(stdout),
                    ):
                        eval_inventory_sim.main()
                    result = json.loads(stdout.getvalue())
                    self.assertEqual(result["preset"], "v2")
                    self.assertEqual(result["case_ids_sha256"], hashlib.sha256(json.dumps(keys).encode()).hexdigest())
                    self.assertEqual(set(result["results"]), {"checkpoint"})
                    self.assertEqual(result["results"]["checkpoint"]["episodes"], 2)
                    oracle.assert_not_called()

            stderr = io.StringIO()
            with (
                patch("sys.argv", ["eval_inventory_sim", str(replay), "--stage", "final", "--checkpoint", str(checkpoint)]),
                contextlib.redirect_stderr(stderr),
                self.assertRaises(SystemExit),
            ):
                eval_inventory_sim.main()
            self.assertIn("this stage requires day 70", stderr.getvalue())
