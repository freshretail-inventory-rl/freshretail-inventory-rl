import tempfile
import unittest
from pathlib import Path

import torch

from inventory_sim.config import EnvConfig
from inventory_sim.rl.checkpoint import load_policy, save_policy
from inventory_sim.rl.policy import ObservationEncoder
from inventory_sim.rl.registry import build_policy


class PolicyCheckpointTest(unittest.TestCase):
    def test_round_trip_restores_weights_encoder_and_config(self):
        config = EnvConfig.from_preset("v2")
        encoder = ObservationEncoder([3, 1, 2], config=config)
        for algo in ("rloo_ppo", "dqn"):  # actor-critic and Q-network policies
            with self.subTest(algo=algo), tempfile.TemporaryDirectory() as tmp:
                policy = build_policy("hurdle_mlp", algo, observation_size=encoder.size, hidden_size=16, config=config)
                path = Path(tmp) / "model.pt"
                save_policy(path, policy, encoder, arch="hurdle_mlp", algo=algo, hidden_size=16, run={"seed": 0})

                loaded, loaded_encoder = load_policy(path)

                self.assertIs(type(loaded), type(policy))
                self.assertEqual(loaded_encoder.config, config)
                self.assertEqual(loaded_encoder.categories, encoder.categories)
                for name, weights in policy.state_dict().items():
                    torch.testing.assert_close(loaded.state_dict()[name], weights)


if __name__ == "__main__":
    unittest.main()
