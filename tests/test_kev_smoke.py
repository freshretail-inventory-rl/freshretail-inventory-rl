import json
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import URLError

from inventory_sim.kev_policy import KEV_BASE, KEV_RUN
from scripts.smoke_kev import main


class KevSmokeFailureTest(unittest.TestCase):
    def test_mid_episode_timeout_preserves_prior_decisions(self):
        metadata = {"models": [{"name": "kev-latest", "run": KEV_RUN, "base": KEV_BASE}]}
        answer = {"model": "kev-latest", "answers": {"order": {
            "choice": "order_6", "probabilities": {f"order_{q}": float(q == 6) for q in range(41)},
        }}}
        replies = [BytesIO(json.dumps(value).encode()) for value in (metadata, answer, answer)]
        replies.append(URLError("simulated timeout"))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run.json"
            with patch("sys.argv", ["smoke_kev", "--limit", "1", "--output", str(output)]), \
                    patch("inventory_sim.kev_policy.urlopen", side_effect=replies):
                with self.assertRaises(RuntimeError):
                    main()
            self.assertFalse(output.exists())
            record = json.loads(output.with_suffix(".failed.json").read_text())
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["phase"], "paired_evaluation")
            self.assertEqual(record["model_calls"], 2)
            self.assertEqual(record["current_scenario"], [1, 1, 57])
            self.assertIn("simulated timeout", record["error"])


if __name__ == "__main__":
    unittest.main()
