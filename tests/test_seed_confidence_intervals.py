import csv
from pathlib import Path
import tempfile
import unittest

from scripts.seed_confidence_intervals import load_final_costs, welch_interval


class SeedConfidenceIntervalTest(unittest.TestCase):
    def test_keeps_final_budget_and_fixed_baselines_only(self):
        rows = [
            ("rl_rloo_ppo", 42, 750, 10.0),
            ("rl_rloo_ppo", 42, 500, 99.0),  # intermediate checkpoint, must be ignored
            ("ml_gbdt_shelf_aware", 42, 0, 12.0),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "all_trials.csv"
            with path.open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["phase", "preset", "stage", "model", "seed", "collections", "mean_cost"])
                for model, seed, collections, cost in rows:
                    writer.writerow(["validation_49", "v2", "validation", model, seed, collections, cost])
            costs = load_final_costs(path, updates=750)
        key = ("validation_49", "v2", "validation")
        self.assertEqual(costs[(*key, "rl_rloo_ppo")], {42: 10.0})
        self.assertEqual(costs[(*key, "ml_gbdt_shelf_aware")], {42: 12.0})

    def test_difference_sign_follows_model_minus_reference(self):
        result = welch_interval([1.0, 2.0, 3.0], [11.0, 12.0, 14.0])
        self.assertAlmostEqual(result["diff"], 2.0 - 37.0 / 3)
        self.assertLess(result["ci_high"], 0.0)


if __name__ == "__main__":
    unittest.main()
