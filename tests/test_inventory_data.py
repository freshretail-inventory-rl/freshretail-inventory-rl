import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from inventory_sim.scenarios import ScenarioSource, fit_daily_sales
from scripts.build_inventory_replay import fit_priors


def panel():
    frames = []
    for store, product, category, split, sales in [
        (1, 11, 4, "train", 5.0),
        (2, 12, 4, "train", 8.0),
        (3, 11, 4, "eval", 500.0),
    ]:
        day = np.arange(91)
        frames.append(pd.DataFrame({
            "store_id": store, "product_id": product, "first_category_id": category,
            "split": split, "day_idx": day, "dow": day % 7, "holiday_flag": 0,
            "activity_flag": 0, "discount": 1.0, "stock_hour6_22_cnt": 0,
            "sale_qty": np.where(day < 49, sales, 1000.0),
            "demand_intraday_int": 6, "fit_days": 49,
        }))
    return pd.concat(frames, ignore_index=True)


class InventoryDataTest(unittest.TestCase):
    def test_preprocessing_help_exits_before_creating_data(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "build_processed_dataset.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            isolated_script = shutil.copy(script, root / "scripts")
            result = subprocess.run(
                [sys.executable, "-B", isolated_script, "--help"], cwd=root,
                capture_output=True, text=True, check=True,
            )
            self.assertIn("usage:", result.stdout)
            self.assertFalse((root / "data").exists())

    def test_fit_uses_training_stores_and_cutoff(self):
        df = panel()
        prior = fit_priors(df, 49)
        np.testing.assert_array_equal(prior, [5] * 91 + [8] * 91 + [5] * 91)
        df.loc[df.day_idx.ge(49) | df.split.eq("eval"), "sale_qty"] = 99999
        np.testing.assert_array_equal(prior, fit_priors(df, 49))

    def test_warmup_uses_only_prior_dates_and_train_fallback(self):
        df = panel()
        early_eval = (df.store_id == 3) & (df.day_idx < 7)
        df.loc[early_eval, "stock_hour6_22_cnt"] = 1
        lookup = fit_daily_sales(df, start=15)
        self.assertEqual(lookup.loc[(3, 11)], 5)
        df.loc[df.day_idx.ge(7), "sale_qty"] = 1e7
        self.assertEqual(fit_daily_sales(df, start=15).loc[(3, 11)], 5)

    def test_sampling_and_stage_provenance(self):
        df = panel()
        train = ScenarioSource(df, "train")
        self.assertEqual(train.starts, tuple(range(15, 37)))
        scenario = train.get((2, 12, 36))
        self.assertEqual(scenario.demand.shape, (21,))
        self.assertEqual(scenario.daily_sales, 8)
        self.assertEqual(train.sample(np.random.default_rng(15)).key,
                         train.sample(np.random.default_rng(15)).key)
        with self.assertRaises(KeyError):
            train.get((3, 11, 15))
        with self.assertRaises(KeyError):
            train.get((1, 11, 37))
        with self.assertRaises(ValueError):
            ScenarioSource(df, "final")
        final = ScenarioSource(df.assign(fit_days=70), "unseen")
        self.assertEqual(final.starts, (78,))
        self.assertEqual(list(final.keys()), [(3, 11, 78)])


if __name__ == "__main__":
    unittest.main()
