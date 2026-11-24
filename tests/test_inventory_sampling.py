import unittest

import numpy as np
import pandas as pd

from inventory_sim.scenarios import ScenarioSource, fit_daily_sales


def replay():
    tables = []
    for store, sku, category, split, sale in [
        (1, 1, 4, "train", 5.0),
        (1, 2, 4, "train", 9.0),
        (2, 3, 7, "train", 20.0),
        (3, 1, 4, "eval", 100.0),
        (3, 4, 4, "eval", 100.0),
        (3, 5, 9, "eval", 100.0),
    ]:
        day = np.arange(91)
        tables.append(pd.DataFrame({
            "store_id": store, "product_id": sku, "first_category_id": category,
            "split": split, "day_idx": day, "dow": day % 7, "holiday_flag": 0,
            "activity_flag": 0, "discount": 1.0, "sale_qty": sale,
            "stock_hour6_22_cnt": int(split == "eval"),
            "demand_intraday_int": day + 1, "fit_days": 49,
        }))
    return pd.concat(tables, ignore_index=True)


class ScenarioSourceTest(unittest.TestCase):
    def test_row_order_does_not_change_keys_or_seeded_sampling(self):
        frame = replay()
        ordered = ScenarioSource(frame, "train")
        shuffled = ScenarioSource(frame.sample(frac=1, random_state=11), "train")
        self.assertEqual(list(ordered.keys()), list(shuffled.keys()))
        ordered_rng = np.random.default_rng(19)
        shuffled_rng = np.random.default_rng(19)
        self.assertEqual(
            [ordered.sample(ordered_rng).key for _ in range(60)],
            [shuffled.sample(shuffled_rng).key for _ in range(60)],
        )

    def test_scenario_draw_is_pair_uniform_with_different_start_counts(self):
        frame = replay()
        frame = frame.loc[~((frame.store_id == 2) & (frame.day_idx == 20))]
        source = ScenarioSource(frame, "train")
        self.assertEqual(len(source), 22 * 2 + 1)
        self.assertEqual([key for key in source.keys() if key[0] == 2], [(2, 3, 36)])
        # Fixed seed and broad bounds distinguish pair-uniform from key-uniform.
        draws = np.random.default_rng(44)
        share = sum(source.sample(draws).key[0] == 2 for _ in range(600)) / 600
        self.assertGreater(share, 0.27)
        self.assertLess(share, 0.40)

    def test_missing_dates_exclude_only_affected_starts(self):
        frame = replay()
        frame = frame.loc[~((frame.store_id == 1) & (frame.day_idx == 0))]
        source = ScenarioSource(frame.sample(frac=1, random_state=11), "train")
        with self.assertRaises(KeyError):
            source.get((1, 1, 15))
        scenario = source.get((1, 1, 16))
        np.testing.assert_array_equal(scenario.demand, np.arange(9, 30))
        np.testing.assert_array_equal(scenario.calendar[:, 0], np.arange(8, 29) % 7)

    def test_duplicate_dates_and_mixed_provenance_are_rejected(self):
        frame = replay()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            ScenarioSource(pd.concat([frame, frame.iloc[[0]]]), "train")
        frame.loc[0, "fit_days"] = 70
        with self.assertRaisesRegex(ValueError, "fitted"):
            ScenarioSource(frame, "train")

    def test_fallback_hierarchy_uses_training_stores_only(self):
        profiles = fit_daily_sales(replay(), start=15)
        self.assertEqual(profiles.loc[(3, 1)], 5.0)
        self.assertEqual(profiles.loc[(3, 4)], 7.0)
        self.assertAlmostEqual(profiles.loc[(3, 5)], (5 + 9 + 20) / 3)

    def test_no_historical_evidence_raises_for_the_requested_scenario(self):
        frame = replay()
        frame.loc[frame.day_idx.lt(7), "stock_hour6_22_cnt"] = 1
        source = ScenarioSource(frame, "train")
        with self.assertRaisesRegex(ValueError, "No historical non-stockout"):
            source.get((1, 1, 15))
        # Later observations remain usable for a later scenario only.
        self.assertEqual(source.get((1, 1, 18)).daily_sales, 5)

    def test_warmup_mean_uses_only_immediately_preceding_28_days(self):
        frame = replay()
        frame.loc[(frame.store_id == 1) & (frame.day_idx < 21), "sale_qty"] = 1e5
        frame.loc[(frame.store_id == 1) & (frame.day_idx >= 49), "sale_qty"] = 1e5
        self.assertEqual(fit_daily_sales(frame, start=57).loc[(1, 1)], 5.0)
