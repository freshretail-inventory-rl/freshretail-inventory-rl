import unittest

import numpy as np
import pandas as pd

from scripts.build_inventory_replay import fit_priors, fit_profiles, select_recovery_parameters


class ReplayFitTests(unittest.TestCase):
    def panel(self):
        rows = []
        for store, sku, category, split, sales, hour in [
            (1, 10, 4, "train", 5, 10),
            (2, 11, 4, "train", 9, 10),
            (3, 10, 4, "eval", 200, 21),
            (4, 12, 4, "eval", 300, 21),
        ]:
            for day in range(60):
                hourly = np.zeros(24)
                hourly[hour] = sales + (day % 3)
                rows.append({
                    "store_id": store, "product_id": sku, "first_category_id": category,
                    "split": split, "day_idx": day, "is_weekend": int(day % 7 >= 5),
                    "sale_qty": hourly.sum(), "stock_hour6_22_cnt": 0,
                    "hours_sale": hourly / 10, "hours_stock_status": np.zeros(24, dtype=np.int8),
                })
        return pd.DataFrame(rows)

    def test_future_or_held_out_rows_cannot_change_fitted_values(self):
        df = self.panel()
        priors = fit_priors(df, 49)
        profiles, _, overall = fit_profiles(df, 49)
        params = select_recovery_parameters(df, 49, sample_size=100)

        changed = df.copy()
        outside = changed["day_idx"].ge(49) | changed["split"].ne("train")
        changed.loc[outside, "sale_qty"] = 7000
        changed.loc[outside, "hours_sale"] = pd.Series(
            [np.eye(24)[2]] * outside.sum(), index=changed.index[outside])
        np.testing.assert_array_equal(priors, fit_priors(changed, 49))
        changed_profiles, _, changed_overall = fit_profiles(changed, 49)
        np.testing.assert_array_equal(profiles, changed_profiles)
        np.testing.assert_array_equal(overall, changed_overall)
        self.assertEqual(params, select_recovery_parameters(changed, 49, sample_size=100))
        self.assertGreater(params.censored_targets, 0)

    def test_priors_use_sku_then_category_for_unseen_series(self):
        df = self.panel()
        priors = fit_priors(df, 49)
        self.assertEqual(priors[120], priors[0])
        self.assertAlmostEqual(priors[180], (priors[0] + priors[60]) / 2)
