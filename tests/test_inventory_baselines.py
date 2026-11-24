import unittest

import numpy as np

from inventory_sim.baselines import CappedBaseStock, FixedOrder, evaluate
from inventory_sim.env import InventoryEnv, Scenario


class InventoryBaselineTest(unittest.TestCase):
    def test_paired_rollouts_and_cost_totals(self):
        scenario = Scenario(
            key=(1, 2, 15),
            demand=np.full(21, 6),
            calendar=np.tile([1, 0, 1.0, 0], (21, 1)),
            category=1,
            daily_sales=6.0,
        )
        result = evaluate(InventoryEnv([scenario], diagnostics=True), [scenario.key],
                          {"fixed": FixedOrder(6), "cbs": CappedBaseStock()})
        self.assertEqual(result["fixed"]["mean_cost"], 0)
        self.assertEqual(result["fixed"]["fill_rate"], 1)
        self.assertEqual(result["cbs"]["mean_cost"], 0)
        self.assertEqual(result["cbs"]["mean_cost_difference_vs_first"], 0)

    def test_end_aware_order(self):
        obs = {
            "order_allowed": 1,
            "inventory": np.array([4]),
            "next_arrival": np.array([6]),
            "history": np.tile([6, 0, 0], (7, 1)),
            "days_remaining": np.array([3]),
        }
        policy = CappedBaseStock()
        self.assertEqual(policy(obs), 6)
        self.assertEqual(FixedOrder(6)(dict(obs, order_allowed=0)), 0)
        self.assertEqual(policy(dict(obs, order_allowed=0)), 0)


if __name__ == "__main__":
    unittest.main()
