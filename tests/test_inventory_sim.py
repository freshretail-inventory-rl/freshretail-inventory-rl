import unittest

import gymnasium as gym
import numpy as np
from gymnasium.utils.env_checker import check_env

from inventory_sim.env import InventoryEnv, Scenario


def scenario(key=(1, 2, 15), demand=6):
    return Scenario(
        key=key,
        demand=np.full(21, demand),
        calendar=np.tile([2, 0, 0.8, 1], (21, 1)),
        category=3,
        daily_sales=6.0,
    )


class InventoryEnvTest(unittest.TestCase):
    def test_warmup_handoff_keeps_distinct_orders(self):
        demand = np.full(21, 6)
        demand[5:7] = [0, 13]
        path = Scenario((1, 2, 15), demand, np.zeros((21, 4)), 3, 6.0)
        env = InventoryEnv([path])
        observation, _ = env.reset()
        # Warmup day 6 orders 6 and day 7 orders 0 after carryover from day 6.
        np.testing.assert_array_equal(observation["history"][-2:], [[0, 6, 0], [12, 0, 1]])
        self.assertEqual(observation["inventory"].item(), 6)
        self.assertEqual(observation["next_arrival"].item(), 0)
        observation, reward, *_ = env.step(0)
        self.assertEqual(reward, 0)
        self.assertEqual(observation["inventory"].item(), 0)

    def test_warmup_and_two_day_pipeline(self):
        env = InventoryEnv([scenario()], diagnostics=True)
        observation, _ = env.reset(seed=42)
        self.assertEqual(observation["inventory"].item(), 6)
        self.assertEqual(observation["next_arrival"].item(), 6)
        np.testing.assert_array_equal(observation["history"][:, 0], [6] * 7)
        self.assertEqual(observation["days_remaining"].item(), 14)

        observation, reward, terminated, _, info = env.step(10)
        self.assertEqual((reward, info["sold"], terminated), (0, 6, False))
        self.assertEqual(observation["inventory"].item(), 6)
        self.assertEqual(observation["next_arrival"].item(), 10)
        observation, *_ = env.step(0)
        self.assertEqual(observation["inventory"].item(), 10)
        self.assertEqual(observation["next_arrival"].item(), 0)
        np.testing.assert_array_equal(observation["calendar"][0], [2, 0, np.float32(0.8), 1])

    def test_last_order_and_terminal_cost(self):
        env = InventoryEnv([scenario()], diagnostics=True)
        env.reset()
        for _ in range(11):
            env.step(0)
        obs, reward, *_ = env.step(9)  # Day 12
        self.assertEqual(reward, -54)
        self.assertEqual(obs["order_allowed"], 0)
        with self.assertRaises(ValueError):
            env.step(1)
        obs, reward, terminated, truncated, _ = env.step(0)
        self.assertEqual((reward, terminated, truncated), (-54, False, False))
        self.assertEqual(obs["inventory"].item(), 9)
        obs, reward, terminated, truncated, info = env.step(0)
        self.assertEqual((reward, terminated, truncated), (-3, True, False))
        self.assertEqual(info["ending_inventory"], 3)
        self.assertEqual(obs["days_remaining"].item(), 0)
        self.assertTrue(env.observation_space.contains(obs))
        with self.assertRaises(gym.error.ResetNeeded):
            env.step(0)

    def test_scenario_selection_and_gym_contract(self):
        env = InventoryEnv([scenario(), scenario((1, 2, 16), 8)])
        check_env(env, skip_render_check=True)
        _, left = env.reset(seed=31)
        _, right = env.reset(seed=31)
        self.assertEqual(left["scenario_id"], right["scenario_id"])
        first, info = env.reset(options={"scenario_id": (1, 2, 16)})
        env.step(9)
        second, _ = env.reset(options={"scenario_id": (1, 2, 16)})
        self.assertEqual(info["scenario_id"], (1, 2, 16))
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
        self.assertNotIn("demand", first)
        self.assertNotIn("daily_sales", first)
        self.assertNotIn("demand", info)

    def test_default_info_and_invalid_boolean_actions(self):
        env = InventoryEnv([scenario(demand=10)])
        env.reset()
        for invalid in (True, np.bool_(False)):
            with self.assertRaises(ValueError):
                env.step(invalid)
        obs, reward, _, _, info = env.step(0)
        self.assertLess(reward, 0)
        self.assertEqual(obs["days_remaining"].item(), 13)
        self.assertEqual(info, {})

    def test_scenario_arrays_remain_immutable(self):
        demand = np.full(21, 6)
        calendar = np.tile([2, 0, -0.3, 1], (21, 1))
        path = Scenario((1, 2, 15), demand, calendar, 3, 6.0)
        demand[:] = 0
        calendar[:] = 0
        self.assertEqual(path.demand[0], 6)
        self.assertAlmostEqual(path.calendar[0, 2], -0.3)
        for values in (path.demand, path.calendar):
            with self.assertRaises(ValueError):
                values.flags.writeable = True

    def test_invalid_category_and_calendar_codes(self):
        demand = np.full(21, 6)
        calendar = np.tile([2, 0, 1.5, 1], (21, 1))
        for category in (-1, 3.5, 3.0, True, np.bool_(False)):
            with self.subTest(category=category), self.assertRaises(ValueError):
                Scenario((1, 2, 15), demand, calendar, category, 6.0)
        for column, value in ((0, 7), (0, 2.5), (1, 2), (3, -1)):
            invalid = calendar.copy()
            invalid[0, column] = value
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                Scenario((1, 2, 15), demand, invalid, 3, 6.0)


if __name__ == "__main__":
    unittest.main()
