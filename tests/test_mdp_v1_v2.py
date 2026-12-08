"""Comprehensive unit tests for v1/v2 MDP dynamics, configs, and promo lift calibration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from gymnasium.utils.env_checker import check_env

from inventory_sim.calibration import (
    CALIBRATION_COLUMNS,
    calibrate_env_config,
    fit_category_promo_lifts,
)
from inventory_sim.config import EnvConfig
from inventory_sim.env import InventoryEnv, Scenario


def make_scenario(
    key: tuple[int, int, int] = (1, 2, 15),
    demand: int | np.ndarray = 10,
    category: int = 3,
    daily_sales: float = 10.0,
) -> Scenario:
    demand_arr = (
        np.full(21, demand, dtype=np.int64)
        if isinstance(demand, int)
        else np.asarray(demand, dtype=np.int64)
    )
    return Scenario(
        key=key,
        demand=demand_arr,
        calendar=np.tile([2, 0, 1.0, 0], (21, 1)),
        category=category,
        daily_sales=daily_sales,
    )


def make_calibration_panel() -> pd.DataFrame:
    rows: list[dict] = []
    # Category 1: clear promo lift (~1.5x), many promo days
    # Category 2: small promo count, shrunk toward global ratio
    # Category 3: low-volume series (< 1.0 mean) excluded, plus valid series
    specs = [
        # (store, product, category, split, base_sale, promo_sale, promo_mod)
        (1, 101, 1, "train", 10.0, 16.0, 4),
        (2, 102, 1, "train", 20.0, 32.0, 4),
        (3, 103, 2, "train", 10.0, 12.0, 10),
        (4, 104, 3, "train", 0.2, 0.4, 5),  # series_mean < 1.0 -> must be excluded
        (5, 105, 3, "train", 8.0, 14.0, 5),
        (6, 101, 1, "val", 50.0, 500.0, 2),
        (7, 103, 2, "eval", 50.0, 500.0, 2),
    ]
    for store, product, cat, split, base_sale, promo_sale, promo_mod in specs:
        for day in range(60):
            use_activity = int(day % promo_mod == 0)
            use_discount = 0.85 if (day % promo_mod == 1 and promo_mod <= 5) else 1.0
            is_promo = use_activity == 1 or use_discount < 0.92
            sale = promo_sale if is_promo else base_sale
            rows.append(
                {
                    "split": split,
                    "day_idx": day,
                    "store_id": store,
                    "product_id": product,
                    "first_category_id": cat,
                    "stock_hour6_22_cnt": 0,
                    "sale_qty": sale,
                    "activity_flag": use_activity,
                    "discount": use_discount,
                }
            )
    return pd.DataFrame(rows)


class EnvConfigTests(unittest.TestCase):
    def test_presets_and_properties(self):
        v0 = EnvConfig.from_preset("v0")
        v1 = EnvConfig.from_preset("v1")
        v2 = EnvConfig.from_preset("v2")

        self.assertTrue(v0.is_v0_compat)
        self.assertEqual(v0.num_actions, 41)
        self.assertIsNone(v0.shelf_life)
        self.assertIsNone(v0.capacity)
        self.assertFalse(v0.promo_enabled)

        self.assertFalse(v1.is_v0_compat)
        self.assertEqual(v1.num_actions, 41)
        self.assertEqual(v1.shelf_life, 3)
        self.assertEqual(v1.capacity, 50)
        self.assertAlmostEqual(v1.lifo_share, 0.75)
        self.assertEqual(v1.spoilage_cost, 12.0)
        self.assertEqual(v1.fixed_order_cost, 12.0)
        self.assertEqual(v1.overflow_cost, 12.0)
        self.assertFalse(v1.promo_enabled)
        self.assertAlmostEqual(v1.demand_noise_std, 0.15)

        self.assertFalse(v2.is_v0_compat)
        self.assertEqual(v2.num_actions, 82)
        self.assertTrue(v2.promo_enabled)
        self.assertAlmostEqual(v2.promo_lifo_share, 0.10)
        self.assertEqual(v2.promo_fixed_cost, 2.0)
        self.assertEqual(v2.promo_unit_cost, 1.2)
        self.assertAlmostEqual(v2.historical_promo_attenuation, 0.35)
        self.assertAlmostEqual(v2.promo_fresh_cost_share, 0.25)
        self.assertAlmostEqual(v2.promo_lift_mean, 1.40)
        self.assertAlmostEqual(v2.promo_lift_std, 0.25)

        custom = EnvConfig.from_preset("v2", capacity=60)
        self.assertEqual(custom.capacity, 60)
        self.assertTrue(custom.promo_enabled)

        with self.assertRaises(ValueError):
            EnvConfig.from_preset("unknown")

        calibrated = v2.with_category_promo_lifts({5: 1.45, 2: 1.25})
        self.assertEqual(calibrated.category_promo_lifts, ((2, 1.25), (5, 1.45)))
        self.assertAlmostEqual(calibrated.category_lift(2), 1.25)
        self.assertAlmostEqual(calibrated.category_lift(999), v2.promo_lift_mean)
        self.assertEqual(calibrated.to_dict()["category_promo_lifts"], [[2, 1.25], [5, 1.45]])

    def test_validation_errors(self):
        invalid_kwargs = [
            {"name": ""},
            {"warmup_days": 0},
            {"warmup_days": True},
            {"episode_days": 2, "lead_time": 2},
            {"lead_time": 0},
            {"max_order": 0},
            {"holding_cost": -0.1},
            {"shortage_cost": float("nan")},
            {"spoilage_cost": float("inf")},
            {"fixed_order_cost": -1.0},
            {"promo_fixed_cost": -1.0},
            {"promo_unit_cost": -1.0},
            {"overflow_cost": -1.0},
            {"shelf_life": 1},
            {"shelf_life": True},
            {"capacity": 0},
            {"capacity": False},
            {"lifo_share": -0.01},
            {"lifo_share": 1.01},
            {"promo_lifo_share": 1.5},
            {"demand_noise_std": -0.1},
            {"promo_lift_std": -0.1},
            {"promo_lift_mean": 0.0},
            {"demand_noise_clip": (1.5, 0.5)},
            {"promo_lift_clip": (-0.1, 2.0)},
            {"category_promo_lifts": ((-1, 1.2),)},
            {"category_promo_lifts": ((True, 1.2),)},
            {"category_promo_lifts": ((1, 0.0),)},
        ]
        for kwargs in invalid_kwargs:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                EnvConfig(**kwargs)

    def test_encode_decode_and_valid_action_mask(self):
        v1 = EnvConfig.from_preset("v1")
        v2 = EnvConfig.from_preset("v2")

        for order in (0, 15, v1.max_order):
            encoded = v1.encode_action(order)
            self.assertEqual(encoded, order)
            self.assertEqual(v1.decode_action(encoded), (order, 0))
        with self.assertRaises(ValueError):
            v1.encode_action(0, promo_flag=1)
        for bad in (-1, v1.max_order + 1, True, np.bool_(False)):
            with self.assertRaises(ValueError):
                v1.encode_action(bad)
            with self.assertRaises(ValueError):
                v1.decode_action(bad)

        for flag in (0, 1):
            for order in range(v2.max_order + 1):
                action = v2.encode_action(order, flag)
                self.assertEqual(v2.decode_action(action), (order, flag))
        with self.assertRaises(ValueError):
            v2.encode_action(0, promo_flag=2)
        with self.assertRaises(ValueError):
            v2.encode_action(0, promo_flag=True)
        with self.assertRaises(ValueError):
            v2.decode_action(v2.num_actions)

        v1_allowed = v1.valid_action_mask(True)
        self.assertEqual(v1_allowed.dtype, np.int8)
        self.assertEqual(int(v1_allowed.sum()), v1.num_actions)

        v1_blocked = v1.valid_action_mask(False)
        self.assertEqual(int(v1_blocked.sum()), 1)
        self.assertEqual(v1_blocked[0], 1)

        v2_allowed = v2.valid_action_mask(True)
        self.assertEqual(int(v2_allowed.sum()), v2.num_actions)

        v2_blocked = v2.valid_action_mask(False)
        self.assertEqual(int(v2_blocked.sum()), 2)
        self.assertEqual(v2_blocked[v2.encode_action(0, 0)], 1)
        self.assertEqual(v2_blocked[v2.encode_action(0, 1)], 1)


class InventoryEnvV1V2Tests(unittest.TestCase):
    def test_check_env_passes_for_v1_and_v2(self):
        scenarios = [
            make_scenario(key=(1, 2, 15), demand=8, category=1, daily_sales=8.0),
            make_scenario(key=(1, 3, 15), demand=12, category=2, daily_sales=12.0),
        ]
        v1_env = InventoryEnv(scenarios, config="v1")
        check_env(v1_env, skip_render_check=True)

        v2_cfg = EnvConfig.from_preset("v2").with_category_promo_lifts({1: 1.4, 2: 1.25})
        v2_env = InventoryEnv(scenarios, config=v2_cfg)
        check_env(v2_env, skip_render_check=True)

        v0_obs, _ = InventoryEnv(scenarios, config="v0").reset(seed=7)
        v1_obs, _ = v1_env.reset(seed=7)
        v2_obs, _ = v2_env.reset(seed=7)
        for key in ("inventory_by_age", "aux_history", "action_mask"):
            self.assertNotIn(key, v0_obs)
            self.assertIn(key, v1_obs)
            self.assertIn(key, v2_obs)

    def test_age_cohort_aging_lifo_cannibalization_and_promo_fifo_clearance(self):
        path = make_scenario(demand=10, category=3, daily_sales=10.0)
        v1_det = EnvConfig.from_preset("v1", demand_noise_std=0.0)
        v2_det = EnvConfig.from_preset("v2", demand_noise_std=0.0, promo_lift_std=0.0)

        env_v1 = InventoryEnv([path], config=v1_det, diagnostics=True)
        env_v2 = InventoryEnv([path], config=v2_det, diagnostics=True)

        obs_v1, _ = env_v1.reset(seed=0)
        obs_v2, _ = env_v2.reset(seed=0)
        np.testing.assert_array_equal(obs_v1["inventory_by_age"], [10, 0, 0])
        np.testing.assert_array_equal(obs_v2["inventory_by_age"], [10, 0, 0])

        # Over-order 20 for 4 days so age cohorts fill up to [20, 12, 8] before day 4.
        for _ in range(4):
            obs_v1, *_ = env_v1.step(v1_det.encode_action(20))
            obs_v2, *_ = env_v2.step(v2_det.encode_action(20, 0))

        np.testing.assert_array_equal(obs_v1["inventory_by_age"], [20, 12, 8])
        np.testing.assert_array_equal(obs_v2["inventory_by_age"], [20, 12, 8])

        # Day 4 in v1 (lifo_share=0.75): 8 taken from fresh cohort 0, only 2 from cohort 2 -> 6 spoil.
        obs_v1, reward_v1, _, _, info_v1 = env_v1.step(v1_det.encode_action(0))
        self.assertEqual(info_v1["realized_demand"], 10)
        self.assertGreater(info_v1["spoiled"], 0)
        self.assertEqual(info_v1["spoiled"], 6)
        self.assertEqual(info_v1["spoilage_cost"], 72.0)
        self.assertGreater(info_v1["spoilage_cost"], 0.0)
        np.testing.assert_array_equal(obs_v1["inventory_by_age"], [20, 12, 12])
        self.assertLess(reward_v1, 0.0)

        # Day 4 in v2 with promo_flag=1 (promo_lifo_share=0.10, lift=1.40):
        # realized_demand = round(10 * 1.40) = 14; lifo=1 from cohort 0, fifo=13 clears all 8 in cohort 2.
        obs_v2, _, _, _, info_v2 = env_v2.step(v2_det.encode_action(0, promo_flag=1))
        self.assertEqual(info_v2["realized_demand"], 14)
        self.assertEqual(info_v2["sold"], 14)
        self.assertEqual(info_v2["sold_fresh"], 1)
        self.assertEqual(info_v2["sold_older"], 13)
        self.assertEqual(info_v2["spoiled"], 0)
        self.assertEqual(info_v2["spoilage_cost"], 0.0)
        self.assertAlmostEqual(info_v2["promo_cost"], 2.0 + 1.2 * (13 + 0.25 * 1))
        np.testing.assert_array_equal(obs_v2["inventory_by_age"], [20, 19, 7])

        # Also confirm the same mechanism under default stochastic v1 vs v2 with paired CRN seed.
        stoch_v1 = InventoryEnv([path], config="v1", diagnostics=True)
        stoch_v2 = InventoryEnv([path], config="v2", diagnostics=True)
        stoch_v1.reset(seed=11)
        stoch_v2.reset(seed=11)
        for _ in range(4):
            stoch_v1.step(20)
            stoch_v2.step(20)
        _, _, _, _, s_info_v1 = stoch_v1.step(0)
        _, _, _, _, s_info_v2 = stoch_v2.step(stoch_v2.config.encode_action(0, 1))
        self.assertGreater(s_info_v1["spoiled"], 0)
        self.assertGreater(s_info_v1["spoilage_cost"], 0.0)
        self.assertLess(s_info_v2["spoiled"], s_info_v1["spoiled"])
        self.assertEqual(s_info_v2["spoiled"], 0)
        self.assertGreater(s_info_v2["realized_demand"], s_info_v1["realized_demand"])

    def test_capacity_overflow_and_fixed_order_cost(self):
        path = make_scenario(demand=0, category=3, daily_sales=15.0)
        cfg = EnvConfig.from_preset("v1", demand_noise_std=0.0)
        env = InventoryEnv([path], config=cfg, diagnostics=True)
        obs, _ = env.reset(seed=3)
        # During warmup with demand=0, target=45 fills inventory + next_arrival up to 45.
        self.assertLessEqual(obs["inventory"].item(), cfg.capacity)

        obs, _, _, _, info_order = env.step(cfg.encode_action(40))
        self.assertEqual(info_order["order_cost"], cfg.fixed_order_cost)

        obs, _, _, _, info_overflow = env.step(cfg.encode_action(0))
        self.assertEqual(info_overflow["order_cost"], 0.0)
        self.assertGreater(info_overflow["overflow"], 0)
        self.assertEqual(info_overflow["overflow_cost"], cfg.overflow_cost * info_overflow["overflow"])
        self.assertGreater(info_overflow["overflow_cost"], 0.0)
        self.assertEqual(obs["inventory"].item(), cfg.capacity)
        self.assertEqual(int(obs["inventory_by_age"].sum()), cfg.capacity)

    def test_gaussian_stochasticity_and_crn_paired_determinism(self):
        demand = np.full(21, 10, dtype=np.int64)
        scenarios = [
            make_scenario(key=(1, 2, 15), demand=demand, category=1, daily_sales=10.0),
            make_scenario(key=(1, 2, 16), demand=demand, category=2, daily_sales=10.0),
        ]
        env = InventoryEnv(scenarios, config="v2", diagnostics=True)
        cfg = env.config

        def run_episode(seed: int, promo_flag: int) -> tuple[list[dict], list[float], list[int]]:
            obs, info_reset = env.reset(seed=seed, options={"scenario_id": (1, 2, 15)})
            self.assertEqual(info_reset["scenario_id"], (1, 2, 15))
            # Warmup days (day < 7) are deterministic regardless of seed.
            np.testing.assert_array_equal(obs["history"][:, 0], np.full(7, 10))
            obs_trace = [obs]
            rewards = []
            realized = []
            for day in range(cfg.episode_days):
                order = 10 if day < cfg.episode_days - cfg.lead_time else 0
                obs, reward, terminated, truncated, info = env.step(cfg.encode_action(order, promo_flag))
                self.assertFalse(truncated)
                self.assertEqual(terminated, day == cfg.episode_days - 1)
                obs_trace.append(obs)
                rewards.append(reward)
                realized.append(info["realized_demand"])
            return obs_trace, rewards, realized

        obs_a, rew_a, dem_a = run_episode(seed=101, promo_flag=0)
        obs_a_repeat, rew_a_repeat, dem_a_repeat = run_episode(seed=101, promo_flag=0)
        _, _, dem_b = run_episode(seed=202, promo_flag=0)

        self.assertEqual(rew_a, rew_a_repeat)
        self.assertEqual(dem_a, dem_a_repeat)
        for left, right in zip(obs_a, obs_a_repeat, strict=True):
            for k in left:
                np.testing.assert_array_equal(left[k], right[k])
        self.assertNotEqual(dem_a, dem_b)

        _, _, dem_promo_1 = run_episode(seed=101, promo_flag=1)
        _, _, dem_promo_1_repeat = run_episode(seed=101, promo_flag=1)
        _, _, dem_promo_2 = run_episode(seed=202, promo_flag=1)
        self.assertEqual(dem_promo_1, dem_promo_1_repeat)
        self.assertNotEqual(dem_promo_1, dem_promo_2)

    def test_final_lead_time_days_in_v2(self):
        env = InventoryEnv([make_scenario()], config="v2", diagnostics=True)
        cfg = env.config
        obs, _ = env.reset(seed=5)

        for _ in range(cfg.episode_days - cfg.lead_time):
            self.assertEqual(obs["order_allowed"], 1)
            self.assertEqual(int(obs["action_mask"].sum()), cfg.num_actions)
            obs, *_ = env.step(cfg.encode_action(5, 0))

        for remaining_step in range(cfg.lead_time):
            self.assertEqual(obs["order_allowed"], 0)
            mask = obs["action_mask"]
            self.assertEqual(int(mask.sum()), 2)
            self.assertEqual(mask[cfg.encode_action(0, 0)], 1)
            self.assertEqual(mask[cfg.encode_action(0, 1)], 1)
            for forbidden in (cfg.encode_action(1, 0), cfg.encode_action(1, 1)):
                with self.assertRaises(ValueError):
                    env.step(forbidden)

            # Promo flag 1 with zero order remains legal during the final lead-time days.
            obs, _, terminated, _, info = env.step(cfg.encode_action(0, 1))
            self.assertEqual(info["order"], 0)
            self.assertEqual(info["promo_flag"], 1)
            self.assertEqual(terminated, remaining_step == cfg.lead_time - 1)

    def test_promo_induced_demand_does_not_incur_shortage_penalty(self):
        # Warmup daily_sales=11 gives 11 units on shelf entering scored day 0.
        # Day 7 base demand=10 -> organic_demand=10, promo_flag=1 lifts realized_demand=14.
        # Selling all 11 satisfies organic_demand=10 completely, so lost_sales=0 and shortage_cost=0.
        demand = np.array([11] * 7 + [10] * 14, dtype=np.int64)
        path = make_scenario(demand=demand, category=3, daily_sales=11.0)
        cfg = EnvConfig.from_preset("v2", demand_noise_std=0.0, promo_lift_std=0.0)
        env = InventoryEnv([path], config=cfg, diagnostics=True)
        obs, _ = env.reset(seed=0)
        self.assertEqual(obs["inventory"].item(), 11)
        _, _, _, _, info = env.step(cfg.encode_action(0, promo_flag=1))
        self.assertEqual(info["organic_demand"], 10)
        self.assertEqual(info["realized_demand"], 14)
        self.assertEqual(info["sold"], 11)
        self.assertEqual(info["lost_sales"], 2)
        self.assertAlmostEqual(info["shortage_cost"], 18.0)

        # Also verify oldest-first overflow eviction preserves fresher cohorts.
        from inventory_sim.dynamics import MixedLifoDepletion

        depl = MixedLifoDepletion()
        next_c, spoiled_ov, overflow = depl.roll_day(np.array([20, 15, 4]), next_arrival=25, capacity=50)
        self.assertEqual(spoiled_ov, 4)
        self.assertEqual(overflow, 10)  # 25 + 20 + 15 - 50 = 10 trimmed from oldest cohort (idx=2)
        np.testing.assert_array_equal(next_c, [25, 20, 5])

    def test_promo_never_creates_lost_sales_without_stockout(self):
        # A lift draw below 1 is clipped to 1, so a promo day with stock left over has no lost sales.
        demand = np.array([11] * 7 + [10] * 14, dtype=np.int64)
        path = make_scenario(demand=demand, category=3, daily_sales=11.0)
        cfg = EnvConfig.from_preset("v2", demand_noise_std=0.0, promo_lift_std=0.0, promo_lift_mean=0.90)
        env = InventoryEnv([path], config=cfg, diagnostics=True)
        env.reset(seed=0)
        _, _, _, _, info = env.step(cfg.encode_action(0, promo_flag=1))
        self.assertEqual(info["organic_demand"], 10)
        self.assertEqual(info["realized_demand"], 10)
        self.assertEqual(info["sold"], 10)
        self.assertEqual(info["lost_sales"], 0)
        self.assertAlmostEqual(info["shortage_cost"], 0.0)

    def test_historical_promo_attenuation_when_calendar_already_promoted(self):
        # Day 7 has activity_flag=1, Day 8 has normal calendar -> Day 7 should attenuate extra lift.
        cal = np.tile([2, 0, 1.0, 0], (21, 1)).astype(np.float32)
        cal[7, 3] = 1.0
        cal[8, 3] = 0.0
        sc = Scenario(
            key=(1, 9, 15),
            demand=np.full(21, 10, dtype=np.int64),
            calendar=cal,
            category=3,
            daily_sales=10.0,
        )
        cfg = EnvConfig.from_preset("v2", demand_noise_std=0.0, promo_lift_std=0.0, promo_lift_mean=1.40)
        env = InventoryEnv([sc], config=cfg, diagnostics=True)
        env.reset(seed=0)
        _, _, _, _, info_day7 = env.step(cfg.encode_action(0, promo_flag=1))
        _, _, _, _, info_day8 = env.step(cfg.encode_action(0, promo_flag=1))
        # Day 7: organic=10, raw_promo=14, attenuated = 10 + round(0.35 * 4) = 11
        self.assertEqual(info_day7["organic_demand"], 10)
        self.assertEqual(info_day7["realized_demand"], 11)
        # Day 8: non-promo day gets full raw_promo=14
        self.assertEqual(info_day8["organic_demand"], 10)
        self.assertEqual(info_day8["realized_demand"], 14)


class CalibrationTests(unittest.TestCase):
    def test_fit_category_promo_lifts_leak_free_and_shrinkage(self):
        panel = make_calibration_panel()
        fit_days = 40
        lifts = fit_category_promo_lifts(panel, fit_days=fit_days)

        self.assertEqual(list(lifts.keys()), sorted(lifts.keys()))
        self.assertEqual(set(lifts.keys()), {1, 2, 3})
        for val in lifts.values():
            self.assertIsInstance(val, float)
            self.assertGreaterEqual(val, 1.10)
            self.assertLessEqual(val, 2.00)

        # Category 1 has true 1.6x lift vs 1.5x-1.75x in cat 3 and 1.2x in cat 2.
        self.assertGreater(lifts[1], lifts[2])

        # Mutate val/eval rows and future train rows (day_idx >= fit_days) -> identical lifts.
        mutated = panel.copy()
        leak_mask = (mutated["split"] != "train") | (mutated["day_idx"] >= fit_days)
        mutated.loc[leak_mask, "sale_qty"] = 99999.0
        mutated.loc[leak_mask, "activity_flag"] = 1
        mutated.loc[leak_mask, "discount"] = 0.10
        self.assertEqual(lifts, fit_category_promo_lifts(mutated, fit_days=fit_days))

        # Mutating stockout rows (stock_hour6_22_cnt > 0) must also not affect lifts.
        with_stockouts = panel.copy()
        stockout_mask = (with_stockouts["split"] == "train") & (with_stockouts["day_idx"] == 0)
        with_stockouts.loc[stockout_mask, "stock_hour6_22_cnt"] = 2
        with_stockouts.loc[stockout_mask, "sale_qty"] = 5000.0
        lifts_no_day0 = fit_category_promo_lifts(
            panel.loc[~stockout_mask].reset_index(drop=True), fit_days=fit_days
        )
        self.assertEqual(fit_category_promo_lifts(with_stockouts, fit_days=fit_days), lifts_no_day0)

        # Verify zero prior_strength removes shrinkage and clipping clamps to [min_lift, max_lift].
        unshrunk = fit_category_promo_lifts(
            panel, fit_days=fit_days, prior_strength=0.0, min_lift=1.25, max_lift=1.65
        )
        self.assertAlmostEqual(unshrunk[1], 1.60, places=6)
        self.assertAlmostEqual(unshrunk[2], 1.25, places=6)  # clipped from 1.20 up to min_lift
        self.assertAlmostEqual(unshrunk[3], 1.65, places=6)  # clipped from 1.75 down to max_lift

    def test_fit_category_promo_lifts_validation(self):
        panel = make_calibration_panel()
        for bad_days in (0, -5, True, np.bool_(True), 3.5):
            with self.subTest(bad_days=bad_days), self.assertRaises(ValueError):
                fit_category_promo_lifts(panel, fit_days=bad_days)

        with self.assertRaises(ValueError):
            fit_category_promo_lifts(panel, fit_days=10, prior_strength=-1.0)
        with self.assertRaises(ValueError):
            fit_category_promo_lifts(panel, fit_days=10, min_lift=1.5, max_lift=1.2)

        for col in CALIBRATION_COLUMNS:
            with self.subTest(missing=col), self.assertRaises(ValueError):
                fit_category_promo_lifts(panel.drop(columns=[col]), fit_days=10)

        empty_train = panel.loc[panel["split"] != "train"]
        self.assertEqual(fit_category_promo_lifts(empty_train, fit_days=10), {})

    def test_calibrate_env_config_from_dataframe_and_parquet(self):
        panel = make_calibration_panel()
        base_cfg = EnvConfig.from_preset("v2")
        from_df = calibrate_env_config(base_cfg, panel, fit_days=40)

        with tempfile.TemporaryDirectory() as tmpdir:
            parquet_path = Path(tmpdir) / "replay.parquet"
            panel.assign(extra_unused_col=123).to_parquet(parquet_path, index=False)
            from_parquet = calibrate_env_config(base_cfg, parquet_path, fit_days=40)
            from_str = calibrate_env_config(base_cfg, str(parquet_path), fit_days=40)

        self.assertEqual(from_df, from_parquet)
        self.assertEqual(from_df, from_str)
        expected = fit_category_promo_lifts(panel, fit_days=40)
        self.assertEqual(dict(from_df.category_promo_lifts), expected)
        for cat, lift in expected.items():
            self.assertAlmostEqual(from_df.category_lift(cat), lift)

        with self.assertRaises(TypeError):
            calibrate_env_config(base_cfg, 123, fit_days=40)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
