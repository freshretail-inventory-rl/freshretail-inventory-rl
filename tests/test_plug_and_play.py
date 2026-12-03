"""Integration tests for plug-and-play RL registries, samplers, ML baselines, and presets."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from inventory_sim.baselines import PerishableCappedBaseStock, evaluate
from inventory_sim.config import EnvConfig
from inventory_sim.env import InventoryEnv, Scenario
from inventory_sim.ml_baselines import (
    BASELINE_REGISTRY,
    GBDTNewsvendorPolicy,
    GBDTShelfAwarePolicy,
    build_baseline,
    register_baseline,
)
from inventory_sim.rl.policy import ObservationEncoder, greedy_action
from inventory_sim.rl.registry import (
    ESTIMATOR_REGISTRY,
    POLICY_REGISTRY,
    UPDATER_REGISTRY,
    build_experiment,
    register_policy,
)
from inventory_sim.rl.rollout import DecisionEnv, GroupedBatchSampler, collect_rollouts
from scripts.train_inventory_ppo import run as run_rl_training


def _make_scenarios(n: int = 4) -> list[Scenario]:
    scenarios = []
    for idx in range(n):
        rng = np.random.default_rng(100 + idx)
        demand = rng.integers(4, 14, size=21)
        calendar = np.tile([2, 0, 0.9, 1], (21, 1))
        scenarios.append(
            Scenario(
                key=(1, 10 + idx, 15),
                demand=demand,
                calendar=calendar,
                category=idx % 3,
                daily_sales=float(demand[:7].mean()),
            )
        )
    return scenarios


class PlugAndPlayTest(unittest.TestCase):
    def test_baseline_registry_and_gbdt_policies_across_presets(self):
        scenarios = _make_scenarios(4)
        for preset in ("v0", "v1", "v2"):
            cfg = EnvConfig.from_preset(preset)
            gbdt_nv = GBDTNewsvendorPolicy.fit_from_source(
                scenarios, cfg, max_samples=64, max_iter=10, seed=42,
            )
            gbdt_sa = GBDTShelfAwarePolicy.from_newsvendor(gbdt_nv)
            env = InventoryEnv(scenarios, config=cfg, diagnostics=True)
            report = evaluate(
                env,
                [s.key for s in scenarios],
                {
                    "cbs": build_baseline("cbs", order_cap=cfg.max_order),
                    "perishable_cbs": build_baseline(
                        "perishable_cbs",
                        fixed_order_cost=cfg.fixed_order_cost,
                        promo_enabled=cfg.promo_enabled,
                        lifo_share=cfg.lifo_share,
                    ),
                    "ml_nv": gbdt_nv,
                    "ml_sa": gbdt_sa,
                },
                eval_seed=7,
            )
            self.assertEqual(report["cbs"]["episodes"], 4)
            self.assertIn("mean_spoilage_cost", report["ml_sa"])
            self.assertIn("promo_rate", report["ml_sa"])
            if preset == "v0":
                self.assertEqual(report["ml_sa"]["promo_rate"], 0.0)
                self.assertEqual(report["ml_sa"]["mean_spoilage_cost"], 0.0)
            env.close()

        self.assertIn("ml_gbdt_newsvendor", BASELINE_REGISTRY)
        self.assertIn("ml_gbdt_shelf_aware", BASELINE_REGISTRY)

    def test_rl_registry_combinations_and_v2_14_decisions(self):
        scenarios = _make_scenarios(4)
        source = SimpleNamespace(
            get=lambda key: next(s for s in scenarios if s.key == key),
            sample=lambda rng: scenarios[int(rng.integers(len(scenarios)))],
            sample_key=lambda rng: scenarios[int(rng.integers(len(scenarios)))].key,
            categories=tuple(sorted({s.category for s in scenarios})),
        )
        cfg_v2 = EnvConfig.from_preset("v2")
        encoder = ObservationEncoder(source.categories, config=cfg_v2)

        for arch in ("mlp", "res_mlp", "factored_mlp"):
            for algo in ("ppo_gae", "ppo_mc", "grpo", "rloo", "reinforce"):
                with self.subTest(arch=arch, algo=algo):
                    policy, estimator, updater, sampler = build_experiment(
                        arch,
                        algo,
                        observation_size=encoder.size,
                        hidden_size=16,
                        config=cfg_v2,
                        learning_rate=1e-3,
                        group_size=2,
                    )
                    run_rl_training(
                        source,
                        encoder,
                        policy,
                        estimator,
                        updater,
                        updates=2,
                        episodes_per_update=4,
                        seed=11,
                        config=cfg_v2,
                        sampler=sampler,
                    )
                    env = InventoryEnv(scenarios, config=cfg_v2, diagnostics=True)
                    obs, _ = env.reset(seed=99, options={"scenario_id": scenarios[0].key})
                    for day in range(14):
                        action = greedy_action(policy, encoder, obs)
                        obs, _, terminated, _, info = env.step(action)
                        if day >= 12:
                            self.assertEqual(info["order"], 0)
                    self.assertTrue(terminated)
                    env.close()

    def test_grouped_crn_sampler_and_v2_mask_in_last_two_days(self):
        scenarios = _make_scenarios(2)
        cfg_v2 = EnvConfig.from_preset("v2")
        encoder = ObservationEncoder([0, 1, 2], config=cfg_v2)
        policy, _, _, _ = build_experiment(
            "factored_mlp",
            "grpo",
            observation_size=encoder.size,
            hidden_size=16,
            config=cfg_v2,
            learning_rate=1e-3,
            group_size=2,
        )
        sampler = GroupedBatchSampler(group_size=2, crn=True)
        rng = np.random.default_rng(5)
        keys, seeds = sampler.sample(
            SimpleNamespace(sample_key=lambda r: scenarios[int(r.integers(2))].key),
            4,
            rng,
        )
        self.assertEqual(keys[0], keys[1])
        self.assertEqual(seeds[0], seeds[1])
        self.assertEqual(keys[2], keys[3])
        self.assertEqual(seeds[2], seeds[3])

        envs = [DecisionEnv(InventoryEnv(scenarios, config=cfg_v2)) for _ in range(4)]
        rollout = collect_rollouts(
            envs,
            keys,
            policy,
            encoder,
            torch.Generator().manual_seed(3),
            episode_seeds=seeds,
            group_size=2,
        )
        self.assertEqual(rollout.actions.shape, (4, 14))
        self.assertIsNotNone(rollout.action_masks)
        assert rollout.action_masks is not None
        self.assertEqual(int(rollout.action_masks[0, -1].sum().item()), 2)
        for env in envs:
            env.close()

    def test_custom_registration_hooks_work_for_extensions(self):
        self.assertIn("mlp", POLICY_REGISTRY)
        self.assertIn("grpo", ESTIMATOR_REGISTRY)
        self.assertIn("ppo", UPDATER_REGISTRY)
        self.assertTrue(callable(register_policy))
        self.assertTrue(callable(register_baseline))


if __name__ == "__main__":
    unittest.main()
