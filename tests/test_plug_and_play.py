"""Integration tests for plug-and-play RL registries, samplers, ML baselines, and presets."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from inventory_sim.baselines import PerishableCappedBaseStock, evaluate, profile_daily_behavior
from inventory_sim.config import EnvConfig
from inventory_sim.env import InventoryEnv, Scenario
from inventory_sim.ml_baselines import (
    BASELINE_REGISTRY,
    GBDTNewsvendorPolicy,
    GBDTShelfAwarePolicy,
    GBDTTunedNewsvendorPolicy,
    build_baseline,
    register_baseline,
)
from inventory_sim.oracle import evaluate_hindsight_oracle
from inventory_sim.rl.dqn import DoubleDQNTrainer, greedy_q_action
from inventory_sim.rl.policy import ObservationEncoder, greedy_action
from inventory_sim.rl.registry import (
    ESTIMATOR_REGISTRY,
    POLICY_REGISTRY,
    UPDATER_REGISTRY,
    build_experiment,
    register_policy,
)
from inventory_sim.rl.rollout import DecisionEnv, GroupedBatchSampler, UniformBatchSampler, collect_rollouts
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
        self.assertIn("ml_gbdt_tuned", BASELINE_REGISTRY)
        self.assertIn("ml_gbdt_shelf_aware", BASELINE_REGISTRY)

        # Verify tuned ML factory and Hindsight MILP Oracle lower bound across v0/v1/v2.
        for preset in ("v0", "v1", "v2"):
            cfg = EnvConfig.from_preset(preset)
            nv_tuned, sa_tuned = GBDTShelfAwarePolicy.fit_tuned(
                scenarios, cfg, max_samples=64, tune_cases=4, max_iter=10, seed=42, tau_grid=(0.35, 0.65),
            )
            self.assertIsInstance(nv_tuned, GBDTTunedNewsvendorPolicy)
            env = InventoryEnv(scenarios, config=cfg, diagnostics=True)
            oracle = evaluate_hindsight_oracle(
                env, [s.key for s in scenarios], eval_seed=7, return_case_costs=True, return_daily_profile=True,
            )
            rep = evaluate(
                env, [s.key for s in scenarios], {"sa": sa_tuned}, eval_seed=7, return_case_costs=True,
            )
            profile = profile_daily_behavior(env, [s.key for s in scenarios], {"sa": sa_tuned}, eval_seed=7)
            env.close()
            self.assertEqual(len(profile["sa"]), cfg.episode_days)
            self.assertEqual(len(oracle["daily_profile"]), cfg.episode_days)
            for c_sa, c_or in zip(rep["sa"]["case_costs"], oracle["case_costs"], strict=True):
                self.assertLessEqual(c_or, c_sa + 1e-4)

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

        for arch in ("mlp", "res_mlp", "factored_mlp", "joint_mlp", "hurdle_mlp"):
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

    def test_double_dqn_v0_and_v2_masking(self):
        scenarios = _make_scenarios(4)
        source = SimpleNamespace(
            get=lambda key: next(s for s in scenarios if s.key == key),
            sample=lambda rng: scenarios[int(rng.integers(len(scenarios)))],
            sample_key=lambda rng: scenarios[int(rng.integers(len(scenarios)))].key,
            categories=tuple(sorted({s.category for s in scenarios})),
        )
        for arch in ("factored_mlp", "hurdle_mlp"):
            for preset in ("v0", "v2"):
                cfg = EnvConfig.from_preset(preset)
                encoder = ObservationEncoder(source.categories, config=cfg)
                q_net, estimator, trainer, _ = build_experiment(
                    arch,
                    "dqn",
                    observation_size=encoder.size,
                    hidden_size=16,
                    config=cfg,
                    learning_rate=1e-3,
                )
                self.assertIsNone(estimator)
                trainer.minibatch_size = 8
                run_rl_training(
                    source,
                    encoder,
                    q_net,
                    estimator,
                    trainer,
                    updates=3,
                    episodes_per_update=4,
                    seed=7,
                    config=cfg,
                )
                env = InventoryEnv(scenarios, config=cfg, diagnostics=True)
                obs, _ = env.reset(seed=9, options={"scenario_id": scenarios[0].key})
                for day in range(cfg.episode_days):
                    action = greedy_q_action(q_net, encoder, obs)
                    obs, _, terminated, _, info = env.step(action)
                    if day >= cfg.episode_days - cfg.lead_time:
                        self.assertEqual(info["order"], 0)
                self.assertTrue(terminated)
                env.close()

    def test_custom_registration_hooks_work_for_extensions(self):
        self.assertIn("mlp", POLICY_REGISTRY)
        self.assertIn("joint_mlp", POLICY_REGISTRY)
        self.assertIn("hurdle_mlp", POLICY_REGISTRY)
        self.assertIn("hurdle_q_net", POLICY_REGISTRY)
        self.assertIn("grpo", ESTIMATOR_REGISTRY)
        self.assertIn("ppo", UPDATER_REGISTRY)
        self.assertTrue(callable(register_policy))
        self.assertTrue(callable(register_baseline))

    def test_vanilla_policy_gradient_takes_one_full_batch_step(self):
        cfg_v2 = EnvConfig.from_preset("v2")
        encoder = ObservationEncoder([0, 1, 2], config=cfg_v2)
        for algo in ("a2c", "reinforce", "rloo"):
            _, _, updater, _ = build_experiment(
                "hurdle_mlp", algo, observation_size=encoder.size, hidden_size=16,
                config=cfg_v2, learning_rate=1e-3, minibatch_size=256,
            )
            self.assertEqual((updater.epochs, updater.minibatch_size), (1, None), algo)

    def test_hurdle_policy_without_prior_anchor_ignores_the_heuristic_inputs(self):
        cfg_v2 = EnvConfig.from_preset("v2")
        encoder = ObservationEncoder([0, 1, 2], config=cfg_v2)
        obs = torch.zeros(2, encoder.size)
        obs[:, -2] = 1.0  # three sellable days
        obs[1, -1] = 0.5  # only the demand estimate differs, so only the anchor differs
        for arch, anchors_differ in (("hurdle_mlp", True), ("hurdle_mlp_noanchor", False)):
            policy = POLICY_REGISTRY[arch](encoder.size, hidden_size=16, num_actions=cfg_v2.num_actions)
            with torch.no_grad():
                for head in (policy.param_head, policy.res_head, policy.promo_head):
                    head.weight.zero_()  # heads now ignore the hidden state
            logits = policy.actor_logits(obs)
            self.assertEqual(not torch.allclose(logits[0], logits[1]), anchors_differ, arch)

    def test_telemetry_and_bit_reproducibility_on_stochastic_v2(self):
        scenarios = _make_scenarios(4)
        source = SimpleNamespace(
            get=lambda key: next(s for s in scenarios if s.key == key),
            sample=lambda rng: scenarios[int(rng.integers(len(scenarios)))],
            sample_key=lambda rng: scenarios[int(rng.integers(len(scenarios)))].key,
            categories=tuple(sorted({s.category for s in scenarios})),
        )
        cfg_v2 = EnvConfig.from_preset("v2")
        encoder = ObservationEncoder(source.categories, config=cfg_v2)

        for arch in ("factored_mlp", "hurdle_mlp"):
            for algo in ("ppo_gae", "rloo_ppo", "grpo", "a2c"):
                with self.subTest(arch=arch, algo=algo):
                    states = []
                    for _ in range(2):
                        torch.manual_seed(99)
                        policy, estimator, updater, sampler = build_experiment(
                            arch,
                            algo,
                            observation_size=encoder.size,
                            hidden_size=16,
                            config=cfg_v2,
                            learning_rate=1e-3,
                            group_size=2,
                        )
                        envs = [DecisionEnv(InventoryEnv(source, config=cfg_v2)) for _ in range(4)]
                        s_rng = np.random.default_rng(77)
                        a_rng = torch.Generator().manual_seed(77)
                        u_rng = torch.Generator().manual_seed(78)
                        keys, ep_seeds = sampler.sample(source, 4, s_rng)
                        ro = collect_rollouts(envs, keys, policy, encoder, a_rng, episode_seeds=ep_seeds, group_size=getattr(sampler, "group_size", 1))
                        dist_check, _ = policy.distribution(ro.observations.flatten(0, 1), action_mask=ro.action_masks.flatten(0, 1))
                        torch.testing.assert_close(dist_check.log_prob(ro.actions.flatten()), ro.log_probs.flatten())
                        tel = updater.update(ro, estimator.estimate(ro), u_rng)
                        for env in envs:
                            env.close()
                        for required_key in (
                            "actor_loss", "critic_loss", "entropy", "approx_kl", "clip_fraction",
                            "grad_norm", "actor_grad_norm", "critic_grad_norm", "explained_variance",
                            "rollout_mean_cost", "rollout_promo_rate",
                        ):
                            self.assertIn(required_key, tel)
                        states.append([p.detach().clone() for p in policy.parameters()])
                    for p0, p1 in zip(states[0], states[1], strict=True):
                        torch.testing.assert_close(p0, p1)

        # Bit-identical DQN reproducibility + step telemetry
        for dqn_arch in ("factored_mlp", "hurdle_mlp"):
            dqn_states = []
            for _ in range(2):
                torch.manual_seed(99)
                q_net, _, trainer, _ = build_experiment(
                    dqn_arch, "dqn", observation_size=encoder.size, hidden_size=16, config=cfg_v2, learning_rate=1e-3,
                )
                assert isinstance(trainer, DoubleDQNTrainer)
                trainer.minibatch_size = 8
                logs = []
                trainer.train(
                    source, encoder, updates=2, episodes_per_update=4, seed=77, config=cfg_v2,
                    checkpoint_callback=lambda step, st: logs.append((step, st)),
                )
                self.assertEqual(len(logs), 2)
                for k in ("critic_loss", "grad_norm", "mean_q_value", "epsilon", "rollout_promo_rate"):
                    self.assertIn(k, logs[-1][1])
                dqn_states.append([p.detach().clone() for p in q_net.parameters()])
            for p0, p1 in zip(dqn_states[0], dqn_states[1], strict=True):
                torch.testing.assert_close(p0, p1)


if __name__ == "__main__":
    unittest.main()
