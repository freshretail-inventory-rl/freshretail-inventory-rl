import unittest
from types import SimpleNamespace

import numpy as np

from inventory_sim.env import EPISODE_DAYS, LEAD_TIME, MAX_ORDER, InventoryEnv, Scenario

try:
    import torch
except ImportError:
    torch = None
else:
    from inventory_sim.rl.advantages import AdvantageTargets, GAE
    from inventory_sim.rl.policy import ActorCritic, ObservationEncoder
    from inventory_sim.rl.ppo import PPO
    from inventory_sim.rl.rollout import DecisionEnv, collect_rollouts


def scenario():
    return Scenario(
        key=(1, 2, 15),
        demand=np.full(21, 6),
        calendar=np.tile([0, 0, 1, 0], (21, 1)),
        category=3,
        daily_sales=6.0,
    )


@unittest.skipIf(torch is None, "install requirements-rl.txt to test PPO")
class PPOTest(unittest.TestCase):
    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "CUDA required")
    def test_training_runner_updates_policy_on_cuda(self):
        from scripts.train_inventory_ppo import run
        path = scenario()
        source = SimpleNamespace(
            get=lambda key: path, sample=lambda rng: path, sample_key=lambda rng: path.key,
        )
        encoder = ObservationEncoder([3])
        policy = ActorCritic(encoder.size, hidden_size=8).to("cuda")
        before = policy.actor.weight.detach().clone()
        run(source, encoder, policy, GAE(), PPO(policy, epochs=1),
            updates=2, episodes_per_update=2, seed=42)
        self.assertEqual(policy.actor.weight.device.type, "cuda")
        self.assertFalse(torch.equal(before, policy.actor.weight))
        self.assertTrue(all(torch.isfinite(p).all() for p in policy.parameters()))

    def test_folding_tail_keeps_raw_return_and_only_twelve_actions(self):
        for last_order in (0, 6):
            raw = InventoryEnv([scenario()])
            wrapped = DecisionEnv(InventoryEnv([scenario()], diagnostics=True))
            raw.reset(seed=1)
            wrapped.reset(seed=1)
            orders = [0] * 11 + [last_order]
            daily = [raw.step(order)[1] for order in orders + [0, 0]]
            decisions = [wrapped.step(order) for order in orders]
            self.assertEqual(len(decisions), EPISODE_DAYS - LEAD_TIME)
            self.assertEqual([step[1] for step in decisions[:-1]], daily[:-3])
            self.assertEqual(decisions[-1][1], sum(daily[-3:]))
            self.assertEqual(decisions[-1][2:4], (True, False))
            self.assertEqual(decisions[-1][1], -162 + 9 * last_order)
            self.assertTrue(all(step[4] == {} for step in decisions))

    def test_gae_does_not_bootstrap_between_episodes(self):
        rewards = torch.tensor([[2., 3.], [7., 9.]])
        values = torch.tensor([[0.5, 1.], [2., 5.]])
        targets = GAE(lam=1., reward_scale=1.).estimate(SimpleNamespace(rewards=rewards, values=values))
        torch.testing.assert_close(targets.returns, torch.tensor([[5., 3.], [16., 9.]]))
        torch.testing.assert_close(targets.advantages, targets.returns - values)

    def test_rollout_records_duplicate_scenarios_and_sampled_log_probabilities(self):
        path = scenario()
        encoder = ObservationEncoder([3])
        model = ActorCritic(encoder.size, hidden_size=8)
        envs = [DecisionEnv(InventoryEnv([path])) for _ in range(2)]
        generator = torch.Generator().manual_seed(9)
        batch = collect_rollouts(envs, [path.key, path.key], model, encoder, generator)
        self.assertEqual(batch.scenario_ids, (path.key, path.key))
        self.assertEqual(batch.actions.shape, (2, 12))
        self.assertEqual(batch.rewards.shape, (2, 12))
        policy, _ = model.distribution(batch.observations)
        torch.testing.assert_close(policy.log_prob(batch.actions), batch.log_probs)
        self.assertTrue(torch.all((batch.actions >= 0) & (batch.actions <= MAX_ORDER)))

        model_before = model.actor.weight.detach().clone()
        critic_before = model.critic.weight.detach().clone()
        targets = AdvantageTargets(advantages=torch.arange(24.).reshape(2, 12), returns=None)
        PPO(model, epochs=1, minibatch_size=16).update(batch, targets, generator)
        self.assertFalse(torch.equal(model.actor.weight, model_before))
        torch.testing.assert_close(model.critic.weight, critic_before)

        updater = PPO(model, epochs=1)
        targets = AdvantageTargets(advantages=targets.advantages, returns=batch.values + 1)
        updater.update(batch, targets, generator)
        critic_before = model.critic.weight.detach().clone()
        updater.value_weight = 0.0
        updater.update(batch, targets, generator)
        torch.testing.assert_close(model.critic.weight, critic_before)
