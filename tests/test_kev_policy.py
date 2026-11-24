import copy
import json
import unittest
from unittest.mock import patch
from io import BytesIO

from inventory_sim.env import InventoryEnv
from inventory_sim.kev_policy import KEV_BASE, KEV_RUN, KevPolicy, decision_request
from scripts.smoke_kev import synthetic_scenarios


class KevPolicyTest(unittest.TestCase):
    def setUp(self):
        self.env = InventoryEnv(synthetic_scenarios())
        self.obs, _ = self.env.reset(options={"scenario_id": (1, 1, 57)})

    def tearDown(self):
        self.env.close()

    def response(self, action=6):
        probabilities = {f"order_{q}": float(q == action) for q in range(41)}
        return {"model": "kev-latest", "answers": {"order": {
            "choice": f"order_{action}", "probabilities": probabilities}}}

    def test_complete_rollout_skips_forced_actions_and_keeps_terminal_costs(self):
        policy = KevPolicy()
        def reply(*args, **kwargs):
            return BytesIO(json.dumps(self.response()).encode())
        rewards, actions = [], []
        with patch("inventory_sim.kev_policy.urlopen", side_effect=reply) as request:
            for day in range(14):
                action = policy(self.obs)
                self.obs, reward, done, _, _ = self.env.step(action)
                rewards.append(reward)
                actions.append(action)
            self.assertEqual(request.call_count, 12)
        self.assertEqual(actions, [6] * 12 + [0, 0])
        self.assertTrue(done)
        self.assertEqual(sum(rewards), 0)

    def test_last_decision_changes_only_day_14_cost(self):
        returns = []
        for final_order in (0, 6):
            obs, _ = self.env.reset(options={"scenario_id": (1, 1, 57)})
            replies = [BytesIO(json.dumps(self.response(q)).encode())
                       for q in [6] * 11 + [final_order]]
            policy = KevPolicy()
            rewards = []
            with patch("inventory_sim.kev_policy.urlopen", side_effect=replies) as request:
                for _ in range(14):
                    obs, reward, _, _, _ = self.env.step(policy(obs))
                    rewards.append(reward)
                self.assertEqual(request.call_count, 12)
            returns.append(rewards)
        self.assertEqual(returns[0][:13], returns[1][:13])
        self.assertEqual((returns[0][-1], returns[1][-1]), (-54, 0))

    def test_wrong_server_checkpoint_is_rejected(self):
        for run, base, valid in ((KEV_RUN, KEV_BASE, True),
                                 ("jaredpalmer/kev-0.8b@v1.0", KEV_BASE, False),
                                 (KEV_RUN, "wrong-base", False)):
            body = {"models": [{"name": "kev-latest", "run": run, "base": base}]}
            with self.subTest(run=run, base=base), patch("inventory_sim.kev_policy.urlopen",
                    return_value=BytesIO(json.dumps(body).encode())):
                if valid:
                    self.assertEqual(KevPolicy().verify_server(), body)
                else:
                    with self.assertRaises(ValueError):
                        KevPolicy().verify_server()

    def test_state_whitelist_prevents_hidden_demand_leak(self):
        contaminated = copy.deepcopy(self.obs)
        contaminated.update(demand=[999] * 21, daily_sales=999, scenario_id=(99, 99, 99))
        self.assertEqual(decision_request(contaminated), decision_request(self.obs))

    def test_invalid_model_answers_fail_instead_of_falling_back(self):
        cases = []
        missing = self.response()
        del missing["answers"]["order"]["probabilities"]["order_40"]
        cases.append(missing)
        invalid = self.response()
        invalid["answers"]["order"]["probabilities"]["order_6"] = float("nan")
        cases.append(invalid)
        choice = self.response()
        choice["answers"]["order"]["choice"] = "order_40"
        cases.append(choice)
        truncated = self.response()
        truncated["truncated"] = True
        cases.append(truncated)
        wrong_model = self.response()
        wrong_model["model"] = "some-other-model"
        cases.append(wrong_model)
        for body in cases:
            with self.subTest(body=body), patch("inventory_sim.kev_policy.urlopen",
                    return_value=BytesIO(json.dumps(body).encode())):
                policy = KevPolicy()
                with self.assertRaises(ValueError):
                    policy(self.obs)
                self.assertFalse(policy.decisions)


if __name__ == "__main__":
    unittest.main()
