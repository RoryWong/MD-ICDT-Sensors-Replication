"""Regression checks for current experiment identity and branching integrity."""
from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np
import torch
from run_rg_experiments import METHODS, make_dqn, validate_splits
from evaluate_v2 import EpisodeSpec
from controlled_scenarios_v6 import build_controlled_config
from handover_env import MaritimeHandoverEnv
from generate_mdict_d2 import _direct_policy
from pathlib import Path


class CurrentContractTests(unittest.TestCase):
    def test_only_current_four_methods(self):
        self.assertEqual(METHODS, ("TOPSIS", "Vanilla-DQN", "Vanilla-DT", "RG-MD-ICDT"))

    def test_reject_shared_environment_even_with_different_trajectory(self):
        a = EpisodeSpec(0, 123, 456, "safety_message")
        with self.assertRaises(ValueError):
            validate_splits({"train": [a], "val": [replace(a, traj_seed=789)]})
        with self.assertRaises(ValueError):
            validate_splits({"train": [a], "val": [replace(a, env_seed=789)]})
        validate_splits({"train": [a], "val": [replace(a, env_seed=789, traj_seed=790)]})

    def test_vanilla_dqn_has_no_double_target_or_service_side_channel(self):
        agent = make_dqn("cpu")
        self.assertFalse(agent.use_double_dqn)
        self.assertFalse(agent.use_service_type)
        self.assertEqual(agent.state_dim, 58)

    def test_new_scenario_never_uses_historical_reference(self):
        with patch("controlled_scenarios_v6._reference_serving_network", side_effect=AssertionError):
            config, meta = build_controlled_config(2345678, "recovery_trap", target_network="LTE")
        self.assertEqual(meta["target_network"], "LTE")
        self.assertTrue(config.split_rng_streams)

    def test_candidate_branches_share_exogenous_physics_and_measurements(self):
        config, _ = build_controlled_config(2345680, "persistent_degradation", target_network="LTE")
        config.indexed_rng_streams = True
        env = MaritimeHandoverEnv(config)
        env.reset()
        replay = MaritimeHandoverEnv(deepcopy(config))
        replay.reset()
        for _ in range(6):
            env.step(0)
            replay.step(0)
        self.assertEqual(env.replay_fingerprint(), replay.replay_fingerprint())
        left, right = deepcopy(env), deepcopy(env)
        for _ in range(15):
            left.step(0)
            right.step(1)
            for network in left._true_qos:
                self.assertEqual(left._true_qos[network], right._true_qos[network])
            # Serving links legitimately scan faster. Compare the same-time
            # noise draws, not delayed observations with different sample ages.
            np.testing.assert_array_equal(left._noise_tape[left.step_idx], right._noise_tape[right.step_idx])
            for network in left._true_qos:
                index = list(left._true_qos).index(network)
                self.assertEqual(left._add_observation_noise(network, left._true_qos[network], True,
                    left._noise_tape[left.step_idx, index]),
                    right._add_observation_noise(network, right._true_qos[network], False,
                    right._noise_tape[right.step_idx, index]))

    def test_direct_continuation_fails_instead_of_fallback(self):
        with patch("generate_mdict_d2.RGMDICTPolicy") as cls:
            policy = _direct_policy("unused", "cpu")
            with self.assertRaisesRegex(RuntimeError, "attempted fallback"):
                policy._fallback_action(None, None, None)

    def test_batched_branches_match_serial_continuations(self):
        from generate_mdict_d2 import _Spec, _branch
        from mdict_batched_branches import all_branches
        checkpoint = Path(__file__).parent / "experiments_v7/h_mdict_v11_d2_16env_seed0_20260814/best_d2.pt"
        if not checkpoint.exists():
            self.skipTest("Historical frozen checkpoint is not available")
        config, _ = build_controlled_config(2390011, "recovery_trap", target_network="LTE")
        config.indexed_rng_streams = True
        env = MaritimeHandoverEnv(config)
        obs, info = env.reset()
        policy = _direct_policy(str(checkpoint), "cpu")
        policy.reset(_Spec(), obs, info)
        for _ in range(60):
            action = policy.act(obs, env)
            obs, reward, _, _, info = env.step(action)
            policy.observe(reward, info)
        serial = np.stack([_branch(env, policy, a, (15, 30), .99) for a in range(5)])
        batched = all_branches(env, policy, (15, 30), .99)
        np.testing.assert_allclose(serial, batched, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
