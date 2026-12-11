"""Regression tests for the RG-MD-ICDT implementation."""
from __future__ import annotations

import os
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from loss_mdict import absolute_consequence_loss
from mdict_dataset import (
    CANDIDATE_FEATURE_DIM, MDICTConsequenceDataset, MDICTNormalization,
    candidate_features_from_states, load_arrays,
)
from model_mdict import MDICTModel
from policy_mdict import RGMDICTPolicy

from handover_env import HandoverEnvConfig, MaritimeHandoverEnv


ROOT = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH = os.path.join(
    ROOT, "experiments_v3", "temporal_intervention_v6_20260813",
    "train_120env_2880anchors.npz",
)


class MDICTStage1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.arrays = load_arrays(TRAIN_PATH)
        small = {
            key: value[:32] if getattr(value, "ndim", 0) and len(value) == len(cls.arrays["states"])
            else value
            for key, value in cls.arrays.items()
        }
        cls.stats = MDICTNormalization.fit(small)
        cls.dataset = MDICTConsequenceDataset(small, cls.stats)

    def test_rule_action_is_not_exposed(self) -> None:
        self.assertNotIn("fallback_actions", self.arrays)
        features = candidate_features_from_states(self.arrays["states"][:2, -1])
        self.assertEqual(features.shape, (2, 5, CANDIDATE_FEATURE_DIM))

    def test_candidate_permutation_equivariance(self) -> None:
        sample = self.dataset[0]
        model = MDICTModel(
            context_len=sample["states"].shape[0], n_horizons=sample["outcomes"].shape[1],
            hidden_dim=48, num_layers=1, num_heads=6, dropout=0.0,
        ).eval()
        args = [
            sample["states"][None], sample["past_actions"][None],
            sample["past_rewards"][None], sample["attention_mask"][None],
            sample["intent"][None], sample["candidate_features"][None],
            sample["candidate_history"][None],
        ]
        permutation = torch.tensor([2, 0, 4, 1, 3])
        permuted = list(args)
        permuted[5] = args[5][:, permutation]
        permuted[6] = args[6][:, permutation]
        with torch.no_grad():
            original = model(*args)
            changed = model(*permuted)
        for key in original:
            torch.testing.assert_close(changed[key], original[key][:, permutation])

    def test_action_ids_cannot_break_equivariance(self) -> None:
        sample = self.dataset[0]
        model = MDICTModel(
            context_len=sample["states"].shape[0], n_horizons=sample["outcomes"].shape[1],
            hidden_dim=48, num_layers=1, num_heads=6, dropout=0.0,
        ).eval()
        common = [
            sample["states"][None], sample["past_actions"][None],
            sample["past_rewards"][None], sample["attention_mask"][None],
            sample["intent"][None], sample["candidate_features"][None],
            sample["candidate_history"][None],
        ]
        changed = list(common)
        changed[1] = torch.remainder(common[1] + 2, 6)
        with torch.no_grad():
            first = model(*common)
            second = model(*changed)
        for key in first:
            torch.testing.assert_close(first[key], second[key])

    def test_absolute_loss_backpropagates_without_actor_teacher(self) -> None:
        samples = [self.dataset[index] for index in range(2)]
        batch = {key: torch.stack([row[key] for row in samples]) for key in samples[0]}
        model = MDICTModel(
            context_len=batch["states"].shape[1], n_horizons=batch["outcomes"].shape[2],
            hidden_dim=48, num_layers=1, num_heads=6, dropout=0.0,
        )
        prediction = model(
            batch["states"], batch["past_actions"], batch["past_rewards"],
            batch["attention_mask"], batch["intent"], batch["candidate_features"],
            batch["candidate_history"],
        )
        loss, parts = absolute_consequence_loss(
            prediction, batch["outcomes"], batch["legal_mask"],
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertNotIn("actor", parts)
        loss.backward()
        self.assertIsNotNone(model.absolute_head.weight.grad)
        self.assertIsNone(model.actor_head.weight.grad)

    def test_actor_dataset_has_executable_behavior_supervision(self) -> None:
        from generate_v2_data import V2DataGenerator
        from mdict_dataset import MDICTActorDataset

        data_root = os.path.join(
            ROOT, "experiments_v22", "paper_maritime_adverse_v24", "data", "train",
        )
        episodes = V2DataGenerator.load_episodes_from_dir(data_root)
        episodes = [
            episode for episode in episodes
            if not any("oracle" in str(row.behavior_policy).lower() for row in episode)
        ]
        dataset = MDICTActorDataset(episodes[:1], self.stats, context_len=60)
        first = [dataset[index] for index in range(min(100, len(dataset)))]
        legal_rate = np.mean([float(row["target_legal"]) for row in first])
        self.assertGreater(legal_rate, 0.25)

    def _policy_with_fixed_risk(self, risk_logit: float):
        sample = self.dataset[0]
        model = MDICTModel(
            context_len=sample["states"].shape[0], n_horizons=sample["outcomes"].shape[1],
            hidden_dim=48, num_layers=1, num_heads=6, dropout=0.0,
        )
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            for horizon in range(model.n_horizons):
                model.absolute_head.bias[horizon * 12 + 5] = risk_logit
        policy = object.__new__(RGMDICTPolicy)
        policy.device = torch.device("cpu")
        policy.value_weight = 0.25
        policy.hard_weight = 2.0
        policy.outage_weight = 2.0
        policy.uncertainty_beta = 1.0
        policy.catastrophic_risk_threshold = 0.90
        policy.emergency_risk_threshold = 0.995
        policy.ood_z_threshold = 8.0
        policy.ood_uncertainty_threshold = 3.0
        policy.risk_confirmation = 2
        policy.risk_window = 3
        policy.models = [model.eval()]
        policy.configs = [model.config()]
        policy.stats = self.stats
        policy.context_len = model.context_len
        policy.actor_return_scale = 1.0
        policy.validation_target_return = 0.0
        policy.validation_target_returns = {}
        policy.reset_counters()
        return policy

    def test_model_owns_first_step_without_warmup(self) -> None:
        policy = self._policy_with_fixed_risk(0.0)
        env = MaritimeHandoverEnv(HandoverEnvConfig(
            episode_duration_s=8.0, env_seed=713, traj_seed=917,
        ))
        observation, info = env.reset()
        spec = SimpleNamespace(service_type="video_streaming", intent=None)
        policy.reset(spec, observation, info)
        self.assertEqual(policy.fallback.name, "TOPSIS")
        policy.act(observation, env)
        self.assertEqual(policy.proposal_count, 1)
        self.assertEqual(policy.model_execution_count, 1)
        self.assertEqual(policy.fallback_count, 0)
        self.assertEqual(policy.fallback._total_acts, 0)

    def test_topsis_is_called_only_after_confirmed_risk(self) -> None:
        policy = self._policy_with_fixed_risk(3.0)
        env = MaritimeHandoverEnv(HandoverEnvConfig(
            episode_duration_s=8.0, env_seed=719, traj_seed=929,
        ))
        observation, info = env.reset()
        spec = SimpleNamespace(service_type="video_streaming", intent=None)
        policy.reset(spec, observation, info)
        policy.act(observation, env)
        self.assertEqual(policy.model_execution_count, 1)
        self.assertEqual(policy.fallback._total_acts, 0)
        policy.act(observation, env)
        self.assertEqual(policy.fallback_count, 1)
        self.assertEqual(policy.risk_fallback_count, 1)
        self.assertEqual(policy.fallback._total_acts, 1)


if __name__ == "__main__":
    unittest.main()
