"""ICAM v6 deployment policy: finite learned interventions over Hysteresis."""
from __future__ import annotations

import os
import sys
from typing import List

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "maritime_sim_V6")
if SIM not in sys.path:
    sys.path.insert(0, SIM)
from behavior_policies import HysteresisPolicy
from handover_env import NUM_ACTIONS
from reward_function import ServiceType
from consequence_dataset import (ConsequenceNormalization,
                                 candidate_features_from_states,
                                 candidate_histories_from_states)
from consequence_schema import OBS_DIM
from model_consequence import model_from_checkpoint


class ConsequenceAwarePolicy:
    """Allow one learned action, then hand control back for a fixed cooldown.

    This matches the training branch: candidate action at the anchor followed by
    the frozen Hysteresis policy.  The model never sees generator state, true
    QoS, event labels, or future information.
    """

    def __init__(self, checkpoints: List[str], device="cuda",
                 min_return_lcb=-0.50, min_safe_probability=0.75,
                 max_harm_probability=0.90, uncertainty_beta=1.0,
                 uncertainty_threshold=float("inf"), cooldown_steps=15,
                 min_recent_reward=0.75, recent_reward_steps=15,
                 pure_model=False, **_ignored):
        self.device = torch.device(device)
        self.min_return_lcb = float(min_return_lcb)
        self.min_safe_probability = float(min_safe_probability)
        self.max_harm_probability = float(max_harm_probability)
        self.uncertainty_beta = float(uncertainty_beta)
        self.uncertainty_threshold = float(uncertainty_threshold)
        self.cooldown_steps = int(cooldown_steps)
        self.min_recent_reward = float(min_recent_reward)
        self.recent_reward_steps = int(recent_reward_steps)
        self.pure_model = bool(pure_model)
        if self.cooldown_steps < 1:
            raise ValueError("v6 intervention cooldown must be positive")
        if self.recent_reward_steps < 1:
            raise ValueError("recent reward guard window must be positive")
        self.models, self.model_configs, self.stats = [], [], None
        for path in checkpoints:
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
            model, config = model_from_checkpoint(checkpoint, self.device)
            model.eval(); self.models.append(model); self.model_configs.append(config)
            current = ConsequenceNormalization.from_json(checkpoint["normalization"])
            if self.stats is None:
                self.stats = current
            else:
                for key in ("state_mean", "state_std", "outcome_mean", "outcome_std",
                            "candidate_mean", "candidate_std", "candidate_history_mean",
                            "candidate_history_std"):
                    if not np.allclose(getattr(self.stats, key), getattr(current, key),
                                       rtol=1e-5, atol=1e-7):
                        raise ValueError(f"Ensemble checkpoints use different {key}")
        if not self.models:
            raise ValueError("At least one ICAM v6 checkpoint is required")
        lengths = {config["context_len"] for config in self.model_configs}
        if len(lengths) != 1:
            raise ValueError("Ensemble checkpoints use different context lengths")
        self.context_len = lengths.pop()
        self.reset_counters()

    def reset_counters(self):
        self.action_count = self.fallback_count = self.takeover_count = 0
        self.margin_fallback_count = self.risk_fallback_count = 0
        self.uncertainty_fallback_count = self.cooldown_fallback_count = 0
        self.value_margins, self.uncertainties, self.selected_risks = [], [], []
        self.selected_safe_probabilities = []
        self.takeover_steps = []

    def reset(self, spec, initial_observation, initial_info):
        self.reset_counters(); self.cooldown_remaining = 0
        self.states, self.actions, self.rewards = [], [], []
        service = ServiceType(spec.service_type)
        intent = spec.intent if spec.intent is not None else initial_info.get("current_intent")
        self.fallback = HysteresisPolicy(
            service, hysteresis_threshold=0.1, intent_vector=intent, qos_source="observed",
        )
        self.fallback.reset()

    def _inputs(self, env, fallback_action):
        raw_states = np.zeros((self.context_len, OBS_DIM), np.float32)
        raw_actions = np.full(self.context_len, NUM_ACTIONS, np.int64)
        raw_rewards = np.zeros((self.context_len, 1), np.float32)
        mask = np.zeros(self.context_len, bool)
        take = min(len(self.states), self.context_len)
        raw_states[-take:] = np.asarray(self.states[-take:], np.float32)
        aligned_actions = ([NUM_ACTIONS] + self.actions)[-take:]
        aligned_rewards = ([0.0] + self.rewards)[-take:]
        raw_actions[-take:] = np.asarray(aligned_actions, np.int64)
        raw_rewards[-take:, 0] = np.asarray(aligned_rewards, np.float32)
        mask[-take:] = True
        state = (raw_states - self.stats.state_mean) / self.stats.state_std
        reward = (raw_rewards - self.stats.reward_mean) / self.stats.reward_std
        state[~mask] = 0.0; reward[~mask] = 0.0
        intent = np.asarray(env.current_intent, np.float32)
        candidate = candidate_features_from_states(raw_states[-1], intent)
        candidate = (candidate - self.stats.candidate_mean) / self.stats.candidate_std
        history = candidate_histories_from_states(raw_states)
        history = ((history - self.stats.candidate_history_mean)
                   / self.stats.candidate_history_std)
        history[:, ~mask] = 0.0
        return [
            torch.tensor(state[None], device=self.device, dtype=torch.float32),
            torch.tensor(raw_actions[None], device=self.device, dtype=torch.long),
            torch.tensor(reward[None], device=self.device, dtype=torch.float32),
            torch.tensor(mask[None], device=self.device, dtype=torch.bool),
            torch.tensor(intent[None], device=self.device, dtype=torch.float32),
            torch.tensor(candidate[None], device=self.device, dtype=torch.float32),
            torch.tensor(history[None], device=self.device, dtype=torch.float32),
            torch.tensor([fallback_action], device=self.device, dtype=torch.long),
        ]

    @torch.no_grad()
    def act(self, observation, env):
        self.action_count += 1
        self.states.append(env.get_flat_observation().copy())
        fallback_action = int(self.fallback.act(observation, env)[0])
        # The training support begins only after a complete 120 s history.
        # Never query the model on an out-of-support padded prefix.
        if len(self.states) < self.context_len:
            self.fallback_count += 1; self.margin_fallback_count += 1
            return fallback_action
        # Validation-calibrated support guard.  Learned interventions target
        # subtle rule errors while recent realized QoS is still healthy; after
        # any severe recent reward, frozen Hysteresis owns the recovery.
        if (len(self.rewards) < self.recent_reward_steps or
                min(self.rewards[-self.recent_reward_steps:]) < self.min_recent_reward):
            self.fallback_count += 1; self.margin_fallback_count += 1
            return fallback_action
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1; self.fallback_count += 1
            self.cooldown_fallback_count += 1
            return fallback_action
        if env.is_in_handover or env.dwell_steps < env.config.min_dwell_steps:
            self.fallback_count += 1; self.margin_fallback_count += 1
            return fallback_action

        members = [model(*self._inputs(env, fallback_action)) for model in self.models]
        delta = torch.stack([row["delta_return_quantiles"][0, :, -1, 1]
                             for row in members])
        harm = torch.stack([torch.sigmoid(row["harm_logit"][0, :, -1])
                            for row in members])
        safe_probability = torch.stack([
            torch.sigmoid(row["safe_improvement_logit"][0, :, -1]) for row in members
        ])
        delta = delta * float(self.stats.outcome_std[-1, 0])
        median_delta = delta.mean(0)
        uncertainty = delta.std(0) if len(members) > 1 else torch.zeros_like(median_delta)
        delta_lcb = median_delta - self.uncertainty_beta * uncertainty
        harm_mean = harm.mean(0); harm_std = harm.std(0) if len(members) > 1 else torch.zeros_like(harm_mean)
        safe_mean = safe_probability.mean(0)
        safe_std = (safe_probability.std(0) if len(members) > 1 else
                    torch.zeros_like(safe_mean))
        conservative_harm = harm_mean + self.uncertainty_beta * harm_std
        conservative_safe = safe_mean - self.uncertainty_beta * safe_std

        observed = np.asarray(observation["observed_qos"], np.float32)
        visible = observed[:, -1] >= env.config.availability_threshold
        measured = np.asarray(observation.get("measurement_mask", np.ones(NUM_ACTIONS)),
                              np.float32) >= 0.5
        legal = torch.tensor(visible & measured, device=self.device)
        if 0 <= env.current_action < NUM_ACTIONS:
            legal[env.current_action] = True
        allowed = (legal & (delta_lcb > self.min_return_lcb)
                   & (conservative_safe >= self.min_safe_probability)
                   & (conservative_harm <= self.max_harm_probability)
                   & (uncertainty <= self.uncertainty_threshold))
        allowed[fallback_action] = False
        scores = conservative_safe + 0.05 * torch.clamp(delta_lcb, -2.0, 2.0)
        scores[~allowed] = -torch.inf
        if self.pure_model:
            scores = median_delta.clone(); scores[~legal] = -torch.inf
            scores[fallback_action] = -torch.inf
        if not torch.any(torch.isfinite(scores)):
            self.fallback_count += 1
            if not torch.any(legal & (delta_lcb > self.min_return_lcb)):
                self.margin_fallback_count += 1
            elif not torch.any(legal & (conservative_safe >= self.min_safe_probability)
                               & (conservative_harm <= self.max_harm_probability)):
                self.risk_fallback_count += 1
            else:
                self.uncertainty_fallback_count += 1
            return fallback_action
        best = int(torch.argmax(scores))
        self.takeover_count += 1; self.cooldown_remaining = self.cooldown_steps
        self.takeover_steps.append(self.action_count - 1)
        self.value_margins.append(float(delta_lcb[best]))
        self.selected_risks.append(float(conservative_harm[best]))
        self.selected_safe_probabilities.append(float(conservative_safe[best]))
        self.uncertainties.append(float(uncertainty[best]))
        return best

    def observe(self, reward, info):
        self.actions.append(int(info["requested_action"])); self.rewards.append(float(reward))
        if hasattr(self.fallback, "observe"):
            self.fallback.observe(reward, info)

    def diagnostics(self):
        n = max(self.action_count, 1)
        return {
            "model_takeover_rate": self.takeover_count / n,
            "consensus_fallback_rate": self.cooldown_fallback_count / n,
            "visible_guard_fallback_rate": 0.0,
            "uncertainty_fallback_rate": self.uncertainty_fallback_count / n,
            "risk_fallback_rate": self.risk_fallback_count / n,
            "margin_fallback_rate": self.margin_fallback_count / n,
            "mean_selected_value_margin": float(np.mean(self.value_margins)) if self.value_margins else 0.0,
            "mean_selected_hard_risk": float(np.mean(self.selected_risks)) if self.selected_risks else 0.0,
            "mean_epistemic_uncertainty": float(np.mean(self.uncertainties)) if self.uncertainties else 0.0,
            "mean_selected_safe_probability": (float(np.mean(self.selected_safe_probabilities))
                                                if self.selected_safe_probabilities else 0.0),
        }
