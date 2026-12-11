"""Risk-gated, model-dominant RG-MD-ICDT with a conventional TOPSIS fallback."""
from __future__ import annotations

from collections import deque
import os
import sys
from typing import Sequence

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "maritime_sim_V6")
if SIM not in sys.path:
    sys.path.insert(0, SIM)

from behavior_policies import TOPSISPolicy
from handover_env import NUM_ACTIONS
from reward_function import ServiceType

from consequence_dataset import candidate_histories_from_states
from consequence_schema import OBS_DIM
from mdict_dataset import MDICTNormalization, candidate_features_from_states
from model_mdict import model_from_checkpoint


class RGMDICTPolicy:
    """Let the learned actor propose every action; guard only absolute disasters.

    TOPSIS is evaluated only after a guard trigger.  It is never an actor
    input, teacher label, score reference, agreement gate, or routine veto.
    """

    def __init__(
        self, checkpoints: Sequence[str], device: str = "cuda",
        value_weight: float = 0.0, hard_weight: float = 0.0,
        outage_weight: float = 0.0, uncertainty_beta: float = 1.0,
        catastrophic_risk_threshold: float = 0.80,
        emergency_risk_threshold: float = 0.995,
        ood_z_threshold: float = 8.0, ood_uncertainty_threshold: float = 3.0,
        risk_confirmation: int = 2, risk_window: int = 3,
        allow_untrained_actor: bool = False,
    ) -> None:
        self.device = torch.device(device)
        self.value_weight = float(value_weight)
        self.hard_weight = float(hard_weight)
        self.outage_weight = float(outage_weight)
        self.uncertainty_beta = float(uncertainty_beta)
        self.catastrophic_risk_threshold = float(catastrophic_risk_threshold)
        self.emergency_risk_threshold = float(emergency_risk_threshold)
        self.ood_z_threshold = float(ood_z_threshold)
        self.ood_uncertainty_threshold = float(ood_uncertainty_threshold)
        self.risk_confirmation = int(risk_confirmation)
        self.risk_window = int(risk_window)
        if not 1 <= self.risk_confirmation <= self.risk_window:
            raise ValueError("risk_confirmation must be within the risk window")

        self.models = []
        self.configs = []
        self.stats: MDICTNormalization | None = None
        self.actor_return_scale = 1.0
        self.validation_target_return = 0.0
        self.validation_target_returns: dict[str, float] = {}
        for path in checkpoints:
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
            if not checkpoint.get("actor_trained", False) and not allow_untrained_actor:
                raise ValueError(
                    "Critic-only checkpoint cannot be deployed; complete actor training first",
                )
            model, config = model_from_checkpoint(checkpoint, self.device)
            model.eval()
            current_stats = MDICTNormalization.from_json(checkpoint["normalization"])
            if self.stats is None:
                self.stats = current_stats
                self.actor_return_scale = max(
                    float(checkpoint.get("actor_return_scale", 1.0)), 1e-6,
                )
                self.validation_target_return = float(
                    checkpoint.get("validation_target_return", 0.0),
                )
                self.validation_target_returns = {
                    str(key): float(value) for key, value in
                    checkpoint.get("validation_target_returns", {}).items()
                }
            else:
                for key in (
                    "state_mean", "state_std", "outcome_mean", "outcome_std",
                    "candidate_mean", "candidate_std", "candidate_history_mean",
                    "candidate_history_std",
                ):
                    if not np.allclose(
                        getattr(self.stats, key), getattr(current_stats, key), rtol=1e-5, atol=1e-7,
                    ):
                        raise ValueError(f"Ensemble checkpoints use different {key}")
            self.models.append(model)
            self.configs.append(config)
        if not self.models or self.stats is None:
            raise ValueError("At least one MD-ICDT checkpoint is required")
        lengths = {config["context_len"] for config in self.configs}
        if len(lengths) != 1:
            raise ValueError("Ensemble checkpoints use different context lengths")
        self.context_len = lengths.pop()
        self.reset_counters()

    def reset_counters(self) -> None:
        self.action_count = 0
        self.proposal_count = 0
        self.model_execution_count = 0
        self.fallback_count = 0
        self.risk_fallback_count = 0
        self.ood_fallback_count = 0
        self.invalid_fallback_count = 0
        self.selected_risks: list[float] = []
        self.selected_uncertainties: list[float] = []
        self.selected_value_lcbs: list[float] = []
        # diagnosis instrumentation: last decision (proposal/reason/action) — read-only, no run perturbation
        self.last_decision: dict | None = None

    def reset(self, spec, initial_observation, initial_info) -> None:
        del initial_observation
        self.reset_counters()
        self.states: list[np.ndarray] = []
        self.actions: list[int] = []
        self.rewards: list[float] = []
        self.recent_risk = deque(maxlen=self.risk_window)
        self.desired_return = self.validation_target_returns.get("__global__", self.validation_target_return)
        intent = spec.intent if spec.intent is not None else initial_info.get("current_intent")
        from contract_policies import ContractTOPSISPolicy
        self.fallback = ContractTOPSISPolicy(
            ServiceType(spec.service_type), intent_vector=intent, qos_source="observed",
        )
        self.fallback.reset()

    def _inputs(self, env) -> tuple[torch.Tensor, ...]:
        assert self.stats is not None
        raw_states = np.zeros((self.context_len, OBS_DIM), dtype=np.float32)
        raw_actions = np.full(self.context_len, NUM_ACTIONS, dtype=np.int64)
        raw_rewards = np.zeros((self.context_len, 1), dtype=np.float32)
        mask = np.zeros(self.context_len, dtype=bool)
        take = min(len(self.states), self.context_len)
        raw_states[-take:] = np.asarray(self.states[-take:], dtype=np.float32)
        aligned_actions = ([NUM_ACTIONS] + self.actions)[-take:]
        aligned_rewards = ([0.0] + self.rewards)[-take:]
        raw_actions[-take:] = np.asarray(aligned_actions, dtype=np.int64)
        raw_rewards[-take:, 0] = np.asarray(aligned_rewards, dtype=np.float32)
        mask[-take:] = True
        states = (raw_states - self.stats.state_mean) / self.stats.state_std
        rewards = (raw_rewards - self.stats.reward_mean) / self.stats.reward_std
        states[~mask] = 0.0
        rewards[~mask] = 0.0
        candidate = candidate_features_from_states(raw_states[-1])
        candidate = (candidate - self.stats.candidate_mean) / self.stats.candidate_std
        history = candidate_histories_from_states(raw_states)
        history = (
            (history - self.stats.candidate_history_mean) / self.stats.candidate_history_std
        )
        history[:, ~mask] = 0.0
        intent = np.asarray(env.current_intent, dtype=np.float32)
        tensors = (
            torch.tensor(states[None], device=self.device, dtype=torch.float32),
            torch.tensor(raw_actions[None], device=self.device, dtype=torch.long),
            torch.tensor(rewards[None], device=self.device, dtype=torch.float32),
            torch.tensor(mask[None], device=self.device, dtype=torch.bool),
            torch.tensor(intent[None], device=self.device, dtype=torch.float32),
            torch.tensor(candidate[None], device=self.device, dtype=torch.float32),
            torch.tensor(history[None], device=self.device, dtype=torch.float32),
            torch.tensor(
                [[self.desired_return / self.actor_return_scale]],
                device=self.device, dtype=torch.float32,
            ),
        )
        return tensors

    @staticmethod
    def _legal_mask(observation, env) -> np.ndarray:
        observed = np.asarray(observation["observed_qos"], dtype=np.float32)
        visible = observed[:, -1] >= env.config.availability_threshold
        measured = np.asarray(
            observation.get("measurement_mask", np.ones(NUM_ACTIONS)), dtype=np.float32,
        ) >= 0.5
        legal = visible & measured
        current = int(env.current_action)
        if 0 <= current < NUM_ACTIONS:
            legal[current] = True
            if env.is_in_handover or env.dwell_steps < env.config.min_dwell_steps:
                legal[:] = False
                legal[current] = True
        return legal

    def _fallback_action(self, observation, env, legal: np.ndarray) -> int:
        action = int(self.fallback.act(observation, env)[0])
        if legal[action]:
            return action
        current = int(env.current_action)
        if 0 <= current < NUM_ACTIONS and legal[current]:
            return current
        candidates = np.flatnonzero(legal)
        return int(candidates[0]) if len(candidates) else action

    @torch.no_grad()
    def act(self, observation, env) -> int:
        self.action_count += 1
        self.states.append(env.get_flat_observation().copy())
        inputs = self._inputs(env)
        self.proposal_count += 1
        members = [model(*inputs) for model in self.models]
        actor = torch.stack([row["actor_logits"][0] for row in members])
        return_q = torch.stack([row["return_quantiles"][0, :, -1] for row in members])
        hard = torch.stack([
            torch.sigmoid(row["hard_any_logit"][0, :, -1]) for row in members
        ])
        outage = torch.stack([
            torch.sigmoid(row["outage_logit"][0, :, -1]) for row in members
        ])
        actor_mean = actor.mean(dim=0)
        value_lcb = return_q[..., 0].mean(dim=0)
        epistemic = (
            return_q[..., 1].std(dim=0) if len(members) > 1
            else torch.zeros_like(value_lcb)
        )
        value_lcb = value_lcb - self.uncertainty_beta * epistemic
        hard_risk = hard.mean(dim=0) + self.uncertainty_beta * (
            hard.std(dim=0) if len(members) > 1 else torch.zeros_like(value_lcb)
        )
        outage_risk = outage.mean(dim=0) + self.uncertainty_beta * (
            outage.std(dim=0) if len(members) > 1 else torch.zeros_like(value_lcb)
        )
        predictive_width = (return_q[..., 2] - return_q[..., 0]).mean(dim=0).abs()
        uncertainty = torch.maximum(epistemic, predictive_width)
        finite = torch.stack((
            actor_mean, value_lcb, hard_risk, outage_risk, uncertainty,
        )).isfinite().all()
        legal_np = self._legal_mask(observation, env)
        legal = torch.tensor(legal_np, device=self.device, dtype=torch.bool)
        reason: str | None = None
        if not bool(finite):
            reason = "invalid"
            proposal = int(env.current_action) if 0 <= env.current_action < NUM_ACTIONS else 0
        elif not torch.any(legal):
            reason = "invalid"
            proposal = int(torch.argmax(actor_mean))
        else:
            score = (
                actor_mean + self.value_weight * value_lcb
                - self.hard_weight * hard_risk - self.outage_weight * outage_risk
            )
            score[~legal] = -torch.inf
            proposal = int(torch.argmax(score))
            selected_risk = float(torch.maximum(hard_risk[proposal], outage_risk[proposal]))
            selected_uncertainty = float(uncertainty[proposal])
            selected_value = float(value_lcb[proposal])
            self.selected_risks.append(selected_risk)
            self.selected_uncertainties.append(selected_uncertainty)
            self.selected_value_lcbs.append(selected_value)
            high_risk = selected_risk >= self.catastrophic_risk_threshold
            self.recent_risk.append(high_risk)
            confirmed_risk = sum(self.recent_risk) >= self.risk_confirmation
            emergency = selected_risk >= self.emergency_risk_threshold
            candidate_z = inputs[5][0, proposal]
            support_z = float(candidate_z.abs().max())
            severe_ood = (
                support_z >= self.ood_z_threshold
                and selected_uncertainty >= self.ood_uncertainty_threshold
            )
            if emergency or confirmed_risk:
                reason = "risk"
            elif severe_ood:
                reason = "ood"

        if reason is not None:
            self.fallback_count += 1
            if reason == "risk":
                self.risk_fallback_count += 1
            elif reason == "ood":
                self.ood_fallback_count += 1
            else:
                self.invalid_fallback_count += 1
            final = self._fallback_action(observation, env, legal_np)
        else:
            self.model_execution_count += 1
            final = proposal
        # diagnosis instrumentation: record the decision and per-action
        # predictions; read-only and does not perturb the run.
        def _floats(t):
            try:
                return [round(float(x), 6) for x in t.cpu().tolist()]
            except Exception:
                return None

        self.last_decision = {
            "proposal": int(proposal),
            "reason": reason,
            "action": int(final),
            "selected_risk": self.selected_risks[-1] if self.selected_risks else None,
            "selected_uncertainty": self.selected_uncertainties[-1] if self.selected_uncertainties else None,
            "actor_scores": _floats(actor_mean),
            "predicted_return_lcb": _floats(value_lcb),
            "predicted_hard_risk": _floats(hard_risk),
            "predicted_outage_risk": _floats(outage_risk),
        }
        return final

    def observe(self, reward, info) -> None:
        self.actions.append(int(info["requested_action"]))
        self.rewards.append(float(reward))
        self.desired_return -= float(reward)

    def diagnostics(self) -> dict[str, float]:
        n = max(self.action_count, 1)
        ownership = self.model_execution_count / n
        return {
            # Kept for compatibility; semantically this is learned ownership,
            # not the old selective-takeover rate.
            "model_takeover_rate": ownership,
            "model_proposal_rate": self.proposal_count / n,
            "learned_ownership_rate": ownership,
            "guardian_fallback_rate": self.fallback_count / n,
            "visible_guard_fallback_rate": self.invalid_fallback_count / n,
            "uncertainty_fallback_rate": self.ood_fallback_count / n,
            "risk_fallback_rate": self.risk_fallback_count / n,
            "margin_fallback_rate": 0.0,
            "mean_selected_value_margin": (
                float(np.mean(self.selected_value_lcbs)) if self.selected_value_lcbs else 0.0
            ),
            "mean_selected_hard_risk": (
                float(np.mean(self.selected_risks)) if self.selected_risks else 0.0
            ),
            "mean_epistemic_uncertainty": (
                float(np.mean(self.selected_uncertainties)) if self.selected_uncertainties else 0.0
            ),
        }
