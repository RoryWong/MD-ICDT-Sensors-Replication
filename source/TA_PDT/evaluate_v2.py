#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified closed-loop evaluator for all policies and learned models."""

from __future__ import annotations

import csv
import json
import math
import os
import random
import sys
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, fields
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_BASE_DIR)
_SIM_DIR = os.path.join(_ROOT, "maritime_sim_V6")
if _SIM_DIR in sys.path:
    sys.path.remove(_SIM_DIR)
sys.path.insert(0, _SIM_DIR)

from generate_v2_data import (
    INTENT_DIM, OBS_DIM, SERVICE_TO_TASK_ID, service_to_intent,
)
from handover_env import (
    ACTION_TO_NETWORK, NETWORK_LABELS, NETWORK_TO_ACTION,
    HandoverEnvConfig, MaritimeHandoverEnv,
)
from reward_function import INTENT_SCALES, RewardCalculator, ServiceType
from v2_dataset import NormalizationStats

_ORACLE_BOUNDS_CACHE: Dict[Tuple[Any, ...], Tuple[float, float]] = {}


@dataclass(frozen=True)
class EpisodeSpec:
    episode_id: int
    env_seed: int
    traj_seed: int
    service_type: str
    traj_type: str = "A"
    scenario: str = "in_distribution"
    initial_network: Optional[str] = None
    intent: Optional[Tuple[float, ...]] = None
    intent_schedule: Optional[Tuple[Tuple[int, Tuple[float, ...]], ...]] = None


@dataclass
class EpisodeMetrics:
    policy: str
    episode_id: int
    seed: int
    env_seed: int
    traj_seed: int
    service_type: str
    traj_type: str
    scenario: str
    intent_0: float
    intent_1: float
    intent_2: float
    intent_3: float
    intent_4: float
    intent_5: float
    intent_6: float
    intent_7: float
    intent_8: float
    intent_9: float
    intent_10: float
    n_steps: int
    duration_s: float
    total_return: float
    discounted_return: float
    oracle_return: float
    worst_return: float
    regret: float
    normalized_score: float
    qos_satisfaction_rate: float
    hard_violation_rate: float
    outage_rate: float
    availability_violation_rate: float
    mean_throughput_mbps: float
    p05_throughput_mbps: float
    mean_latency_ms: float
    p95_latency_ms: float
    mean_packet_loss_rate: float
    p95_packet_loss_rate: float
    mean_snr_db: float
    mean_relative_network_cost: float
    total_handover_cost: float
    total_outage_cost: float
    requested_switches: int
    blocked_switches: int
    completed_handovers: int
    failed_handovers: int
    execution_mismatch_rate: float
    switch_rate_per_hour: float
    mean_dwell_time_s: float
    inference_time_mean_ms: float
    inference_time_p95_ms: float
    max_consecutive_outage_steps: int = 0
    max_consecutive_hard_violation_steps: int = 0
    physical_outage_rate: float = 0.
    service_failure_rate: float = 0.
    handover_active_rate: float = 0.
    handover_service_failure_rate: float = 0.
    max_service_failure_s: float = 0.
    max_physical_outage_s: float = 0.
    unrecovered_intent_shifts: int = 0
    expense_credits: float = 0.
    allowed_budget_credits: float = 0.
    budget_overspend_credits: float = 0.
    budget_rate_exceedance: float = 0.
    interruption_tolerance_exceedance: float = 0.
    tolerance_below_resolution_rate: float = 0.
    business_segments_json: str = "[]"
    intent_shift_count: int = 0
    intent_recovery_time_s: float = 0.0
    post_shift_violation_auc: float = 0.0
    safety_fallback_rate: float = 0.0
    model_proposal_rate: float = 0.0
    learned_ownership_rate: float = 0.0
    guardian_fallback_rate: float = 0.0
    model_takeover_rate: float = 0.0
    consensus_fallback_rate: float = 0.0
    visible_guard_fallback_rate: float = 0.0
    uncertainty_fallback_rate: float = 0.0
    risk_fallback_rate: float = 0.0
    margin_fallback_rate: float = 0.0
    mean_selected_value_margin: float = 0.0
    mean_selected_hard_risk: float = 0.0
    mean_epistemic_uncertainty: float = 0.0


class ClosedLoopPolicy(Protocol):
    def reset(self, spec: EpisodeSpec, initial_observation: Dict[str, np.ndarray], initial_info: Dict[str, Any]) -> None: ...
    def act(self, observation: Dict[str, np.ndarray], env: MaritimeHandoverEnv) -> int: ...
    def observe(self, reward: float, info: Dict[str, Any]) -> None: ...


def _intent_for_spec(spec: EpisodeSpec) -> np.ndarray:
    values = spec.intent if spec.intent is not None else service_to_intent(spec.service_type)
    return RewardCalculator.validate_intent(values)


class BehaviorPolicyWrapper:
    def __init__(self, policy: Any) -> None:
        self.policy = policy

    def reset(self, spec: EpisodeSpec, initial_observation: Dict[str, np.ndarray], initial_info: Dict[str, Any]) -> None:
        del spec, initial_observation, initial_info
        self.policy.reset()

    def act(self, observation: Dict[str, np.ndarray], env: MaritimeHandoverEnv) -> int:
        result = self.policy.act(observation, env)
        return int(result[0] if isinstance(result, tuple) else result)

    def observe(self, reward: float, info: Dict[str, Any]) -> None:
        del reward, info


class StayPolicy:
    def reset(self, spec: EpisodeSpec, initial_observation: Dict[str, np.ndarray], initial_info: Dict[str, Any]) -> None:
        del spec, initial_observation, initial_info

    def act(self, observation: Dict[str, np.ndarray], env: MaritimeHandoverEnv) -> int:
        del observation
        return env.current_action

    def observe(self, reward: float, info: Dict[str, Any]) -> None:
        del reward, info


class DPOraclePolicy:
    """Non-causal-to-deploy upper bound with full future channel knowledge."""

    def __init__(
        self, base_config: HandoverEnvConfig, spec: EpisodeSpec,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.config = _config_for_spec(base_config, spec, overrides)
        self.action_tables: List[Dict[Tuple[int, int, int, int], int]] = []
        self.step_index = 0

    def set_solution(self, action_tables: List[Dict[Tuple[int, int, int, int], int]]) -> None:
        self.action_tables = action_tables

    def reset(self, spec: EpisodeSpec, initial_observation: Dict[str, np.ndarray], initial_info: Dict[str, Any]) -> None:
        del spec, initial_observation, initial_info
        if not self.action_tables:
            _, _, self.action_tables = exact_oracle_solution(self.config, include_policy=True)
        self.step_index = 0

    def act(self, observation: Dict[str, np.ndarray], env: MaritimeHandoverEnv) -> int:
        del observation
        current = env.current_action
        dwell = min(env.dwell_steps, self.config.min_dwell_steps)
        remaining = int(env._handover_remaining_steps)
        target = NETWORK_TO_ACTION.get(env._handover_target, -1)
        state = (current, dwell, remaining, target if remaining > 0 else -1)
        return int(self.action_tables[self.step_index][state])

    def observe(self, reward: float, info: Dict[str, Any]) -> None:
        del reward, info
        self.step_index += 1


class MLPPolicyWrapper:
    def __init__(self, model: Any, stats: NormalizationStats) -> None:
        self.model = model
        self.stats = stats
        self.intent = np.zeros(INTENT_DIM, dtype=np.float32)

    def reset(self, spec: EpisodeSpec, initial_observation: Dict[str, np.ndarray], initial_info: Dict[str, Any]) -> None:
        del initial_observation, initial_info
        self.intent = _intent_for_spec(spec)

    def act(self, observation: Dict[str, np.ndarray], env: MaritimeHandoverEnv) -> int:
        del observation
        self.intent = env.current_intent.astype(np.float32)
        state = self.stats.normalize_states(env.get_flat_observation())
        features = np.concatenate([state, self.intent])[None, :]
        return int(self.model.predict(features)[0])

    def observe(self, reward: float, info: Dict[str, Any]) -> None:
        del reward, info


class LSTMPolicyWrapper:
    def __init__(self, model: Any, stats: NormalizationStats, context_len: int = 20) -> None:
        if context_len < 2:
            raise ValueError("LSTM baseline must use context_len >= 2")
        self.model = model
        self.stats = stats
        self.context_len = context_len
        self.intent = np.zeros(INTENT_DIM, dtype=np.float32)
        self.history: List[np.ndarray] = []

    def reset(self, spec: EpisodeSpec, initial_observation: Dict[str, np.ndarray], initial_info: Dict[str, Any]) -> None:
        del initial_observation, initial_info
        self.intent = _intent_for_spec(spec)
        self.history = []

    def act(self, observation: Dict[str, np.ndarray], env: MaritimeHandoverEnv) -> int:
        del observation
        self.intent = env.current_intent.astype(np.float32)
        state = self.stats.normalize_states(env.get_flat_observation())
        self.history.append(np.concatenate([state, self.intent]))
        sequence = np.asarray(self.history[-self.context_len:], dtype=np.float32)[None, :, :]
        return int(self.model.predict(sequence)[0])

    def observe(self, reward: float, info: Dict[str, Any]) -> None:
        del reward, info


class CQLPolicyWrapper:
    def __init__(self, agent: Any, stats: NormalizationStats) -> None:
        self.agent = agent
        self.stats = stats
        self.intent = np.zeros(INTENT_DIM, dtype=np.float32)

    def reset(self, spec: EpisodeSpec, initial_observation: Dict[str, np.ndarray], initial_info: Dict[str, Any]) -> None:
        del initial_observation, initial_info
        self.intent = _intent_for_spec(spec)

    def act(self, observation: Dict[str, np.ndarray], env: MaritimeHandoverEnv) -> int:
        del observation
        self.intent = env.current_intent.astype(np.float32)
        state = self.stats.normalize_states(env.get_flat_observation())
        return int(self.agent.select_action(state, self.intent))

    def observe(self, reward: float, info: Dict[str, Any]) -> None:
        del reward, info


class OnlineRLPolicyWrapper:
    """Greedy evaluation adapter for the project's DQN/PPO agents."""

    def __init__(self, agent: Any, stats: NormalizationStats, algorithm: str) -> None:
        if algorithm.lower() not in {"dqn", "ppo"}:
            raise ValueError("algorithm must be dqn or ppo")
        self.agent = agent
        self.stats = stats
        self.algorithm = algorithm.lower()
        self.service_type = "video_streaming"

    def reset(self, spec: EpisodeSpec, initial_observation: Dict[str, np.ndarray], initial_info: Dict[str, Any]) -> None:
        del initial_observation, initial_info
        self.service_type = spec.service_type

    def act(self, observation: Dict[str, np.ndarray], env: MaritimeHandoverEnv) -> int:
        del observation
        state = self.stats.normalize_states(env.get_flat_observation()).astype(np.float32)
        return int(self.agent.select_action(state, self.service_type, evaluate=True))

    def observe(self, reward: float, info: Dict[str, Any]) -> None:
        del reward, info


class DTPolicyWrapper:
    """Closed-loop DT history using only requested actions and realized rewards."""

    def __init__(
        self, model: Any, stats: NormalizationStats, validation_target_return: float,
        device: str = "cpu", max_history: Optional[int] = None,
    ) -> None:
        self.model = model.to(device)
        self.stats = stats
        self.validation_target_return = float(validation_target_return)
        self.device = device
        self.max_history = int(max_history) if max_history is not None else None
        self.intent = np.zeros(INTENT_DIM, dtype=np.float32)
        self.task_id = 0
        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.rtgs: List[float] = []
        self.timesteps: List[int] = []
        self.desired_return = self.validation_target_return
        self.pending_action: Optional[int] = None

    def reset(self, spec: EpisodeSpec, initial_observation: Dict[str, np.ndarray], initial_info: Dict[str, Any]) -> None:
        del initial_observation, initial_info
        self.intent = _intent_for_spec(spec)
        self.task_id = SERVICE_TO_TASK_ID[spec.service_type]
        self.states, self.actions, self.rtgs, self.timesteps = [], [], [], []
        self.desired_return = self.validation_target_return
        self.pending_action = None

    def act(self, observation: Dict[str, np.ndarray], env: MaritimeHandoverEnv) -> int:
        del observation
        self.intent = env.current_intent.astype(np.float32)
        state = self.stats.normalize_states(env.get_flat_observation())
        self.states.append(state)
        self.rtgs.append(float(self.stats.normalize_rtg(self.desired_return)))
        self.timesteps.append(len(self.timesteps))
        # Current action is unknown; past entries are the model's requested actions.
        action_tokens = self.actions + [-1]
        history = self.max_history or len(self.states)
        action = self.model.predict_action(
            np.asarray(self.states[-history:], dtype=np.float32),
            np.asarray(action_tokens[-history:], dtype=np.int64),
            np.asarray(self.rtgs[-history:], dtype=np.float32),
            intent=self.intent,
            task_id=self.task_id,
            timesteps=np.asarray(self.timesteps[-history:], dtype=np.int64),
            device=self.device,
        )
        self.pending_action = int(action)
        return int(action)

    def observe(self, reward: float, info: Dict[str, Any]) -> None:
        del info
        if self.pending_action is None:
            raise RuntimeError("DT observe called before act")
        self.actions.append(self.pending_action)
        # Gamma=1 RTG recursion, based on realized reward only. No future RTG or Oracle action.
        self.desired_return -= float(reward)
        self.pending_action = None


class SafetyShieldPolicy:
    """Use a learned proposal unless fresh measurements predict a hard failure.

    The shield sees exactly the same delayed/noisy observation as deployable
    rule baselines.  It never reads ``true_qos`` and is intentionally simple so
    the paper can attribute temporal adaptation to the learned proposal rather
    than to a hidden expert controller.
    """

    def __init__(self, proposal: ClosedLoopPolicy, fallback: Any,
                 max_fresh_age_steps: int = 4) -> None:
        self.proposal = proposal
        self.fallback = fallback
        self.max_fresh_age_steps = int(max_fresh_age_steps)
        self.last_used_fallback = False
        self.fallback_count = 0
        self.action_count = 0

    def reset(self, spec, initial_observation, initial_info) -> None:
        self.proposal.reset(spec, initial_observation, initial_info)
        self.fallback.reset(spec, initial_observation, initial_info)
        self.last_used_fallback = False
        self.fallback_count = self.action_count = 0

    def act(self, observation, env) -> int:
        proposal_action = int(self.proposal.act(observation, env))
        fallback_action = int(self.fallback.act(observation, env))
        qos = env.observed_qos
        network = ACTION_TO_NETWORK[proposal_action]
        fallback_network = ACTION_TO_NETWORK[fallback_action]
        age = int(env._measurement_age_steps.get(network, 999))
        valid = bool(env._measurement_valid.get(network, False))
        calculator = RewardCalculator(env.config.service_type, env.current_intent)
        breakdown = calculator.calculate_reward_breakdown(qos.get(network, {}), network)
        fallback_breakdown = calculator.calculate_reward_breakdown(
            qos.get(fallback_network, {}), fallback_network,
        )
        proposal_is_admissible = bool(
            valid
            and age <= self.max_fresh_age_steps
            and not breakdown["hard_violation"]
            and not breakdown["availability_violation"]
            and breakdown["total"] >= fallback_breakdown["total"] - 0.05
        )
        use_fallback = proposal_action != fallback_action and not proposal_is_admissible
        action = fallback_action if use_fallback else proposal_action
        # The DT history must contain the hybrid's actual requested action,
        # not a rejected proposal.
        if hasattr(self.proposal, "pending_action"):
            self.proposal.pending_action = int(action)
        self.last_used_fallback = use_fallback
        self.action_count += 1
        self.fallback_count += int(use_fallback)
        return action

    def observe(self, reward: float, info: Dict[str, Any]) -> None:
        self.proposal.observe(reward, info)
        self.fallback.observe(reward, info)


def _config_for_spec(
    base_config: HandoverEnvConfig, spec: EpisodeSpec,
    overrides: Optional[Dict[str, Any]] = None,
) -> HandoverEnvConfig:
    config = deepcopy(base_config)
    config.service_type = ServiceType(spec.service_type)
    config.intent_vector = _intent_for_spec(spec).astype(float).tolist()
    if spec.intent_schedule is not None:
        config.intent_schedule = [
            (int(step), [float(value) for value in values])
            for step, values in spec.intent_schedule
        ]
    config.env_seed = int(spec.env_seed)
    config.traj_seed = int(spec.traj_seed)
    config.traj_type = spec.traj_type
    config.initial_network = spec.initial_network
    for key, value in (overrides or {}).items():
        if not hasattr(config, key):
            raise ValueError(f"Unknown environment override: {key}")
        setattr(config, key, value)
    if "lambda_handover" in (overrides or {}) and config.intent_vector is not None:
        scale = float(config.lambda_handover) / INTENT_SCALES["handover_cost"]
        config.intent_vector[5] = float(np.clip(scale, 0.0, 1.0))
    config.__post_init__()
    return config


def _degraded_qos(qos: Dict[str, float], config: HandoverEnvConfig) -> Dict[str, float]:
    values = dict(qos)
    if config.handover_outage:
        values["throughput_mbps"] = values.get("throughput_mbps", 0.0) * config.handover_outage_tput_factor
        values["latency_ms"] = values.get("latency_ms", 0.0) * config.handover_outage_lat_factor
        values["packet_loss_rate"] = min(
            1.0, values.get("packet_loss_rate", 0.0) + config.handover_outage_plr_add,
        )
    return values


def _oracle_transition(
    state: Tuple[int, int, int, int], action: int,
    qos: Dict[str, Dict[str, float]], config: HandoverEnvConfig,
    calculator: RewardCalculator,
) -> Tuple[Tuple[int, int, int, int], float]:
    """Pure transition matching MaritimeHandoverEnv for deterministic DP."""
    current, dwell, remaining, target = state
    current_name = ACTION_TO_NETWORK[current]
    requested_name = ACTION_TO_NETWORK[action]
    cap = max(config.min_dwell_steps, 0)
    handover_triggered = False
    active = remaining > 0
    reward_network = current_name

    if remaining > 0:
        reward_network = ACTION_TO_NETWORK[target]
        realized = _degraded_qos(qos[reward_network], config)
        next_remaining = remaining - 1
        if next_remaining <= 0:
            next_state = (target, 0, 0, -1)
        else:
            next_state = (current, min(dwell + 1, cap), next_remaining, target)
    elif action == current:
        realized = dict(qos[current_name])
        next_state = (current, min(dwell + 1, cap), 0, -1)
    elif dwell < config.min_dwell_steps:
        realized = dict(qos[current_name])
        next_state = (current, min(dwell + 1, cap), 0, -1)
    elif qos[requested_name].get("availability", 0.0) < config.availability_threshold:
        realized = dict(qos[current_name])
        next_state = (current, min(dwell + 1, cap), 0, -1)
    else:
        handover_triggered = True
        delay = int(config.handover_delay_steps[current_name][requested_name])
        reward_network = requested_name
        if delay <= 1:
            realized = dict(qos[requested_name])
            next_state = (action, 0, 0, -1)
        else:
            active = True
            realized = _degraded_qos(qos[requested_name], config)
            next_state = (current, min(dwell + 1, cap), delay - 1, action)

    reward = calculator.calculate_reward(realized, reward_network)
    reward -= config.lambda_handover if handover_triggered else 0.0
    reward -= config.lambda_outage if active else 0.0
    return next_state, float(np.clip(reward, -1.0, 1.0))


def _oracle_transition_fast(
    state: Tuple[int, int, int, int], action: int,
    qos: Dict[str, Dict[str, float]], config: HandoverEnvConfig,
    normal_rewards: Sequence[float], outage_rewards: Sequence[float],
    handover_cost: Optional[float] = None,
) -> Tuple[Tuple[int, int, int, int], float]:
    """DP transition using per-time/per-network precomputed reward values."""
    current, dwell, remaining, target = state
    cap = max(config.min_dwell_steps, 0)
    active_handover_cost = (
        float(config.lambda_handover) if handover_cost is None else float(handover_cost)
    )
    if remaining > 0:
        next_remaining = remaining - 1
        next_state = (
            (target, 0, 0, -1) if next_remaining <= 0
            else (current, min(dwell + 1, cap), next_remaining, target)
        )
        return next_state, float(outage_rewards[target])
    current_name = ACTION_TO_NETWORK[current]
    requested_name = ACTION_TO_NETWORK[action]
    if action == current or dwell < config.min_dwell_steps:
        return (current, min(dwell + 1, cap), 0, -1), float(normal_rewards[current])
    if qos[requested_name].get("availability", 0.0) < config.availability_threshold:
        return (current, min(dwell + 1, cap), 0, -1), float(normal_rewards[current])
    delay = int(config.handover_delay_steps[current_name][requested_name])
    if delay <= 1:
        return (action, 0, 0, -1), float(np.clip(
            normal_rewards[action] - active_handover_cost, -1.0, 1.0,
        ))
    return (current, min(dwell + 1, cap), delay - 1, action), float(np.clip(
        outage_rewards[action] - active_handover_cost, -1.0, 1.0,
    ))


def true_qos_trajectory(config: HandoverEnvConfig) -> Tuple[List[Dict[str, Dict[str, float]]], str]:
    """Replay the exogenous simulator once; actions do not affect true channels."""
    python_rng_state = random.getstate()
    numpy_rng_state = np.random.get_state()
    try:
        replay = MaritimeHandoverEnv(deepcopy(config))
        replay.reset()
        initial_network = replay.current_network
        trajectory: List[Dict[str, Dict[str, float]]] = []
        while True:
            trajectory.append(deepcopy(replay.true_qos))
            _, _, terminated, truncated, _ = replay.step(replay.current_action)
            if terminated or truncated:
                break
    finally:
        # Exact-Oracle diagnostics must not perturb a live policy rollout.
        random.setstate(python_rng_state)
        np.random.set_state(numpy_rng_state)
    return trajectory, initial_network


def exact_oracle_solution(
    config: HandoverEnvConfig, include_policy: bool = False,
) -> Tuple[float, float, List[Dict[Tuple[int, int, int, int], int]]]:
    """Return deterministic finite-horizon bounds and optional optimal actions."""
    if config.handover_failure_prob != 0.0:
        raise ValueError("Exact deterministic Oracle requires handover_failure_prob=0")
    trajectory, initial_network = true_qos_trajectory(config)
    min_dwell = max(config.min_dwell_steps, 0)
    states: List[Tuple[int, int, int, int]] = []
    for current in range(len(NETWORK_LABELS)):
        for dwell in range(min_dwell + 1):
            states.append((current, dwell, 0, -1))
            for target in range(len(NETWORK_LABELS)):
                if target == current:
                    continue
                max_remaining = max(
                    0,
                    int(config.handover_delay_steps[ACTION_TO_NETWORK[current]][ACTION_TO_NETWORK[target]]) - 1,
                )
                for remaining in range(1, max_remaining + 1):
                    states.append((current, dwell, remaining, target))
    upper = {state: 0.0 for state in states}
    lower = {state: 0.0 for state in states}
    reverse_tables: List[Dict[Tuple[int, int, int, int], int]] = []
    for step in reversed(range(len(trajectory))):
        qos = trajectory[step]
        active_intent = config.intent_vector
        for start_step, scheduled in (config.intent_schedule or []):
            if int(start_step) <= step:
                active_intent = scheduled
            else:
                break
        calculator = RewardCalculator(config.service_type, active_intent)
        handover_cost = float(
            calculator.intent_vector[5] * INTENT_SCALES["handover_cost"]
        )
        normal_rewards = [
            calculator.calculate_reward(qos[ACTION_TO_NETWORK[action]], ACTION_TO_NETWORK[action])
            for action in range(len(NETWORK_LABELS))
        ]
        outage_rewards = [
            float(np.clip(
                calculator.calculate_reward(
                    _degraded_qos(qos[ACTION_TO_NETWORK[action]], config),
                    ACTION_TO_NETWORK[action],
                ) - config.lambda_outage,
                -1.0, 1.0,
            ))
            for action in range(len(NETWORK_LABELS))
        ]
        next_upper: Dict[Tuple[int, int, int, int], float] = {}
        next_lower: Dict[Tuple[int, int, int, int], float] = {}
        actions_at_step: Dict[Tuple[int, int, int, int], int] = {}
        for state in states:
            values_upper, values_lower = [], []
            for action in range(len(NETWORK_LABELS)):
                next_state, reward = _oracle_transition_fast(
                    state, action, qos, config, normal_rewards, outage_rewards,
                    handover_cost=handover_cost,
                )
                values_upper.append(reward + upper[next_state])
                values_lower.append(reward + lower[next_state])
            next_upper[state] = max(values_upper)
            next_lower[state] = min(values_lower)
            if include_policy:
                actions_at_step[state] = int(np.argmax(values_upper))
        upper, lower = next_upper, next_lower
        if include_policy:
            reverse_tables.append(actions_at_step)
    initial = (NETWORK_TO_ACTION[initial_network], 0, 0, -1)
    tables = list(reversed(reverse_tables)) if include_policy else []
    return float(upper[initial]), float(lower[initial]), tables


def exact_oracle_bounds(config: HandoverEnvConfig) -> Tuple[float, float]:
    """Return deterministic finite-horizon max/min returns for normalization."""
    upper, lower, _ = exact_oracle_solution(config, include_policy=False)
    return upper, lower


def _mean_dwell(serving_networks: Sequence[str], step_s: float) -> float:
    if not serving_networks:
        return 0.0
    lengths: List[int] = []
    current = serving_networks[0]
    count = 1
    for network in serving_networks[1:]:
        if network == current:
            count += 1
        else:
            lengths.append(count)
            current, count = network, 1
    lengths.append(count)  # include final segment
    return float(np.mean(lengths) * step_s)


def _max_true_run(values: Sequence[bool]) -> int:
    longest = current = 0
    for value in values:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return int(longest)


def evaluate_episode(
    policy_name: str,
    policy: ClosedLoopPolicy,
    spec: EpisodeSpec,
    base_config: HandoverEnvConfig,
    seed: int,
    gamma: float = 0.99,
    env_overrides: Optional[Dict[str, Any]] = None,
    oracle_bounds: Optional[Tuple[float, float]] = None,
) -> EpisodeMetrics:
    config = _config_for_spec(base_config, spec, env_overrides)
    # Compute/cache the exogenous replay before constructing the live rollout.
    # Legacy channel components use process-level RNGs which reset() seeds, so
    # doing this afterward would perturb a live environment between reset/step.
    if oracle_bounds is None:
        oracle_bounds = exact_oracle_bounds(config)
    oracle_return, worst_return = oracle_bounds
    env = MaritimeHandoverEnv(config)
    observation, initial_info = env.reset()
    policy.reset(spec, observation, initial_info)

    rewards: List[float] = []
    realized: List[Dict[str, float]] = []
    breakdowns: List[Dict[str, Any]] = []
    inference_ms: List[float] = []
    serving: List[str] = []
    requested_switches = blocked = completed = failed = mismatch = 0
    intent_shift_indices: List[int] = []
    active_intents = []
    while True:
        active_intents.append(env.current_intent.copy())
        started = time.perf_counter()
        action = int(policy.act(observation, env))
        inference_ms.append((time.perf_counter() - started) * 1000.0)
        if action not in ACTION_TO_NETWORK:
            raise ValueError(f"{policy_name} produced invalid action {action}")
        observation, reward, terminated, truncated, info = env.step(action)
        policy.observe(float(reward), info)
        rewards.append(float(reward))
        realized.append(dict(info["realized_qos"]))
        breakdowns.append(dict(info["reward_breakdown"]))
        serving.append(info.get("current_network_after") or "")
        requested_switches += int(info.get("switch_requested", False))
        blocked += int(info.get("switch_blocked", False))
        completed += int(info.get("switch_event", False))
        failed += int(info.get("handover_failed", False))
        mismatch += int(info.get("requested_action") != info.get("executed_action"))
        if info.get("intent_changed_for_next_step", False) and not (terminated or truncated):
            intent_shift_indices.append(len(rewards))
        if terminated or truncated:
            break

    reward_array = np.asarray(rewards, dtype=np.float64)
    throughput = np.asarray([q.get("throughput_mbps", 0.0) for q in realized])
    latency = np.asarray([q.get("latency_ms", 0.0) for q in realized])
    loss = np.asarray([q.get("packet_loss_rate", 1.0) for q in realized])
    snr = np.asarray([q.get("snr_db", -20.0) for q in realized])
    total_return = float(reward_array.sum())
    denominator = oracle_return - worst_return
    normalized = 100.0 * (total_return - worst_return) / denominator if abs(denominator) > 1e-12 else float("nan")
    duration_s = len(rewards) * config.step_s

    def rate(key: str) -> float:
        return float(np.mean([bool(row.get(key, False)) for row in breakdowns]))

    hard_flags = [bool(row.get("hard_violation", False)) for row in breakdowns]
    outage_flags = [bool(row.get("physical_outage", False)) for row in breakdowns]
    recovery_steps, post_shift_auc = [], 0.0
    unrecovered = 0
    for shift in intent_shift_indices:
        recovery = None
        for offset, row in enumerate(breakdowns[shift:]):
            post_shift_auc += float(not row.get("qos_satisfied", False))
            if row.get("qos_satisfied", False):
                recovery = offset
                break
        if recovery is None:
            unrecovered += 1
        else:
            recovery_steps.append(recovery)
    # Any guarded learned policy may expose these generic counters.  This keeps
    # ownership accounting independent of the historical SafetyShield class.
    fallback_rate = (
        float(policy.fallback_count / max(policy.action_count, 1))
        if hasattr(policy, "fallback_count") and hasattr(policy, "action_count") else 0.0
    )
    policy_diagnostics = policy.diagnostics() if hasattr(policy, "diagnostics") else {}

    segment_starts = [0] + [i for i in range(1,len(active_intents)) if not np.allclose(active_intents[i],active_intents[i-1])]
    segments = []
    for start,end in zip(segment_starts,segment_starts[1:]+[len(rewards)]):
        part=breakdowns[start:end]
        expense=sum(r['expense_credits'] for r in part);allowance=sum(r['allowed_budget_credits'] for r in part)
        segments.append({'start_step':start,'end_step_exclusive':end,'duration_s':(end-start)*config.step_s,
            **{f'intent_{j}':float(v) for j,v in enumerate(active_intents[start])},
            'qos_satisfaction_rate':float(np.mean([r['qos_satisfied'] for r in part])),
            'hard_violation_rate':float(np.mean([r['hard_violation'] for r in part])),
            'expense_credits':expense,'allowed_budget_credits':allowance,'budget_overspend_credits':max(0.,expense-allowance),
            'interruption_tolerance_exceedance':float(np.mean([r['interruption_tolerance_exceeded'] for r in part])),
            'max_service_failure_s':_max_true_run([not r['qos_satisfied'] for r in part])*config.step_s})

    return EpisodeMetrics(
        policy=policy_name, episode_id=spec.episode_id, seed=int(seed),
        business_segments_json=json.dumps(segments),
        env_seed=spec.env_seed, traj_seed=spec.traj_seed,
        service_type=spec.service_type, traj_type=spec.traj_type, scenario=spec.scenario,
        **{f"intent_{index}": float(value) for index, value in enumerate(_intent_for_spec(spec))},
        n_steps=len(rewards), duration_s=float(duration_s), total_return=total_return,
        discounted_return=float(np.sum(reward_array * np.power(gamma, np.arange(len(rewards))))),
        oracle_return=oracle_return, worst_return=worst_return,
        regret=float(oracle_return - total_return), normalized_score=float(normalized),
        qos_satisfaction_rate=rate("qos_satisfied"), hard_violation_rate=rate("hard_violation"),
        outage_rate=float(np.mean([row.get("physical_outage", False) for row in breakdowns])),
        availability_violation_rate=rate("availability_violation"),
        mean_throughput_mbps=float(throughput.mean()), p05_throughput_mbps=float(np.percentile(throughput, 5)),
        mean_latency_ms=float(latency.mean()), p95_latency_ms=float(np.percentile(latency, 95)),
        mean_packet_loss_rate=float(loss.mean()), p95_packet_loss_rate=float(np.percentile(loss, 95)),
        mean_snr_db=float(snr.mean()),
        mean_relative_network_cost=float(np.mean([row.get("relative_network_cost", 0.0) for row in breakdowns])),
        total_handover_cost=float(sum(row.get("handover_cost", 0.0) for row in breakdowns)),
        total_outage_cost=float(sum(row.get("outage_cost", 0.0) for row in breakdowns)),
        requested_switches=requested_switches, blocked_switches=blocked,
        completed_handovers=completed, failed_handovers=failed,
        execution_mismatch_rate=float(mismatch / max(len(rewards), 1)),
        switch_rate_per_hour=float(completed / max(duration_s / 3600.0, 1e-12)),
        mean_dwell_time_s=_mean_dwell(serving, config.step_s),
        inference_time_mean_ms=float(np.mean(inference_ms)),
        inference_time_p95_ms=float(np.percentile(inference_ms, 95)),
        expense_credits=sum(r['expense_credits'] for r in breakdowns),
        allowed_budget_credits=sum(r['allowed_budget_credits'] for r in breakdowns),
        budget_overspend_credits=max(0.,sum(r['expense_credits']-r['allowed_budget_credits'] for r in breakdowns)),
        budget_rate_exceedance=rate('budget_rate_exceeded'),
        interruption_tolerance_exceedance=rate('interruption_tolerance_exceeded'),
        tolerance_below_resolution_rate=rate('tolerance_below_resolution'),
        physical_outage_rate=rate("physical_outage"),
        service_failure_rate=1.-rate("qos_satisfied"),
        handover_active_rate=rate("handover_active"),
        handover_service_failure_rate=rate("handover_service_failure"),
        max_service_failure_s=_max_true_run([not r["qos_satisfied"] for r in breakdowns])*config.step_s,
        max_physical_outage_s=_max_true_run(outage_flags)*config.step_s,
        unrecovered_intent_shifts=unrecovered,
        max_consecutive_outage_steps=_max_true_run(outage_flags),
        max_consecutive_hard_violation_steps=_max_true_run(hard_flags),
        intent_shift_count=len(intent_shift_indices),
        intent_recovery_time_s=(
            float(np.mean(recovery_steps) * config.step_s) if recovery_steps else (float("nan") if intent_shift_indices else 0.0)
        ),
        post_shift_violation_auc=float(post_shift_auc),
        safety_fallback_rate=fallback_rate,
        **{key: float(policy_diagnostics.get(key, 0.0)) for key in (
            "model_proposal_rate", "learned_ownership_rate", "guardian_fallback_rate",
            "model_takeover_rate", "consensus_fallback_rate", "visible_guard_fallback_rate",
            "uncertainty_fallback_rate", "risk_fallback_rate",
            "margin_fallback_rate", "mean_selected_value_margin",
            "mean_selected_hard_risk", "mean_epistemic_uncertainty",
        )},
    )


def aggregate_metrics(rows: Sequence[Any]) -> Dict[str, Dict[str, float]]:
    records = [dict(row) if isinstance(row, dict) else asdict(row) for row in rows]
    identifier_fields = {"episode_id", "seed", "env_seed", "traj_seed"} | {
        f"intent_{index}" for index in range(INTENT_DIM)
    }
    numeric = {
        key for key, value in (records[0].items() if records else [])
        if isinstance(value, (int, float)) and key not in identifier_fields
    }
    output: Dict[str, Dict[str, float]] = {}
    for name in sorted({row["policy"] for row in records}):
        subset = [row for row in records if row["policy"] == name]
        summary: Dict[str, float] = {"n_episodes": float(len(subset))}
        for key in sorted(numeric):
            values = np.asarray([row[key] for row in subset], dtype=np.float64)
            finite = values[np.isfinite(values)]
            summary[f"{key}_mean"] = float(finite.mean()) if len(finite) else float("nan")
            summary[f"{key}_std"] = float(finite.std(ddof=1)) if len(finite) > 1 else 0.0
        output[name] = summary
    return output


def export_results(
    rows: Sequence[Any], output_dir: str,
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    dictionaries = [dict(row) if isinstance(row, dict) else asdict(row) for row in rows]
    per_episode_csv = os.path.join(output_dir, "per_episode.csv")
    if dictionaries:
        with open(per_episode_csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(dictionaries[0]))
            writer.writeheader()
            writer.writerows(dictionaries)
    aggregate = aggregate_metrics(rows)
    with open(os.path.join(output_dir, "aggregate.json"), "w", encoding="utf-8") as handle:
        json.dump(aggregate, handle, ensure_ascii=False, indent=2)
    parquet_status = "not_available"
    try:
        import pandas as pd
        pd.DataFrame(dictionaries).to_parquet(os.path.join(output_dir, "per_episode.parquet"), index=False)
        parquet_status = "written"
    except (ImportError, ValueError, ModuleNotFoundError):
        pass
    manifest = {
        "per_episode_csv": os.path.abspath(per_episode_csv),
        "parquet_status": parquet_status,
        "n_rows": len(rows),
        "policies": sorted({row["policy"] for row in dictionaries}),
    }
    with open(os.path.join(output_dir, "evaluation_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return {"rows": dictionaries, "aggregate": aggregate, "manifest": manifest}


def evaluate_suite(
    policy_factories: Dict[str, Callable[[EpisodeSpec], ClosedLoopPolicy]],
    specs: Sequence[EpisodeSpec],
    base_config: HandoverEnvConfig,
    output_dir: str,
    seed: int = 0,
    gamma: float = 0.99,
    env_overrides_by_scenario: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    rows: List[EpisodeMetrics] = []
    solution_cache: Dict[
        Tuple[Any, ...],
        Tuple[float, float, List[Dict[Tuple[int, int, int, int], int]]],
    ] = {}
    for spec in specs:
        overrides = (env_overrides_by_scenario or {}).get(spec.scenario, {})
        config = _config_for_spec(base_config, spec, overrides)
        # Environment overrides such as lambda_handover modify the realized
        # intent contract.  Policies must receive that same effective intent;
        # otherwise sensitivity tests evaluate an artificial goal mismatch.
        effective_spec = EpisodeSpec(**{
            **asdict(spec),
            "intent": tuple(float(value) for value in config.intent_vector),
        })
        key = (
            effective_spec.env_seed, effective_spec.traj_seed,
            effective_spec.service_type, effective_spec.traj_type,
            repr(config),
        )
        if key not in solution_cache:
            needs_actions = "DP-Oracle" in policy_factories
            if not needs_actions and key in _ORACLE_BOUNDS_CACHE:
                cached_upper, cached_lower = _ORACLE_BOUNDS_CACHE[key]
                solution_cache[key] = (cached_upper, cached_lower, [])
            else:
                solution_cache[key] = exact_oracle_solution(config, include_policy=needs_actions)
                _ORACLE_BOUNDS_CACHE[key] = solution_cache[key][:2]
        upper, lower, action_tables = solution_cache[key]
        for name, factory in policy_factories.items():
            policy = factory(effective_spec)
            if isinstance(policy, DPOraclePolicy):
                policy.set_solution(action_tables)
            rows.append(evaluate_episode(
                name, policy, effective_spec, base_config, seed=seed, gamma=gamma,
                env_overrides=overrides, oracle_bounds=(upper, lower),
            ))
    return export_results(rows, output_dir)
