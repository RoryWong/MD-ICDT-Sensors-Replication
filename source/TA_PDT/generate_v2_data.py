#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Canonical closed-loop offline-data generator.

Every row is one explicit transition::

    pre-action observation, requested behavior action, realized reward,
    post-action observation, terminal flag

The requested action is the learning target.  The actually serving network is
stored separately because dwell constraints, handover delay, and failures can
make the two differ.  Oracle labels are diagnostics only and are never used as
training targets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_BASE_DIR)
_SIM_DIR = os.path.join(_PROJECT_ROOT, "maritime_sim_V6")
if _SIM_DIR in sys.path:
    sys.path.remove(_SIM_DIR)
sys.path.insert(0, _SIM_DIR)

from behavior_policies import create_policy_mix
from dynamic_oracle import MyopicOracle
from handover_env import (
    ACTION_TO_NETWORK,
    NETWORK_LABELS,
    NETWORK_TO_ACTION,
    HandoverEnvConfig,
    MaritimeHandoverEnv,
    NO_LINK,
)
from reward_function import (
    INTENT_DIM, INTENT_FIELDS, INTENT_SCALES, RewardCalculator, ServiceType,
)
_SCENARIO_MODULE_PATH = os.path.join(_SIM_DIR, "maritime_scenarios.py")
_SCENARIO_SPEC = importlib.util.spec_from_file_location(
    "paper_scenarios_v24", _SCENARIO_MODULE_PATH,
)
if _SCENARIO_SPEC is None or _SCENARIO_SPEC.loader is None:
    raise ImportError(f"Cannot load paper scenario registry: {_SCENARIO_MODULE_PATH}")
_SCENARIO_MODULE = importlib.util.module_from_spec(_SCENARIO_SPEC)
sys.modules["paper_scenarios_v24"] = _SCENARIO_MODULE
_SCENARIO_SPEC.loader.exec_module(_SCENARIO_MODULE)

from paper_scenarios_v24 import (
    TEST_SCENARIO_MIX, TRAIN_SCENARIO_MIX, deterministic_scenario,
    scenario_overrides, validate_scenario_mix,
)

SCHEMA_VERSION = "closed_loop_service_v3_20260930"
OBS_DIM = 59
QOS_FIELDS = (
    "snr_db", "throughput_mbps", "latency_ms",
    "packet_loss_rate", "rssi_dbm", "availability",
)
SERVICE_TO_TASK_ID = {
    "video_streaming": 0,
    "voice_call": 1,
    "sensor_data": 2,
    "file_transfer": 3,
    "safety_message": 4,
}
DEFAULT_MIX_WEIGHTS = {
    "qos_greedy": 0.25,
    "hysteresis": 0.25,
    "topsis": 0.15,
    "topsis_hysteresis": 0.15,
    "random": 0.10,
    "snr_greedy": 0.10,
}


def service_to_intent(service: ServiceType | str, lambda_handover: Optional[float] = None) -> List[float]:
    name = service.value if isinstance(service, ServiceType) else str(service)
    if name not in SERVICE_TO_TASK_ID:
        raise ValueError(f"Unknown service type: {name}")
    return RewardCalculator.build_intent_vector(
        ServiceType(name), lambda_handover=lambda_handover,
    ).astype(float).tolist()


def sample_continuous_intent(
    service: ServiceType | str,
    seed: int,
    lambda_handover: float = 0.10,
    interpolation_max: float = 0.45,
    handover_intent_range: tuple[float, float] = (0.25, 0.75),
) -> List[float]:
    """Sample one reproducible, physically valid continuous QoS contract.

    The categorical service remains an interpretable anchor for reporting, but
    the actual contract is a convex combination with another service anchor.
    Handover sensitivity varies independently because all original anchors use
    the same handover coefficient.  Convex interpolation preserves the public
    [0, 1] intent contract and avoids arbitrary, invalid threshold combinations.
    """
    if not 0.05 <= interpolation_max <= 0.5:
        raise ValueError("interpolation_max must be in [0.05, 0.5]")
    low, high = map(float, handover_intent_range)
    if not 0.0 <= low < high <= 1.0:
        raise ValueError("handover_intent_range must satisfy 0 <= low < high <= 1")
    anchor = service if isinstance(service, ServiceType) else ServiceType(str(service))
    rng = np.random.RandomState(int(seed) ^ 0x5A17)
    # Named business templates remain interpretable; no arbitrary video/sensor interpolation.
    values = np.asarray(service_to_intent(anchor, None), dtype=np.float64)
    if rng.uniform() >= .5:
        values[[0,1,2]] *= rng.uniform(.9,1.1,3)
        values[3] = 1. - values[2]*.5
        values[9] *= rng.uniform(.8,1.2)
        values[10] *= rng.uniform(.8,1.2)
    return RewardCalculator.validate_intent(np.clip(values,0,1)).astype(float).tolist()


def service_to_task_id(service: ServiceType | str) -> int:
    name = service.value if isinstance(service, ServiceType) else str(service)
    if name not in SERVICE_TO_TASK_ID:
        raise ValueError(f"Unknown service type: {name}")
    return SERVICE_TO_TASK_ID[name]


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


@dataclass
class StepRecord:
    schema_version: str = SCHEMA_VERSION
    episode_id: int = 0
    step: int = 0
    time_s: float = 0.0
    env_seed: int = 0
    traj_seed: int = 0
    traj_type: str = "A"
    scenario: str = "open_sea_variable"

    # Exact model inputs before and after the action.
    state_vector: List[float] = field(default_factory=list)
    next_state_vector: List[float] = field(default_factory=list)

    # Pre-action diagnostic state.  Policies never consume true_qos.
    true_qos: Dict[str, Dict[str, float]] = field(default_factory=dict)
    observed_qos: Dict[str, Dict[str, float]] = field(default_factory=dict)
    measurement_age: Dict[str, int] = field(default_factory=dict)
    measurement_mask: Dict[str, bool] = field(default_factory=dict)

    current_network_before: str = ""
    current_network_after: str = ""
    dwell_steps_before: int = 0
    dwell_steps_after: int = 0
    in_handover_before: bool = False
    in_handover_after: bool = False
    handover_remaining_before: int = 0
    handover_remaining_after: int = 0

    behavior_action: int = 0
    requested_action: int = 0
    executed_action: int = NO_LINK
    previous_requested_action: int = NO_LINK
    behavior_policy: str = "unknown"
    behavior_action_prob: float = 1.0

    switch_requested: bool = False
    switch_blocked: bool = False
    switch_event: bool = False
    rejection_reason: str = ""
    handover_triggered: bool = False
    handover_completed: bool = False
    handover_failed: bool = False
    handover_delay_steps: int = 0

    realized_qos: Dict[str, float] = field(default_factory=dict)
    reward_total: float = 0.0
    reward_qos: float = 0.0
    reward_handover: float = 0.0
    reward_outage: float = 0.0
    reward_network_cost: float = 0.0
    hard_violation: bool = False
    qos_satisfied: bool = False

    service_type: str = "video_streaming"
    task_id: int = 0
    intent: List[float] = field(default_factory=list)

    oracle_action: int = 0
    oracle_reward: float = 0.0
    terminated: bool = False
    truncated: bool = False

    @property
    def action(self) -> int:
        """Compatibility alias: learning target is the requested action."""
        return self.requested_action

    @property
    def done(self) -> bool:
        return bool(self.terminated or self.truncated)


class V2DataGenerator:
    """Generate behavior-policy trajectories with a stable v2.4 contract."""

    def __init__(
        self,
        step_s: float = 2.0,
        episode_duration_s: float = 1800.0,
        min_dwell_steps: int = 3,
        lambda_handover: float = 0.05,
        lambda_outage: float = 0.1,
        observation_noise: bool = True,
        measurement_delay_steps: int = 1,
        handover_outage: bool = True,
        handover_delay_multiplier: float = 1.0,
        mix_weights: Optional[Dict[str, float]] = None,
        intent_sampling: str = "fixed",
        intent_interpolation_max: float = 0.45,
        handover_intent_min: float = 0.25,
        handover_intent_max: float = 0.75,
        scenario_mix: Optional[Dict[str, float]] = None,
        dynamic_intent_probability: float = 0.35,
        oracle_episode_fraction: float = 0.15,
        seed: int = 42,
    ) -> None:
        if handover_delay_multiplier <= 0:
            raise ValueError("handover_delay_multiplier must be positive")
        delay_steps = {
            source: {
                target: (0 if source == target else max(1, int(math.ceil(value * handover_delay_multiplier))))
                for target, value in targets.items()
            }
            for source, targets in HandoverEnvConfig().handover_delay_steps.items()
        }
        self.base_config = HandoverEnvConfig(
            step_s=step_s,
            episode_duration_s=episode_duration_s,
            min_dwell_steps=min_dwell_steps,
            lambda_handover=lambda_handover,
            lambda_outage=lambda_outage,
            observation_noise=observation_noise,
            measurement_delay_steps=measurement_delay_steps,
            handover_outage=handover_outage,
            handover_delay_steps=delay_steps,
        )
        self.handover_delay_multiplier = float(handover_delay_multiplier)
        raw_weights = mix_weights or DEFAULT_MIX_WEIGHTS
        self.mix_weights = {str(k).strip().lower(): float(v) for k, v in raw_weights.items()}
        if not self.mix_weights or sum(self.mix_weights.values()) <= 0:
            raise ValueError("Behavior-policy weights must contain a positive value")
        if intent_sampling not in {"fixed", "continuous"}:
            raise ValueError("intent_sampling must be fixed or continuous")
        if not 0.05 <= intent_interpolation_max <= 0.5:
            raise ValueError("intent_interpolation_max must be in [0.05, 0.5]")
        if not 0.0 <= handover_intent_min < handover_intent_max <= 1.0:
            raise ValueError("handover intent bounds must satisfy 0 <= min < max <= 1")
        self.intent_sampling = intent_sampling
        self.intent_interpolation_max = float(intent_interpolation_max)
        self.handover_intent_range = (float(handover_intent_min), float(handover_intent_max))
        self.scenario_mix = validate_scenario_mix(scenario_mix or TRAIN_SCENARIO_MIX)
        if not 0.0 <= dynamic_intent_probability <= 1.0:
            raise ValueError("dynamic_intent_probability must be in [0, 1]")
        self.dynamic_intent_probability = float(dynamic_intent_probability)
        if not 0.0 <= oracle_episode_fraction < 0.5:
            raise ValueError("oracle_episode_fraction must be in [0, 0.5)")
        self.oracle_episode_fraction = float(oracle_episode_fraction)
        self.seed = int(seed)

    def generate_episodes(
        self,
        n_episodes: int,
        service_types: Optional[List[ServiceType]] = None,
        traj_types: Optional[List[str]] = None,
        base_seed: int = 0,
        output_dir: Optional[str] = None,
        save_format: str = "csv",
    ) -> List[List[StepRecord]]:
        if save_format != "csv":
            raise ValueError("The canonical transition archive is CSV; export Parquet downstream")
        services = service_types or list(ServiceType)
        trajectories = traj_types or (["A"] * 7 + ["B"] * 2 + ["C"])
        if not services or not trajectories:
            raise ValueError("service_types and traj_types cannot be empty")
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        episodes: List[List[StepRecord]] = []
        entries: List[Dict[str, Any]] = []
        service_occurrences: Dict[str, int] = defaultdict(int)
        for episode_id in range(int(n_episodes)):
            service_index = episode_id % len(services)
            service = services[service_index]
            if not isinstance(service, ServiceType):
                service = ServiceType(str(service))
            # Stratify A/B/C within each service. A simple episode_id modulo
            # both 5 services and 10 trajectory slots confounds service with
            # trajectory type because the periods share a divisor.
            occurrence = service_occurrences[service.value]
            trajectory_index = (occurrence + 2 * service_index) % len(trajectories)
            traj_type = str(trajectories[trajectory_index])
            service_occurrences[service.value] += 1
            env_seed = int(base_seed + episode_id * 100 + 1)
            traj_seed = int(base_seed + episode_id * 100 + 50001)
            intent_seed = int(base_seed + episode_id * 100 + 90001)
            scenario = deterministic_scenario(episode_id, self.scenario_mix, base_seed)
            if self.intent_sampling == "continuous":
                episode_intent = sample_continuous_intent(
                    service, intent_seed, self.base_config.lambda_handover,
                    self.intent_interpolation_max, self.handover_intent_range,
                )
            else:
                episode_intent = service_to_intent(service, self.base_config.lambda_handover)
            intent_schedule = None
            intent_rng = np.random.RandomState(intent_seed ^ 0xE911)
            if (
                scenario in {"open_sea_variable", "heavy_weather_partial_obs"}
                and intent_rng.random() < self.dynamic_intent_probability
            ):
                emergency_intent = sample_continuous_intent(
                    ServiceType.SAFETY_MESSAGE, intent_seed ^ 0x51AFE,
                    self.base_config.lambda_handover, self.intent_interpolation_max,
                    self.handover_intent_range,
                )
                shift_step = int(round(
                    self.base_config.num_steps * intent_rng.uniform(0.45, 0.70)
                ))
                intent_schedule = [(0, episode_intent), (shift_step, emergency_intent)]
            config = HandoverEnvConfig(
                step_s=self.base_config.step_s,
                episode_duration_s=self.base_config.episode_duration_s,
                service_type=service,
                traj_type=traj_type,
                env_seed=env_seed,
                traj_seed=traj_seed,
                min_dwell_steps=self.base_config.min_dwell_steps,
                lambda_handover=self.base_config.lambda_handover,
                lambda_outage=self.base_config.lambda_outage,
                observation_noise=self.base_config.observation_noise,
                measurement_delay_steps=self.base_config.measurement_delay_steps,
                handover_outage=self.base_config.handover_outage,
                handover_delay_steps=deepcopy(self.base_config.handover_delay_steps),
                intent_vector=episode_intent,
                intent_schedule=intent_schedule,
                split_rng_streams=self.base_config.split_rng_streams,
                indexed_rng_streams=self.base_config.indexed_rng_streams,
            )
            for key, value in scenario_overrides(scenario).items():
                setattr(config, key, value)
            config.__post_init__()
            env = MaritimeHandoverEnv(config)
            mixer = create_policy_mix(
                service, mix_weights=self.mix_weights, seed=env_seed,
                intent_vector=episode_intent, qos_source="observed",
            )
            mixer.reset()
            obs, reset_info = env.reset()
            del reset_info
            episode: List[StepRecord] = []
            oracle_action_tables = None
            oracle_period = (
                max(2, int(round(1.0 / self.oracle_episode_fraction)))
                if self.oracle_episode_fraction > 0 else None
            )
            use_oracle_episode = bool(
                oracle_period is not None
                and (episode_id + int(base_seed)) % oracle_period == 0
            )
            if use_oracle_episode:
                # Lazy import avoids a module cycle at import time.  The
                # generator is called only after evaluate_v2 has finished
                # loading in the canonical experiment runner.
                from evaluate_v2 import exact_oracle_solution
                _, _, oracle_action_tables = exact_oracle_solution(
                    config, include_policy=True,
                )

            while True:
                # Snapshot everything at decision time before mutating the env.
                pre_state = env.get_flat_observation().copy()
                if pre_state.shape != (OBS_DIM,):
                    raise RuntimeError(f"Observation schema drift: {pre_state.shape} != {(OBS_DIM,)}")
                pre_true = {n: dict(env.true_qos.get(n, {})) for n in NETWORK_LABELS}
                pre_observed = {n: dict(env.observed_qos.get(n, {})) for n in NETWORK_LABELS}
                pre_intent = env.current_intent.astype(float).tolist()
                pre_age = dict(env._measurement_age_steps)
                pre_mask = dict(env._measurement_valid)
                current_before = env.current_network or ""
                dwell_before = env.dwell_steps
                handover_before = env.is_in_handover
                remaining_before = int(env._handover_remaining_steps)
                previous_request = env.previous_requested_action

                if oracle_action_tables is not None:
                    remaining = int(env._handover_remaining_steps)
                    target = NETWORK_TO_ACTION.get(env._handover_target, -1)
                    state = (
                        env.current_action,
                        min(env.dwell_steps, config.min_dwell_steps),
                        remaining,
                        target if remaining > 0 else -1,
                    )
                    action = int(oracle_action_tables[len(episode)][state])
                    action_prob = 1.0
                    policy_info = {"mixer_policy": "DPOracleSubset"}
                else:
                    action, action_prob, policy_info = mixer.act(obs, env)
                next_obs, reward, terminated, truncated, info = env.step(int(action))
                next_state = env.get_flat_observation().copy()
                breakdown = dict(info.get("reward_breakdown", {}))

                oracle = MyopicOracle(service, intent_vector=pre_intent)
                oracle_net, oracle_reward = oracle.reward_calc.select_best_network(pre_true)
                record = StepRecord(
                    episode_id=episode_id,
                    step=len(episode),
                    time_s=float(len(episode) * config.step_s),
                    env_seed=env_seed,
                    traj_seed=traj_seed,
                    traj_type=traj_type,
                    scenario=scenario,
                    state_vector=pre_state.astype(float).tolist(),
                    next_state_vector=next_state.astype(float).tolist(),
                    true_qos=pre_true,
                    observed_qos=pre_observed,
                    measurement_age={n: int(pre_age.get(n, 999)) for n in NETWORK_LABELS},
                    measurement_mask={n: bool(pre_mask.get(n, False)) for n in NETWORK_LABELS},
                    current_network_before=current_before,
                    current_network_after=env.current_network or "",
                    dwell_steps_before=int(dwell_before),
                    dwell_steps_after=int(env.dwell_steps),
                    in_handover_before=bool(handover_before),
                    in_handover_after=bool(env.is_in_handover),
                    handover_remaining_before=remaining_before,
                    handover_remaining_after=int(env._handover_remaining_steps),
                    behavior_action=int(action),
                    requested_action=int(action),
                    executed_action=int(info.get("executed_action", NO_LINK)),
                    previous_requested_action=int(previous_request),
                    behavior_policy=str(policy_info.get("mixer_policy", "unknown")),
                    behavior_action_prob=float(action_prob),
                    switch_requested=bool(info.get("switch_requested", False)),
                    switch_blocked=bool(info.get("switch_blocked", False)),
                    switch_event=bool(info.get("switch_event", False)),
                    rejection_reason=str(info.get("rejection_reason", "")),
                    handover_triggered=bool(info.get("handover_triggered", False)),
                    handover_completed=bool(info.get("handover_completed", False)),
                    handover_failed=bool(info.get("handover_failed", False)),
                    handover_delay_steps=int(info.get("handover_delay_steps", 0)),
                    realized_qos=dict(info.get("realized_qos", {})),
                    reward_total=float(reward),
                    reward_qos=float(breakdown.get("qos_reward", 0.0)),
                    reward_handover=float(breakdown.get("handover_cost", 0.0)),
                    reward_outage=float(breakdown.get("outage_cost", 0.0)),
                    reward_network_cost=float(breakdown.get("cost_component", 0.0)),
                    hard_violation=bool(breakdown.get("hard_violation", False)),
                    qos_satisfied=bool(breakdown.get("qos_satisfied", False)),
                    service_type=service.value,
                    task_id=service_to_task_id(service),
                    intent=list(pre_intent),
                    oracle_action=int(NETWORK_TO_ACTION.get(oracle_net, 0)),
                    oracle_reward=float(oracle_reward),
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                )
                episode.append(record)
                obs = next_obs
                if terminated or truncated:
                    break

            episodes.append(episode)
            episode_file = ""
            if output_dir:
                episode_file = f"episode_{episode_id:04d}.csv"
                self._save_csv([episode], os.path.join(output_dir, episode_file))
            entries.append({
                "episode_id": episode_id,
                "service_type": service.value,
                "traj_type": traj_type,
                "scenario": scenario,
                "intent_seed": intent_seed,
                "env_seed": env_seed,
                "traj_seed": traj_seed,
                "n_steps": len(episode),
                "total_reward": float(sum(x.reward_total for x in episode)),
                "handover_count": int(sum(x.switch_event for x in episode)),
                "terminal_rows": int(sum(x.done for x in episode)),
                "intent": list(episode_intent),
                "intent_schedule": intent_schedule or [(0, list(episode_intent))],
                "oracle_behavior_episode": use_oracle_episode,
                "file": episode_file,
            })

        if output_dir:
            merged_path = os.path.join(output_dir, "merged_data.csv")
            self._save_csv(episodes, merged_path)
            for entry in entries:
                entry["sha256"] = _sha256(os.path.join(output_dir, entry["file"]))
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "state_dim": OBS_DIM,
                "intent_dim": INTENT_DIM,
                "intent_fields": list(INTENT_FIELDS),
                "intent_scales": dict(INTENT_SCALES),
                "n_episodes": len(episodes),
                "base_seed": int(base_seed),
                "config": {
                    "step_s": self.base_config.step_s,
                    "episode_duration_s": self.base_config.episode_duration_s,
                    "min_dwell_steps": self.base_config.min_dwell_steps,
                    "lambda_handover": self.base_config.lambda_handover,
                    "lambda_outage": self.base_config.lambda_outage,
                    "observation_noise": self.base_config.observation_noise,
                    "measurement_delay_steps": self.base_config.measurement_delay_steps,
                    "handover_outage": self.base_config.handover_outage,
                    "handover_delay_multiplier": self.handover_delay_multiplier,
                    "handover_delay_steps": self.base_config.handover_delay_steps,
                    "dynamic_network_conditions": self.base_config.dynamic_network_conditions,
                    "network_condition_intensity": self.base_config.network_condition_intensity,
                    "intent_sampling": self.intent_sampling,
                    "intent_interpolation_max": self.intent_interpolation_max,
                    "handover_intent_range": list(self.handover_intent_range),
                    "scenario_mix": dict(self.scenario_mix),
                    "dynamic_intent_probability": self.dynamic_intent_probability,
                    "oracle_episode_fraction": self.oracle_episode_fraction,
                },
                "behavior_mix_weights": self.mix_weights,
                "merged_file": "merged_data.csv",
                "merged_sha256": _sha256(merged_path),
                "episodes": entries,
            }
            with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, ensure_ascii=False, indent=2)
        return episodes

    @staticmethod
    def csv_header() -> List[str]:
        header = [
            "schema_version", "episode_id", "step", "time_s", "env_seed", "traj_seed",
            "traj_type",
            "scenario",
        ]
        header += [f"state_{i}" for i in range(OBS_DIM)]
        header += [f"next_state_{i}" for i in range(OBS_DIM)]
        for prefix in ("true", "obs"):
            for network in NETWORK_LABELS:
                header += [f"{prefix}_{network}_{field}" for field in QOS_FIELDS]
        header += [f"meas_age_{n}" for n in NETWORK_LABELS]
        header += [f"meas_mask_{n}" for n in NETWORK_LABELS]
        header += [
            "current_network_before", "current_network_after",
            "dwell_steps_before", "dwell_steps_after",
            "in_handover_before", "in_handover_after",
            "handover_remaining_before", "handover_remaining_after",
            "behavior_action", "requested_action", "executed_action",
            "previous_requested_action", "behavior_policy", "behavior_action_prob",
            "switch_requested", "switch_blocked", "switch_event", "rejection_reason",
            "handover_triggered", "handover_completed", "handover_failed",
            "handover_delay_steps",
        ]
        header += [f"realized_{field}" for field in QOS_FIELDS]
        header += [
            "reward_total", "reward_qos", "reward_handover", "reward_outage",
            "reward_network_cost", "hard_violation", "qos_satisfied",
            "service_type", "task_id",
        ]
        header += [f"intent_{i}" for i in range(INTENT_DIM)]
        header += ["oracle_action", "oracle_reward", "terminated", "truncated", "done"]
        return header

    @staticmethod
    def _record_to_row(record: StepRecord) -> List[Any]:
        row: List[Any] = [
            record.schema_version, record.episode_id, record.step, record.time_s,
            record.env_seed, record.traj_seed, record.traj_type,
            record.scenario,
        ]
        row += record.state_vector
        row += record.next_state_vector
        for source in (record.true_qos, record.observed_qos):
            for network in NETWORK_LABELS:
                row += [source.get(network, {}).get(field, 0.0) for field in QOS_FIELDS]
        row += [record.measurement_age.get(n, 999) for n in NETWORK_LABELS]
        row += [int(record.measurement_mask.get(n, False)) for n in NETWORK_LABELS]
        row += [
            record.current_network_before, record.current_network_after,
            record.dwell_steps_before, record.dwell_steps_after,
            int(record.in_handover_before), int(record.in_handover_after),
            record.handover_remaining_before, record.handover_remaining_after,
            record.behavior_action, record.requested_action, record.executed_action,
            record.previous_requested_action, record.behavior_policy, record.behavior_action_prob,
            int(record.switch_requested), int(record.switch_blocked), int(record.switch_event),
            record.rejection_reason, int(record.handover_triggered),
            int(record.handover_completed), int(record.handover_failed),
            record.handover_delay_steps,
        ]
        row += [record.realized_qos.get(field, 0.0) for field in QOS_FIELDS]
        row += [
            record.reward_total, record.reward_qos, record.reward_handover,
            record.reward_outage, record.reward_network_cost,
            int(record.hard_violation), int(record.qos_satisfied),
            record.service_type, record.task_id,
        ]
        row += record.intent
        row += [
            record.oracle_action, record.oracle_reward,
            int(record.terminated), int(record.truncated), int(record.done),
        ]
        return row

    @classmethod
    def _save_csv(cls, episodes: Iterable[List[StepRecord]], path: str) -> None:
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(cls.csv_header())
            for episode in episodes:
                for record in episode:
                    writer.writerow(cls._record_to_row(record))

    @classmethod
    def load_episodes_from_dir(cls, data_dir: str) -> List[List[StepRecord]]:
        merged = os.path.join(data_dir, "merged_data.csv")
        if os.path.isfile(merged):
            return cls.load_from_csv(merged)
        paths = sorted(
            os.path.join(data_dir, name) for name in os.listdir(data_dir)
            if name.startswith("episode_") and name.endswith(".csv")
        )
        grouped: Dict[int, List[StepRecord]] = defaultdict(list)
        for path in paths:
            for episode in cls.load_from_csv(path):
                if episode:
                    grouped[episode[0].episode_id].extend(episode)
        return [sorted(grouped[k], key=lambda x: x.step) for k in sorted(grouped)]

    @classmethod
    def load_from_csv(cls, path: str) -> List[List[StepRecord]]:
        grouped: Dict[int, List[StepRecord]] = defaultdict(list)
        required = {
            "schema_version", "episode_id", "step", "requested_action",
            "reward_total", "done", "service_type", "scenario",
        } | {f"state_{i}" for i in range(OBS_DIM)} | {
            f"next_state_{i}" for i in range(OBS_DIM)
        }
        with open(path, "r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            missing = required - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{path} is not {SCHEMA_VERSION}; missing {sorted(missing)[:8]}")
            for row in reader:
                if row["schema_version"] != SCHEMA_VERSION:
                    raise ValueError(f"Unsupported schema {row['schema_version']!r}")
                true_qos = {
                    n: {f: float(row[f"true_{n}_{f}"]) for f in QOS_FIELDS}
                    for n in NETWORK_LABELS
                }
                observed_qos = {
                    n: {f: float(row[f"obs_{n}_{f}"]) for f in QOS_FIELDS}
                    for n in NETWORK_LABELS
                }
                realized = {f: float(row[f"realized_{f}"]) for f in QOS_FIELDS}
                record = StepRecord(
                    schema_version=row["schema_version"],
                    episode_id=int(row["episode_id"]), step=int(row["step"]),
                    time_s=float(row["time_s"]), env_seed=int(row["env_seed"]),
                    traj_seed=int(row["traj_seed"]), traj_type=row["traj_type"],
                    scenario=row["scenario"],
                    state_vector=[float(row[f"state_{i}"]) for i in range(OBS_DIM)],
                    next_state_vector=[float(row[f"next_state_{i}"]) for i in range(OBS_DIM)],
                    true_qos=true_qos, observed_qos=observed_qos,
                    measurement_age={n: int(row[f"meas_age_{n}"]) for n in NETWORK_LABELS},
                    measurement_mask={n: _bool(row[f"meas_mask_{n}"]) for n in NETWORK_LABELS},
                    current_network_before=row["current_network_before"],
                    current_network_after=row["current_network_after"],
                    dwell_steps_before=int(row["dwell_steps_before"]),
                    dwell_steps_after=int(row["dwell_steps_after"]),
                    in_handover_before=_bool(row["in_handover_before"]),
                    in_handover_after=_bool(row["in_handover_after"]),
                    handover_remaining_before=int(row["handover_remaining_before"]),
                    handover_remaining_after=int(row["handover_remaining_after"]),
                    behavior_action=int(row["behavior_action"]),
                    requested_action=int(row["requested_action"]),
                    executed_action=int(row["executed_action"]),
                    previous_requested_action=int(row["previous_requested_action"]),
                    behavior_policy=row["behavior_policy"],
                    behavior_action_prob=float(row["behavior_action_prob"]),
                    switch_requested=_bool(row["switch_requested"]),
                    switch_blocked=_bool(row["switch_blocked"]),
                    switch_event=_bool(row["switch_event"]),
                    rejection_reason=row["rejection_reason"],
                    handover_triggered=_bool(row["handover_triggered"]),
                    handover_completed=_bool(row["handover_completed"]),
                    handover_failed=_bool(row["handover_failed"]),
                    handover_delay_steps=int(row["handover_delay_steps"]),
                    realized_qos=realized,
                    reward_total=float(row["reward_total"]),
                    reward_qos=float(row["reward_qos"]),
                    reward_handover=float(row["reward_handover"]),
                    reward_outage=float(row["reward_outage"]),
                    reward_network_cost=float(row["reward_network_cost"]),
                    hard_violation=_bool(row["hard_violation"]),
                    qos_satisfied=_bool(row["qos_satisfied"]),
                    service_type=row["service_type"], task_id=int(row["task_id"]),
                    intent=[float(row[f"intent_{i}"]) for i in range(INTENT_DIM)],
                    oracle_action=int(row["oracle_action"]), oracle_reward=float(row["oracle_reward"]),
                    terminated=_bool(row["terminated"]), truncated=_bool(row["truncated"]),
                )
                if record.done != _bool(row["done"]):
                    raise ValueError(f"Inconsistent done flag at episode {record.episode_id} step {record.step}")
                grouped[record.episode_id].append(record)
        return [sorted(grouped[k], key=lambda x: x.step) for k in sorted(grouped)]


def episodes_to_training_arrays(
    episodes: List[List[StepRecord]], state_dim: int = OBS_DIM, intent_dim: int = INTENT_DIM,
) -> Dict[str, Any]:
    """Convert canonical rows without shifting rewards or dropping terminals."""
    if state_dim != OBS_DIM or intent_dim != INTENT_DIM:
        raise ValueError(f"Schema requires state_dim={OBS_DIM}, intent_dim={INTENT_DIM}")
    x_rows: List[np.ndarray] = []
    actions: List[int] = []
    rtgs: List[float] = []
    episode_ids: List[int] = []
    transitions: List[Dict[str, Any]] = []
    x_sequences: List[np.ndarray] = []
    y_sequences: List[np.ndarray] = []
    for episode in episodes:
        if not episode:
            continue
        rewards = np.asarray([r.reward_total for r in episode], dtype=np.float32)
        episode_rtg = np.cumsum(rewards[::-1], dtype=np.float64)[::-1].astype(np.float32)
        ep_x: List[np.ndarray] = []
        ep_y: List[int] = []
        for index, row in enumerate(episode):
            state = np.asarray(row.state_vector, dtype=np.float32)
            next_state = np.asarray(row.next_state_vector, dtype=np.float32)
            intent = np.asarray(row.intent, dtype=np.float32)
            if state.shape != (OBS_DIM,) or next_state.shape != (OBS_DIM,):
                raise ValueError(f"Bad state vector at episode {row.episode_id} step {row.step}")
            model_input = np.concatenate([state, intent])
            x_rows.append(model_input)
            actions.append(row.requested_action)
            rtgs.append(float(episode_rtg[index]))
            episode_ids.append(row.episode_id)
            ep_x.append(model_input)
            ep_y.append(row.requested_action)
            transitions.append({
                "state": state,
                "action": int(row.requested_action),
                "reward": float(row.reward_total),
                "next_state": next_state,
                "done": bool(row.done),
                "intent": intent,
            })
        x_sequences.append(np.asarray(ep_x, dtype=np.float32))
        y_sequences.append(np.asarray(ep_y, dtype=np.int64))
    return {
        "X": np.asarray(x_rows, dtype=np.float32),
        "y": np.asarray(actions, dtype=np.int64),
        "rtg": np.asarray(rtgs, dtype=np.float32),
        "episode_ids": np.asarray(episode_ids, dtype=np.int64),
        "transitions": transitions,
        "X_seq": x_sequences,
        "y_seq": y_sequences,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate canonical closed-loop v2.4 data")
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--duration", type=float, default=1800.0)
    parser.add_argument("--output", default="data_v2/train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--step-s", type=float, default=2.0)
    parser.add_argument("--no-noise", action="store_true")
    parser.add_argument("--no-outage", action="store_true")
    args = parser.parse_args()
    started = time.time()
    generator = V2DataGenerator(
        step_s=args.step_s,
        episode_duration_s=args.duration,
        observation_noise=not args.no_noise,
        handover_outage=not args.no_outage,
        seed=args.seed,
    )
    episodes = generator.generate_episodes(
        args.episodes, base_seed=args.seed, output_dir=args.output,
    )
    steps = sum(len(ep) for ep in episodes)
    print(f"Generated {len(episodes)} episodes / {steps} transitions in {time.time()-started:.1f}s")
    print(f"Schema: {SCHEMA_VERSION}; output: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
