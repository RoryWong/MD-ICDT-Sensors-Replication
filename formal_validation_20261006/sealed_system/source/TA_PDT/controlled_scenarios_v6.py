"""Controlled rule-failure scenarios for ICAM capability training and evaluation."""
from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Tuple

import numpy as np

from behavior_policies import HysteresisPolicy
from handover_env import HandoverEnvConfig, MaritimeHandoverEnv, NETWORK_LABELS
from reward_function import RewardCalculator, ServiceType


CONTROLLED_SCENARIOS = (
    "persistent_degradation",
    "transient_spike",
    "recovery_trap",
    "correlated_shift",
)


def _base_config(seed: int, duration_s: float) -> HandoverEnvConfig:
    return HandoverEnvConfig(
        env_seed=int(seed), traj_seed=int(seed) + 7919,
        traj_type="C", service_type=ServiceType.SAFETY_MESSAGE,
        intent_vector=RewardCalculator.build_intent_vector(ServiceType.SAFETY_MESSAGE).tolist(),
        step_s=2.0, episode_duration_s=float(duration_s), min_dwell_steps=5,
        lambda_handover=0.10, lambda_outage=0.15, split_rng_streams=True,
        dynamic_network_conditions=True, network_condition_intensity=1.0,
        condition_event_rate_multiplier=0.0, transient_event_rate_multiplier=0.0,
        correlated_weather_rate_per_hour=0.0, persistent_fault_rate_per_hour=0.0,
        measurement_delay_steps=3,
        scan_interval_steps={"LTE": 6, "SAT_LEO": 8, "SAT_GEO": 12, "LoRa": 10, "VHF": 8},
        observation_dropout_prob=0.02, event_observation_dropout_scale=0.12,
        snr_noise_std_db=2.0, throughput_noise_relative=0.08,
        latency_noise_relative=0.08, plr_noise_absolute=0.008,
        generator_condition_schedule={net: [] for net in NETWORK_LABELS},
    )


def _reference_serving_network(config: HandoverEnvConfig, step: int) -> str:
    """Fix the target using only a predeclared fallback reference rollout."""
    reference = MaritimeHandoverEnv(deepcopy(config))
    observation, _ = reference.reset()
    policy = HysteresisPolicy(
        ServiceType.SAFETY_MESSAGE, 0.1,
        intent_vector=reference.current_intent, qos_source="observed",
    )
    policy.reset()
    for _ in range(int(step)):
        action = int(policy.act(observation, reference)[0])
        observation, _, terminated, truncated, _ = reference.step(action)
        if terminated or truncated:
            break
    return reference.current_network


def _event(start: int, end: int, severity: float, kind: str, role: str) -> dict:
    return {"start": float(start), "end": float(end), "severity": float(severity),
            "kind": str(kind), "role": str(role)}


def build_controlled_config(seed: int, scenario: str, duration_s: float = 900.0,
                            target_network: str | None = None
                            ) -> Tuple[HandoverEnvConfig, dict]:
    if scenario not in CONTROLLED_SCENARIOS:
        raise ValueError(f"Unknown v6 controlled scenario: {scenario}")
    config = _base_config(seed, duration_s)
    rng = np.random.RandomState(int(seed) + 60_613)
    total = config.num_steps
    # The event window leaves >=60 steps of warm-up and >=170 steps of tail, so
    # very short episodes cannot host a controlled event.  np.clip would return
    # its upper bound (a negative step) when the bounds cross, silently emitting
    # an out-of-range event that the environment then rejects.  Fail loudly.
    earliest, latest = 60, total - 170
    if latest < earliest:
        raise ValueError(
            f"Episode too short for controlled scenarios: num_steps={total} "
            f"(duration_s={duration_s}); need num_steps>={earliest + 170} for a "
            f"non-empty event window [{earliest}, {latest}]"
        )
    start = int(np.clip(round(total * 0.30) + rng.randint(-12, 13), earliest, latest))
    target = target_network or _reference_serving_network(config, start)
    if target not in NETWORK_LABELS:
        raise ValueError("Unknown target network")
    target_index = NETWORK_LABELS.index(target)
    alternatives = [NETWORK_LABELS[(target_index + shift) % len(NETWORK_LABELS)] for shift in (1, 2, 3, 4)]
    schedule: Dict[str, List[dict]] = {net: [] for net in NETWORK_LABELS}

    if scenario == "persistent_degradation":
        duration = int(rng.randint(105, 146))
        schedule[target].append(_event(start, start + duration, rng.uniform(1.10, 1.28),
                                               "controlled_persistent", "serving_degradation"))
    elif scenario == "transient_spike":
        duration = int(rng.randint(8, 16))
        schedule[target].append(_event(start, start + duration, rng.uniform(0.92, 1.08),
                                               "controlled_transient", "short_spike"))
    elif scenario == "recovery_trap":
        duration = int(rng.randint(65, 91))
        schedule[target].append(_event(start, start + duration, rng.uniform(1.05, 1.20),
                                               "controlled_recovery", "serving_degradation"))
        # A delayed moderate impairment on the most likely escape network makes
        # stale observations/history important after the original link recovers.
        alt = alternatives[0]
        alt_start = start + duration - int(rng.randint(8, 16))
        schedule[alt].append(_event(alt_start, alt_start + int(rng.randint(35, 56)),
                                            rng.uniform(0.72, 0.90),
                                            "controlled_recovery", "alternative_aftershock"))
    else:  # correlated_shift
        duration = int(rng.randint(90, 126))
        weights = {"LTE": 0.72, "SAT_LEO": 1.00, "SAT_GEO": 1.10, "LoRa": 0.50, "VHF": 0.62}
        base = float(rng.uniform(0.90, 1.08))
        for net, weight in weights.items():
            schedule[net].append(_event(start, start + duration, base * weight,
                                                "controlled_correlated", "weather_front"))
        fault_net = target if target not in ("SAT_LEO", "SAT_GEO") else alternatives[0]
        fault_start = start + int(rng.randint(18, 35))
        schedule[fault_net].append(_event(fault_start, fault_start + int(rng.randint(55, 81)),
                                                  rng.uniform(0.92, 1.10),
                                                  "controlled_fault", "staggered_fault"))

    config.generator_condition_schedule = schedule
    windows = [event for events in schedule.values() for event in events]
    metadata = {
        "scenario": scenario, "target_network": target,
        "event_start": int(min(event["start"] for event in windows)),
        "event_end": int(max(event["end"] for event in windows)),
        "event_count": len(windows), "traj_type": config.traj_type,
    }
    return config, metadata


def event_phase(step: int, metadata: dict) -> str:
    start, end = int(metadata["event_start"]), int(metadata["event_end"])
    if step < start - 20:
        return "steady_pre"
    if step < start:
        return "precursor"
    if step < end:
        return "event_active"
    if step < end + 30:
        return "recovery"
    return "steady_post"
