#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pre-registered maritime operating scenarios for paper experiments.

These presets are application conditions, not algorithm-specific tuning knobs.
They are shared by every evaluated policy and fixed before rollout.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Mapping


SCENARIO_PRESETS: Dict[str, Dict[str, Any]] = {
    "coastal_nominal": {
        "network_condition_intensity": 0.75,
        "condition_event_rate_multiplier": 0.65,
        "transient_event_rate_multiplier": 0.75,
        "event_duration_multiplier": 0.75,
        "correlated_weather_rate_per_hour": 0.25,
        "persistent_fault_rate_per_hour": 0.05,
        "measurement_delay_steps": 1,
        "scan_interval_steps": {"LTE": 4, "SAT_LEO": 5, "SAT_GEO": 8, "LoRa": 8, "VHF": 5},
        "observation_dropout_prob": 0.005,
        "event_observation_dropout_scale": 0.05,
        "snr_noise_std_db": 1.2,
        "throughput_noise_relative": 0.04,
        "latency_noise_relative": 0.04,
        "plr_noise_absolute": 0.003,
    },
    "open_sea_variable": {
        "network_condition_intensity": 1.10,
        "condition_event_rate_multiplier": 1.25,
        "transient_event_rate_multiplier": 1.25,
        "event_duration_multiplier": 1.10,
        "correlated_weather_rate_per_hour": 0.80,
        "persistent_fault_rate_per_hour": 0.20,
        "measurement_delay_steps": 2,
        "scan_interval_steps": {"LTE": 6, "SAT_LEO": 7, "SAT_GEO": 12, "LoRa": 12, "VHF": 7},
        "observation_dropout_prob": 0.02,
        "event_observation_dropout_scale": 0.15,
        "snr_noise_std_db": 2.0,
        "throughput_noise_relative": 0.08,
        "latency_noise_relative": 0.08,
        "plr_noise_absolute": 0.008,
    },
    "heavy_weather_partial_obs": {
        "network_condition_intensity": 1.55,
        "condition_event_rate_multiplier": 2.20,
        "transient_event_rate_multiplier": 1.80,
        "event_duration_multiplier": 1.55,
        "correlated_weather_rate_per_hour": 2.00,
        "persistent_fault_rate_per_hour": 0.60,
        "measurement_delay_steps": 4,
        "scan_interval_steps": {"LTE": 10, "SAT_LEO": 12, "SAT_GEO": 20, "LoRa": 20, "VHF": 12},
        "observation_dropout_prob": 0.06,
        "event_observation_dropout_scale": 0.35,
        "snr_noise_std_db": 3.0,
        "throughput_noise_relative": 0.15,
        "latency_noise_relative": 0.15,
        "plr_noise_absolute": 0.020,
    },
    "compound_emergency_ood": {
        "network_condition_intensity": 1.90,
        "condition_event_rate_multiplier": 3.00,
        "transient_event_rate_multiplier": 2.30,
        "event_duration_multiplier": 2.00,
        "correlated_weather_rate_per_hour": 3.20,
        "persistent_fault_rate_per_hour": 1.10,
        "measurement_delay_steps": 7,
        "scan_interval_steps": {"LTE": 15, "SAT_LEO": 18, "SAT_GEO": 30, "LoRa": 30, "VHF": 18},
        "observation_dropout_prob": 0.10,
        "event_observation_dropout_scale": 0.55,
        "snr_noise_std_db": 4.5,
        "throughput_noise_relative": 0.25,
        "latency_noise_relative": 0.25,
        "plr_noise_absolute": 0.035,
    },
}

TRAIN_SCENARIO_MIX = {"coastal_nominal": 0.20, "open_sea_variable": 0.45, "heavy_weather_partial_obs": 0.35}
TEST_SCENARIO_MIX = {"coastal_nominal": 0.25, "open_sea_variable": 0.35, "heavy_weather_partial_obs": 0.40}


def scenario_overrides(name: str) -> Dict[str, Any]:
    if name not in SCENARIO_PRESETS:
        raise ValueError(f"Unknown maritime scenario {name!r}; expected one of {sorted(SCENARIO_PRESETS)}")
    return deepcopy(SCENARIO_PRESETS[name])


def validate_scenario_mix(weights: Mapping[str, float]) -> Dict[str, float]:
    cleaned = {str(name): float(value) for name, value in weights.items() if float(value) > 0}
    unknown = set(cleaned) - set(SCENARIO_PRESETS)
    if unknown:
        raise ValueError(f"Unknown scenarios in mixture: {sorted(unknown)}")
    total = sum(cleaned.values())
    if total <= 0:
        raise ValueError("Scenario mixture must contain a positive weight")
    return {name: value / total for name, value in cleaned.items()}


def deterministic_scenario(index: int, weights: Mapping[str, float], seed: int) -> str:
    normalized = validate_scenario_mix(weights)
    slots = []
    for name in sorted(normalized):
        slots.extend([name] * max(1, int(round(normalized[name] * 100))))
    phase = (int(seed) * 17 + 23) % len(slots)
    return slots[(phase + int(index) * 37) % len(slots)]


def experiment_scenario_contract() -> Dict[str, Any]:
    return {
        "presets": deepcopy(SCENARIO_PRESETS),
        "train_mix": dict(TRAIN_SCENARIO_MIX),
        "test_mix": dict(TEST_SCENARIO_MIX),
        "selection_rule": "fixed_before_rollout_no_posthoc_filtering",
        "primary_target": "heavy_weather_partial_obs_and_compound_emergency_ood",
        "control": "coastal_nominal_noninferiority",
        "success_criteria": {
            "coastal_normalized_score_margin": -2.0,
            "target_hard_violation_absolute_improvement": 0.02,
            "target_qos_satisfaction_absolute_improvement": 0.02,
            "switch_rate_relative_increase_limit": 0.10,
            "statistics": "paired_training_seed_mean_with_95pct_bootstrap_ci",
        },
    }
