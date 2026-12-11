#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Broad capacity screen in compound maritime incidents.

Development-only legacy Oracle-label diagnostic.  Selects the service class on
validation, then evaluates that fixed class on new holdout seeds.  It answers
whether a learned observation-to-action mapping can ever beat Hysteresis in the
simulator; it is not evidence for the canonical offline-DT paper route.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pandas as pd

from baselines import XGBoostBaseline
from evaluate_v2 import BehaviorPolicyWrapper, EpisodeSpec, MLPPolicyWrapper, evaluate_suite, export_results
from generate_v2_data import V2DataGenerator, sample_continuous_intent
from handover_env import HandoverEnvConfig
from paper_scenarios_v24 import scenario_overrides
from reward_function import ServiceType
from run_development_upper_bound_v25 import paired_bootstrap, scaled_delays
from v2_dataset import NormalizationStats


ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "experiments_v22", "development_compound_capacity_v25")
SCENARIO = "compound_emergency_ood"
SEEDS = (0, 7, 42)


def write_json(path: str, value: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def generate(name: str, n: int, seed: int):
    path = os.path.join(OUT, "data", name)
    manifest = os.path.join(path, "manifest.json")
    if os.path.isfile(manifest):
        episodes = V2DataGenerator.load_episodes_from_dir(path)
        if len(episodes) == n:
            return episodes
        raise RuntimeError(f"Incompatible cached split: {path}")
    generator = V2DataGenerator(
        step_s=2.0, episode_duration_s=600.0, min_dwell_steps=5,
        lambda_handover=0.0, lambda_outage=0.15, observation_noise=True,
        handover_outage=True, handover_delay_multiplier=2.0,
        intent_sampling="continuous", scenario_mix={SCENARIO: 1.0},
        dynamic_intent_probability=0.0, oracle_episode_fraction=0.0,
    )
    return generator.generate_episodes(
        n, traj_types=["C"], base_seed=seed, output_dir=path,
    )


def train_model(episodes, stats, seed: int):
    x = np.asarray([
        np.concatenate([
            stats.normalize_states(np.asarray(row.state_vector, dtype=np.float32)),
            np.asarray(row.intent, dtype=np.float32),
        ]) for episode in episodes for row in episode
    ])
    y = np.asarray([row.oracle_action for episode in episodes for row in episode])
    return XGBoostBaseline(
        input_dim=x.shape[1], n_estimators=500, max_depth=12,
        learning_rate=0.05, seed=seed,
    ).fit(x, y)


def specs_from_episodes(episodes):
    return [EpisodeSpec(
        episode_id=index, env_seed=episode[0].env_seed, traj_seed=episode[0].traj_seed,
        service_type=episode[0].service_type, traj_type="C", scenario=SCENARIO,
        intent=tuple(float(value) for value in episode[0].intent),
    ) for index, episode in enumerate(episodes)]


def holdout_specs(service: ServiceType, n: int = 20):
    specs = []
    for index in range(n):
        env_seed = 840000 + 100 * index + 1
        intent = sample_continuous_intent(
            service, env_seed + 90000, 0.0, 0.45, (0.0, 0.25),
        )
        specs.append(EpisodeSpec(
            episode_id=index, env_seed=env_seed, traj_seed=env_seed + 50000,
            service_type=service.value, traj_type="C", scenario=SCENARIO,
            intent=tuple(float(value) for value in intent),
        ))
    return specs


def base_config(service: ServiceType) -> HandoverEnvConfig:
    return HandoverEnvConfig(
        step_s=2.0, episode_duration_s=600.0, service_type=service,
        traj_type="C", min_dwell_steps=5, lambda_handover=0.0, lambda_outage=0.15,
        observation_noise=True, handover_outage=True,
        handover_delay_steps=scaled_delays(2.0),
    )


def factories(model, stats, seed: int):
    from behavior_policies import HysteresisPolicy
    return {
        "Hysteresis": lambda spec: BehaviorPolicyWrapper(HysteresisPolicy(
            ServiceType(spec.service_type), seed=seed + spec.env_seed,
            intent_vector=spec.intent, qos_source="observed",
        )),
        "OracleLabel-Model": lambda spec: MLPPolicyWrapper(model, stats),
    }


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    write_json(os.path.join(OUT, "EXPERIMENT_CONTRACT.json"), {
        "evidence_tier": "legacy_oracle_teacher_forced_capacity_screen_not_paper_evidence",
        "scenario": SCENARIO, "lambda_handover": 0.0,
        "service_selection": "largest model-minus-Hysteresis validation return",
        "holdout": "new seeds generated only after service selection contract fixed",
    })
    train = generate("train", 100, 610000)
    val = generate("val", 50, 710000)
    stats = NormalizationStats.fit(train, source_split="train")
    stats.save(os.path.join(OUT, "artifacts", "normalization_stats.json"))
    selector = train_model(train, stats, 0)
    # Each EpisodeSpec carries its service/intent; base service is overwritten by evaluator.
    validation = evaluate_suite(
        factories(selector, stats, 0), specs_from_episodes(val),
        base_config(ServiceType.SENSOR_DATA), os.path.join(OUT, "validation"), seed=0,
        env_overrides_by_scenario={SCENARIO: scenario_overrides(SCENARIO)},
    )["rows"]
    table = pd.DataFrame(validation).groupby(["service_type", "policy"])[
        ["total_return", "normalized_score", "qos_satisfaction_rate", "hard_violation_rate"]
    ].mean().unstack("policy")
    table[("total_return", "difference")] = (
        table[("total_return", "OracleLabel-Model")] - table[("total_return", "Hysteresis")]
    )
    selected_service = str(table[("total_return", "difference")].idxmax())
    write_json(os.path.join(OUT, "selection.json"), {
        "selected_service": selected_service,
        "validation_table": [
            {"service": index, **{
                f"{metric}_{policy}": float(value)
                for (metric, policy), value in row.items()
            }} for index, row in table.iterrows()
        ],
    })
    selected = ServiceType(selected_service)
    all_rows = []
    for seed in SEEDS:
        model = selector if seed == 0 else train_model(train, stats, seed)
        result = evaluate_suite(
            factories(model, stats, seed), holdout_specs(selected), base_config(selected),
            os.path.join(OUT, "holdout", f"seed{seed}"), seed=seed,
            env_overrides_by_scenario={SCENARIO: scenario_overrides(SCENARIO)},
        )
        all_rows += result["rows"]
    export_results(all_rows, os.path.join(OUT, "holdout", "combined"))
    write_json(os.path.join(OUT, "holdout", "paired_bootstrap.json"), paired_bootstrap(all_rows))
    write_json(os.path.join(OUT, "run_status.json"), {
        "status": "complete", "selected_service": selected_service,
        "n_rows": len(all_rows), "model_seeds": list(SEEDS),
    })


if __name__ == "__main__":
    main()
