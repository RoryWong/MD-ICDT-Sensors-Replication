#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validation-selected model/rule hybrid capacity diagnostic.

Uses legacy current-true-QoS Oracle labels for model training, therefore this
is explicitly not formal paper evidence.  Both model and fallback consume only
the deployable delayed/noisy observation at evaluation time.  Gate mode and
confidence margin are selected on validation before a locked holdout rollout.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict

import numpy as np
import pandas as pd

from baselines import XGBoostBaseline
from evaluate_v2 import BehaviorPolicyWrapper, EpisodeSpec, evaluate_suite, export_results
from generate_v2_data import V2DataGenerator, service_to_intent
from handover_env import HandoverEnvConfig
from paper_scenarios_v24 import scenario_overrides
from run_development_upper_bound_v25 import (
    EPISODE_DURATION_S, MODEL_SEEDS, RUN_DIR, SCENARIO, SERVICE,
    holdout_specs, observed_rules, paired_bootstrap, scaled_delays,
)
from v2_dataset import NormalizationStats


OUTPUT = os.path.join(RUN_DIR, "hybrid_capacity_upper_bound")


def write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def base_config() -> HandoverEnvConfig:
    return HandoverEnvConfig(
        step_s=2.0, episode_duration_s=EPISODE_DURATION_S, service_type=SERVICE,
        traj_type="C", min_dwell_steps=5, lambda_handover=0.0, lambda_outage=0.15,
        observation_noise=True, measurement_delay_steps=1, handover_outage=True,
        handover_delay_steps=scaled_delays(2.0),
        intent_vector=list(service_to_intent(SERVICE, lambda_handover=0.0)),
    )


def specs_from_episodes(episodes) -> list[EpisodeSpec]:
    return [EpisodeSpec(
        episode_id=index, env_seed=episode[0].env_seed, traj_seed=episode[0].traj_seed,
        service_type=episode[0].service_type, traj_type=episode[0].traj_type,
        scenario=episode[0].scenario,
        intent=tuple(float(value) for value in episode[0].intent),
    ) for index, episode in enumerate(episodes)]


class ConfidenceHybrid:
    def __init__(self, model, stats, fallback, mode: str, margin: float) -> None:
        self.model = model; self.stats = stats; self.fallback = fallback
        self.mode = mode; self.margin = float(margin)
        self.intent = np.zeros(9, dtype=np.float32)
        self.action_count = self.model_count = 0

    def reset(self, spec, initial_observation, initial_info) -> None:
        self.fallback.reset(spec, initial_observation, initial_info)
        self.intent = np.asarray(spec.intent, dtype=np.float32)
        self.action_count = self.model_count = 0

    def act(self, observation, env) -> int:
        self.intent = env.current_intent.astype(np.float32)
        features = np.concatenate([
            self.stats.normalize_states(env.get_flat_observation()), self.intent,
        ])[None, :]
        probabilities = self.model.predict_proba(features)[0]
        model_action = int(np.argmax(probabilities))
        fallback_action = int(self.fallback.act(observation, env))
        advantage = float(probabilities[model_action] - probabilities[fallback_action])
        current = int(env.current_action)
        eligible = {
            "bidirectional": model_action != fallback_action,
            "proactive": fallback_action == current and model_action != current,
            "veto": fallback_action != current and model_action == current,
        }[self.mode]
        use_model = bool(eligible and advantage >= self.margin)
        self.action_count += 1; self.model_count += int(use_model)
        return model_action if use_model else fallback_action

    def observe(self, reward, info) -> None:
        self.fallback.observe(reward, info)


def train_model(train, stats, seed: int):
    x = np.asarray([
        np.concatenate([
            stats.normalize_states(np.asarray(row.state_vector, dtype=np.float32)),
            np.asarray(row.intent, dtype=np.float32),
        ]) for episode in train for row in episode
    ])
    y = np.asarray([row.oracle_action for episode in train for row in episode])
    return XGBoostBaseline(
        input_dim=x.shape[1], n_estimators=500, max_depth=10,
        learning_rate=0.05, seed=seed,
    ).fit(x, y)


def factories(model, stats, seed: int, configs) -> Dict[str, Any]:
    from behavior_policies import HysteresisPolicy
    output = {
        "Hysteresis": lambda spec: BehaviorPolicyWrapper(HysteresisPolicy(
            SERVICE, seed=seed + spec.env_seed, intent_vector=spec.intent,
            qos_source="observed",
        )),
    }
    for mode, margin in configs:
        name = f"Hybrid-{mode}-M{margin:.2f}"
        output[name] = lambda spec, mode=mode, margin=margin: ConfidenceHybrid(
            model, stats,
            BehaviorPolicyWrapper(HysteresisPolicy(
                SERVICE, seed=seed + spec.env_seed, intent_vector=spec.intent,
                qos_source="observed",
            )),
            mode, margin,
        )
    return output


def main() -> None:
    os.makedirs(OUTPUT, exist_ok=True)
    write_json(os.path.join(OUTPUT, "EXPERIMENT_CONTRACT.json"), {
        "evidence_tier": "legacy_oracle_teacher_forced_hybrid_capacity_not_paper_evidence",
        "training_labels": "current true-QoS myopic Oracle action",
        "evaluation_inputs": "delayed noisy deployable observation only",
        "selection_split": "validation only",
        "holdout": "locked before gate selection",
        "shared_lambda_handover": 0.0,
    })
    stats = NormalizationStats.load(os.path.join(RUN_DIR, "artifacts", "normalization_stats.json"))
    train = V2DataGenerator.load_episodes_from_dir(os.path.join(RUN_DIR, "data", "train"))
    val = V2DataGenerator.load_episodes_from_dir(os.path.join(RUN_DIR, "data", "val"))
    config = base_config()
    candidates = [
        (mode, margin) for mode in ("bidirectional", "proactive", "veto")
        for margin in (0.00, 0.10, 0.20, 0.35, 0.50, 0.70)
    ]
    # Select gate once with training seed 0 and validation environments only.
    selector_model = train_model(train, stats, 0)
    validation = evaluate_suite(
        factories(selector_model, stats, 0, candidates), specs_from_episodes(val), config,
        os.path.join(OUTPUT, "validation"), seed=0,
        env_overrides_by_scenario={SCENARIO: scenario_overrides(SCENARIO)},
    )["rows"]
    validation_summary = pd.DataFrame(validation).groupby("policy").agg(
        mean_total_return=("total_return", "mean"),
        mean_normalized_score=("normalized_score", "mean"),
        mean_qos_satisfaction=("qos_satisfaction_rate", "mean"),
        mean_hard_violation=("hard_violation_rate", "mean"),
    ).reset_index()
    selected_row = validation_summary.sort_values("mean_total_return", ascending=False).iloc[0]
    if selected_row.policy == "Hysteresis":
        selected = None
    else:
        selected_name = str(selected_row.policy)
        selected = next(
            (mode, margin) for mode, margin in candidates
            if selected_name == f"Hybrid-{mode}-M{margin:.2f}"
        )
    write_json(os.path.join(OUTPUT, "selection.json"), {
        "selected": None if selected is None else {"mode": selected[0], "margin": selected[1]},
        "selected_validation": selected_row.to_dict(),
        "all_validation": validation_summary.to_dict(orient="records"),
    })
    if selected is None:
        write_json(os.path.join(OUTPUT, "run_status.json"), {
            "status": "complete_no_hybrid_selected", "reason": "Hysteresis won validation",
        })
        print("Hysteresis won validation; no hybrid promoted to holdout.", flush=True)
        return

    all_rows = []
    for seed in MODEL_SEEDS:
        model = selector_model if seed == 0 else train_model(train, stats, seed)
        selected_factories = factories(model, stats, seed, [selected])
        result = evaluate_suite(
            selected_factories, holdout_specs(20), config,
            os.path.join(OUTPUT, "holdout", f"seed{seed}"), seed=seed,
            env_overrides_by_scenario={SCENARIO: scenario_overrides(SCENARIO)},
        )
        all_rows += result["rows"]
    export_results(all_rows, os.path.join(OUTPUT, "holdout", "combined"))
    write_json(os.path.join(OUTPUT, "holdout", "paired_bootstrap.json"), paired_bootstrap(all_rows))
    write_json(os.path.join(OUTPUT, "run_status.json"), {
        "status": "complete", "selected": {"mode": selected[0], "margin": selected[1]},
        "n_rows": len(all_rows), "model_seeds": list(MODEL_SEEDS),
    })


if __name__ == "__main__":
    main()
