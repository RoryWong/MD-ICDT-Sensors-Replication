#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Locked confirmatory rerun for the development compound-capacity signal."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from evaluate_v2 import EpisodeSpec, evaluate_suite, export_results
from generate_v2_data import V2DataGenerator, sample_continuous_intent
from paper_scenarios_v24 import scenario_overrides
from reward_function import ServiceType
from run_compound_capacity_screen_v25 import (
    OUT as PARENT, SCENARIO, SEEDS, base_config, factories, train_model,
)
from v2_dataset import NormalizationStats


OUT = os.path.join(PARENT, "confirmatory_holdout_n100")
SERVICE = ServiceType.SAFETY_MESSAGE
N_ENVIRONMENTS = 100
BASE_SEED = 940000


def write_json(path, value):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def specs():
    output = []
    for index in range(N_ENVIRONMENTS):
        env_seed = BASE_SEED + index * 100 + 1
        intent = sample_continuous_intent(
            SERVICE, env_seed + 90000, 0.0, 0.45, (0.0, 0.25),
        )
        output.append(EpisodeSpec(
            episode_id=index, env_seed=env_seed, traj_seed=env_seed + 50000,
            service_type=SERVICE.value, traj_type="C", scenario=SCENARIO,
            intent=tuple(float(value) for value in intent),
        ))
    return output


def environment_bootstrap(rows):
    frame = pd.DataFrame(rows)
    rng = np.random.default_rng(20260813)
    metrics = (
        "normalized_score", "total_return", "qos_satisfaction_rate",
        "hard_violation_rate", "switch_rate_per_hour",
        "max_consecutive_hard_violation_steps",
    )
    output = []
    for metric in metrics:
        table = frame.groupby(["env_seed", "policy"])[metric].mean().unstack()
        effects = (table["OracleLabel-Model"] - table["Hysteresis"]).to_numpy()
        bootstrap = effects[
            rng.integers(0, len(effects), size=(50000, len(effects)))
        ].mean(axis=1)
        output.append({
            "metric": metric, "inference_unit": "independent_environment",
            "n": len(effects), "mean_difference": float(effects.mean()),
            "ci95_low": float(np.quantile(bootstrap, 0.025)),
            "ci95_high": float(np.quantile(bootstrap, 0.975)),
        })
    return output


def main():
    os.makedirs(OUT, exist_ok=True)
    write_json(os.path.join(OUT, "LOCKED_CONTRACT.json"), {
        "created_before_rollout": True,
        "evidence_tier": "legacy_oracle_teacher_forced_capacity_confirmation_not_paper_evidence",
        "scenario": SCENARIO, "service": SERVICE.value,
        "lambda_handover": 0.0, "n_independent_environments": N_ENVIRONMENTS,
        "environment_base_seed": BASE_SEED, "model_seeds": list(SEEDS),
        "no_further_model_service_scenario_or_threshold_selection": True,
        "primary_metric": "normalized_score_model_minus_hysteresis",
        "success": "environment-level paired bootstrap 95pct CI lower bound above zero",
    })
    train = V2DataGenerator.load_episodes_from_dir(os.path.join(PARENT, "data", "train"))
    stats = NormalizationStats.load(os.path.join(PARENT, "artifacts", "normalization_stats.json"))
    all_rows = []
    for seed in SEEDS:
        model = train_model(train, stats, seed)
        result = evaluate_suite(
            factories(model, stats, seed), specs(), base_config(SERVICE),
            os.path.join(OUT, f"seed{seed}"), seed=seed,
            env_overrides_by_scenario={SCENARIO: scenario_overrides(SCENARIO)},
        )
        all_rows += result["rows"]
        print(f"confirmatory seed {seed} complete", flush=True)
    export_results(all_rows, os.path.join(OUT, "combined"))
    write_json(os.path.join(OUT, "environment_bootstrap.json"), environment_bootstrap(all_rows))
    write_json(os.path.join(OUT, "run_status.json"), {
        "status": "complete", "n_rows": len(all_rows),
        "n_independent_environments": N_ENVIRONMENTS, "model_seeds": list(SEEDS),
    })


if __name__ == "__main__":
    main()
