#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Re-evaluate v2.3 conditions whose environment override changes intent."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict

from evaluate_v2 import EpisodeSpec, evaluate_suite, export_results
from generate_v2_data import sample_continuous_intent
from handover_env import HandoverEnvConfig
from model_icdt import IntentConditionedDT
from reward_function import ServiceType
from run_experiments_v2 import (
    ExperimentConfig, _learned_factories, _load_or_recover_seed_cache,
    _read_metric_csv, _scaled_handover_delays, _validation_targets,
    _write_seed_cache, prepare_data,
)


def _incident_specs(config: ExperimentConfig):
    services = list(ServiceType)
    return [
        EpisodeSpec(
            episode_id=index,
            env_seed=config.ood_base_seed + index * 100 + 1,
            traj_seed=config.ood_base_seed + index * 100 + 50001,
            service_type=services[index % len(services)].value,
            traj_type="C",
            scenario="incident_trajectory_C",
            intent=tuple(sample_continuous_intent(
                services[index % len(services)],
                config.ood_base_seed + index * 100 + 90001,
                config.lambda_handover,
                config.intent_interpolation_max,
                (config.handover_intent_min, config.handover_intent_max),
            )),
        )
        for index in range(config.n_ood_episodes)
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model-seeds", default="0,7,42,123,456")
    args = parser.parse_args()
    seeds = tuple(int(value.strip()) for value in args.model_seeds.split(","))
    config = ExperimentConfig(
        run_name=args.run_name, model_seeds=seeds,
        include_online=False, resume_existing=True,
    )
    run_dir = config.resolved_output()
    result_dir = os.path.join(run_dir, "results")
    checkpoint_dir = os.path.join(run_dir, "checkpoints")
    episodes, stats, _ = prepare_data(config, run_dir)
    targets = _validation_targets(episodes["val"])
    base_config = HandoverEnvConfig(
        step_s=config.step_s,
        episode_duration_s=config.episode_duration_s,
        observation_noise=True,
        measurement_delay_steps=1,
        min_dwell_steps=config.min_dwell_steps,
        lambda_handover=config.lambda_handover,
        lambda_outage=config.lambda_outage,
        handover_failure_prob=0.0,
        handover_delay_steps=_scaled_handover_delays(
            config.handover_delay_multiplier,
        ),
    )
    base_specs = _incident_specs(config)
    environment_conditions = {
        "no_handover_cost": {"lambda_handover": 0.0},
    }
    sensitivity_conditions = {
        f"sensitivity_handover_{value:g}": {"lambda_handover": value}
        for value in (0.0, 0.05, 0.10, 0.15)
    }
    replaced_scenarios = set(environment_conditions) | set(sensitivity_conditions)

    for seed in seeds:
        checkpoint = os.path.join(
            checkpoint_dir, f"seed_{seed}", f"ICDT_seed{seed}.pth",
        )
        model, _ = IntentConditionedDT.load_checkpoint(
            checkpoint, map_location="cpu",
        )
        factories = _learned_factories(
            {"ICDT": model}, stats, targets, "cpu", config,
        )

        environment_specs = [
            EpisodeSpec(**{**asdict(spec), "scenario": condition})
            for condition in environment_conditions for spec in base_specs
        ]
        fixed_environment = evaluate_suite(
            factories, environment_specs, base_config,
            os.path.join(result_dir, f"environment_intent_fix_seed{seed}"),
            seed=seed,
            env_overrides_by_scenario=environment_conditions,
        )["rows"]

        sensitivity_specs = [
            EpisodeSpec(**{**asdict(spec), "scenario": condition})
            for condition in sensitivity_conditions for spec in base_specs
        ]
        fixed_sensitivity = evaluate_suite(
            factories, sensitivity_specs, base_config,
            os.path.join(result_dir, f"sensitivity_intent_fix_seed{seed}"),
            seed=seed,
            env_overrides_by_scenario=sensitivity_conditions,
        )["rows"]

        canonical_environment = os.path.join(
            result_dir, f"environment_ablation_seed{seed}",
        )
        old_environment = _read_metric_csv(os.path.join(
            canonical_environment, "per_episode.csv",
        ))
        merged_environment = [
            row for row in old_environment
            if row["scenario"] not in environment_conditions
        ] + fixed_environment
        export_results(merged_environment, canonical_environment)

        canonical_sensitivity = os.path.join(
            result_dir, f"sensitivity_seed{seed}",
        )
        old_sensitivity = _read_metric_csv(os.path.join(
            canonical_sensitivity, "per_episode.csv",
        ))
        merged_sensitivity = [
            row for row in old_sensitivity
            if row["scenario"] not in sensitivity_conditions
        ] + fixed_sensitivity
        export_results(merged_sensitivity, canonical_sensitivity)

        cached = _load_or_recover_seed_cache(result_dir, seed)
        if cached is None:
            raise RuntimeError(f"Missing completed seed cache for seed {seed}")
        main_rows, extra_rows = cached
        merged_extra = [
            row for row in extra_rows if row["scenario"] not in replaced_scenarios
        ] + fixed_environment + fixed_sensitivity
        if len(main_rows) != 450 or len(merged_extra) != 265:
            raise RuntimeError(
                f"Unexpected row count for seed {seed}: "
                f"main={len(main_rows)}, extra={len(merged_extra)}"
            )
        _write_seed_cache(result_dir, seed, main_rows, merged_extra)
        print(
            f"[PASS] seed {seed}: replaced {len(fixed_environment)} environment "
            f"and {len(fixed_sensitivity)} sensitivity rows",
            flush=True,
        )


if __name__ == "__main__":
    main()
