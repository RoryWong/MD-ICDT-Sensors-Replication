#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Development-only ICDT capacity upper-bound experiment.

This experiment intentionally uses the most favorable defensible setting for
the sequence model: one pre-registered heavy-weather service, DP-behavior
trajectories only, in-distribution validation, zero explicit handover penalty,
and a new same-distribution holdout.  It is a diagnostic and MUST NOT be mixed
with the paper's formal OOD evidence.
"""

from __future__ import annotations

import csv
import json
import os
import random
import time
from copy import deepcopy
from dataclasses import asdict
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate_v2 import (
    BehaviorPolicyWrapper, DPOraclePolicy, DTPolicyWrapper, EpisodeSpec,
    evaluate_suite, export_results,
)
from generate_v2_data import NETWORK_LABELS, V2DataGenerator, service_to_intent
from handover_env import DEFAULT_HANDOVER_DELAY_STEPS, HandoverEnvConfig
from model_icdt import IntentConditionedDT
from reward_function import ServiceType
from v2_dataset import NormalizationStats, SequenceDataset, select_target_return_from_validation

from run_experiments_v2 import _episode_specs, _validation_targets
from paper_scenarios_v24 import scenario_overrides


ROOT = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.join(ROOT, "experiments_v22", "development_upper_bound_v25")
SCENARIO = "heavy_weather_partial_obs"
SERVICE = ServiceType.SENSOR_DATA
MODEL_SEEDS = (0, 7, 42)
TRAIN_BASE_SEED = 210000
VAL_BASE_SEED = 310000
HOLDOUT_BASE_SEED = 410000
EPISODE_DURATION_S = 600.0
CONTEXT_LEN = 20


def write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def scaled_delays(multiplier: float) -> Dict[str, Dict[str, int]]:
    return {
        source: {
            target: 0 if source == target else max(1, int(np.ceil(value * multiplier)))
            for target, value in targets.items()
        }
        for source, targets in DEFAULT_HANDOVER_DELAY_STEPS.items()
    }


def generate_split(name: str, n_episodes: int, base_seed: int) -> List[List[Any]]:
    output = os.path.join(RUN_DIR, "data", name)
    manifest = os.path.join(output, "manifest.json")
    if os.path.isfile(manifest):
        episodes = V2DataGenerator.load_episodes_from_dir(output)
        with open(manifest, "r", encoding="utf-8") as handle:
            cached_manifest = json.load(handle)
        compatible = (
            cached_manifest.get("n_episodes") == n_episodes
            and cached_manifest.get("base_seed") == base_seed
            and float(cached_manifest.get("config", {}).get("oracle_episode_fraction", -1)) == 0.49
            and float(cached_manifest.get("config", {}).get("episode_duration_s", -1)) == EPISODE_DURATION_S
        )
        if compatible and len(episodes) == n_episodes and all(
            episode and episode[0].service_type == SERVICE.value
            and episode[0].scenario == SCENARIO for episode in episodes
        ):
            return episodes
        raise RuntimeError(f"Refusing incompatible cached split: {output}")
    generator = V2DataGenerator(
        step_s=2.0, episode_duration_s=EPISODE_DURATION_S,
        min_dwell_steps=5, lambda_handover=0.0, lambda_outage=0.15,
        observation_noise=True, measurement_delay_steps=1,
        handover_outage=True, handover_delay_multiplier=2.0,
        intent_sampling="fixed", scenario_mix={SCENARIO: 1.0},
        dynamic_intent_probability=0.0, oracle_episode_fraction=0.49,
    )
    return generator.generate_episodes(
        n_episodes, service_types=[SERVICE], traj_types=["C"],
        base_seed=base_seed, output_dir=output,
    )


def expert_subset(episodes: Sequence[Sequence[Any]]) -> List[List[Any]]:
    selected = [list(episode) for episode in episodes if episode and episode[0].behavior_policy == "DPOracleSubset"]
    if not selected:
        raise RuntimeError("No DP behavior trajectories were generated")
    return selected


def class_weights(
    episodes: Sequence[Sequence[Any]], exponent: float, switch_boost: float,
) -> tuple[List[List[float]], Dict[str, float]]:
    actions = np.asarray([row.requested_action for episode in episodes for row in episode], dtype=np.int64)
    counts = np.bincount(actions, minlength=len(NETWORK_LABELS)).astype(np.float64)
    safe = np.maximum(counts, 1.0)
    weights = np.power(safe.max() / safe, exponent)
    weights /= np.sum(weights * counts) / max(np.sum(counts), 1.0)
    weights = np.clip(weights, 0.5, 3.0)
    token_weights = [[
        float(weights[row.requested_action]) * (switch_boost if row.switch_requested else 1.0)
        for row in episode
    ] for episode in episodes]
    return token_weights, {NETWORK_LABELS[index]: float(value) for index, value in enumerate(weights)}


def train_model(
    train_episodes: Sequence[Sequence[Any]], val_episodes: Sequence[Sequence[Any]],
    stats: NormalizationStats, stats_path: str, seed: int, exponent: float,
    tag: str, switch_boost: float = 1.0,
) -> IntentConditionedDT:
    seed_everything(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = os.path.join(RUN_DIR, "checkpoints", f"ICDT-{tag}_seed{seed}.pth")
    if os.path.isfile(checkpoint):
        model, metadata = IntentConditionedDT.load_checkpoint(checkpoint, map_location=device)
        if (
            float(metadata.get("class_weight_exponent", -1)) != float(exponent)
            or float(metadata.get("switch_boost", 1.0)) != float(switch_boost)
            or not bool(metadata.get("last_token_only", False))
        ):
            raise RuntimeError(f"Refusing incompatible cached checkpoint: {checkpoint}")
        print(f"[{tag} seed={seed}] resumed compatible checkpoint", flush=True)
        return model.to(device)
    token_weights, weight_map = class_weights(train_episodes, exponent, switch_boost)
    model = IntentConditionedDT(
        hidden_dim=128, num_layers=3, num_heads=4, ffn_dim=512,
        context_len=CONTEXT_LEN, intent_mode="continuous", encoder_type="grouped",
        normalization_path=os.path.abspath(stats_path),
    ).to(device)
    train_loader = DataLoader(
        SequenceDataset(
            train_episodes, stats, CONTEXT_LEN,
            token_weights=token_weights, last_token_only=True,
        ),
        batch_size=128, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        SequenceDataset(val_episodes, stats, CONTEXT_LEN, last_token_only=True),
        batch_size=128, shuffle=False,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    best_loss, best_state, patience = float("inf"), None, 5
    history = []
    stale = 0
    for epoch in range(30):
        model.train()
        train_loss = []
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model.compute_loss(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            val_loss = np.mean([
                model.compute_loss({key: value.to(device) for key, value in batch.items()}).item()
                for batch in val_loader
            ])
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(train_loss)), "val_loss": float(val_loss)})
        print(f"[{tag} seed={seed}] epoch {epoch + 1}: train={np.mean(train_loss):.4f} val={val_loss:.4f}", flush=True)
        if val_loss < best_loss - 1e-5:
            best_loss, best_state, stale = float(val_loss), deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("Training produced no finite checkpoint")
    model.load_state_dict(best_state)
    model.save_checkpoint(
        checkpoint, seed=seed, tag=tag, class_weight_exponent=exponent,
        class_weights=weight_map, switch_boost=switch_boost,
        last_token_only=True, best_val_loss=best_loss,
        history=history, evidence_tier="development_upper_bound",
    )
    return model


def observed_rules(seed: int, base_config: HandoverEnvConfig) -> Dict[str, Any]:
    from behavior_policies import HysteresisPolicy, MyopicGreedyPolicy, TOPSISHysteresisPolicy
    return {
        "Hysteresis": lambda spec: BehaviorPolicyWrapper(HysteresisPolicy(
            SERVICE, seed=seed + spec.env_seed, intent_vector=spec.intent, qos_source="observed",
        )),
        "Myopic-Greedy": lambda spec: BehaviorPolicyWrapper(MyopicGreedyPolicy(
            SERVICE, epsilon=0.0, seed=seed + spec.env_seed,
            intent_vector=spec.intent, qos_source="observed",
        )),
        "TOPSIS-Hysteresis": lambda spec: BehaviorPolicyWrapper(TOPSISHysteresisPolicy(
            SERVICE, seed=seed + spec.env_seed, intent_vector=spec.intent, qos_source="observed",
        )),
        "DP-Oracle": lambda spec: DPOraclePolicy(base_config, spec),
    }


def candidate_validation(
    model: IntentConditionedDT, tag: str, val_episodes: Sequence[Sequence[Any]],
    stats: NormalizationStats, base_config: HandoverEnvConfig, seed: int,
) -> Dict[str, Any]:
    specs = _episode_specs(val_episodes)
    rows = []
    summaries = []
    for quantile in (0.50, 0.75, 0.90, 0.95):
        targets = _validation_targets(val_episodes, quantile)
        name = f"ICDT-{tag}-Q{quantile:.2f}"
        result = evaluate_suite(
            {name: lambda spec, targets=targets: DTPolicyWrapper(
                model, stats, targets.get(spec.service_type, targets["__global__"]), device="cpu",
            )},
            specs, base_config,
            os.path.join(RUN_DIR, "validation", f"{tag}_q{quantile:.2f}"),
            seed=seed, env_overrides_by_scenario={SCENARIO: scenario_overrides(SCENARIO)},
        )
        rows += result["rows"]
        summaries.append({
            "tag": tag, "quantile": quantile,
            "mean_total_return": float(np.mean([row["total_return"] for row in result["rows"]])),
            "mean_normalized_score": float(np.mean([row["normalized_score"] for row in result["rows"]])),
            "mean_qos_satisfaction": float(np.mean([row["qos_satisfaction_rate"] for row in result["rows"]])),
            "mean_hard_violation": float(np.mean([row["hard_violation_rate"] for row in result["rows"]])),
        })
    best = max(summaries, key=lambda row: row["mean_total_return"])
    best["targets"] = _validation_targets(val_episodes, best["quantile"])
    return {"best": best, "summaries": summaries, "rows": rows}


def holdout_specs(n: int = 20) -> List[EpisodeSpec]:
    intent = tuple(float(value) for value in service_to_intent(SERVICE, lambda_handover=0.0))
    return [EpisodeSpec(
        episode_id=index, env_seed=HOLDOUT_BASE_SEED + 100 * index + 1,
        traj_seed=HOLDOUT_BASE_SEED + 100 * index + 50001,
        service_type=SERVICE.value, traj_type="C", scenario=SCENARIO,
        intent=intent,
    ) for index in range(n)]


def paired_bootstrap(rows: Sequence[Dict[str, Any]], reference: str = "Hysteresis") -> List[Dict[str, Any]]:
    rng = np.random.default_rng(20260812)
    metrics = ("normalized_score", "total_return", "qos_satisfaction_rate", "hard_violation_rate", "switch_rate_per_hour")
    policies = sorted({row["policy"] for row in rows if row["policy"] != reference})
    output = []
    for policy in policies:
        for metric in metrics:
            model = {(row["seed"], row["env_seed"]): row[metric] for row in rows if row["policy"] == policy}
            rule = {(row["seed"], row["env_seed"]): row[metric] for row in rows if row["policy"] == reference}
            keys = sorted(set(model) & set(rule))
            effects = np.asarray([model[key] - rule[key] for key in keys], dtype=float)
            samples = effects[rng.integers(0, len(effects), size=(20000, len(effects)))].mean(axis=1)
            output.append({
                "policy": policy, "reference": reference, "metric": metric, "n_paired": len(effects),
                "mean_difference": float(effects.mean()),
                "ci95_low": float(np.quantile(samples, 0.025)),
                "ci95_high": float(np.quantile(samples, 0.975)),
            })
    return output


def main() -> None:
    os.makedirs(RUN_DIR, exist_ok=True)
    contract = {
        "evidence_tier": "development_upper_bound_not_paper_evidence",
        "question": "Can ICDT beat deployable rules in its most favorable in-distribution setting?",
        "preselected_domain": {"scenario": SCENARIO, "service": SERVICE.value, "traj_type": "C"},
        "shared_environment": {
            "episode_duration_s": EPISODE_DURATION_S, "lambda_handover": 0.0,
            "lambda_outage": 0.15, "min_dwell_steps": 5,
            "handover_delay_multiplier": 2.0,
        },
        "training": "DP behavior trajectories only; no per-step oracle labels or test trajectories",
        "selection": "model weighting and RTG quantile selected by validation mean closed-loop return",
        "holdout": "new environment and trajectory seeds from same scenario/service distribution",
        "success": "ICDT minus Hysteresis normalized-score 95% paired bootstrap CI lower bound > 0",
        "model_seeds": list(MODEL_SEEDS),
    }
    write_json(os.path.join(RUN_DIR, "DEVELOPMENT_EXPERIMENT_CONTRACT.json"), contract)
    write_json(os.path.join(RUN_DIR, "run_status.json"), {"status": "running", "started_at": time.time()})

    train_all = generate_split("train", 80, TRAIN_BASE_SEED)
    val_all = generate_split("val", 20, VAL_BASE_SEED)
    train = expert_subset(train_all)
    val = expert_subset(val_all)
    stats = NormalizationStats.fit(train, source_split="train")
    stats_path = os.path.join(RUN_DIR, "artifacts", "normalization_stats.json")
    stats.save(stats_path)
    write_json(os.path.join(RUN_DIR, "artifacts", "data_selection.json"), {
        "train_all": len(train_all), "train_selected": len(train),
        "val_all": len(val_all), "val_selected": len(val),
        "train_seed_pairs": [[ep[0].env_seed, ep[0].traj_seed] for ep in train],
        "val_seed_pairs": [[ep[0].env_seed, ep[0].traj_seed] for ep in val],
    })
    base_config = HandoverEnvConfig(
        step_s=2.0, episode_duration_s=EPISODE_DURATION_S, service_type=SERVICE,
        traj_type="C", min_dwell_steps=5, lambda_handover=0.0, lambda_outage=0.15,
        observation_noise=True, measurement_delay_steps=1, handover_outage=True,
        handover_delay_steps=scaled_delays(2.0),
        intent_vector=list(service_to_intent(SERVICE, lambda_handover=0.0)),
    )

    # Hyperparameter selection is done once with seed 0 and never on holdout.
    candidates = []
    models = {}
    validation_by_tag: Dict[str, Dict[str, Any]] = {}
    candidate_configs = (
        ("expert-last", 0.0, 1.0),
        ("expert-last-balanced", 0.25, 1.0),
        ("expert-last-switch8", 0.0, 8.0),
    )
    for tag, exponent, switch_boost in candidate_configs:
        model = train_model(
            train, val, stats, stats_path, 0, exponent, tag, switch_boost,
        )
        validation = candidate_validation(model, tag, val, stats, base_config, 0)
        candidates += validation["summaries"]
        models[tag] = model
        validation_by_tag[tag] = validation
    selected = max(candidates, key=lambda row: row["mean_total_return"])
    selected_tag = selected["tag"]
    selected_config = next(config for config in candidate_configs if config[0] == selected_tag)
    selected_exponent, selected_switch_boost = selected_config[1], selected_config[2]
    targets = _validation_targets(val, selected["quantile"])
    write_json(os.path.join(RUN_DIR, "validation", "selection.json"), {
        "selection_split": "validation_only", "selection_metric": "mean_closed_loop_total_return",
        "selected": selected, "candidates": candidates,
    })

    if os.environ.get("V25_VALIDATION_ONLY", "0") == "1":
        status = {
            "status": "validation_complete", "completed_at": time.time(),
            "selected": selected, "cuda_used_for_training": bool(torch.cuda.is_available()),
        }
        write_json(os.path.join(RUN_DIR, "run_status.json"), status)
        print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)
        return

    seed_models = {0: models[selected_tag]}
    for seed in MODEL_SEEDS[1:]:
        seed_models[seed] = train_model(
            train, val, stats, stats_path, seed, selected_exponent,
            selected_tag, selected_switch_boost,
        )

    specs = holdout_specs(20)
    all_rows = []
    for seed in MODEL_SEEDS:
        factories = observed_rules(seed, base_config)
        factories[f"ICDT-v25-{selected_tag}"] = lambda spec, model=seed_models[seed]: DTPolicyWrapper(
            model, stats, targets.get(spec.service_type, targets["__global__"]), device="cpu",
        )
        result = evaluate_suite(
            factories, specs, base_config,
            os.path.join(RUN_DIR, "holdout", f"seed{seed}"), seed=seed,
            env_overrides_by_scenario={SCENARIO: scenario_overrides(SCENARIO)},
        )
        all_rows += result["rows"]
    export_results(all_rows, os.path.join(RUN_DIR, "holdout", "combined"))
    statistics = paired_bootstrap(all_rows)
    write_json(os.path.join(RUN_DIR, "holdout", "paired_bootstrap.json"), statistics)
    with open(os.path.join(RUN_DIR, "holdout", "paired_bootstrap.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(statistics[0]))
        writer.writeheader(); writer.writerows(statistics)
    status = {
        "status": "complete", "completed_at": time.time(), "selected": selected,
        "n_holdout_rows": len(all_rows), "model_seeds": list(MODEL_SEEDS),
        "cuda_used_for_training": bool(torch.cuda.is_available()),
    }
    write_json(os.path.join(RUN_DIR, "run_status.json"), status)
    print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
