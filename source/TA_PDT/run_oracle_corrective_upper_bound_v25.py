#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Oracle-assisted corrective upper bound for diagnosing closed-loop shift.

This is intentionally not a deployable offline-learning result.  A dynamic
programming teacher labels states reached by the learner in training
environments (DAgger-style), while the learner's actions still drive the
environment.  Success means the model class can exploit the information;
failure means the observation/model contract is the limiting factor.
"""

from __future__ import annotations

import json
import os
import random
import time
from copy import deepcopy
from dataclasses import asdict
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from evaluate_v2 import (
    ACTION_TO_NETWORK, NETWORK_TO_ACTION, DTPolicyWrapper, EpisodeSpec,
    _config_for_spec, exact_oracle_solution, evaluate_suite, export_results,
)
from generate_v2_data import V2DataGenerator
from handover_env import MaritimeHandoverEnv
from model_icdt import IntentConditionedDT
from v2_dataset import NormalizationStats
from paper_scenarios_v24 import scenario_overrides
from run_development_upper_bound_v25 import (
    CONTEXT_LEN, MODEL_SEEDS, RUN_DIR, SCENARIO, expert_subset, holdout_specs,
    observed_rules, paired_bootstrap, scaled_delays, SERVICE, EPISODE_DURATION_S,
)
from generate_v2_data import service_to_intent
from handover_env import HandoverEnvConfig


OUTPUT = os.path.join(RUN_DIR, "oracle_corrective")


def write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


class CorrectiveDataset(Dataset):
    def __init__(self, samples: Sequence[Dict[str, np.ndarray]]) -> None:
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        return {key: torch.from_numpy(value) for key, value in self.samples[index].items()}


def base_config() -> HandoverEnvConfig:
    return HandoverEnvConfig(
        step_s=2.0, episode_duration_s=EPISODE_DURATION_S, service_type=SERVICE,
        traj_type="C", min_dwell_steps=5, lambda_handover=0.0, lambda_outage=0.15,
        observation_noise=True, measurement_delay_steps=1, handover_outage=True,
        handover_delay_steps=scaled_delays(2.0),
        intent_vector=list(service_to_intent(SERVICE, lambda_handover=0.0)),
    )


def episode_specs(episodes: Sequence[Sequence[Any]], limit: int) -> List[EpisodeSpec]:
    specs = []
    for index, episode in enumerate(episodes[:limit]):
        row = episode[0]
        specs.append(EpisodeSpec(
            episode_id=index, env_seed=row.env_seed, traj_seed=row.traj_seed,
            service_type=row.service_type, traj_type=row.traj_type,
            scenario=row.scenario, intent=tuple(float(value) for value in row.intent),
        ))
    return specs


def pad_window(values: Sequence[Any], shape: tuple[int, ...], dtype: np.dtype, fill: float = 0) -> np.ndarray:
    output = np.full(shape, fill, dtype=dtype)
    segment = list(values)[-shape[0]:]
    if segment:
        array = np.asarray(segment, dtype=dtype)
        if array.ndim < output.ndim:
            array = array.reshape((len(segment),) + shape[1:])
        output[-len(segment):] = array
    return output


def collect_corrective_samples(
    model: IntentConditionedDT, specs: Sequence[EpisodeSpec], stats: NormalizationStats,
    target_return: float, device: str,
) -> tuple[List[Dict[str, np.ndarray]], Dict[str, float]]:
    samples: List[Dict[str, np.ndarray]] = []
    disagreement = switching_labels = 0
    config_base = base_config()
    model = model.to(device).eval()
    for episode_number, spec in enumerate(specs):
        config = _config_for_spec(config_base, spec, scenario_overrides(SCENARIO))
        _, _, tables = exact_oracle_solution(config, include_policy=True)
        env = MaritimeHandoverEnv(config)
        env.reset()
        states: List[np.ndarray] = []
        actions: List[int] = []
        rtgs: List[float] = []
        desired = float(target_return)
        while True:
            step = len(states)
            intent = env.current_intent.astype(np.float32)
            state = stats.normalize_states(env.get_flat_observation()).astype(np.float32)
            states.append(state)
            rtgs.append(float(stats.normalize_rtg(desired)))
            action_tokens = actions + [-1]
            model_action = model.predict_action(
                np.asarray(states[-CONTEXT_LEN:], dtype=np.float32),
                np.asarray(action_tokens[-CONTEXT_LEN:], dtype=np.int64),
                np.asarray(rtgs[-CONTEXT_LEN:], dtype=np.float32),
                intent=intent, task_id=2,
                timesteps=np.arange(max(0, step - CONTEXT_LEN + 1), step + 1, dtype=np.int64),
                device=device,
            )
            remaining = int(env._handover_remaining_steps)
            target = NETWORK_TO_ACTION.get(env._handover_target, -1)
            teacher_state = (
                env.current_action, min(env.dwell_steps, config.min_dwell_steps),
                remaining, target if remaining > 0 else -1,
            )
            teacher_action = int(tables[step][teacher_state])
            disagreement += int(model_action != teacher_action)
            switching_labels += int(teacher_action != env.current_action)
            length = min(step + 1, CONTEXT_LEN)
            samples.append({
                "states": pad_window(states, (CONTEXT_LEN, 58), np.float32),
                "actions": pad_window(action_tokens, (CONTEXT_LEN,), np.int64, -1),
                "returns_to_go": pad_window(rtgs, (CONTEXT_LEN, 1), np.float32),
                "intents": np.repeat(intent[None, :], CONTEXT_LEN, axis=0).astype(np.float32),
                "task_ids": np.full((CONTEXT_LEN,), 2, dtype=np.int64),
                "timesteps": pad_window(range(step + 1), (CONTEXT_LEN,), np.int64),
                "attention_mask": np.concatenate([
                    np.zeros(CONTEXT_LEN - length, dtype=np.bool_), np.ones(length, dtype=np.bool_),
                ]),
                "target_actions": np.concatenate([
                    np.full(CONTEXT_LEN - 1, -1, dtype=np.int64),
                    np.asarray([teacher_action], dtype=np.int64),
                ]),
                "loss_mask": np.concatenate([
                    np.zeros(CONTEXT_LEN - 1, dtype=np.bool_), np.ones(1, dtype=np.bool_),
                ]),
                "loss_weights": np.concatenate([
                    np.ones(CONTEXT_LEN - 1, dtype=np.float32),
                    np.asarray([4.0 if teacher_action != env.current_action else 1.0], dtype=np.float32),
                ]),
            })
            _, reward, terminated, truncated, _ = env.step(int(model_action))
            actions.append(int(model_action))
            desired -= float(reward)
            if terminated or truncated:
                break
        print(f"  corrective episode {episode_number + 1}/{len(specs)}", flush=True)
    n = max(len(samples), 1)
    return samples, {
        "n_samples": len(samples), "teacher_disagreement_rate": disagreement / n,
        "teacher_switch_label_rate": switching_labels / n,
    }


def fine_tune(
    model: IntentConditionedDT, samples: Sequence[Dict[str, np.ndarray]], seed: int,
) -> IntentConditionedDT:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = deepcopy(model).to(device)
    loader = DataLoader(
        CorrectiveDataset(samples), batch_size=128, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    history = []
    for epoch in range(5):
        model.train(); losses = []
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model.compute_loss(batch)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            losses.append(float(loss.item()))
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses))})
        print(f"  corrective fine-tune seed={seed} epoch={epoch + 1} loss={np.mean(losses):.4f}", flush=True)
    path = os.path.join(OUTPUT, "checkpoints", f"ICDT-OracleCorrective_seed{seed}.pth")
    model.save_checkpoint(
        path, seed=seed, history=history, evidence_tier="oracle_assisted_development_upper_bound",
    )
    return model


def main() -> None:
    os.makedirs(OUTPUT, exist_ok=True)
    write_json(os.path.join(OUTPUT, "EXPERIMENT_CONTRACT.json"), {
        "evidence_tier": "oracle_assisted_development_upper_bound_not_deployable",
        "teacher": "dynamic_programming_future_knowledge",
        "teacher_use": "labels learner-reached states in training environments only",
        "holdout_teacher_access": False,
        "claim_boundary": "diagnoses closed-loop covariate shift; not paper efficacy evidence",
    })
    stats = NormalizationStats.load(os.path.join(RUN_DIR, "artifacts", "normalization_stats.json"))
    train = expert_subset(V2DataGenerator.load_episodes_from_dir(os.path.join(RUN_DIR, "data", "train")))
    target = 256.0394850546726
    specs = episode_specs(train, limit=15)
    all_rows = []
    collection_reports = []
    for seed in MODEL_SEEDS:
        baseline, _ = IntentConditionedDT.load_checkpoint(
            os.path.join(RUN_DIR, "checkpoints", f"ICDT-expert-last_seed{seed}.pth"),
            map_location="cpu",
        )
        samples, report = collect_corrective_samples(baseline, specs, stats, target, "cpu")
        report["seed"] = seed; collection_reports.append(report)
        model = fine_tune(baseline, samples, seed)
        config = base_config()
        factories = observed_rules(seed, config)
        factories = {
            "Hysteresis": factories["Hysteresis"],
            "DP-Oracle": factories["DP-Oracle"],
            "ICDT-OracleCorrective": lambda spec, model=model: DTPolicyWrapper(
                model, stats, target, device="cpu",
            ),
        }
        result = evaluate_suite(
            factories, holdout_specs(20), config,
            os.path.join(OUTPUT, "holdout", f"seed{seed}"), seed=seed,
            env_overrides_by_scenario={SCENARIO: scenario_overrides(SCENARIO)},
        )
        all_rows += result["rows"]
    export_results(all_rows, os.path.join(OUTPUT, "holdout", "combined"))
    write_json(os.path.join(OUTPUT, "collection_report.json"), collection_reports)
    write_json(os.path.join(OUTPUT, "holdout", "paired_bootstrap.json"), paired_bootstrap(all_rows))
    write_json(os.path.join(OUTPUT, "run_status.json"), {
        "status": "complete", "completed_at": time.time(), "n_rows": len(all_rows),
        "model_seeds": list(MODEL_SEEDS), "collection": collection_reports,
    })


if __name__ == "__main__":
    main()
