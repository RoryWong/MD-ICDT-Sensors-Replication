#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Canonical paper experiment runner (closed_loop_service_v3_20260930).

This is the only experiment entry point intended for new paper evidence.  Old
``_run_*`` scripts target legacy Oracle/52-D schemas and are not imported here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_BASE_DIR)
_SIM_DIR = os.path.join(_ROOT, "maritime_sim_V6")
if _SIM_DIR in sys.path:
    sys.path.remove(_SIM_DIR)
sys.path.insert(0, _SIM_DIR)

from baselines import (
    LSTMBaseline, MLPBaseline, XGBoostBaseline, build_lstm_windows,
)
from evaluate_v2 import (
    BehaviorPolicyWrapper, CQLPolicyWrapper, DPOraclePolicy, DTPolicyWrapper,
    EpisodeSpec, LSTMPolicyWrapper, MLPPolicyWrapper, OnlineRLPolicyWrapper,
    SafetyShieldPolicy, StayPolicy, evaluate_suite, export_results,
)
from generate_v2_data import (
    INTENT_DIM, OBS_DIM, SCHEMA_VERSION, V2DataGenerator,
    episodes_to_training_arrays, sample_continuous_intent,
)
from handover_env import DEFAULT_HANDOVER_DELAY_STEPS, HandoverEnvConfig
from model_cql import CQLAgent
from model_icdt import IntentConditionedDT
from online_env_v2 import ClosedLoopOnlineEnv
from reward_function import ServiceType
from statistics_v2 import compare_policies, compare_policies_by_seed, export_statistics
from v2_dataset import (
    NormalizationStats, SequenceDataset, TransitionDataset,
    assert_disjoint_splits, select_target_return_from_validation,
)
from paper_scenarios_v24 import (
    SCENARIO_PRESETS, TEST_SCENARIO_MIX, TRAIN_SCENARIO_MIX,
    experiment_scenario_contract, scenario_overrides,
)


@dataclass
class ExperimentConfig:
    mode: str = "formal"
    run_name: str = "paper_closed_loop_v22"
    output_root: str = ""
    step_s: float = 2.0
    episode_duration_s: float = 1800.0
    min_dwell_steps: int = 5
    lambda_handover: float = 0.10
    lambda_outage: float = 0.15
    handover_delay_multiplier: float = 2.0
    n_train_episodes: int = 60
    n_val_episodes: int = 15
    n_test_episodes: int = 25
    n_ood_episodes: int = 10
    model_seeds: Tuple[int, ...] = (0, 7, 42, 123, 456)
    train_base_seed: int = 10000
    val_base_seed: int = 30000
    test_base_seed: int = 50000
    ood_base_seed: int = 70000
    context_len: int = 20
    batch_size: int = 128
    dt_hidden_dim: int = 128
    dt_layers: int = 3
    dt_heads: int = 4
    dt_ffn_dim: int = 512
    dt_epochs: int = 20
    dt_early_stopping_patience: int = 3
    dt_lr: float = 3e-4
    mlp_epochs: int = 25
    lstm_epochs: int = 20
    tree_estimators: int = 250
    cql_epochs: int = 20
    cql_hidden_dim: int = 256
    online_episodes: int = 200
    include_online: bool = True
    held_out_service: str = "safety_message"
    device: str = "auto"
    evaluation_device: str = "cpu"
    resume_existing: bool = False
    intent_sampling: str = "continuous"
    intent_interpolation_max: float = 0.45
    handover_intent_min: float = 0.25
    handover_intent_max: float = 0.75
    dynamic_intent_probability: float = 0.35
    oracle_episode_fraction: float = 0.15
    train_scenario_mix: Dict[str, float] = field(
        default_factory=lambda: dict(TRAIN_SCENARIO_MIX)
    )
    test_scenario_mix: Dict[str, float] = field(
        default_factory=lambda: dict(TEST_SCENARIO_MIX)
    )

    def resolved_output(self) -> str:
        root = self.output_root or os.path.join(_BASE_DIR, "experiments_v22")
        return os.path.abspath(os.path.join(root, self.run_name))

    @classmethod
    def smoke(cls, output_root: str = "", include_online: bool = False) -> "ExperimentConfig":
        return cls(
            mode="smoke", run_name="smoke_closed_loop_v22", output_root=output_root,
            episode_duration_s=40.0, n_train_episodes=5, n_val_episodes=5,
            n_test_episodes=5, n_ood_episodes=2, model_seeds=(0,), context_len=4,
            batch_size=16, dt_hidden_dim=32, dt_layers=1, dt_heads=4,
            dt_ffn_dim=64, dt_epochs=1, mlp_epochs=1, lstm_epochs=1,
            tree_estimators=10, cql_epochs=1, cql_hidden_dim=32,
            online_episodes=2, include_online=include_online,
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device(config: ExperimentConfig) -> str:
    if config.device != "auto":
        return config.device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _evaluation_device(config: ExperimentConfig) -> str:
    if config.evaluation_device == "auto":
        return _device(config)
    if config.evaluation_device not in {"cpu", "cuda"}:
        raise ValueError("evaluation_device must be cpu, cuda, or auto")
    if config.evaluation_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluation requested but CUDA is unavailable")
    return config.evaluation_device


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=True)


_METRIC_STRING_FIELDS = {"policy", "service_type", "traj_type", "scenario"}
_METRIC_INT_FIELDS = {
    "episode_id", "seed", "env_seed", "traj_seed", "n_steps",
    "requested_switches", "blocked_switches", "completed_handovers",
    "failed_handovers",
}


def _read_metric_csv(path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    rows: List[Dict[str, Any]] = []
    with open(path, "r", newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            row: Dict[str, Any] = {}
            for key, value in raw.items():
                if key in _METRIC_STRING_FIELDS:
                    row[key] = value
                elif key in _METRIC_INT_FIELDS:
                    row[key] = int(float(value))
                else:
                    row[key] = float(value)
            rows.append(row)
    return rows


def _seed_cache_path(result_dir: str, seed: int) -> str:
    return os.path.join(result_dir, f"seed_{seed}_complete.json")


def _write_seed_cache(
    result_dir: str, seed: int, main_rows: List[Dict[str, Any]],
    extra_rows: List[Dict[str, Any]],
) -> None:
    _write_json(_seed_cache_path(result_dir, seed), {
        "schema_version": SCHEMA_VERSION,
        "seed": int(seed),
        "main_rows": main_rows,
        "extra_rows": extra_rows,
    })


def _load_or_recover_seed_cache(
    result_dir: str, seed: int,
) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]:
    cache_path = _seed_cache_path(result_dir, seed)
    if os.path.isfile(cache_path):
        with open(cache_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("schema_version") != SCHEMA_VERSION or payload.get("seed") != seed:
            raise RuntimeError(f"Incompatible seed cache: {cache_path}")
        return list(payload["main_rows"]), list(payload["extra_rows"])

    main_path = os.path.join(result_dir, f"main_seed{seed}", "per_episode.csv")
    extra_dirs = (
        f"loso_seed{seed}", f"ood_incident_seed{seed}",
        f"model_ablation_seed{seed}", f"environment_ablation_seed{seed}",
        f"sensitivity_seed{seed}", f"maritime_target_seed{seed}",
        f"temporal_ablation_seed{seed}",
    )
    extra_paths = [os.path.join(result_dir, name, "per_episode.csv") for name in extra_dirs]
    if not os.path.isfile(main_path) or not all(os.path.isfile(path) for path in extra_paths):
        return None
    main_rows = _read_metric_csv(main_path)
    extra_rows = [row for path in extra_paths for row in _read_metric_csv(path)]
    if not main_rows or not extra_rows:
        return None
    if {row["seed"] for row in main_rows + extra_rows} != {seed}:
        raise RuntimeError(f"Seed export contamination detected for seed {seed}")
    _write_seed_cache(result_dir, seed, main_rows, extra_rows)
    return main_rows, extra_rows


def _manifest_valid(path: str, expected_episodes: int, base_seed: int,
                    config: ExperimentConfig, scenario_mix: Dict[str, float]) -> bool:
    if not os.path.isfile(path):
        return False
    with open(path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    expected = (
        manifest.get("schema_version") == SCHEMA_VERSION
        and manifest.get("n_episodes") == expected_episodes
        and manifest.get("base_seed") == base_seed
        and float(manifest.get("config", {}).get("episode_duration_s", -1)) == config.episode_duration_s
        and float(manifest.get("config", {}).get("step_s", -1)) == config.step_s
        and bool(manifest.get("config", {}).get("dynamic_network_conditions", False))
        and int(manifest.get("config", {}).get("min_dwell_steps", -1)) == config.min_dwell_steps
        and float(manifest.get("config", {}).get("lambda_handover", -1)) == config.lambda_handover
        and float(manifest.get("config", {}).get("lambda_outage", -1)) == config.lambda_outage
        and float(manifest.get("config", {}).get("handover_delay_multiplier", -1)) == config.handover_delay_multiplier
        and manifest.get("config", {}).get("intent_sampling") == config.intent_sampling
        and float(manifest.get("config", {}).get("intent_interpolation_max", -1)) == config.intent_interpolation_max
        and list(manifest.get("config", {}).get("handover_intent_range", []))
        == [config.handover_intent_min, config.handover_intent_max]
        and manifest.get("config", {}).get("scenario_mix")
        == scenario_mix
        and float(manifest.get("config", {}).get("dynamic_intent_probability", -1))
        == config.dynamic_intent_probability
        and float(manifest.get("config", {}).get("oracle_episode_fraction", -1))
        == config.oracle_episode_fraction
    )
    if not expected:
        raise RuntimeError(f"Existing split has incompatible manifest: {path}")
    return True


def prepare_data(config: ExperimentConfig, run_dir: str):
    data_root = os.path.join(run_dir, "data")
    definitions = {
        "train": (config.n_train_episodes, config.train_base_seed),
        "val": (config.n_val_episodes, config.val_base_seed),
        "test": (config.n_test_episodes, config.test_base_seed),
    }
    paths: Dict[str, str] = {}
    for split, (count, base_seed) in definitions.items():
        scenario_mix = (
            config.test_scenario_mix if split == "test" else config.train_scenario_mix
        )
        generator = V2DataGenerator(
            step_s=config.step_s, episode_duration_s=config.episode_duration_s,
            min_dwell_steps=config.min_dwell_steps,
            lambda_handover=config.lambda_handover,
            lambda_outage=config.lambda_outage,
            observation_noise=True, measurement_delay_steps=1, handover_outage=True,
            handover_delay_multiplier=config.handover_delay_multiplier,
            intent_sampling=config.intent_sampling,
            intent_interpolation_max=config.intent_interpolation_max,
            handover_intent_min=config.handover_intent_min,
            handover_intent_max=config.handover_intent_max,
            scenario_mix=scenario_mix,
            dynamic_intent_probability=config.dynamic_intent_probability,
            oracle_episode_fraction=config.oracle_episode_fraction,
        )
        path = os.path.join(data_root, split)
        manifest_path = os.path.join(path, "manifest.json")
        if not _manifest_valid(manifest_path, count, base_seed, config, scenario_mix):
            os.makedirs(path, exist_ok=True)
            generator.generate_episodes(count, base_seed=base_seed, output_dir=path)
        paths[split] = path
    episodes = {name: V2DataGenerator.load_episodes_from_dir(path) for name, path in paths.items()}
    assert_disjoint_splits(episodes["train"], episodes["val"], episodes["test"])
    stats = NormalizationStats.fit(episodes["train"], source_split="train")
    stats_path = os.path.join(run_dir, "artifacts", "normalization_stats.json")
    stats.save(stats_path)
    return episodes, stats, stats_path


def _normalized_arrays(episodes, stats: NormalizationStats) -> Dict[str, Any]:
    arrays = episodes_to_training_arrays(episodes)
    arrays["X"] = arrays["X"].copy()
    arrays["X"][:, :OBS_DIM] = stats.normalize_states(arrays["X"][:, :OBS_DIM])
    normalized_sequences = []
    for sequence in arrays["X_seq"]:
        values = sequence.copy()
        values[:, :OBS_DIM] = stats.normalize_states(values[:, :OBS_DIM])
        normalized_sequences.append(values)
    arrays["X_seq"] = normalized_sequences
    return arrays


def _move(batch: Dict[str, torch.Tensor], device: str) -> Dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def train_dt(
    name: str, train_episodes, val_episodes, stats: NormalizationStats,
    stats_path: str, config: ExperimentConfig, seed: int,
    intent_mode: str, encoder_type: str, checkpoint_dir: str,
) -> IntentConditionedDT:
    set_seed(seed)
    device = _device(config)
    model = IntentConditionedDT(
        hidden_dim=config.dt_hidden_dim, num_layers=config.dt_layers,
        num_heads=config.dt_heads, ffn_dim=config.dt_ffn_dim,
        context_len=config.context_len, intent_mode=intent_mode,
        encoder_type=encoder_type, normalization_path=os.path.abspath(stats_path),
    ).to(device)
    train_loader = DataLoader(
        SequenceDataset(train_episodes, stats, config.context_len),
        batch_size=config.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        SequenceDataset(val_episodes, stats, config.context_len),
        batch_size=config.batch_size, shuffle=False,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.dt_lr, weight_decay=1e-4)
    if config.dt_early_stopping_patience < 1:
        raise ValueError("dt_early_stopping_patience must be positive")
    history, best_loss, best_state = [], float("inf"), None
    epochs_without_improvement = 0
    for epoch in range(config.dt_epochs):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = _move(batch, device)
            loss = model.compute_loss(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))
        model.eval()
        with torch.no_grad():
            val_losses = [float(model.compute_loss(_move(batch, device)).item()) for batch in val_loader]
        val_loss = float(np.mean(val_losses))
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(train_losses)), "val_loss": val_loss})
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        print(
            f"  {name} epoch {epoch + 1}/{config.dt_epochs}: "
            f"train={history[-1]['train_loss']:.4f}, val={val_loss:.4f}, "
            f"best={best_loss:.4f}",
            flush=True,
        )
        if epochs_without_improvement >= config.dt_early_stopping_patience:
            print(
                f"  {name} early-stopped after {epoch + 1} epochs "
                f"(patience={config.dt_early_stopping_patience})",
                flush=True,
            )
            break
    if best_state is None:
        raise RuntimeError(f"{name} produced no checkpoint")
    model.load_state_dict(best_state)
    path = os.path.join(checkpoint_dir, f"{name}_seed{seed}.pth")
    model.save_checkpoint(
        path, seed=seed, best_val_loss=best_loss, history=history,
        stopped_epoch=len(history),
        early_stopping_patience=config.dt_early_stopping_patience,
    )
    _write_json(os.path.join(checkpoint_dir, f"{name}_seed{seed}_history.json"), history)
    return model


def train_supervised(
    train_episodes, stats: NormalizationStats, config: ExperimentConfig,
    seed: int, checkpoint_dir: str,
) -> Dict[str, Any]:
    mlp_path = os.path.join(checkpoint_dir, f"MLP_seed{seed}.pth")
    lstm_path = os.path.join(checkpoint_dir, f"LSTM_seed{seed}.pth")
    tree_path = os.path.join(checkpoint_dir, f"TreeBC_seed{seed}.joblib")
    if config.resume_existing and all(
        os.path.isfile(path) for path in (mlp_path, lstm_path, tree_path)
    ):
        device = _device(config)
        mlp_payload = torch.load(mlp_path, map_location=device, weights_only=False)
        lstm_payload = torch.load(lstm_path, map_location=device, weights_only=False)
        tree_payload = joblib.load(tree_path)
        expected_input_dim = OBS_DIM + INTENT_DIM
        for name, payload in (
            ("MLP", mlp_payload), ("LSTM", lstm_payload),
            ("Tree-BC", tree_payload),
        ):
            if payload.get("schema_version") != SCHEMA_VERSION:
                raise RuntimeError(f"Refusing incompatible {name} checkpoint schema")
            if int(payload.get("seed", -1)) != seed:
                raise RuntimeError(f"Refusing cross-seed {name} checkpoint")
        if int(mlp_payload.get("input_dim", -1)) != expected_input_dim:
            raise RuntimeError("Refusing incompatible MLP input dimension")
        if int(lstm_payload.get("input_dim", -1)) != expected_input_dim:
            raise RuntimeError("Refusing incompatible LSTM input dimension")
        if int(lstm_payload.get("context_len", -1)) != config.context_len:
            raise RuntimeError("Refusing incompatible LSTM context length")

        mlp = MLPBaseline(
            input_dim=expected_input_dim, hidden_dims=[256, 256],
            epochs=config.mlp_epochs, batch_size=config.batch_size, device=device,
        )
        mlp.model.load_state_dict(mlp_payload["state_dict"])
        mlp.is_fitted = True
        lstm = LSTMBaseline(
            input_dim=expected_input_dim, hidden_dim=128, num_layers=2,
            seq_len=config.context_len, epochs=config.lstm_epochs,
            batch_size=min(config.batch_size, 64), device=device,
        )
        lstm.model.load_state_dict(lstm_payload["state_dict"])
        lstm.is_fitted = True
        tree = tree_payload["model"]
        print(f"  Resumed MLP/LSTM/Tree-BC for seed {seed}", flush=True)
        return {"MLP": mlp, "LSTM": lstm, "Tree-BC": tree}

    set_seed(seed)
    arrays = _normalized_arrays(train_episodes, stats)
    mlp = MLPBaseline(
        input_dim=OBS_DIM + INTENT_DIM, hidden_dims=[256, 256],
        epochs=config.mlp_epochs, batch_size=config.batch_size,
        device=_device(config),
    ).fit(arrays["X"], arrays["y"])
    torch.save({
        "schema_version": SCHEMA_VERSION, "state_dict": mlp.model.state_dict(),
        "input_dim": OBS_DIM + INTENT_DIM, "seed": seed,
    }, mlp_path)

    windows, targets = build_lstm_windows(
        arrays["X_seq"], arrays["y_seq"], context_len=config.context_len,
    )
    lstm = LSTMBaseline(
        input_dim=OBS_DIM + INTENT_DIM, hidden_dim=128, num_layers=2,
        seq_len=config.context_len, epochs=config.lstm_epochs,
        batch_size=min(config.batch_size, 64), device=_device(config),
    ).fit(windows, targets)
    torch.save({
        "schema_version": SCHEMA_VERSION, "state_dict": lstm.model.state_dict(),
        "input_dim": OBS_DIM + INTENT_DIM, "context_len": config.context_len, "seed": seed,
    }, lstm_path)

    tree = XGBoostBaseline(
        input_dim=OBS_DIM + INTENT_DIM, n_estimators=config.tree_estimators,
        max_depth=8, seed=seed,
    ).fit(arrays["X"], arrays["y"])
    joblib.dump({"schema_version": SCHEMA_VERSION, "model": tree, "seed": seed},
                tree_path)
    return {"MLP": mlp, "LSTM": lstm, "Tree-BC": tree}


def train_cql(
    train_episodes, stats: NormalizationStats, stats_path: str,
    config: ExperimentConfig, seed: int, checkpoint_dir: str,
) -> CQLAgent:
    checkpoint_path = os.path.join(checkpoint_dir, f"CQL_seed{seed}.pth")
    if config.resume_existing and os.path.isfile(checkpoint_path):
        agent, metadata = CQLAgent.load_checkpoint(
            checkpoint_path, map_location=_device(config),
        )
        if int(metadata.get("seed", -1)) != seed:
            raise RuntimeError("Refusing cross-seed CQL checkpoint")
        if agent.hidden_dim != config.cql_hidden_dim:
            raise RuntimeError("Refusing incompatible CQL hidden dimension")
        print(f"  Resumed CQL from {checkpoint_path}", flush=True)
        return agent
    set_seed(seed)
    agent = CQLAgent(
        hidden_dim=config.cql_hidden_dim, device=_device(config),
        normalization_path=os.path.abspath(stats_path),
    )
    loader = DataLoader(
        TransitionDataset(train_episodes, stats), batch_size=config.batch_size,
        shuffle=True, generator=torch.Generator().manual_seed(seed),
    )
    history = []
    for epoch in range(config.cql_epochs):
        metrics = [agent.train_step(batch) for batch in loader]
        history.append({
            "epoch": epoch + 1,
            **{key: float(np.mean([row[key] for row in metrics])) for key in metrics[0]},
        })
    agent.save_checkpoint(
        checkpoint_path, seed=seed, history=history,
    )
    return agent


def _episode_specs(episodes, scenario: str = "in_distribution") -> List[EpisodeSpec]:
    specs = []
    for index, episode in enumerate(episodes):
        if not episode:
            continue
        row = episode[0]
        specs.append(EpisodeSpec(
            episode_id=index, env_seed=row.env_seed, traj_seed=row.traj_seed,
            service_type=row.service_type, traj_type=row.traj_type,
            scenario=(row.scenario if scenario == "in_distribution" else scenario),
            intent=tuple(float(value) for value in row.intent),
            intent_schedule=tuple(
                (record.step, tuple(float(value) for value in record.intent))
                for record_index, record in enumerate(episode)
                if record_index == 0 or not np.allclose(record.intent, episode[record_index - 1].intent)
            ),
        ))
    return specs


def train_online_models(
    train_episodes, stats: NormalizationStats, base_config: HandoverEnvConfig,
    config: ExperimentConfig, seed: int, checkpoint_dir: str,
) -> Dict[str, Any]:
    from benchmarks.baselines.online_rl.dqn import DQNAgent, train_dqn
    from benchmarks.baselines.online_rl.ppo import PPOAgent, train_ppo
    specs = _episode_specs(train_episodes, scenario="online_train")
    env = ClosedLoopOnlineEnv(specs, base_config, stats)
    set_seed(seed)
    dqn = DQNAgent(
        state_dim=OBS_DIM, num_actions=5, hidden_dims=(256, 256),
        batch_size=min(config.batch_size, 64), use_service_type=True,
        device=_device(config), epsilon_decay=0.995 if config.mode == "smoke" else 0.9995,
    )
    dqn_history = train_dqn(
        dqn, env, num_episodes=config.online_episodes,
        eval_interval=config.online_episodes + 1, verbose=False,
    )
    dqn.save(os.path.join(checkpoint_dir, f"DQN_seed{seed}.pth"))
    _write_json(os.path.join(checkpoint_dir, f"DQN_seed{seed}_history.json"), dqn_history)

    env = ClosedLoopOnlineEnv(specs, base_config, stats)
    set_seed(seed)
    ppo = PPOAgent(
        state_dim=OBS_DIM, num_actions=5, hidden_dims=(256, 256),
        batch_size=min(config.batch_size, 64), horizon=256,
        update_epochs=2 if config.mode == "smoke" else 10,
        use_service_type=True, device=_device(config),
    )
    ppo_history = train_ppo(
        ppo, env, num_episodes=config.online_episodes,
        eval_interval=config.online_episodes + 1, verbose=False,
    )
    ppo.save(os.path.join(checkpoint_dir, f"PPO_seed{seed}.pth"))
    _write_json(os.path.join(checkpoint_dir, f"PPO_seed{seed}_history.json"), ppo_history)
    return {"DQN": dqn, "PPO": ppo}


def _validation_targets(val_episodes, quantile: float = 0.75) -> Dict[str, float]:
    targets = {}
    services = sorted({ep[0].service_type for ep in val_episodes if ep})
    for service in services:
        subset = [ep for ep in val_episodes if ep and ep[0].service_type == service]
        targets[service] = select_target_return_from_validation(subset, quantile)
    targets["__global__"] = select_target_return_from_validation(val_episodes, quantile)
    return targets


def calibrate_target_return_on_validation(
    model: Any, val_episodes, stats: NormalizationStats,
    config: ExperimentConfig, base_config: HandoverEnvConfig,
    seed: int, result_dir: str,
) -> Dict[str, float]:
    """Choose the initial RTG quantile by closed-loop validation only."""
    candidates = (0.50, 0.90) if config.mode == "smoke" else (0.50, 0.75, 0.90, 0.95)
    specs = _episode_specs(val_episodes)
    rows: List[Dict[str, Any]] = []
    summaries = []
    for quantile in candidates:
        targets = _validation_targets(val_episodes, quantile)
        name = f"ICDT-TargetQ{quantile:.2f}"
        result = evaluate_suite(
            {name: lambda spec, targets=targets: DTPolicyWrapper(
                model, stats, targets.get(spec.service_type, targets["__global__"]),
                device=_evaluation_device(config),
            )},
            specs, base_config,
            os.path.join(result_dir, f"target_calibration_seed{seed}_q{quantile:.2f}"),
            seed=seed,
            env_overrides_by_scenario={
                name: scenario_overrides(name) for name in SCENARIO_PRESETS
            },
        )
        candidate_rows = result["rows"]
        rows += candidate_rows
        summaries.append({
            "quantile": quantile,
            "mean_total_return": float(np.mean([row["total_return"] for row in candidate_rows])),
            "mean_qos_satisfaction": float(np.mean([
                row["qos_satisfaction_rate"] for row in candidate_rows
            ])),
            "mean_hard_violation": float(np.mean([
                row["hard_violation_rate"] for row in candidate_rows
            ])),
        })
    selected = max(summaries, key=lambda row: row["mean_total_return"])
    payload = {
        "selection_split": "validation_only",
        "selection_metric": "mean_closed_loop_total_return",
        "selected_quantile": selected["quantile"],
        "candidates": summaries,
    }
    _write_json(
        os.path.join(result_dir, f"target_calibration_seed{seed}.json"), payload,
    )
    return _validation_targets(val_episodes, float(selected["quantile"]))


def _scaled_handover_delays(multiplier: float) -> Dict[str, Dict[str, int]]:
    return {
        source: {
            target: (0 if source == target else max(1, int(math.ceil(value * multiplier))))
            for target, value in targets.items()
        }
        for source, targets in DEFAULT_HANDOVER_DELAY_STEPS.items()
    }


def _rule_factories(seed: int, base_config: HandoverEnvConfig):
    from behavior_policies import (
        HysteresisPolicy, MyopicGreedyPolicy, QoSGreedyPolicy, RandomPolicy,
        SNRGreedyPolicy, TOPSISHysteresisPolicy, TOPSISPolicy,
    )
    return {
        "Random": lambda spec: BehaviorPolicyWrapper(RandomPolicy(seed + spec.env_seed)),
        "Myopic-Greedy": lambda spec: BehaviorPolicyWrapper(
            MyopicGreedyPolicy(
                ServiceType(spec.service_type), epsilon=0.0,
                seed=seed + spec.env_seed, intent_vector=spec.intent,
                qos_source="observed",
            )
        ),
        "QoS-Greedy": lambda spec: BehaviorPolicyWrapper(
            QoSGreedyPolicy(
                ServiceType(spec.service_type), seed=seed + spec.env_seed,
                intent_vector=spec.intent, qos_source="observed",
            )
        ),
        "Hysteresis": lambda spec: BehaviorPolicyWrapper(
            HysteresisPolicy(
                ServiceType(spec.service_type), seed=seed + spec.env_seed,
                intent_vector=spec.intent, qos_source="observed",
            )
        ),
        "TOPSIS": lambda spec: BehaviorPolicyWrapper(
            TOPSISPolicy(
                ServiceType(spec.service_type), seed=seed + spec.env_seed,
                intent_vector=spec.intent, qos_source="observed",
            )
        ),
        "TOPSIS-Hysteresis": lambda spec: BehaviorPolicyWrapper(
            TOPSISHysteresisPolicy(
                ServiceType(spec.service_type), seed=seed + spec.env_seed,
                intent_vector=spec.intent, qos_source="observed",
            )
        ),
        "SNR-Max": lambda spec: BehaviorPolicyWrapper(SNRGreedyPolicy(
            seed + spec.env_seed, qos_source="observed",
        )),
        "FullState-Myopic-Oracle": lambda spec: BehaviorPolicyWrapper(
            MyopicGreedyPolicy(
                ServiceType(spec.service_type), epsilon=0.0,
                seed=seed + spec.env_seed, intent_vector=spec.intent,
                qos_source="true",
            )
        ),
        "FullState-Hysteresis-Oracle": lambda spec: BehaviorPolicyWrapper(
            HysteresisPolicy(
                ServiceType(spec.service_type), seed=seed + spec.env_seed,
                intent_vector=spec.intent, qos_source="true",
            )
        ),
        "Stay": lambda spec: StayPolicy(),
        "DP-Oracle": lambda spec: DPOraclePolicy(base_config, spec),
    }


def _learned_factories(
    models: Dict[str, Any], stats: NormalizationStats,
    targets: Dict[str, float], device: str, config: ExperimentConfig,
) -> Dict[str, Any]:
    factories: Dict[str, Any] = {}
    for name in ("ICDT", "Vanilla-DT", "ICDT-Categorical", "ICDT-NoIntent", "ICDT-Flat"):
        if name in models:
            model = models[name]
            factories[name] = lambda spec, model=model: DTPolicyWrapper(
                model, stats, targets.get(spec.service_type, targets["__global__"]), device=device,
            )
    if "MLP" in models:
        factories["MLP-BC"] = lambda spec: MLPPolicyWrapper(models["MLP"], stats)
    if "LSTM" in models:
        factories["LSTM-BC"] = lambda spec: LSTMPolicyWrapper(models["LSTM"], stats, config.context_len)
    if "Tree-BC" in models:
        factories["Tree-BC"] = lambda spec: MLPPolicyWrapper(models["Tree-BC"], stats)
    if "CQL" in models:
        factories["CQL"] = lambda spec: CQLPolicyWrapper(models["CQL"], stats)
    if "DQN" in models:
        factories["DQN"] = lambda spec: OnlineRLPolicyWrapper(models["DQN"], stats, "dqn")
    if "PPO" in models:
        factories["PPO"] = lambda spec: OnlineRLPolicyWrapper(models["PPO"], stats, "ppo")
    return factories


def _hybrid_factory(model: Any, stats: NormalizationStats, targets: Dict[str, float],
                    device: str, seed: int):
    """ICDT proposal plus an observed-only hysteresis safety fallback."""
    from behavior_policies import HysteresisPolicy

    def factory(spec: EpisodeSpec):
        proposal = DTPolicyWrapper(
            model, stats, targets.get(spec.service_type, targets["__global__"]),
            device=device,
        )
        fallback = BehaviorPolicyWrapper(HysteresisPolicy(
            ServiceType(spec.service_type), seed=seed + spec.env_seed,
            intent_vector=spec.intent, qos_source="observed",
        ))
        return SafetyShieldPolicy(proposal, fallback, max_fresh_age_steps=4)

    return factory


def train_all_for_seed(
    train_episodes, val_episodes, stats, stats_path, config, seed, checkpoint_dir,
    base_config,
) -> Dict[str, Any]:
    models: Dict[str, Any] = {}
    variants = {
        "ICDT": ("continuous", "grouped"),
        "Vanilla-DT": ("none", "flat"),
        "ICDT-Categorical": ("categorical", "grouped"),
        "ICDT-NoIntent": ("none", "grouped"),
        "ICDT-Flat": ("continuous", "flat"),
    }
    for name, (intent_mode, encoder_type) in variants.items():
        checkpoint_path = os.path.join(checkpoint_dir, f"{name}_seed{seed}.pth")
        if config.resume_existing and os.path.isfile(checkpoint_path):
            model, _ = IntentConditionedDT.load_checkpoint(
                checkpoint_path, map_location=_device(config),
            )
            expected = (intent_mode, encoder_type, config.context_len)
            actual = (model.intent_mode, model.encoder_type, model.context_len)
            if actual != expected:
                raise RuntimeError(
                    f"Refusing incompatible resume checkpoint {checkpoint_path}: "
                    f"expected {expected}, got {actual}"
                )
            models[name] = model.to(_device(config))
            print(f"  Resumed {name} from {checkpoint_path}")
        else:
            models[name] = train_dt(
                name, train_episodes, val_episodes, stats, stats_path, config, seed,
                intent_mode, encoder_type, checkpoint_dir,
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    models.update(train_supervised(train_episodes, stats, config, seed, checkpoint_dir))
    models["CQL"] = train_cql(
        train_episodes, stats, stats_path, config, seed, checkpoint_dir,
    )
    if config.include_online:
        models.update(train_online_models(
            train_episodes, stats, base_config, config, seed, checkpoint_dir,
        ))
    return models


def run_loso(
    seed: int, train_episodes, val_episodes, test_episodes, stats, stats_path,
    config, checkpoint_dir, result_dir, base_config,
) -> List[Dict[str, Any]]:
    held = config.held_out_service
    train_subset = [ep for ep in train_episodes if ep and ep[0].service_type != held]
    val_subset = [ep for ep in val_episodes if ep and ep[0].service_type != held]
    test_subset = [ep for ep in test_episodes if ep and ep[0].service_type == held]
    if not train_subset or not val_subset or not test_subset:
        raise RuntimeError(f"LOSO split for {held} is empty; increase split episode counts")
    loso_specs = {
        "ICDT-LOSO": ("continuous", "grouped"),
        "Categorical-LOSO": ("categorical", "grouped"),
    }
    loso_models: Dict[str, IntentConditionedDT] = {}
    for name, (intent_mode, encoder_type) in loso_specs.items():
        checkpoint_path = os.path.join(checkpoint_dir, f"{name}_seed{seed}.pth")
        if config.resume_existing and os.path.isfile(checkpoint_path):
            model, _ = IntentConditionedDT.load_checkpoint(
                checkpoint_path, map_location=_device(config),
            )
            expected = (intent_mode, encoder_type, config.context_len)
            actual = (model.intent_mode, model.encoder_type, model.context_len)
            if actual != expected:
                raise RuntimeError(
                    f"Refusing incompatible LOSO checkpoint {checkpoint_path}: "
                    f"expected {expected}, got {actual}"
                )
            loso_models[name] = model.to(_device(config))
            print(f"  Resumed {name} from {checkpoint_path}", flush=True)
        else:
            loso_models[name] = train_dt(
                name, train_subset, val_subset, stats, stats_path, config, seed,
                intent_mode, encoder_type, checkpoint_dir,
            )
    continuous = loso_models["ICDT-LOSO"]
    categorical = loso_models["Categorical-LOSO"]
    target = select_target_return_from_validation(val_subset, 0.75)
    specs = _episode_specs(test_subset, scenario=f"unseen_service_{held}")
    factories = {
        "ICDT-LOSO": lambda spec: DTPolicyWrapper(
            continuous, stats, target, _evaluation_device(config),
        ),
        "Categorical-LOSO": lambda spec: DTPolicyWrapper(
            categorical, stats, target, _evaluation_device(config),
        ),
        "DP-Oracle": lambda spec: DPOraclePolicy(base_config, spec),
    }
    result = evaluate_suite(
        factories, specs, base_config, os.path.join(result_dir, f"loso_seed{seed}"), seed=seed,
    )
    return result["rows"]


def run_ood_and_environment_tests(
    seed: int, models: Dict[str, Any], stats: NormalizationStats,
    targets: Dict[str, float], config: ExperimentConfig, result_dir: str,
    base_config: HandoverEnvConfig,
) -> List[Dict[str, Any]]:
    services = list(ServiceType)
    specs = [
        EpisodeSpec(
            episode_id=i, env_seed=config.ood_base_seed + i * 100 + 1,
            traj_seed=config.ood_base_seed + i * 100 + 50001,
            service_type=services[i % len(services)].value,
            traj_type="C", scenario="incident_trajectory_C",
            intent=tuple(sample_continuous_intent(
                services[i % len(services)], config.ood_base_seed + i * 100 + 90001,
                config.lambda_handover, config.intent_interpolation_max,
                (config.handover_intent_min, config.handover_intent_max),
            )),
        ) for i in range(config.n_ood_episodes)
    ]
    selected = {key: models[key] for key in ("ICDT", "Vanilla-DT", "CQL") if key in models}
    factories = _learned_factories(
        selected, stats, targets, _evaluation_device(config), config,
    )
    factories.update({
        key: value for key, value in _rule_factories(seed, base_config).items()
        if key in {"Hysteresis", "QoS-Greedy", "DP-Oracle"}
    })
    rows = evaluate_suite(
        factories, specs, base_config, os.path.join(result_dir, f"ood_incident_seed{seed}"), seed=seed,
    )["rows"]

    # Model ablation uses identical paired episodes and environment.
    ablation_models = {
        key: models[key] for key in
        ("ICDT", "ICDT-Categorical", "ICDT-NoIntent", "ICDT-Flat", "Vanilla-DT")
    }
    ablation_specs = [
        EpisodeSpec(**{**asdict(spec), "scenario": "model_ablation"}) for spec in specs
    ]
    rows += evaluate_suite(
        _learned_factories(
            ablation_models, stats, targets, _evaluation_device(config), config,
        ),
        ablation_specs, base_config,
        os.path.join(result_dir, f"model_ablation_seed{seed}"), seed=seed,
    )["rows"]

    # Environment ablation is kept separate from model ablation.
    environment_conditions = {
        "full_environment": {},
        "no_handover_cost": {"lambda_handover": 0.0},
        "no_outage_penalty": {"lambda_outage": 0.0, "handover_outage": False},
        "no_handover_delay": {"handover_delay_steps": _scaled_handover_delays(0.01)},
        "no_measurement_impairment": {"measurement_delay_steps": 0, "observation_noise": False},
        "high_delay_noisy": {
            "measurement_delay_steps": 4, "observation_noise": True,
            "snr_noise_std_db": 3.0, "throughput_noise_relative": 0.15,
            "latency_noise_relative": 0.15, "plr_noise_absolute": 0.02,
        },
    }
    environment_specs = []
    for condition in environment_conditions:
        environment_specs += [
            EpisodeSpec(**{**asdict(spec), "scenario": condition}) for spec in specs
        ]
    rows += evaluate_suite(
        _learned_factories(
            {"ICDT": models["ICDT"]}, stats, targets,
            _evaluation_device(config), config,
        ),
        environment_specs, base_config,
        os.path.join(result_dir, f"environment_ablation_seed{seed}"), seed=seed,
        env_overrides_by_scenario=environment_conditions,
    )["rows"]

    # Paired sensitivity: episode and seed do not change with the parameter.
    sensitivity_conditions = {
        f"sensitivity_handover_{value:g}": {"lambda_handover": value}
        for value in (0.0, 0.05, 0.10, 0.15)
    }
    sensitivity_conditions.update({
        f"sensitivity_delay_{value}": {"measurement_delay_steps": value}
        for value in (0, 1, 2, 4)
    })
    sensitivity_specs = []
    for condition in sensitivity_conditions:
        sensitivity_specs += [
            EpisodeSpec(**{**asdict(spec), "scenario": condition}) for spec in specs
        ]
    rows += evaluate_suite(
        _learned_factories(
            {"ICDT": models["ICDT"]}, stats, targets,
            _evaluation_device(config), config,
        ),
        sensitivity_specs, base_config,
        os.path.join(result_dir, f"sensitivity_seed{seed}"), seed=seed,
        env_overrides_by_scenario=sensitivity_conditions,
    )["rows"]
    return rows


def run_maritime_target_suite(
    seed: int, models: Dict[str, Any], stats: NormalizationStats,
    targets: Dict[str, float], config: ExperimentConfig, result_dir: str,
    base_config: HandoverEnvConfig,
) -> List[Dict[str, Any]]:
    """Pre-registered target-domain, OOD, and temporal-necessity experiments."""
    services = list(ServiceType)
    scenario_names = (
        "coastal_nominal", "open_sea_variable",
        "heavy_weather_partial_obs", "compound_emergency_ood",
    )
    specs: List[EpisodeSpec] = []
    # n_ood_episodes is interpreted as the locked count *per scenario*.
    per_scenario = max(1, config.n_ood_episodes)
    episode_id = 0
    for scenario_index, scenario in enumerate(scenario_names):
        for local_index in range(per_scenario):
            service = services[(scenario_index + local_index) % len(services)]
            env_seed = config.ood_base_seed + scenario_index * 10000 + local_index * 100 + 1
            intent = sample_continuous_intent(
                service, env_seed + 90000, config.lambda_handover,
                config.intent_interpolation_max,
                (config.handover_intent_min, config.handover_intent_max),
            )
            schedule = None
            if scenario in {"heavy_weather_partial_obs", "compound_emergency_ood"}:
                emergency = sample_continuous_intent(
                    ServiceType.SAFETY_MESSAGE, env_seed + 95000,
                    config.lambda_handover, config.intent_interpolation_max,
                    (config.handover_intent_min, config.handover_intent_max),
                )
                schedule = (
                    (0, tuple(intent)),
                    (max(1, int(0.55 * config.episode_duration_s / config.step_s)), tuple(emergency)),
                )
            specs.append(EpisodeSpec(
                episode_id=episode_id, env_seed=env_seed,
                traj_seed=env_seed + 50000, service_type=service.value,
                traj_type="C" if "heavy" in scenario or "emergency" in scenario else "B",
                scenario=scenario, intent=tuple(intent), intent_schedule=schedule,
            ))
            episode_id += 1

    selected = {
        key: models[key] for key in
        ("ICDT", "Vanilla-DT", "ICDT-NoIntent", "CQL", "LSTM", "Tree-BC")
        if key in models
    }
    factories = _learned_factories(
        selected, stats, targets, _evaluation_device(config), config,
    )
    observed_rules = {
        key: value for key, value in _rule_factories(seed, base_config).items()
        if key in {
            "Myopic-Greedy", "Hysteresis", "TOPSIS-Hysteresis",
            "FullState-Hysteresis-Oracle", "DP-Oracle",
        }
    }
    factories.update(observed_rules)
    factories["ICDT-SafetyShield"] = _hybrid_factory(
        models["ICDT"], stats, targets, _evaluation_device(config), seed,
    )
    overrides = {name: scenario_overrides(name) for name in scenario_names}
    rows = evaluate_suite(
        factories, specs, base_config,
        os.path.join(result_dir, f"maritime_target_seed{seed}"), seed=seed,
        env_overrides_by_scenario=overrides,
    )["rows"]

    # Temporal-necessity ablation: same trained ICDT, only deployment history changes.
    history_specs = [
        spec for spec in specs
        if spec.scenario in {"heavy_weather_partial_obs", "compound_emergency_ood"}
    ]
    history_factories = {}
    for history in (1, 5, 10, config.context_len):
        name = f"ICDT-Context{history}"
        history_factories[name] = lambda spec, history=history: DTPolicyWrapper(
            models["ICDT"], stats,
            targets.get(spec.service_type, targets["__global__"]),
            device=_evaluation_device(config), max_history=history,
        )
    rows += evaluate_suite(
        history_factories, history_specs, base_config,
        os.path.join(result_dir, f"temporal_ablation_seed{seed}"), seed=seed,
        env_overrides_by_scenario=overrides,
    )["rows"]
    return rows


def write_reproducibility_manifest(config: ExperimentConfig, run_dir: str, stats_path: str) -> None:
    code_files = [
        os.path.join(_SIM_DIR, "handover_env.py"), os.path.join(_SIM_DIR, "reward_function.py"),
        os.path.join(_SIM_DIR, "behavior_policies.py"),
        os.path.join(_SIM_DIR, "maritime_scenarios.py"),
        os.path.join(_SIM_DIR, "dynamic_oracle.py"),
        os.path.join(_BASE_DIR, "generate_v2_data.py"), os.path.join(_BASE_DIR, "v2_dataset.py"),
        os.path.join(_BASE_DIR, "model_icdt.py"), os.path.join(_BASE_DIR, "model_cql.py"),
        os.path.join(_BASE_DIR, "evaluate_v2.py"), os.path.join(_BASE_DIR, "statistics_v2.py"),
        os.path.abspath(__file__),
    ]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": asdict(config),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            "numpy": np.__version__, "torch": torch.__version__,
        },
        "normalization_stats": {"path": os.path.abspath(stats_path), "sha256": _sha256(stats_path)},
        "code": {
            os.path.relpath(path, _ROOT): _sha256(path) for path in code_files
        },
        "legacy_outputs_allowed_for_paper": False,
        "maritime_scenario_contract": experiment_scenario_contract(),
    }
    _write_json(os.path.join(run_dir, "reproducibility_manifest.json"), manifest)


def run(config: ExperimentConfig, data_only: bool = False) -> Dict[str, Any]:
    run_dir = config.resolved_output()
    checkpoint_dir = os.path.join(run_dir, "checkpoints")
    result_dir = os.path.join(run_dir, "results")
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)
    _write_json(os.path.join(run_dir, "experiment_config.json"), asdict(config))
    _write_json(
        os.path.join(run_dir, "PRE_REGISTERED_SCENARIO_CONTRACT.json"),
        experiment_scenario_contract(),
    )
    _write_json(os.path.join(run_dir, "run_status.json"), {"status": "running", "started_at": time.time()})

    episodes, stats, stats_path = prepare_data(config, run_dir)
    write_reproducibility_manifest(config, run_dir, stats_path)
    if data_only:
        payload = {"status": "data_ready", "run_dir": run_dir}
        _write_json(os.path.join(run_dir, "run_status.json"), payload)
        return payload

    base_config = HandoverEnvConfig(
        step_s=config.step_s, episode_duration_s=config.episode_duration_s,
        observation_noise=True, measurement_delay_steps=1,
        min_dwell_steps=config.min_dwell_steps,
        lambda_handover=config.lambda_handover,
        lambda_outage=config.lambda_outage, handover_failure_prob=0.0,
        handover_delay_steps=_scaled_handover_delays(config.handover_delay_multiplier),
    )
    default_targets = _validation_targets(episodes["val"])
    _write_json(
        os.path.join(run_dir, "artifacts", "default_validation_target_returns.json"),
        default_targets,
    )
    test_specs = _episode_specs(episodes["test"])
    all_main_rows, all_extra_rows = [], []
    for seed in config.model_seeds:
        if config.resume_existing:
            cached = _load_or_recover_seed_cache(result_dir, seed)
            if cached is not None:
                cached_main, cached_extra = cached
                all_main_rows += cached_main
                all_extra_rows += cached_extra
                print(
                    f"  Resumed completed seed {seed}: "
                    f"{len(cached_main)} main rows, {len(cached_extra)} extra rows",
                    flush=True,
                )
                continue
        seed_dir = os.path.join(checkpoint_dir, f"seed_{seed}")
        os.makedirs(seed_dir, exist_ok=True)
        models = train_all_for_seed(
            episodes["train"], episodes["val"], stats, stats_path,
            config, seed, seed_dir, base_config,
        )
        targets = calibrate_target_return_on_validation(
            models["ICDT"], episodes["val"], stats, config, base_config,
            seed, result_dir,
        )
        _write_json(
            os.path.join(run_dir, "artifacts", f"validation_target_returns_seed{seed}.json"),
            targets,
        )
        factories = _rule_factories(seed, base_config)
        factories.update(_learned_factories(
            models, stats, targets, _evaluation_device(config), config,
        ))
        main = evaluate_suite(
            factories, test_specs, base_config,
            os.path.join(result_dir, f"main_seed{seed}"), seed=seed,
            env_overrides_by_scenario={
                name: scenario_overrides(name) for name in SCENARIO_PRESETS
            },
        )
        seed_main_rows = main["rows"]
        seed_extra_rows = run_loso(
            seed, episodes["train"], episodes["val"], episodes["test"],
            stats, stats_path, config, seed_dir, result_dir, base_config,
        )
        seed_extra_rows += run_ood_and_environment_tests(
            seed, models, stats, targets, config, result_dir, base_config,
        )
        seed_extra_rows += run_maritime_target_suite(
            seed, models, stats, targets, config, result_dir, base_config,
        )
        _write_seed_cache(result_dir, seed, seed_main_rows, seed_extra_rows)
        all_main_rows += seed_main_rows
        all_extra_rows += seed_extra_rows

    export_results(all_main_rows, os.path.join(result_dir, "combined_main"))
    export_results(all_extra_rows, os.path.join(result_dir, "combined_extra"))
    _write_json(os.path.join(result_dir, "main_per_episode.json"), all_main_rows)
    _write_json(os.path.join(result_dir, "extra_per_episode.json"), all_extra_rows)
    statistics_metrics = (
        "total_return", "regret", "normalized_score", "qos_satisfaction_rate",
        "hard_violation_rate", "outage_rate", "p95_latency_ms",
        "mean_packet_loss_rate", "mean_relative_network_cost", "switch_rate_per_hour",
        "max_consecutive_outage_steps", "max_consecutive_hard_violation_steps",
        "intent_recovery_time_s", "post_shift_violation_auc", "safety_fallback_rate",
    )
    episode_statistics = compare_policies(
        all_main_rows, reference_policy="ICDT",
        metrics=statistics_metrics,
        n_bootstrap=1000 if config.mode == "smoke" else 5000,
    )
    seed_statistics = compare_policies_by_seed(
        all_main_rows, reference_policy="ICDT", metrics=statistics_metrics,
        n_bootstrap=1000 if config.mode == "smoke" else 5000,
    )
    statistics_dir = os.path.join(result_dir, "statistics")
    export_statistics(seed_statistics, statistics_dir)
    export_statistics(episode_statistics, os.path.join(statistics_dir, "episode_level"))
    target_rows = [
        row for row in all_extra_rows
        if row["scenario"] in SCENARIO_PRESETS
        and row["policy"] in {"ICDT", "ICDT-SafetyShield", "Hysteresis", "Myopic-Greedy", "Vanilla-DT", "CQL"}
    ]
    for scenario in SCENARIO_PRESETS:
        subset = [row for row in target_rows if row["scenario"] == scenario]
        if not subset or "ICDT-SafetyShield" not in {row["policy"] for row in subset}:
            continue
        scenario_statistics = compare_policies_by_seed(
            subset, reference_policy="ICDT-SafetyShield",
            metrics=statistics_metrics,
            n_bootstrap=1000 if config.mode == "smoke" else 5000,
        )
        export_statistics(
            scenario_statistics,
            os.path.join(statistics_dir, "by_scenario", scenario),
        )
    _write_json(os.path.join(statistics_dir, "analysis_manifest.json"), {
        "canonical_inference_unit": "training_seed_mean",
        "canonical_path": os.path.join(statistics_dir, "paired_statistics.json"),
        "descriptive_episode_level_path": os.path.join(
            statistics_dir, "episode_level", "paired_statistics.json",
        ),
        "warning": (
            "Episode-level rows repeat locked environments across model seeds; "
            "use training-seed-level results for paper inference."
        ),
    })
    completed = {
        "status": "complete", "completed_at": time.time(), "run_dir": run_dir,
        "schema_version": SCHEMA_VERSION, "main_rows": len(all_main_rows),
        "extra_rows": len(all_extra_rows), "model_seeds": list(config.model_seeds),
    }
    _write_json(os.path.join(run_dir, "run_status.json"), completed)
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run canonical closed-loop paper experiments")
    parser.add_argument("--mode", choices=["smoke", "formal"], default="smoke")
    parser.add_argument("--output-root", default="")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--skip-online", action="store_true")
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument(
        "--resume", action="store_true",
        help="Reuse compatible DT checkpoints and valid split manifests in the same run directory",
    )
    parser.add_argument(
        "--model-seeds", default="",
        help="Comma-separated subset/override of model seeds, e.g. 0 or 0,7,42",
    )
    args = parser.parse_args()
    if args.mode == "smoke":
        config = ExperimentConfig.smoke(args.output_root, include_online=not args.skip_online)
    else:
        config = ExperimentConfig(output_root=args.output_root, include_online=not args.skip_online)
    if args.run_name:
        config.run_name = args.run_name
    config.resume_existing = bool(args.resume)
    if args.model_seeds:
        try:
            parsed_seeds = tuple(int(value.strip()) for value in args.model_seeds.split(",") if value.strip())
        except ValueError as exc:
            parser.error(f"--model-seeds must contain comma-separated integers: {exc}")
        if not parsed_seeds:
            parser.error("--model-seeds must contain at least one integer")
        config.model_seeds = parsed_seeds
    print(json.dumps(asdict(config), ensure_ascii=False, indent=2))
    try:
        result = run(config, data_only=args.data_only)
    except Exception as exc:
        # A failed process must not leave a misleading "running" status.
        run_dir = config.resolved_output()
        os.makedirs(run_dir, exist_ok=True)
        _write_json(os.path.join(run_dir, "run_status.json"), {
            "status": "failed",
            "failed_at": time.time(),
            "run_dir": run_dir,
            "schema_version": SCHEMA_VERSION,
            "error_type": type(exc).__name__,
            "error": str(exc),
        })
        raise
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
