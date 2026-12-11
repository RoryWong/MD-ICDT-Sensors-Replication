"""Dataset and train-only normalization for v3 consequence learning."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from typing import Dict

import numpy as np
import torch
from torch.utils.data import Dataset

from consequence_schema import INTENT_DIM, NUM_ACTIONS, OBS_DIM, SCHEMA_VERSION


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "maritime_sim_V6")
if SIM not in sys.path:
    sys.path.insert(0, SIM)
from handover_env import ACTION_TO_NETWORK, DEFAULT_HANDOVER_DELAY_STEPS
from reward_function import RewardCalculator, ServiceType


CANDIDATE_FEATURE_DIM = 22
CANDIDATE_HISTORY_DIM = 16


def fallback_actions_from_states_intents(states: np.ndarray, intents: np.ndarray,
                                         threshold: float = 0.1) -> np.ndarray:
    """Reproduce observed-only Hysteresis actions from deployable flat states."""
    states = np.asarray(states)
    intents = np.asarray(intents)
    if states.shape[-1] != OBS_DIM or intents.shape != states.shape[:-1] + (INTENT_DIM,):
        raise ValueError("Fallback input shape mismatch")
    flat_states = states.reshape(-1, OBS_DIM)
    flat_intents = intents.reshape(-1, INTENT_DIM)
    output = np.empty(len(flat_states), dtype=np.int64)
    for index, (state, intent) in enumerate(zip(flat_states, flat_intents)):
        calculator = RewardCalculator(ServiceType.SAFETY_MESSAGE, intent)
        qos = state[5:35].reshape(NUM_ACTIONS, 6)
        rewards = np.asarray([
            calculator.calculate_reward({
                "snr_db": float(row[0]), "throughput_mbps": float(row[1]),
                "latency_ms": float(row[2]), "packet_loss_rate": float(row[3]),
                "rssi_dbm": float(row[4]), "availability": bool(row[5] >= 0.5),
            }, network_name=ACTION_TO_NETWORK[action])
            for action, row in enumerate(qos)
        ])
        best = int(np.argmax(rewards))
        current_onehot = state[45:50]
        if float(current_onehot.max()) >= 0.5:
            current = int(np.argmax(current_onehot))
            output[index] = best if rewards[best] > rewards[current] + threshold else current
        else:
            output[index] = best
    return output.reshape(states.shape[:-1])


def candidate_features_from_states(states: np.ndarray, intents: np.ndarray | None = None,
                                   feature_dim: int = CANDIDATE_FEATURE_DIM) -> np.ndarray:
    """Build action-specific features using only information visible at decision time."""
    states = np.asarray(states)
    if states.shape[-1] != OBS_DIM:
        raise ValueError(f"Expected observation width {OBS_DIM}, got {states.shape[-1]}")
    qos = states[..., 5:35].reshape(*states.shape[:-1], NUM_ACTIONS, 6)
    age = states[..., 35:40][..., None]
    available = states[..., 40:45][..., None]
    current = states[..., 45:50]
    previous = states[..., 50:55][..., None]
    current_qos = (qos * current[..., None]).sum(axis=-2)
    relative_qos = qos - current_qos[..., None, :]
    controls = np.broadcast_to(states[..., 55:58][..., None, :],
                               (*states.shape[:-1], NUM_ACTIONS, 3))
    base = np.concatenate((qos, relative_qos, age, available, current[..., None],
                           previous, controls), axis=-1).astype(np.float32)
    if feature_dim != CANDIDATE_FEATURE_DIM or intents is None:
        raise ValueError("22-dimensional candidate features require decision-time intents")
    costs = np.asarray([RewardCalculator.NETWORK_COST[ACTION_TO_NETWORK[action]]
                        for action in range(NUM_ACTIONS)], dtype=np.float32)
    costs = np.broadcast_to(costs, (*states.shape[:-1], NUM_ACTIONS))[..., None]
    current_index = np.argmax(current, axis=-1)
    has_current = current.max(axis=-1) >= 0.5
    delays = np.zeros((*states.shape[:-1], NUM_ACTIONS), dtype=np.float32)
    for action in range(NUM_ACTIONS):
        for source in range(NUM_ACTIONS):
            delay = DEFAULT_HANDOVER_DELAY_STEPS[ACTION_TO_NETWORK[source]][ACTION_TO_NETWORK[action]]
            delays[..., action] = np.where(has_current & (current_index == source), delay / 2.0,
                                            delays[..., action])
    fallback = fallback_actions_from_states_intents(states, intents)
    fallback_onehot = np.eye(NUM_ACTIONS, dtype=np.float32)[fallback][..., None]
    return np.concatenate((base, costs, delays[..., None], fallback_onehot), axis=-1).astype(np.float32)


def candidate_histories_from_states(states: np.ndarray) -> np.ndarray:
    """Build per-network temporal sequences from deployable observation history.

    Output layout is [..., actions, time, 16]: six observed QoS values, their
    first differences, measurement age/validity, current-network and previous-
    request flags.  No true channel state or generator event metadata is used.
    """
    states = np.asarray(states)
    if states.ndim < 2 or states.shape[-1] != OBS_DIM:
        raise ValueError("Candidate history requires [..., time, OBS_DIM] states")
    qos = states[..., 5:35].reshape(*states.shape[:-1], NUM_ACTIONS, 6)
    # Move candidate before time: [..., time, action, feature] -> [..., action, time, feature].
    qos = np.swapaxes(qos, -3, -2)
    delta = np.zeros_like(qos)
    delta[..., 1:, :] = qos[..., 1:, :] - qos[..., :-1, :]
    age = np.swapaxes(states[..., 35:40], -2, -1)[..., None]
    valid = np.swapaxes(states[..., 40:45], -2, -1)[..., None]
    current = np.swapaxes(states[..., 45:50], -2, -1)[..., None]
    previous = np.swapaxes(states[..., 50:55], -2, -1)[..., None]
    output = np.concatenate((qos, delta, age, valid, current, previous), axis=-1)
    if output.shape[-1] != CANDIDATE_HISTORY_DIM:
        raise RuntimeError("Candidate history contract drift")
    return output.astype(np.float32)


@dataclass
class ConsequenceNormalization:
    state_mean: np.ndarray
    state_std: np.ndarray
    reward_mean: float
    reward_std: float
    outcome_mean: np.ndarray
    outcome_std: np.ndarray
    candidate_mean: np.ndarray
    candidate_std: np.ndarray
    candidate_history_mean: np.ndarray
    candidate_history_std: np.ndarray

    @classmethod
    def fit(cls, arrays: Dict[str, np.ndarray]) -> "ConsequenceNormalization":
        valid = arrays["attention_mask"].astype(bool)
        state_rows = arrays["states"][valid]
        reward_rows = arrays["past_rewards"][..., 0][valid]
        outcome = arrays["outcomes"]
        candidate_rows = candidate_features_from_states(
            arrays["states"][:, -1], arrays["intents"]).reshape(-1, CANDIDATE_FEATURE_DIM)
        histories = candidate_histories_from_states(arrays["states"])
        history_valid = np.broadcast_to(valid[:, None, :], histories.shape[:-1])
        history_rows = histories[history_valid]
        mean = outcome.mean(axis=(0, 1))
        std = outcome.std(axis=(0, 1))
        # Binary/rate targets are not normalized. Tail QoS and return are.
        mean[:, 1:5] = 0.0; std[:, 1:5] = 1.0
        mean[:, 8:10] = 0.0; std[:, 8:10] = 1.0
        return cls(state_rows.mean(0), np.maximum(state_rows.std(0), 1e-6),
                   float(reward_rows.mean()) if len(reward_rows) else 0.0,
                   max(float(reward_rows.std()), 1e-6) if len(reward_rows) else 1.0,
                   mean, np.maximum(std, 1e-6), candidate_rows.mean(0),
                   np.maximum(candidate_rows.std(0), 1e-6), history_rows.mean(0),
                   np.maximum(history_rows.std(0), 1e-6))

    def to_json(self) -> dict:
        return {key: value.tolist() if isinstance(value, np.ndarray) else value
                for key, value in asdict(self).items()}

    @classmethod
    def from_json(cls, value: dict):
        candidate_mean = np.asarray(value["candidate_mean"])
        candidate_std = np.asarray(value["candidate_std"])
        return cls(np.asarray(value["state_mean"]), np.asarray(value["state_std"]),
                   float(value["reward_mean"]), float(value["reward_std"]),
                   np.asarray(value["outcome_mean"]), np.asarray(value["outcome_std"]),
                   candidate_mean, candidate_std,
                   np.asarray(value["candidate_history_mean"]),
                   np.asarray(value["candidate_history_std"]))


def load_arrays(path: str) -> Dict[str, np.ndarray]:
    raw = np.load(path, allow_pickle=False)
    schema = str(raw["schema_version"])
    if schema != SCHEMA_VERSION:
        raise ValueError(f"Expected {SCHEMA_VERSION}, got {schema}")
    arrays = {key: raw[key] for key in raw.files if key != "schema_version"}
    n = len(arrays["states"])
    if arrays["states"].shape[2] != OBS_DIM or arrays["intents"].shape != (n, INTENT_DIM):
        raise ValueError("Input schema shape mismatch")
    if arrays["outcomes"].shape[1] != NUM_ACTIONS:
        raise ValueError("Every anchor must contain all candidate actions")
    computed_fallback = fallback_actions_from_states_intents(arrays["states"][:, -1], arrays["intents"])
    if "fallback_actions" in arrays:
        if not np.array_equal(arrays["fallback_actions"].astype(np.int64), computed_fallback):
            raise ValueError("Stored fallback actions disagree with observed-only Hysteresis")
    else:
        arrays["fallback_actions"] = computed_fallback
    for key, value in arrays.items():
        if np.issubdtype(value.dtype, np.number) and not np.all(np.isfinite(value)):
            raise ValueError(f"Non-finite values in {key}")
    return arrays


class ConsequenceDataset(Dataset):
    def __init__(self, arrays: Dict[str, np.ndarray], stats: ConsequenceNormalization):
        self.arrays, self.stats = arrays, stats

    def __len__(self):
        return len(self.arrays["states"])

    def __getitem__(self, index):
        feature_dim = len(self.stats.candidate_mean)
        candidate = candidate_features_from_states(
            self.arrays["states"][index, -1], self.arrays["intents"][index], feature_dim)
        candidate = (candidate - self.stats.candidate_mean) / self.stats.candidate_std
        candidate_history = candidate_histories_from_states(self.arrays["states"][index])
        candidate_history = ((candidate_history - self.stats.candidate_history_mean)
                             / self.stats.candidate_history_std)
        states = (self.arrays["states"][index] - self.stats.state_mean) / self.stats.state_std
        rewards = (self.arrays["past_rewards"][index] - self.stats.reward_mean) / self.stats.reward_std
        valid = self.arrays["attention_mask"][index].astype(bool)
        # Padding is a structural zero, not a physical observation.  Applying
        # normalization to padded zeros can explode constant feature columns
        # and overflow AMP before the attention mask is applied.
        states[~valid] = 0.0
        rewards[~valid] = 0.0
        candidate_history[:, ~valid] = 0.0
        raw_target = self.arrays["outcomes"][index]
        target = (raw_target - self.stats.outcome_mean[None]) / self.stats.outcome_std[None]
        # Restore raw binary/rate/count targets after the unified transform.
        target[..., 1:5] = raw_target[..., 1:5]
        target[..., 8:10] = raw_target[..., 8:10]
        fallback_action = int(self.arrays["fallback_actions"][index])
        fallback = raw_target[fallback_action:fallback_action + 1]
        delta_return = raw_target[..., 0] - fallback[..., 0]
        delta_qos = raw_target[..., 1] - fallback[..., 1]
        delta_hard = raw_target[..., 2] - fallback[..., 2]
        harm_target = ((delta_return < 0.0) | (delta_qos < 0.0) | (delta_hard > 0.0)).astype(np.float32)
        safe_improvement_target = ((delta_return > 0.02) & (delta_qos >= 0.0)
                                   & (delta_hard <= 0.0)).astype(np.float32)
        harm_target[fallback_action] = 0.0
        safe_improvement_target[fallback_action] = 0.0
        return {
            "states": torch.tensor(states, dtype=torch.float32),
            "past_actions": torch.tensor(self.arrays["past_actions"][index], dtype=torch.long),
            "past_rewards": torch.tensor(rewards, dtype=torch.float32),
            "attention_mask": torch.tensor(valid, dtype=torch.bool),
            "intent": torch.tensor(self.arrays["intents"][index], dtype=torch.float32),
            "candidate_features": torch.tensor(candidate, dtype=torch.float32),
            "candidate_history": torch.tensor(candidate_history, dtype=torch.float32),
            "outcomes": torch.tensor(target, dtype=torch.float32),
            "harm_target": torch.tensor(harm_target, dtype=torch.float32),
            "safe_improvement_target": torch.tensor(safe_improvement_target, dtype=torch.float32),
            "legal_mask": torch.tensor(self.arrays["legal_masks"][index], dtype=torch.bool),
            "fallback_action": torch.tensor(fallback_action, dtype=torch.long),
        }
