"""Rule-independent data contract for model-dominant ICAM.

This module deliberately does not compute, validate, or expose a Hysteresis
action.  The learned actor and absolute consequence critic therefore cannot
silently regress to the historical rule-relative takeover formulation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from consequence_dataset import candidate_histories_from_states
from consequence_schema import INTENT_DIM, NUM_ACTIONS, OBS_DIM, SCHEMA_VERSION

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "maritime_sim_V6")
if SIM not in sys.path:
    sys.path.insert(0, SIM)
from handover_env import ACTION_TO_NETWORK, DEFAULT_HANDOVER_DELAY_STEPS
from reward_function import RewardCalculator


CANDIDATE_FEATURE_DIM = 21
CANDIDATE_HISTORY_DIM = 16


def candidate_features_from_states(states: np.ndarray) -> np.ndarray:
    """Build candidate features without any rule action or future information.

    Layout: observed QoS (6), difference from serving network (6), measurement
    age/validity (2), serving/previous-request flags (2), handover controls (3),
    normalized monetary cost (1), and candidate handover delay (1).
    """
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
    controls = np.broadcast_to(
        states[..., 55:58][..., None, :], (*states.shape[:-1], NUM_ACTIONS, 3),
    )
    base = np.concatenate(
        (qos, relative_qos, age, available, current[..., None], previous, controls), axis=-1,
    ).astype(np.float32)
    costs = np.asarray(
        [RewardCalculator.NETWORK_COST[ACTION_TO_NETWORK[action]] for action in range(NUM_ACTIONS)],
        dtype=np.float32,
    )
    costs = np.broadcast_to(costs, (*states.shape[:-1], NUM_ACTIONS))[..., None]
    current_index = np.argmax(current, axis=-1)
    has_current = current.max(axis=-1) >= 0.5
    delays = np.zeros((*states.shape[:-1], NUM_ACTIONS), dtype=np.float32)
    for action in range(NUM_ACTIONS):
        for source in range(NUM_ACTIONS):
            delay = DEFAULT_HANDOVER_DELAY_STEPS[ACTION_TO_NETWORK[source]][ACTION_TO_NETWORK[action]]
            delays[..., action] = np.where(
                has_current & (current_index == source), delay / 2.0, delays[..., action],
            )
    result = np.concatenate((base, costs, delays[..., None]), axis=-1).astype(np.float32)
    if result.shape[-1] != CANDIDATE_FEATURE_DIM:
        raise RuntimeError("Candidate feature contract drift")
    return result


@dataclass
class MDICTNormalization:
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
    def fit(cls, arrays: Dict[str, np.ndarray]) -> "MDICTNormalization":
        valid = arrays["attention_mask"].astype(bool)
        state_rows = arrays["states"][valid]
        reward_rows = arrays["past_rewards"][..., 0][valid]
        candidate_rows = candidate_features_from_states(arrays["states"][:, -1]).reshape(
            -1, CANDIDATE_FEATURE_DIM,
        )
        histories = candidate_histories_from_states(arrays["states"])
        history_valid = np.broadcast_to(valid[:, None, :], histories.shape[:-1])
        history_rows = histories[history_valid]
        outcome_mean = arrays["outcomes"].mean(axis=(0, 1))
        outcome_std = arrays["outcomes"].std(axis=(0, 1))
        # Probabilities/rates and handover counts stay in their physical scale.
        outcome_mean[:, 1:5] = 0.0
        outcome_std[:, 1:5] = 1.0
        outcome_mean[:, 8:10] = 0.0
        outcome_std[:, 8:10] = 1.0
        return cls(
            state_mean=state_rows.mean(0),
            state_std=np.maximum(state_rows.std(0), 1e-6),
            reward_mean=float(reward_rows.mean()) if len(reward_rows) else 0.0,
            reward_std=max(float(reward_rows.std()), 1e-6) if len(reward_rows) else 1.0,
            outcome_mean=outcome_mean,
            outcome_std=np.maximum(outcome_std, 1e-6),
            candidate_mean=candidate_rows.mean(0),
            candidate_std=np.maximum(candidate_rows.std(0), 1e-6),
            candidate_history_mean=history_rows.mean(0),
            candidate_history_std=np.maximum(history_rows.std(0), 1e-6),
        )

    def to_json(self) -> dict:
        return {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in asdict(self).items()
        }

    @classmethod
    def from_json(cls, value: dict) -> "MDICTNormalization":
        return cls(
            np.asarray(value["state_mean"]), np.asarray(value["state_std"]),
            float(value["reward_mean"]), float(value["reward_std"]),
            np.asarray(value["outcome_mean"]), np.asarray(value["outcome_std"]),
            np.asarray(value["candidate_mean"]), np.asarray(value["candidate_std"]),
            np.asarray(value["candidate_history_mean"]),
            np.asarray(value["candidate_history_std"]),
        )


def load_arrays(path: str) -> Dict[str, np.ndarray]:
    """Load absolute branch outcomes while ignoring historical fallback fields."""
    raw = np.load(path, allow_pickle=False)
    schema = str(raw["schema_version"])
    if schema != SCHEMA_VERSION:
        raise ValueError(f"Expected {SCHEMA_VERSION}, got {schema}")
    arrays = {
        key: raw[key] for key in raw.files
        if key not in {"schema_version", "fallback_actions"}
    }
    required = {
        "states", "past_actions", "past_rewards", "attention_mask", "intents",
        "outcomes", "legal_masks", "env_seeds",
    }
    missing = required - arrays.keys()
    if missing:
        raise ValueError(f"Missing MDICT arrays: {sorted(missing)}")
    n = len(arrays["states"])
    if arrays["states"].shape[2] != OBS_DIM or arrays["intents"].shape != (n, INTENT_DIM):
        raise ValueError("Input schema shape mismatch")
    if arrays["outcomes"].shape[1] != NUM_ACTIONS:
        raise ValueError("Every anchor must contain all candidate actions")
    for key in required:
        value = arrays[key]
        if np.issubdtype(value.dtype, np.number) and not np.all(np.isfinite(value)):
            raise ValueError(f"Non-finite values in {key}")
    return arrays


class MDICTConsequenceDataset(Dataset):
    """Absolute consequence pretraining view of branch data."""

    def __init__(self, arrays: Dict[str, np.ndarray], stats: MDICTNormalization):
        self.arrays = arrays
        self.stats = stats

    def __len__(self) -> int:
        return len(self.arrays["states"])

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        raw_states = self.arrays["states"][index]
        valid = self.arrays["attention_mask"][index].astype(bool)
        candidate = candidate_features_from_states(raw_states[-1])
        candidate = (candidate - self.stats.candidate_mean) / self.stats.candidate_std
        candidate_history = candidate_histories_from_states(raw_states)
        candidate_history = (
            (candidate_history - self.stats.candidate_history_mean)
            / self.stats.candidate_history_std
        )
        states = (raw_states - self.stats.state_mean) / self.stats.state_std
        rewards = (
            (self.arrays["past_rewards"][index] - self.stats.reward_mean)
            / self.stats.reward_std
        )
        states[~valid] = 0.0
        rewards[~valid] = 0.0
        candidate_history[:, ~valid] = 0.0
        raw_target = self.arrays["outcomes"][index]
        target = (
            (raw_target - self.stats.outcome_mean[None]) / self.stats.outcome_std[None]
        )
        target[..., 1:5] = raw_target[..., 1:5]
        target[..., 8:10] = raw_target[..., 8:10]
        item = {
            "states": torch.tensor(states, dtype=torch.float32),
            "past_actions": torch.tensor(self.arrays["past_actions"][index], dtype=torch.long),
            "past_rewards": torch.tensor(rewards, dtype=torch.float32),
            "attention_mask": torch.tensor(valid, dtype=torch.bool),
            "intent": torch.tensor(self.arrays["intents"][index], dtype=torch.float32),
            "candidate_features": torch.tensor(candidate, dtype=torch.float32),
            "candidate_history": torch.tensor(candidate_history, dtype=torch.float32),
            "outcomes": torch.tensor(target, dtype=torch.float32),
            "legal_mask": torch.tensor(self.arrays["legal_masks"][index], dtype=torch.bool),
        }
        # v3.1 D2 repair: per-anchor recursive RTG condition (normalized by the
        # shared return_scale), distinct from the supervised future return in
        # `outcomes`.  Present only for D2 npz files that carry the field.
        desired = self.arrays.get("normalized_desired_returns")
        if desired is not None:
            item["desired_return"] = torch.tensor(
                [float(desired[index])], dtype=torch.float32,
            )
        return item


def visible_legal_mask_from_state(
    state: np.ndarray, min_dwell_steps: int = 5, episode_steps: int = 900,
) -> np.ndarray:
    """Approximate executable actions using only the flat deployable state."""
    state = np.asarray(state)
    qos = state[5:35].reshape(NUM_ACTIONS, 6)
    measured = state[40:45] >= 0.5
    legal = (qos[:, 5] >= 0.5) & measured
    current_onehot = state[45:50]
    if current_onehot.max() >= 0.5:
        current = int(np.argmax(current_onehot))
        legal[current] = True
        # The flat observation stores dwell_steps / episode_steps.
        dwell_fraction, in_handover = float(state[55]), float(state[56])
        dwell_threshold = float(min_dwell_steps) / max(int(episode_steps), 1)
        if in_handover >= 0.5 or dwell_fraction + 1e-8 < dwell_threshold:
            legal[:] = False
            legal[current] = True
    return legal


class MDICTActorDataset(Dataset):
    """Causal actor windows from recorded closed-loop behavior actions.

    Oracle-behavior episodes must be filtered by the caller.  Invalid requests
    remain in history but are excluded from the actor loss instead of being
    rewritten into invented labels.
    """

    def __init__(
        self, episodes: Sequence[Sequence[object]], stats: MDICTNormalization,
        context_len: int = 60, min_dwell_steps: int = 5, return_scale: float = 1.0,
    ) -> None:
        self.episodes = [list(episode) for episode in episodes if episode]
        self.stats = stats
        self.context_len = int(context_len)
        self.min_dwell_steps = int(min_dwell_steps)
        self.return_scale = max(float(return_scale), 1e-6)
        self._rtg = [
            np.cumsum(
                np.asarray([float(row.reward_total) for row in episode], dtype=np.float64)[::-1],
            )[::-1].astype(np.float32)
            for episode in self.episodes
        ]
        self.index = [
            (episode_index, end)
            for episode_index, episode in enumerate(self.episodes)
            for end in range(len(episode))
        ]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        episode_index, end = self.index[item]
        episode = self.episodes[episode_index]
        start = max(0, end - self.context_len + 1)
        segment = episode[start:end + 1]
        valid_count = len(segment)
        offset = self.context_len - valid_count
        raw_states = np.zeros((self.context_len, OBS_DIM), dtype=np.float32)
        raw_actions = np.full(self.context_len, NUM_ACTIONS, dtype=np.int64)
        raw_rewards = np.zeros((self.context_len, 1), dtype=np.float32)
        mask = np.zeros(self.context_len, dtype=bool)
        raw_states[offset:] = np.asarray([row.state_vector for row in segment], dtype=np.float32)
        # At state s_t only a_{t-1} and realized r_{t-1} are known.
        previous_actions = [NUM_ACTIONS] + [int(row.requested_action) for row in episode[:-1]]
        previous_rewards = [0.0] + [float(row.reward_total) for row in episode[:-1]]
        raw_actions[offset:] = np.asarray(previous_actions[start:end + 1], dtype=np.int64)
        raw_rewards[offset:, 0] = np.asarray(previous_rewards[start:end + 1], dtype=np.float32)
        mask[offset:] = True
        current_row = episode[end]
        intent = np.asarray(current_row.intent, dtype=np.float32)
        candidate = candidate_features_from_states(raw_states[-1])
        candidate = (candidate - self.stats.candidate_mean) / self.stats.candidate_std
        history = candidate_histories_from_states(raw_states)
        history = (
            (history - self.stats.candidate_history_mean) / self.stats.candidate_history_std
        )
        states = (raw_states - self.stats.state_mean) / self.stats.state_std
        rewards = (raw_rewards - self.stats.reward_mean) / self.stats.reward_std
        states[~mask] = 0.0
        rewards[~mask] = 0.0
        history[:, ~mask] = 0.0
        legal = visible_legal_mask_from_state(
            raw_states[-1], self.min_dwell_steps, episode_steps=len(episode),
        )
        action = int(current_row.requested_action)
        current_flags = raw_states[-1, 45:50]
        current_action = int(np.argmax(current_flags)) if current_flags.max() >= 0.5 else action
        scenario = str(getattr(current_row, "scenario", ""))
        scenario_weight = {
            "heavy_weather_partial_obs": 1.5,
            "open_sea_variable": 1.25,
            "coastal_nominal": 0.75,
        }.get(scenario, 1.0)
        return {
            "states": torch.tensor(states, dtype=torch.float32),
            "past_actions": torch.tensor(raw_actions, dtype=torch.long),
            "past_rewards": torch.tensor(rewards, dtype=torch.float32),
            "attention_mask": torch.tensor(mask, dtype=torch.bool),
            "intent": torch.tensor(intent, dtype=torch.float32),
            "desired_return": torch.tensor(
                [self._rtg[episode_index][end] / self.return_scale], dtype=torch.float32,
            ),
            "candidate_features": torch.tensor(candidate, dtype=torch.float32),
            "candidate_history": torch.tensor(history, dtype=torch.float32),
            "target_action": torch.tensor(action, dtype=torch.long),
            "target_legal": torch.tensor(bool(legal[action]), dtype=torch.bool),
            "target_is_switch": torch.tensor(action != current_action, dtype=torch.bool),
            "legal_mask": torch.tensor(legal, dtype=torch.bool),
            "sample_weight": torch.tensor(scenario_weight, dtype=torch.float32),
        }
