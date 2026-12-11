#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Datasets and train-only preprocessing for the closed-loop v2.3 schema."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from generate_v2_data import INTENT_DIM, OBS_DIM, SCHEMA_VERSION, StepRecord


@dataclass
class NormalizationStats:
    schema_version: str
    state_dim: int
    source_split: str
    n_samples: int
    state_mean: List[float]
    state_std: List[float]
    reward_mean: float
    reward_std: float
    return_scale: float
    epsilon: float = 1e-6

    @classmethod
    def fit(
        cls,
        episodes: Sequence[Sequence[StepRecord]],
        source_split: str = "train",
        epsilon: float = 1e-6,
    ) -> "NormalizationStats":
        if source_split != "train":
            raise ValueError("Normalization statistics may only be fit on the train split")
        states = np.asarray(
            [row.state_vector for episode in episodes for row in episode], dtype=np.float64,
        )
        rewards = np.asarray(
            [row.reward_total for episode in episodes for row in episode], dtype=np.float64,
        )
        if states.ndim != 2 or states.shape[1] != OBS_DIM or not len(states):
            raise ValueError(f"Expected non-empty state matrix with {OBS_DIM} columns")
        returns = np.asarray(
            [sum(row.reward_total for row in episode) for episode in episodes if episode],
            dtype=np.float64,
        )
        state_std = states.std(axis=0)
        state_std[state_std < epsilon] = 1.0
        reward_std = float(rewards.std())
        if reward_std < epsilon:
            reward_std = 1.0
        return_scale = float(np.percentile(np.abs(returns), 95)) if len(returns) else 1.0
        if return_scale < epsilon:
            return_scale = 1.0
        return cls(
            schema_version=SCHEMA_VERSION,
            state_dim=OBS_DIM,
            source_split="train",
            n_samples=int(states.shape[0]),
            state_mean=states.mean(axis=0).astype(float).tolist(),
            state_std=state_std.astype(float).tolist(),
            reward_mean=float(rewards.mean()),
            reward_std=reward_std,
            return_scale=return_scale,
            epsilon=float(epsilon),
        )

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Stats schema {self.schema_version} != {SCHEMA_VERSION}")
        if self.source_split != "train":
            raise ValueError("Refusing statistics that were not marked train-only")
        if self.state_dim != OBS_DIM:
            raise ValueError(f"Stats state_dim {self.state_dim} != {OBS_DIM}")
        if len(self.state_mean) != OBS_DIM or len(self.state_std) != OBS_DIM:
            raise ValueError("Normalization vector length mismatch")
        if min(self.state_std) <= 0 or self.return_scale <= 0:
            raise ValueError("Invalid normalization scale")

    def normalize_states(self, states: np.ndarray) -> np.ndarray:
        self.validate()
        values = np.asarray(states, dtype=np.float32)
        return (values - np.asarray(self.state_mean, dtype=np.float32)) / np.asarray(
            self.state_std, dtype=np.float32,
        )

    def normalize_rtg(self, rtg: np.ndarray | float) -> np.ndarray:
        self.validate()
        return np.asarray(rtg, dtype=np.float32) / np.float32(self.return_scale)

    def save(self, path: str) -> None:
        self.validate()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "NormalizationStats":
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Required train-only normalization file not found: {path}")
        with open(path, "r", encoding="utf-8") as handle:
            stats = cls(**json.load(handle))
        stats.validate()
        return stats


def compute_episode_rtg(episode: Sequence[StepRecord]) -> np.ndarray:
    rewards = np.asarray([row.reward_total for row in episode], dtype=np.float32)
    return np.cumsum(rewards[::-1], dtype=np.float64)[::-1].astype(np.float32)


class SequenceDataset(Dataset):
    """Right-aligned causal context windows for ICDT/Vanilla DT/LSTM."""

    def __init__(
        self,
        episodes: Sequence[Sequence[StepRecord]],
        stats: NormalizationStats,
        context_len: int = 20,
        token_weights: Sequence[Sequence[float]] | None = None,
        last_token_only: bool = False,
    ) -> None:
        if context_len < 2:
            raise ValueError("context_len must be >= 2 for a sequence baseline")
        stats.validate()
        self.episodes = [list(ep) for ep in episodes if ep]
        if token_weights is not None:
            nonempty_weights = [list(values) for values in token_weights if len(values)]
            if len(nonempty_weights) != len(self.episodes):
                raise ValueError("token_weights must align with non-empty episodes")
            if any(len(values) != len(episode) for values, episode in zip(nonempty_weights, self.episodes)):
                raise ValueError("Each token-weight sequence must match its episode length")
            if any(not np.all(np.isfinite(values)) or np.any(np.asarray(values) <= 0)
                   for values in nonempty_weights):
                raise ValueError("token_weights must be finite and strictly positive")
            self._token_weights: List[np.ndarray] | None = [
                np.asarray(values, dtype=np.float32) for values in nonempty_weights
            ]
        else:
            self._token_weights = None
        self.stats = stats
        self.context_len = int(context_len)
        self.last_token_only = bool(last_token_only)
        self.index: List[Tuple[int, int]] = [
            (ep_idx, end) for ep_idx, episode in enumerate(self.episodes)
            for end in range(len(episode))
        ]
        self._rtg = [compute_episode_rtg(ep) for ep in self.episodes]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        ep_idx, end = self.index[item]
        episode = self.episodes[ep_idx]
        start = max(0, end - self.context_len + 1)
        segment = episode[start:end + 1]
        valid = len(segment)
        offset = self.context_len - valid

        states = np.zeros((self.context_len, OBS_DIM), dtype=np.float32)
        actions = np.full(self.context_len, -1, dtype=np.int64)
        rewards = np.zeros(self.context_len, dtype=np.float32)
        rtg = np.zeros(self.context_len, dtype=np.float32)
        intents = np.zeros((self.context_len, INTENT_DIM), dtype=np.float32)
        task_ids = np.full(self.context_len, -1, dtype=np.int64)
        timesteps = np.zeros(self.context_len, dtype=np.int64)
        mask = np.zeros(self.context_len, dtype=np.bool_)
        loss_mask = np.zeros(self.context_len, dtype=np.bool_)
        loss_weights = np.ones(self.context_len, dtype=np.float32)

        states[offset:] = self.stats.normalize_states(
            np.asarray([row.state_vector for row in segment], dtype=np.float32),
        )
        actions[offset:] = [row.requested_action for row in segment]
        rewards[offset:] = [row.reward_total for row in segment]
        rtg[offset:] = self.stats.normalize_rtg(self._rtg[ep_idx][start:end + 1])
        intents[offset:] = [row.intent for row in segment]
        task_ids[offset:] = [row.task_id for row in segment]
        timesteps[offset:] = [row.step for row in segment]
        mask[offset:] = True
        loss_mask[offset:] = True
        if self.last_token_only:
            loss_mask[offset:-1] = False
        if self._token_weights is not None:
            loss_weights[offset:] = self._token_weights[ep_idx][start:end + 1]

        return {
            "states": torch.from_numpy(states),
            "actions": torch.from_numpy(actions),
            "rewards": torch.from_numpy(rewards),
            "returns_to_go": torch.from_numpy(rtg).unsqueeze(-1),
            "intents": torch.from_numpy(intents),
            "task_ids": torch.from_numpy(task_ids),
            "timesteps": torch.from_numpy(timesteps),
            "attention_mask": torch.from_numpy(mask),
            "target_actions": torch.from_numpy(actions.copy()),
            "loss_weights": torch.from_numpy(loss_weights),
            "loss_mask": torch.from_numpy(loss_mask),
        }


class TransitionDataset(Dataset):
    """Explicit (s, a, r, s', done, intent) transitions for CQL."""

    def __init__(self, episodes: Sequence[Sequence[StepRecord]], stats: NormalizationStats) -> None:
        stats.validate()
        self.rows = []
        for episode in episodes:
            for index, row in enumerate(episode):
                next_intent = episode[index + 1].intent if index + 1 < len(episode) else row.intent
                self.rows.append((row, next_intent))
        self.stats = stats

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        row, next_intent = self.rows[index]
        state = self.stats.normalize_states(np.asarray(row.state_vector, dtype=np.float32))
        next_state = self.stats.normalize_states(np.asarray(row.next_state_vector, dtype=np.float32))
        return {
            "states": torch.from_numpy(state),
            "actions": torch.tensor(row.requested_action, dtype=torch.long),
            "rewards": torch.tensor(row.reward_total, dtype=torch.float32),
            "next_states": torch.from_numpy(next_state),
            "dones": torch.tensor(row.done, dtype=torch.float32),
            "intents": torch.tensor(row.intent, dtype=torch.float32),
            "next_intents": torch.tensor(next_intent, dtype=torch.float32),
        }


def select_target_return_from_validation(
    validation_episodes: Sequence[Sequence[StepRecord]], quantile: float = 0.75,
) -> float:
    """Select deployment target RTG only from validation episodes."""
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    returns = [sum(row.reward_total for row in episode) for episode in validation_episodes if episode]
    if not returns:
        raise ValueError("Validation split is empty")
    return float(np.quantile(np.asarray(returns, dtype=np.float64), quantile))


def assert_disjoint_splits(*splits: Sequence[Sequence[StepRecord]]) -> None:
    """Fail if an (env_seed, traj_seed) episode appears in multiple splits."""
    seen: Dict[Tuple[int, int], int] = {}
    for split_index, episodes in enumerate(splits):
        for episode in episodes:
            if not episode:
                continue
            key = (episode[0].env_seed, episode[0].traj_seed)
            if key in seen:
                raise ValueError(f"Episode seed pair {key} overlaps splits {seen[key]} and {split_index}")
            seen[key] = split_index
