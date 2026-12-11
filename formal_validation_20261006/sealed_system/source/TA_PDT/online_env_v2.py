#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Closed-loop Gym-like adapter for the existing DQN/PPO implementations."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from evaluate_v2 import EpisodeSpec, _config_for_spec
from handover_env import HandoverEnvConfig, MaritimeHandoverEnv
from v2_dataset import NormalizationStats


class ClosedLoopOnlineEnv:
    def __init__(
        self, specs: Sequence[EpisodeSpec], base_config: HandoverEnvConfig,
        stats: NormalizationStats,
    ) -> None:
        if not specs:
            raise ValueError("Online training requires at least one episode spec")
        self.specs = list(specs)
        self.base_config = deepcopy(base_config)
        self.stats = stats
        self._cursor = 0
        self._env: Optional[MaritimeHandoverEnv] = None
        self._spec: Optional[EpisodeSpec] = None

    @property
    def total_episodes(self) -> int:
        return len(self.specs)

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._cursor = int(seed) % len(self.specs)
        self._spec = self.specs[self._cursor % len(self.specs)]
        self._cursor += 1
        self._env = MaritimeHandoverEnv(_config_for_spec(self.base_config, self._spec))
        _, info = self._env.reset()
        state = self.stats.normalize_states(self._env.get_flat_observation())
        return state.astype(np.float32), {
            "service_type": self._spec.service_type,
            "episode": self._spec.episode_id,
            "step": 0,
            **info,
        }

    def step(self, action: int):
        if self._env is None or self._spec is None:
            raise RuntimeError("reset() must be called before step()")
        _, reward, terminated, truncated, info = self._env.step(int(action))
        next_state = self.stats.normalize_states(self._env.get_flat_observation()).astype(np.float32)
        return next_state, float(reward), bool(terminated), bool(truncated), {
            **info, "service_type": self._spec.service_type, "gt_action": -1,
        }
