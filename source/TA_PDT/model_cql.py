#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Discrete intent-conditioned Conservative Q-Learning.

The trainer consumes explicit canonical transitions.  It never reconstructs a
reward from RTG, never shifts rewards by one row, and terminal rows remain in
the dataset with a zero-bootstrap Bellman target.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from generate_v2_data import INTENT_DIM, OBS_DIM, SCHEMA_VERSION

NUM_ACTIONS = 5


def _head(input_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(hidden_dim, NUM_ACTIONS),
    )


class DoubleQNetwork(nn.Module):
    def __init__(
        self, state_dim: int = OBS_DIM, intent_dim: int = INTENT_DIM,
        hidden_dim: int = 256, dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.intent_dim = intent_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        input_dim = state_dim + intent_dim
        self.q1 = _head(input_dim, hidden_dim, dropout)
        self.q2 = _head(input_dim, hidden_dim, dropout)

    def forward(self, states: torch.Tensor, intents: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if states.shape[-1] != self.state_dim or intents.shape[-1] != self.intent_dim:
            raise ValueError("CQL state/intent dimension mismatch")
        values = torch.cat([states, intents], dim=-1)
        return self.q1(values), self.q2(values)


class CQLAgent:
    def __init__(
        self,
        state_dim: int = OBS_DIM,
        intent_dim: int = INTENT_DIM,
        hidden_dim: int = 256,
        lr: float = 3e-4,
        gamma: float = 0.99,
        cql_alpha: float = 1.0,
        tau: float = 0.005,
        target_update_freq: int = 1,
        dropout: float = 0.1,
        device: str = "cpu",
        normalization_path: str = "",
    ) -> None:
        if state_dim != OBS_DIM:
            raise ValueError(f"Canonical CQL requires state_dim={OBS_DIM}")
        self.state_dim = state_dim
        self.intent_dim = intent_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.gamma = gamma
        self.cql_alpha = cql_alpha
        self.tau = tau
        self.target_update_freq = target_update_freq
        self.dropout = dropout
        self.device = torch.device(device)
        self.normalization_path = normalization_path
        self._step = 0
        self.q_net = DoubleQNetwork(state_dim, intent_dim, hidden_dim, dropout).to(self.device)
        self.q_target = DoubleQNetwork(state_dim, intent_dim, hidden_dim, dropout).to(self.device)
        self.q_target.load_state_dict(self.q_net.state_dict())
        self.q_target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)

    def get_config(self) -> Dict[str, Any]:
        return {
            "state_dim": self.state_dim, "intent_dim": self.intent_dim,
            "hidden_dim": self.hidden_dim, "lr": self.lr, "gamma": self.gamma,
            "cql_alpha": self.cql_alpha, "tau": self.tau,
            "target_update_freq": self.target_update_freq, "dropout": self.dropout,
            "device": str(self.device), "normalization_path": self.normalization_path,
        }

    def train_transition_batch(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_states: torch.Tensor,
        dones: torch.Tensor,
        intents: torch.Tensor,
        next_intents: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        states = states.to(self.device).float()
        actions = actions.to(self.device).long().view(-1)
        rewards = rewards.to(self.device).float().view(-1)
        next_states = next_states.to(self.device).float()
        dones = dones.to(self.device).float().view(-1)
        intents = intents.to(self.device).float()
        next_intents = (
            intents if next_intents is None else next_intents.to(self.device).float()
        )
        batch = states.shape[0]
        shapes = (actions.shape[0], rewards.shape[0], next_states.shape[0], dones.shape[0], intents.shape[0])
        if any(size != batch for size in shapes):
            raise ValueError(f"CQL batch-size mismatch: {batch} vs {shapes}")
        if torch.any((actions < 0) | (actions >= NUM_ACTIONS)):
            raise ValueError("CQL received invalid behavior action")
        if torch.any((dones < 0) | (dones > 1)):
            raise ValueError("done must be binary")

        with torch.no_grad():
            target_q1, target_q2 = self.q_target(next_states, next_intents)
            next_values = torch.minimum(target_q1, target_q2).max(dim=1).values
            td_target = rewards + self.gamma * (1.0 - dones) * next_values

        q1, q2 = self.q_net(states, intents)
        q1_data = q1.gather(1, actions[:, None]).squeeze(1)
        q2_data = q2.gather(1, actions[:, None]).squeeze(1)
        bellman = F.mse_loss(q1_data, td_target) + F.mse_loss(q2_data, td_target)
        conservative = (
            torch.logsumexp(q1, dim=1).mean() - q1_data.mean()
            + torch.logsumexp(q2, dim=1).mean() - q2_data.mean()
        )
        loss = bellman + self.cql_alpha * conservative
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 5.0)
        self.optimizer.step()
        self._step += 1
        if self._step % self.target_update_freq == 0:
            self._soft_update()
        return {
            "cql/total_loss": float(loss.item()),
            "cql/bellman_loss": float(bellman.item()),
            "cql/conservative_loss": float(conservative.item()),
            "cql/q_data_mean": float(torch.minimum(q1_data, q2_data).mean().item()),
            "cql/td_target_mean": float(td_target.mean().item()),
            "cql/terminal_fraction": float(dones.mean().item()),
        }

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        required = {"states", "actions", "rewards", "next_states", "dones", "intents"}
        missing = required - set(batch)
        if missing:
            raise ValueError(
                "CQL requires explicit transitions; missing " + ", ".join(sorted(missing))
            )
        return self.train_transition_batch(
            batch["states"], batch["actions"], batch["rewards"],
            batch["next_states"], batch["dones"], batch["intents"],
            batch.get("next_intents"),
        )

    def _soft_update(self) -> None:
        with torch.no_grad():
            for online, target in zip(self.q_net.parameters(), self.q_target.parameters()):
                target.mul_(1.0 - self.tau).add_(online, alpha=self.tau)

    @torch.no_grad()
    def select_action(
        self, state: np.ndarray | torch.Tensor, intent: np.ndarray | torch.Tensor,
    ) -> int:
        self.q_net.eval()
        states = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        intents = torch.as_tensor(intent, dtype=torch.float32, device=self.device)
        if states.ndim == 1:
            states = states.unsqueeze(0)
        if intents.ndim == 1:
            intents = intents.unsqueeze(0)
        q1, q2 = self.q_net(states, intents)
        return int(torch.minimum(q1, q2).argmax(dim=1)[0].item())

    def save_checkpoint(self, path: str, **metadata: Any) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({
            "schema_version": SCHEMA_VERSION,
            "config": self.get_config(),
            "q_net": self.q_net.state_dict(),
            "q_target": self.q_target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step": self._step,
            "metadata": metadata,
        }, path)

    @classmethod
    def load_checkpoint(
        cls, path: str, map_location: str | torch.device = "cpu",
    ) -> Tuple["CQLAgent", Dict[str, Any]]:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        if checkpoint.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Checkpoint schema mismatch: {checkpoint.get('schema_version')}")
        config = dict(checkpoint["config"])
        config["device"] = str(map_location)
        agent = cls(**config)
        agent.q_net.load_state_dict(checkpoint["q_net"])
        agent.q_target.load_state_dict(checkpoint["q_target"])
        agent._step = int(checkpoint.get("step", 0))
        return agent, dict(checkpoint.get("metadata", {}))

    # Compatibility aliases used by old scripts; new code uses explicit names.
    def save(self, path: str) -> None:
        self.save_checkpoint(path)

    def load(self, path: str) -> None:
        loaded, _ = self.load_checkpoint(path, self.device)
        self.q_net.load_state_dict(loaded.q_net.state_dict())
        self.q_target.load_state_dict(loaded.q_target.state_dict())
        self._step = loaded._step

    def eval(self) -> None:
        self.q_net.eval()

    def parameters(self):
        return self.q_net.parameters()


if __name__ == "__main__":
    torch.manual_seed(0)
    agent = CQLAgent(state_dim=OBS_DIM, hidden_dim=64)
    batch = {
        "states": torch.randn(8, OBS_DIM),
        "actions": torch.randint(0, NUM_ACTIONS, (8,)),
        "rewards": torch.randn(8),
        "next_states": torch.randn(8, OBS_DIM),
        "dones": torch.tensor([0, 0, 0, 0, 0, 0, 1, 1], dtype=torch.float32),
        "intents": torch.rand(8, INTENT_DIM),
    }
    print(agent.train_step(batch))
