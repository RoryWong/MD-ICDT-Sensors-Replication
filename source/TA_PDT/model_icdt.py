#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Intent-Conditioned Decision Transformer for closed-loop network selection.

Main ICDT: continuous intent prefix + grouped heterogeneous state encoder.
Vanilla DT: no intent prefix + flat state encoder.  The same implementation is
used for clean ablations so architecture changes remain explicit in checkpoint
metadata.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from generate_v2_data import INTENT_DIM, OBS_DIM, SCHEMA_VERSION

NUM_ACTIONS = 5


class FlatStateEncoder(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.net(states)


class GroupedStateEncoder(nn.Module):
    """Encode the stable 58-D observation by physical feature groups."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        group_dim = max(16, hidden_dim // 4)
        qos_dim = max(16, hidden_dim // 3)
        self.env = nn.Sequential(nn.Linear(5, group_dim), nn.GELU(), nn.LayerNorm(group_dim))
        self.qos_per_link = nn.Sequential(
            nn.Linear(6, qos_dim), nn.GELU(), nn.Linear(qos_dim, qos_dim), nn.GELU(),
        )
        self.measurement = nn.Sequential(
            nn.Linear(10, group_dim), nn.GELU(), nn.LayerNorm(group_dim),
        )
        self.network_memory = nn.Sequential(
            nn.Linear(10, group_dim), nn.GELU(), nn.LayerNorm(group_dim),
        )
        self.control = nn.Sequential(
            nn.Linear(4, group_dim), nn.GELU(), nn.LayerNorm(group_dim),
        )
        total = group_dim * 3 + qos_dim * 5 + group_dim
        self.fusion = nn.Sequential(
            nn.Linear(total, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        if states.shape[-1] != OBS_DIM:
            raise ValueError(f"Grouped encoder expects {OBS_DIM} features, got {states.shape[-1]}")
        env = self.env(states[..., 0:5])
        qos_shape = states.shape[:-1] + (5, 6)
        qos = self.qos_per_link(states[..., 5:35].reshape(qos_shape)).flatten(-2)
        measurement = self.measurement(states[..., 35:45])
        network_memory = self.network_memory(states[..., 45:55])
        control = self.control(states[..., 55:59])
        return self.fusion(torch.cat([env, qos, measurement, network_memory, control], dim=-1))


class IntentConditionedDT(nn.Module):
    """Causal Decision Transformer with selectable intent/state ablations."""

    def __init__(
        self,
        state_dim: int = OBS_DIM,
        intent_dim: int = INTENT_DIM,
        num_actions: int = NUM_ACTIONS,
        num_tasks: int = 5,
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        ffn_dim: int = 512,
        context_len: int = 20,
        dropout: float = 0.1,
        intent_mode: str = "continuous",
        encoder_type: str = "grouped",
        max_timestep: int = 4096,
        normalization_path: str = "",
    ) -> None:
        super().__init__()
        if state_dim != OBS_DIM:
            raise ValueError(f"Canonical closed-loop model requires state_dim={OBS_DIM}")
        if intent_mode not in {"continuous", "categorical", "none"}:
            raise ValueError("intent_mode must be continuous, categorical, or none")
        if encoder_type not in {"grouped", "flat"}:
            raise ValueError("encoder_type must be grouped or flat")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.state_dim = state_dim
        self.intent_dim = intent_dim
        self.num_actions = num_actions
        self.num_tasks = num_tasks
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.context_len = context_len
        self.dropout = dropout
        self.intent_mode = intent_mode
        self.encoder_type = encoder_type
        self.max_timestep = max_timestep
        self.normalization_path = normalization_path

        self.state_encoder = (
            GroupedStateEncoder(hidden_dim, dropout)
            if encoder_type == "grouped"
            else FlatStateEncoder(state_dim, hidden_dim, dropout)
        )
        self.rtg_encoder = nn.Linear(1, hidden_dim)
        self.action_encoder = nn.Embedding(num_actions + 1, hidden_dim, padding_idx=num_actions)
        self.timestep_encoder = nn.Embedding(max_timestep, hidden_dim)
        if intent_mode == "continuous":
            self.intent_encoder = nn.Sequential(
                nn.Linear(intent_dim, hidden_dim), nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim),
            )
        elif intent_mode == "categorical":
            self.intent_encoder = nn.Embedding(num_tasks, hidden_dim)
        else:
            self.intent_encoder = None
        # A non-informative beginning-of-sequence token is required for the
        # no-intent variants.  Without it, a left-padded batch can contain
        # causal-attention rows whose every key is padding; PyTorch attention
        # then returns NaN even though the same sample is finite on its own.
        # The token is identical for every service/episode and therefore does
        # not leak task or QoS-intent information into the ablation.
        self.null_prefix = (
            nn.Parameter(torch.zeros(1, 1, hidden_dim))
            if intent_mode == "none" else None
        )

        # Every variant has exactly one prefix: a real intent token or the
        # constant no-information token above.
        max_tokens = 3 * context_len + 1
        self.position = nn.Embedding(max_tokens, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=ffn_dim,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=num_layers, norm=nn.LayerNorm(hidden_dim),
            enable_nested_tensor=False,
        )
        self.action_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, num_actions))
        self.apply(self._initialize)
        if self.null_prefix is not None:
            nn.init.normal_(self.null_prefix, std=0.02)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def get_config(self) -> Dict[str, Any]:
        return {
            "state_dim": self.state_dim, "intent_dim": self.intent_dim,
            "num_actions": self.num_actions, "num_tasks": self.num_tasks,
            "hidden_dim": self.hidden_dim, "num_layers": self.num_layers,
            "num_heads": self.num_heads, "ffn_dim": self.ffn_dim,
            "context_len": self.context_len, "dropout": self.dropout,
            "intent_mode": self.intent_mode, "encoder_type": self.encoder_type,
            "max_timestep": self.max_timestep,
            "normalization_path": self.normalization_path,
        }

    def _intent_token(
        self, intents: Optional[torch.Tensor], task_ids: Optional[torch.Tensor], batch: int,
    ) -> Optional[torch.Tensor]:
        if self.intent_mode == "none":
            return self.null_prefix.expand(batch, -1, -1)
        if self.intent_mode == "continuous":
            if intents is None:
                raise ValueError("Continuous ICDT requires intents")
            values = intents[:, -1] if intents.ndim == 3 else intents
            from information_contract import visible_tensor
            return self.intent_encoder(visible_tensor(values)).unsqueeze(1)
        if task_ids is None:
            raise ValueError("Categorical ICDT requires task_ids")
        values = task_ids[:, -1] if task_ids.ndim == 2 else task_ids
        values = values.clamp(min=0)
        return self.intent_encoder(values).unsqueeze(1)

    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        intents: Optional[torch.Tensor] = None,
        task_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch, length, dim = states.shape
        if dim != self.state_dim or length > self.context_len:
            raise ValueError(f"Expected (*, <= {self.context_len}, {self.state_dim}), got {states.shape}")
        if actions.shape != (batch, length):
            raise ValueError("actions shape mismatch")
        if returns_to_go.shape != (batch, length, 1):
            raise ValueError("returns_to_go shape mismatch")
        safe_actions = actions.clone()
        safe_actions[safe_actions < 0] = self.num_actions
        if torch.any(safe_actions > self.num_actions):
            raise ValueError("action id outside valid/padding range")
        safe_times = timesteps.clamp(min=0, max=self.max_timestep - 1)
        time_emb = self.timestep_encoder(safe_times)
        rtg_emb = self.rtg_encoder(returns_to_go) + time_emb
        state_emb = self.state_encoder(states) + time_emb
        action_emb = self.action_encoder(safe_actions) + time_emb
        tokens = torch.stack([rtg_emb, state_emb, action_emb], dim=2).reshape(
            batch, 3 * length, self.hidden_dim,
        )
        prefix = self._intent_token(intents, task_ids, batch)
        prefix_len = 0
        if prefix is not None:
            tokens = torch.cat([prefix, tokens], dim=1)
            prefix_len = 1
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        tokens = tokens + self.position(positions).unsqueeze(0)

        causal = torch.triu(
            torch.ones(tokens.shape[1], tokens.shape[1], device=tokens.device, dtype=torch.bool),
            diagonal=1,
        )
        padding = None
        if attention_mask is not None:
            if attention_mask.shape != (batch, length):
                raise ValueError("attention_mask shape mismatch")
            step_padding = (~attention_mask.bool()).unsqueeze(-1).expand(-1, -1, 3).reshape(batch, 3 * length)
            if prefix_len:
                step_padding = torch.cat([
                    torch.zeros(batch, 1, dtype=torch.bool, device=tokens.device), step_padding,
                ], dim=1)
            padding = step_padding
        output = self.transformer(tokens, mask=causal, src_key_padding_mask=padding)
        state_positions = prefix_len + 1 + 3 * torch.arange(length, device=tokens.device)
        return self.action_head(output[:, state_positions, :])

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        logits = self(
            states=batch["states"], actions=batch["actions"],
            returns_to_go=batch["returns_to_go"], timesteps=batch["timesteps"],
            attention_mask=batch["attention_mask"], intents=batch.get("intents"),
            task_ids=batch.get("task_ids"),
        )
        targets = batch.get("target_actions", batch["actions"])
        valid = batch["attention_mask"].bool() & (targets >= 0)
        if "loss_mask" in batch:
            if batch["loss_mask"].shape != targets.shape:
                raise ValueError("loss_mask shape mismatch")
            valid = valid & batch["loss_mask"].bool()
        if not torch.any(valid):
            raise ValueError("Batch contains no valid action targets")
        token_loss = F.cross_entropy(logits[valid], targets[valid], reduction="none")
        weights = batch.get("loss_weights")
        if weights is None:
            return token_loss.mean()
        if weights.shape != targets.shape:
            raise ValueError("loss_weights shape mismatch")
        valid_weights = weights[valid].to(token_loss.dtype)
        if torch.any(~torch.isfinite(valid_weights)) or torch.any(valid_weights <= 0):
            raise ValueError("loss_weights must be finite and strictly positive")
        return torch.sum(token_loss * valid_weights) / torch.sum(valid_weights)

    @torch.no_grad()
    def predict_action(
        self,
        states: np.ndarray | torch.Tensor,
        actions: np.ndarray | torch.Tensor,
        returns_to_go: np.ndarray | torch.Tensor,
        intent: Optional[np.ndarray | torch.Tensor] = None,
        task_id: Optional[int] = None,
        timesteps: Optional[np.ndarray | torch.Tensor] = None,
        device: Optional[torch.device | str] = None,
    ) -> int:
        self.eval()
        model_device = torch.device(device) if device is not None else next(self.parameters()).device
        state_tensor = torch.as_tensor(states, dtype=torch.float32, device=model_device)
        if state_tensor.ndim == 2:
            state_tensor = state_tensor.unsqueeze(0)
        state_tensor = state_tensor[:, -self.context_len:]
        length = state_tensor.shape[1]
        action_tensor = torch.as_tensor(actions, dtype=torch.long, device=model_device)
        if action_tensor.ndim == 1:
            action_tensor = action_tensor.unsqueeze(0)
        action_tensor = action_tensor[:, -length:]
        rtg_tensor = torch.as_tensor(returns_to_go, dtype=torch.float32, device=model_device)
        if rtg_tensor.ndim == 1:
            rtg_tensor = rtg_tensor[None, :, None]
        elif rtg_tensor.ndim == 2:
            rtg_tensor = rtg_tensor.unsqueeze(-1)
        rtg_tensor = rtg_tensor[:, -length:]
        if timesteps is None:
            time_tensor = torch.arange(length, device=model_device).unsqueeze(0)
        else:
            time_tensor = torch.as_tensor(timesteps, dtype=torch.long, device=model_device)
            if time_tensor.ndim == 1:
                time_tensor = time_tensor.unsqueeze(0)
            time_tensor = time_tensor[:, -length:]
        mask = torch.ones(1, length, dtype=torch.bool, device=model_device)
        intents = None
        task_ids = None
        if self.intent_mode == "continuous":
            intents = torch.as_tensor(intent, dtype=torch.float32, device=model_device)
            if intents.ndim == 1:
                intents = intents.unsqueeze(0)
        elif self.intent_mode == "categorical":
            if task_id is None:
                raise ValueError("task_id is required for categorical ICDT")
            task_ids = torch.tensor([task_id], dtype=torch.long, device=model_device)
        logits = self(
            state_tensor, action_tensor, rtg_tensor, time_tensor, mask,
            intents=intents, task_ids=task_ids,
        )
        return int(logits[0, -1].argmax().item())

    def save_checkpoint(self, path: str, **metadata: Any) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({
            "schema_version": SCHEMA_VERSION,
            "model_config": self.get_config(),
            "model_state": self.state_dict(),
            "metadata": metadata,
        }, path)

    @classmethod
    def load_checkpoint(
        cls, path: str, map_location: str | torch.device = "cpu",
    ) -> tuple["IntentConditionedDT", Dict[str, Any]]:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
        if checkpoint.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Checkpoint schema mismatch: {checkpoint.get('schema_version')}")
        model = cls(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state"])
        return model, dict(checkpoint.get("metadata", {}))


def build_icdt(**overrides: Any) -> IntentConditionedDT:
    return IntentConditionedDT(intent_mode="continuous", encoder_type="grouped", **overrides)


def build_vanilla_dt(**overrides: Any) -> IntentConditionedDT:
    return IntentConditionedDT(intent_mode="none", encoder_type="flat", **overrides)
