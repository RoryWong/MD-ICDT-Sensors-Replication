"""MD-ICDT: model-dominant intent-conditioned actor and absolute critic."""
from __future__ import annotations

import torch
from torch import nn

from consequence_schema import INTENT_DIM, NUM_ACTIONS, OBS_DIM
from mdict_dataset import CANDIDATE_FEATURE_DIM, CANDIDATE_HISTORY_DIM


ARCHITECTURE_VERSION = "h_mdict_service_v3"
GLOBAL_STATE_DIM = 9


class MDICTModel(nn.Module):
    """Candidate-equivariant sequential actor with an absolute consequence critic.

    Candidate-specific observation channels never enter a flattened global
    encoder.  They are processed by shared candidate encoders, which makes the
    actor and critic equivariant to a consistent permutation of network slots.
    Historical action identity is represented by the serving/previous-request
    flags in candidate histories instead of an action-ID embedding.
    """

    def __init__(
        self, context_len: int = 60, n_horizons: int = 4, hidden_dim: int = 192,
        num_layers: int = 4, num_heads: int = 6, dropout: float = 0.12,
        candidate_feature_dim: int = CANDIDATE_FEATURE_DIM,
        candidate_history_dim: int = CANDIDATE_HISTORY_DIM,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.context_len = int(context_len)
        self.n_horizons = int(n_horizons)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.dropout = float(dropout)
        self.candidate_feature_dim = int(candidate_feature_dim)
        self.candidate_history_dim = int(candidate_history_dim)
        self.rule_relative = False
        self.model_dominant = True

        self.global_state = nn.Sequential(
            nn.Linear(GLOBAL_STATE_DIM, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim),
        )
        self.reward = nn.Linear(1, hidden_dim)
        self.intent = nn.Sequential(
            nn.Linear(INTENT_DIM, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim),
        )
        self.return_condition = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim),
        )
        self.position = nn.Embedding(context_len + 1, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            hidden_dim, num_heads, hidden_dim * 4, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers, norm=nn.LayerNorm(hidden_dim), enable_nested_tensor=False,
        )
        self.candidate_encoder = nn.Sequential(
            nn.Linear(candidate_feature_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
        )
        self.candidate_temporal = nn.GRU(
            candidate_history_dim, hidden_dim // 2, num_layers=2,
            dropout=dropout, batch_first=True,
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3 + hidden_dim // 2, hidden_dim * 2),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(),
        )
        self.actor_head = nn.Linear(hidden_dim, 1)
        # Per horizon: return q10/q50/q90, QoS, hard-rate, hard-any,
        # outage, throughput, latency, packet loss, handover-any/count.
        self.absolute_head = nn.Linear(hidden_dim, n_horizons * 12)

    @staticmethod
    def _global_channels(states: torch.Tensor) -> torch.Tensor:
        if states.shape[-1] != OBS_DIM:
            raise ValueError(f"Expected {OBS_DIM} state channels")
        return torch.cat((states[..., :5], states[..., 55:59]), dim=-1)

    def forward(
        self, states: torch.Tensor, past_actions: torch.Tensor,
        past_rewards: torch.Tensor, attention_mask: torch.Tensor,
        intent: torch.Tensor, candidate_features: torch.Tensor,
        candidate_history: torch.Tensor, desired_return: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del past_actions  # Candidate flags carry action identity equivariantly.
        batch, length, _ = states.shape
        expected_history = (batch, NUM_ACTIONS, length, self.candidate_history_dim)
        if length != self.context_len or candidate_history.shape != expected_history:
            raise ValueError("Invalid MD-ICDT temporal input shape")
        if candidate_features.shape != (batch, NUM_ACTIONS, self.candidate_feature_dim):
            raise ValueError("Invalid candidate feature shape")
        if attention_mask.shape != (batch, length) or not torch.all(attention_mask.any(dim=1)):
            raise ValueError("Every sequence must contain at least one observed step")

        from information_contract import visible_tensor
        intent_token = self.intent(visible_tensor(intent)).unsqueeze(1)
        steps = self.global_state(self._global_channels(states)) + self.reward(past_rewards)
        tokens = torch.cat((intent_token, steps), dim=1)
        positions = torch.arange(length + 1, device=states.device)
        tokens = tokens + self.position(positions)[None]
        padding = torch.cat((
            torch.zeros(batch, 1, dtype=torch.bool, device=states.device),
            ~attention_mask.bool(),
        ), dim=1)
        causal = torch.triu(
            torch.ones(length + 1, length + 1, dtype=torch.bool, device=states.device),
            diagonal=1,
        )
        encoded = self.encoder(tokens, mask=causal, src_key_padding_mask=padding)
        context = encoded[:, -1, None].expand(-1, NUM_ACTIONS, -1)
        intent_all = intent_token.expand(-1, NUM_ACTIONS, -1)
        current_candidate = self.candidate_encoder(candidate_features)
        temporal_input = candidate_history.reshape(batch * NUM_ACTIONS, length, -1)
        _, temporal_hidden = self.candidate_temporal(temporal_input)
        temporal = temporal_hidden[-1].reshape(batch, NUM_ACTIONS, -1)
        fused = self.fusion(torch.cat(
            (context, intent_all, current_candidate, temporal), dim=-1,
        ))
        if desired_return is None:
            desired_return = torch.zeros(batch, 1, device=states.device, dtype=states.dtype)
        if desired_return.shape != (batch, 1):
            raise ValueError("desired_return must have shape [batch, 1]")
        return_gate = 1.0 + 0.5 * torch.tanh(
            self.return_condition(desired_return),
        ).unsqueeze(1)
        actor_fused = fused * return_gate
        raw = self.absolute_head(fused).view(batch, NUM_ACTIONS, self.n_horizons, 12)
        return {
            "actor_logits": self.actor_head(actor_fused).squeeze(-1),
            "return_quantiles": raw[..., :3],
            "qos_sat_logit": raw[..., 3],
            "hard_rate_logit": raw[..., 4],
            "hard_any_logit": raw[..., 5],
            "outage_logit": raw[..., 6],
            "throughput": raw[..., 7],
            "latency": raw[..., 8],
            "packet_loss": raw[..., 9],
            "handover_logit": raw[..., 10],
            "handover_count": raw[..., 11],
        }

    def config(self) -> dict:
        return {
            "architecture_version": ARCHITECTURE_VERSION,
            "context_len": self.context_len,
            "n_horizons": self.n_horizons,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "dropout": self.dropout,
            "candidate_feature_dim": self.candidate_feature_dim,
            "candidate_history_dim": self.candidate_history_dim,
        }


def model_from_checkpoint(checkpoint: dict, device: str | torch.device = "cpu"):
    if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError("Checkpoint is not an MD-ICDT v1 checkpoint")
    config = dict(checkpoint["model_config"])
    config.pop("architecture_version", None)
    model = MDICTModel(**config).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model, config
