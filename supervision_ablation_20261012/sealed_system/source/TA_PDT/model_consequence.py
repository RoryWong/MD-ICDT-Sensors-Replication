"""ICAM v6: temporal candidate consequences for finite fallback interventions."""
from __future__ import annotations

import torch
from torch import nn

from consequence_dataset import CANDIDATE_FEATURE_DIM, CANDIDATE_HISTORY_DIM
from consequence_schema import INTENT_DIM, NUM_ACTIONS, OBS_DIM


ARCHITECTURE_VERSION = "icam_temporal_intervention_v6"


class ActionOutcomeModel(nn.Module):
    def __init__(self, context_len=60, n_horizons=4, hidden_dim=192,
                 num_layers=4, num_heads=6, dropout=0.12,
                 candidate_feature_dim=CANDIDATE_FEATURE_DIM,
                 candidate_history_dim=CANDIDATE_HISTORY_DIM):
        super().__init__()
        self.context_len, self.n_horizons, self.hidden_dim = context_len, n_horizons, hidden_dim
        self.num_layers, self.num_heads, self.dropout = num_layers, num_heads, dropout
        self.candidate_feature_dim = candidate_feature_dim
        self.candidate_history_dim = candidate_history_dim
        self.use_candidate_features = self.relative_to_fallback = True
        self.state = nn.Sequential(nn.Linear(OBS_DIM, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.action = nn.Embedding(NUM_ACTIONS + 1, hidden_dim, padding_idx=NUM_ACTIONS)
        self.reward = nn.Linear(1, hidden_dim)
        self.intent = nn.Sequential(nn.Linear(INTENT_DIM, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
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
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(),
        )
        self.absolute_head = nn.Linear(hidden_dim, n_horizons * 12)
        self.delta_head = nn.Linear(hidden_dim, n_horizons * 9)
        self.harm_head = nn.Linear(hidden_dim, n_horizons)
        self.safe_improvement_head = nn.Linear(hidden_dim, n_horizons)

    def forward(self, states, past_actions, past_rewards, attention_mask, intent,
                candidate_features, candidate_history, fallback_actions):
        batch, length, _ = states.shape
        if length != self.context_len or candidate_history.shape != (
            batch, NUM_ACTIONS, length, self.candidate_history_dim,
        ):
            raise ValueError("Invalid v6 temporal input shape")
        if candidate_features.shape != (batch, NUM_ACTIONS, self.candidate_feature_dim):
            raise ValueError("Invalid candidate feature shape")
        intent_token = self.intent(intent).unsqueeze(1)
        steps = self.state(states) + self.action(past_actions) + self.reward(past_rewards)
        tokens = torch.cat([intent_token, steps], 1)
        tokens = tokens + self.position(torch.arange(length + 1, device=states.device))[None]
        padding = torch.cat([torch.zeros(batch, 1, dtype=torch.bool, device=states.device),
                             ~attention_mask.bool()], 1)
        encoded = self.encoder(tokens, src_key_padding_mask=padding)
        context = encoded[:, -1, None].expand(-1, NUM_ACTIONS, -1)
        intent_all = intent_token.expand(-1, NUM_ACTIONS, -1)
        current_candidate = self.candidate_encoder(candidate_features)
        temporal_input = candidate_history.reshape(batch * NUM_ACTIONS, length, -1)
        _, temporal_hidden = self.candidate_temporal(temporal_input)
        temporal = temporal_hidden[-1].reshape(batch, NUM_ACTIONS, -1)
        fused = self.fusion(torch.cat([context, intent_all, current_candidate, temporal], -1))
        raw = self.absolute_head(fused).view(batch, NUM_ACTIONS, self.n_horizons, 12)
        delta = self.delta_head(fused).view(batch, NUM_ACTIONS, self.n_horizons, 3, 3)
        fallback_mask = torch.nn.functional.one_hot(
            fallback_actions.long(), NUM_ACTIONS,
        ).to(delta.dtype).view(batch, NUM_ACTIONS, 1, 1)
        delta = delta * (1.0 - fallback_mask[..., None])
        return {
            "delta_return_quantiles": delta[..., 0, :],
            "delta_qos_quantiles": delta[..., 1, :],
            "delta_hard_quantiles": delta[..., 2, :],
            "harm_logit": self.harm_head(fused),
            "safe_improvement_logit": self.safe_improvement_head(fused),
            "return_quantiles": raw[..., :3],
            "qos_sat_logit": raw[..., 3], "hard_rate_logit": raw[..., 4],
            "hard_any_logit": raw[..., 5], "outage_logit": raw[..., 6],
            "throughput": raw[..., 7], "latency": raw[..., 8],
            "packet_loss": raw[..., 9], "handover_logit": raw[..., 10],
            "handover_count": raw[..., 11],
        }

    def config(self):
        return {"architecture_version": ARCHITECTURE_VERSION,
                "context_len": self.context_len, "n_horizons": self.n_horizons,
                "hidden_dim": self.hidden_dim, "num_layers": self.num_layers,
                "num_heads": self.num_heads, "dropout": self.dropout,
                "candidate_feature_dim": self.candidate_feature_dim,
                "candidate_history_dim": self.candidate_history_dim}


def model_from_checkpoint(checkpoint: dict, device="cpu"):
    config = dict(checkpoint.get("model_config", {}))
    if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError("This code accepts only ICAM v6; use an archived ZIP for historical models")
    required = ("context_len", "n_horizons", "hidden_dim", "num_layers", "num_heads",
                "dropout", "candidate_feature_dim", "candidate_history_dim")
    model = ActionOutcomeModel(**{key: config[key] for key in required}).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model, config
