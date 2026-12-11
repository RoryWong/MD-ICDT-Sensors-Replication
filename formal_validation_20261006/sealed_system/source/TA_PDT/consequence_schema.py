"""Stable v3 action-consequence data contract."""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Dict, Tuple

SCHEMA_VERSION = "service_consequence_v3_20260930"
OBS_DIM = 59
INTENT_DIM = 11
NUM_ACTIONS = 5
DEFAULT_HORIZONS = (15, 30, 90, 150)
TARGET_NAMES = (
    "discounted_return", "qos_satisfaction_rate", "hard_violation_rate",
    "hard_violation_any", "outage_rate", "p05_throughput_mbps",
    "p95_latency_ms", "p95_packet_loss_rate", "handover_completed",
    "completed_handovers",
)
HISTORY_ALIGNMENT = "state_t_with_previous_realized_action_and_reward"


@dataclass(frozen=True)
class ConsequenceManifest:
    schema_version: str
    split: str
    context_len: int
    horizons: Tuple[int, ...]
    gamma: float
    n_episodes: int
    n_anchors: int
    base_seed: int
    continuation_policy: str
    scenario_counts: Dict[str, int]
    service_counts: Dict[str, int]
    sha256: str = ""
    anchor_reason_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
