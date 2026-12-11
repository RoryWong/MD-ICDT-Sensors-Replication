"""Absolute consequence loss for the model-dominant ICAM critic."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def pinball(
    prediction: torch.Tensor, target: torch.Tensor,
    quantiles=(0.1, 0.5, 0.9), mask: torch.Tensor | None = None,
) -> torch.Tensor:
    error = target.unsqueeze(-1) - prediction
    q = torch.tensor(quantiles, device=prediction.device, dtype=prediction.dtype)
    loss = torch.maximum(q * error, (q - 1.0) * error)
    if mask is None:
        return loss.mean()
    expanded = mask.bool().unsqueeze(-1).expand_as(loss)
    return loss[expanded].mean() if expanded.any() else loss.sum() * 0.0


def _crossing(prediction: torch.Tensor) -> torch.Tensor:
    return (
        F.relu(prediction[..., 0] - prediction[..., 1]).mean()
        + F.relu(prediction[..., 1] - prediction[..., 2]).mean()
    )


def absolute_consequence_loss(
    prediction: dict[str, torch.Tensor], target: torch.Tensor,
    legal_mask: torch.Tensor | None = None, crossing_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Fit absolute outcomes; no rule-relative deltas or fallback labels exist."""
    if target.ndim != 4 or target.shape[-1] != 10:
        raise ValueError("Expected [batch, action, horizon, 10] outcome target")
    if prediction["return_quantiles"].shape[2] != target.shape[2]:
        raise ValueError(
            f"Consequence head predicts {prediction['return_quantiles'].shape[2]} horizons "
            f"but target carries {target.shape[2]}; horizon-count mismatch would silently "
            "broadcast a shorter target across a wider head"
        )
    valid = torch.ones_like(target[..., 0], dtype=torch.bool)
    if legal_mask is not None:
        # Branch outcomes remain useful critic supervision even when an action
        # is momentarily blocked.  The legal mask is checked for shape here and
        # applied only during actor/policy selection.
        if legal_mask.shape != target.shape[:2]:
            raise ValueError("Invalid legal-mask shape")

    return_loss = pinball(prediction["return_quantiles"], target[..., 0], mask=valid)

    def bce(key: str, index: int) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            prediction[key][valid], target[..., index][valid],
        )

    def huber(key: str, index: int) -> torch.Tensor:
        return F.huber_loss(prediction[key][valid], target[..., index][valid])

    qos_loss = bce("qos_sat_logit", 1)
    hard_rate_loss = bce("hard_rate_logit", 2)
    hard_any_loss = bce("hard_any_logit", 3)
    outage_loss = bce("outage_logit", 4)
    continuous_loss = (
        huber("throughput", 5) + huber("latency", 6)
        + huber("packet_loss", 7) + huber("handover_count", 9)
    )
    handover_loss = bce("handover_logit", 8)
    crossing = _crossing(prediction["return_quantiles"])
    total = (
        return_loss + qos_loss + hard_rate_loss + hard_any_loss + outage_loss
        + continuous_loss + handover_loss + crossing_weight * crossing
    )
    return total, {
        "total": total.detach(),
        "return": return_loss.detach(),
        "qos": qos_loss.detach(),
        "hard_rate": hard_rate_loss.detach(),
        "hard_any": hard_any_loss.detach(),
        "outage": outage_loss.detach(),
        "continuous": continuous_loss.detach(),
        "handover": handover_loss.detach(),
        "crossing": crossing.detach(),
    }
