"""Selective ICAM v5 loss aligned to conservative fallback takeover."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def pinball(pred, target, quantiles=(0.1, 0.5, 0.9), mask=None):
    error = target.unsqueeze(-1) - pred
    q = torch.tensor(quantiles, device=pred.device, dtype=pred.dtype)
    loss = torch.maximum(q * error, (q - 1) * error)
    if mask is not None:
        expanded = mask.bool().unsqueeze(-1).expand_as(loss)
        return loss[expanded].mean() if expanded.any() else loss.sum() * 0.0
    return loss.mean()


def _crossing(pred):
    return (F.relu(pred[..., 0] - pred[..., 1]).mean()
            + F.relu(pred[..., 1] - pred[..., 2]).mean())


def relative_targets(target, fallback_actions):
    """Return direct fallback deltas and the asymmetric takeover-harm label."""
    batch, _, horizons, _ = target.shape
    indices = fallback_actions.long().view(batch, 1, 1, 1).expand(-1, 1, horizons, target.shape[-1])
    fallback = target.gather(1, indices)
    delta_return = target[..., 0] - fallback[..., 0]
    delta_qos = target[..., 1] - fallback[..., 1]
    delta_hard = target[..., 2] - fallback[..., 2]
    harm = ((delta_return < 0.0) | (delta_qos < 0.0) | (delta_hard > 0.0)).to(target.dtype)
    # Executing the fallback is not a takeover and is always the reference zero.
    fallback_rows = torch.nn.functional.one_hot(
        fallback_actions.long(), target.shape[1],
    ).to(torch.bool).view(batch, target.shape[1], 1)
    harm = torch.where(fallback_rows, torch.zeros_like(harm), harm)
    return delta_return, delta_qos, delta_hard, harm


def consequence_loss(pred, target, fallback_actions, harm_target=None,
                     safe_improvement_target=None, legal_mask=None, ranking_weight=0.2,
                     harm_positive_weight=3.0, safe_positive_weight=4.0,
                     absolute_weight=0.15):
    delta_return, delta_qos, delta_hard, harm = relative_targets(target, fallback_actions)
    batch, actions, horizons = delta_return.shape
    fallback_rows = torch.nn.functional.one_hot(
        fallback_actions.long(), actions,
    ).to(torch.bool).view(batch, actions, 1)
    valid = (torch.ones_like(delta_return, dtype=torch.bool) if legal_mask is None else
             (legal_mask.bool().unsqueeze(-1) | fallback_rows).expand(-1, -1, horizons))
    loss_delta_return = pinball(pred["delta_return_quantiles"], delta_return, mask=valid)
    loss_delta_qos = pinball(pred["delta_qos_quantiles"], delta_qos, mask=valid)
    loss_delta_hard = pinball(pred["delta_hard_quantiles"], delta_hard, mask=valid)
    harm = harm if harm_target is None else harm_target
    harm_element = F.binary_cross_entropy_with_logits(pred["harm_logit"], harm, reduction="none")
    harm_weights = torch.where(harm > 0.5, harm_positive_weight, 1.0)
    loss_harm = (harm_element * harm_weights)[valid].mean()
    if safe_improvement_target is None:
        safe_improvement_target = ((delta_return > 0.02) & (delta_qos >= 0.0)
                                   & (delta_hard <= 0.0)).to(target.dtype)
    safe_element = F.binary_cross_entropy_with_logits(
        pred["safe_improvement_logit"], safe_improvement_target, reduction="none",
    )
    safe_weights = torch.where(safe_improvement_target > 0.5, safe_positive_weight, 1.0)
    loss_safe = (safe_element * safe_weights)[valid].mean()

    # Ranking is deliberately candidate-vs-fallback, because arbitrary pairwise
    # accuracy is not the deployment decision.
    predicted_delta = pred["delta_return_quantiles"][..., 1]
    informative = (delta_return.abs() > 0.02) & valid & ~fallback_rows
    ranking = (F.softplus(-torch.sign(delta_return[informative])
                          * predicted_delta[informative]).mean()
               if informative.any() else predicted_delta.sum() * 0.0)

    ret = target[..., 0]
    loss_return = pinball(pred["return_quantiles"], ret, mask=valid)
    def masked_bce(logit, value):
        return F.binary_cross_entropy_with_logits(logit[valid], value[valid])
    def masked_huber(value, truth):
        return F.huber_loss(value[valid], truth[valid])
    binary = (masked_bce(pred["qos_sat_logit"], target[..., 1])
              + masked_bce(pred["hard_any_logit"], target[..., 3])
              + masked_bce(pred["handover_logit"], target[..., 8]))
    rates = (masked_bce(pred["hard_rate_logit"], target[..., 2])
             + masked_bce(pred["outage_logit"], target[..., 4]))
    continuous = (masked_huber(pred["throughput"], target[..., 5])
                  + masked_huber(pred["latency"], target[..., 6])
                  + masked_huber(pred["packet_loss"], target[..., 7])
                  + masked_huber(pred["handover_count"], target[..., 9]))
    absolute = loss_return + binary + rates + continuous
    crossing = (_crossing(pred["delta_return_quantiles"])
                + _crossing(pred["delta_qos_quantiles"])
                + _crossing(pred["delta_hard_quantiles"])
                + _crossing(pred["return_quantiles"]))
    total = (loss_delta_return + loss_delta_qos + loss_delta_hard + loss_harm + loss_safe
             + ranking_weight * ranking + absolute_weight * absolute + 0.05 * crossing)
    return total, {
        "total": total.detach(), "delta_return": loss_delta_return.detach(),
        "delta_qos": loss_delta_qos.detach(), "delta_hard": loss_delta_hard.detach(),
        "harm": loss_harm.detach(), "safe_improvement": loss_safe.detach(),
        "ranking": ranking.detach(),
        "absolute": absolute.detach(),
    }
