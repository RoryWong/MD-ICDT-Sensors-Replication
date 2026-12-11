"""Offline validation and threshold calibration for ICAM v6 interventions."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from consequence_dataset import ConsequenceDataset, ConsequenceNormalization, load_arrays
from model_consequence import model_from_checkpoint


def _safe_metric(metric, truth, score):
    return float(metric(truth, score)) if len(np.unique(truth)) > 1 else float("nan")


def _group_metrics(values, safe_true, safe_probability, harm_true, harm_probability, valid):
    result = {}
    for value in np.unique(values):
        rows = values == value
        mask = rows[:, None] & valid
        truth = safe_true[mask].astype(np.int64)
        harm = harm_true[mask].astype(np.int64)
        result[str(value)] = {
            "anchors": int(rows.sum()), "candidate_rows": int(mask.sum()),
            "safe_prevalence": float(truth.mean()) if len(truth) else float("nan"),
            "safe_auprc": _safe_metric(average_precision_score, truth, safe_probability[mask]),
            "safe_auroc": _safe_metric(roc_auc_score, truth, safe_probability[mask]),
            "harm_auprc": _safe_metric(average_precision_score, harm, harm_probability[mask]),
        }
    return result


def validate(paths, data_path, device="cuda"):
    arrays = load_arrays(data_path)
    models, stats = [], None
    for path in paths:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model, _ = model_from_checkpoint(checkpoint, device)
        model.eval(); models.append(model)
        current = ConsequenceNormalization.from_json(checkpoint["normalization"])
        if stats is None:
            stats = current
        else:
            for key in ("outcome_mean", "outcome_std", "candidate_history_mean",
                        "candidate_history_std"):
                if not np.allclose(getattr(stats, key), getattr(current, key)):
                    raise ValueError(f"Ensemble normalization mismatch: {key}")

    dataset = ConsequenceDataset(arrays, stats); outputs = []
    with torch.no_grad():
        for index in range(len(dataset)):
            batch = {key: value[None].to(device) for key, value in dataset[index].items()}
            members = [model(batch["states"], batch["past_actions"], batch["past_rewards"],
                             batch["attention_mask"], batch["intent"],
                             batch["candidate_features"], batch["candidate_history"],
                             batch["fallback_action"]) for model in models]
            outputs.append({key: torch.stack([member[key] for member in members]).cpu().numpy()[:, 0]
                            for key in members[0]})

    def collect(key):
        return np.asarray([row[key] for row in outputs])

    fallback = arrays["fallback_actions"].astype(np.int64)
    outcome = arrays["outcomes"][:, :, -1]
    index = np.arange(len(outcome)); action_axis = np.arange(outcome.shape[1])[None]
    delta_return = outcome[:, :, 0] - outcome[index, fallback, None, 0]
    delta_qos = outcome[:, :, 1] - outcome[index, fallback, None, 1]
    delta_hard = outcome[:, :, 2] - outcome[index, fallback, None, 2]
    nonfallback = action_axis != fallback[:, None]
    legal = arrays["legal_masks"].astype(bool)
    valid = nonfallback & legal
    harm_true = ((delta_return < 0) | (delta_qos < 0) | (delta_hard > 0))
    safe_true = ((delta_return > 0.02) & (delta_qos >= 0) & (delta_hard <= 0))
    harm_true &= nonfallback; safe_true &= nonfallback

    predicted_delta = collect("delta_return_quantiles")[:, :, :, -1, 1]
    predicted_delta = predicted_delta * float(stats.outcome_std[-1, 0])
    median_delta = predicted_delta.mean(1)
    uncertainty = predicted_delta.std(1) if len(models) > 1 else np.zeros_like(median_delta)
    harm_probability = (1.0 / (1.0 + np.exp(-collect("harm_logit")[:, :, :, -1]))).max(1)
    safe_probability = (1.0 / (1.0 + np.exp(
        -collect("safe_improvement_logit")[:, :, :, -1]))).min(1)

    calibration = []
    for margin in (0.0, 0.02, 0.05, 0.10):
        for safe_threshold in (0.40, 0.50, 0.60, 0.70, 0.80):
            for harm_threshold in (0.20, 0.30, 0.40, 0.50):
                allowed = (valid & (median_delta > margin)
                           & (safe_probability >= safe_threshold)
                           & (harm_probability <= harm_threshold))
                score = np.where(allowed, median_delta, -np.inf)
                action = score.argmax(1); take = np.isfinite(score[index, action])
                count = int(take.sum())
                calibration.append({
                    "min_return_median": margin,
                    "min_safe_probability": safe_threshold,
                    "max_harm_probability": harm_threshold,
                    "n_takeovers": count, "anchor_coverage": float(take.mean()),
                    "n_environments": int(len(np.unique(arrays["env_seeds"][take]))) if count else 0,
                    "precision_safe_improvement": (float(safe_true[index[take], action[take]].mean())
                                                   if count else float("nan")),
                    "empirical_harm_rate": (float(harm_true[index[take], action[take]].mean())
                                            if count else float("nan")),
                    "mean_delta_return": (float(delta_return[index[take], action[take]].mean())
                                          if count else float("nan")),
                    "mean_delta_qos": (float(delta_qos[index[take], action[take]].mean())
                                       if count else float("nan")),
                    "mean_delta_hard": (float(delta_hard[index[take], action[take]].mean())
                                        if count else float("nan")),
                    "mean_uncertainty": (float(uncertainty[index[take], action[take]].mean())
                                         if count else float("nan")),
                })

    flat_truth = safe_true[valid].astype(np.int64)
    flat_harm = harm_true[valid].astype(np.int64)
    predicted_best = np.where(valid, median_delta, -np.inf).argmax(1)
    true_best = np.where(legal, delta_return, -np.inf).argmax(1)
    result = {
        "n_anchors": int(len(outcome)), "n_models": int(len(models)),
        "n_environments": int(len(np.unique(arrays["env_seeds"]))),
        "safe_prevalence_nonfallback_legal": float(flat_truth.mean()),
        "safe_auprc": _safe_metric(average_precision_score, flat_truth, safe_probability[valid]),
        "safe_auroc": _safe_metric(roc_auc_score, flat_truth, safe_probability[valid]),
        "safe_brier": float(brier_score_loss(flat_truth, safe_probability[valid])),
        "harm_prevalence_nonfallback_legal": float(flat_harm.mean()),
        "harm_auprc": _safe_metric(average_precision_score, flat_harm, harm_probability[valid]),
        "harm_auroc": _safe_metric(roc_auc_score, flat_harm, harm_probability[valid]),
        "harm_brier": float(brier_score_loss(flat_harm, harm_probability[valid])),
        "top1_delta_return_accuracy": float(np.mean(predicted_best == true_best)),
        "delta_return_mae": float(np.mean(np.abs(median_delta[valid] - delta_return[valid]))),
        "by_phase": _group_metrics(arrays["anchor_reasons"], safe_true, safe_probability,
                                   harm_true, harm_probability, valid),
        "by_scenario": _group_metrics(arrays["scenario_names"], safe_true, safe_probability,
                                      harm_true, harm_probability, valid),
        "calibration_grid": calibration,
    }
    feasible = [row for row in calibration if row["n_takeovers"] >= max(10, len(outcome) // 20)
                and row["n_environments"] >= max(3, len(np.unique(arrays["env_seeds"])) // 4)
                and row["empirical_harm_rate"] <= 0.20]
    result["recommended_thresholds"] = (max(feasible, key=lambda row: (
        row["mean_delta_return"], row["precision_safe_improvement"], row["anchor_coverage"]
    )) if feasible else None)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--data", required=True); parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="")
    args = parser.parse_args(); result = validate(args.checkpoints, args.data, args.device)
    text = json.dumps(result, indent=2, allow_nan=True); print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle: handle.write(text + "\n")


if __name__ == "__main__": main()
