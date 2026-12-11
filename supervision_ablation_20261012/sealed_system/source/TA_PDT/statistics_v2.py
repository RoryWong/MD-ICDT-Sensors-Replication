#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Episode-level paired statistics for closed-loop policy comparisons."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy import stats


DEFAULT_DIRECTIONS = {
    "total_return": True,
    "discounted_return": True,
    "normalized_score": True,
    "qos_satisfaction_rate": True,
    "mean_throughput_mbps": True,
    "regret": False,
    "hard_violation_rate": False,
    "outage_rate": False,
    "p95_latency_ms": False,
    "mean_packet_loss_rate": False,
    "mean_relative_network_cost": False,
    "switch_rate_per_hour": False,
    "max_consecutive_outage_steps": False,
    "max_consecutive_hard_violation_steps": False,
    "intent_recovery_time_s": False,
    "post_shift_violation_auc": False,
    "safety_fallback_rate": False,
}


def _mapping(row: Any) -> Dict[str, Any]:
    return asdict(row) if is_dataclass(row) else dict(row)


def _pair_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        row.get("seed"), row.get("episode_id"), row.get("env_seed"),
        row.get("traj_seed"), row.get("service_type"), row.get("scenario"),
    )


def _bootstrap_mean_ci(
    differences: np.ndarray, n_bootstrap: int, rng: np.random.RandomState,
) -> Tuple[float, float]:
    if len(differences) == 1:
        value = float(differences[0])
        return value, value
    indices = rng.randint(0, len(differences), size=(n_bootstrap, len(differences)))
    means = differences[indices].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _holm_adjust(p_values: Sequence[float]) -> List[float]:
    count = len(p_values)
    order = np.argsort(np.asarray(p_values, dtype=np.float64))
    adjusted = np.ones(count, dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * float(p_values[index]))
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted.astype(float).tolist()


def compare_policies(
    rows: Iterable[Any],
    reference_policy: str = "ICDT",
    metrics: Sequence[str] = tuple(DEFAULT_DIRECTIONS),
    n_bootstrap: int = 5000,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """Compare the reference with every policy on exactly paired episodes."""
    records = [_mapping(row) for row in rows]
    policies = sorted({row["policy"] for row in records if row["policy"] != reference_policy})
    if reference_policy not in {row["policy"] for row in records}:
        raise ValueError(f"Reference policy {reference_policy!r} is absent")
    rng = np.random.RandomState(seed)
    output: List[Dict[str, Any]] = []
    reference_rows = {
        _pair_key(row): row for row in records if row["policy"] == reference_policy
    }
    for other in policies:
        other_rows = {_pair_key(row): row for row in records if row["policy"] == other}
        common = sorted(set(reference_rows) & set(other_rows), key=str)
        if not common:
            continue
        for metric in metrics:
            if metric not in reference_rows[common[0]] or metric not in other_rows[common[0]]:
                raise KeyError(f"Metric {metric!r} missing from evaluation rows")
            ref = np.asarray([reference_rows[key][metric] for key in common], dtype=np.float64)
            alt = np.asarray([other_rows[key][metric] for key in common], dtype=np.float64)
            valid = np.isfinite(ref) & np.isfinite(alt)
            ref, alt = ref[valid], alt[valid]
            differences = ref - alt
            if not len(differences):
                continue
            ci_low, ci_high = _bootstrap_mean_ci(differences, n_bootstrap, rng)
            if len(differences) > 1:
                t_result = stats.ttest_rel(ref, alt)
                t_stat, t_p = float(t_result.statistic), float(t_result.pvalue)
                std = float(np.std(differences, ddof=1))
                effect_dz = float(np.mean(differences) / std) if std > 1e-12 else 0.0
            else:
                t_stat, t_p, effect_dz = float("nan"), float("nan"), float("nan")
            if np.allclose(differences, 0.0):
                w_stat, w_p = 0.0, 1.0
            else:
                wilcoxon = stats.wilcoxon(differences, zero_method="wilcox", alternative="two-sided")
                w_stat, w_p = float(wilcoxon.statistic), float(wilcoxon.pvalue)
            higher_is_better = bool(DEFAULT_DIRECTIONS.get(metric, True))
            oriented = differences if higher_is_better else -differences
            output.append({
                "analysis_unit": "episode_within_training_seed",
                "reference_policy": reference_policy,
                "comparison_policy": other,
                "metric": metric,
                "higher_is_better": higher_is_better,
                "n_pairs": int(len(differences)),
                "reference_mean": float(ref.mean()),
                "comparison_mean": float(alt.mean()),
                "raw_mean_difference_reference_minus_comparison": float(differences.mean()),
                "oriented_improvement": float(oriented.mean()),
                "bootstrap_ci95_low": ci_low,
                "bootstrap_ci95_high": ci_high,
                "paired_effect_size_dz": effect_dz,
                "paired_t_statistic": t_stat,
                "paired_t_p": t_p,
                "wilcoxon_statistic": w_stat,
                "wilcoxon_p": w_p,
            })
    adjusted = _holm_adjust([row["wilcoxon_p"] for row in output]) if output else []
    for row, value in zip(output, adjusted):
        row["wilcoxon_p_holm"] = value
    return output


def compare_policies_by_seed(
    rows: Iterable[Any],
    reference_policy: str = "ICDT",
    metrics: Sequence[str] = tuple(DEFAULT_DIRECTIONS),
    n_bootstrap: int = 5000,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """Conservative paired inference using independent training seeds.

    Each policy/seed value is first averaged across the locked evaluation
    episodes.  Statistical tests and bootstrap resampling then operate on
    training seeds, preventing the same 25 environment episodes repeated under
    five model initializations from being treated as 125 independent samples.
    """
    records = [_mapping(row) for row in rows]
    policy_names = {row["policy"] for row in records}
    if reference_policy not in policy_names:
        raise ValueError(f"Reference policy {reference_policy!r} is absent")
    policies = sorted(policy_names - {reference_policy})
    rng = np.random.RandomState(seed)
    output: List[Dict[str, Any]] = []

    for other in policies:
        for metric in metrics:
            grouped: Dict[Tuple[str, Any], List[float]] = {}
            for row in records:
                if row["policy"] not in {reference_policy, other}:
                    continue
                if metric not in row:
                    raise KeyError(f"Metric {metric!r} missing from evaluation rows")
                grouped.setdefault((row["policy"], row.get("seed")), []).append(
                    float(row[metric]),
                )
            reference_seeds = {
                key[1] for key in grouped if key[0] == reference_policy
            }
            comparison_seeds = {key[1] for key in grouped if key[0] == other}
            common_seeds = sorted(reference_seeds & comparison_seeds, key=str)
            if not common_seeds:
                continue
            ref = np.asarray([
                np.mean(grouped[(reference_policy, value)]) for value in common_seeds
            ], dtype=np.float64)
            alt = np.asarray([
                np.mean(grouped[(other, value)]) for value in common_seeds
            ], dtype=np.float64)
            valid = np.isfinite(ref) & np.isfinite(alt)
            ref, alt = ref[valid], alt[valid]
            differences = ref - alt
            if not len(differences):
                continue
            ci_low, ci_high = _bootstrap_mean_ci(differences, n_bootstrap, rng)
            if len(differences) > 1:
                t_result = stats.ttest_rel(ref, alt)
                t_stat, t_p = float(t_result.statistic), float(t_result.pvalue)
                std = float(np.std(differences, ddof=1))
                effect_dz = float(np.mean(differences) / std) if std > 1e-12 else 0.0
            else:
                t_stat, t_p, effect_dz = float("nan"), float("nan"), float("nan")
            if np.allclose(differences, 0.0):
                w_stat, w_p = 0.0, 1.0
            else:
                wilcoxon = stats.wilcoxon(
                    differences, zero_method="wilcox", alternative="two-sided",
                )
                w_stat, w_p = float(wilcoxon.statistic), float(wilcoxon.pvalue)
            higher_is_better = bool(DEFAULT_DIRECTIONS.get(metric, True))
            oriented = differences if higher_is_better else -differences
            output.append({
                "analysis_unit": "training_seed_mean",
                "reference_policy": reference_policy,
                "comparison_policy": other,
                "metric": metric,
                "higher_is_better": higher_is_better,
                "n_pairs": int(len(differences)),
                "episodes_per_seed_reference": int(round(np.mean([
                    len(grouped[(reference_policy, value)]) for value in common_seeds
                ]))),
                "episodes_per_seed_comparison": int(round(np.mean([
                    len(grouped[(other, value)]) for value in common_seeds
                ]))),
                "reference_mean": float(ref.mean()),
                "comparison_mean": float(alt.mean()),
                "raw_mean_difference_reference_minus_comparison": float(differences.mean()),
                "oriented_improvement": float(oriented.mean()),
                "bootstrap_ci95_low": ci_low,
                "bootstrap_ci95_high": ci_high,
                "paired_effect_size_dz": effect_dz,
                "paired_t_statistic": t_stat,
                "paired_t_p": t_p,
                "wilcoxon_statistic": w_stat,
                "wilcoxon_p": w_p,
            })
    adjusted = _holm_adjust([row["wilcoxon_p"] for row in output]) if output else []
    for row, value in zip(output, adjusted):
        row["wilcoxon_p_holm"] = value
    return output


def export_statistics(rows: Sequence[Dict[str, Any]], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "paired_statistics.json"), "w", encoding="utf-8") as handle:
        json.dump(list(rows), handle, ensure_ascii=False, indent=2, allow_nan=True)
    if rows:
        with open(os.path.join(output_dir, "paired_statistics.csv"), "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
