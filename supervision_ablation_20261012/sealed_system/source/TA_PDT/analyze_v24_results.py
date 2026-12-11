#!/usr/bin/env python3
"""Audit and visualize the frozen closed-loop v2.4 formal experiment."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RUN_DIR = Path(__file__).resolve().parent / "experiments_v22" / "paper_maritime_adverse_v24"
RESULT_DIR = RUN_DIR / "results"
OUT_DIR = RUN_DIR / "paper_audit_v24"
SCENARIOS = [
    "coastal_nominal", "open_sea_variable",
    "heavy_weather_partial_obs", "compound_emergency_ood",
]
SCENARIO_LABELS = {
    "coastal_nominal": "Coastal\nnominal",
    "open_sea_variable": "Open-sea\nvariable",
    "heavy_weather_partial_obs": "Heavy weather\npartial obs.",
    "compound_emergency_ood": "Compound\nemergency OOD",
}
METHODS = ["DP-Oracle", "Hysteresis", "ICDT-SafetyShield", "ICDT", "Vanilla-DT", "CQL"]
COLORS = {
    "DP-Oracle": "#2E3440",
    "Hysteresis": "#7A7F87",
    "ICDT-SafetyShield": "#1F77B4",
    "ICDT": "#E07A3F",
    "Vanilla-DT": "#8F63B8",
    "CQL": "#6BAF92",
}


def seed_mean_table(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "normalized_score", "qos_satisfaction_rate", "hard_violation_rate",
        "switch_rate_per_hour", "intent_recovery_time_s",
        "post_shift_violation_auc", "safety_fallback_rate",
    ]
    return frame.groupby(["seed", "scenario", "policy"], as_index=False)[metrics].mean()


def paired_bootstrap(values: np.ndarray, seed: int = 240812, draws: int = 20000) -> tuple[float, float, float]:
    """Resample observed paired seed effects; this never creates simulated experiment data."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    sampled = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.quantile(sampled, 0.025)), float(np.quantile(sampled, 0.975))


def paired_effects(seed_rows: pd.DataFrame) -> pd.DataFrame:
    records = []
    for scenario in SCENARIOS:
        subset = seed_rows[seed_rows["scenario"] == scenario]
        pivot = subset.pivot(index="seed", columns="policy")
        comparisons = {
            "Normalized score": pivot["normalized_score"]["ICDT-SafetyShield"] - pivot["normalized_score"]["Hysteresis"],
            "QoS satisfaction": pivot["qos_satisfaction_rate"]["ICDT-SafetyShield"] - pivot["qos_satisfaction_rate"]["Hysteresis"],
            "Hard violation reduction": pivot["hard_violation_rate"]["Hysteresis"] - pivot["hard_violation_rate"]["ICDT-SafetyShield"],
            "Switch-rate relative change": (
                pivot["switch_rate_per_hour"]["ICDT-SafetyShield"]
                - pivot["switch_rate_per_hour"]["Hysteresis"]
            ) / pivot["switch_rate_per_hour"]["Hysteresis"],
        }
        for metric, values in comparisons.items():
            mean, low, high = paired_bootstrap(values.to_numpy())
            records.append({
                "scenario": scenario, "metric": metric, "mean": mean,
                "ci_low": low, "ci_high": high, "n_training_seeds": len(values),
            })
    return pd.DataFrame(records)


def success_table(effects: pd.DataFrame) -> pd.DataFrame:
    criteria = {
        ("coastal_nominal", "Normalized score"): (-2.0, "greater_equal"),
        ("heavy_weather_partial_obs", "QoS satisfaction"): (0.02, "greater_equal"),
        ("heavy_weather_partial_obs", "Hard violation reduction"): (0.02, "greater_equal"),
        ("heavy_weather_partial_obs", "Switch-rate relative change"): (0.10, "less_equal"),
        ("compound_emergency_ood", "QoS satisfaction"): (0.02, "greater_equal"),
        ("compound_emergency_ood", "Hard violation reduction"): (0.02, "greater_equal"),
        ("compound_emergency_ood", "Switch-rate relative change"): (0.10, "less_equal"),
    }
    rows = []
    for (scenario, metric), (threshold, direction) in criteria.items():
        row = effects[(effects.scenario == scenario) & (effects.metric == metric)].iloc[0]
        passed = row["mean"] >= threshold if direction == "greater_equal" else row["mean"] <= threshold
        rows.append({
            **row.to_dict(), "threshold": threshold, "direction": direction,
            "passed": bool(passed),
        })
    return pd.DataFrame(rows)


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def plot_figure(seed_rows: pd.DataFrame, effects: pd.DataFrame) -> None:
    configure_style()
    # Final double-column size: 183 x 142 mm.
    fig = plt.figure(figsize=(7.2047, 5.5906), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.32, 1.0], height_ratios=[1.05, 1.0])
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    # a: scenario-stratified normalized score, mean +/- one training-seed SD.
    summary = (
        seed_rows[seed_rows.policy.isin(METHODS)]
        .groupby(["scenario", "policy"])["normalized_score"]
        .agg(["mean", "std"]).reset_index()
    )
    x = np.arange(len(SCENARIOS), dtype=float)
    offsets = np.linspace(-0.28, 0.28, len(METHODS))
    for offset, method in zip(offsets, METHODS):
        rows = summary[summary.policy == method].set_index("scenario").loc[SCENARIOS]
        ax_a.errorbar(
            x + offset, rows["mean"], yerr=rows["std"].fillna(0),
            fmt="o", ms=3.4 if method in {"ICDT", "ICDT-SafetyShield"} else 2.8,
            lw=0.9, capsize=1.8, color=COLORS[method], label=method, zorder=3,
        )
    ax_a.set_xticks(x, [SCENARIO_LABELS[s] for s in SCENARIOS])
    ax_a.set_ylabel("Normalized closed-loop score")
    ax_a.set_ylim(50, 103)
    ax_a.grid(axis="y", color="#E7E9EC", lw=0.6)
    ax_a.legend(ncol=2, loc="lower left", handletextpad=0.3, columnspacing=0.8)
    ax_a.set_title("Scenario-stratified closed-loop performance", loc="left", fontweight="bold")

    # b: preregistered paired effects, positive is favorable except switching.
    target = effects[
        effects.scenario.isin(["heavy_weather_partial_obs", "compound_emergency_ood"])
        & effects.metric.isin(["QoS satisfaction", "Hard violation reduction"])
    ].copy()
    labels, centers, lows, highs, colors = [], [], [], [], []
    for scenario in ["heavy_weather_partial_obs", "compound_emergency_ood"]:
        for metric in ["QoS satisfaction", "Hard violation reduction"]:
            row = target[(target.scenario == scenario) & (target.metric == metric)].iloc[0]
            labels.append(("Heavy" if scenario.startswith("heavy") else "Compound") + " | " + ("QoS" if metric.startswith("QoS") else "Violation"))
            centers.append(100 * row["mean"])
            lows.append(100 * (row["mean"] - row["ci_low"]))
            highs.append(100 * (row["ci_high"] - row["mean"]))
            colors.append("#C44E52" if row["mean"] < 0.02 else "#2A9D6F")
    ypos = np.arange(len(labels))[::-1]
    ax_b.axvline(0, color="#777777", lw=0.7)
    ax_b.axvline(2, color="#2A9D6F", lw=0.8, ls="--", label="Preregistered target (+2 pp)")
    for y, center, low, high, color in zip(ypos, centers, lows, highs, colors):
        ax_b.errorbar(center, y, xerr=[[low], [high]], fmt="o", color=color, capsize=2, lw=1.0, ms=3.5)
    ax_b.set_yticks(ypos, labels)
    ax_b.set_xlabel("Shield minus Hysteresis (percentage points)\n(violation shown as reduction)")
    ax_b.grid(axis="x", color="#E7E9EC", lw=0.6)
    ax_b.legend(loc="lower right")
    ax_b.set_title("Preregistered target effects (paired seeds)", loc="left", fontweight="bold")

    # c: stability/safety trade-off in target scenarios.
    trade = (
        seed_rows[
            seed_rows.scenario.isin(["heavy_weather_partial_obs", "compound_emergency_ood"])
            & seed_rows.policy.isin(METHODS)
        ]
        .groupby(["scenario", "policy"])[["switch_rate_per_hour", "hard_violation_rate"]]
        .mean().reset_index()
    )
    markers = {"heavy_weather_partial_obs": "o", "compound_emergency_ood": "s"}
    for _, row in trade.iterrows():
        ax_c.scatter(
            row.switch_rate_per_hour, 100 * row.hard_violation_rate,
            s=25, marker=markers[row.scenario], color=COLORS[row.policy],
            edgecolor="white", linewidth=0.5, zorder=3,
        )
        if row.policy in {"Hysteresis", "ICDT-SafetyShield", "ICDT", "DP-Oracle"}:
            dx = 0.7
            dy = 0.4 if row.scenario == "heavy_weather_partial_obs" else -1.0
            ax_c.text(row.switch_rate_per_hour + dx, 100 * row.hard_violation_rate + dy, row.policy, fontsize=5.5, color=COLORS[row.policy])
    ax_c.set_xlabel("Requested switches per hour")
    ax_c.set_ylabel("Hard-violation rate (%)")
    ax_c.grid(color="#E7E9EC", lw=0.6)
    ax_c.set_title("Safety–stability trade-off in adverse conditions", loc="left", fontweight="bold")
    ax_c.text(0.01, 0.02, "○ Heavy weather   □ Compound emergency", transform=ax_c.transAxes, fontsize=5.8)

    # d: continuous-intent model against clean ablations.
    ablations = ["ICDT", "ICDT-NoIntent", "Vanilla-DT"]
    adverse = seed_rows[
        seed_rows.scenario.isin(["heavy_weather_partial_obs", "compound_emergency_ood"])
        & seed_rows.policy.isin(ablations)
    ].groupby(["seed", "policy"])["normalized_score"].mean().reset_index()
    positions = np.arange(len(ablations))
    for i, method in enumerate(ablations):
        values = adverse[adverse.policy == method].sort_values("seed")["normalized_score"].to_numpy()
        jitter = np.linspace(-0.055, 0.055, len(values))
        ax_d.scatter(np.full_like(values, i, dtype=float) + jitter, values, s=14, color=COLORS.get(method, "#999999"), alpha=0.85)
        ax_d.errorbar(i, values.mean(), yerr=values.std(ddof=1), fmt="_", ms=12, lw=1.2, capsize=2.5, color="#222222")
    ax_d.set_xticks(positions, ["ICDT", "No intent", "Vanilla DT"])
    ax_d.set_ylabel("Adverse-scenario score")
    ax_d.grid(axis="y", color="#E7E9EC", lw=0.6)
    ax_d.set_title("Continuous intent gives limited gain", loc="left", fontweight="bold")
    ax_d.text(0.02, 0.02, "Points: training seeds; bars: mean ± SD", transform=ax_d.transAxes, fontsize=5.8)

    for label, axis in zip("abcd", [ax_a, ax_b, ax_c, ax_d]):
        axis.text(-0.13, 1.08, label, transform=axis.transAxes, fontsize=9, fontweight="bold", va="top")

    base = OUT_DIR / "figure_v24_closed_loop_audit"
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    main_rows = pd.read_csv(RESULT_DIR / "combined_main" / "per_episode.csv")
    extra_rows = pd.read_csv(RESULT_DIR / "combined_extra" / "per_episode.csv")
    if len(main_rows) != 2500 or len(extra_rows) != 4125:
        raise RuntimeError("Frozen v2.4 row-count contract failed")
    key = ["seed", "policy", "episode_id", "scenario"]
    if main_rows.duplicated(key).any() or extra_rows.duplicated(key).any():
        raise RuntimeError("Duplicate evaluation rows detected")
    if main_rows.select_dtypes("number").isna().any().any() or extra_rows.select_dtypes("number").isna().any().any():
        raise RuntimeError("NaN detected in numeric result columns")

    target_rows = extra_rows[extra_rows.scenario.isin(SCENARIOS)].copy()
    seed_rows = seed_mean_table(target_rows)
    effects = paired_effects(seed_rows)
    success = success_table(effects)
    seed_rows.to_csv(OUT_DIR / "source_data_seed_means.csv", index=False)
    effects.to_csv(OUT_DIR / "paired_effects_bootstrap_ci.csv", index=False)
    success.to_csv(OUT_DIR / "preregistered_success_audit.csv", index=False)
    plot_figure(seed_rows, effects)

    manifest = {
        "schema_version": "closed_loop_service_v3_20260930",
        "status": "complete",
        "independent_unit": "training_seed",
        "n_training_seeds": 5,
        "seed_values": sorted(int(value) for value in seed_rows.seed.unique()),
        "interval": "paired nonparametric bootstrap 95% CI; 20000 draws",
        "summary_error_bars": "one training-seed standard deviation",
        "main_rows": len(main_rows),
        "extra_rows": len(extra_rows),
        "all_preregistered_criteria_passed": bool(success.passed.all()),
        "failed_criteria": success.loc[~success.passed, ["scenario", "metric"]].to_dict("records"),
    }
    (OUT_DIR / "audit_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
