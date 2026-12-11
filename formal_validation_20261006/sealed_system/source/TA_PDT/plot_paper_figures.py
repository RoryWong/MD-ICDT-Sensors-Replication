"""Create publication-ready figures from the 2026-08-09 multi-seed results.

All quantitative panels use mean +/- one standard deviation over three seeds.
The script intentionally excludes the earlier one-run rule/online-RL benchmark
table because its evaluation protocol differs from the latest multi-seed suite.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np


# Keep vector text editable in SVG/PDF exports.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42})
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.linewidth": 0.8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "legend.frameon": False,
    }
)


ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "analysis_output_v2" / "multiseed_summary.json"
CQL_PATH = ROOT / "analysis_output_v2" / "cql_results.json"
OUTDIR = ROOT / "paper_figures_20260809"

SCENARIOS = ["Standard", "Extreme_Sea", "New_Area", "Combined"]
SCENARIO_LABELS = ["Standard", "Extreme\nsea", "New\narea", "Combined"]
CQL_SCENARIOS = {"Standard": "standard", "Extreme_Sea": "extreme_sea", "New_Area": "new_area", "Combined": "combined"}

METHODS = ["TAPDT", "CGDT", "vanilla_dt", "CQL"]
DISPLAY = {"TAPDT": "TA-PDT", "CGDT": "CGDT", "vanilla_dt": "Vanilla DT", "CQL": "CQL"}
COLORS = {"TAPDT": "#0F4D92", "CGDT": "#42949E", "vanilla_dt": "#767676", "CQL": "#B64342"}
MARKERS = {"TAPDT": "o", "CGDT": "s", "vanilla_dt": "^", "CQL": "D"}


def add_panel_label(ax, label: str) -> None:
    ax.text(-0.15, 1.04, label, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def save(fig: plt.Figure, stem: str) -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTDIR / f"{stem}.svg", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUTDIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUTDIR / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUTDIR / f"{stem}.tiff", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def load_data() -> tuple[dict, dict]:
    with SUMMARY_PATH.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    with CQL_PATH.open(encoding="utf-8") as handle:
        cql = json.load(handle)
    return summary, cql


def agg_row(summary: dict, scenario: str, method: str) -> dict:
    for row in summary[scenario]["aggregated"]:
        if row["method"] == method:
            return row
    raise KeyError(f"No aggregated row for {scenario}/{method}")


def cql_row(cql: dict, scenario: str) -> dict:
    return cql[CQL_SCENARIOS[scenario]]["aggregated"]


def cql_switch_sd(cql: dict, scenario: str) -> float:
    raw = cql[CQL_SCENARIOS[scenario]]["raw"]
    return float(np.std([row["switch_rate"] for row in raw], ddof=0))


def main_generalization(summary: dict, cql: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.25))
    x = np.arange(len(SCENARIOS))
    x_offsets = {"TAPDT": -0.035, "CGDT": 0.035, "vanilla_dt": 0.0, "CQL": 0.0}
    line_styles = {"TAPDT": "-", "CGDT": "--", "vanilla_dt": "-", "CQL": "-"}
    line_widths = {"TAPDT": 2.7, "CGDT": 1.8, "vanilla_dt": 1.8, "CQL": 1.8}
    for method in METHODS:
        if method == "CQL":
            means = [cql_row(cql, scenario)["overall_acc_mean"] * 100 for scenario in SCENARIOS]
            spreads = [cql_row(cql, scenario)["overall_acc_std"] * 100 for scenario in SCENARIOS]
        else:
            means = [agg_row(summary, scenario, method)["overall_acc_mean"] * 100 for scenario in SCENARIOS]
            spreads = [agg_row(summary, scenario, method)["overall_acc_std"] * 100 for scenario in SCENARIOS]
        ax.errorbar(
            x + x_offsets[method],
            means,
            yerr=spreads,
            color=COLORS[method],
            marker=MARKERS[method],
            markersize=5.5,
            linestyle=line_styles[method],
            linewidth=line_widths[method],
            capsize=2.5,
            label=DISPLAY[method],
            zorder=5 if method == "TAPDT" else 4,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(SCENARIO_LABELS)
    ax.set_ylabel("Overall selection accuracy (%)")
    ax.set_ylim(45, 101)
    ax.set_yticks(np.arange(50, 101, 10))
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01), columnspacing=1.25)
    ax.text(0.02, 0.04, "Mean ± 1 SD; n = 3 seeds per scenario; TA-PDT/CGDT offset slightly for visibility", transform=ax.transAxes, color="#4D4D4D", fontsize=7)
    add_panel_label(ax, "a")
    save(fig, "fig1_generalization_accuracy")


def main_stability(summary: dict, cql: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.25))
    x = np.arange(len(SCENARIOS))
    width = 0.18
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(METHODS))
    for offset, method in zip(offsets, METHODS):
        if method == "CQL":
            means = [cql_row(cql, scenario)["switch_rate_mean"] * 1800 for scenario in SCENARIOS]
            spreads = [cql_switch_sd(cql, scenario) * 1800 for scenario in SCENARIOS]
        else:
            means = [agg_row(summary, scenario, method)["switch_rate_mean"] * 1800 for scenario in SCENARIOS]
            spreads = [agg_row(summary, scenario, method)["switch_rate_std"] * 1800 for scenario in SCENARIOS]
        if np.any(np.asarray(means) <= 0):
            raise ValueError("Network-switching values must be strictly positive for the logarithmic axis")
        ax.bar(
            x + offset,
            means,
            width,
            yerr=spreads,
            capsize=2.0,
            color=COLORS[method],
            edgecolor="#3F3F3F",
            linewidth=0.45,
            label=DISPLAY[method],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(SCENARIO_LABELS)
    ax.set_ylabel("Network switches per hour")
    ax.set_yscale("log")
    ax.set_ylim(0.7, 180)
    ax.set_yticks([1, 3, 10, 30, 100])
    ax.set_yticklabels(["1", "3", "10", "30", "100"])
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, which="major")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.01), columnspacing=1.25)
    ax.text(0.02, 0.04, "Log scale; mean ± 1 SD; lower is better", transform=ax.transAxes, color="#4D4D4D", fontsize=7)
    add_panel_label(ax, "b")
    save(fig, "fig2_network_switching_stability")


def ablation(summary: dict) -> None:
    variants = ["vanilla_dt", "wo_physics_embed", "wo_task_prompt", "wo_traj_filter"]
    labels = ["Vanilla DT", "w/o physics\nembedding", "w/o task\nprompt", "w/o trajectory\nfiltering"]
    acc_drop = np.array(
        [
            [(agg_row(summary, scenario, "TAPDT")["overall_acc_mean"] - agg_row(summary, scenario, variant)["overall_acc_mean"]) * 100
             for scenario in SCENARIOS]
            for variant in variants
        ]
    )
    switch_increase = np.array(
        [
            [(agg_row(summary, scenario, variant)["switch_rate_mean"] - agg_row(summary, scenario, "TAPDT")["switch_rate_mean"]) * 1800
             for scenario in SCENARIOS]
            for variant in variants
        ]
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1, 1.08]})
    panels = [
        (axes[0], acc_drop, "TA-PDT accuracy advantage (pp)", "YlOrRd", Normalize(vmin=-0.05, vmax=max(2.8, float(acc_drop.max()))), "{:+.2f}"),
        (axes[1], switch_increase, "Change in switches per hour", "Reds", Normalize(vmin=-1.5, vmax=max(40, float(switch_increase.max()))), "{:+.1f}"),
    ]
    for ax, matrix, title, cmap, norm, fmt in panels:
        image = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
        ax.set_xticks(np.arange(len(SCENARIOS)))
        ax.set_xticklabels(SCENARIO_LABELS)
        ax.set_yticks(np.arange(len(variants)))
        ax.set_yticklabels(labels if ax is axes[0] else [])
        ax.set_title(title, fontsize=8.5, pad=7)
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix[row, col]
                text_color = "white" if norm(value) > 0.58 else "#272727"
                ax.text(col, row, fmt.format(value), ha="center", va="center", fontsize=7.2, color=text_color)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(SCENARIOS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(variants), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        fig.colorbar(image, ax=ax, fraction=0.045, pad=0.04)
    add_panel_label(axes[0], "c")
    save(fig, "fig3_ablation_contributions")


def service_heatmap(summary: dict) -> None:
    services = ["video_streaming", "voice_call", "sensor_data", "file_transfer", "safety_message"]
    service_labels = ["Video", "Voice", "Sensor", "File", "Safety"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35), sharey=True)
    for ax, method, panel in zip(axes, ["TAPDT", "CGDT"], ["d", "e"]):
        matrix = np.array(
            [[agg_row(summary, scenario, method)["per_service_acc"][service]["mean"] * 100 for scenario in SCENARIOS] for service in services]
        )
        image = ax.imshow(matrix, cmap="Blues", vmin=84, vmax=100, aspect="auto")
        ax.set_title(DISPLAY[method], fontsize=9, pad=7)
        ax.set_xticks(np.arange(len(SCENARIOS)))
        ax.set_xticklabels(SCENARIO_LABELS)
        ax.set_yticks(np.arange(len(services)))
        ax.set_yticklabels(service_labels)
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix[row, col]
                ax.text(col, row, f"{value:.1f}", ha="center", va="center", fontsize=7.2,
                        color="white" if value < 93 else "#272727")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(SCENARIOS), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(services), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        add_panel_label(ax, panel)
    colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), fraction=0.025, pad=0.04)
    colorbar.set_label("Per-service accuracy (%)")
    save(fig, "fig4_service_level_accuracy")


def write_legends() -> None:
    text = """# Figure legends

All figures use the latest multi-seed experiment suite completed on 9 August 2026. Each point or bar is the mean over three independently trained random seeds; error bars are one standard deviation. Each scenario evaluation contains 13,500 samples per seed.

**Figure 1 | Generalization accuracy across maritime communication scenarios.** Overall network-selection accuracy for TA-PDT, CGDT, Vanilla DT, and CQL. TA-PDT and CGDT retain high accuracy in all four scenarios, whereas CQL degrades substantially under distribution shift.

**Figure 2 | Network-switching stability across scenarios.** Mean hourly handover count for the same methods. The vertical axis is logarithmic; lower values indicate a more stable network-selection policy.

**Figure 3 | Component contributions assessed by ablation.** Left: loss of overall selection accuracy relative to TA-PDT. Right: increase in hourly network switching relative to TA-PDT. Positive values indicate degradation after removing the named component.

**Figure 4 | Service-level accuracy of the two strongest decision-transformer variants.** Mean selection accuracy for five traffic-service classes in each scenario. The common color scale enables direct comparison; the voice service is the most challenging category under extreme-sea and combined conditions.

## Reproducibility notes

- Variability: one standard deviation across three independently trained seeds.
- Test protocol: independent 13,500-sample test set per scenario and seed.
- The earlier one-run rule-based/online-RL table is deliberately not combined with these figures because it uses a different evaluation configuration. It should be re-evaluated under this same multi-seed protocol before inclusion in a manuscript comparison figure.
"""
    (OUTDIR / "figure_legends.md").write_text(text, encoding="utf-8")


def main() -> None:
    summary, cql = load_data()
    main_generalization(summary, cql)
    main_stability(summary, cql)
    ablation(summary)
    service_heatmap(summary)
    write_legends()
    print(f"Wrote publication figures to {OUTDIR}")


if __name__ == "__main__":
    main()
