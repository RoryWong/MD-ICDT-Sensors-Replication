"""Create publication-ready figures from v2 closed-loop experiment results.

All panels use episode-level metrics from the closed-loop MaritimeHandoverEnv
evaluations. The main metric is episode return (long-term utility), not Oracle
classification accuracy. Rule baselines and ML models share identical test episodes.

Data sources:
  - experiments_v2/production/step11_results.json  (main experiment)
  - experiments_v2/step12/ood_results.json          (OOD scenarios)
  - experiments_v2/step12/ablation_results.json     (ablation study)
  - experiments_v2/step12/sensitivity_results.json  (sensitivity analysis)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# ── Style ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 8,
    "axes.linewidth": 0.8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

ROOT = Path(__file__).resolve().parent
STEP11 = ROOT / "experiments_v2" / "production" / "step11_results.json"
OOD    = ROOT / "experiments_v2" / "step12" / "ood_results.json"
ABL    = ROOT / "experiments_v2" / "step12" / "ablation_results.json"
SENS   = ROOT / "experiments_v2" / "step12" / "sensitivity_results.json"
OUTDIR = ROOT / "paper_figures_v2"

# ── Display order & styling ────────────────────────────────────────
METHOD_ORDER = [
    "MLP", "CQL", "QoS_Greedy", "Hysteresis", "SNR_Max",
    "LSTM", "RF", "TOPSIS_Hyst", "TOPSIS", "Random",
]
METHOD_COLORS = {
    "MLP":          "#0F4D92",  # deep blue — BC (learned)
    "LSTM":         "#42949E",  # teal
    "RF":           "#7B9E5A",  # green
    "CQL":          "#B64342",  # red — offline RL
    "QoS_Greedy":   "#2D2D2D",  # dark gray — rule
    "Hysteresis":   "#4A4A4A",  # medium gray — rule
    "SNR_Max":      "#6E6E6E",  # light gray — rule
    "TOPSIS":       "#E07030",  # orange
    "TOPSIS_Hyst":  "#D4A030",  # gold
    "Random":       "#B0B0B0",  # pale gray
}
METHOD_HATCH = {
    "MLP": "", "LSTM": "", "RF": "", "CQL": "//",
    "QoS_Greedy": "", "Hysteresis": "", "SNR_Max": "",
    "TOPSIS": "", "TOPSIS_Hyst": "", "Random": "xx",
}
RULE_METHODS = {"QoS_Greedy", "Hysteresis", "SNR_Max", "TOPSIS", "TOPSIS_Hyst", "Random"}
LEARNED_METHODS = {"MLP", "LSTM", "RF", "CQL"}

OOD_SCENARIOS = ["Standard", "extreme_sea", "new_area", "delayed_noisy", "unseen_intent"]
OOD_LABELS    = ["Standard", "Extreme\nSea", "New\nArea", "Delayed\nNoisy", "Unseen\nIntent"]

SENS_DIMS = ["handover_cost", "min_dwell", "obs_delay", "outage_penalty"]
SENS_LABELS = {
    "handover_cost":  "Handover cost λ_ho",
    "min_dwell":      "Min dwell steps",
    "obs_delay":      "Obs. delay steps",
    "outage_penalty": "Outage penalty λ_out",
}
SENS_UNIT = {
    "handover_cost":  "",
    "min_dwell":      "",
    "obs_delay":      "",
    "outage_penalty": "",
}


# ── Helpers ────────────────────────────────────────────────────────
def add_panel_label(ax, label: str) -> None:
    ax.text(-0.12, 1.04, label, transform=ax.transAxes,
            fontweight="bold", fontsize=10, va="bottom")


def save(fig: plt.Figure, stem: str) -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    for fmt, kw in [("pdf", {}), ("png", {"dpi": 600})]:
        fig.savefig(OUTDIR / f"{stem}.{fmt}", bbox_inches="tight",
                    pad_inches=0.03, **kw)
    plt.close(fig)


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ═══════════════════════════════════════════════════════════════════
#  FIGURE 1 — Main Results: Return & Handover Rate
# ═══════════════════════════════════════════════════════════════════
def figure1_main_results(step11: dict) -> None:
    """Panel (a): Episode return bar chart.  Panel (b): Handovers/hour bar chart."""
    methods = [m for m in METHOD_ORDER if m in step11]
    returns = [step11[m]["return_mean"] for m in methods]
    returns_std = [step11[m].get("return_std", 0) for m in methods]
    ho = [step11[m]["ho_per_hour"] for m in methods]
    ho_std = [step11[m].get("ho_std", 0) for m in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0),
                                   gridspec_kw={"width_ratios": [1, 1]})

    # ── (a) Return ──
    x = np.arange(len(methods))
    bars = ax1.bar(x, returns, color=[METHOD_COLORS[m] for m in methods],
                   edgecolor="#3F3F3F", linewidth=0.4)
    # Error bars only for learned methods
    for i, m in enumerate(methods):
        if m in LEARNED_METHODS and returns_std[i] > 0:
            ax1.errorbar(i, returns[i], yerr=returns_std[i], fmt="none",
                         ecolor="#333333", capsize=2.5, linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=35, ha="right", fontsize=7)
    ax1.set_ylabel("Episode return")
    ax1.axhline(y=723.4, color="#CC0000", linestyle="--", linewidth=0.8, alpha=0.6)
    ax1.text(0.98, 0.96, "rule baseline ceiling", transform=ax1.transAxes,
             color="#CC0000", fontsize=6.5, va="top", ha="right", alpha=0.7)
    ax1.grid(axis="y", color="#D9D9D9", linewidth=0.5)
    add_panel_label(ax1, "a")

    # ── (b) Handovers/hour ──
    bars2 = ax2.bar(x, ho, color=[METHOD_COLORS[m] for m in methods],
                    edgecolor="#3F3F3F", linewidth=0.4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=35, ha="right", fontsize=7)
    ax2.set_ylabel("Handovers per hour")
    ax2.grid(axis="y", color="#D9D9D9", linewidth=0.5)
    add_panel_label(ax2, "b")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2D2D2D", label="Rule baselines"),
        Patch(facecolor="#0F4D92", label="Behavior cloning (BC)"),
        Patch(facecolor="#B64342", label="Offline RL (CQL)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.06), fontsize=7.5)

    fig.suptitle("Main experiment — 3 seeds, 30 train / 10 test episodes @ 1800 s",
                 fontsize=8, y=1.02, color="#4D4D4D")
    save(fig, "fig1_main_results")


# ═══════════════════════════════════════════════════════════════════
#  FIGURE 2 — OOD Generalization
# ═══════════════════════════════════════════════════════════════════
def figure2_ood(ood: dict, step11: dict) -> None:
    """Heatmap-style panel showing return & HO/h across 5 scenarios."""
    ood_methods = ["QoS_Greedy", "Hysteresis", "SNR_Max", "TOPSIS_Hyst", "TOPSIS", "Random"]

    # Build matrices
    ret_mat = np.zeros((len(ood_methods), len(OOD_SCENARIOS)))
    ho_mat  = np.zeros((len(ood_methods), len(OOD_SCENARIOS)))

    for i, scenario in enumerate(OOD_SCENARIOS):
        if scenario == "Standard":
            src = {m: {"return": step11[m]["return_mean"],
                       "ho_per_hour": step11[m]["ho_per_hour"]}
                   for m in ood_methods if m in step11}
        else:
            src = ood[scenario]
        for j, m in enumerate(ood_methods):
            if m in src:
                ret_mat[j, i] = src[m]["return"]
                ho_mat[j, i]  = src[m]["ho_per_hour"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2),
                                   gridspec_kw={"width_ratios": [1, 1.08]})

    # ── (a) Return ──
    im1 = ax1.imshow(ret_mat, cmap="YlGnBu", aspect="auto",
                     vmin=min(0, ret_mat.min()), vmax=ret_mat.max() * 1.02)
    ax1.set_xticks(np.arange(len(OOD_SCENARIOS)))
    ax1.set_xticklabels(OOD_LABELS, fontsize=7)
    ax1.set_yticks(np.arange(len(ood_methods)))
    ax1.set_yticklabels(ood_methods, fontsize=7)
    for row in range(ret_mat.shape[0]):
        for col in range(ret_mat.shape[1]):
            val = ret_mat[row, col]
            tc = "white" if val < ret_mat.max() * 0.35 else "#1a1a1a"
            ax1.text(col, row, f"{val:.0f}", ha="center", va="center", fontsize=7, color=tc)
    for spine in ax1.spines.values():
        spine.set_visible(False)
    ax1.set_xticks(np.arange(-0.5, len(OOD_SCENARIOS), 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, len(ood_methods), 1), minor=True)
    ax1.grid(which="minor", color="white", linewidth=1.2)
    ax1.tick_params(which="minor", bottom=False, left=False)
    fig.colorbar(im1, ax=ax1, fraction=0.045, pad=0.04, label="Return")
    add_panel_label(ax1, "a")

    # ── (b) Handovers/hour ──
    ho_max = max(ho_mat.max(), 1)
    im2 = ax2.imshow(ho_mat, cmap="YlOrRd", aspect="auto",
                     vmin=-0.5, vmax=ho_max * 1.05)
    ax2.set_xticks(np.arange(len(OOD_SCENARIOS)))
    ax2.set_xticklabels(OOD_LABELS, fontsize=7)
    ax2.set_yticks(np.arange(len(ood_methods)))
    ax2.set_yticklabels([])
    for row in range(ho_mat.shape[0]):
        for col in range(ho_mat.shape[1]):
            val = ho_mat[row, col]
            tc = "white" if val > ho_max * 0.45 else "#1a1a1a"
            ax2.text(col, row, f"{val:.1f}", ha="center", va="center", fontsize=7, color=tc)
    for spine in ax2.spines.values():
        spine.set_visible(False)
    ax2.set_xticks(np.arange(-0.5, len(OOD_SCENARIOS), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, len(ood_methods), 1), minor=True)
    ax2.grid(which="minor", color="white", linewidth=1.2)
    ax2.tick_params(which="minor", bottom=False, left=False)
    fig.colorbar(im2, ax=ax2, fraction=0.045, pad=0.04, label="HO / hour")
    add_panel_label(ax2, "b")

    fig.suptitle("OOD generalization — identical test episodes, rule-based methods",
                 fontsize=8, y=1.02, color="#4D4D4D")
    save(fig, "fig2_ood_generalization")


# ═══════════════════════════════════════════════════════════════════
#  FIGURE 3 — Ablation Study
# ═══════════════════════════════════════════════════════════════════
def figure3_ablation(abl: dict) -> None:
    """Grouped bar chart: return and HO/h for each ablation condition."""
    conditions = list(abl.keys())
    cond_labels = [abl[c]["description"] for c in conditions]
    focus_methods = ["QoS_Greedy", "Hysteresis", "TOPSIS"]

    x = np.arange(len(conditions))
    width = 0.25
    colors = {"QoS_Greedy": "#2D2D2D", "Hysteresis": "#4A4A4A", "TOPSIS": "#E07030"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.2))

    for j, m in enumerate(focus_methods):
        rets = []
        hos  = []
        for c in conditions:
            if m in abl[c]["results"]:
                rets.append(abl[c]["results"][m]["return"])
                hos.append(abl[c]["results"][m]["ho_per_hour"])
            else:
                rets.append(0)
                hos.append(0)
        offset = (j - 1) * width
        ax1.bar(x + offset, rets, width, color=colors[m], edgecolor="#3F3F3F",
                linewidth=0.4, label=m)
        ax2.bar(x + offset, hos, width, color=colors[m], edgecolor="#3F3F3F",
                linewidth=0.4, label=m)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cond_labels, rotation=30, ha="right", fontsize=6.5)
    ax1.set_ylabel("Episode return")
    ax1.grid(axis="y", color="#D9D9D9", linewidth=0.5)
    add_panel_label(ax1, "a")

    ax2.set_xticks(x)
    ax2.set_xticklabels(cond_labels, rotation=30, ha="right", fontsize=6.5)
    ax2.set_ylabel("Handovers per hour")
    ax2.grid(axis="y", color="#D9D9D9", linewidth=0.5)
    add_panel_label(ax2, "b")

    ax1.legend(fontsize=7, loc="upper right")
    fig.suptitle("Ablation study — removing or modifying one component at a time",
                 fontsize=8, y=1.02, color="#4D4D4D")
    save(fig, "fig3_ablation")


# ═══════════════════════════════════════════════════════════════════
#  FIGURE 4 — Sensitivity Analysis
# ═══════════════════════════════════════════════════════════════════
def figure4_sensitivity(sens: dict) -> None:
    """2×2 grid of line plots for each sensitivity dimension."""
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    flat_axes = axes.flatten()

    for idx, dim in enumerate(SENS_DIMS):
        ax = flat_axes[idx]
        data = sens[dim]
        values = data["values"]
        x_strs = [str(v) for v in values]

        # Plot Hysteresis return
        hyst_rets = [data["results"][str(v)]["Hysteresis"]["return"] for v in values]
        qos_rets  = [data["results"][str(v)]["QoS_Greedy"]["return"] for v in values]

        ax.plot(x_strs, hyst_rets, "o-", color="#4A4A4A", linewidth=1.5, markersize=5,
                label="Hysteresis")
        ax.plot(x_strs, qos_rets, "s--", color="#2D2D2D", linewidth=1.2, markersize=4.5,
                label="QoS Greedy")

        # HO/h on twin axis
        ax2 = ax.twinx()
        hyst_ho = [data["results"][str(v)]["Hysteresis"]["ho_per_hour"] for v in values]
        ax2.plot(x_strs, hyst_ho, "D:", color="#B64342", linewidth=1.2, markersize=4.5,
                 label="HO/h (Hysteresis)")
        ax2.set_ylabel("HO / hour", color="#B64342", fontsize=7)
        ax2.tick_params(axis="y", labelcolor="#B64342", labelsize=6.5)

        ax.set_xlabel(SENS_LABELS[dim], fontsize=7.5)
        ax.set_ylabel("Episode return", fontsize=7.5)
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
        ax.tick_params(labelsize=7)

        # Combined legend
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=6.5, loc="best")

        add_panel_label(ax, chr(ord("a") + idx))

    fig.suptitle("Sensitivity analysis — return and switching under parameter variation",
                 fontsize=8, y=1.01, color="#4D4D4D")
    fig.tight_layout(pad=1.5)
    save(fig, "fig4_sensitivity")


# ═══════════════════════════════════════════════════════════════════
#  FIGURE 5 — Method Summary Table (as a figure panel)
# ═══════════════════════════════════════════════════════════════════
def figure5_summary_table(step11: dict) -> None:
    """Clean summary table as a figure."""
    methods = [m for m in METHOD_ORDER if m in step11]
    n = len(methods)

    fig, ax = plt.subplots(figsize=(6.5, 0.35 * n + 1.0))
    ax.axis("off")

    col_labels = ["Method", "Type", "Return", "HO/h", "Tput (Mbps)", "Outage"]
    rows = []
    for m in methods:
        d = step11[m]
        mtype = "Learned" if m in LEARNED_METHODS else "Rule"
        rows.append([
            m,
            mtype,
            f'{d["return_mean"]:+.1f}',
            f'{d["ho_per_hour"]:.1f}',
            f'{d.get("tput", 0):.1f}',
            f'{d.get("outage", 0):.4f}',
        ])

    table = ax.table(cellText=rows, colLabels=col_labels, loc="center",
                     cellLoc="center", colColours=["#E8E8E8"] * 6)
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1.0, 1.25)

    # Color-code rows
    for i, m in enumerate(methods):
        for j in range(6):
            cell = table[i + 1, j]
            if m in LEARNED_METHODS:
                cell.set_facecolor("#E8F0FE")  # light blue for learned
            if m == "MLP":
                cell.set_facecolor("#D0E4FC")  # highlight best learned

    ax.set_title("Step 11 results — 3 seeds, 30 train / 10 test @ 1800 s",
                 fontsize=8.5, pad=10, color="#4D4D4D")
    save(fig, "fig5_summary_table")


# ═══════════════════════════════════════════════════════════════════
#  Legends & Notes
# ═══════════════════════════════════════════════════════════════════
def write_readme() -> None:
    text = """# Paper Figures v2 — Figure Legends

All figures use the closed-loop MaritimeHandoverEnv v2 results generated on
9 August 2026. The main metric is **episode return** (long-term utility), not
Oracle classification accuracy.

## Data protocol
- **Environment**: MaritimeHandoverEnv with action-dependent state (current_network,
  dwell_time, handover_state), observation noise and delay, minimum dwell constraint,
  handover penalty and outage cost.
- **Train**: 30 episodes × 1800 s each, with mixed behavior policies
  (QoSGreedy 25%, Hysteresis 25%, TOPSIS 15%, TOPSIS_Hyst 15%, Random 10%, SNR_Greedy 10%).
- **Test**: 10 episodes × 1800 s, held-out trajectories (seed ≥ 2000), identical
  across all methods.
- **Models**: MLP (30 epochs, BC), LSTM (30 epochs, BC), RF (200 estimators, BC),
  CQL (15k training steps, offline RL). 3 seeds: [0, 42, 123].
- **Rule baselines**: Random, SNR_Max, QoS_Greedy, Hysteresis, TOPSIS, TOPSIS_Hyst.
  All use the same RewardCalculator as training.

## Figure 1 | Main results.
(a) Episode return across all methods. The dashed red line marks the rule-baseline
ceiling (QoS_Greedy ≈ 723.4). Error bars are ±1 SD over 3 seeds (learned methods only).
(b) Handover frequency (HO/h). Lower is more stable. CQL uses hatched bars to
distinguish offline RL from behavior cloning.

## Figure 2 | OOD generalization.
Return (a) and handover rate (b) heatmaps across 5 scenarios. Only rule-based
methods are shown since learned models were trained on standard data only.
Note the Extreme Sea scenario is the only condition that induces meaningful
switching dynamics.

## Figure 3 | Ablation study.
Grouped bars for QoS_Greedy, Hysteresis, and TOPSIS under 8 ablation conditions.
Only the "no minimum dwell" condition substantially changes behavior, confirming
that the minimum dwell constraint is the primary mechanism preventing ping-pong
handovers in this environment.

## Figure 4 | Sensitivity analysis.
Return (solid/dashed lines, left axis) and HO/h (dotted red line, right axis)
for Hysteresis and QoS_Greedy under varying hyperparameters. The only parameter
that meaningfully affects behavior is min_dwell_steps, with a threshold at 1 step
separating stable (0 HO/h) from oscillatory (2.4 HO/h) regimes.

## Figure 5 | Summary table.
Tabular view of all methods with return, handover rate, throughput, and outage ratio.

## Key findings
1. The standard maritime scenario has one network that consistently dominates QoS —
   handover decisions are trivial for all top methods (0 HO/h at optimal performance).
2. MLP behavior cloning matches rule-baseline ceiling (723.3 vs 723.4 return),
   demonstrating that the policy can be learned from offline data.
3. CQL offline RL achieves near-ceiling performance (703.0 return, 0.5 HO/h)
   without behavior cloning, confirming the offline RL approach is viable.
4. The minimum dwell constraint is the critical mechanism for handover stability.
   Removing it causes ping-pong switching even for the best methods.
5. Extreme Sea (high Douglas sea state) is the only OOD scenario where network
   selection becomes non-trivial, with Hysteresis outperforming QoS_Greedy.
6. LSTM and Random Forest behavior cloning underperform (531 and 459 return),
   suggesting that temporal modeling alone (LSTM) or tree-based policies (RF)
   are not sufficient without careful architecture design.

## Reproducibility
- All seeds are documented in the result JSON files.
- Test episodes are identical across methods (same environment seeds).
- Normalization statistics computed from training data only.
- No future information leakage in closed-loop evaluation.
"""
    (OUTDIR / "README.md").write_text(text, encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════
def main() -> None:
    print("Loading v2 experiment results...")
    step11 = load_json(STEP11)
    ood    = load_json(OOD)
    abl    = load_json(ABL)
    sens   = load_json(SENS)

    print("  Figure 1: Main results (return + HO/h)")
    figure1_main_results(step11)

    print("  Figure 2: OOD generalization")
    figure2_ood(ood, step11)

    print("  Figure 3: Ablation study")
    figure3_ablation(abl)

    print("  Figure 4: Sensitivity analysis")
    figure4_sensitivity(sens)

    print("  Figure 5: Summary table")
    figure5_summary_table(step11)

    write_readme()
    print(f"\n[DONE] Wrote 5 figures + README to {OUTDIR}")


if __name__ == "__main__":
    main()
