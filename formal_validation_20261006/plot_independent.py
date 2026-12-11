"""Publication figures: paired contrasts, ablations, and full raw source tables."""
import json
from evaluation_stage import load_stage
import os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent/".mplcache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXP=Path(__file__).resolve().parent


def main():
    stage, _ = load_stage()
    data=pd.read_csv(EXP/"statistics/paired_contrasts.csv")
    means=pd.read_csv(EXP/"statistics/method_means.csv").set_index("method")
    intervals=pd.read_csv(EXP/"statistics/operating_point_intervals.csv").set_index(["method","metric"])
    out=EXP/"figures";out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                         "font.size":8,"axes.spines.top":False,"axes.spines.right":False,
                         "svg.fonttype":"none","pdf.fonttype":42})
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.0),layout="constrained")
    order=["TOPSIS","Vanilla-DQN","Vanilla-DT","RG-no-D2","RG-no-explicit-intent","RG-gated"]
    for ax,metric,label in [(axes[0],"v4_return","RG minus comparator: evaluation score"),
                            (axes[1],"physical_outage_rate","RG minus comparator: physical outage")]:
        rows=data[data.metric==metric].set_index("right").loc[order]
        values=rows.mean_difference.to_numpy()
        low=rows.descriptive_95_lo.to_numpy();high=rows.descriptive_95_hi.to_numpy()
        ax.errorbar(values,np.arange(len(order)),xerr=np.vstack([values-low,high-values]),
                    fmt="o",color="#245C89",capsize=3,markersize=4)
        ax.axvline(0,color="#777777",lw=.7);ax.set_yticks(np.arange(len(order)),order)
        ax.invert_yaxis();ax.set_xlabel(label)
    fig.suptitle(f"Preliminary independent environments: n = {stage['independent_environments']}; model seeds: n = 5",fontsize=8)
    for ext in ["png","svg","pdf"]:
        fig.savefig(out/f"independent_paired_contrasts.{ext}",dpi=300)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(4.1,3.1),layout="constrained")
    for method,color in [("TOPSIS","#777777"),("Vanilla-DQN","#91713B"),
                          ("Vanilla-DT","#8E8BA7"),("RG-MD-ICDT","#245C89")]:
        row=means.loc[method]
        ex=intervals.loc[(method,"expense")];qy=intervals.loc[(method,"qos_rate")]
        ax.errorbar(row.expense,row.qos_rate,
                    xerr=np.array([[row.expense-ex.lo],[ex.hi-row.expense]]),
                    yerr=np.array([[row.qos_rate-qy.lo],[qy.hi-row.qos_rate]]),
                    fmt="o",color=color,markersize=5,capsize=3,label=method)
    ax.set_xlabel("Mean abstract expense credits");ax.set_ylabel("QoS satisfaction rate")
    ax.legend(fontsize=7);ax.set_title("Observed trade-offs, not a Pareto frontier",fontsize=8)
    for ext in ["png","svg","pdf"]:
        fig.savefig(out/f"independent_expense_qos.{ext}",dpi=300)
    plt.close(fig)
    (out/"FIGURE_CONTRACT.md").write_text(
        "# Figure contract\n\nPurpose: display independent paired effects and measured trade-offs; "
        "the sign and precision come from data, not from a preselected winner.\n\n"
        "Archetype: quantitative grid. Backend: Python. Source data: statistics CSV files. "
        f"All {stage['cells']} records retained. Preliminary stage; forest intervals are descriptive 95%; "
        "the two primary conclusions use 97.5% intervals in the primary results table. "
        "Operating-point intervals are descriptive marginal 95% intervals. "
        "No significance stars or frontier claim. Editable SVG/PDF and PNG exported.\n",
        encoding="utf-8")


if __name__=="__main__":
    main()
