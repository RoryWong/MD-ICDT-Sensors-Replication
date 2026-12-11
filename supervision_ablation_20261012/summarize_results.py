"""Predeclared paired inference and bounded report; preserves negative/null results."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
PARENT = EXP.parent / "formal_validation_20261006"
sys.path.insert(0, str(PARENT))
from summarize_independent import boot_delta

ARMS = ["RG-MD-ICDT", "RG-single-soft", "RG-multi-hard"]
METRICS = ["v4_return", "qos_rate", "hard_rate", "physical_outage_rate", "expense", "requested_switches", "max_service_failure_s"]


def main():
    assert json.loads((EXP / "evaluation_complete.json").read_text())["complete"]
    manifest = json.loads((EXP / "confirmation_environments.json").read_text(encoding="utf-8"))["environments"]
    cells = [json.loads(p.read_text(encoding="utf-8")) for p in (EXP / "confirmation_results/cells").rglob("*.json")]
    df = pd.DataFrame(cells)
    expected = {(a, s, i["env_seed"]) for a in ARMS for s in [0, 7, 42, 101, 202] for i in manifest}
    assert len(df) == 1500 and set(df[["method", "seed", "env_seed"]].itertuples(index=False, name=None)) == expected
    assert not df.duplicated(["method", "seed", "env_seed"]).any() and (df.n_steps == 450).all()
    assert np.isfinite(df[METRICS].to_numpy()).all()
    for row in cells:
        path = EXP / "confirmation_results/traces" / row["method"] / f"seed{row['seed']}_ep{row['episode_id']}.csv"
        trace = pd.read_csv(path, float_precision="round_trip")
        assert len(trace) == 450
        assert abs(trace.v4.sum() - row["v4_return"]) < 1e-8
        assert abs(trace.v3.sum() - row["v3_return"]) < 1e-8
        assert abs(trace.outage.mean() - row["physical_outage_rate"]) < 1e-12
        assert abs(trace.qos.mean() - row["qos_rate"]) < 1e-12
        assert abs(trace.expense.sum() - row["expense"]) < 1e-8
    out = EXP / "statistics"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "per_episode.csv", index=False)
    means = df.groupby("method")[METRICS].mean()
    means.to_csv(out / "method_means.csv")
    df.groupby(["method", "seed"])[METRICS].mean().to_csv(out / "seed_means.csv")
    df.groupby(["method", "scenario", "business_schedule", "service_type"])[METRICS].mean().to_csv(out / "subgroup_means.csv")
    envs = df.drop_duplicates("env_seed").sort_values("env_seed")
    def matrix(method, metric):
        return df[df.method == method].pivot(index="env_seed", columns="seed", values=metric).reindex(envs.env_seed).to_numpy()
    rng = np.random.default_rng(10612001)
    contrasts = []
    for comparator in ARMS[1:]:
        for metric in METRICS:
            left, right = matrix(ARMS[0], metric), matrix(comparator, metric)
            values = boot_delta(left, right, envs.stratum.to_numpy(), rng, paired_seeds=True)
            lo, hi = np.quantile(values, [.025, .975])
            plo, phi = np.quantile(values, [.0125, .9875])
            contrasts.append({"left": ARMS[0], "right": comparator, "metric": metric,
                "mean_difference": float(left.mean() - right.mean()), "descriptive_95_lo": float(lo), "descriptive_95_hi": float(hi),
                "primary": metric == "v4_return", "adjusted_97_5_lo": float(plo) if metric == "v4_return" else None,
                "adjusted_97_5_hi": float(phi) if metric == "v4_return" else None,
                "independent_environments": 100, "paired_model_seeds": 5})
    pd.DataFrame(contrasts).to_csv(out / "paired_contrasts.csv", index=False)
    primary = [r for r in contrasts if r["primary"]]
    lines = ["# 多时域／软目标监督对照结果", "", "100个此前未评估的新环境，五种子，三配置共1500回合。"
             "参考完整模型未重新选点。新臂只按原验证集带门v3规则选点，主部署纯模式v4。", "",
             "| 配置 | v4评分 | QoS满足率 | 断链步比例 | 费用 | 请求切换/回合 |", "|---|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        row = means.loc[arm]
        lines.append(f"| {arm} | {row.v4_return:.3f} | {row.qos_rate:.4f} | {row.physical_outage_rate:.4f} | {row.expense:.3f} | {row.requested_switches:.2f} |")
    lines += ["", "## 两项预声明评分比较", "", "| 完整模型减对照 | 差值 | 调整后97.5%区间 | 判断 |", "|---|---:|---|---|"]
    for row in primary:
        status = ("支持完整模型在本配置下的收益" if row["adjusted_97_5_lo"] > 0 else
                  "支持对照在本配置下评分更高" if row["adjusted_97_5_hi"] < 0 else "区间跨零，未分辨评分差异")
        row["interpretation"] = status
        lines.append(f"| {row['right']} | {row['mean_difference']:.3f} | [{row['adjusted_97_5_lo']:.3f},{row['adjusted_97_5_hi']:.3f}] | {status} |")
    lines += ["", "## 解释范围", "", "这是当前数据、初始化、损失权重、选点及部署规则下的监督配置比较，不是完整2×2交互实验。"
              "单时域为预先固定的最长300秒。Critic仍接受多时域后果目标；单时域改变偏好聚合也可能改变preferred!=current锚点权重的数值，权重公式未变。"
              "因此不能声称模型所有训练信息都只来自单一时域，也不能把影响归于孤立的表示模块。",
              "", "硬标签按同一多时域效用argmax生成，平局取首个合法最大候选，温度不参与硬目标。"
              "对照中数据/结构/更新机会保持一致，不要求不同目标梯度幅度相同。",
              "", "区间跨零不等于等效；单配置结果不证明多时域或软标签在任何任务中更优。其他指标的95%区间为描述性，保留费用、QoS和切换代价。"
              "旧100环境结果与本次结果分开，不按收益筛选种子、不重调温度或λ_D2。",
              "", "本报告不比较QT/CRDT，亦不宣称达到特定期刊等级。"]
    (EXP / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    result = {"complete": True, "environments": 100, "cells": 1500, "model_seeds": [0, 7, 42, 101, 202], "primary_results": primary}
    (out / "primary_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_results(pd.DataFrame(contrasts), means, df)
    (EXP / "statistics_complete.json").write_text(json.dumps({"complete": True, "trace_rows_checked": 675000}), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


def plot_results(data, means, episodes):
    os.environ.setdefault("MPLCONFIGDIR", str(EXP / ".mplcache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = EXP / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(7.2, 2.4), layout="constrained")
    rows = data[data.primary].set_index("right").loc[ARMS[1:]]
    for y, (name, row) in enumerate(rows.iterrows()):
        assert row.adjusted_97_5_lo <= row.mean_difference <= row.adjusted_97_5_hi
        ax.errorbar(row.mean_difference, y,
                    xerr=np.array([[row.mean_difference-row.adjusted_97_5_lo], [row.adjusted_97_5_hi-row.mean_difference]]),
                    fmt="o", color="#245C89", capsize=3, markersize=5)
    ax.axvline(0, color="#777777", lw=.8)
    ax.set_yticks([0, 1], ARMS[1:]); ax.invert_yaxis(); ax.margins(y=.5, x=.15)
    ax.set_xlabel("Full model minus ablation: evaluation score")
    ax.set_title("100 new environments; 5 paired model seeds; adjusted 97.5% intervals", fontsize=8)
    fig.savefig(out / "primary_comparisons.svg")
    fig.savefig(out / "primary_comparisons.pdf")
    fig.savefig(out / "primary_comparisons.png", dpi=600)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(3.5, 3.0), layout="constrained")
    for j, arm in enumerate(ARMS):
        points = episodes[episodes.method == arm].groupby("seed").v4_return.mean().reindex([0, 7, 42, 101, 202])
        ax.scatter(np.full(5, j), points, color=["#245C89", "#91713B", "#8E8BA7"][j], marker="o", s=18)
        ax.plot([j-.18, j+.18], [points.mean(), points.mean()], color="black", lw=1)
    ax.set_xticks(range(3), ["Full", "Single-soft", "Multi-hard"])
    ax.set_ylabel("Mean evaluation score per model seed")
    ax.set_title("All five seeds retained", fontsize=8)
    fig.savefig(out / "seed_scores.svg")
    fig.savefig(out / "seed_scores.pdf")
    fig.savefig(out / "seed_scores.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
