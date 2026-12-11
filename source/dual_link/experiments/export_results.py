"""Export matched executor results, manuscript tables and a concise report."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
import sys

import numpy as np
import pandas as pd

from suite_common import ROOT, SUITES, locked_scoring, read, run_dir, sha
from project_paths import RERUN_RESULTS, RERUN_RUNS, SNAPSHOT

sys.path.insert(0, str(ROOT))
from simulator.analyze import MD, make_tables


OLD_DATA = SNAPSHOT / "事件驱动综合评分重构实验_20261202/实验结果定稿_20261203/data"
GROUPS = {"A": "A_all", "B": "B", "C": "C", "D": "D"}
CASE = ["group", "condition", "env_seed", "traj_seed", "method", "seed", "business"]
SWITCH_DIAGNOSTICS = ("establishment_attempts", "establishment_failures", "establishment_pending")
MAIN_METHODS = (MD, "TOPSIS", "Vanilla-DQN", "Vanilla-DT")
NUMERIC = {
    "adjusted_score": ("adjusted_score", 1, 0),
    "physical_availability_pct": ("outage_s", -100, 100),
    "qos_satisfaction_pct": ("bad_s", -100, 100),
    "excess_time_pct": ("excess_s", 100, 0),
    "expense_per_hour": ("expense", 3600, 0),
}
LABELS = {MD: "MD-ICDT", "Vanilla-DQN": "DQN", "Vanilla-DT": "DT", "TOPSIS": "TOPSIS",
          "Simple-GRU-Rollout": "GRU", "RG-no-D2": "去 D2", "RG-no-explicit-intent": "去显式意图",
          "RG-gated": "启用风险门", "RG-single-soft": "单时域软目标", "RG-multi-hard": "多时域硬标签"}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_group(folder, name):
    path = folder / name
    expected = read(folder / "complete.json")["outputs_sha256"][name]
    if sha(path) != expected:
        raise ValueError(f"Summary checksum failed: {path}")
    return pd.read_csv(path)


def switch_counts(run_root):
    from audit_completed import read_gzip_json

    rows = []
    for group, definition in read(SUITES)["groups"].items():
        for condition in definition.get("conditions", {"baseline": {}}):
            run = run_dir(group, condition, False, run_root)
            for chunk in read(run / "complete.json")["chunks"]:
                saved = read_gzip_json(run / "cells" / chunk)
                for row in saved["records"]:
                    rows.append({"group": group, "condition": condition, "method": saved["method"],
                                 "seed": saved["seed"], "env_seed": row["env_seed"],
                                 **{key: row[key] for key in SWITCH_DIAGNOSTICS}})
    return pd.DataFrame(rows)


def paired_executor_changes(merged, run_root):
    output = []
    for (group, condition), frame in merged.groupby(["group", "condition"], sort=True):
        protocol = read(run_dir(group, condition, False, run_root) / "protocol.json")
        columns = {}
        definitions = {}
        for metric, (source, multiplier, _) in NUMERIC.items():
            after = frame[f"{source}_new"]
            before = frame[f"{source}_old"]
            if source == "adjusted_score":
                after = after * frame.exposure_s_new
                before = before * frame.exposure_s_old
            columns[metric] = after - before
            definitions[metric] = (metric, "exposure_s_new", multiplier, 0)
        levels = {method: {"adjusted_score" if key == "proposed_score" else key: level
                           for key, level in metrics.items()}
                  for method, metrics in protocol["primary_intervals"].items()}
        protocol = {**protocol, "primary_intervals": levels}
        means, contrasts = make_tables(frame.assign(**columns), protocol, definitions, {})
        output.append((means.assign(group=group, condition=condition), contrasts.assign(group=group, condition=condition)))
    return tuple(pd.concat(tables, ignore_index=True) for tables in zip(*output, strict=True))


def collect(results_root, run_root):
    coverage = []
    products = {"per_episode_by_business.csv.gz": [], "means.csv": [], "paired_contrasts.csv": [], "business_exposure.csv": []}
    for group, source in GROUPS.items():
        folder = results_root / source
        manifest = read(folder / "complete.json")
        for condition, values in manifest["sources"].items():
            coverage.append({"group": group, "condition": condition, "episodes": values["episodes"],
                             "source_type": "fixed_trajectory" if condition.startswith("account_") else "closed_loop"})
        for target, name in zip(products, ("per_episode_scores.csv.gz", "means.csv", "paired_contrasts.csv", "exposure.csv"), strict=True):
            products[target].append(read_group(folder, name).assign(group=group))
    data = {name: pd.concat(frames, ignore_index=True) for name, frames in products.items()}
    for name in ("means.csv", "paired_contrasts.csv"):
        data[name]["metric"] = data[name].metric.replace("proposed_score", "adjusted_score")
    episodes = data["per_episode_by_business.csv.gz"].rename(columns={"proposed_score": "adjusted_score"})
    episodes = episodes.drop(columns="proposed_score_seconds")
    scheduling = switch_counts(run_root)
    episodes = episodes.merge(scheduling, on=["group", "condition", "method", "seed", "env_seed"], validate="many_to_one")
    data["per_episode_by_business.csv.gz"] = episodes
    data["coverage.csv"] = pd.DataFrame(coverage)
    data["A_main_subgroups.csv"] = read_group(results_root / "A_main", "main_subgroups.csv")
    data["A_main_subgroups.csv"]["metric"] = data["A_main_subgroups.csv"].metric.replace("proposed_score", "adjusted_score")
    data["D_condition_effects.csv"] = read_group(results_root / "D", "condition_effects.csv")
    data["D_condition_effects.csv"]["metric"] = data["D_condition_effects.csv"].metric.replace("proposed_score", "adjusted_score")

    old_path = OLD_DATA / "per_episode_by_business.csv.gz"
    if sha(old_path) != read(OLD_DATA / "provenance.json")["data_sha256"][old_path.name]:
        raise ValueError("Old executor episode file does not match its provenance")
    old = pd.read_csv(old_path).query("group in @GROUPS")
    common = CASE + ["exposure_s", *dict.fromkeys(value[0] for value in NUMERIC.values())]
    paired = episodes.merge(old[common], on=CASE, suffixes=("_new", "_old"), validate="one_to_one")
    if len(paired) != len(episodes) or len(paired) != len(old):
        raise ValueError("The old and new executors lack one-to-one case coverage")
    np.testing.assert_allclose(paired.exposure_s_new, paired.exposure_s_old, atol=1e-6, rtol=0)
    before, interaction = paired_executor_changes(paired, run_root)
    data["executor_changes_by_method.csv"] = before
    data["executor_effect_on_method_gaps.csv"] = interaction

    totals = data["means.csv"].query("panel == 'weighted_mix'")
    idx = ["group", "condition", "business", "method", "environments"]
    data["all_method_metrics.csv"] = totals.pivot(index=idx, columns="metric", values="mean").reset_index()
    contrasts = data["paired_contrasts.csv"]
    score_labels = contrasts.metric.str.startswith("deduction_") | contrasts.metric.eq("adjusted_score")
    idx = ["group", "condition", "panel", "business", "baseline"]
    terms = contrasts.loc[score_labels].pivot(index=idx, columns="metric", values="md_minus_baseline").reset_index()
    parts = terms.columns[terms.columns.str.startswith("deduction_")]
    terms[parts] *= -1
    np.testing.assert_allclose(terms[parts].sum(axis=1), terms.adjusted_score, atol=1e-7, rtol=0)
    data["paired_score_contributions.csv"] = terms
    return data


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
                      *["| " + " | ".join(row) + " |" for row in rows]])


def interval(row):
    if pd.isna(row.interval_level):
        return f"{row.md_minus_baseline:+.2f}"
    return f"{row.md_minus_baseline:+.2f} [{row.interval_low:+.2f}, {row.interval_high:+.2f}]（{100*row.interval_level:g}%）"


def report(data, output, receipt):
    all_metrics = data["all_method_metrics.csv"].query("business == 'all' and condition == 'baseline' and group == 'A'")
    primary = all_metrics.set_index("method").loc[list(MAIN_METHODS)]
    contrasts = data["paired_contrasts.csv"].query("panel == 'weighted_mix' and business == 'all'")
    base = contrasts.query("condition == 'baseline'")
    top = base.query("group == 'A' and baseline == 'TOPSIS'").set_index("metric")
    means = data["executor_changes_by_method.csv"].query(
        "group == 'A' and condition == 'baseline' and panel == 'weighted_mix' and business == 'all'")
    gap = data["executor_effect_on_method_gaps.csv"].query(
        "group == 'A' and condition == 'baseline' and panel == 'weighted_mix' and business == 'all' and baseline == 'TOPSIS'")
    score_gap = gap.query("metric == 'adjusted_score'").iloc[0]
    score_new = top.loc["adjusted_score", "md_minus_baseline"]
    schedule = data["per_episode_by_business.csv.gz"].query("group == 'A' and business == 'all'")
    diagnostics = schedule.groupby("method")[[*SWITCH_DIAGNOSTICS, "failed_handovers"]].sum()
    main_metrics = [("综合评分", "adjusted_score"), ("物理可用率", "physical_availability_pct"),
                    ("业务达标率", "qos_satisfaction_pct"), ("连续失服超限占时", "excess_time_pct"),
                    ("每小时费用", "expense_per_hour"), ("最长物理断链均值（秒）", "mean_longest_outage_s"),
                    ("每回合完成切换次数", "completed_handovers")]
    changes = means.pivot(index="method", columns="metric", values="mean").loc[list(MAIN_METHODS)]
    subgroup = data["A_main_subgroups.csv"].query("baseline == 'TOPSIS' and metric == 'adjusted_score' and grouping == 'initial_business'")
    lines = [
        "# 双链路切换重评", "",
        "旧链路在目标准备期间独立承载业务。到达原设定的建链完成时刻后，校验目标链路当时的物理可用性。"
        "准备期间源链路断开会记入实际失服。完成校验失败时继续原链路，切换成功后的业务表现由目标链路实际质量决定。"
        "模拟保留触发时随机失败和一次性内部反馈扣减，费用仍按实际承载计。双射频准备开销未建模。", "",
        "锁定原冻结权重、评分公式、业务门限、2 秒决策周期、同一组环境和物理事件。"
        "A–C 对照区间在测试环境内分层配对重采样，并沿用原协议的训练种子重采样方式。"
        "D 组为 20 个环境的描述性参数诊断。旧、新执行器对照复用同批环境，可衡量切换过程的影响。", "",
        "## 主比较", "",
        table(["指标", *[LABELS[key] for key in MAIN_METHODS]],
              [[label, *[f"{value:.2f}" for value in primary[key]]] for label, key in main_metrics]), "",
        "### MD-ICDT 减 TOPSIS", "",
        table(["指标", "配对差值与区间（置信水平）"], [[label, interval(top.loc[key])] for label, key in main_metrics]), "",
        f"MD-ICDT 对 TOPSIS 的评分差由 {score_new-score_gap.md_minus_baseline:+.2f} 分变为 {score_new:+.2f} 分。"
        f"评分差的变化为 {interval(score_gap)}。", "",
        "### 同一方法更换执行器后的变化（新版减旧版）", "",
        table(["方法", "评分（分）", "物理可用率（百分点）", "业务达标率（百分点）", "费用/小时"],
              [[LABELS[method], *[f"{changes.loc[method, key]:+.2f}" for key in
                ("adjusted_score", "physical_availability_pct", "qos_satisfaction_pct", "expense_per_hour")]]
               for method in MAIN_METHODS]), "",
        table(["初始业务组", "MD-ICDT 减 TOPSIS（分）"],
              [[row.label, f"{row.md_minus_baseline:+.2f}"] for row in subgroup.itertuples(index=False)]), "",
        "### 建链完成校验", "",
        table(["方法", "进入准备", "完成时目标不可用", "回合末仍在准备"],
              [[LABELS[method], *[str(int(diagnostics.loc[method, key])) for key in SWITCH_DIAGNOSTICS]]
               for method in MAIN_METHODS]), "",
        "## 消融、时域、轻量对照", "",
        table(["实验组", "对照", "综合评分配对差（分）与区间（置信水平）"],
              [[row.group, LABELS[row.baseline], interval(row)] for row in base.query("metric == 'adjusted_score'").itertuples(index=False)
               if row.group in ("B", "C") or row.group == "A" and row.baseline not in MAIN_METHODS]), "",
        "## 参数诊断", "",
        table(["条件", "MD-ICDT 减 TOPSIS（分）", "物理可用率差（百分点）", "业务达标率差（百分点）"],
              [[condition, *[f"{rows.set_index('metric').loc[key, 'md_minus_baseline']:+.2f}" for key in
                ("adjusted_score", "physical_availability_pct", "qos_satisfaction_pct")]]
               for condition, rows in contrasts.query("group == 'D'").groupby("condition", sort=False)]), "",
        "`account_budget_*` 在同一条新版轨迹上更改费用预算后复评。`budget_*` 和 `delay_*` 重新执行闭环策略。", "",
        f"[数据与覆盖清单](data/) · [全量审计]({receipt.name})", "",
    ]
    (output / "双链路切换重评结果.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RERUN_RUNS)
    parser.add_argument("--results-root", type=Path, default=RERUN_RESULTS)
    parser.add_argument("--output", type=Path, help="Directory for the report and exported data")
    args = parser.parse_args()
    audit = args.results_root / "full_audit.json"
    if not read(audit)["passed"]:
        raise ValueError("The full-suite audit must pass before export")
    output = args.output if args.output is not None else args.results_root
    data_dir = output / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    data = collect(args.results_root, args.run_root)
    for name, frame in data.items():
        frame.to_csv(data_dir / name, encoding="utf-8-sig", index=False, float_format="%.9f")
    write_json(data_dir / "scoring.json", locked_scoring(ROOT / "scoring/locked.json"))
    write_json(data_dir / "provenance.json", {"full_audit_sha256": sha(audit),
        "matched_prior_csv_sha256": sha(OLD_DATA / "per_episode_by_business.csv.gz"),
        "data_sha256": {name: sha(data_dir / name) for name in [*data, "scoring.json"]}})
    output_audit = output / audit.name
    if output_audit.resolve() != audit.resolve():
        copyfile(audit, output_audit)
    report(data, output, output_audit)
    print(data_dir.resolve())


if __name__ == "__main__":
    main()
