"""Write bounded numerical results after complete independent evaluation.

No unconditional superiority or mechanistic claim is generated.
The original manuscript remains preserved; the result-integrated draft is separate.
"""
import json
from evaluation_stage import load_stage
import sys
import time
from pathlib import Path
import pandas as pd

EXP=Path(__file__).resolve().parent
ROOT=EXP.parent


def main():
    if "--wait" in sys.argv:
        while not (EXP/"pipeline_complete.json").exists():
            time.sleep(20)
    stats=EXP/"statistics"
    result=json.loads((stats/"primary_results.json").read_text(encoding="utf-8"))
    stage, _ = load_stage()
    assert result["cells"]==stage["cells"] and result["role"]==stage["role"]
    n_env=stage["independent_environments"]
    means=pd.read_csv(stats/"method_means.csv").set_index("method")
    effects=pd.read_csv(stats/"paired_contrasts.csv")
    rows=result["primary_endpoints"]
    by_metric={r["metric"]:r for r in rows}
    score=by_metric["v4_return"];outage=by_metric["physical_outage_rate"]
    score_supported=score["adjusted_97_5_lo"]>0
    outage_supported=outage["adjusted_97_5_hi"]<0
    if score_supported and outage_supported:
        interpretation="两项预声明主要端点的调整区间均支持本评估分布中的相应收益；适用范围限于本模型、数据与环境协议。"
    elif outage_supported:
        interpretation="物理断链减少得到主要端点区间支持，但综合评分优势未得到同等支持，应将结果定位为有代价的连续性权衡。"
    elif score_supported:
        interpretation="综合评分差得到主要端点区间支持，但物理断链改善未得到同等支持，不应据此声称可靠性全面改善。"
    else:
        interpretation="两项主要端点均未确认相应优势，当前独立证据不足以将本模型表述为优于TOPSIS。应保留真实结果并重新评估论文主张。"
    lines=["# 第一阶段初步独立结果、讨论与摘要工作稿",
           "",
           "身份：100环境阶段性评估工作稿，待作者审读。后续行动由本轮结果决定，不视为最终确认；不能据此宣称样本量已足够。",
           "",
           "## 独立结果",
           "",
           f"原冻结200环境方案经用户在观察结果前修订为第一阶段{n_env}环境，五个模型种子完成主比较和三个消融，共{stage['cells']}条闭环回合。"
           "训练、选模和部署配置没有根据本组结果调整。TOPSIS在每个环境只运行一次。",
           "",
           "| 方法 | v4评分 | QoS满足率 | 物理断链比例 | 费用 | 请求切换/回合 |",
           "|---|---:|---:|---:|---:|---:|"]
    order=["TOPSIS","Vanilla-DQN","Vanilla-DT","RG-MD-ICDT",
           "RG-no-D2","RG-no-explicit-intent","RG-gated"]
    for method in order:
        r=means.loc[method]
        lines.append(f"| {method} | {r.v4_return:.3f} | {r.qos_rate:.4f} | "
                     f"{r.physical_outage_rate:.4f} | {r.expense:.3f} | {r.requested_switches:.2f} |")
    lines.extend(["","## 两项主要端点","",
                  "| RG−TOPSIS | 均值差 | 调整后97.5%区间 |",
                  "|---|---:|---|"])
    for r in rows:
        lines.append(f"| {r['metric']} | {r['mean_difference']:.6f} | "
                     f"[{r['adjusted_97_5_lo']:.6f}, {r['adjusted_97_5_hi']:.6f}] |")
    lines.extend(["",interpretation,"","## 机制消融的描述性结果","",
                  "| RG−消融 | 指标 | 均值差 | 描述性95%区间 |",
                  "|---|---|---:|---|"])
    for _,r in effects[effects.right.str.startswith("RG-") & effects.metric.isin(
            ["v4_return","physical_outage_rate","qos_rate"])].iterrows():
        lines.append(f"| {r.right} | {r.metric} | {r.mean_difference:.6f} | "
                     f"[{r.descriptive_95_lo:.6f}, {r.descriptive_95_hi:.6f}] |")
    lines.extend(["","这些区间是预声明的描述性机制比较，不替代独立因果分解；"
                  "去意图臂重新训练，但历史奖励仍可间接传达需求。风险门结果不构成安全保证。",
                  "","## 讨论","",
                  interpretation,
                  "","本轮的效应与区间仅作阶段性解释；若据此调整模型或选模，该批环境转为开发证据。余下100环境保持未评估。",
                  "","评价应同时考虑QoS、硬违例、费用、切换与失服。"
                  "名义延时特征与实际环境延时的差异、抽象费用假设、2秒分辨率和单决策器范围均保留。"
                  "同一份训练数据上的五个初始化仅刻画条件于该训练资产的训练随机性，"
                  "不能推广为跨训练数据集或真实海试的保证。",
                  "","## 摘要结果句（供替换）","",
                  f"在{n_env}个新环境实例和五个模型种子的初步独立评估中，提出方法相对TOPSIS的评价评分差为"
                  f"{score['mean_difference']:.3f}（调整后97.5%区间"
                  f"{score['adjusted_97_5_lo']:.3f}至{score['adjusted_97_5_hi']:.3f}），"
                  f"物理断链比例差为{outage['mean_difference']:.5f}（"
                  f"{outage['adjusted_97_5_lo']:.5f}至{outage['adjusted_97_5_hi']:.5f}）。"
                  +interpretation,
                  "","## 完成与待审读","",
                  "原始结果、置信区间、分项与图表已生成。仍需审读每个分项、检查图表物理尺寸和文字，"
                  "据最终证据决定论文主张；本文件不自动宣布SCI录用或全场景优越。"])
    (EXP/"RESULTS_DISCUSSION_ABSTRACT_DRAFT.md").write_text("\n".join(lines),encoding="utf-8")
    main_draft=ROOT/"doc/codex/paper_draft_20261006/海上选网论文中文初稿.md"
    target=ROOT/"doc/codex/paper_draft_20261006/海上选网论文_含独立结果工作稿.md"
    target.write_text(main_draft.read_text(encoding="utf-8")+"\n\n---\n\n"+"\n".join(lines),encoding="utf-8")
    (EXP/"paper_result_draft_complete.json").write_text(
        json.dumps({"generated":True,"evidence_review_and_figure_QA_pending":True}),encoding="utf-8")
    print("Bounded results, discussion and abstract draft written; original preserved.")


if __name__=="__main__":
    main()
