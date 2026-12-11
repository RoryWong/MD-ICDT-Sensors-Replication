"""Predeclared environment/seed bootstrap and source-data-backed paper tables."""
import json
from evaluation_stage import load_stage
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
METRICS = ["v4_return","physical_outage_rate","qos_rate","hard_rate",
           "expense","requested_switches","max_service_failure_s"]
SEEDS = [0,7,42,101,202]


def boot_delta(left, right, strata, rng, paired_seeds, samples=20000):
    estimates=[]
    groups=[np.flatnonzero(strata==s) for s in np.unique(strata)]
    for start in range(0,samples,1000):
        n=min(1000,samples-start)
        env=np.concatenate([g[rng.integers(0,len(g),(n,len(g)))] for g in groups],axis=1)
        seed_left=rng.integers(0,left.shape[1],(n,left.shape[1]))
        if right.shape[1]==1:
            seed_right=np.zeros((n,1),dtype=int)
        elif paired_seeds:
            seed_right=seed_left
        else:
            seed_right=rng.integers(0,right.shape[1],(n,right.shape[1]))
        lv=left[env[:,:,None],seed_left[:,None,:]].mean(axis=(1,2))
        rv=right[env[:,:,None],seed_right[:,None,:]].mean(axis=(1,2))
        estimates.extend((lv-rv).tolist())
    return np.asarray(estimates)


def main():
    stage, manifest = load_stage()
    n_env = stage["independent_environments"]
    assert (EXP/"independent_evaluation_complete.json").exists()
    completion = json.loads((EXP/"independent_evaluation_complete.json").read_text(encoding="utf-8"))
    assert completion["complete"] and completion["cells"] == stage["cells"]
    records=[json.loads(p.read_text(encoding="utf-8"))
             for p in (EXP/"independent_results/cells").rglob("*.json")]
    df=pd.DataFrame(records)
    assert len(df)==stage["cells"] and df.env_seed.nunique()==n_env
    assert set(df.env_seed)=={i["env_seed"] for i in manifest["environments"]}
    assert not df.duplicated(["method","seed","env_seed"]).any()
    out=EXP/"statistics";out.mkdir(exist_ok=True)
    df.to_csv(out/"per_episode.csv",index=False,encoding="utf-8")
    means=df.groupby("method")[METRICS].mean().reset_index()
    means.to_csv(out/"method_means.csv",index=False,encoding="utf-8")
    df.groupby(["method","scenario","business_schedule","service_type"])[METRICS].mean().reset_index(
        ).to_csv(out/"subgroup_means.csv",index=False,encoding="utf-8")
    df.groupby(["method","seed"])[METRICS].mean().reset_index(
        ).to_csv(out/"seed_means.csv",index=False,encoding="utf-8")
    envs=df.drop_duplicates("env_seed").sort_values("env_seed")
    strata=envs.stratum.to_numpy()
    def matrix(method,metric):
        pivot=df[df.method==method].pivot(index="env_seed",columns="seed",values=metric)
        return pivot.reindex(envs.env_seed).to_numpy()
    rg="RG-MD-ICDT"
    contrasts=[]
    rng=np.random.default_rng(10603001)
    comparators=["TOPSIS","Vanilla-DQN","Vanilla-DT",
                 "RG-no-D2","RG-no-explicit-intent","RG-gated"]
    for comparator in comparators:
        for metric in METRICS:
            left=matrix(rg,metric);right=matrix(comparator,metric)
            paired=comparator.startswith("RG-")
            estimates=boot_delta(left,right,strata,rng,paired)
            lo,hi=np.quantile(estimates,[.025,.975])
            primary=comparator=="TOPSIS" and metric in ["v4_return","physical_outage_rate"]
            plo,phi=np.quantile(estimates,[.0125,.9875]) if primary else (np.nan,np.nan)
            contrasts.append({
                "left":rg,"right":comparator,"metric":metric,
                "mean_difference":float(left.mean()-right.mean()),
                "descriptive_95_lo":float(lo),"descriptive_95_hi":float(hi),
                "primary":primary,"adjusted_97_5_lo":float(plo),
                "adjusted_97_5_hi":float(phi),
                "independent_environments":n_env,"learned_model_seeds":5,
                "model_seed_resampling":"paired" if paired else "independent/deterministic_TOPSIS"})
    pd.DataFrame(contrasts).to_csv(out/"paired_contrasts.csv",index=False,encoding="utf-8")
    marginal=[]
    for method in ["TOPSIS","Vanilla-DQN","Vanilla-DT","RG-MD-ICDT"]:
        for metric in ["expense","qos_rate"]:
            values=matrix(method,metric)
            samples=boot_delta(values,np.zeros((n_env,1)),strata,rng,False)
            lo,hi=np.quantile(samples,[.025,.975])
            marginal.append({"method":method,"metric":metric,
                             "mean":float(values.mean()),"lo":float(lo),"hi":float(hi)})
    pd.DataFrame(marginal).to_csv(out/"operating_point_intervals.csv",index=False,encoding="utf-8")
    result={"role":stage["role"],"independent_environments":n_env,"model_seeds":SEEDS,
            "cells":len(df),"primary_endpoints":[r for r in contrasts if r["primary"]],
            "scope":"Existing model, original gated-v3 selection, pure-v4 deployment; no tuning after results",
            "formal_superiority_not_automatic":True}
    (out/"primary_results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    lines=["# 第一阶段独立评估：初步结果\n",f"{n_env}个独立环境，5个模型种子。每个分层5个环境。原200环境计划保留。\n"
           "本轮用于初步判断；后续是否追加评估取决于本轮结果，因此区间不能自动解释为序贯确认。\n"
           "主比较的两端点使用97.5%交叉bootstrap区间，"
           "其余95%区间只作描述。未根据结果改模型或删场景。\n",
           "| 指标（RG−TOPSIS） | 均值差 | 调整后区间 |",
           "|---|---:|---|"]
    for row in result["primary_endpoints"]:
        lines.append(f"| {row['metric']} | {row['mean_difference']:.6f} | "
                     f"[{row['adjusted_97_5_lo']:.6f}, {row['adjusted_97_5_hi']:.6f}] |")
    lines.extend(["","## 解释边界",
                  "物理断链减少若得到支持，也需同时报告QoS、费用、切换和失服；"
                  "评分差未得到支持时不声明综合优势。机制消融只解释本次训练/数据合同，"
                  "不是任意架构或任意海域的因果保证。"])
    (EXP/"INDEPENDENT_RESULTS.md").write_text("\n".join(lines),encoding="utf-8")
    print("Completed predeclared independent statistics.")


if __name__=="__main__":
    main()
