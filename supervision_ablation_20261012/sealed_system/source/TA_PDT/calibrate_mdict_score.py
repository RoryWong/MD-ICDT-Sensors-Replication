"""Finite development calibration of absolute critic score weights."""
from __future__ import annotations

import argparse
import json
import os
import numpy as np

from evaluate_mdict_pilot import TARGET_OVERRIDES, make_specs, scaled_delays
from evaluate_v2 import evaluate_episode
from handover_env import HandoverEnvConfig
from policy_mdict import RGMDICTPolicy


def main():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",required=True)
    p.add_argument("--output",required=True); p.add_argument("--device",default="cuda")
    p.add_argument("--episodes",type=int,default=5); p.add_argument("--duration-s",type=float,default=1800)
    args=p.parse_args(); os.makedirs(args.output,exist_ok=True)
    # Small pre-declared grid: actor-only and three progressively stronger
    # absolute-critic corrections. No rule-relative score is introduced.
    grid=((0.0,0.0),(0.025,0.25),(0.05,0.5),(0.10,1.0))
    specs=make_specs(args.episodes,171000,args.duration_s,2.0)
    cfg=HandoverEnvConfig(step_s=2,episode_duration_s=args.duration_s,min_dwell_steps=5,
        lambda_handover=.1,lambda_outage=.15,observation_noise=True,measurement_delay_steps=1,
        handover_delay_steps=scaled_delays(2),handover_failure_prob=0)
    summary={}
    for value_weight,risk_weight in grid:
        rows=[]
        for spec in specs:
            policy=RGMDICTPolicy([args.checkpoint],device=args.device,value_weight=value_weight,
                hard_weight=risk_weight,outage_weight=risk_weight,catastrophic_risk_threshold=.80)
            metrics=evaluate_episode("RG-MD-ICDT",policy,spec,cfg,0,env_overrides=TARGET_OVERRIDES,
                                     oracle_bounds=(1000,-1000))
            rows.append(metrics)
            print(json.dumps({"value_weight":value_weight,"risk_weight":risk_weight,
                "episode":spec.episode_id,"return":metrics.total_return,
                "hard":metrics.hard_violation_rate,"ownership":metrics.learned_ownership_rate}),flush=True)
        key=f"value{value_weight:.3f}_risk{risk_weight:.2f}"
        values=np.asarray([row.total_return for row in rows])
        summary[key]={"value_weight":value_weight,"risk_weight":risk_weight,
            "mean_return":float(values.mean()),"min_return":float(values.min()),
            "std_return":float(values.std(ddof=1)),
            "mean_qos":float(np.mean([row.qos_satisfaction_rate for row in rows])),
            "mean_hard":float(np.mean([row.hard_violation_rate for row in rows])),
            "mean_ownership":float(np.mean([row.learned_ownership_rate for row in rows])),
            "mean_fallback":float(np.mean([row.guardian_fallback_rate for row in rows]))}
    eligible={k:v for k,v in summary.items() if v["mean_ownership"]>=.90 and v["mean_fallback"]<=.10}
    selected=max(eligible,key=lambda k:(eligible[k]["mean_return"],eligible[k]["min_return"]))
    payload={"selection_rule":"control_gates_then_mean_return_then_min_return",
             "selected":selected,"summary":summary,"paper_claim_allowed":False,
             "reason":"single_seed_five_episode_development_calibration"}
    with open(os.path.join(args.output,"score_calibration.json"),"w",encoding="utf-8") as h:
        json.dump(payload,h,indent=2)
    print(json.dumps(payload,indent=2))


if __name__=="__main__": main()
