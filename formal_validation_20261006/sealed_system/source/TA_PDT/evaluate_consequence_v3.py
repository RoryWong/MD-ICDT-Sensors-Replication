"""Validation-only closed-loop comparison for ICAM and Hysteresis."""
from __future__ import annotations
import argparse, json, os, sys

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SIM=os.path.join(ROOT,"maritime_sim_V6")
for path in (SIM,os.path.join(ROOT,"TA_PDT")):
    if path not in sys.path: sys.path.insert(0,path)
from behavior_policies import HysteresisPolicy
from evaluate_v2 import BehaviorPolicyWrapper, EpisodeSpec, evaluate_suite
from generate_consequence_data import _config
from policy_consequence import ConsequenceAwarePolicy
from reward_function import ServiceType


def run(checkpoints, output, episodes=5, base_seed=830000, device="cuda", duration=240.0,
        min_return_lcb=0.0, min_qos_lcb=-0.01, max_hard_ucb=0.01,
        harm_threshold=0.25, uncertainty_threshold=float("inf"),
        min_return_median=0.0, strict_quantile_gates=True):
    specs=[EpisodeSpec(i,base_seed+i,base_seed+i+7919,"safety_message",traj_type="C",
                       scenario="compound_emergency_ood") for i in range(episodes)]
    base=_config(base_seed,"safety_message","compound_emergency_ood",duration)
    factories={
      "Hysteresis":lambda spec: BehaviorPolicyWrapper(HysteresisPolicy(ServiceType(spec.service_type),0.1,
          intent_vector=spec.intent,qos_source="observed")),
      "ICAM-Hybrid":lambda spec: ConsequenceAwarePolicy(checkpoints,device=device,
          min_return_lcb=min_return_lcb,min_qos_lcb=min_qos_lcb,
          max_hard_ucb=max_hard_ucb,harm_threshold=harm_threshold,
          uncertainty_threshold=uncertainty_threshold,min_return_median=min_return_median,
          strict_quantile_gates=strict_quantile_gates),
      "ICAM-Pure":lambda spec: ConsequenceAwarePolicy(checkpoints,device=device,pure_model=True),
    }
    result=evaluate_suite(factories,specs,base,output,seed=0)
    return result["aggregate"]

def main():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoints",nargs="+",required=True); p.add_argument("--output",required=True)
    p.add_argument("--episodes",type=int,default=5); p.add_argument("--base-seed",type=int,default=830000)
    p.add_argument("--device",default="cuda"); p.add_argument("--duration",type=float,default=240.0)
    p.add_argument("--min-return-lcb",type=float,default=0.0)
    p.add_argument("--min-qos-lcb",type=float,default=-0.01)
    p.add_argument("--max-hard-ucb",type=float,default=0.01)
    p.add_argument("--harm-threshold",type=float,default=0.25)
    p.add_argument("--min-return-median",type=float,default=0.0)
    p.add_argument("--harm-gate-only",action="store_true")
    p.add_argument("--uncertainty-threshold",type=float,default=float("inf"))
    a=p.parse_args(); print(json.dumps(run(a.checkpoints,a.output,a.episodes,a.base_seed,a.device,a.duration,
                                         a.min_return_lcb,a.min_qos_lcb,a.max_hard_ucb,
                                         a.harm_threshold,a.uncertainty_threshold,
                                         a.min_return_median,not a.harm_gate_only),indent=2))
if __name__=="__main__": main()
