"""Frozen ICAM v6 transfer evaluation on existing non-controlled scenarios."""
from __future__ import annotations
import argparse, json, os, sys

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM=os.path.join(ROOT,"maritime_sim_V6")
for path in (SIM,os.path.join(ROOT,"TA_PDT")):
    if path not in sys.path: sys.path.insert(0,path)
from behavior_policies import HysteresisPolicy
from evaluate_v2 import BehaviorPolicyWrapper, EpisodeSpec, evaluate_suite
from generate_consequence_data import _config
from policy_consequence import ConsequenceAwarePolicy
from reward_function import ServiceType
from run_development_upper_bound_v25 import paired_bootstrap


def run(checkpoints, output, scenario, episodes=40, base_seed=986000,
        duration=900.0, device="cuda"):
    specs=[EpisodeSpec(i,base_seed+i,base_seed+i+7919,"safety_message",
                       traj_type="C",scenario=scenario) for i in range(episodes)]
    base=_config(base_seed,"safety_message",scenario,duration)
    factories={
        "Hysteresis":lambda spec: BehaviorPolicyWrapper(HysteresisPolicy(
            ServiceType(spec.service_type),0.1,intent_vector=spec.intent,qos_source="observed")),
        "ICAM-v6-Hybrid":lambda spec: ConsequenceAwarePolicy(
            checkpoints,device=device,min_return_lcb=-0.5,
            min_safe_probability=0.75,max_harm_probability=0.90,
            uncertainty_beta=1.0,cooldown_steps=150,
            min_recent_reward=0.75,recent_reward_steps=15),
    }
    os.makedirs(output,exist_ok=True)
    contract={"evidence_tier":"frozen_external_scenario_stress_test",
              "scenario":scenario,"episodes":episodes,"base_seed":base_seed,
              "duration_s":duration,
              "parameters":"v6.1 validation-calibrated recent-reward support guard",
              "min_recent_reward":0.75,"recent_reward_steps":15}
    with open(os.path.join(output,"experiment_contract.json"),"w",encoding="utf-8") as handle:
        json.dump(contract,handle,indent=2)
    result=evaluate_suite(factories,specs,base,output,seed=0)
    stats=paired_bootstrap(result["rows"])
    with open(os.path.join(output,"paired_bootstrap.json"),"w",encoding="utf-8") as handle:
        json.dump(stats,handle,indent=2)
    return {"aggregate":result["aggregate"],"paired_bootstrap":stats}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--checkpoints",nargs="+",required=True)
    p.add_argument("--output",required=True);p.add_argument("--scenario",required=True)
    p.add_argument("--episodes",type=int,default=40);p.add_argument("--base-seed",type=int,default=986000)
    p.add_argument("--duration",type=float,default=900);p.add_argument("--device",default="cuda")
    a=p.parse_args();print(json.dumps(run(a.checkpoints,a.output,a.scenario,a.episodes,a.base_seed,a.duration,a.device),indent=2))
