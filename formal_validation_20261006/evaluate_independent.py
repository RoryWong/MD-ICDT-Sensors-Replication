"""Frozen-model independent confirmation with resumable cells and slim traces."""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from evaluation_stage import load_stage
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent
SYSTEM = EXP/"sealed_system"
RUNS = SYSTEM/"runs"
REF = RUNS/"reference_v38"
FULL = RUNS/"formal_full_20261006"
NOINTENT = RUNS/"formal_no_intent_20261006"
sys.path[:0] = [str(ROOT), str(ROOT/"source/TA_PDT"),
               str(ROOT/"source/maritime_sim_V6")]

import numpy as np
import torch
import runtime
from evaluate_v2 import EpisodeSpec, BehaviorPolicyWrapper, DTPolicyWrapper, _config_for_spec
from generate_v2_data import scenario_overrides
from run_rg_experiments import base_config, make_dqn, seed_all
from v2_dataset import NormalizationStats
from model_icdt import IntentConditionedDT
from policy_mdict import RGMDICTPolicy
from contract_policies import ContractTOPSISPolicy, ContractDQNWrapper
from reward_function import ServiceType
from handover_env import MaritimeHandoverEnv
from scoring_rule_v5 import step_reward_v5

SEEDS = [0,7,42,101,202]
ARMS = ["TOPSIS","Vanilla-DQN","Vanilla-DT","RG-MD-ICDT",
        "RG-no-D2","RG-no-explicit-intent","RG-gated"]
DEVICE = "cuda"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths(seed):
    source = REF if seed in [0,7,42] else FULL
    return {"Vanilla-DQN": source/f"common/seed_{seed}/Vanilla-DQN.pt",
            "Vanilla-DT": source/f"common/seed_{seed}/Vanilla-DT_seed{seed}.pth",
            "RG-MD-ICDT": source/f"d2C_s{seed}_e20/best_d2_selected.pt",
            "RG-no-D2": source/f"d2B_s{seed}_e20/best_d2_selected.pt",
            "RG-no-explicit-intent": NOINTENT/f"d2C_s{seed}_e20/best_d2_selected.pt",
            "RG-gated": source/f"d2C_s{seed}_e20/best_d2_selected.pt"}


def check_gates():
    protocol = json.loads((EXP/"protocol.json").read_text(encoding="utf-8"))
    frozen = json.loads((EXP/"freeze_hashes.json").read_text(encoding="utf-8"))
    assert all(sha(EXP/name)==value for name,value in frozen.items())
    assert (EXP/"training_complete.json").exists(), "All trained arms must complete first"
    inventory = []
    for seed in SEEDS:
        for arm,path in paths(seed).items():
            assert path.exists(), str(path)
            item={"seed":seed,"arm":arm,"path":str(path),"sha256":sha(path)}
            if arm.startswith("RG"):
                c=torch.load(path,map_location="cpu",weights_only=False)
                assert c["actor_trained"] and int(c["seed"])==seed
                assert all(torch.isfinite(t).all() for t in c["model"].values())
                expected="no_intent" if arm=="RG-no-explicit-intent" else "full"
                assert c["_information_condition"]==expected
                item["information_condition"]=expected
            inventory.append(item)
    stage, manifest = load_stage()
    new={v["env_seed"] for v in manifest["environments"]}
    old=json.loads((ROOT/"frozen_artifacts/episode_splits.json").read_text(encoding="utf-8"))
    oldids={v["env_seed"] for group in old.values() for v in group}
    for n in ["bootstrap_train.npz","bootstrap_val.npz"]:
        with np.load(REF/n,allow_pickle=False) as a: oldids.update(a["env_seeds"].tolist())
    assert len(new)==stage["independent_environments"] and not new.intersection(oldids)
    source_manifest=json.loads((SYSTEM/"source_manifest.json").read_text(encoding="utf-8"))
    assert all(sha(ROOT/"source"/name)==value for name,value in source_manifest.items())
    evaluation_manifest={"protocol_hash":sha(EXP/"protocol.json"),
                         "environment_manifest_hash":sha(EXP/stage["environment_manifest"]),
                         "stage_amendment_hash":sha(EXP/"stage100_amendment.json"),
                         "stage_loader_hash":sha(EXP/"evaluation_stage.py"),
                         "evaluation_role":stage["role"],
                         "evaluation_code_hash":sha(Path(__file__)),
                         "weights":inventory}
    target=EXP/"evaluation_manifest.json"
    if target.exists():
        assert json.loads(target.read_text(encoding="utf-8"))==evaluation_manifest, \
            "Inputs changed since evaluation; do not reuse old cells"
    else:
        target.write_text(json.dumps(evaluation_manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    # Verify explicit intent is actually masked in the trained no-intent model.
    old_spec=old["development"][0]
    spec=EpisodeSpec(episode_id=old_spec["episode_id"],env_seed=old_spec["env_seed"],
                    traj_seed=old_spec["traj_seed"],scenario=old_spec["scenario"],
                    service_type=old_spec["service_type"],traj_type=old_spec["traj_type"],
                    intent=tuple(old_spec["intent"]),
                    intent_schedule=tuple((k,tuple(u)) for k,u in old_spec["intent_schedule"]))
    intent_checks=[]
    for seed in SEEDS:
        runtime.ACTIVE.information_condition="no_intent"
        policy=RGMDICTPolicy([str(paths(seed)["RG-no-explicit-intent"])],device="cpu",
            value_weight=0,hard_weight=0,outage_weight=0,
            catastrophic_risk_threshold=1.1,emergency_risk_threshold=1.1,
            ood_z_threshold=float("inf"))
        captured={}
        def capture(module,inputs):
            captured["intent"]=inputs[0].detach().cpu().numpy().copy()
        hook=policy.models[0].intent.register_forward_pre_hook(capture)
        env=MaritimeHandoverEnv(_config_for_spec(base_config(900),spec,scenario_overrides(spec.scenario)))
        observation,initial=env.reset();policy.reset(spec,observation,initial)
        policy.act(observation,env);hook.remove()
        assert np.count_nonzero(captured["intent"])==0
        intent_checks.append({"seed":seed,"intent_embedding_input_nonzero_count":0})
    runtime.ACTIVE.information_condition="full"
    (EXP/"pre_evaluation_gates.json").write_text(json.dumps({
        "passed":True,"environment_seeds_disjoint":True,
        "policy_truth_access":"only observed QoS and public control/current intent; true outcomes used after action",
        "future_rtg":"global validation initialization, realized v3 recursion",
        "weights":inventory,"explicit_intent_mask_checks":intent_checks},
        ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest["environments"]


def make_policies(seed):
    p=paths(seed)
    runtime.ACTIVE.information_condition="full"
    stats=NormalizationStats.load(str(ROOT/"frozen_artifacts/normalization.json"))
    targets=json.loads((ROOT/"frozen_artifacts/validation_targets.json").read_text(encoding="utf-8"))
    dqn=make_dqn(DEVICE);dqn.load(str(p["Vanilla-DQN"]));dqn.q_net.eval();dqn.q_target.eval()
    dt,meta=IntentConditionedDT.load_checkpoint(str(p["Vanilla-DT"]),DEVICE)
    assert meta["seed"]==seed and dt.intent_mode=="continuous";dt.eval()
    policies={"Vanilla-DQN":ContractDQNWrapper(dqn,stats),
              "Vanilla-DT":DTPolicyWrapper(dt,stats,targets["__global__"],DEVICE)}
    for arm in ["RG-MD-ICDT","RG-no-D2","RG-no-explicit-intent","RG-gated"]:
        gated=arm=="RG-gated"
        policies[arm]=RGMDICTPolicy([str(p[arm])],device=DEVICE,
            value_weight=0,hard_weight=0,outage_weight=0,
            catastrophic_risk_threshold=.80 if gated else 1.1,
            emergency_risk_threshold=.995 if gated else 1.1,
            ood_z_threshold=8.0 if gated else float("inf"))
    return policies


def replay(arm,seed,item,policy,trace_path):
    runtime.ACTIVE.information_condition="no_intent" if arm=="RG-no-explicit-intent" else "full"
    spec=EpisodeSpec(episode_id=item["episode_id"],env_seed=item["env_seed"],
                    traj_seed=item["traj_seed"],scenario=item["scenario"],
                    service_type=item["service_type"],traj_type=item["traj_type"],
                    initial_network=item["initial_network"],intent=tuple(item["intent"]),
                    intent_schedule=tuple((k,tuple(u)) for k,u in item["intent_schedule"]))
    if arm=="TOPSIS":
        policy=BehaviorPolicyWrapper(ContractTOPSISPolicy(ServiceType(spec.service_type),
               intent_vector=spec.intent,qos_source="observed"))
    env=MaritimeHandoverEnv(_config_for_spec(base_config(900),spec,scenario_overrides(spec.scenario)))
    observation,initial=env.reset();policy.reset(spec,observation,initial)
    seed_all(seed)
    total_v3=total_v4=expense=budget=0.
    qos=hard=outage=gap_exceed=0
    requests=completed=blocked=failed=0
    current_gap=max_gap=outage_gap=max_outage=0
    n=0;inference=0.
    trace_path.parent.mkdir(parents=True,exist_ok=True)
    with trace_path.open("w",newline="",encoding="utf-8") as handle:
        writer=None
        while True:
            intent=env.current_intent.copy()
            t=time.perf_counter();action=int(policy.act(observation,env));inference+=time.perf_counter()-t
            observation,reward,term,trunc,info=env.step(action)
            policy.observe(float(reward),info)
            b=info["reward_breakdown"];score=step_reward_v5(b,float(intent[4]))
            total_v3+=reward;total_v4+=score;expense+=b["expense_credits"];budget+=b["allowed_budget_credits"]
            qos+=int(b["qos_satisfied"]);hard+=int(b["hard_violation"]);outage+=int(b["physical_outage"])
            gap_exceed+=int(b["interruption_tolerance_exceeded"])
            requests+=int(info["switch_requested"]);completed+=int(info["handover_completed"])
            blocked+=int(info["switch_blocked"]);failed+=int(info["handover_failed"])
            current_gap=0 if b["qos_satisfied"] else current_gap+2
            outage_gap=outage_gap+2 if b["physical_outage"] else 0
            max_gap=max(max_gap,current_gap);max_outage=max(max_outage,outage_gap)
            row={"step":n,"network":info["current_network_after"],"v3":reward,"v4":score,
                 "qos":b["qos_satisfied"],"hard":b["hard_violation"],"outage":b["physical_outage"],
                 "expense":b["expense_credits"],"budget":b["allowed_budget_credits"],
                 "switch_requested":info["switch_requested"],"handover_completed":info["handover_completed"],
                 "handover_cost":b["handover_cost"],"continuity_cost":b["continuity_cost"],
                 "intent":json.dumps(intent.tolist())}
            if arm.startswith("RG"):
                d=policy.last_decision or {};row.update(guardian_reason=d.get("reason"),
                                                      proposal=d.get("proposal"))
            if writer is None:
                writer=csv.DictWriter(handle,fieldnames=list(row));writer.writeheader()
            writer.writerow(row);n+=1
            if term or trunc:break
    assert n==450
    row={"method":arm,"seed":seed,**{k:item[k] for k in ["episode_id","env_seed","traj_seed",
         "scenario","service_type","business_schedule","replica","stratum"]},
         "n_steps":n,"v3_return":total_v3,"v4_return":total_v4,"qos_rate":qos/n,
         "hard_rate":hard/n,"physical_outage_rate":outage/n,
         "expense":expense,"budget":budget,"overspend":max(0,expense-budget),
         "requested_switches":requests,"completed_handovers":completed,"blocked_switches":blocked,
         "failed_handovers":failed,"max_service_failure_s":max_gap,"max_physical_outage_s":max_outage,
         "interruption_exceed_rate":gap_exceed/n,"inference_s":inference}
    if hasattr(policy,"diagnostics"):row.update(policy.diagnostics())
    return row


def main():
    p=argparse.ArgumentParser();p.add_argument("--gate-only",action="store_true")
    args=p.parse_args();torch.set_num_threads(1)
    items=check_gates()
    if args.gate_only:return
    total=len(items)*(1+len(SEEDS)*6);done=0
    out=EXP/"independent_results";(out/"cells").mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        policies=make_policies(seed)
        for item in items:
            for arm in ARMS:
                if arm=="TOPSIS" and seed!=0:continue
                path=out/"cells"/arm/f"seed{seed}_ep{item['episode_id']}.json"
                if path.exists():
                    done+=1;continue
                t=time.perf_counter()
                row=replay(arm,seed,item,policies.get(arm),
                           out/"traces"/arm/f"seed{seed}_ep{item['episode_id']}.csv")
                path.parent.mkdir(parents=True,exist_ok=True)
                temporary=path.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(row,ensure_ascii=False),encoding="utf-8")
                temporary.replace(path)
                done+=1
                status={"phase":"independent_evaluation","done":done,"total":total,
                        "seed":seed,"method":arm,"episode":item["episode_id"],"cell_s":time.perf_counter()-t}
                (EXP/"progress.json").write_text(json.dumps(status),encoding="utf-8")
                if done%20==0:print(json.dumps(status),flush=True)
        del policies
        torch.cuda.empty_cache()
    (EXP/"independent_evaluation_complete.json").write_text(
        json.dumps({"cells":done,"complete":done==total}),encoding="utf-8")


if __name__=="__main__":
    main()
