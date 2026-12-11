"""Same environment and score as phase A/B, optional per-step audit traces."""
import csv
import time
import common as c
import numpy as np
import torch
from evaluate_v2 import EpisodeSpec, _config_for_spec
from generate_v2_data import scenario_overrides
from run_rg_experiments import base_config, seed_all
from handover_env import MaritimeHandoverEnv
from scoring_rule_v5 import step_reward_v5
from policy_mdict import RGMDICTPolicy


def full_policy(seed, device):
    return RGMDICTPolicy([str(c.asset_paths(seed)['full'])], device=device,
        value_weight=0,hard_weight=0,outage_weight=0,
        catastrophic_risk_threshold=1.1,emergency_risk_threshold=1.1,ood_z_threshold=float('inf'))


def replay(arm, seed, item, policy, trace=None):
    spec=EpisodeSpec(episode_id=item['episode_id'],env_seed=item['env_seed'],
        traj_seed=item['traj_seed'],scenario=item['scenario'],service_type=item['service_type'],
        traj_type=item['traj_type'], initial_network=item.get('initial_network'),
        intent=tuple(item['intent']),intent_schedule=tuple((k,tuple(u)) for k,u in item['intent_schedule']))
    env=MaritimeHandoverEnv(_config_for_spec(base_config(900),spec,scenario_overrides(spec.scenario)))
    obs, initial=env.reset(); policy.reset(spec,obs,initial); seed_all(seed)
    totals=dict(v3_return=0.,v4_return=0.,expense=0.,budget=0.,requested_switches=0,
        completed_handovers=0,blocked_switches=0,failed_handovers=0,qos_rate=0,hard_rate=0,physical_outage_rate=0)
    n=gap=longest=outage_gap=max_outage=0; times=[]
    handle=None
    if trace:
        trace.parent.mkdir(parents=True,exist_ok=True); handle=trace.open('w',newline='',encoding='utf-8')
    try:
        while True:
            intent=env.current_intent.copy()
            gpu=str(policy.device).startswith('cuda')
            if gpu: torch.cuda.synchronize()
            start=time.perf_counter(); action=int(policy.act(obs,env))
            if gpu: torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
            # Check the shared observed-only interface before every executed action.
            assert RGMDICTPolicy._legal_mask(obs,env)[action]
            obs,reward,term,trunc,info=env.step(action); policy.observe(float(reward),info)
            b=info['reward_breakdown']; score=step_reward_v5(b,float(intent[4]))
            for key,value in [('v3_return',reward),('v4_return',score),('expense',b['expense_credits']),
                ('budget',b['allowed_budget_credits']),('qos_rate',b['qos_satisfied']),
                ('hard_rate',b['hard_violation']),('physical_outage_rate',b['physical_outage']),
                ('requested_switches',info['switch_requested']),('completed_handovers',info['handover_completed']),
                ('blocked_switches',info['switch_blocked']),('failed_handovers',info['handover_failed'])]: totals[key]+=value
            gap=0 if b['qos_satisfied'] else gap+2; longest=max(longest,gap)
            outage_gap=outage_gap+2 if b['physical_outage'] else 0; max_outage=max(max_outage,outage_gap)
            if handle:
                row={'step':n,'network':info['current_network_after'],'v3':reward,'v4':score,
                     'qos':b['qos_satisfied'],'hard':b['hard_violation'],'outage':b['physical_outage'],
                     'expense':b['expense_credits'],'budget':b['allowed_budget_credits'],
                     'switch_requested':info['switch_requested'],'handover_completed':info['handover_completed'],
                     'action':action,'intent':__import__('json').dumps(intent.tolist())}
                if n==0:
                    writer=csv.DictWriter(handle,fieldnames=list(row));writer.writeheader()
                writer.writerow(row)
            n+=1
            if term or trunc: break
    finally:
        if handle: handle.close()
    assert n==450
    for k in ['qos_rate','hard_rate','physical_outage_rate']: totals[k]/=n
    return {'method':arm,'seed':seed,**item,**totals,'n_steps':n,
        'max_service_failure_s':longest,'max_physical_outage_s':max_outage,
        'inference_s':sum(times),'decision_median_ms':float(np.median(times)*1000),
        'decision_p95_ms':float(np.quantile(times,.95)*1000)}


def validation_items():
    return c.read(c.ROOT/'frozen_artifacts/episode_splits.json')['val']
