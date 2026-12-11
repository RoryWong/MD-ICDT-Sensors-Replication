"""Batch only policy forward calls; each environment keeps its own causal state."""
import copy
import csv
import time
import common as c
import numpy as np
import torch
from rollout import EpisodeSpec,_config_for_spec,base_config,scenario_overrides,MaritimeHandoverEnv,seed_all,step_reward_v5,RGMDICTPolicy


@torch.inference_mode()
def replay_many(arm,seed,items,base_policy,traces=None):
    full=hasattr(base_policy,'models')
    envs=[];policies=[];observations=[];records=[];handles=[];writers=[]
    seed_all(seed)
    for item in items:
        spec=EpisodeSpec(episode_id=item['episode_id'],env_seed=item['env_seed'],traj_seed=item['traj_seed'],
            scenario=item['scenario'],service_type=item['service_type'],traj_type=item['traj_type'],
            initial_network=item.get('initial_network'),intent=tuple(item['intent']),
            intent_schedule=tuple((k,tuple(u)) for k,u in item['intent_schedule']))
        env=MaritimeHandoverEnv(_config_for_spec(base_config(900),spec,scenario_overrides(spec.scenario)))
        obs,initial=env.reset();policy=copy.copy(base_policy);policy.reset(spec,obs,initial)
        envs.append(env);policies.append(policy);observations.append(obs)
        records.append(dict(v3_return=0.,v4_return=0.,expense=0.,budget=0.,requested_switches=0,
            completed_handovers=0,blocked_switches=0,failed_handovers=0,qos_rate=0,hard_rate=0,
            physical_outage_rate=0,max_service_failure_s=0,max_physical_outage_s=0))
    gaps=[0]*len(items);ogaps=[0]*len(items);inference=0.
    if traces:
        for path in traces:
            path.parent.mkdir(parents=True,exist_ok=True);handles.append(path.open('w',newline='',encoding='utf-8'))
    try:
        for step in range(450):
            tensors=[]
            for policy,env,obs in zip(policies,envs,observations):
                if full:
                    policy.states.append(env.get_flat_observation().copy());tensors.append(policy._inputs(env))
                else:tensors.append(policy.inputs(obs,env))
            gpu=str(base_policy.device).startswith('cuda')
            if gpu:torch.cuda.synchronize()
            started=time.perf_counter()
            if full:
                batch=[torch.cat([x[i] for x in tensors],0) for i in range(8)]
                pred=base_policy.models[0](*batch)
                assert all(bool(torch.isfinite(v).all()) for v in pred.values())
                logits=pred['actor_logits']
            else:
                batch={k:torch.cat([x[k] for x in tensors],0) for k in tensors[0]}
                logits=base_policy.model(batch)
            assert bool(torch.isfinite(logits).all())
            if gpu:torch.cuda.synchronize()
            inference+=time.perf_counter()-started
            legal=np.stack([RGMDICTPolicy._legal_mask(obs,env) for obs,env in zip(observations,envs)])
            assert legal.any(-1).all()
            actions=logits.masked_fill(~torch.as_tensor(legal,device=logits.device),-torch.inf).argmax(-1).cpu().tolist()
            for j,(policy,env,action) in enumerate(zip(policies,envs,actions)):
                if not full:policy.actions.append(action)
                intent=env.current_intent.copy()
                obs,reward,term,trunc,info=env.step(action);observations[j]=obs;policy.observe(float(reward),info)
                assert bool(term or trunc)==(step==449)
                b=info['reward_breakdown'];score=step_reward_v5(b,float(intent[4]));r=records[j]
                for key,value in [('v3_return',reward),('v4_return',score),('expense',b['expense_credits']),
                    ('budget',b['allowed_budget_credits']),('qos_rate',b['qos_satisfied']),('hard_rate',b['hard_violation']),
                    ('physical_outage_rate',b['physical_outage']),('requested_switches',info['switch_requested']),
                    ('completed_handovers',info['handover_completed']),('blocked_switches',info['switch_blocked']),
                    ('failed_handovers',info['handover_failed'])]:r[key]+=value
                gaps[j]=0 if b['qos_satisfied'] else gaps[j]+2
                ogaps[j]=ogaps[j]+2 if b['physical_outage'] else 0
                r['max_service_failure_s']=max(r['max_service_failure_s'],gaps[j])
                r['max_physical_outage_s']=max(r['max_physical_outage_s'],ogaps[j])
                if handles:
                    row={'step':step,'network':info['current_network_after'],'v3':reward,'v4':score,
                        'qos':b['qos_satisfied'],'hard':b['hard_violation'],'outage':b['physical_outage'],
                        'expense':b['expense_credits'],'budget':b['allowed_budget_credits'],
                        'switch_requested':info['switch_requested'],'handover_completed':info['handover_completed'],
                        'action':action,'intent':__import__('json').dumps(intent.tolist())}
                    if step==0:
                        writer=csv.DictWriter(handles[j],fieldnames=list(row));writer.writeheader();writers.append(writer)
                    writers[j].writerow(row)
    finally:
        for handle in handles:handle.close()
    result=[]
    for item,row in zip(items,records):
        for key in ['qos_rate','hard_rate','physical_outage_rate']:row[key]/=450
        result.append({'method':arm,'seed':seed,**item,**row,'n_steps':450,
            'batch_inference_share_s':inference/len(items),'evaluation_batch':len(items),
            'timing_scope':'shared batched forward only, not individual decision latency'})
    return result
