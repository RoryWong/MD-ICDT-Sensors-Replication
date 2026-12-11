"""Regression gate: batching must preserve both policies' closed-loop metrics."""
import time
import common as c
import torch
from model import SimplePolicy
from rollout import full_policy, replay
from batched_rollout import replay_many


def main():
    torch.set_num_threads(1)
    templates=c.read(c.PARENT/'stage100_environment_manifest.json')['environments']
    items=[templates[i] for i in [0,10,50]]
    metrics=['v3_return','v4_return','expense','requested_switches','completed_handovers',
             'qos_rate','physical_outage_rate','max_service_failure_s']
    checks={};start=time.perf_counter()
    for arm,p in [('RG-MD-ICDT',full_policy(0,'cuda')),
                  (c.ARM,SimplePolicy(c.EXP/'models/seed_0/epoch_20.pt','cuda'))]:
        rows=replay_many(arm,0,items,p)
        for item,row in zip(items,rows):
            old=(c.read(c.PARENT/f'independent_results/cells/RG-MD-ICDT/seed0_ep{item["episode_id"]}.json')
                 if arm=='RG-MD-ICDT' else replay(arm,0,item,p))
            for key in metrics:assert abs(row[key]-old[key])<1e-8,(arm,item['episode_id'],key)
        checks[arm]=True
    c.write(c.EXP/'batch_acceptance.json',{'passed':True,'methods':checks,
        'environments':[i['env_seed'] for i in items],'steps_per_method':1350,
        'elapsed_s':time.perf_counter()-start,'tolerance':1e-8})
    print(checks)


if __name__=='__main__':main()
