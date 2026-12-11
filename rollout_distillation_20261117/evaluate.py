"""One new baseline and frozen parent, 5 seeds x 100 new environments."""
import argparse
import time
import common as c
import torch
from model import SimplePolicy
from rollout import replay, full_policy
from batched_rollout import replay_many


def run(device, only_seed=None):
    c.verify(); torch.set_num_threads(1)
    items=c.read(c.EXP/'confirmation_environments.json')['environments']
    inventory={}
    seeds=c.SEEDS if only_seed is None else [only_seed]
    for seed in seeds:
        d=c.EXP/'models'/f'seed_{seed}'
        assert c.read(d/'selection.json')['selected_sha256']==c.sha(d/'selected.pt')
        inventory[f'simple_{seed}']=c.sha(d/'selected.pt')
        inventory[f'full_{seed}']=c.sha(c.asset_paths(seed)['full'])
    identity={'weights':inventory,'freeze':c.sha(c.EXP/'freeze.json'),'device':device}
    marker=c.EXP/(f'evaluation_manifest_s{only_seed}.json' if only_seed is not None else 'evaluation_manifest.json')
    if marker.exists(): assert c.read(marker)==identity
    else: c.write(marker,identity)
    out=c.EXP/'confirmation_results';done=0;start=time.perf_counter()
    for seed in seeds:
        policies={'RG-MD-ICDT':full_policy(seed,device),c.ARM:SimplePolicy(c.EXP/'models'/f'seed_{seed}/selected.pt',device)}
        for arm,policy in policies.items():
            for offset in range(0,len(items),20):
                group=items[offset:offset+20];pending=[]
                for item in group:
                    dest=out/'cells'/arm/f'seed{seed}_ep{item["episode_id"]}.json'
                    if dest.exists():
                        row=c.read(dest)
                        assert row['seed']==seed and row['method']==arm and row['env_seed']==item['env_seed'] and row['n_steps']==450
                    else:pending.append((item,dest))
                if pending:
                    traces=[out/'traces'/arm/f'seed{seed}_ep{i["episode_id"]}.csv' for i,p in pending]
                    rows=replay_many(arm,seed,[i for i,p in pending],policy,traces)
                    for row,(item,dest) in zip(rows,pending):c.write(dest,row)
                done+=len(group)
                c.write(c.EXP/'progress.json',{'phase':'confirmation','done':done,'total':200*len(seeds),
                    'seed':seed,'arm':arm,'elapsed_s':time.perf_counter()-start})
                print({'done':done,'seed':seed,'total':200*len(seeds),'elapsed_s':round(time.perf_counter()-start,1)},flush=True)
        del policies
        if device.startswith('cuda'): torch.cuda.empty_cache()
    assert done==200*len(seeds)
    target=c.EXP/(f'evaluation_complete_s{only_seed}.json' if only_seed is not None else 'evaluation_complete.json')
    c.write(target,{'complete':True,'cells':done,'elapsed_s':time.perf_counter()-start})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');p.add_argument('--seed',type=int,choices=c.SEEDS)
    a=p.parse_args();run(a.device,a.seed)
