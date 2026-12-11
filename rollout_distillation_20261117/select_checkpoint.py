"""Select on original validation only; no confirmation reads."""
import argparse
import shutil
import time
import common as c
import numpy as np
import torch
from model import SimplePolicy
from rollout import replay, validation_items
from batched_rollout import replay_many


def run(seed,device):
    c.verify(); torch.set_num_threads(1)
    output=c.EXP/'models'/f'seed_{seed}'
    assert c.read(output/'training_complete.json')['complete']
    report=output/'selection.json'
    if report.exists():
        r=c.read(report); assert c.sha(output/'selected.pt')==r['selected_sha256'];return
    start=time.perf_counter(); scores=[]
    for epoch in range(1,21):
        path=output/f'epoch_{epoch:02}.pt'; digest=c.sha(path)
        policy=SimplePolicy(path,device); rows=[]
        pending=[]
        for item in validation_items():
            dest=output/'validation_batched'/f'epoch{epoch:02}_env{item["env_seed"]}.json'
            if dest.exists():
                saved=c.read(dest); assert saved['checkpoint']==digest
                row=saved['result']
                rows.append(row)
            else:pending.append((item,dest))
        if pending:
            new=replay_many(c.ARM,seed,[i for i,p in pending],policy)
            for row,(item,dest) in zip(new,pending):
                c.write(dest,{'checkpoint':digest,'result':row});rows.append(row)
        score=float(np.mean([r['v3_return'] for r in rows]))
        scores.append({'epoch':epoch,'mean_v3':score})
        c.write(c.EXP/'progress.json',{'phase':'validation_selection','seed':seed,
            'checkpoint':epoch,'checkpoints':20,'mean_v3':score,'elapsed_s':time.perf_counter()-start})
        print({'seed':seed,**scores[-1],'elapsed_s':round(time.perf_counter()-start,1)},flush=True)
    best=max(scores,key=lambda row:row['mean_v3'])['epoch']
    shutil.copyfile(output/f'epoch_{best:02}.pt',output/'selected.pt')
    c.write(report,{'seed':seed,'selected_epoch':best,'scores':scores,
        'selected_sha256':c.sha(output/'selected.pt'),'elapsed_s':time.perf_counter()-start,
        'rule':'highest mean v3 pure on original 20 validation; earliest tie'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--device',default='cuda')
    a=p.parse_args();run(a.seed,a.device)
