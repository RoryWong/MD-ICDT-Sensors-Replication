"""Fixed BC warm start and hard-rollout distillation; all checkpoints retained."""
import argparse
import time
from copy import deepcopy
import common as c
import numpy as np
import torch
from torch.nn import functional as F
from model import SimpleActor
from data import actor_data, branch_data, on_device, batch


def loss(model, b, behavior):
    valid=b['target_legal']
    logits=model(b).masked_fill(~b['legal_mask'], -1e4)
    if not bool(valid.any()): return logits.sum()*0
    weights=b['sample_weight'][valid]
    if behavior:
        weights=weights*torch.where(b['target_is_switch'][valid],1.25,1.)
        classes=torch.tensor([.7,.9,1.5,1.3,.9],device=logits.device)
    else: classes=None
    ce=F.cross_entropy(logits[valid],b['target_action'][valid],weight=classes,reduction='none')
    return (ce*weights).sum()/weights.sum()


@torch.inference_mode()
def validation_loss(model,data,behavior):
    values=[]
    for i in range(0,len(data['states']),512):
        b={k:v[i:i+512] for k,v in data.items()}
        values.append(float(loss(model,b,behavior)))
    return float(np.mean(values))


def run(seed,device):
    protocol=c.verify(); torch.set_num_threads(1)
    torch.manual_seed(seed); np.random.seed(seed)
    if device.startswith('cuda'): torch.cuda.manual_seed_all(seed)
    output=c.EXP/'models'/f'seed_{seed}'; output.mkdir(parents=True,exist_ok=True)
    if (output/'training_complete.json').exists():
        marker=c.read(output/'training_complete.json')
        assert all(c.sha(output/k)==v for k,v in marker['outputs'].items())
        print(f'seed {seed}: verified completed training',flush=True); return
    start=time.perf_counter(); meta=c.load_torch(c.asset_paths(seed)['warm'])
    atr,ava=[on_device(actor_data(meta,seed,s),device) for s in ['train','val']]
    dtr,dva=[on_device(branch_data(meta,seed,s),device) for s in ['train','val']]
    model=SimpleActor().to(device)
    payload={'architecture':'flat_gru128_rollout_v1','seed':seed,
        'normalization':meta['normalization'],'actor_return_scale':meta['actor_return_scale'],
        'validation_target_return':meta['validation_target_returns']['__global__'],
        'protocol_hash':c.sha(c.EXP/'protocol.json'),'information_condition':'full',
        'parent_assets':{k:c.sha(v) for k,v in c.asset_paths(seed).items()},
        'parameters':sum(p.numel() for p in model.parameters())}
    history=[]; updates=0; bestval=float('inf'); bestwarm=None
    for stage,epochs,lr in [('warm',protocol['warm_epochs'],protocol['warm_lr']),
                            ('joint',protocol['joint_epochs'],protocol['joint_lr'])]:
        if stage=='joint': model.load_state_dict(bestwarm)
        optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=protocol['weight_decay'])
        for epoch in range(1,epochs+1):
            model.train(); perm=torch.randperm(len(atr['states']),device=device); rows=[]
            dperm=torch.randperm(len(dtr['states']),device=device); dpos=0
            for offset in range(0,len(perm),512):
                ab=batch(atr,perm[offset:offset+512]); optimizer.zero_grad(set_to_none=True)
                aloss=loss(model,ab,True); total=aloss
                if stage=='joint':
                    if dpos>=len(dperm): dperm=torch.randperm(len(dperm),device=device);dpos=0
                    db=batch(dtr,dperm[dpos:dpos+256]);dpos+=256
                    dl=loss(model,db,False); total=total+.15*dl
                else: dl=aloss.detach()*0
                assert bool(torch.isfinite(total));total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step(); updates+=1;rows.append([float(aloss.detach()),float(dl.detach())])
            model.eval(); av=validation_loss(model,ava,True); dv=validation_loss(model,dva,False)
            row={'stage':stage,'epoch':epoch,'train_bc':float(np.mean(rows,axis=0)[0]),
                 'train_d2':float(np.mean(rows,axis=0)[1]),'val_bc':av,'val_d2':dv,'updates':updates}
            history.append(row); c.write(output/'history.json',history)
            current={**payload,'model':deepcopy(model.state_dict()),'stage':stage,'epoch':epoch,'updates':updates}
            if stage=='warm' and av<bestval:
                bestval=av;bestwarm=deepcopy(model.state_dict());torch.save(current,output/'warm_best.pt')
            if stage=='joint': torch.save(current,output/f'epoch_{epoch:02}.pt')
            print({'seed':seed,**row,'elapsed_s':round(time.perf_counter()-start,1)},flush=True)
    paths=['history.json','warm_best.pt']+[f'epoch_{i:02}.pt' for i in range(1,21)]
    c.write(output/'training_complete.json',{'complete':True,'seed':seed,'elapsed_s':time.perf_counter()-start,
        'parameters':payload['parameters'],'updates':updates,'outputs':{k:c.sha(output/k) for k in paths}})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--device',default='cuda')
    a=p.parse_args();run(a.seed,a.device)
