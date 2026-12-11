"""Warm, synchronized batch-one model forward timing on validation histories."""
import argparse
import time
import common as c
import numpy as np
import torch
from model import SimplePolicy
from data import branch_data
from model_mdict import model_from_checkpoint


def measure(call,device):
    for _ in range(30):call()
    values=[]
    for _ in range(300):
        if device.startswith('cuda'):torch.cuda.synchronize()
        start=time.perf_counter();call()
        if device.startswith('cuda'):torch.cuda.synchronize()
        values.append((time.perf_counter()-start)*1000)
    return {'median_ms':float(np.median(values)),'p95_ms':float(np.quantile(values,.95)),
            'samples':300,'warmups':30,'batch':1}


@torch.inference_mode()
def main(device):
    c.verify();torch.set_num_threads(1)
    meta=c.load_torch(c.asset_paths(0)['warm']); data=branch_data(meta,0,'val')
    fullmeta=c.load_torch(c.asset_paths(0)['full'],device)
    full,_=model_from_checkpoint(fullmeta,device);full.eval()
    simple=SimplePolicy(c.EXP/'models/seed_0/selected.pt',device)
    # Raw parent dataset also supplies deterministic candidate histories.
    from mdict_dataset import MDICTConsequenceDataset,MDICTNormalization,load_arrays
    ds=MDICTConsequenceDataset(load_arrays(str(c.asset_paths(0)['val'])),MDICTNormalization.from_json(meta['normalization']))
    indices=[0,40,80,120];results=[]
    for i in indices:
        b={k:v[None].to(device) for k,v in ds[i].items()}
        calls={'RG-MD-ICDT':lambda:full(b['states'],b['past_actions'],b['past_rewards'],b['attention_mask'],
            b['intent'],b['candidate_features'],b['candidate_history'],b['desired_return']),
            c.ARM:lambda:simple.model(b)}
        for arm,call in calls.items():results.append({'arm':arm,'validation_anchor':i,**measure(call,device)})
    payload={'device':device,'gpu':torch.cuda.get_device_name(0) if device.startswith('cuda') else None,
        'torch':torch.__version__,'numpy':np.__version__,'python':__import__('sys').version,
        'parameters':{'RG-MD-ICDT':sum(p.numel() for p in full.parameters()),c.ARM:sum(p.numel() for p in simple.model.parameters())},
        'measurements':results,'scope':'model forward only; full includes consequence head; excludes preprocessing, environment and disk; seed0 weights, four validation histories'}
    c.write(c.EXP/'benchmark.json',payload);print(payload)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda');main(p.parse_args().device)
