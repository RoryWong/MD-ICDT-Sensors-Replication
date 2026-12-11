"""Use existing causal dataset views and train-only normalizers verbatim."""
import common as c
import numpy as np
import torch
from mdict_dataset import MDICTActorDataset, MDICTConsequenceDataset, MDICTNormalization, load_arrays
from train_mdict_actor import _non_oracle_episodes

INPUTS = ['states','past_actions','past_rewards','attention_mask','intent','desired_return','candidate_features']


def materialize(dataset, indices, keys):
    rows = [dataset[int(i)] for i in indices]
    return {k: torch.stack([row[k] for row in rows]) for k in keys}


def actor_data(meta, seed, split):
    cache = c.EXP/'cache'/f'actor_{split}_s{seed}.pt'
    if cache.exists(): return c.load_torch(cache)
    stats = MDICTNormalization.from_json(meta['normalization'])
    episodes = _non_oracle_episodes(str(c.REF/'common/data'/split))
    data = MDICTActorDataset(episodes, stats, 60, return_scale=meta['actor_return_scale'])
    maximum = 12000 if split=='train' else 3000
    offset = 1 if split=='train' else 2
    indices = np.sort(np.random.RandomState(seed+offset).choice(len(data),min(len(data),maximum),replace=False))
    result=materialize(data, indices, INPUTS+['legal_mask','target_action','target_legal','target_is_switch','sample_weight'])
    cache.parent.mkdir(exist_ok=True); torch.save(result, cache)
    return result


def branch_data(meta, seed, split):
    stats = MDICTNormalization.from_json(meta['normalization'])
    arrays = load_arrays(str(c.asset_paths(seed)[split]))
    data = MDICTConsequenceDataset(arrays, stats)
    result=materialize(data, range(len(data)), INPUTS+['legal_mask'])
    # This is exactly the parent D2 utility, including per-horizon train normalization.
    returns=(arrays['outcomes'][...,0]-stats.outcome_mean[None,None,:,0])/stats.outcome_std[None,None,:,0]
    utility=(returns*np.asarray([.4,.3,.2,.1])).sum(-1)
    legal=arrays['legal_masks'].astype(bool)
    labels=np.where(legal,utility,-np.inf).argmax(-1)
    current=arrays['states'][:,-1,45:50].argmax(-1)
    result['target_action']=torch.tensor(labels,dtype=torch.long)
    result['sample_weight']=torch.tensor(1.+1.5*(labels!=current),dtype=torch.float32)
    result['target_legal']=torch.tensor(legal.sum(-1)>1)
    return result


def on_device(data, device): return {k:v.to(device) for k,v in data.items()}


def batch(data, ids): return {k:v[ids] for k,v in data.items()}
