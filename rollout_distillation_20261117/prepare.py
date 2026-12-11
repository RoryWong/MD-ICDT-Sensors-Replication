"""Freeze design, exact input hashes and unseen environment families before training."""
from pathlib import Path
import common as c
import numpy as np
import torch


def main():
    if (c.EXP/'freeze.json').exists():
        c.verify(); print('Existing frozen experiment verified.'); return
    protocol = {'id': 'rollout_distillation_20261117_v1', 'seeds': c.SEEDS,
        'purpose': 'simplification package comparison, not isolated Transformer or soft-label effect',
        'architecture': 'one GRU128 on 60x59 states, past requested actions and realized rewards; action MLP; deterministic candidate features; current intent and recursive return',
        'teacher': 'existing per-seed D2 simulator branches; frozen MD continuation; no new training branches',
        'target': 'argmax legal weighted train-normalized v3 returns; weights .4/.3/.2/.1; first maximum on ties',
        'warm_epochs': 30, 'joint_epochs': 20, 'batch': 512, 'd2_batch': 256,
        'warm_lr': 0.0003, 'joint_lr': 0.0003, 'weight_decay': 0.0001,
        'd2_weight': .15, 'max_actor_train': 12000, 'max_actor_val': 3000,
        'actor_loss': 'same scenario, class .7/.9/1.5/1.3/.9 and switching 1.25 weights as parent D2 BC; no critic guidance',
        'd2_anchor_weight': '1 + 1.5*(preferred != current); only multiple-legal anchors',
        'selection': '20 joint checkpoints, original 20 validation environments, mean v3 pure return; earlier epoch on ties',
        'selection_difference': 'parent frozen full selected with gated-v3; new simple has no consequence gate, selected pure-v3; not isolated architecture ablation',
        'learning_rate_reason': 'fresh small network fixed standard AdamW rate, not inherited fine-tuning rate 3e-5; no test tuning',
        'budget': 'same D2 information and shared logs available; bootstrap consequence supervision and parent critic pretraining absent; explicitly not equal total compute',
        'confirmation': {'environments': 100, 'strata': 20, 'per_stratum': 5,
            'env_seed_base': 117100000, 'traj_seed_base': 117200000, 'steps': 450},
        'primary': 'full minus simple v4 score, 95% crossed stratified bootstrap, 20000 samples',
        'secondary': ['v3_return','qos_rate','hard_rate','physical_outage_rate','expense','requested_switches','completed_handovers','max_service_failure_s'],
        'statistics': 'same environments paired; model seed axes independently resampled because fresh architecture/init; paired-index bootstrap as sensitivity only',
        'failure': 'stop and report all failures; no seed removal; do not tune on confirmation',
        'scope': 'new local experiment runtime, parent assets read only; not a new sealed parent run'}
    assets = {}
    train_envs, val_envs = set(), set()
    inventory = []
    for seed in c.SEEDS:
        paths = c.asset_paths(seed)
        warm = c.load_torch(paths['warm'])
        assert warm['seed'] == seed or warm.get('actor_seed') == seed
        for split in ['train', 'val']:
            with np.load(paths[split], allow_pickle=False) as a:
                assert a['states'].shape == (800 if split=='train' else 160, 60, 59)
                assert a['outcomes'].shape[1:] == (5, 4, 10)
                assert np.isfinite(a['outcomes']).all() and (a['legal_masks'].sum(-1)>0).all()
                ids=set(map(int, a['env_seeds']))
                (train_envs if split=='train' else val_envs).update(ids)
                inventory.append({'seed': seed, 'split': split, 'anchors': len(a['states']),
                    'environment_count': len(ids), 'branch_steps': int(a['candidate_steps'].sum())})
        for p in paths.values(): assets[str(p.relative_to(c.ROOT))] = c.sha(p)
    assert not train_envs & val_envs
    # New random environment families preserve every original task stratum.
    templates = c.read(c.PARENT/'stage100_environment_manifest.json')['environments']
    groups = {}
    for item in templates: groups.setdefault(item['stratum'], item)
    items=[]
    for stratum, source in groups.items():
        for replica in range(5):
            i=len(items); item=dict(source)
            item.update(episode_id=i, env_seed=117100000+i, traj_seed=117200000+i, replica=replica)
            items.append(item)
    used=train_envs|val_envs
    for p in [c.PARENT/'independent_environment_manifest.json', c.ROOT/'supervision_ablation_20261012/confirmation_environments.json']:
        used.update(i['env_seed'] for i in c.read(p)['environments'])
    for v in c.read(c.ROOT/'frozen_artifacts/episode_splits.json').values():
        used.update(i['env_seed'] for i in v)
    assert len(items)==100 and not used & {i['env_seed'] for i in items}
    c.write(c.EXP/'protocol.json', protocol)
    c.write(c.EXP/'confirmation_environments.json', {'role':'unseen_before_this_protocol_freeze','environments':items})
    c.write(c.EXP/'data_inventory.json', inventory)
    # Hash all source dependencies, logs and validation manifests as well.
    for p in (c.ROOT/'source').rglob('*.py'): assets[str(p.relative_to(c.ROOT))]=c.sha(p)
    for split in ['train','val']:
        for p in (c.REF/'common/data'/split).glob('*'):
            if p.is_file(): assets[str(p.relative_to(c.ROOT))]=c.sha(p)
    for p in [c.ROOT/'scoring_rule_v5.py',c.ROOT/'frozen_artifacts/episode_splits.json',
              c.PARENT/'evaluate_independent.py', c.PARENT/'summarize_independent.py']:
        assets[str(p.relative_to(c.ROOT))]=c.sha(p)
    for p in c.EXP.glob('*'):
        if p.suffix in ['.py','.json','.md'] and p.name!='freeze.json':
            assets[str(p.relative_to(c.ROOT))]=c.sha(p)
    c.write(c.EXP/'freeze.json', {'files':assets, 'parent_assets_unchanged': True})
    print('Frozen five seeds, same D2 inputs, 100 new environments, and all code.')


if __name__=='__main__': main()
