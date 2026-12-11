import argparse, json
from pathlib import Path
import torch
p=argparse.ArgumentParser()
p.add_argument('--checkpoint', action='append', required=True,
               help='RG actor checkpoint path (repeat once per model seed, aligned with --seed)')
p.add_argument('--seed', type=int, action='append', required=True,
               help='model seed (repeat once per checkpoint)')
p.add_argument('--output', required=True)
a=p.parse_args()
if len(a.checkpoint) != len(a.seed):
    raise ValueError('--checkpoint and --seed must be repeated the same number of times')
mapping = {}
for cp, sd in zip(a.checkpoint, a.seed):
    path=Path(cp).resolve()
    c=torch.load(path,map_location='cpu',weights_only=False)
    if c.get('seed') != sd:
        raise ValueError(f'Checkpoint seed mismatch: {path} declares {c.get("seed")!r}, expected {sd}')
    mapping[str(sd)]=str(path)
if len(mapping) != len(a.seed):
    raise ValueError('Duplicate model seed in checkpoint map')
if len({p for p in mapping.values()}) != len(mapping):
    raise ValueError('A single RG checkpoint cannot masquerade as multiple model seeds')
Path(a.output).write_text(json.dumps(mapping,indent=2),encoding='utf-8')
