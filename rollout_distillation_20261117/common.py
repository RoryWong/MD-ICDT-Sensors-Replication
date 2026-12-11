"""Independent experiment context; all parent assets are read-only inputs."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
sys.dont_write_bytecode = True
EXP = Path(__file__).resolve().parent
ROOT = EXP.parent
PARENT = ROOT / 'formal_validation_20261006'
REF = PARENT / 'sealed_system/runs/reference_v38'
FULL = PARENT / 'sealed_system/runs/formal_full_20261006'
SEEDS = [0, 7, 42, 101, 202]
ARM = 'Simple-GRU-Rollout'
sys.path[:0] = [str(ROOT), str(ROOT/'source/TA_PDT'), str(ROOT/'source/maritime_sim_V6'), str(PARENT)]

# This is a new, explicitly recorded experiment, not the parent's sealed launcher.
# Parent physical modules only need this visible-information/scenario context.
context = SimpleNamespace(ACTIVE=SimpleNamespace(information_condition='full',
    scenario_variant={'budget_scale': 1.0, 'gap_scale': 1.0},
    signature={'protocol_id': 'rollout_distillation_20261117'}, protocol={}),
    require_active=lambda: None)
sys.modules['runtime'] = context


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    def native(value):
        if hasattr(value, 'item'):
            return value.item()
        raise TypeError(f'Unsupported JSON value: {type(value)}')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=native, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for part in iter(lambda: handle.read(1024*1024), b''):
            digest.update(part)
    return digest.hexdigest()


def asset_paths(seed):
    run = REF if seed in [0, 7, 42] else FULL
    return {'warm': run/f'actor_s{seed}/best_actor.pt',
            'full': run/f'd2C_s{seed}_e20/best_d2_selected.pt',
            'train': run/f'd2_train_s{seed}.npz', 'val': run/f'd2_val_s{seed}.npz'}


def verify():
    frozen = read(EXP/'freeze.json')
    for rel, expected in frozen['files'].items():
        assert sha(ROOT/rel) == expected, f'Frozen input changed: {rel}'
    return read(EXP/'protocol.json')


def load_torch(path, device='cpu'):
    import torch
    return torch.load(path, map_location=device, weights_only=False)
