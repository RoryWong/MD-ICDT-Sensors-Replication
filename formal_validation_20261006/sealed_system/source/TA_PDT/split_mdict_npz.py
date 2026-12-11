"""Split consequence NPZ by independent environment seed."""
from __future__ import annotations

import argparse
import json
import numpy as np


def save_split(source, path, selected):
    payload = {}
    n = len(source["states"])
    for key in source.files:
        value = source[key]
        payload[key] = value[selected] if value.ndim and len(value) == n else value
    np.savez_compressed(path, **payload)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--train-output", required=True)
    parser.add_argument("--val-output", required=True)
    parser.add_argument("--val-environments", type=int, default=2)
    args = parser.parse_args()
    source = np.load(args.input, allow_pickle=False)
    unique = np.unique(source["env_seeds"])
    if not 0 < args.val_environments < len(unique):
        raise ValueError("val-environments must leave nonempty train and val sets")
    val_envs = unique[-args.val_environments:]
    val = np.isin(source["env_seeds"], val_envs)
    save_split(source, args.train_output, ~val)
    save_split(source, args.val_output, val)
    print(json.dumps({
        "train_environments": unique[:-args.val_environments].astype(int).tolist(),
        "val_environments": val_envs.astype(int).tolist(),
        "train_anchors": int((~val).sum()), "val_anchors": int(val.sum()),
    }, indent=2))


if __name__ == "__main__": main()
