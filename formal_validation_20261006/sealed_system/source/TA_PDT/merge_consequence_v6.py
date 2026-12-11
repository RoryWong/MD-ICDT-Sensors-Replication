"""Merge disjoint ICAM v6 environment shards without changing samples."""
from __future__ import annotations
import argparse, hashlib, json, os
import numpy as np
from consequence_schema import SCHEMA_VERSION


SCALARS = {"schema_version", "horizons", "traj_type", "continuation_policy"}


def merge(inputs, output):
    shards = [np.load(path, allow_pickle=False) for path in inputs]
    if any(str(shard["schema_version"]) != SCHEMA_VERSION for shard in shards):
        raise ValueError("Only homogeneous ICAM v6 shards can be merged")
    seed_sets = [set(shard["env_seeds"].astype(int).tolist()) for shard in shards]
    for i in range(len(seed_sets)):
        for j in range(i):
            if seed_sets[i] & seed_sets[j]:
                raise ValueError("Environment seed overlap between shards")
    keys = set(shards[0].files)
    if any(set(shard.files) != keys for shard in shards):
        raise ValueError("Shard keys differ")
    payload = {}
    for key in keys:
        if key in SCALARS:
            first = shards[0][key]
            if any(not np.array_equal(first, shard[key]) for shard in shards[1:]):
                raise ValueError(f"Shard scalar differs: {key}")
            payload[key] = first
        else:
            payload[key] = np.concatenate([shard[key] for shard in shards], axis=0)
    # Episode ids are storage identifiers; environment seeds remain the
    # independent statistical unit.  Make ids globally unique after merging.
    payload["episode_ids"] = np.arange(len(payload["episode_ids"]), dtype=np.int64)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    np.savez_compressed(output, **payload)
    with open(output, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    manifest = {
        "schema_version": SCHEMA_VERSION, "inputs": [os.path.abspath(path) for path in inputs],
        "n_anchors": int(len(payload["states"])),
        "n_environments": int(len(np.unique(payload["env_seeds"]))),
        "env_seed_min": int(payload["env_seeds"].min()),
        "env_seed_max": int(payload["env_seeds"].max()), "sha256": digest,
    }
    with open(output + ".manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True); args = parser.parse_args()
    print(json.dumps(merge(args.inputs, args.output), indent=2))
