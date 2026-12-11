"""Prepare environment-isolated v5 splits and an observable Oracle audit."""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

from consequence_schema import SCHEMA_VERSION


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_subset(source, output, selected_envs, split):
    raw = np.load(source, allow_pickle=False)
    mask = np.isin(raw["env_seeds"], np.asarray(selected_envs, dtype=np.int64))
    anchor_keys = {key for key in raw.files if key not in {"schema_version", "horizons"}}
    payload = {key: raw[key][mask] if key in anchor_keys else raw[key] for key in raw.files}
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    np.savez_compressed(output, **payload)
    manifest = {
        "schema_version": str(raw["schema_version"]), "split": split,
        "source": os.path.abspath(source), "source_sha256": sha256(source),
        "n_environments": int(len(np.unique(payload["env_seeds"]))),
        "n_anchors": int(mask.sum()),
        "env_seeds": np.unique(payload["env_seeds"]).astype(int).tolist(),
        "sha256": sha256(output),
    }
    with open(output + ".manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def oracle_audit(path):
    raw = np.load(path, allow_pickle=False)
    outcome = raw["outcomes"][:, :, -1]
    fallback = raw["fallback_actions"].astype(np.int64)
    index = np.arange(len(fallback))
    delta_return = outcome[:, :, 0] - outcome[index, fallback, None, 0]
    delta_qos = outcome[:, :, 1] - outcome[index, fallback, None, 1]
    delta_hard = outcome[:, :, 2] - outcome[index, fallback, None, 2]
    safe = ((delta_return > 0.02) & (delta_qos >= 0) & (delta_hard <= 0)
            & raw["legal_masks"].astype(bool))
    best_delta = np.where(safe, delta_return, -np.inf).max(1)
    has_safe = np.isfinite(best_delta)
    per_env = []
    for env in np.unique(raw["env_seeds"]):
        mask = raw["env_seeds"] == env
        values = has_safe[mask]
        per_env.append({"env_seed": int(env), "n_anchors": int(mask.sum()),
                        "safe_anchor_rate": float(values.mean()),
                        "mean_best_safe_delta_return": float(best_delta[mask & has_safe].mean())
                        if np.any(mask & has_safe) else 0.0})
    return {
        "n_anchors": int(len(fallback)), "safe_anchor_count": int(has_safe.sum()),
        "safe_anchor_rate": float(has_safe.mean()),
        "mean_best_safe_delta_return": float(best_delta[has_safe].mean()) if has_safe.any() else 0.0,
        "per_environment": per_env,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True); parser.add_argument("--output-dir", required=True)
    parser.add_argument("--val-count", type=int, default=20); parser.add_argument("--seed", type=int, default=20260813)
    args = parser.parse_args()
    raw = np.load(args.source, allow_pickle=False)
    if str(raw["schema_version"]) != SCHEMA_VERSION:
        raise ValueError("Unexpected source schema")
    envs = np.unique(raw["env_seeds"]); rng = np.random.RandomState(args.seed)
    shuffled = envs.copy(); rng.shuffle(shuffled)
    val_envs = np.sort(shuffled[:args.val_count]); train_envs = np.sort(shuffled[args.val_count:])
    train_path = os.path.join(args.output_dir, "train80.npz")
    val_path = os.path.join(args.output_dir, "validation20.npz")
    result = {
        "train": write_subset(args.source, train_path, train_envs, "train"),
        "validation": write_subset(args.source, val_path, val_envs, "validation"),
        "train_oracle_audit": oracle_audit(train_path),
        "validation_oracle_audit": oracle_audit(val_path),
    }
    with open(os.path.join(args.output_dir, "split_and_oracle_audit.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps({key: value if "audit" not in key else {
        k: v for k, v in value.items() if k != "per_environment"} for key, value in result.items()}, indent=2))


if __name__ == "__main__": main()
