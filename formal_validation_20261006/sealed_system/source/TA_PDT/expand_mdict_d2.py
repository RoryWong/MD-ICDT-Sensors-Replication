"""Frozen split-before-branching D2 expansion, resumable per environment.

Validation shards are held out from fitting; they are not deployment validation,
confirmation or locked test. Existing historical assets are never overwritten.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import os
import time
import subprocess
import sys
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def worker(job):
    import torch
    torch.set_num_threads(1)
    from generate_mdict_d2 import generate
    if job.get("batch_inference", False):
        from mdict_batched_branches import install
        install()
    output = job["output"]
    manifest = generate(job["checkpoint"], output, job["split"], 1,
        job["env_seed"], duration_s=900, anchors_per_episode=job["anchors"],
        device=job["device"], scenario_offset=job["index"], independent_targets=True)
    manifest["contract_sha256"] = job["contract_sha256"]
    manifest["inference_backend"] = "batched_candidates" if job.get("batch_inference", False) else "serial_candidates"
    if job.get("batch_inference", False):
        manifest["batch_source_sha256"] = digest(Path(__file__).with_name("mdict_batched_branches.py"))
    write_json(output + ".manifest.json", manifest)
    return output


def dispatch(job):
    job_path = job["output"] + ".job.json"
    write_json(job_path, job)
    with open(job["output"] + ".log", "w", encoding="utf-8") as log:
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker-job", job_path],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    return job["output"]


def merge(shards, output):
    payload, row_keys = {}, None
    manifests = []
    for path in shards:
        with np.load(path, allow_pickle=False) as src:
            n = len(src["states"])
            keys = set(src.files) - {"schema_version", "horizons", "traj_type", "continuation_policy"}
            if any(src[k].ndim == 0 or len(src[k]) != n for k in keys):
                raise ValueError("Misaligned shard rows")
            if row_keys is None:
                row_keys = keys
                payload = {k: [] if k in keys else src[k].copy() for k in src.files}
            if keys != row_keys or set(src.files) != set(payload):
                raise ValueError("Incompatible shard schema")
            for k in src.files:
                if k in keys:
                    payload[k].append(src[k].copy())
                elif not np.array_equal(payload[k], src[k]):
                    raise ValueError("Incompatible scalar metadata")
        manifests.append(json.loads(Path(str(path) + ".manifest.json").read_text()))
    for k in row_keys:
        payload[k] = np.concatenate(payload[k])
    # Environment identity is globally unique across shards.
    payload["episode_ids"] = np.searchsorted(np.unique(payload["env_seeds"]), payload["env_seeds"])
    if not np.isfinite(payload["outcomes"]).all():
        raise ValueError("Nonfinite branch targets")
    with open(str(output) + ".tmp", "wb") as f:
        np.savez_compressed(f, **payload)
    os.replace(str(output) + ".tmp", output)
    episodes = [e for m in manifests for e in m["episode_diagnostics"]]
    actions = np.array([sum(e["action_counts"].get(str(a), 0) for e in episodes) for a in range(5)])
    report = {"n_environments": len(episodes), "n_anchors": len(payload["states"]),
        "sha256": digest(output), "fallback_behavior_actions": sum(e["fallback_behavior_actions"] for e in episodes),
        "prefix_replay_verified": all(e["prefix_replay_verified"] for e in episodes),
        "action_counts": actions.tolist(), "action_fractions": (actions / actions.sum()).tolist(),
        "scenario_counts": {s: sum(e["scenario"] == s for e in episodes) for s in sorted({e["scenario"] for e in episodes})},
        "mean_completed_handovers_per_hour": float(np.mean([e.get("completed_handovers", 0) * 4 for e in episodes])),
        "mean_hard_violation_rate": float(np.mean([e.get("hard_violations", 0) / e["steps"] for e in episodes])),
        "mean_outage_rate": float(np.mean([e.get("outages", 0) / e["steps"] for e in episodes])),
        "continuation_policy": "candidate_then_direct_mdict", "paper_claim_allowed": False,
        "episode_diagnostics": episodes}
    write_json(str(output) + ".manifest.json", report)
    return report


def run(args):
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.train_environments % 20 or args.validation_environments % 20:
        raise ValueError("Use multiples of 20 for balanced scenario x target coverage")
    if args.train_environments <= 0 or args.validation_environments <= 0 or args.anchors <= 0:
        raise ValueError("Environment and anchor counts must be positive")
    if args.train_environments > 10000:
        raise ValueError("Train seed range would overlap validation range")
    code_root = Path(__file__).resolve().parent
    code_files = [code_root / "generate_mdict_d2.py", code_root / "controlled_scenarios_v6.py",
                  code_root / "policy_mdict.py", code_root.parent / "maritime_sim_V6" / "handover_env.py"]
    contract = {"version": "rg_d2_expansion_indexed_v2", "checkpoint": str(Path(args.checkpoint).resolve()),
        "source_sha256": {str(p): digest(p) for p in code_files},
        "rng_mode": "time_network_indexed", "split_rng_streams": True,
        "checkpoint_sha256": digest(args.checkpoint), "anchors": args.anchors,
        "duration_s": 900, "device": args.device,
        "splits": {"train_aggregation": list(range(args.base_seed, args.base_seed + args.train_environments)),
                   "validation_aggregation": list(range(args.base_seed + 10000, args.base_seed + 10000 + args.validation_environments))},
        "target_selection": "predeclared_balanced", "split_before_branching": True}
    contract_path = root / "contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError("Existing run contract differs; choose a new output directory")
    write_json(contract_path, contract)
    contract_hash = digest(contract_path)
    jobs, paths = [], {}
    for split, seeds in contract["splits"].items():
        directory = root / split
        directory.mkdir(exist_ok=True)
        paths[split] = []
        for index, seed in enumerate(seeds):
            path = directory / f"env_{seed}.npz"
            paths[split].append(path)
            manifest_path = Path(str(path) + ".manifest.json")
            if path.exists() and manifest_path.exists():
                old = json.loads(manifest_path.read_text())
                if old.get("contract_sha256") == contract_hash and old["sha256"] == digest(path):
                    continue
                raise ValueError(f"Invalid existing shard {path}")
            jobs.append({"checkpoint": contract["checkpoint"], "output": str(path),
                "split": split, "env_seed": seed, "index": index,
                "anchors": args.anchors, "device": args.device, "contract_sha256": contract_hash})
            jobs[-1]["batch_inference"] = args.batch_inference
    total = sum(map(len, paths.values()))
    complete = total - len(jobs)
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(dispatch, job) for job in jobs]
        for future in as_completed(futures):
            future.result()
            complete += 1
            status = {"state": "generating", "completed_environments": complete,
                "total_environments": total, "elapsed_seconds": time.time() - started}
            write_json(root / "status.json", status)
            print(json.dumps(status), flush=True)
    reports = {split: merge(items, root / (split + ".npz")) for split, items in paths.items()}
    write_json(root / "audit.json", reports)
    write_json(root / "status.json", {"state": "complete", "completed_environments": total,
        "total_environments": total, "elapsed_seconds": time.time() - started})


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker-job":
        worker(json.loads(Path(sys.argv[2]).read_text()))
        sys.exit(0)
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--train-environments", type=int, default=100)
    p.add_argument("--validation-environments", type=int, default=20)
    p.add_argument("--base-seed", type=int, default=2400000)
    p.add_argument("--anchors", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-inference", action="store_true", help="Batch independent candidate histories through the shared model")
    run(p.parse_args())
