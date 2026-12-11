"""Fill one disjoint A ablation batch with the same frozen runner and cell format."""

import argparse
import os
import time

import torch

from run_suite import (Timeline, apply_condition, asset_hashes, build_physics, frozen_inventory,
                       policy_information, roll_out, save_cell, save_or_verify_physics, SuitePolicy, verify_cell)
from suite_common import ROOT, group_protocol, locked_scoring, read, run_dir, sha
from project_paths import RERUN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    official = run_dir("A", "baseline", False)
    manifest = read(official / "manifest.json")
    protocol = read(official / "protocol.json")
    lock = ROOT / "scoring/locked.json"
    locked_scoring(lock)
    if manifest["smoke"] or manifest["lock_sha256"] != sha(lock):
        raise ValueError("The worker requires the matching formal run")
    for relative, digest in manifest["code"].items():
        path = official / relative if relative == "protocol.json" else ROOT / relative
        if sha(path) != digest:
            raise ValueError(f"The official run uses different code: {relative}")
    if not read(official / "resolution_gate.json")["passed"] or not (official / "phase_main.json").is_file():
        raise ValueError("Resolve the main phase and its numerical gate first")
    if protocol["methods"] != group_protocol("A", False)["methods"]:
        raise ValueError("A phase definitions changed")

    width = manifest["batch_size"]
    offset = args.batch * width
    panel = manifest["panel"][offset:offset+width]
    if args.batch < 0 or not panel:
        parser.error("Batch index is outside the panel")
    assets = frozen_inventory(protocol["methods"], protocol["seeds"])
    if {f"{method}/{seed}": asset for (method, seed), asset in assets.items()} != manifest["weights"]:
        raise ValueError("Official frozen policy inventory differs")
    if asset_hashes(assets) != manifest["dependencies"]:
        raise ValueError("Official frozen runtime dependencies differ")
    labels = {tuple(item["intent"]): item["service_type"] for item in manifest["panel"]}
    condition = manifest["condition"]
    scratch = RERUN / "validation" / f"ablation_batch_{args.batch:03}"
    (scratch / "physics").mkdir(parents=True, exist_ok=True)
    timelines = []
    for item in panel:
        physics = build_physics(item, protocol)
        save_or_verify_physics(scratch / "physics" / f"episode_{item['episode_id']:03}.json.gz", physics, item, official)
        timelines.append(Timeline(physics, apply_condition(item, condition), labels, protocol, protocol["primary_mesh_s"]))
    nsteps = int(protocol["duration_s"] / protocol["decision_s"])
    for method in reversed(protocol["phases"]["ablations"]):
        for seed in protocol["seeds"]:
            name = f"{args.batch:03}_{method}_{seed}.json.gz"
            incoming, destination = scratch / name, official / "cells" / name
            if destination.exists():
                verify_cell(destination, method, seed, panel, nsteps)
                continue
            begin = time.monotonic()
            if not incoming.exists():
                policy = SuitePolicy(method, seed, manifest["device"], assets)
                with policy_information(method):
                    records = roll_out(policy, panel, timelines, protocol, protocol["duration_s"])
                save_cell(incoming, {"method": method, "seed": seed, "records": records})
            verify_cell(incoming, method, seed, panel, nsteps)
            try:
                # On Windows, rename publishes the whole cell and fails when the destination already exists.
                os.rename(incoming, destination)
            except FileExistsError:
                verify_cell(destination, method, seed, panel, nsteps)
            print(f"{name}: {len(panel)} episodes, {time.monotonic()-begin:.1f} s, sha256={sha(destination)}", flush=True)


if __name__ == "__main__":
    main()
