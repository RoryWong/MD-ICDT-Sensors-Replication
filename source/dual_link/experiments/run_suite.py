"""Generate resumable closed-loop and fixed-trajectory experiment results."""

import argparse
from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from suite_common import ARCHIVE, BASE_PROTOCOL, PROJECT, ROOT, SUITES, group_protocol, locked_scoring, read, run_dir, sha

sys.path.insert(0, str(ROOT / "simulator"))
from engine import Accounting, Timeline
from physics import FORMAL, build_physics, environment_panel
from policies import GRU, LIGHTWEIGHT, SuitePolicy, frozen_inventory, policy_information
from run import read_keys, roll_out, save_physics, timing_gate, write


# Keep the manuscript's original evaluation dependencies pinned while allowing
# the two later, training-only D2 changes in the current source tree.
TRAINING_ONLY_UPDATES = {
    "TA_PDT/test_d2_acceptance.py": "312fbaa71f4ead8afff69baa0acf6efe3d5dc6b057a3bfcb90b81a3826835670",
    "TA_PDT/train_mdict_preference.py": "5659bb0591a0143cdad064fca6af39aa3d60a19a9337614ca605a3d5a20a70d3",
}


def historical_seeds():
    files = [FORMAL / "independent_environment_manifest.json",
             FORMAL / "stage100_environment_manifest.json",
             PROJECT / "frozen_artifacts/episode_splits.json",
             PROJECT / "supervision_ablation_20261012/confirmation_environments.json",
             LIGHTWEIGHT / "confirmation_environments.json",
             ARCHIVE / "results/manifest.json"]
    files.extend((FORMAL / "sealed_system/source/TA_PDT/configs").glob("*manifest.json"))
    return {seed for path in files for seed in read_keys(read(path))}


def validate_panels():
    used = historical_seeds()
    for group in read(SUITES)["groups"]:
        for smoke in (False, True):
            protocol = group_protocol(group, smoke)
            panel = environment_panel(protocol)
            seeds = {row[key] for row in panel for key in ("env_seed", "traj_seed")}
            if len(seeds) != 2 * len(panel) or seeds & used:
                raise ValueError(f"Repeated environment or trajectory seed in {group}")
            rates = protocol["pulse_rates_per_link_minute"]
            if any(sum(row["pulse_rate"] == rate for row in panel) != len(panel) / len(rates) for rate in rates):
                raise ValueError(f"Unbalanced perturbation allocation: {group}")
            strata = {row["stratum"] for row in panel}
            replicas = protocol.get("replicas_per_stratum", 5)
            if len(strata) != 20 or any(sum(row["stratum"] == stratum for row in panel) != replicas for stratum in strata):
                raise ValueError(f"Unbalanced task strata: {group}")
            used.update(seeds)


def apply_condition(item, condition):
    if "delay_scale" in condition:
        return {**item, "delay_scale": condition["delay_scale"]}
    if "budget_scale" not in condition:
        return item
    def adjust(values):
        current = list(values)
        current[9] *= condition["budget_scale"]
        if not 0 <= current[9] <= 1:
            raise ValueError("Sensitivity budget is outside the frozen intent range")
        return current
    return {**item, "intent": adjust(item["intent"]),
            "intent_schedule": [[step, adjust(values)] for step, values in item["intent_schedule"]]}


def make_panel(protocol, smoke):
    panel = environment_panel(protocol)
    if not smoke:
        return panel, panel
    duration = read(SUITES)["smoke_duration_s"]
    protocol.update(duration_s=duration, environments=2)
    selected = [next(row for row in panel if row["scenario"] == scenario
                     and row["business_schedule"] == schedule and row["pulse_rate"] == rate)
                for scenario, schedule, rate in (("open_sea_variable", "fixed", 1),
                                                 ("heavy_weather_partial_obs", "dynamic", 3))]
    decisions = int(duration / protocol["decision_s"])
    return [{**row, "intent_schedule": [[i * decisions // len(row["intent_schedule"]), intent]
                                        for i, (_, intent) in enumerate(row["intent_schedule"])]}
            for row in selected], panel


@contextmanager
def exclusive(directory):
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / ".running"
    with marker.open("x", encoding="utf-8") as output:
        output.write(str(os.getpid()))
    try:
        yield
    finally:
        marker.unlink()


def ensure_json(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Run identity changed: {path}")
    else:
        write(path, value)


def read_cell(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def verify_cell(path, method, seed, panel, nsteps):
    record = read_cell(path)
    if record["method"] != method or record["seed"] != seed:
        raise ValueError(f"Mismatched checkpoint identity: {path}")
    if [row["env_seed"] for row in record["records"]] != [item["env_seed"] for item in panel]:
        raise ValueError(f"Mismatched environment batch: {path}")
    if any(len(row["decisions"]) != nsteps for row in record["records"]):
        raise ValueError(f"Incomplete trajectory in {path}")
    return record


def save_cell(path, content):
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8") as handle:
        json.dump(content, handle, allow_nan=False)
    temp.replace(path)


def save_or_verify_physics(path, physics, item, baseline):
    if not path.exists():
        save_physics(path.parent, item["episode_id"], physics)
    if baseline is not None:
        with gzip.open(path, "rb") as current, gzip.open(baseline / "physics" / path.name, "rb") as original:
            if current.read() != original.read():
                raise ValueError(f"Condition changed the shared physical timeline: {path}")


def account_saved_track(record, timeline, decision_s):
    ledger = Accounting(timeline)
    for index, (step, audit) in enumerate(zip(record["decisions"], record["policy_steps"], strict=True)):
        ledger.step_v4 = 0.0
        for network, degraded, left, right in step[2]:
            for part in timeline.parts(network, degraded, left, right):
                ledger.log(*part, network)
        service = timeline.services[timeline.service_index(index * decision_s)].name
        ledger.per_business[service]["score"] += (
            float(np.clip(ledger.step_v4 - audit["switch_charge"], -1, 1)) - ledger.step_v4)
    revised = ledger.summary()
    for business, counters in record["businesses"].items():
        for key, value in counters.items():
            if key not in {"score", "budget"} and abs(value - revised[business][key]) > 1e-6:
                raise ValueError(f"Budget accounting changed the underlying {key} trajectory")
    return {**record, "businesses": revised}


def asset_hashes(assets):
    frozen_source = FORMAL / "sealed_system" / "source"
    dependencies = read(FORMAL / "sealed_system/source_manifest.json")
    for relative, expected in dependencies.items():
        actual = sha(PROJECT / "source" / relative)
        if actual == expected:
            continue
        if actual != TRAINING_ONLY_UPDATES.get(relative) or sha(frozen_source / relative) != expected:
            raise ValueError(f"Frozen simulator dependency changed: {relative}")
    runtime_files = ["runtime.py", "formal_validation_20261006/evaluate_independent.py",
                     "formal_validation_20261006/stage100_environment_manifest.json",
                     "frozen_artifacts/normalization.json", "frozen_artifacts/validation_targets.json"]
    if any(method == GRU for method, _ in assets):
        for name in ("model.py", "common.py"):
            path = LIGHTWEIGHT / name
            frozen_files = read(LIGHTWEIGHT / "freeze.json")["files"]
            expected = {Path(key): value for key, value in frozen_files.items()}[path.relative_to(PROJECT)]
            if sha(path) != expected:
                raise ValueError(f"Frozen lightweight inference dependency changed: {name}")
            runtime_files.append(str(path.relative_to(PROJECT)))
    return {name: sha(PROJECT / name) for name in runtime_files}


def execute(args, condition_name, condition):
    protocol = group_protocol(args.group, args.smoke)
    panel, label_panel = make_panel(protocol, args.smoke)
    protocol.update(group_condition=condition_name, hypothesis="evaluation_only",
                    handover_execution="source_until_target_established")
    items = [apply_condition(item, condition) for item in panel]
    labels = {tuple(apply_condition(item, condition)["intent"]): item["service_type"] for item in label_panel}
    output = run_dir(args.group, condition_name, args.smoke, args.run_root)
    methods = protocol["methods"] if args.phase == "all" else protocol["phases"][args.phase]
    all_cases = [(method, seed) for method in protocol["methods"]
                 for seed in ([0] if method == "TOPSIS" else protocol["seeds"])]
    assets = frozen_inventory(protocol["methods"], protocol["seeds"])
    nsteps = int(protocol["duration_s"] / protocol["decision_s"])
    batches = [panel[i:i+args.batch_size] for i in range(0, len(panel), args.batch_size)]
    baseline = None
    accounting_only = condition.get("accounting_only", False)
    if args.group == "D" and condition_name != "baseline":
        baseline = run_dir("D", "baseline", args.smoke, args.run_root)
        base_manifest, base_complete = read(baseline / "manifest.json"), read(baseline / "complete.json")
        if base_manifest["panel"] != panel or base_manifest["batch_size"] != args.batch_size:
            raise ValueError("Budget replay requires the completed matching baseline panel and batch size")

    with exclusive(output):
        for subfolder in ("cells", "physics"):
            (output / subfolder).mkdir(exist_ok=True)
        ensure_json(output / "protocol.json", protocol)
        code_paths = list((ROOT / "simulator").glob("*.py")) + [Path(__file__).resolve(), SUITES, BASE_PROTOCOL,
                                                               ROOT / "experiments/suite_common.py", ROOT / "project_paths.py"]
        manifest = {"panel": items, "device": args.device, "batch_size": args.batch_size,
                    "torch": str(torch.__version__), "smoke": args.smoke, "condition": condition,
                    "lock_sha256": None if args.smoke else sha(args.lock),
                    "weights": {f"{method}/{seed}": value for (method, seed), value in assets.items()},
                    "dependencies": asset_hashes(assets),
                    "code": {str(path.relative_to(ROOT)): sha(path) for path in code_paths}}
        manifest["code"]["protocol.json"] = sha(output / "protocol.json")
        if baseline is not None:
            manifest["baseline_complete_sha256"] = sha(baseline / "complete.json")
        ensure_json(output / "manifest.json", manifest)
        gate = output / "resolution_gate.json"
        if not gate.exists():
            probes = items if args.smoke else items[::max(len(items)//protocol["convergence_gate_episodes"], 1)][:protocol["convergence_gate_episodes"]]
            write(gate, timing_gate(probes, labels, protocol))
        if not read(gate)["passed"]:
            raise ValueError(f"Numerical timing check failed: {gate}")
        if args.gate_only:
            return

        policy_cache = {}
        hashes_path = output / "chunk_hashes.json"
        hashes = read(hashes_path) if hashes_path.exists() else {}
        expected = {}
        for start, original in enumerate(batches):
            group_items = [apply_condition(item, condition) for item in original]
            timelines = None
            for method, seed in all_cases:
                name = f"{start:03}_{method}_{seed}.json.gz"
                expected[name] = (method, seed, original)
                if method not in methods:
                    continue
                path = output / "cells" / name
                if path.exists():
                    if name in hashes and hashes[name] != sha(path):
                        raise ValueError(f"Saved chunk has changed: {path}")
                    verify_cell(path, method, seed, original, nsteps)
                    if name not in hashes:
                        hashes[name] = sha(path)
                        write(hashes_path, hashes)
                    continue
                if timelines is None:
                    timelines = []
                    for raw, item in zip(original, group_items, strict=True):
                        physics = build_physics(raw, protocol)
                        save_or_verify_physics(output / "physics" / f"episode_{raw['episode_id']:03}.json.gz",
                                               physics, raw, baseline)
                        timelines.append(Timeline(physics, item, labels, protocol, protocol["primary_mesh_s"]))
                begin = time.monotonic()
                if accounting_only:
                    incoming = baseline / "cells" / name
                    if sha(incoming) != base_complete["chunk_sha256"][name]:
                        raise ValueError(f"Original trajectory checksum differs: {incoming}")
                    archived = verify_cell(incoming, method, seed, original, nsteps)
                    records = [account_saved_track(row, timeline, protocol["decision_s"])
                               for row, timeline in zip(archived["records"], timelines, strict=True)]
                else:
                    if (method, seed) not in policy_cache:
                        policy_cache[method, seed] = SuitePolicy(method, seed, args.device, assets)
                    with policy_information(method):
                        records = roll_out(policy_cache[method, seed], group_items, timelines, protocol, protocol["duration_s"])
                save_cell(path, {"method": method, "seed": seed, "records": records})
                hashes[name] = sha(path)
                write(hashes_path, hashes)
                print(f"{args.group}/{condition_name} {name}: {len(records)} episodes, "
                      f"{time.monotonic()-begin:.1f} s", flush=True)

        def completion(selection, destination):
            chosen = {name: len(batch) for name, (method, _, batch) in expected.items() if method in selection}
            if not all(name in hashes and (output / "cells" / name).is_file() for name in chosen):
                return
            for name in chosen:
                if sha(output / "cells" / name) != hashes[name]:
                    raise ValueError(f"Saved chunk has changed: {name}")
            episodes = sum(chosen.values())
            write(output / destination, {"episodes": episodes, "decision_steps": episodes * nsteps,
                                          "chunks": list(chosen), "chunk_sha256": {name: hashes[name] for name in chosen}})
        completion(methods, f"phase_{args.phase}.json")
        completion(protocol["methods"], "complete.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, choices=tuple(read(SUITES)["groups"]))
    parser.add_argument("--phase", choices=("all", "main", "ablations"), default="all")
    parser.add_argument("--condition")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--lock", type=Path, default=ROOT / "scoring/locked.json")
    parser.add_argument("--run-root", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1 or (args.group != "A" and args.phase != "all"):
        parser.error("Batch size must be positive; only group A can be run in phases")
    if not args.smoke:
        locked_scoring(args.lock)
    validate_panels()
    torch.set_num_threads(1)
    definition = read(SUITES)["groups"][args.group]
    conditions = definition.get("conditions", {"baseline": {}})
    if args.condition is not None:
        if args.condition not in conditions:
            parser.error(f"Unknown condition {args.condition}")
        conditions = {args.condition: conditions[args.condition]}
    for name, condition in conditions.items():
        execute(args, name, condition)


if __name__ == "__main__":
    main()
