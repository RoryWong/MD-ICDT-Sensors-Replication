"""Run the registered smoke, pilot, and validation-gated adaptation stages."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from event_data import (
    CONFIG, EVENT, MD, PROJECT, PROTOCOL, ROOT, SCORE, acceptance_checks, dump, evaluate, frozen_inventory,
    make_panels, pack, prepare_d2, prepare_environment, prepare_shared, read, save_arrays, GPUActor,
)
from train_warm import SWITCH_WEIGHT, train_warm
from simulator.analyze import EPISODE_METRICS, METRICS, make_tables
from project_paths import TRAINING_OUTPUT


def log(message):
    print(time.strftime("[%H:%M:%S]"), message, flush=True)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def workers_init():
    torch.set_num_threads(1)


def parallel(func, items, workers, status):
    count = len(items)
    if workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=min(count, workers), initializer=workers_init) as pool:
                result = []
                for item in pool.map(func, items):
                    result.append(item)
                    if len(result) == count or len(result) % 10 == 0:
                        log(f"{status}: {len(result)}/{count}")
                return result
        except (PermissionError, OSError) as error:
            if not isinstance(error, PermissionError) and getattr(error, "winerror", None) != 5:
                raise
            log(f"CPU process workers unavailable ({type(error).__name__}); using one CPU worker")
    result = []
    for item in items:
        result.append(func(item))
        if len(result) == count or len(result) % 10 == 0:
            log(f"{status}: {len(result)}/{count}")
    return result


def source_identity():
    paths = [ROOT / "configs" / "protocol.json", ROOT / "scripts" / "event_data.py",
             EVENT / "simulator" / "engine.py", EVENT / "simulator" / "physics.py",
             EVENT / "simulator" / "protocol.json", EVENT / "scoring" / "locked.json"]
    return {str(path.relative_to(PROJECT)): sha(path) for path in paths}


def verify_or_save_identity(path, expected):
    if path.exists():
        if read(path) != expected:
            raise ValueError(f"Existing files use a different data protocol: {path}")
    else:
        dump(path, expected)


def to_directory(path, train_actor, val_actor, train_critic, val_critic):
    names = {"actor_train": train_actor, "actor_val": val_actor, "critic_train": train_critic,
             "critic_val": val_critic}
    for name, arrays in names.items():
        save_arrays(path / f"{name}.npz", {**arrays, "schema_version": CONFIG["version"]})
    hashes = {f"{name}.npz": sha(path / f"{name}.npz") for name in names}
    dump(path / "complete.json", hashes)


def shared_files(path, train, val, labels, anchors, workers):
    identity = {"sources": source_identity(), "train": train, "val": val, "anchors": anchors}
    verify_or_save_identity(path / "identity.json", identity)
    entries = [*train, *val]
    if (path / "complete.json").exists():
        for name, expected in read(path / "complete.json").items():
            if sha(path / name) != expected:
                raise ValueError(f"Shared cache checksum mismatch: {name}")
        grids = parallel(prepare_environment, [(item, labels) for item in entries], workers, "Event grids")
    else:
        records = parallel(prepare_shared, [(item, labels, anchors, 60) for item in entries], workers,
                           "Parallel actor/absolute consequence data")
        train_records, val_records = records[:len(train)], records[len(train):]
        actor = [pack([record[0] for record in split]) for split in (train_records, val_records)]
        critic = [pack([row for record in split for row in record[1]]) for split in (train_records, val_records)]
        to_directory(path, *actor, *critic)
        grids = [(timeline, qos) for _, _, timeline, qos in records]
    prepared = [(item, timeline, qos) for item, (timeline, qos) in zip(entries, grids, strict=True)]
    return prepared[:len(train)], prepared[len(train):]


def attach_shared(data, shared):
    import shutil

    data.mkdir(parents=True, exist_ok=True)
    for name, expected in read(shared / "complete.json").items():
        target = data / name
        if not target.exists():
            # Existing prepared data can be copied when a volume does not support hard links.
            try:
                target.hardlink_to(shared / name)
            except OSError:
                tmp = target.with_name(target.name + ".tmp")
                shutil.copyfile(shared / name, tmp)
                tmp.replace(target)
        if sha(target) != expected:
            raise ValueError(f"Per-seed shared file differs: {target}")


def d2_data(data, split, rows, init, args, anchors):
    target = data / f"d2_{split}.npz"
    record_path = data / f"d2_{split}.json"
    count = len(rows) * anchors
    if target.exists() and record_path.exists():
        record = read(record_path)
        if record["sha256"] != sha(target) or record["initial_sha256"] != sha(init) or record["anchors"] != count:
            raise ValueError(f"D2 cache mismatch: {target}")
        return record
    start = time.perf_counter()
    records = prepare_d2(rows, GPUActor(init, args.device, args.inference_batch), anchors,
                         args.branch_env_batch, log)
    mask = records["legal_masks"]
    if len(mask) != count or not mask.any(axis=1).all() or not np.isfinite(records["outcomes"]).all():
        raise ValueError("D2 label size or range mismatch")
    multi = int((mask.sum(axis=1) > 1).sum())
    if not multi:
        raise ValueError(f"No informative D2 candidate preferences in {split}")
    save_arrays(target, {**records, "schema_version": CONFIG["version"]})
    record = {"sha256": sha(target), "initial_sha256": sha(init), "anchors": count,
              "legal_candidates": int(mask.sum()), "multi_legal_anchors": multi,
              "seconds": time.perf_counter()-start}
    dump(record_path, record)
    log(f"D2 {split}: {record}")
    return record


def aggregate(rows):
    totals = pd.DataFrame(rows).query("business == 'all'")
    total = totals.exposure_s.sum()
    return {"qos_satisfaction_pct": float(100*(1-totals.bad_s.sum()/total)),
            "physical_availability_pct": float(100*(1-totals.outage_s.sum()/total)),
            "score": float(totals.score_seconds.sum()/total),
            "available_hard_pct": float(100*totals.available_hard_s.sum()/total),
            "handover_failure_pct": float(100*totals.handover_bad_s.sum()/total),
            "completed_handovers": float(totals.completed_handovers.mean())}


def run_seed(stage, seed, shared, train, val, args, anchors, inventory):
    old = PROJECT / inventory[(MD, seed)]["path"]
    data_path = TRAINING_OUTPUT / "data" / stage / f"seed_{seed}"
    output = TRAINING_OUTPUT / "runs" / stage / f"seed_{seed}"
    attach_shared(data_path, shared)
    # The smoke uses the source evaluator's precision for the serial equality
    # check. Formal labeling uses a fixed accelerator precision on every resume.
    torch.set_float32_matmul_precision("high" if stage != "smoke" and args.device.startswith("cuda") else "highest")
    d2_data(data_path, "train", train, old, args, anchors)
    d2_data(data_path, "val", val, old, args, anchors)
    return train_validated(old, data_path, output, seed, val, args, smoke=stage == "smoke")


def train_validated(old, data_path, output, seed, val, args, *, smoke=False, switch_weight=SWITCH_WEIGHT,
                    evaluate_function=evaluate):
    def validation(checkpoint, epoch):
        torch.set_float32_matmul_precision("highest")
        try:
            start = time.perf_counter()
            rows = evaluate_function(val, MD, seed, checkpoint, args.device, args.inference_batch, log)
            dump(output / f"validation_{epoch:03d}.json", rows)
            return {**aggregate(rows), "seconds": time.perf_counter()-start}
        finally:
            torch.set_float32_matmul_precision("high" if args.device.startswith("cuda") else "highest")

    epochs = 1 if smoke else CONFIG["epochs"]
    return train_warm(old, data_path, output, seed, epochs, args.device,
                      32 if smoke else 512, min(args.micro_batch, 32) if smoke else args.micro_batch, validation,
                      switch_weight=switch_weight)


def switch_weight_control(panels, labels, inventory, args):
    seed = 0
    weight = 1.0 if args.switch_weight is None else args.switch_weight
    percent = Decimal(str(weight)).scaleb(2).normalize()
    tag = f"switch_weight_{format(percent, 'f').replace('.', 'p').zfill(3)}"
    data_path = TRAINING_OUTPUT / "data" / "formal" / "seed_0"
    reference_result = read(TRAINING_OUTPUT / "runs" / "formal" / "seed_0" / "training.json")
    protocol = reference_result["protocol"]
    old = PROJECT / inventory[MD, seed]["path"]
    for name, expected in protocol["data_sha256"].items():
        if sha(data_path / f"{name}.npz") != expected:
            raise ValueError(f"Control data differ from the seed-0 trial: {name}")
    if (sha(old) != protocol["checkpoint_sha256"] or reference_result["epochs"] != CONFIG["epochs"]
            or args.micro_batch != protocol["micro_batch"] or protocol["effective_batch"] != 512
            or protocol["precision"] != ("fp32_tf32" if args.device.startswith("cuda") else "fp32")):
        raise ValueError("Warm-start settings must match the seed-0 trial")
    panel = panels["val"]
    grids = parallel(prepare_environment, [(item, labels) for item in panel], args.workers, "Control validation grids")
    val = [(item, timeline, qos) for item, (timeline, qos) in zip(panel, grids, strict=True)]
    output = TRAINING_OUTPUT / "runs" / tag / "seed_0"
    result = train_validated(old, data_path, output, seed, val, args, switch_weight=weight)
    matching = {key: value for key, value in result["protocol"].items() if key != "switch_weight"}
    prior = {key: value for key, value in protocol.items() if key != "switch_weight"}
    if matching != prior:
        raise ValueError("Unexpected difference in the matched training protocol")
    fields = ("qos_satisfaction_pct", "physical_availability_pct", "handover_failure_pct",
              "available_hard_pct", "completed_handovers", "score")
    for name in fields:
        if abs(result["baseline"][name] - reference_result["baseline"][name]) > 1e-7:
            raise ValueError(f"Frozen validation anchor was not reproduced: {name}")
    trial_record = {
        "only_changed_parameter": "behavior_cloning_switch_weight",
        "prior_weight": protocol.get("switch_weight", SWITCH_WEIGHT),
        "switch_weight": weight, "validation_environments": len(val),
        "selected_epoch": result["selected_epoch"], "validation_improved": result["validation_improved"],
        "matched_epochs": [{"epoch": before["epoch"], "prior": {key: before[key] for key in fields},
                            "control": {key: after[key] for key in fields}}
                           for before, after in zip(reference_result["validation"], result["validation"], strict=True)],
    }
    dump(TRAINING_OUTPUT / "results" / f"{tag}_summary.json", trial_record)
    log(f"Switch weight {weight:g}: selected epoch {result['selected_epoch']}, improvement {result['validation_improved']}")


def test_stage(panel, labels, results, inventory, args, *, output=None, prepare_function=prepare_environment,
               evaluate_function=evaluate, implementation=None):
    torch.set_float32_matmul_precision("highest")
    grids = parallel(prepare_function, [(item, labels) for item in panel], args.workers, "Independent test grids")
    prepared = [(item, timeline, qos) for item, (timeline, qos) in zip(panel, grids, strict=True)]
    output = output if output is not None else TRAINING_OUTPUT / "results"
    output.mkdir(parents=True, exist_ok=True)
    test_signature = {
        "test_panel": panel, "sources": source_identity(), "score_rule": SCORE,
        "checkpoints": {str(seed): {"adapted": sha(Path(result["selected_checkpoint"])),
                                    "frozen": inventory[MD, seed]["sha256"]}
                        for seed, result in results.items()},
    }
    if implementation is not None:
        test_signature["rollout_implementation"] = implementation
    verify_or_save_identity(output / "test_identity.json", test_signature)
    batches = []
    for method in ("TOPSIS", "Frozen-MD-ICDT", MD):
        seeds = [0] if method == "TOPSIS" else CONFIG["model_seeds"]
        for seed in seeds:
            file = output / f"test_{method}_{seed}.json"
            if file.exists():
                rows = read(file)
            else:
                path = (None if method == "TOPSIS" else Path(results[seed]["selected_checkpoint"]) if method == MD
                        else PROJECT / inventory[MD, seed]["path"])
                rows = evaluate_function(prepared, method, seed, path, args.device, args.inference_batch, log)
                dump(file, rows)
            assert sum(row["business"] == "all" for row in rows) == len(panel)
            batches.extend(rows)
    frame = pd.DataFrame(batches)
    protocol = {**PROTOCOL, "methods": ["TOPSIS", "Frozen-MD-ICDT", MD],
                "seed_groups": {"Frozen-MD-ICDT": "matched", MD: "matched"}}
    metrics = {key: value for key, value in METRICS.items() if key != "mean_v4_score_per_decision"}
    metrics.update(adjusted_score=("score_seconds", "exposure_s", 1, 0),
                   available_hard_pct=("available_hard_s", "exposure_s", 100, 0))
    episode = {key: spec for key, spec in EPISODE_METRICS.items()
               if key not in ("v3_feedback_return", "v4_episode_score")}
    episode["handover_failure_pct"] = ("handover_bad_s", "exposure_s", 100, 0)
    means, paired = make_tables(frame, protocol, metrics, episode)
    frame.to_csv(output / "per_episode_by_business.csv.gz", encoding="utf-8-sig", index=False)
    means.to_csv(output / "means.csv", encoding="utf-8-sig", index=False)
    paired.to_csv(output / "paired.csv", encoding="utf-8-sig", index=False)
    primary = paired.query("panel == 'weighted_mix' and business == 'all' and baseline == 'Frozen-MD-ICDT'").set_index("metric")
    passed = bool(primary.loc["qos_satisfaction_pct", "interval_low"] > 0
                  and primary.loc["physical_availability_pct", "interval_low"] > -CONFIG["availability_margin_pp"])
    return {"passed": passed, "primary": primary.loc[["qos_satisfaction_pct", "physical_availability_pct", "adjusted_score"],
                                                     ["md_minus_baseline", "interval_low", "interval_high"]].to_dict("index"),
            "test_episodes": int((frame.business == "all").sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "smoke", "switch-weight-control"), default="all")
    parser.add_argument("--switch-weight", type=float, help="Behavior-cloning switch weight for the seed-0 control")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--micro-batch", type=int, default=128)
    parser.add_argument("--inference-batch", type=int, default=96)
    parser.add_argument("--branch-env-batch", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.switch_weight is not None:
        if args.phase != "switch-weight-control":
            parser.error("--switch-weight requires --phase switch-weight-control")
        if not np.isfinite(args.switch_weight) or args.switch_weight <= 0:
            parser.error("--switch-weight must be finite and positive")
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        torch.cuda.init()
        free, total = torch.cuda.mem_get_info()
        log(f"{torch.cuda.get_device_name(0)} free/total GPU memory {free//2**20}/{total//2**20} MiB")
    log(f"CPU workers={args.workers}, GPU inference batch={args.inference_batch}, gradient micro-batch={args.micro_batch}")
    panels = make_panels()
    inventory = frozen_inventory([MD], CONFIG["model_seeds"])
    verify_or_save_identity(ROOT / "configs" / "panels.json", panels)
    identity = {f"{method}/{seed}": item for (method, seed), item in inventory.items()}
    verify_or_save_identity(ROOT / "configs" / "frozen_checkpoints.json", identity)
    labels = {tuple(item["intent"]): item["service_type"] for item in panels["train"]}
    assert len(labels) == 5
    if args.phase == "switch-weight-control":
        switch_weight_control(panels, labels, inventory, args)
        return
    status = TRAINING_OUTPUT / "runs" / "status.json"
    start = time.perf_counter()
    shared = TRAINING_OUTPUT / "data" / "smoke" / "shared"
    train, val = shared_files(shared, panels["smoke_train"], panels["smoke_val"], labels, CONFIG["smoke_anchors"], args.workers)
    acceptance = acceptance_checks(panels["smoke_train"][0], labels, PROJECT / inventory[MD, 0]["path"],
                                   args.device, args.inference_batch)
    smoke = run_seed("smoke", 0, shared, train, val, args, CONFIG["smoke_anchors"], inventory)
    assert smoke["epochs"] == 1 and len(smoke["validation"]) == 2
    dump(TRAINING_OUTPUT / "runs" / "smoke" / "passed.json", {**acceptance, "seconds": time.perf_counter()-start,
                                                  "passed": True, "completed_gradient_epochs": 1})
    log("Event-time smoke passed")
    dump(status, {"stage": "smoke_complete", "passed": True})
    if args.phase == "smoke":
        return
    shared = TRAINING_OUTPUT / "data" / "formal" / "shared"
    dump(status, {"stage": "pilot_data", "seed": 0})
    train, val = shared_files(shared, panels["train"], panels["val"], labels, CONFIG["anchors_per_environment"], args.workers)
    dump(status, {"stage": "pilot", "seed": 0})
    pilot = run_seed("formal", 0, shared, train, val, args, CONFIG["anchors_per_environment"], inventory)
    pilot_record = {key: pilot[key] for key in ("validation_improved", "selected_epoch", "selected_metrics", "baseline")}
    dump(TRAINING_OUTPUT / "results" / "pilot_summary.json", pilot_record)
    log(f"Seed 0 pilot: {pilot_record}")
    if not pilot["validation_improved"]:
        dump(status, {"stage": "pilot_complete", "expanded": False,
                      "reason": "No validation QoS improvement within the registered availability margin", "pilot": pilot_record})
        return
    seeds = {0: pilot}
    for seed in CONFIG["model_seeds"][1:]:
        dump(status, {"stage": "formal", "seed": seed, "passed_pilot": True})
        seeds[seed] = run_seed("formal", seed, shared, train, val, args, CONFIG["anchors_per_environment"], inventory)
    dump(status, {"stage": "independent_test", "passed_pilot": True})
    results = test_stage(panels["test"], labels, seeds, inventory, args)
    dump(TRAINING_OUTPUT / "results" / "test_summary.json", results)
    dump(status, {"stage": "complete", **results, "seconds": time.perf_counter()-start})
    log(f"Independent test: {results}")


if __name__ == "__main__":
    main()
