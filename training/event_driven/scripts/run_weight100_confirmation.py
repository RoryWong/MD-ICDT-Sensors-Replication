"""Train the fixed 1.0 policy configuration and test the registered seed pairs."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from event_data import (
    CONFIG, MD, PROJECT, ROOT, GPUActor, dump, evaluate, frozen_inventory, make_panels,
    prepare_d2, prepare_environment, read, save_arrays,
)
from run_event_training import attach_shared, log, parallel, sha, source_identity, test_stage, train_validated
from run_event_training import verify_or_save_identity
from project_paths import TRAINING_OUTPUT

WEIGHT = 1.0
RUNS = TRAINING_OUTPUT / "runs" / "switch_weight_100"
DATA = TRAINING_OUTPUT / "data" / "switch_weight_100"
SHARED = TRAINING_OUTPUT / "data" / "formal" / "shared"
RESULTS = TRAINING_OUTPUT / "results" / "switch_weight_100_confirmation"


def read_arrays(path):
    with np.load(path, allow_pickle=False) as file:
        return {name: file[name] for name in file.files if name != "schema_version"}


def assemble(func, items, labels, args, title):
    grids = parallel(func, [(item, labels) for item in items], args.workers, title)
    return [(item, timeline, qos) for item, (timeline, qos) in zip(items, grids, strict=True)]


def same_d2(reference, optimized):
    if set(reference) != set(optimized):
        raise AssertionError("Different candidate data fields")
    for key, value in reference.items():
        if np.issubdtype(value.dtype, np.floating):
            np.testing.assert_allclose(optimized[key], value, rtol=1e-6, atol=2e-6, err_msg=key)
        else:
            np.testing.assert_array_equal(optimized[key], value, err_msg=key)


def check_implementation(panel, labels, old, args, engine):
    probe = [panel[i] for i in (0, 5, 40, 75)]
    results = {}
    arrays = []
    for name, prepare, actor, d2 in (
        ("reference", prepare_environment, GPUActor, prepare_d2),
        ("optimized", engine.prepare_optimized, engine.OptimizedActor, engine.prepare_d2_optimized),
    ):
        timelines = assemble(prepare, probe, labels, args, f"{name.title()} check environments")
        torch.set_float32_matmul_precision("high")
        started = time.perf_counter()
        arrays.append(d2(timelines, actor(old, args.device, args.inference_batch), CONFIG["anchors_per_environment"],
                         len(probe), lambda _: None))
        results[f"{name}_d2_seconds"] = time.perf_counter() - started
        torch.set_float32_matmul_precision("highest")
        evaluator = evaluate if name == "reference" else engine.fast_evaluate
        results[f"{name}_closed_loop"] = evaluator(timelines, MD, 0, old, args.device, args.inference_batch, lambda _: None)
    same_d2(*arrays)
    numbers = set(results["reference_closed_loop"][0]) - {"business", "method", "stratum"}
    checked = []
    for expected, actual in zip(results.pop("reference_closed_loop"), results.pop("optimized_closed_loop"), strict=True):
        assert {name: expected[name] for name in ("business", "method", "stratum")} == {
            name: actual[name] for name in ("business", "method", "stratum")}
        np.testing.assert_allclose([actual[name] for name in sorted(numbers)],
                                   [expected[name] for name in sorted(numbers)], rtol=1e-7, atol=1e-7)
        if actual["business"] == "all":
            checked.append(actual["env_seed"])
    return {"passed": True, "environments": checked,
            "anchors": int(len(arrays[0]["anchor_steps"])), **results}


def d2_split(data, split, prepared, old, args, implementations):
    actor_class, generate = implementations
    name = f"d2_{split}"
    base_path = data / f"{name}.npz"
    receipt = data / f"{name}.json"
    anchors = CONFIG["anchors_per_environment"]
    if base_path.is_file() and receipt.is_file():
        previous = read(receipt)
        if previous["sha256"] != sha(base_path) or previous["anchors"] != len(prepared) * anchors:
            raise ValueError(f"Existing {split} label data differ: {base_path}")
        log(f"Reused {name}: {previous['anchors']} anchors")
        return
    torch.set_float32_matmul_precision("high")
    actor = actor_class(old, args.device, args.inference_batch)
    parts_path = data / f"{name}_parts"
    parts_path.mkdir(parents=True, exist_ok=True)
    pieces, timings = [], []
    for start in range(0, len(prepared), args.branch_env_batch):
        part = parts_path / f"{start:03}.npz"
        part_receipt = parts_path / f"{start:03}.json"
        subset = prepared[start:start+args.branch_env_batch]
        # Candidate rows are emitted in time-major order: all environments at
        # the first anchor, then all environments at the next anchor.
        expected_seeds = np.tile([item["env_seed"] for item, _, _ in subset], anchors)
        if part.is_file() and part_receipt.is_file():
            prior = read(part_receipt)
            if sha(part) != prior["sha256"]:
                raise ValueError(f"D2 shard checksum mismatch: {part}")
            rows = read_arrays(part)
            duration = prior["seconds"]
        else:
            begin = time.perf_counter()
            rows = generate(subset, actor, anchors, len(subset), lambda _: None)
            np.testing.assert_array_equal(rows["env_seeds"], expected_seeds)
            save_arrays(part, rows)
            duration = time.perf_counter() - begin
            dump(part_receipt, {"sha256": sha(part), "seconds": duration})
        np.testing.assert_array_equal(rows["env_seeds"], expected_seeds)
        pieces.append(rows)
        timings.append(duration)
        log(f"{name}: {min(start+len(subset),len(prepared))}/{len(prepared)} environments, last shard {duration:.1f}s")
    data_arrays = {key: np.concatenate([part[key] for part in pieces]) for key in pieces[0]}
    count = len(data_arrays["anchor_steps"])
    mask = data_arrays["legal_masks"]
    if (count != len(prepared) * anchors or not mask.any(axis=-1).all() or not (mask.sum(axis=-1) > 1).any()
            or not np.isfinite(data_arrays["outcomes"]).all()):
        raise ValueError(f"Invalid combined D2 split: {split}")
    save_arrays(base_path, {**data_arrays, "schema_version": CONFIG["version"]})
    dump(receipt, {"sha256": sha(base_path), "anchors": count, "legal_candidates": int(mask.sum()),
                   "multi_legal_anchors": int((mask.sum(axis=-1)>1).sum()), "seconds": sum(timings)})


def validate_shared(panels):
    expected = {"sources": source_identity(), "train": panels["train"], "val": panels["val"],
                "anchors": CONFIG["anchors_per_environment"]}
    verify_or_save_identity(SHARED / "identity.json", expected)
    shared = read(SHARED / "complete.json")
    for name, digest in shared.items():
        if sha(SHARED / name) != digest:
            raise ValueError("Shared training data failed the original checksum")
    return shared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--micro-batch", type=int, default=128)
    parser.add_argument("--inference-batch", type=int, default=128)
    parser.add_argument("--branch-env-batch", type=int, default=24)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.workers, args.micro_batch, args.inference_batch, args.branch_env_batch) < 1:
        parser.error("Batch sizes and worker counts must be positive")
    torch.set_num_threads(1)
    if args.device.startswith("cuda"):
        torch.cuda.init()
        free, total = torch.cuda.mem_get_info()
        log(f"{torch.cuda.get_device_name(0)} free/total GPU memory {free//2**20}/{total//2**20} MiB")
    import optimized_rollouts as engine

    started = time.perf_counter()
    panels = make_panels()
    verify_or_save_identity(ROOT / "configs" / "panels.json", panels)
    inventory = frozen_inventory([MD], CONFIG["model_seeds"])
    labels = {tuple(item["intent"]): item["service_type"] for item in panels["train"]}
    shared = validate_shared(panels)
    seed_zero_path = RUNS / "seed_0" / "training.json"
    zero = read(seed_zero_path)
    original = PROJECT / inventory[MD, 0]["path"]
    if (zero["protocol"]["switch_weight"] != WEIGHT or zero["epochs"] != CONFIG["epochs"]
            or not zero["validation_improved"] or zero["protocol"]["micro_batch"] != args.micro_batch
            or zero["protocol"]["checkpoint_sha256"] != sha(original)):
        raise ValueError("Seed-0 trial does not match the fixed configuration")
    for name, digest in zero["protocol"]["data_sha256"].items():
        if sha(TRAINING_OUTPUT / "data" / "formal" / "seed_0" / f"{name}.npz") != digest:
            raise ValueError("Seed-0 input data no longer match its receipt")
    if sha(Path(zero["selected_checkpoint"])) != sha(RUNS / "seed_0" / f"epoch_{zero['selected_epoch']:03}.pt"):
        raise ValueError("Seed-0 selected checkpoint does not match validation")
    status = RUNS / "confirmation_status.json"
    dump(status, {"stage": "optimization_check", "switch_weight": WEIGHT})
    sources = {**source_identity(), "optimized_rollouts.py": sha(Path(engine.__file__)),
               "train_warm.py": sha(ROOT / "scripts" / "train_warm.py")}
    identity = {"weight": WEIGHT, "sources": sources, "shared_data": shared,
                "seed0_selected_sha256": sha(Path(zero["selected_checkpoint"])),
                "environment_lists_sha256": sha(ROOT / "configs" / "panels.json"),
                "batch_settings": {key: getattr(args,key) for key in ("device","micro_batch","inference_batch","branch_env_batch")}}
    verify_or_save_identity(RUNS / "confirmation_protocol.json", identity)
    check_file = RUNS / "optimization_check.json"
    if check_file.is_file():
        check = read(check_file)
    else:
        try:
            check = check_implementation(panels["train"], labels, original, args, engine)
        except AssertionError as error:
            check = {"passed": False, "reason": str(error)}
        dump(check_file, check)
    if check["passed"]:
        prepare, evaluate_function = engine.prepare_optimized, engine.fast_evaluate
        rollout = (engine.OptimizedActor, engine.prepare_d2_optimized)
        log(f"Optimized rollout verified: D2 probe {check['reference_d2_seconds']:.1f}s -> {check['optimized_d2_seconds']:.1f}s")
    else:
        prepare, evaluate_function, rollout = prepare_environment, evaluate, (GPUActor, prepare_d2)
        log(f"Using the reference batched pipeline. Equivalence check: {check['reason']}")

    model_results = {0: zero}
    remaining = CONFIG["model_seeds"][1:]
    if not all((RUNS / f"seed_{seed}" / "training.json").is_file() for seed in remaining):
        dump(status, {"stage": "preparing", "prepared_seed": 0, "optimized": check["passed"]})
        prepared = assemble(prepare, [*panels["train"], *panels["val"]], labels, args, "Training and validation environments")
        train, val = prepared[:len(panels["train"])], prepared[len(panels["train"]):]
    for seed in remaining:
        old = PROJECT / inventory[MD, seed]["path"]
        output = RUNS / f"seed_{seed}"
        completed = output / "training.json"
        data = DATA / f"seed_{seed}"
        attach_shared(data, SHARED)
        verify_or_save_identity(data / "identity.json", {**identity, "seed": seed,
                                                        "optimized": check["passed"], "checkpoint_sha256": sha(old)})
        if completed.is_file():
            result = read(completed)
        else:
            dump(status, {"stage": "d2_data", "seed": seed, "finished_seeds": list(model_results)})
            d2_split(data, "train", train, old, args, rollout)
            d2_split(data, "val", val, old, args, rollout)
            dump(status, {"stage": "training", "seed": seed, "finished_seeds": list(model_results)})
            result = train_validated(old, data, output, seed, val, args, switch_weight=WEIGHT,
                                     evaluate_function=evaluate_function)
        for name, digest in result["protocol"]["data_sha256"].items():
            if sha(data / f"{name}.npz") != digest:
                raise ValueError(f"Final training receipt mismatch for seed {seed}: {name}")
        if (result["protocol"]["switch_weight"] != WEIGHT or result["epochs"] != CONFIG["epochs"]
                or sha(Path(result["selected_checkpoint"])) != sha(output / f"epoch_{result['selected_epoch']:03}.pt")):
            raise ValueError(f"Invalid completed checkpoint for seed {seed}")
        model_results[seed] = result
        log(f"Seed {seed} complete, selected epoch {result['selected_epoch']}")
    dump(status, {"stage": "independent_test", "finished_seeds": list(model_results)})
    selection = {str(seed): {"epoch": result["selected_epoch"], "baseline": result["baseline"],
                            "selected": result["selected_metrics"]} for seed, result in model_results.items()}
    dump(RESULTS / "validation_selection.json", selection)
    report = test_stage(panels["test"], labels, model_results, inventory, args, output=RESULTS,
                        prepare_function=prepare, evaluate_function=evaluate_function,
                        implementation={"sources": sources, "optimized": check["passed"]})
    summary = {**report, "methodology": "test compares validation-selected policies with their frozen weights",
               "switch_weight": WEIGHT, "seed_selection": {seed: row["epoch"] for seed,row in selection.items()},
               "optimization": check, "duration_seconds_for_this_process": time.perf_counter()-started}
    dump(RESULTS / "test_summary.json", summary)
    dump(status, {"stage": "complete", **summary})
    log(f"Independent evaluation: {summary}")


if __name__ == "__main__":
    main()
