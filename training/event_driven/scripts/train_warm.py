"""Warm-start the frozen MD-ICDT with event-time behavior and candidate data."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import default_collate

PROJECT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(PROJECT), str(PROJECT / "source" / "TA_PDT"), str(PROJECT / "source" / "maritime_sim_V6")]

from loss_mdict import absolute_consequence_loss
from mdict_dataset import MDICTActorDataset, MDICTConsequenceDataset, MDICTNormalization
from model_mdict import model_from_checkpoint
from train_mdict_actor import _objective, seed_all
from train_mdict_d2 import model_forward
from train_mdict_preference import _horizon_weights, preference_loss


WEIGHTS = {"actor": 1.0, "critic": 0.20, "d2": 0.15}
TEMPERATURE = 0.5
SWITCH_WEIGHT = 1.25
HARD_GUARD_PP = -0.50


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, callback):
    temporary = path.with_name(path.name + ".part")
    with temporary.open("wb") as stream:
        callback(stream)
    os.replace(temporary, path)


def write_json(path, payload):
    atomic_write(path, lambda stream: stream.write(
        (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    ))


def write_checkpoint(path, payload):
    atomic_write(path, lambda stream: torch.save(payload, stream))


def make_actor(path, stats, context, scale):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ("states", "intents", "actions", "rewards", "scenarios")}
    episodes = []
    n, length, width = arrays["states"].shape
    if width != 59 or arrays["intents"].shape != (n, length, 11):
        raise ValueError(f"Invalid actor input shapes in {path}")
    if arrays["actions"].shape != (n, length) or arrays["rewards"].shape != (n, length):
        raise ValueError(f"Invalid actor action or reward shapes in {path}")
    if arrays["scenarios"].shape != (n,):
        raise ValueError(f"Expected one actor scenario per episode in {path}")
    for states, intents, actions, rewards, scenario in zip(*arrays.values(), strict=True):
        episodes.append([
            SimpleNamespace(state_vector=state, intent=intent, requested_action=int(action),
                            reward_total=float(reward), scenario=str(scenario))
            for state, intent, action, reward in zip(states, intents, actions, rewards, strict=True)
        ])
    return MDICTActorDataset(episodes, stats, context, return_scale=scale)


def make_consequence(path, stats, requires_rtg):
    required = {"states", "past_actions", "past_rewards", "attention_mask",
                "intents", "outcomes", "legal_masks"}
    name = "normalized_desired_returns"
    with np.load(path, allow_pickle=False) as archive:
        if not required.issubset(archive.files) or (requires_rtg and name not in archive.files):
            raise ValueError(f"Missing event-time candidate fields in {path}")
        fields = required | ({name} if name in archive.files else set())
        arrays = {key: archive[key] for key in fields}
    if arrays["outcomes"].ndim != 4 or arrays["outcomes"].shape[1:] != (5, 4, 10):
        raise ValueError(f"Invalid event-time candidate outcome shape in {path}")
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError(f"Nonfinite event-time candidate data in {path}")
    return MDICTConsequenceDataset(arrays, stats)


def cache_dataset(dataset, maximum, seed):
    rng = np.random.default_rng(seed)
    positions = np.arange(len(dataset))
    if maximum and len(positions) > maximum:
        positions = np.sort(rng.choice(positions, size=maximum, replace=False))
    if not len(positions):
        raise ValueError("The adaptation dataset is empty")
    blocks = [default_collate([dataset[int(i)] for i in positions[start:start + 128]])
              for start in range(0, len(positions), 128)]
    return {key: torch.cat([block[key] for block in blocks], dim=0) for key in blocks[0]}


def stream_batches(rows, count, rng):
    """Shuffle each pass and start over when a smaller stream is exhausted."""
    if rows == 0:
        while True:
            yield np.empty(0, dtype=np.int64)
    count = min(count, rows)
    while True:
        indices = rng.permutation(rows)
        for start in range(0, rows, count):
            yield indices[start:start + count]


def row_weights(batch, component, switch_weight):
    if component == "actor":
        switch = torch.where(batch["target_is_switch"], switch_weight, 1.0)
        return batch["sample_weight"] * switch * batch["target_legal"]
    if component == "d2":
        legal = batch["legal_mask"]
        returns = batch["outcomes"][..., 0]
        horizon = _horizon_weights(returns.shape[-1], returns.device, returns.dtype)
        preferred = (returns * horizon).sum(dim=-1).masked_fill(~legal, -1e4).argmax(dim=-1)
        current = batch["states"][:, -1, 45:50].argmax(dim=-1)
        weight = 1.0 + 1.5 * (preferred != current).float()
        return weight * (legal.sum(dim=-1) > 1)
    return torch.ones(len(batch["states"]), dtype=torch.float32)


def loss_for(component, model, batch, class_weights, switch_weight):
    if component == "actor":
        loss, _ = _objective(model, batch, improvement_weight=.01,
                             switch_weight=switch_weight, class_weights=class_weights)
        return loss
    desired = batch["desired_return"] if component == "d2" else None
    prediction = model_forward(model, batch, desired)
    if component == "critic":
        loss, _ = absolute_consequence_loss(prediction, batch["outcomes"], batch["legal_mask"])
        return loss
    loss, _, _, _ = preference_loss(prediction, batch["outcomes"], batch["legal_mask"],
                                     batch["states"], temperature=TEMPERATURE)
    return loss


def accumulate(model, cache, indices, component, device, micro_batch, class_weights, switch_weight, backward):
    if len(indices) == 0:
        return 0.0, 0.0
    selected = {key: value[indices] for key, value in cache.items()}
    weights = row_weights(selected, component, switch_weight)
    denominator = float(weights.sum())
    if not denominator:
        return 0.0, 0.0
    numerators = []
    for start in range(0, len(indices), micro_batch):
        selection = slice(start, start + micro_batch)
        mass = float(weights[selection].sum())
        if not mass:
            continue
        batch = {key: val[selection].to(device) for key, val in selected.items()}
        loss = loss_for(component, model, batch, class_weights, switch_weight)
        if backward:
            (loss * (WEIGHTS[component] * mass / denominator)).backward()
        numerators.append(loss.detach() * mass)
    numerator = float(torch.stack(numerators).sum())
    if not math.isfinite(numerator):
        raise FloatingPointError(f"Nonfinite {component} loss")
    return numerator, denominator


def evaluate_losses(model, validation, device, micro_batch, class_weights, switch_weight):
    model.eval()
    result = {}
    with torch.inference_mode():
        for component, cache in validation.items():
            size = len(cache["states"])
            numerator = mass = 0.0
            for start in range(0, size, 256):
                indices = np.arange(start, min(start + 256, size))
                total, weight = accumulate(model, cache, indices, component, device,
                                           micro_batch, class_weights, switch_weight, backward=False)
                numerator += total
                mass += weight
            result[f"val_{component}"] = numerator / mass if mass else None
    return result


def run_epoch(model, optimizer, training, seed, epoch, effective_batch, micro_batch, device,
              class_weights, switch_weight):
    seed_all(seed + epoch * 1009)
    model.train()
    rng = np.random.default_rng(seed + epoch * 2113)
    actor = training["actor"]
    order = rng.permutation(len(actor["states"]))
    streams = {
        key: stream_batches(len(training[key]["states"]), max(effective_batch // 2, 1), rng)
        for key in ("critic", "d2")
    }
    numerators = {key: 0.0 for key in training}
    masses = {key: 0.0 for key in training}
    started = time.monotonic()
    steps = math.ceil(len(order) / effective_batch)
    for update, start in enumerate(range(0, len(order), effective_batch), start=1):
        optimizer.zero_grad(set_to_none=True)
        chosen = {"actor": order[start:start + effective_batch],
                  **{key: next(stream) for key, stream in streams.items()}}
        for component, indices in chosen.items():
            numerator, mass = accumulate(model, training[component], indices, component, device,
                                         micro_batch, class_weights, switch_weight, backward=True)
            numerators[component] += numerator
            masses[component] += mass
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if update == 1 or update == steps or update % 4 == 0:
            print(json.dumps({"stage": "warm_update", "seed": seed, "epoch": epoch, "update": update,
                              "total_updates": steps, "seconds": round(time.monotonic() - started, 2)}), flush=True)
    return {"epoch": epoch, "updates": steps, "seconds": time.monotonic() - started,
            **{f"train_{key}": numerators[key] / masses[key] if masses[key] else None for key in training}}


def choose(validation):
    baseline = validation[0]
    eligible = [
        row for row in validation
        if row["physical_availability_pct"] - baseline["physical_availability_pct"] >= HARD_GUARD_PP - 1e-10
    ]
    return max(eligible, key=lambda row: (row["qos_satisfaction_pct"], -row["epoch"]))


def train_warm(checkpoint: Path, data_dir: Path, run_dir: Path, seed: int, epochs: int,
               device: str, effective_batch: int = 512, micro_batch: int = 16, val_callback=None,
               *, switch_weight: float = SWITCH_WEIGHT):
    """Run adaptation and optionally select a checkpoint by closed-loop validation."""
    checkpoint, data_dir, run_dir = (Path(path).resolve() for path in (checkpoint, data_dir, run_dir))
    device = torch.device(device)
    if min(epochs, effective_batch, micro_batch) < 1:
        raise ValueError("Epochs and batch sizes must be positive")
    if not math.isfinite(switch_weight) or switch_weight <= 0:
        raise ValueError("Behavior-cloning switch weight must be finite and positive")
    run_dir.mkdir(parents=True, exist_ok=True)
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    asset = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model, config = model_from_checkpoint(asset, device)
    stats = MDICTNormalization.from_json(asset["normalization"])
    scale = float(asset["actor_return_scale"])
    class_weights = torch.tensor([.7, .9, 1.5, 1.3, .9], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4, fused=cuda)
    files = {key: data_dir / f"{key}.npz" for key in
             ("actor_train", "critic_train", "d2_train", "actor_val", "critic_val", "d2_val")}
    signature = {"version": 1, "seed": seed, "effective_batch": effective_batch,
                 "micro_batch": micro_batch, "precision": "fp32_tf32" if cuda else "fp32",
                 "switch_weight": switch_weight,
                 "checkpoint_sha256": sha256(checkpoint), "uses_validation_callback": val_callback is not None,
                 "data_sha256": {key: sha256(path) for key, path in files.items() if path.exists()}}
    resume_path = run_dir / "resume.pt"
    baseline_path = run_dir / "epoch_000.pt"
    history, validation = [], []
    start_epoch = 0
    if resume_path.is_file():
        previous = torch.load(resume_path, map_location=device, weights_only=False)
        if {"switch_weight": SWITCH_WEIGHT, **previous["signature"]} != signature:
            raise ValueError(f"Warm-start inputs changed under {run_dir}")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        history, validation = previous["history"], previous["validation"]
        start_epoch = int(previous["epoch"])
    else:
        write_checkpoint(baseline_path, asset)
    if start_epoch > epochs:
        raise ValueError("Resume already contains more epochs than requested")

    def persist(epoch):
        write_checkpoint(resume_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                       "epoch": epoch, "signature": signature, "history": history,
                                       "validation": validation})

    def validate(epoch, path):
        if val_callback is None or any(row["epoch"] == epoch for row in validation):
            return
        model.eval()
        metrics = dict(val_callback(path, epoch))
        for metric in ("qos_satisfaction_pct", "physical_availability_pct"):
            metrics[metric] = float(metrics[metric])
            if not math.isfinite(metrics[metric]):
                raise ValueError(f"Nonfinite validation metric {metric}")
        validation.append({**metrics, "epoch": epoch, "checkpoint": str(path)})
        validation.sort(key=lambda row: row["epoch"])
        persist(epoch)
        print(json.dumps({"stage": "warm_validation", "seed": seed, **validation[-1]},
                         ensure_ascii=False), flush=True)

    # Checkpoint snapshots precede the callback. A failed or interrupted callback
    # can rerun independently from the exact completed epoch on resume.
    validate(0, baseline_path)
    if start_epoch:
        last_path = run_dir / f"epoch_{start_epoch:03d}.pt"
        if last_path.is_file():
            validate(start_epoch, last_path)
    if start_epoch < epochs:
        training, offline_val = {}, {}
        for component in WEIGHTS:
            for split, caches in (("train", training), ("val", offline_val)):
                path = files[f"{component}_{split}"]
                if split == "val" and not path.exists():
                    continue
                if component == "actor":
                    dataset = make_actor(path, stats, config["context_len"], scale)
                    maximum = 12000 if split == "train" else 3000
                else:
                    dataset = make_consequence(path, stats, requires_rtg=component == "d2")
                    maximum = 0
                caches[component] = cache_dataset(dataset, maximum, seed + (1 if split == "train" else 2))
        print(json.dumps({"stage": "warm_data_ready", "seed": seed,
                          "train_rows": {name: len(data["states"]) for name, data in training.items()},
                          "d2_train_multi_legal": int((training["d2"]["legal_mask"].sum(-1) > 1).sum()),
                          "device": str(device), "micro_batch": micro_batch,
                          "switch_weight": switch_weight,
                          "precision": "fp32_tf32" if cuda else "fp32"}), flush=True)
        for epoch in range(start_epoch + 1, epochs + 1):
            row = run_epoch(model, optimizer, training, seed, epoch, effective_batch, micro_batch, device,
                            class_weights, switch_weight)
            row.update(evaluate_losses(model, offline_val, device, micro_batch, class_weights, switch_weight))
            history.append(row)
            candidate = run_dir / f"epoch_{epoch:03d}.pt"
            needs_candidate = epoch % 2 == 0 or epoch == epochs
            if needs_candidate:
                write_checkpoint(candidate, {**asset, "seed": seed, "model": model.state_dict(),
                                             "training_stage": "event_time_v3_adaptation",
                                             "event_adaptation_switch_weight": switch_weight,
                                             "event_adaptation_epoch": epoch})
            persist(epoch)
            print(json.dumps({"stage": "warm_epoch", "seed": seed, **row}, allow_nan=False), flush=True)
            if needs_candidate:
                validate(epoch, candidate)

    selected = choose(validation) if validation else None
    selected_epoch = int(selected["epoch"]) if selected else epochs
    selected_path = run_dir / "selected.pt"
    source = run_dir / f"epoch_{selected_epoch:03d}.pt"
    atomic_write(selected_path, lambda stream: stream.write(source.read_bytes()))
    result = {
        "seed": seed, "epochs": len(history), "history": history, "validation": validation,
        "selected_epoch": selected_epoch, "selected_checkpoint": str(selected_path),
        "validation_improved": bool(selected is not None and selected_epoch > 0),
        "baseline": validation[0] if validation else None, "selected_metrics": selected,
        "protocol": signature,
    }
    write_json(run_dir / "training.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--effective-batch", type=int, default=512)
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--switch-weight", type=float, default=SWITCH_WEIGHT)
    args = parser.parse_args()
    print(json.dumps(train_warm(**vars(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
