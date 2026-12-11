"""Stage-C alternating actor/absolute-critic representation fine-tuning."""
from __future__ import annotations

import argparse
from copy import deepcopy
import itertools
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from generate_v2_data import V2DataGenerator
from loss_mdict import absolute_consequence_loss
from mdict_dataset import (
    MDICTActorDataset, MDICTConsequenceDataset, MDICTNormalization, load_arrays,
)
from model_mdict import ARCHITECTURE_VERSION, model_from_checkpoint
from train_mdict_actor import _non_oracle_episodes, _objective


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move(batch: dict, device: str) -> dict:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def subset(dataset, maximum: int, seed: int):
    if maximum <= 0 or maximum >= len(dataset):
        return dataset
    indices = np.sort(np.random.RandomState(seed).choice(
        len(dataset), size=maximum, replace=False,
    )).tolist()
    return Subset(dataset, indices)


def critic_forward(model, batch):
    return model(
        batch["states"], batch["past_actions"], batch["past_rewards"],
        batch["attention_mask"], batch["intent"], batch["candidate_features"],
        batch["candidate_history"],
    )


def run(args) -> dict:
    seed_all(args.seed)
    os.makedirs(args.output, exist_ok=True)
    checkpoint = torch.load(args.actor_checkpoint, map_location=args.device, weights_only=False)
    if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION or not checkpoint.get("actor_trained"):
        raise ValueError("Joint tuning requires a trained MD-ICDT actor checkpoint")
    model, config = model_from_checkpoint(checkpoint, args.device)
    stats = MDICTNormalization.from_json(checkpoint["normalization"])
    train_episodes = _non_oracle_episodes(args.actor_train)
    val_episodes = _non_oracle_episodes(args.actor_val)
    actor_scale = float(checkpoint["actor_return_scale"])
    actor_train = MDICTActorDataset(
        train_episodes, stats, config["context_len"], return_scale=actor_scale,
    )
    actor_val = MDICTActorDataset(
        val_episodes, stats, config["context_len"], return_scale=actor_scale,
    )
    actor_train = subset(actor_train, args.max_actor_train_samples, args.seed + 11)
    actor_val = subset(actor_val, args.max_actor_val_samples, args.seed + 12)
    branch_train_arrays = load_arrays(args.critic_train)
    branch_val_arrays = load_arrays(args.critic_val)
    critic_train = MDICTConsequenceDataset(branch_train_arrays, stats)
    critic_val = MDICTConsequenceDataset(branch_val_arrays, stats)
    pin = args.device.startswith("cuda")
    actor_loader = DataLoader(
        actor_train, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed + 21), num_workers=0, pin_memory=pin,
    )
    actor_val_loader = DataLoader(
        actor_val, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin,
    )
    critic_loader = DataLoader(
        critic_train, batch_size=args.critic_batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed + 22), num_workers=0, pin_memory=pin,
    )
    critic_val_loader = DataLoader(
        critic_val, batch_size=args.critic_batch_size, shuffle=False, num_workers=0, pin_memory=pin,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    class_weights = torch.tensor(
        [float(value) for value in args.class_weights.split(",")],
        dtype=torch.float32, device=args.device,
    )
    if class_weights.numel() != 5:
        raise ValueError("class_weights must contain five comma-separated values")
    best, best_state, patience, history = float("inf"), None, 0, []
    for epoch in range(args.epochs):
        model.train()
        train_actor, train_critic = [], []
        critic_iterator = itertools.cycle(critic_loader)
        for actor_batch in actor_loader:
            actor_batch = move(actor_batch, args.device)
            critic_batch = move(next(critic_iterator), args.device)
            optimizer.zero_grad(set_to_none=True)
            actor_loss, _ = _objective(
                model, actor_batch, args.improvement_weight,
                switch_weight=args.switch_weight, class_weights=class_weights,
            )
            critic_loss, _ = absolute_consequence_loss(
                critic_forward(model, critic_batch), critic_batch["outcomes"],
                critic_batch["legal_mask"],
            )
            loss = actor_loss + args.critic_weight * critic_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_actor.append(float(actor_loss.detach().cpu()))
            train_critic.append(float(critic_loss.detach().cpu()))
        model.eval()
        actor_values, critic_values = [], []
        with torch.no_grad():
            for batch in actor_val_loader:
                loss, _ = _objective(
                    model, move(batch, args.device), args.improvement_weight,
                    switch_weight=args.switch_weight, class_weights=class_weights,
                )
                actor_values.append(float(loss.cpu()))
            for batch in critic_val_loader:
                batch = move(batch, args.device)
                loss, _ = absolute_consequence_loss(
                    critic_forward(model, batch), batch["outcomes"], batch["legal_mask"],
                )
                critic_values.append(float(loss.cpu()))
        val_actor = float(np.mean(actor_values))
        val_critic = float(np.mean(critic_values))
        val_joint = val_actor + args.critic_weight * val_critic
        row = {
            "epoch": epoch + 1,
            "train_actor": float(np.mean(train_actor)),
            "train_critic": float(np.mean(train_critic)),
            "val_actor": val_actor, "val_critic": val_critic, "val_joint": val_joint,
        }
        history.append(row); print(json.dumps(row), flush=True)
        if val_joint < best - 1e-5:
            best, best_state, patience = val_joint, deepcopy(model.state_dict()), 0
            payload = dict(checkpoint)
            payload.update({
                "model": best_state, "training_stage": "alternating_actor_absolute_critic",
                "actor_trained": True, "joint_seed": args.seed,
                "joint_best_val_objective": best,
                "joint_switch_weight": args.switch_weight,
                "joint_class_weights": class_weights.detach().cpu().tolist(),
                "joint_critic_weight": args.critic_weight,
            })
            with open(os.path.join(args.output, "best_joint_running.pt"), "wb") as handle:
                torch.save(payload, handle)
        else:
            patience += 1
            if patience >= 4:
                break
        with open(os.path.join(args.output, "joint_history_running.json"), "w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)
    if best_state is None:
        raise RuntimeError("Joint tuning produced no checkpoint")
    payload = dict(checkpoint)
    payload.update({
        "model": best_state, "training_stage": "alternating_actor_absolute_critic",
        "actor_trained": True, "joint_seed": args.seed,
        "joint_best_val_objective": best,
        "joint_switch_weight": args.switch_weight,
        "joint_class_weights": class_weights.detach().cpu().tolist(),
        "joint_critic_weight": args.critic_weight,
    })
    with open(os.path.join(args.output, "best_joint.pt"), "wb") as handle:
        torch.save(payload, handle)
    with open(os.path.join(args.output, "joint_history.json"), "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    return {"best_val_joint": best, "epochs": len(history), "stage": payload["training_stage"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actor-checkpoint", required=True)
    parser.add_argument("--actor-train", required=True)
    parser.add_argument("--actor-val", required=True)
    parser.add_argument("--critic-train", required=True)
    parser.add_argument("--critic-val", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--critic-batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--improvement-weight", type=float, default=0.02)
    parser.add_argument("--critic-weight", type=float, default=0.2)
    parser.add_argument("--switch-weight", type=float, default=1.5)
    parser.add_argument("--class-weights", default="0.55,0.85,2.5,1.8,0.8")
    parser.add_argument("--max-actor-train-samples", type=int, default=12000)
    parser.add_argument("--max-actor-val-samples", type=int, default=3000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
