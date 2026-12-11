"""Stage-B actor warm start from recorded closed-loop behavior and absolute value."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from generate_v2_data import V2DataGenerator
from mdict_dataset import MDICTActorDataset, MDICTNormalization
from model_mdict import ARCHITECTURE_VERSION, model_from_checkpoint


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _non_oracle_episodes(path: str):
    episodes = V2DataGenerator.load_episodes_from_dir(path)
    retained = [
        episode for episode in episodes
        if episode and not any("oracle" in str(row.behavior_policy).lower() for row in episode)
    ]
    if not retained:
        raise ValueError("No non-Oracle closed-loop episodes remain")
    return retained


def _move(batch: dict, device: str) -> dict:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _objective(
    model, batch: dict, improvement_weight: float,
    switch_weight: float = 1.0, class_weights: torch.Tensor | None = None,
):
    prediction = model(
        batch["states"], batch["past_actions"], batch["past_rewards"],
        batch["attention_mask"], batch["intent"], batch["candidate_features"],
        batch["candidate_history"], batch["desired_return"],
    )
    logits = prediction["actor_logits"].masked_fill(~batch["legal_mask"], -1e4)
    valid = batch["target_legal"]
    if not torch.any(valid):
        zero = logits.sum() * 0.0
        return zero, {"bc": zero.detach(), "policy_value": zero.detach(), "valid": 0}
    weights = batch["sample_weight"][valid]
    if switch_weight != 1.0:
        weights = weights * torch.where(
            batch["target_is_switch"][valid], float(switch_weight), 1.0,
        )
    ce = F.cross_entropy(
        logits[valid], batch["target_action"][valid], reduction="none",
        weight=class_weights,
    )
    bc = (ce * weights).sum() / weights.sum()
    with torch.no_grad():
        value_lcb = prediction["return_quantiles"][:, :, -1, 0]
        hard = torch.sigmoid(prediction["hard_any_logit"][:, :, -1])
        outage = torch.sigmoid(prediction["outage_logit"][:, :, -1])
        absolute_score = torch.clamp(value_lcb - 2.0 * hard - 2.0 * outage, -5.0, 5.0)
    probabilities = torch.softmax(logits[valid], dim=-1)
    policy_value_rows = (probabilities * absolute_score[valid]).sum(dim=-1)
    policy_value = (policy_value_rows * weights).sum() / weights.sum()
    total = bc - float(improvement_weight) * policy_value
    return total, {
        "bc": bc.detach(), "policy_value": policy_value.detach(),
        "valid": int(valid.sum()),
    }


def _subset(dataset, maximum: int, seed: int):
    if maximum <= 0 or maximum >= len(dataset):
        return dataset
    rng = np.random.RandomState(seed)
    indices = np.sort(rng.choice(len(dataset), size=maximum, replace=False)).tolist()
    return Subset(dataset, indices)


def run(
    critic_checkpoint: str, train_data: str, val_data: str, output: str,
    seed: int = 0, epochs: int = 10, batch_size: int = 256,
    device: str = "cuda", learning_rate: float = 3e-4,
    improvement_weight: float = 0.05, max_train_samples: int = 0,
    max_val_samples: int = 0,
) -> dict:
    seed_all(seed)
    os.makedirs(output, exist_ok=True)
    checkpoint = torch.load(critic_checkpoint, map_location=device, weights_only=False)
    if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError("Actor warm start requires an MD-ICDT critic checkpoint")
    model, config = model_from_checkpoint(checkpoint, device)
    stats = MDICTNormalization.from_json(checkpoint["normalization"])
    train_episodes = _non_oracle_episodes(train_data)
    val_episodes = _non_oracle_episodes(val_data)
    train_envs = {int(episode[0].env_seed) for episode in train_episodes}
    val_envs = {int(episode[0].env_seed) for episode in val_episodes}
    if train_envs & val_envs:
        raise ValueError("Actor train and validation environment seeds overlap")
    train_returns = np.asarray([
        sum(float(row.reward_total) for row in episode) for episode in train_episodes
    ], dtype=np.float64)
    val_returns = np.asarray([
        sum(float(row.reward_total) for row in episode) for episode in val_episodes
    ], dtype=np.float64)
    actor_return_scale = max(float(np.percentile(np.abs(train_returns), 95)), 1e-6)
    validation_target_return = float(np.quantile(val_returns, 0.75))
    validation_target_returns = {"__global__": validation_target_return}
    for service in sorted({episode[0].service_type for episode in val_episodes}):
        service_returns = [
            sum(float(row.reward_total) for row in episode)
            for episode in val_episodes if episode[0].service_type == service
        ]
        validation_target_returns[service] = float(np.quantile(service_returns, 0.75))
    train_set = MDICTActorDataset(
        train_episodes, stats, config["context_len"], return_scale=actor_return_scale,
    )
    val_set = MDICTActorDataset(
        val_episodes, stats, config["context_len"], return_scale=actor_return_scale,
    )
    train_view = _subset(train_set, max_train_samples, seed + 101)
    val_view = _subset(val_set, max_val_samples, seed + 202)

    # Preserve the absolute critic exactly during this warm start.  The actor
    # learns on the critic representation; Stage C will alternate actor and
    # branch-critic batches before any shared layer is unfrozen.
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    actor_parameters = list(model.actor_head.parameters()) + list(model.return_condition.parameters())
    for parameter in actor_parameters:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(actor_parameters, lr=learning_rate, weight_decay=1e-4)
    pin = str(device).startswith("cuda")
    train_loader = DataLoader(
        train_view, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed + 303), num_workers=0, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_view, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin,
    )
    best = float("inf")
    best_state = None
    patience = 0
    history = []
    for epoch in range(epochs):
        model.train()
        train_rows = []
        for batch in train_loader:
            batch = _move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss, parts = _objective(model, batch, improvement_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor_parameters, 1.0)
            optimizer.step()
            train_rows.append((float(loss.detach().cpu()), float(parts["bc"].cpu())))
        model.eval()
        val_rows = []
        with torch.no_grad():
            for batch in val_loader:
                loss, parts = _objective(model, _move(batch, device), improvement_weight)
                val_rows.append((float(loss.cpu()), float(parts["bc"].cpu())))
        row = {
            "epoch": epoch + 1,
            "train_objective": float(np.mean([value[0] for value in train_rows])),
            "train_bc": float(np.mean([value[1] for value in train_rows])),
            "val_objective": float(np.mean([value[0] for value in val_rows])),
            "val_bc": float(np.mean([value[1] for value in val_rows])),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if row["val_objective"] < best - 1e-5:
            best = row["val_objective"]
            best_state = deepcopy(model.state_dict())
            patience = 0
            # Save each improvement so a long GPU run remains recoverable if
            # the host imposes a wall-time limit.
            running_checkpoint = dict(checkpoint)
            running_checkpoint.update({
                "model": best_state,
                "training_stage": "recorded_behavior_actor_warm_start",
                "actor_trained": True,
                "actor_seed": seed,
                "actor_best_val_objective": best,
                "actor_improvement_weight": float(improvement_weight),
                "actor_frozen_critic": True,
                "actor_return_scale": actor_return_scale,
                "validation_target_return": validation_target_return,
                "validation_target_returns": validation_target_returns,
                "target_return_selection": "validation_non_oracle_episode_return_q75",
            })
            with open(os.path.join(output, "best_actor_running.pt"), "wb") as handle:
                torch.save(running_checkpoint, handle)
        else:
            patience += 1
            if patience >= 5:
                break
        with open(os.path.join(output, "actor_history_running.json"), "w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2)
    if best_state is None:
        raise RuntimeError("Actor warm start produced no checkpoint")
    model.load_state_dict(best_state)
    checkpoint.update({
        "model": model.state_dict(),
        "training_stage": "recorded_behavior_actor_warm_start",
        "actor_trained": True,
        "actor_seed": seed,
        "actor_best_val_objective": best,
        "actor_improvement_weight": float(improvement_weight),
        "actor_frozen_critic": True,
        "actor_train_non_oracle_episodes": len(train_episodes),
        "actor_val_non_oracle_episodes": len(val_episodes),
        "actor_train_samples": len(train_view),
        "actor_val_samples": len(val_view),
        "actor_return_scale": actor_return_scale,
        "validation_target_return": validation_target_return,
        "validation_target_returns": validation_target_returns,
        "target_return_selection": "validation_non_oracle_episode_return_q75",
    })
    with open(os.path.join(output, "best_actor.pt"), "wb") as handle:
        torch.save(checkpoint, handle)
    with open(os.path.join(output, "actor_history.json"), "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    return {
        "architecture_version": ARCHITECTURE_VERSION,
        "training_stage": checkpoint["training_stage"],
        "actor_trained": True,
        "best_val_objective": best,
        "train_non_oracle_episodes": len(train_episodes),
        "val_non_oracle_episodes": len(val_episodes),
        "train_samples": len(train_view),
        "val_samples": len(val_view),
        "actor_return_scale": actor_return_scale,
        "validation_target_return": validation_target_return,
        "validation_target_returns": validation_target_returns,
        "epochs": len(history),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--critic-checkpoint", required=True)
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--val-data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--improvement-weight", type=float, default=0.05)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(run(
        args.critic_checkpoint, args.train_data, args.val_data, args.output,
        args.seed, args.epochs, args.batch_size, args.device, args.learning_rate,
        args.improvement_weight, args.max_train_samples, args.max_val_samples,
    ), indent=2))


if __name__ == "__main__":
    main()
