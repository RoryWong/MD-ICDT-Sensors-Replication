"""Three-way D2 correction: behavior regularization + absolute critic + D2 preference.

v3.1 D2 repair: the D2 return condition is the per-anchor recursive desired_return
stored in the D2 npz (normalized by the shared return_scale), never a broadcast
global validation-target scalar.  The preference target is the single
dimensionless candidate return (see train_mdict_preference.preference_loss).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import itertools
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from loss_mdict import absolute_consequence_loss
from mdict_dataset import MDICTActorDataset, MDICTConsequenceDataset, MDICTNormalization, load_arrays
from model_mdict import ARCHITECTURE_VERSION, model_from_checkpoint
from train_mdict_actor import _non_oracle_episodes, _objective
from train_mdict_preference import preference_loss


def move(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def model_forward(model, batch, desired_return=None):
    return model(
        batch["states"], batch["past_actions"], batch["past_rewards"],
        batch["attention_mask"], batch["intent"], batch["candidate_features"],
        batch["candidate_history"], desired_return,
    )


def _d2_desired(batch, checkpoint, actor_scale):
    """Per-anchor recursive RTG when the D2 npz carries it, else the global value."""
    if "desired_return" in batch:
        return batch["desired_return"]
    desired = float(checkpoint.get("validation_target_return", 0.0)) / max(actor_scale, 1e-6)
    return torch.full(
        (batch["states"].shape[0], 1), desired,
        device=batch["states"].device, dtype=batch["states"].dtype,
    )


def subset(dataset, maximum, seed):
    if maximum <= 0 or maximum >= len(dataset): return dataset
    indices = np.sort(np.random.RandomState(seed).choice(len(dataset), maximum, replace=False)).tolist()
    return Subset(dataset, indices)


def run(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.output, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError("D2 correction requires MD-ICDT")
    model, config = model_from_checkpoint(checkpoint, args.device)
    stats = MDICTNormalization.from_json(checkpoint["normalization"])
    actor_scale = float(checkpoint["actor_return_scale"])
    actor_train = MDICTActorDataset(
        _non_oracle_episodes(args.actor_train), stats, config["context_len"],
        return_scale=actor_scale,
    )
    actor_val = MDICTActorDataset(
        _non_oracle_episodes(args.actor_val), stats, config["context_len"],
        return_scale=actor_scale,
    )
    actor_train = subset(actor_train, args.max_actor_train_samples, args.seed + 1)
    actor_val = subset(actor_val, args.max_actor_val_samples, args.seed + 2)
    critic_train = MDICTConsequenceDataset(load_arrays(args.critic_train), stats)
    critic_val = MDICTConsequenceDataset(load_arrays(args.critic_val), stats)
    d2_train = MDICTConsequenceDataset(load_arrays(args.d2_train), stats)
    d2_val = MDICTConsequenceDataset(load_arrays(args.d2_val), stats)
    pin = args.device.startswith("cuda")
    def loader(dataset, batch, shuffle, seed=0):
        return DataLoader(
            dataset, batch_size=batch, shuffle=shuffle,
            generator=torch.Generator().manual_seed(seed) if shuffle else None,
            num_workers=0, pin_memory=pin,
        )
    actor_loader = loader(actor_train, args.batch_size, True, args.seed + 11)
    actor_val_loader = loader(actor_val, args.batch_size, False)
    critic_loader = loader(critic_train, args.critic_batch_size, True, args.seed + 12)
    critic_val_loader = loader(critic_val, args.critic_batch_size, False)
    d2_loader = loader(d2_train, min(args.critic_batch_size, len(d2_train)), True, args.seed + 13)
    d2_val_loader = loader(d2_val, min(args.critic_batch_size, len(d2_val)), False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    class_weights = torch.tensor(
        [float(x) for x in args.class_weights.split(",")], device=args.device,
    )
    best, best_state, history = float("inf"), None, []
    for epoch in range(args.epochs):
        model.train(); rows = []
        critic_iterator, d2_iterator = itertools.cycle(critic_loader), itertools.cycle(d2_loader)
        for actor_batch in actor_loader:
            actor_batch = move(actor_batch, args.device)
            critic_batch = move(next(critic_iterator), args.device)
            d2_batch = move(next(d2_iterator), args.device)
            optimizer.zero_grad(set_to_none=True)
            actor_loss, _ = _objective(
                model, actor_batch, args.improvement_weight,
                switch_weight=args.switch_weight, class_weights=class_weights,
            )
            critic_prediction = model_forward(model, critic_batch)
            critic_loss, _ = absolute_consequence_loss(
                critic_prediction, critic_batch["outcomes"], critic_batch["legal_mask"],
            )
            d2_desired = _d2_desired(d2_batch, checkpoint, actor_scale)
            d2_prediction = model_forward(model, d2_batch, d2_desired)
            d2_loss, _, _, _ = preference_loss(
                d2_prediction, d2_batch["outcomes"], d2_batch["legal_mask"],
                d2_batch["states"], args.temperature,
                preference_horizon=args.preference_horizon, target_mode=args.preference_target,
            )
            total = actor_loss + args.critic_weight * critic_loss + args.d2_weight * d2_loss
            total.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            rows.append((float(actor_loss.detach()), float(critic_loss.detach()), float(d2_loss.detach())))
        model.eval(); actor_values, critic_values, d2_values = [], [], []
        with torch.no_grad():
            for batch in actor_val_loader:
                loss, _ = _objective(
                    model, move(batch, args.device), args.improvement_weight,
                    switch_weight=args.switch_weight, class_weights=class_weights,
                ); actor_values.append(float(loss))
            for batch in critic_val_loader:
                batch = move(batch, args.device)
                loss, _ = absolute_consequence_loss(
                    model_forward(model, batch), batch["outcomes"], batch["legal_mask"],
                ); critic_values.append(float(loss))
            for batch in d2_val_loader:
                batch = move(batch, args.device)
                d2_desired = _d2_desired(batch, checkpoint, actor_scale)
                loss, _, _, _ = preference_loss(
                    model_forward(model, batch, d2_desired), batch["outcomes"],
                    batch["legal_mask"], batch["states"], args.temperature,
                    preference_horizon=args.preference_horizon, target_mode=args.preference_target,
                ); d2_values.append(float(loss))
        va, vc, vd = map(float, (np.mean(actor_values), np.mean(critic_values), np.mean(d2_values)))
        joint = va + args.critic_weight * vc + args.d2_weight * vd
        row = {
            "epoch": epoch + 1,
            "train_actor": float(np.mean([x[0] for x in rows])),
            "train_critic": float(np.mean([x[1] for x in rows])),
            "train_d2": float(np.mean([x[2] for x in rows])),
            "val_actor": va, "val_critic": vc, "val_d2": vd, "val_joint": joint,
        }
        history.append(row); print(json.dumps(row), flush=True)
        # Per-epoch snapshot for closed-loop checkpoint selection.  Offline
        # val_joint is not a closed-loop performance proxy, so every epoch end
        # is kept as a candidate for the closed-loop selection stage.
        epoch_payload = dict(checkpoint)
        epoch_payload.update({
            "seed": int(args.seed),
            "model": deepcopy(model.state_dict()),
            "training_stage": "d2_direct_model_continuation_correction",
            "d2_epoch": int(epoch + 1),
            "d2_val_joint": joint, "d2_weight": args.d2_weight,
            "d2_preference_target": args.preference_target, "d2_preference_horizon": args.preference_horizon,
        })
        with open(os.path.join(args.output, f"best_d2_epoch{epoch + 1}.pt"), "wb") as handle:
            torch.save(epoch_payload, handle)
        if joint < best:
            best, best_state = joint, deepcopy(model.state_dict())
            payload = dict(checkpoint)
            payload.update({
                "seed": int(args.seed),
                "model": best_state, "training_stage": "d2_direct_model_continuation_correction",
                "d2_best_val_joint": best, "d2_weight": args.d2_weight,
                "d2_temperature": args.temperature, "d2_preference_target": args.preference_target, "d2_train_anchors": len(d2_train),
                "d2_val_anchors": len(d2_val), "d2_fallback_behavior_actions": 0,
                "d2_rtg_condition": "per_anchor_recursive_normalized",
            })
            with open(os.path.join(args.output, "best_d2_running.pt"), "wb") as handle:
                torch.save(payload, handle)
    if best_state is None: raise RuntimeError("No D2 checkpoint")
    payload = dict(checkpoint)
    payload.update({
        "seed": int(args.seed),
        "model": best_state, "training_stage": "d2_direct_model_continuation_correction",
        "d2_best_val_joint": best, "d2_weight": args.d2_weight,
        "d2_temperature": args.temperature, "d2_preference_target": args.preference_target, "d2_preference_horizon": args.preference_horizon,
        "d2_train_anchors": len(d2_train),
        "d2_val_anchors": len(d2_val), "d2_fallback_behavior_actions": 0,
        "d2_rtg_condition": "per_anchor_recursive_normalized",
    })
    with open(os.path.join(args.output, "best_d2.pt"), "wb") as handle: torch.save(payload, handle)
    with open(os.path.join(args.output, "d2_history.json"), "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    return {"best_val_joint": best, "epochs": len(history), "stage": payload["training_stage"]}


def main():
    p=argparse.ArgumentParser()
    for name in ("checkpoint","actor_train","actor_val","critic_train","critic_val","d2_train","d2_val","output"):
        p.add_argument("--"+name.replace("_","-"),required=True)
    p.add_argument("--seed",type=int,default=0); p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--batch-size",type=int,default=512); p.add_argument("--critic-batch-size",type=int,default=256)
    p.add_argument("--learning-rate",type=float,default=3e-5); p.add_argument("--improvement-weight",type=float,default=.01)
    p.add_argument("--critic-weight",type=float,default=.2); p.add_argument("--d2-weight",type=float,default=.15)
    p.add_argument("--temperature",type=float,default=.5); p.add_argument("--switch-weight",type=float,default=1.25)
    p.add_argument("--preference-horizon",type=int,default=None,
                   help="single-horizon D2 preference ablation (index into the horizon axis)")
    p.add_argument("--preference-target", choices=("soft", "hard"), default="soft")
    p.add_argument("--class-weights",default="0.7,0.9,1.5,1.3,0.9")
    p.add_argument("--max-actor-train-samples",type=int,default=12000); p.add_argument("--max-actor-val-samples",type=int,default=3000)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=p.parse_args(); print(json.dumps(run(args),indent=2))


if __name__ == "__main__": main()
