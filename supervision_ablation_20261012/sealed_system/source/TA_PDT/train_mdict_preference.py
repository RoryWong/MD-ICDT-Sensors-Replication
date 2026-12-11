"""Stage-D soft absolute-utility policy improvement on candidate branches.

This is not Oracle action classification: all legal candidates retain a soft
probability, and the target is an absolute multi-horizon utility distribution.
The historical continuation rule is not an input or a relative zero point;
this stage is only a bootstrap until direct model-rollout D2 data are added.

v3.1 D2 repair: the preference utility is a single dimensionless quantity —
the candidate discounted return from the SAME v3 reward
(service_budget_continuity_v3).  Train-normalized return is never summed with
uncalibrated physical rates.  The return condition is the per-anchor recursive
desired_return stored in the D2 npz, not a broadcast global scalar.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from loss_mdict import absolute_consequence_loss
from mdict_dataset import MDICTConsequenceDataset, MDICTNormalization, load_arrays
from model_mdict import ARCHITECTURE_VERSION, model_from_checkpoint


def move(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def forward(model, batch, desired_return):
    # desired_return may be a per-anchor [batch, 1] tensor (D2) or a scalar
    # (legacy bootstrap data).  The model contract requires [batch, 1].
    if torch.is_tensor(desired_return):
        target = desired_return
    else:
        target = torch.full(
            (batch["states"].shape[0], 1), float(desired_return),
            device=batch["states"].device, dtype=batch["states"].dtype,
        )
    return model(
        batch["states"], batch["past_actions"], batch["past_rewards"],
        batch["attention_mask"], batch["intent"], batch["candidate_features"],
        batch["candidate_history"], target,
    )


def _batch_desired(batch, checkpoint):
    """Per-anchor recursive RTG when available, else the global value."""
    if "desired_return" in batch:
        return batch["desired_return"]
    global_value = float(checkpoint.get("validation_target_return", 0.0)) / max(
        float(checkpoint.get("actor_return_scale", 1.0)), 1e-6,
    )
    return torch.full(
        (batch["states"].shape[0], 1), global_value,
        device=batch["states"].device, dtype=batch["states"].dtype,
    )


def _horizon_weights(n_horizons, device, dtype):
    # Decreasing linear weights normalized to sum 1.  n=4 reproduces the legacy
    # [0.40, 0.30, 0.20, 0.10] multi-horizon aggregation exactly; the same rule
    # generalizes to any head width, so the loss never silently truncates a
    # fixed 4-slot vector against a wider head.
    if int(n_horizons) <= 0:
        raise ValueError("preference horizon count must be positive")
    weights = torch.arange(int(n_horizons), 0, -1, device=device, dtype=dtype)
    return weights / weights.sum()


def logits_width(prediction):
    return prediction['actor_logits'].shape[-1]


def preference_loss(prediction, outcomes, legal, states, temperature=0.25,
                    preference_horizon=None, target_mode='soft'):
    # Single dimensionless utility: the candidate discounted return from the
    # SAME v3 reward.  Rates (QoS, hard violation, outage, handover) are never
    # added to a train-normalized return because they live on different,
    # uncalibrated scales.
    returns = outcomes[..., 0]
    horizon_weights = _horizon_weights(returns.shape[-1], outcomes.device, outcomes.dtype)
    if preference_horizon is not None:
        # Single-horizon D2 preference ablation: weight exactly one pre-selected
        # consequence horizon (index into the horizon axis).  The multi-step
        # consequence head itself is unchanged; only the D2 preference
        # aggregation is restricted to that horizon.
        if not (0 <= int(preference_horizon) < returns.shape[-1]):
            raise ValueError(
                f"preference_horizon {preference_horizon} out of range "
                f"[0, {returns.shape[-1]})"
            )
        horizon_weights = torch.zeros_like(horizon_weights)
        horizon_weights[int(preference_horizon)] = 1.0
    utility = (returns * horizon_weights).sum(dim=-1)
    masked_utility = utility.masked_fill(~legal, -1e4)
    if target_mode == 'soft':
        target = torch.softmax(masked_utility / float(temperature), dim=-1)
    elif target_mode == 'hard':
        target = F.one_hot(masked_utility.argmax(dim=-1), num_classes=logits_width(prediction)).to(outcomes.dtype)
    else:
        raise ValueError(f'Unknown preference target mode: {target_mode}')
    logits = prediction["actor_logits"].masked_fill(~legal, -1e4)
    per_row = -(target * torch.log_softmax(logits, dim=-1)).sum(dim=-1)
    multi = legal.sum(dim=-1) > 1
    current = states[:, -1, 45:50].argmax(dim=-1)
    preferred = masked_utility.argmax(dim=-1)
    weights = 1.0 + 1.5 * (preferred != current).to(per_row.dtype)
    loss = (per_row[multi] * weights[multi]).sum() / weights[multi].sum()
    entropy = -(torch.softmax(logits[multi], -1) * torch.log_softmax(logits[multi], -1)).sum(-1).mean()
    return loss, entropy, int(multi.sum()), float((preferred[multi] != current[multi]).float().mean())


def run(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    os.makedirs(args.output, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION or not checkpoint.get("actor_trained"):
        raise ValueError("Preference improvement requires a trained MD-ICDT checkpoint")
    model, _ = model_from_checkpoint(checkpoint, args.device)
    stats = MDICTNormalization.from_json(checkpoint["normalization"])
    train = MDICTConsequenceDataset(load_arrays(args.train), stats)
    val = MDICTConsequenceDataset(load_arrays(args.val), stats)
    train_loader = DataLoader(
        train, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed + 1), num_workers=0,
        pin_memory=args.device.startswith("cuda"),
    )
    val_loader = DataLoader(
        val, batch_size=args.batch_size, shuffle=False, num_workers=0,
        pin_memory=args.device.startswith("cuda"),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    best, best_state, history = float("inf"), None, []
    for epoch in range(args.epochs):
        model.train(); train_rows = []
        for batch in train_loader:
            batch = move(batch, args.device); optimizer.zero_grad(set_to_none=True)
            desired = _batch_desired(batch, checkpoint)
            prediction = forward(model, batch, desired)
            preference, entropy, multi, switch_rate = preference_loss(
                prediction, batch["outcomes"], batch["legal_mask"], batch["states"],
                args.temperature, preference_horizon=args.preference_horizon,
            )
            critic, _ = absolute_consequence_loss(
                prediction, batch["outcomes"], batch["legal_mask"],
            )
            loss = preference + args.critic_weight * critic - args.entropy_weight * entropy
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            train_rows.append((float(preference.detach()), float(critic.detach())))
        model.eval(); val_rows = []
        with torch.no_grad():
            for batch in val_loader:
                batch = move(batch, args.device)
                desired = _batch_desired(batch, checkpoint)
                prediction = forward(model, batch, desired)
                preference, entropy, multi, switch_rate = preference_loss(
                    prediction, batch["outcomes"], batch["legal_mask"], batch["states"],
                    args.temperature, preference_horizon=args.preference_horizon,
                )
                critic, _ = absolute_consequence_loss(
                    prediction, batch["outcomes"], batch["legal_mask"],
                )
                joint = preference + args.critic_weight * critic - args.entropy_weight * entropy
                val_rows.append((float(preference), float(critic), float(joint), multi, switch_rate))
        row = {
            "epoch": epoch + 1,
            "train_preference": float(np.mean([x[0] for x in train_rows])),
            "train_critic": float(np.mean([x[1] for x in train_rows])),
            "val_preference": float(np.mean([x[0] for x in val_rows])),
            "val_critic": float(np.mean([x[1] for x in val_rows])),
            "val_joint": float(np.mean([x[2] for x in val_rows])),
            "val_multi_legal": int(sum(x[3] for x in val_rows)),
            "val_preferred_switch_rate": float(np.mean([x[4] for x in val_rows])),
        }
        history.append(row); print(json.dumps(row), flush=True)
        if row["val_joint"] < best:
            best, best_state = row["val_joint"], deepcopy(model.state_dict())
            payload = dict(checkpoint)
            payload.update({
                "model": best_state, "training_stage": "soft_absolute_preference_bootstrap",
                "preference_best_val_joint": best,
                "preference_temperature": args.temperature,
                "preference_critic_weight": args.critic_weight,
                "preference_not_oracle_classification": True,
                "preference_utility": "single_dimensionless_candidate_return",
            })
            with open(os.path.join(args.output, "best_preference_running.pt"), "wb") as handle:
                torch.save(payload, handle)
    if best_state is None:
        raise RuntimeError("No preference checkpoint")
    payload = dict(checkpoint)
    payload.update({
        "model": best_state, "training_stage": "soft_absolute_preference_bootstrap",
        "preference_best_val_joint": best, "preference_temperature": args.temperature,
        "preference_horizon": args.preference_horizon,
        "preference_critic_weight": args.critic_weight,
        "preference_not_oracle_classification": True,
        "preference_utility": "single_dimensionless_candidate_return",
    })
    with open(os.path.join(args.output, "best_preference.pt"), "wb") as handle:
        torch.save(payload, handle)
    with open(os.path.join(args.output, "preference_history.json"), "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    return {"best_val_joint": best, "epochs": len(history), "stage": payload["training_stage"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True); parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True); parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0); parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--temperature", type=float, default=0.25)
    parser.add_argument("--preference-horizon", type=int, default=None,
                       help="if set, weight only this single consequence horizon (index) in "
                            "the D2 preference utility (single-horizon preference ablation; "
                            "the multi-step consequence head is unchanged)")
    parser.add_argument("--critic-weight", type=float, default=0.15)
    parser.add_argument("--entropy-weight", type=float, default=0.01)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(); print(json.dumps(run(args), indent=2))


if __name__ == "__main__": main()
