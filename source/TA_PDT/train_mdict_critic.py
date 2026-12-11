"""Stage-A absolute consequence pretraining for MD-ICDT."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from consequence_schema import SCHEMA_VERSION
from loss_mdict import absolute_consequence_loss
from mdict_dataset import MDICTConsequenceDataset, MDICTNormalization, load_arrays
from model_mdict import ARCHITECTURE_VERSION, MDICTModel


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move(batch: dict, device: str) -> dict:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _forward(model: MDICTModel, batch: dict) -> dict:
    return model(
        batch["states"], batch["past_actions"], batch["past_rewards"],
        batch["attention_mask"], batch["intent"], batch["candidate_features"],
        batch["candidate_history"],
    )


def run(
    train_path: str, val_path: str, output: str, seed: int = 0,
    epochs: int = 30, batch_size: int = 128, device: str = "cuda",
    hidden_dim: int = 192, num_layers: int = 4, num_heads: int = 6,
    dropout: float = 0.12, learning_rate: float = 3e-4,
) -> dict:
    seed_all(seed)
    os.makedirs(output, exist_ok=True)
    train_arrays = load_arrays(train_path)
    val_arrays = load_arrays(val_path)
    overlap = set(train_arrays["env_seeds"].tolist()) & set(val_arrays["env_seeds"].tolist())
    if overlap:
        raise ValueError("Train and validation environment seeds overlap")
    stats = MDICTNormalization.fit(train_arrays)
    train_set = MDICTConsequenceDataset(train_arrays, stats)
    val_set = MDICTConsequenceDataset(val_arrays, stats)
    pin = str(device).startswith("cuda")
    generator = torch.Generator().manual_seed(seed + 71_171)
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, generator=generator,
        num_workers=0, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin,
    )
    model = MDICTModel(
        context_len=train_arrays["states"].shape[1],
        n_horizons=train_arrays["outcomes"].shape[2],
        hidden_dim=hidden_dim, num_layers=num_layers, num_heads=num_heads, dropout=dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=pin)
    best = float("inf")
    patience = 0
    history: list[dict] = []
    for epoch in range(epochs):
        model.train()
        train_losses: list[float] = []
        for batch in train_loader:
            batch = _move(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=pin):
                prediction = _forward(model, batch)
                loss, _ = absolute_consequence_loss(
                    prediction, batch["outcomes"], batch["legal_mask"],
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        val_losses: list[float] = []
        with torch.no_grad():
            for batch in val_loader:
                batch = _move(batch, device)
                loss, _ = absolute_consequence_loss(
                    _forward(model, batch), batch["outcomes"], batch["legal_mask"],
                )
                val_losses.append(float(loss.cpu()))
        row = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": float(np.mean(val_losses)),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if row["val_loss"] < best - 1e-5:
            best = row["val_loss"]
            patience = 0
            checkpoint = {
                "checkpoint_format_version": 1,
                "architecture_version": ARCHITECTURE_VERSION,
                "training_stage": "absolute_critic_pretraining",
                "actor_trained": False,
                "schema_version": SCHEMA_VERSION,
                "model": model.state_dict(),
                "model_config": model.config(),
                "normalization": stats.to_json(),
                "seed": seed,
                "best_val_loss": best,
                "train_data_sha256": sha256(train_path),
                "validation_data_sha256": sha256(val_path),
            }
            # PyTorch's Windows zip writer cannot open non-ASCII paths by
            # filename on some versions; a Python file object is robust.
            with open(os.path.join(output, "best_critic.pt"), "wb") as handle:
                torch.save(checkpoint, handle)
        else:
            patience += 1
            if patience >= 8:
                break
    with open(os.path.join(output, "history.json"), "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    return {
        "architecture_version": ARCHITECTURE_VERSION,
        "training_stage": "absolute_critic_pretraining",
        "actor_trained": False,
        "best_val_loss": best,
        "epochs": len(history),
        "device": device,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    args = parser.parse_args()
    result = run(
        args.train, args.val, args.output, args.seed, args.epochs, args.batch_size,
        args.device, args.hidden_dim, args.num_layers, args.num_heads,
        args.dropout, args.learning_rate,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
