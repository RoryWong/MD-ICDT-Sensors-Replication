"""CUDA/AMP training entrypoint for ICAM."""
from __future__ import annotations
import argparse, json, os, random, sys
import numpy as np
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler

from consequence_dataset import ConsequenceDataset, ConsequenceNormalization, load_arrays
from consequence_loss import consequence_loss
from consequence_schema import SCHEMA_VERSION
from model_consequence import ARCHITECTURE_VERSION, ActionOutcomeModel


def sha256(path):
    import hashlib
    digest=hashlib.sha256()
    with open(path,"rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def move(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def environment_bootstrap_indices(env_seeds, seed):
    """Resample whole independent environments, retaining every anchor per draw."""
    env_seeds = np.asarray(env_seeds, dtype=np.int64)
    unique = np.unique(env_seeds)
    if not len(unique):
        raise ValueError("Cannot bootstrap an empty training set")
    rng = np.random.RandomState(int(seed) + 31_337)
    sampled = rng.choice(unique, size=len(unique), replace=True)
    indices = np.concatenate([np.flatnonzero(env_seeds == value) for value in sampled])
    return indices.astype(np.int64), sampled.astype(np.int64)


def run(train_path, val_path, output, seed=0, epochs=30, batch_size=128, device="cuda",
        ranking_weight=0.2, bootstrap_environments=False,
        harm_positive_weight=3.0, safe_positive_weight=4.0, absolute_weight=0.15,
        hidden_dim=192, num_layers=4, num_heads=6, dropout=0.12):
    seed_all(seed); os.makedirs(output, exist_ok=True)
    train_arrays, val_arrays = load_arrays(train_path), load_arrays(val_path)
    if set(train_arrays["env_seeds"].tolist()) & set(val_arrays["env_seeds"].tolist()):
        raise ValueError("Train and validation environment seeds overlap")
    stats = ConsequenceNormalization.fit(train_arrays)
    train = ConsequenceDataset(train_arrays, stats); val = ConsequenceDataset(val_arrays, stats)
    model = ActionOutcomeModel(context_len=train_arrays["states"].shape[1],
                               n_horizons=train_arrays["outcomes"].shape[2],
                               hidden_dim=hidden_dim,num_layers=num_layers,
                               num_heads=num_heads,dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sampling = {"bootstrap_environments": bool(bootstrap_environments)}
    if bootstrap_environments:
        train_indices, sampled_envs = environment_bootstrap_indices(train_arrays["env_seeds"], seed)
        generator = torch.Generator().manual_seed(int(seed) + 71_171)
        sampler = SubsetRandomSampler(train_indices.tolist(), generator=generator)
        train_loader = DataLoader(train, batch_size=batch_size, sampler=sampler, num_workers=0,
                                  pin_memory=device.startswith("cuda"))
        unique, counts = np.unique(sampled_envs, return_counts=True)
        sampling.update({
            "bootstrap_unit": "independent_environment_seed",
            "bootstrap_seed": int(seed) + 31_337,
            "n_environment_draws": int(len(sampled_envs)),
            "n_unique_environments_sampled": int(len(unique)),
            "sampled_environment_seeds": sampled_envs.astype(int).tolist(),
            "environment_draw_counts": {str(int(k)): int(v) for k, v in zip(unique, counts)},
            "n_anchor_draws": int(len(train_indices)),
        })
    else:
        train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0,
                                  pin_memory=device.startswith("cuda"))
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=0,
                            pin_memory=device.startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    best, patience, history = float("inf"), 0, []
    for epoch in range(epochs):
        model.train(); train_losses = []
        for batch in train_loader:
            batch = move(batch, device); optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
                pred = model(batch["states"], batch["past_actions"], batch["past_rewards"],
                             batch["attention_mask"], batch["intent"], batch["candidate_features"],
                             batch["candidate_history"], batch["fallback_action"])
                loss, _ = consequence_loss(pred, batch["outcomes"], batch["fallback_action"],
                                           batch["harm_target"], batch["safe_improvement_target"],
                                           batch["legal_mask"],
                                           ranking_weight=ranking_weight,
                                           harm_positive_weight=harm_positive_weight,
                                           safe_positive_weight=safe_positive_weight,
                                           absolute_weight=absolute_weight)
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update(); train_losses.append(float(loss.detach().cpu()))
        model.eval(); val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = move(batch, device)
                pred = model(batch["states"], batch["past_actions"], batch["past_rewards"],
                             batch["attention_mask"], batch["intent"], batch["candidate_features"],
                             batch["candidate_history"], batch["fallback_action"])
                loss, _ = consequence_loss(pred, batch["outcomes"], batch["fallback_action"],
                                           batch["harm_target"], batch["safe_improvement_target"],
                                           batch["legal_mask"],
                                           ranking_weight=ranking_weight,
                                           harm_positive_weight=harm_positive_weight,
                                           safe_positive_weight=safe_positive_weight,
                                           absolute_weight=absolute_weight)
                val_losses.append(float(loss.cpu()))
        row = {"epoch": epoch + 1, "train_loss": float(np.mean(train_losses)),
               "val_loss": float(np.mean(val_losses))}; history.append(row); print(json.dumps(row), flush=True)
        if row["val_loss"] < best - 1e-5:
            best, patience = row["val_loss"], 0
            torch.save({"checkpoint_format_version": 3,
                        "architecture_version": ARCHITECTURE_VERSION,
                        "schema_version": SCHEMA_VERSION,
                        "model": model.state_dict(), "model_config": model.config(),
                        "normalization": stats.to_json(), "seed": seed, "best_val_loss": best,
                        "ranking_weight": ranking_weight,
                        "harm_positive_weight": harm_positive_weight,
                        "safe_positive_weight": safe_positive_weight,
                        "absolute_weight": absolute_weight,
                        "training_sampling": sampling,
                        "train_data_sha256": sha256(train_path),
                        "validation_data_sha256": sha256(val_path)},
                       os.path.join(output, "best.pt"))
        else:
            patience += 1
            if patience >= 8: break
    with open(os.path.join(output, "history.json"), "w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2)
    with open(os.path.join(output, "training_sampling.json"), "w", encoding="utf-8") as handle:
        json.dump(sampling, handle, indent=2)
    return {"best_val_loss": best, "epochs": len(history), "device": device,
            "training_sampling": sampling}


def main():
    p=argparse.ArgumentParser(); p.add_argument("--train",required=True); p.add_argument("--val",required=True)
    p.add_argument("--output",required=True); p.add_argument("--seed",type=int,default=0)
    p.add_argument("--epochs",type=int,default=30); p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--ranking-weight",type=float,default=0.2)
    p.add_argument("--harm-positive-weight",type=float,default=3.0)
    p.add_argument("--safe-positive-weight",type=float,default=4.0)
    p.add_argument("--absolute-weight",type=float,default=0.15)
    p.add_argument("--hidden-dim",type=int,default=192)
    p.add_argument("--num-layers",type=int,default=4)
    p.add_argument("--num-heads",type=int,default=6)
    p.add_argument("--dropout",type=float,default=0.12)
    p.add_argument("--bootstrap-environments",action="store_true")
    a=p.parse_args(); print(json.dumps(run(a.train,a.val,a.output,a.seed,a.epochs,a.batch_size,
                                           a.device,a.ranking_weight,a.bootstrap_environments,
                                           a.harm_positive_weight,a.safe_positive_weight,a.absolute_weight,
                                           a.hidden_dim,a.num_layers,a.num_heads,a.dropout), indent=2))
if __name__ == "__main__": main()
