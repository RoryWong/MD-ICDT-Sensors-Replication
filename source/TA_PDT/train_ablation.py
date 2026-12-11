"""
train_ablation.py — Ablation Experiment Training Script
========================================================
Trains all ablation variants (VanillaDT, wo_PhysicsEmbed, wo_TaskPrompt, wo_TrajFilter)
with multiple random seeds for statistical significance.

Usage:
  # Train a single variant with one seed
  python train_ablation.py --variant vanilla_dt --seed 42

  # Train all variants with all seeds (uses batch runner)
  python train_ablation.py --all
"""

import os, sys, time, argparse, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataset import build_dataset, get_dataloaders
from benchmarks.ablation.ablated_models import build_ablation_model
from model_pdt import count_parameters

# ── Default config (matches TAPDT training) ──
DEFAULT_CONFIG = {
    'seq_len': 20,
    'filter_strategy': 'top_pct',
    'top_pct': 1.0,   # wo_traj_filter uses 1.0; others use 0.8
    'gamma': 1.0,
    'val_ratio': 0.2,
    'hidden_dim': 128,
    'num_layers': 4,
    'num_heads': 8,
    'ffn_dim': 512,
    'dropout': 0.30,
    'max_rtg': 50.0,
    'epochs': 80,
    'batch_size': 128,
    'lr': 1e-4,
    'weight_decay': 3e-3,
    'warmup_steps': 200,
    'grad_clip': 1.0,
    'patience': 10,
    'log_interval': 20,
    'save_interval': 10,
}

# Variant configs — some variants need specific overrides
VARIANT_CONFIGS = {
    'full': {'top_pct': 0.8},
    'vanilla_dt': {'top_pct': 0.8},
    'wo_physics_embed': {'top_pct': 0.8},
    'wo_task_prompt': {'top_pct': 0.8},
    'wo_traj_filter': {'top_pct': 1.0},
}


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_lr_scheduler(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1 + np.cos(np.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def evaluate_model(model, val_loader, device):
    """Validation evaluation for ablation models."""
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0
    with torch.no_grad():
        for batch in val_loader:
            task_ids = batch['task_id'].to(device)
            states = batch['states'].to(device)
            actions = batch['actions'].to(device)
            rtg = batch['rtg'].to(device)
            mask = batch['mask'].to(device)
            loss, acc = model.compute_loss(task_ids, states, actions, rtg, mask)
            total_loss += loss.item()
            total_acc += acc.item()
            n += 1
    return total_loss / max(n, 1), total_acc / max(n, 1)


def train_ablation_variant(variant: str, seed: int, csv_path: str, base_output_dir: str, device: torch.device):
    """Train a single ablation variant with a single seed."""
    variant_name = variant.replace('_', ' ').title()
    output_dir = os.path.join(base_output_dir, variant, f'seed_{seed}')
    os.makedirs(output_dir, exist_ok=True)

    # Merge configs
    cfg = DEFAULT_CONFIG.copy()
    if variant in VARIANT_CONFIGS:
        cfg.update(VARIANT_CONFIGS[variant])

    print(f"\n{'='*70}")
    print(f"  Ablation: {variant_name} | Seed: {seed}")
    print(f"  Output: {output_dir}")
    print(f"{'='*70}")

    # Data
    train_ds, val_ds, stats = build_dataset(
        csv_path=csv_path, seq_len=cfg['seq_len'], gamma=cfg['gamma'],
        filter_strategy=cfg['filter_strategy'], top_pct=cfg['top_pct'],
        val_ratio=cfg['val_ratio'],
        cache_path=os.path.join(output_dir, 'offline_dataset.pkl'),
    )
    train_loader, val_loader = get_dataloaders(train_ds, val_ds, batch_size=cfg['batch_size'])

    with open(os.path.join(output_dir, 'norm_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)

    # Model
    model = build_ablation_model(variant, **{
        'hidden_dim': cfg['hidden_dim'], 'num_layers': cfg['num_layers'],
        'num_heads': cfg['num_heads'], 'ffn_dim': cfg['ffn_dim'],
        'seq_len': cfg['seq_len'], 'dropout': cfg['dropout'],
        'max_rtg': cfg['max_rtg'],
    }).to(device)
    n_params = count_parameters(model)
    print(f"  Parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    total_steps = cfg['epochs'] * len(train_loader)
    scheduler = get_lr_scheduler(optimizer, cfg['warmup_steps'], total_steps)

    # Training loop
    writer = SummaryWriter(log_dir=os.path.join(output_dir, 'logs'))
    global_step = 0
    best_val_acc = 0.0
    patience = cfg['patience']
    patience_counter = 0
    epoch_log = []

    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        epoch_loss, epoch_acc = 0.0, 0.0
        t0 = time.time()

        for batch in train_loader:
            task_ids = batch['task_id'].to(device)
            states = batch['states'].to(device)
            actions = batch['actions'].to(device)
            rtg = batch['rtg'].to(device)
            mask = batch['mask'].to(device)

            loss, acc = model.compute_loss(task_ids, states, actions, rtg, mask)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            epoch_acc += acc.item()
            global_step += 1

            if global_step % cfg['log_interval'] == 0:
                writer.add_scalar('train/loss', loss.item(), global_step)
                writer.add_scalar('train/accuracy', acc.item(), global_step)

        avg_loss = epoch_loss / len(train_loader)
        avg_acc = epoch_acc / len(train_loader)
        elapsed = time.time() - t0

        val_loss, val_acc = evaluate_model(model, val_loader, device)
        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/accuracy', val_acc, epoch)

        print(f"  Epoch {epoch:3d}/{cfg['epochs']} | "
              f"Train Loss: {avg_loss:.4f} Acc: {avg_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
              f"Time: {elapsed:.1f}s")

        epoch_log.append({
            'epoch': epoch, 'train_loss': round(avg_loss, 6),
            'train_acc': round(avg_acc, 6), 'val_loss': round(val_loss, 6),
            'val_acc': round(val_acc, 6), 'lr': scheduler.get_last_lr()[0],
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                'epoch': epoch, 'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(), 'val_acc': val_acc,
                'config': cfg,
            }, os.path.join(output_dir, f'{variant}_best.pth'))
        else:
            patience_counter += 1

        if epoch % cfg['save_interval'] == 0:
            torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'config': cfg},
                       os.path.join(output_dir, f'{variant}_epoch{epoch:03d}.pth'))

        if patience > 0 and patience_counter >= patience:
            print(f"  Early stopping @ Epoch {epoch} (Best Val Acc: {best_val_acc:.4f})")
            break

    with open(os.path.join(output_dir, 'train_log.json'), 'w') as f:
        json.dump(epoch_log, f, indent=2)
    writer.close()

    print(f"  Done: {variant_name} seed={seed} | Best Val Acc: {best_val_acc:.4f}")
    return {'variant': variant, 'seed': seed, 'best_val_acc': best_val_acc, 'n_params': n_params}


def main():
    parser = argparse.ArgumentParser(description='Train ablation experiment variants')
    parser.add_argument('--variant', type=str, default='vanilla_dt',
                        choices=['full', 'vanilla_dt', 'wo_physics_embed', 'wo_task_prompt', 'wo_traj_filter'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--csv', type=str, default='train_data_new.csv')
    parser.add_argument('--output_dir', type=str, default='outputs_new/ablation')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--all', action='store_true', help='Train all variants x all seeds')
    parser.add_argument('--seeds', type=str, default='42,123,456', help='Comma-separated seeds')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'auto' else args.device)
    print(f"Device: {device}")
    print(f"CSV: {args.csv}")

    all_seeds = [int(s.strip()) for s in args.seeds.split(',')]

    if args.all:
        variants = ['vanilla_dt', 'wo_physics_embed', 'wo_task_prompt', 'wo_traj_filter']
        all_results = []
        for variant in variants:
            for seed in all_seeds:
                set_seed(seed)
                try:
                    result = train_ablation_variant(variant, seed, args.csv, args.output_dir, device)
                    all_results.append(result)
                except Exception as e:
                    print(f"  ERROR: {variant} seed={seed} failed: {e}")
                    all_results.append({'variant': variant, 'seed': seed, 'error': str(e)})

        # Print summary
        print(f"\n{'='*70}")
        print("  ABLATION TRAINING SUMMARY")
        print(f"{'='*70}")
        print(f"{'Variant':<25} {'Seed':>6} {'Best Val Acc':>14} {'Params':>10}")
        print(f"{'-'*57}")
        for r in all_results:
            if 'error' in r:
                print(f"{r['variant']:<25} {r['seed']:>6} {'ERROR':>14} {'-':>10}")
            else:
                print(f"{r['variant']:<25} {r['seed']:>6} {r['best_val_acc']:>14.4f} {r['n_params']:>10,}")

        # Save summary
        summary_path = os.path.join(args.output_dir, 'ablation_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSummary saved: {summary_path}")

    else:
        set_seed(args.seed)
        train_ablation_variant(args.variant, args.seed, args.csv, args.output_dir, device)


if __name__ == '__main__':
    main()
