"""
train.py
========
海上多模通信 TA-PDT 项目 —— 统一训练脚本

支持三种模型管线：
  1. tapdt   : TA-PDT（论文主方案，三个创新点的完整实现）
  2. cql     : CQL 离线 RL 基线
  3. cgdt    : Critic-Guided Decision Transformer（桥接方案）

使用方式：
  # 训练 TA-PDT
  python train.py --model tapdt --csv training_data.csv --config configs/tapdt.yaml

  # 训练 CQL 基线
  python train.py --model cql --csv training_data.csv --config configs/cql.yaml

  # 训练 CGDT（损失融合模式）
  python train.py --model cgdt --cgdt_mode loss_fusion --csv training_data.csv

  # 快速调试（不读取 yaml，使用命令行参数）
  python train.py --model tapdt --csv training_data.csv --epochs 5 --batch_size 32
"""

import os
import sys
import time
import argparse
import yaml
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Any

from dataset import build_dataset, get_dataloaders, MaritimeOfflineDataset
from model_pdt  import TAPDT, count_parameters
from model_cql  import CQLAgent
from model_cgdt import build_cgdt


# ============================================================
# 1. 参数解析
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description='TA-PDT 训练脚本')
    parser.add_argument('--model',       type=str, default='tapdt',
                        choices=['tapdt', 'cql', 'cgdt'],
                        help='训练的模型类型')
    parser.add_argument('--csv',         type=str, default='training_data.csv',
                        help='训练数据 CSV 路径')
    parser.add_argument('--config',      type=str, default=None,
                        help='YAML 配置文件路径（可选，覆盖默认超参）')
    parser.add_argument('--output_dir',  type=str, default='outputs',
                        help='输出目录（模型权重、日志）')
    parser.add_argument('--device',      type=str, default='auto',
                        help='运行设备: auto / cpu / cuda / cuda:0')
    # 快速调试参数（覆盖 yaml）
    parser.add_argument('--epochs',      type=int, default=None)
    parser.add_argument('--batch_size',  type=int, default=None)
    parser.add_argument('--lr',          type=float, default=None)
    parser.add_argument('--seq_len',     type=int, default=None)
    parser.add_argument('--filter',      type=str, default=None,
                        choices=['top_pct', 'soft_weight', 'negative_prompt'])
    parser.add_argument('--top_pct',     type=float, default=None)
    parser.add_argument('--cgdt_mode',   type=str, default='loss_fusion',
                        choices=['loss_fusion', 'conditioning'])
    parser.add_argument('--seed',        type=int, default=42)
    return parser.parse_args()


# ============================================================
# 2. 默认超参配置
# ============================================================

DEFAULT_TAPDT_CONFIG = {
    'model': 'tapdt',
    # 数据
    'seq_len':          20,
    'filter_strategy':  'top_pct',
    'top_pct':          0.8,
    'soft_alpha':       2.0,
    'gamma':            1.0,
    'val_ratio':        0.2,
    # 模型架构
    'hidden_dim':       128,
    'num_layers':       4,
    'num_heads':        8,
    'ffn_dim':          512,
    'dropout':          0.30,   # 提升正则化强度，缓解过拟合
    'max_rtg':          50.0,   # 与奖励量级匹配，建议先跑 eval.py 查看 RTG 分布
    # 训练
    'epochs':           80,     # 增大上限，靠 early stopping 自动终止
    'batch_size':       128,
    'lr':               0.0001,
    'weight_decay':     0.003,  # 提升权重衰减
    'warmup_steps':     200,
    'grad_clip':        1.0,
    'log_interval':     20,
    'save_interval':    10,
    'patience':         10,     # 连续10 epoch val_acc未提升则停止
    'seeds':            [0, 7, 42],
}

DEFAULT_CQL_CONFIG = {
    'model': 'cql',
    'seq_len':          20,
    'filter_strategy':  'top_pct',
    'top_pct':          1.0,     # CQL 不需要过滤（Bellman 法自带保守性）
    'gamma':            0.99,
    'val_ratio':        0.1,
    'hidden_dim':       128,
    'lr':               3e-4,
    'cql_alpha':        1.0,
    'tau':              0.005,
    'max_steps':        100000,
    'batch_size':       256,
    'log_interval':     100,
    'save_interval':    5000,
}

DEFAULT_CGDT_CONFIG = {
    **DEFAULT_TAPDT_CONFIG,
    'model':         'cgdt',
    'cgdt_mode':     'loss_fusion',
    'lambda_critic': 0.5,
}


def load_config(args) -> Dict[str, Any]:
    """加载并合并配置：默认值 → yaml → 命令行参数"""
    base = {
        'tapdt': DEFAULT_TAPDT_CONFIG,
        'cql':   DEFAULT_CQL_CONFIG,
        'cgdt':  DEFAULT_CGDT_CONFIG,
    }[args.model].copy()

    if args.config and os.path.exists(args.config):
        with open(args.config) as f:
            yaml_cfg = yaml.safe_load(f) or {}
        base.update(yaml_cfg)
        print(f"[train] 加载配置文件: {args.config}")

    # 命令行参数覆盖
    for key in ['epochs', 'batch_size', 'lr', 'seq_len', 'top_pct']:
        val = getattr(args, key, None)
        if val is not None:
            base[key] = val
    if args.filter:
        base['filter_strategy'] = args.filter
    if args.model == 'cgdt':
        base['cgdt_mode'] = args.cgdt_mode

    return base


# ============================================================
# 3. 工具函数
# ============================================================

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_str: str) -> torch.device:
    if device_str == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device_str)


def get_lr_scheduler(optimizer, warmup_steps: int, total_steps: int):
    """线性 warmup + cosine decay 学习率调度"""
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1 + np.cos(np.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)
    print(f"[train] 已保存检查点: {path}")


# ============================================================
# 4. TA-PDT 训练循环
# ============================================================

def train_tapdt(cfg: Dict, args, device: torch.device):
    print("\n" + "=" * 60)
    print("  训练模式: TA-PDT（Task-Aware Prompt Decision Transformer）")
    print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, 'logs/tapdt'))

    # ── 数据 ────────────────────────────────────────────────
    train_ds, val_ds, stats = build_dataset(
        csv_path=args.csv,
        seq_len=cfg['seq_len'],
        gamma=cfg['gamma'],
        filter_strategy=cfg['filter_strategy'],
        top_pct=cfg['top_pct'],
        soft_alpha=cfg.get('soft_alpha', 2.0),
        val_ratio=cfg['val_ratio'],
        cache_path=os.path.join(args.output_dir, 'offline_dataset.pkl'),
    )
    train_loader, val_loader = get_dataloaders(
        train_ds, val_ds, batch_size=cfg['batch_size']
    )

    # 保存归一化统计量（推理时必须使用相同的统计量）
    with open(os.path.join(args.output_dir, 'norm_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)

    # ── 模型 ────────────────────────────────────────────────
    model = TAPDT(
        hidden_dim=cfg['hidden_dim'],
        num_layers=cfg['num_layers'],
        num_heads=cfg['num_heads'],
        ffn_dim=cfg['ffn_dim'],
        seq_len=cfg['seq_len'],
        dropout=cfg['dropout'],
        max_rtg=cfg.get('max_rtg', 50.0),
    ).to(device)
    print(f"[train] TA-PDT 参数量: {count_parameters(model):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg['lr'], weight_decay=cfg.get('weight_decay', 1e-4)
    )
    total_steps = cfg['epochs'] * len(train_loader)
    scheduler   = get_lr_scheduler(optimizer, cfg.get('warmup_steps', 200), total_steps)

    # ── 训练 ────────────────────────────────────────────────
    global_step       = 0
    best_val_acc      = 0.0
    patience          = cfg.get('patience', 0)   # 0=禁用 early stop
    patience_counter  = 0
    epoch_log_records = []

    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        epoch_loss, epoch_acc = 0.0, 0.0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            task_ids = batch['task_id'].to(device)
            states   = batch['states'].to(device)
            actions  = batch['actions'].to(device)
            rtg      = batch['rtg'].to(device)
            mask     = batch['mask'].to(device)

            loss, acc = model.compute_loss(task_ids, states, actions, rtg, mask)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.get('grad_clip', 1.0))
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            epoch_acc  += acc.item()
            global_step += 1

            if global_step % cfg.get('log_interval', 20) == 0:
                writer.add_scalar('train/loss',     loss.item(),           global_step)
                writer.add_scalar('train/accuracy', acc.item(),            global_step)
                writer.add_scalar('train/lr',       scheduler.get_last_lr()[0], global_step)

        # 平均 epoch 指标
        avg_loss = epoch_loss / len(train_loader)
        avg_acc  = epoch_acc  / len(train_loader)
        elapsed  = time.time() - t0

        # ── 验证 ────────────────────────────────────────────
        val_loss, val_acc = evaluate_tapdt(model, val_loader, device)
        writer.add_scalar('val/loss',     val_loss, epoch)
        writer.add_scalar('val/accuracy', val_acc,  epoch)

        print(f"Epoch {epoch:3d}/{cfg['epochs']} | "
              f"Train Loss: {avg_loss:.4f}  Acc: {avg_acc:.3f} | "
              f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.3f} | "
              f"LR: {scheduler.get_last_lr()[0]:.2e} | "
              f"Time: {elapsed:.1f}s", flush=True)
        epoch_log_records.append({
            'epoch': epoch, 'train_loss': round(avg_loss, 6),
            'train_acc': round(avg_acc, 6), 'val_loss': round(val_loss, 6),
            'val_acc': round(val_acc, 6), 'lr': scheduler.get_last_lr()[0],
        })

        # ── 保存检查点 + Early Stopping ──────────────────────
        # 【Bug修复】patience_counter 现在每个 epoch 都正确计数，
        # 不再仅限 save_interval 倍数 epoch
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            save_checkpoint(
                {'epoch': epoch, 'model_state': model.state_dict(),
                 'optimizer_state': optimizer.state_dict(), 'val_acc': val_acc,
                 'config': cfg},
                os.path.join(args.output_dir, 'tapdt_best.pth')
            )
        else:
            patience_counter += 1

        # 定期保存（每个 save_interval epoch，独立于 best 保存）
        if epoch % cfg.get('save_interval', 10) == 0:
            save_checkpoint(
                {'epoch': epoch, 'model_state': model.state_dict(), 'config': cfg},
                os.path.join(args.output_dir, f'tapdt_epoch{epoch:03d}.pth')
            )

        # ── Early Stopping ───────────────────────────────────
        if patience > 0 and patience_counter >= patience:
            print(f"[train] Early stopping @ Epoch {epoch}（连续 {patience} epoch Val Acc未提升，"
                  f"Best Val Acc: {best_val_acc:.4f}）", flush=True)
            break

    # 保存 epoch 级别 JSON 日志（供 eval_visual.py 自动读取）
    log_path = os.path.join(args.output_dir, 'train_log.json')
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(epoch_log_records, f, indent=2)
    print(f"[train] epoch日志已保存: {log_path}")
    print(f"\n[train] 训练完成，最佳验证准确率: {best_val_acc:.4f}")
    writer.close()
    return model


def evaluate_tapdt(model, val_loader, device):
    """TA-PDT 验证集评估（与 CGDT 共用接口）。"""
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0
    with torch.no_grad():
        for batch in val_loader:
            task_ids = batch['task_id'].to(device)
            states   = batch['states'].to(device)
            actions  = batch['actions'].to(device)
            rtg      = batch['rtg'].to(device)
            mask     = batch['mask'].to(device)
            loss, acc = model.compute_loss(task_ids, states, actions, rtg, mask)
            total_loss += loss.item()
            total_acc  += acc.item()
            n += 1
    return total_loss / max(n, 1), total_acc / max(n, 1)


def evaluate_cgdt(model, val_loader, device):
    """
    CGDT 验证集评估。

    【Bug 修复说明】
    之前 train_cgdt 从未调用此函数，错误地将训练准确率
    当作验证准确率来保存"最佳模型"。现在每个 epoch 后正确评估。
    """
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0
    with torch.no_grad():
        for batch in val_loader:
            task_ids = batch['task_id'].to(device)
            states   = batch['states'].to(device)
            actions  = batch['actions'].to(device)
            rtg      = batch['rtg'].to(device)
            mask     = batch['mask'].to(device)

            # CGDT 的 compute_loss 返回 (total_loss, metrics_dict)
            loss, metrics = model.compute_loss(task_ids, states, actions, rtg, mask)

            total_loss += loss.item()
            # 从 metrics 字典中提取准确率
            acc_keys = [k for k in metrics if 'accuracy' in k]
            if acc_keys:
                total_acc += metrics[acc_keys[0]]
            n += 1

    return total_loss / max(n, 1), total_acc / max(n, 1)


# ============================================================
# 5. CQL 训练循环
# ============================================================

def train_cql(cfg: Dict, args, device: torch.device):
    print("\n" + "=" * 60)
    print("  训练模式: CQL（Conservative Q-Learning）基线")
    print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, 'logs/cql'))

    train_ds, val_ds, stats = build_dataset(
        csv_path=args.csv,
        seq_len=cfg['seq_len'],
        gamma=cfg['gamma'],
        filter_strategy=cfg.get('filter_strategy', 'top_pct'),
        top_pct=cfg.get('top_pct', 1.0),
        val_ratio=cfg['val_ratio'],
    )
    train_loader, val_loader = get_dataloaders(
        train_ds, val_ds, batch_size=cfg['batch_size']
    )

    agent = CQLAgent(
        hidden_dim=cfg['hidden_dim'],
        lr=cfg['lr'],
        gamma=cfg['gamma'],
        cql_alpha=cfg.get('cql_alpha', 1.0),
        tau=cfg.get('tau', 0.005),
        device=str(device),
    )
    print(f"[train] CQL Q-Network 参数量: "
          f"{sum(p.numel() for p in agent.q_net.parameters()):,}")

    max_steps   = cfg.get('max_steps', 100000)
    global_step = 0
    data_iter   = iter(train_loader)

    while global_step < max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch     = next(data_iter)

        metrics = agent.train_step(batch)
        global_step += 1

        if global_step % cfg.get('log_interval', 100) == 0:
            for k, v in metrics.items():
                writer.add_scalar(k, v, global_step)
            print(f"Step {global_step:6d}/{max_steps} | "
                  f"Total: {metrics['cql/total_loss']:.4f}  "
                  f"Bellman: {metrics['cql/bellman_loss']:.4f}  "
                  f"CQL: {metrics['cql/cql_loss']:.4f}")

        if global_step % cfg.get('save_interval', 5000) == 0:
            agent.save(os.path.join(args.output_dir, f'cql_step{global_step:06d}.pth'))

    agent.save(os.path.join(args.output_dir, 'cql_final.pth'))
    writer.close()
    return agent


# ============================================================
# 6. CGDT 训练循环
# ============================================================

def train_cgdt(cfg: Dict, args, device: torch.device):
    mode = cfg.get('cgdt_mode', 'loss_fusion')
    print("\n" + "=" * 60)
    print(f"  训练模式: CGDT（Critic-Guided DT，模式: {mode}）")
    print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, f'logs/cgdt_{mode}'))

    train_ds, val_ds, stats = build_dataset(
        csv_path=args.csv,
        seq_len=cfg['seq_len'],
        gamma=cfg['gamma'],
        filter_strategy=cfg['filter_strategy'],
        top_pct=cfg['top_pct'],
        val_ratio=cfg['val_ratio'],
    )
    train_loader, val_loader = get_dataloaders(
        train_ds, val_ds, batch_size=cfg['batch_size']
    )

    model = build_cgdt(
        mode=mode,
        hidden_dim=cfg['hidden_dim'],
        num_layers=cfg['num_layers'],
        num_heads=cfg['num_heads'],
        ffn_dim=cfg['ffn_dim'],
        seq_len=cfg['seq_len'],
        dropout=cfg['dropout'],
        lambda_critic=cfg.get('lambda_critic', 0.5),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] CGDT 参数量: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'],
                                   weight_decay=cfg.get('weight_decay', 1e-4))
    total_steps = cfg['epochs'] * len(train_loader)
    scheduler   = get_lr_scheduler(optimizer, cfg.get('warmup_steps', 200), total_steps)

    global_step       = 0
    best_val_acc      = 0.0
    patience          = cfg.get('patience', 0)
    patience_counter  = 0
    epoch_log_records = []

    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        t0 = time.time()
        epoch_metrics = {}

        for batch in train_loader:
            task_ids = batch['task_id'].to(device)
            states   = batch['states'].to(device)
            actions  = batch['actions'].to(device)
            rtg      = batch['rtg'].to(device)
            mask     = batch['mask'].to(device)

            loss, metrics = model.compute_loss(task_ids, states, actions, rtg, mask)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.get('grad_clip', 1.0))
            optimizer.step()
            scheduler.step()
            global_step += 1

            for k, v in metrics.items():
                epoch_metrics[k] = epoch_metrics.get(k, 0) + v

            if global_step % cfg.get('log_interval', 20) == 0:
                for k, v in metrics.items():
                    writer.add_scalar(k, v, global_step)

        n = len(train_loader)
        elapsed = time.time() - t0
        acc_key = [k for k in epoch_metrics if 'accuracy' in k][0]
        loss_key = [k for k in epoch_metrics if 'total_loss' in k][0]
        train_acc = epoch_metrics[acc_key] / n
        train_loss = epoch_metrics[loss_key] / n

        # ── 【Bug修复】验证集评估 ──
        # 之前错误地将训练精度当作验证精度，导致"val_acc"虚高
        val_loss, val_acc = evaluate_cgdt(model, val_loader, device)
        writer.add_scalar('val/loss',     val_loss, epoch)
        writer.add_scalar('val/accuracy', val_acc,  epoch)

        print(f"Epoch {epoch:3d}/{cfg['epochs']} | "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.3f} | "
              f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.3f} | "
              f"Time: {elapsed:.1f}s")

        epoch_log_records.append({
            'epoch': epoch,
            'train_loss': round(train_loss, 6),
            'train_acc': round(train_acc, 6),
            'val_loss': round(val_loss, 6),
            'val_acc': round(val_acc, 6),
            'lr': scheduler.get_last_lr()[0],
        })

        # ── 保存最佳模型（基于真实验证准确率）──
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            save_checkpoint(
                {'epoch': epoch, 'model_state': model.state_dict(),
                 'optimizer_state': optimizer.state_dict(), 'val_acc': val_acc,
                 'train_acc': train_acc, 'config': cfg},
                os.path.join(args.output_dir, f'cgdt_{mode}_best.pth')
            )
        else:
            patience_counter += 1

        # 定期保存
        if epoch % cfg.get('save_interval', 10) == 0:
            save_checkpoint(
                {'epoch': epoch, 'model_state': model.state_dict(), 'config': cfg},
                os.path.join(args.output_dir, f'cgdt_{mode}_epoch{epoch:03d}.pth')
            )

        # ── Early Stopping ──
        if patience > 0 and patience_counter >= patience:
            print(f"[train] CGDT Early stopping @ Epoch {epoch} "
                  f"（连续 {patience} epoch Val Acc 未提升，Best: {best_val_acc:.4f}）")
            break

    # 保存 epoch 日志
    log_path = os.path.join(args.output_dir, 'train_log.json')
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(epoch_log_records, f, indent=2)
    print(f"[train] epoch日志已保存: {log_path}")
    print(f"[train] CGDT 训练完成，最佳验证准确率: {best_val_acc:.4f}")
    writer.close()
    return model


# ============================================================
# 7. 主函数
# ============================================================

def main():
    args   = parse_args()
    cfg    = load_config(args)
    device = get_device(args.device)
    set_seed(args.seed)

    print(f"\n[train] 设备: {device}")
    print(f"[train] 数据集: {args.csv}")
    print(f"[train] 输出目录: {args.output_dir}")
    print(f"[train] 超参配置:")
    for k, v in cfg.items():
        print(f"  {k}: {v}")

    # 保存完整配置
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, 'train_config.json'), 'w') as f:
        json.dump(cfg, f, indent=2)

    if args.model == 'tapdt':
        train_tapdt(cfg, args, device)
    elif args.model == 'cql':
        train_cql(cfg, args, device)
    elif args.model == 'cgdt':
        train_cgdt(cfg, args, device)
    else:
        raise ValueError(f"未知模型类型: {args.model}")


if __name__ == '__main__':
    main()
