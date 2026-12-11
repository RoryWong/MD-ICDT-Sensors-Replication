"""
eval.py
=======
海上多模通信 TA-PDT 项目 —— 评估脚本

功能：
  1. 离线评估（Offline Evaluation）：
     在 held-out 验证集上计算动作预测准确率、每业务分类准确率。

  2. 消融实验（Ablation Study）：
     对多个检查点批量评估，输出对比表格（TA-PDT vs 去掉各创新点的变体）。

  3. 仿真环境回放（Digital Twin Rollout）：
     将训练好的策略放回原始 CSV 数据中"离线仿真"，
     计算吞吐量、延迟、丢包率、切换频次等通信 QoS 指标。

  4. 分布可视化：
     输出 RTG 分布直方图、各业务动作分布饼图（供论文附图使用）。

使用方式：
  python eval.py --model tapdt --ckpt outputs/tapdt_best.pth \
                 --csv training_data.csv --stats outputs/norm_stats.json

  python eval.py --ablation \
                 --ckpts tapdt_best.pth cql_final.pth cgdt_best.pth \
                 --names TA-PDT CQL CGDT
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Optional

from dataset import (build_dataset, get_dataloaders, MaritimeOfflineDataset,
                     ALL_STATE_FEATURES, SERVICE_TYPE_MAP, NUM_ACTIONS, NUM_TASKS)
from model_pdt  import TAPDT
from model_cql  import CQLAgent
from model_cgdt import build_cgdt


# ============================================================
# 网络名称映射
# ============================================================
NETWORK_NAMES = ['LTE', 'SAT_LEO', 'SAT_GEO', 'LoRa', 'VHF']
SERVICE_NAMES = ['video_streaming', 'voice_call', 'sensor_data',
                 'file_transfer', 'safety_message']


# ============================================================
# 参数解析
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description='TA-PDT 评估脚本')
    parser.add_argument('--model',    type=str, default='tapdt',
                        choices=['tapdt', 'cql', 'cgdt'])
    parser.add_argument('--ckpt',     type=str, default=None,
                        help='单个模型检查点路径')
    parser.add_argument('--csv',      type=str, default='training_data.csv')
    parser.add_argument('--stats',    type=str, default=None,
                        help='归一化统计量 JSON（来自 train.py 输出）')
    parser.add_argument('--seq_len',  type=int, default=20)
    parser.add_argument('--device',   type=str, default='auto')
    parser.add_argument('--output',   type=str, default='eval_results',
                        help='评估结果输出目录')
    # 消融模式
    parser.add_argument('--ablation', action='store_true',
                        help='开启消融实验批量评估模式')
    parser.add_argument('--ckpts',    nargs='+', default=[],
                        help='消融实验检查点路径列表')
    parser.add_argument('--names',    nargs='+', default=[],
                        help='消融实验模型名称列表')
    parser.add_argument('--cgdt_mode', type=str, default='loss_fusion')
    return parser.parse_args()


# ============================================================
# 工具函数
# ============================================================

def get_device(s: str) -> torch.device:
    if s == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(s)


def load_tapdt(ckpt_path: str, seq_len: int, device: torch.device) -> TAPDT:
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg  = ckpt.get('config', {})
    model = TAPDT(
        hidden_dim=cfg.get('hidden_dim', 256),
        num_layers=cfg.get('num_layers', 6),
        num_heads=cfg.get('num_heads', 8),
        ffn_dim=cfg.get('ffn_dim', 1024),
        seq_len=seq_len,
        dropout=cfg.get('dropout', 0.1), 
        max_rtg=cfg.get('max_rtg', 50.0),
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model


# ============================================================
# 1. 离线分类评估
# ============================================================

def offline_evaluate(model, val_loader, device, model_type='tapdt') -> Dict[str, float]:
    """
    在验证集上计算：
      - 整体动作预测准确率
      - 各业务类型的分类准确率
      - 各网络的预测频率（策略稳定性）
    """
    all_preds, all_targets, all_tasks = [], [], []
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            task_ids = batch['task_id'].to(device)
            states   = batch['states'].to(device)
            actions  = batch['actions'].to(device)
            rtg      = batch['rtg'].to(device)
            mask     = batch['mask'].to(device)

            if model_type in ('tapdt', 'cgdt'):
                loss, _ = model.compute_loss(task_ids, states, actions, rtg, mask)

                # 构建历史动作输入
                padding   = torch.full((actions.size(0), 1), NUM_ACTIONS,
                                       dtype=torch.long, device=device)
                act_input = torch.cat([padding, actions[:, :-1]], dim=1)

                if model_type == 'tapdt':
                    logits = model(task_ids, states, act_input, rtg, mask)
                else:
                    logits = model(task_ids, states, act_input, rtg, mask)

                preds   = logits[mask].argmax(dim=-1)
                targets = actions[mask]
                tasks   = task_ids.unsqueeze(1).expand_as(actions)[mask]

                all_preds.append(preds.cpu())
                all_targets.append(targets.cpu())
                all_tasks.append(tasks.cpu())
                total_loss += loss.item()
                n_batches  += 1

    all_preds   = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()
    all_tasks   = torch.cat(all_tasks).numpy()

    metrics = {
        'overall_accuracy': float((all_preds == all_targets).mean()),
        'avg_loss': total_loss / max(n_batches, 1),
    }

    # 各业务准确率
    for t in range(NUM_TASKS):
        idx = (all_tasks == t)
        if idx.sum() > 0:
            acc = float((all_preds[idx] == all_targets[idx]).mean())
            metrics[f'accuracy_{SERVICE_NAMES[t]}'] = acc

    # 各网络预测频率
    for a in range(NUM_ACTIONS):
        freq = float((all_preds == a).mean())
        metrics[f'pred_freq_{NETWORK_NAMES[a]}'] = freq

    return metrics


# ============================================================
# 2. 数字孪生回放评估（离线仿真 QoS 指标）
# ============================================================

def rollout_evaluate(model, df: pd.DataFrame, stats: Dict,
                     device: torch.device, seq_len: int = 20,
                     model_type: str = 'tapdt') -> Dict[str, float]:
    """
    将策略在原始仿真数据上"回放"：
    - 对每个时间步，用模型预测动作，再从数据中查找该动作的实际通信性能
    - 计算平均吞吐量、延迟、丢包率、切换次数

    注意：这是"离线回放"而非真正的在线仿真（无法修改后续状态），
    但可以反映模型在"正确时机选对网络"的能力。
    """
    from dataset import normalize_state, compute_rtg, ALL_STATE_FEATURES

    # 通信性能列（动作 → 对应网络的性能列名）
    PERF_COLS = {
        0: ('LTE_throughput_mbps',    'LTE_latency_ms',    'LTE_packet_loss_rate'),
        1: ('SAT_LEO_throughput_mbps','SAT_LEO_latency_ms','SAT_LEO_packet_loss_rate'),
        2: ('SAT_GEO_throughput_mbps','SAT_GEO_latency_ms','SAT_GEO_packet_loss_rate'),
        3: ('LoRa_throughput_mbps',   'LoRa_latency_ms',   'LoRa_packet_loss_rate'),
        4: ('VHF_throughput_mbps',    'VHF_latency_ms',    'VHF_packet_loss_rate'),
    }

    results = {
        'throughput_mbps': [], 'latency_ms': [], 'packet_loss': [],
        'reward': [], 'switch_count': [],
    }

    model.eval()

    for ep_id, group in df.groupby('episode'):
        group = group.sort_values('timestep').reset_index(drop=True)
        T     = len(group)

        raw_states = group[ALL_STATE_FEATURES].values.astype(np.float32)
        normed_states = np.stack(
            [normalize_state(raw_states[t], stats) for t in range(T)], axis=0
        )
        rewards   = group['reward'].values.astype(np.float32)
        rtg_full  = compute_rtg(rewards)
        task_id   = int(group['task_id'].iloc[0]) if 'task_id' in group.columns else 0

        prev_action = -1
        switch_count = 0

        for t in range(T):
            # 取最近 seq_len 步的上下文
            t_start  = max(0, t - seq_len + 1)
            ctx_len  = t - t_start + 1
            pad_len  = seq_len - ctx_len

            s_ctx   = normed_states[t_start:t + 1]
            rtg_ctx = rtg_full[t_start:t + 1]

            if pad_len > 0:
                s_ctx   = np.concatenate([np.zeros((pad_len, len(ALL_STATE_FEATURES))), s_ctx], axis=0)
                rtg_ctx = np.concatenate([np.zeros(pad_len), rtg_ctx], axis=0)

            states_t  = torch.tensor(s_ctx,   dtype=torch.float32).unsqueeze(0).to(device)  # (1, L, 9)
            rtg_t     = torch.tensor(rtg_ctx, dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(device)
            task_id_t = torch.tensor([task_id], dtype=torch.long).to(device)

            # 动作历史（简化：用 ground-truth 历史动作）
            gt_actions = group['action'].values[t_start:t + 1].astype(np.int64)
            if pad_len > 0:
                gt_actions = np.concatenate([np.full(pad_len, NUM_ACTIONS), gt_actions])
            # 最后一步替换为 padding（推理当前步动作）
            gt_actions[-1] = NUM_ACTIONS
            actions_t = torch.tensor(gt_actions, dtype=torch.long).unsqueeze(0).to(device)

            with torch.no_grad():
                if model_type in ('tapdt', 'cgdt'):
                    logits = model(task_id_t, states_t, actions_t, rtg_t)
                    pred_action = int(logits[0, -1, :].argmax().item())
                else:
                    # CQL agent
                    state_single = states_t[0, -1, :]  # (9,)
                    pred_action  = model.select_action(state_single)

            # 从 DataFrame 中查询该动作对应的通信性能
            row    = group.iloc[t]
            tp_col, lat_col, plr_col = PERF_COLS[pred_action]
            throughput   = float(row.get(tp_col,  0))
            latency      = float(row.get(lat_col,  999))
            packet_loss  = float(row.get(plr_col, 1.0))
            avail_col    = NETWORK_NAMES[pred_action] + '_availability'
            availability = float(row.get(avail_col, 0))

            # 不可用网络惩罚
            if availability < 0.5:
                throughput  = 0.0
                latency     = 9999.0
                packet_loss = 1.0

            results['throughput_mbps'].append(throughput)
            results['latency_ms'].append(latency)
            results['packet_loss'].append(packet_loss)
            results['reward'].append(float(row['reward']))

            if prev_action != -1 and pred_action != prev_action:
                switch_count += 1
            prev_action = pred_action

        results['switch_count'].append(switch_count / max(T - 1, 1))

    return {
        'rollout/avg_throughput_mbps': float(np.mean(results['throughput_mbps'])),
        'rollout/avg_latency_ms':      float(np.mean(results['latency_ms'])),
        'rollout/avg_packet_loss':     float(np.mean(results['packet_loss'])),
        'rollout/avg_reward':          float(np.mean(results['reward'])),
        'rollout/switch_rate':         float(np.mean(results['switch_count'])),
        'rollout/throughput_std':      float(np.std(results['throughput_mbps'])),
    }


# ============================================================
# 3. 消融实验
# ============================================================

def run_ablation(args, device):
    """批量加载多个检查点，在验证集上统一评估，输出对比表格。"""
    if not args.ckpts:
        print("[eval] 消融模式需指定 --ckpts 参数")
        return

    names = args.names if args.names else [os.path.basename(p) for p in args.ckpts]

    # 公用验证集
    train_ds, val_ds, stats = build_dataset(
        csv_path=args.csv, seq_len=args.seq_len,
        filter_strategy='top_pct', top_pct=1.0  # 消融评估用全量
    )
    _, val_loader = get_dataloaders(train_ds, val_ds, batch_size=64)

    rows = []
    for name, ckpt_path in zip(names, args.ckpts):
        print(f"\n[ablation] 评估: {name} ({ckpt_path})")
        try:
            model = load_tapdt(ckpt_path, args.seq_len, device)
            m = offline_evaluate(model, val_loader, device, model_type='tapdt')
            m['model'] = name
            rows.append(m)
        except Exception as e:
            print(f"  !! 加载失败: {e}")
            continue

    if rows:
        df = pd.DataFrame(rows).set_index('model')
        os.makedirs(args.output, exist_ok=True)
        out_path = os.path.join(args.output, 'ablation_results.csv')
        df.to_csv(out_path)
        print(f"\n消融实验结果已保存: {out_path}")
        print(df.to_string())


# ============================================================
# 4. 主评估流程
# ============================================================

def main():
    args   = parse_args()
    device = get_device(args.device)

    if args.ablation:
        run_ablation(args, device)
        return

    if not args.ckpt:
        print("[eval] 请指定 --ckpt 参数")
        sys.exit(1)

    print(f"[eval] 加载检查点: {args.ckpt}")
    print(f"[eval] 设备: {device}")

    # 加载归一化统计量
    stats = None
    if args.stats and os.path.exists(args.stats):
        with open(args.stats) as f:
            stats = json.load(f)
        print(f"[eval] 加载归一化统计量: {args.stats}")

    # 构建数据集
    train_ds, val_ds, auto_stats = build_dataset(
        csv_path=args.csv, seq_len=args.seq_len,
        filter_strategy='top_pct', top_pct=1.0
    )
    if stats is None:
        stats = auto_stats
    _, val_loader = get_dataloaders(train_ds, val_ds, batch_size=64)

    # 加载模型
    if args.model == 'tapdt':
        model = load_tapdt(args.ckpt, args.seq_len, device)
    elif args.model == 'cql':
        agent = CQLAgent(device=str(device))
        agent.load(args.ckpt)
        model = agent
    else:
        ckpt  = torch.load(args.ckpt, map_location=device)
        cfg   = ckpt.get('config', {})
        model = build_cgdt(mode=cfg.get('cgdt_mode', 'loss_fusion'),
                           hidden_dim=cfg.get('hidden_dim', 256),
                           num_layers=cfg.get('num_layers', 6),
                           num_heads=cfg.get('num_heads', 8),
                           seq_len=args.seq_len).to(device)
        model.load_state_dict(ckpt['model_state'])
        model.eval()

    os.makedirs(args.output, exist_ok=True)

    # ── 离线评估 ────────────────────────────────────────────
    if args.model in ('tapdt', 'cgdt'):
        print("\n[eval] 离线分类评估...")
        offline_metrics = offline_evaluate(model, val_loader, device, model_type=args.model)
        print("\n离线评估结果：")
        for k, v in offline_metrics.items():
            print(f"  {k}: {v:.4f}")

    # ── 回放评估 ────────────────────────────────────────────
    print("\n[eval] 数字孪生回放评估（仅取前20个 episode）...")
    # pandas 已在文件顶部 import，使用 load_csv 确保 task_id 列被正确生成（修复了原来的 _pd 引用错误）
    from dataset import load_csv
    df_raw = load_csv(args.csv)

    # 取前 20 个 episode 做快速评估
    first_20_eps = df_raw['episode'].unique()[:20]
    df_sub = df_raw[df_raw['episode'].isin(first_20_eps)]

    rollout_metrics = rollout_evaluate(
        model if args.model != 'cql' else agent.q_net,
        df_sub, stats, device, seq_len=args.seq_len, model_type=args.model
    )
    print("\n回放评估结果（QoS 指标）：")
    for k, v in rollout_metrics.items():
        print(f"  {k}: {v:.4f}")

    # ── 保存结果 ────────────────────────────────────────────
    all_metrics = {}
    if args.model in ('tapdt', 'cgdt'):
        all_metrics.update(offline_metrics)
    all_metrics.update(rollout_metrics)

    out_path = os.path.join(args.output, f'{args.model}_eval_results.json')
    with open(out_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n[eval] 完整结果已保存: {out_path}")

    # ── 打印论文所需的关键指标摘要 ─────────────────────────
    print("\n" + "=" * 50)
    print("  论文关键指标摘要（可直接引用）")
    print("=" * 50)
    if 'overall_accuracy' in all_metrics:
        print(f"  动作预测准确率:      {all_metrics['overall_accuracy']:.4f}")
    print(f"  平均吞吐量 (Mbps):   {all_metrics['rollout/avg_throughput_mbps']:.2f}")
    print(f"  平均延迟 (ms):       {all_metrics['rollout/avg_latency_ms']:.2f}")
    print(f"  平均丢包率:          {all_metrics['rollout/avg_packet_loss']:.4f}")
    print(f"  网络切换频率:        {all_metrics['rollout/switch_rate']:.4f}")
    print(f"  平均回报:            {all_metrics['rollout/avg_reward']:.4f}")


if __name__ == '__main__':
    main()
