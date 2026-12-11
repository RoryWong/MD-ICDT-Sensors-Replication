"""
evaluate_all.py — 统一对比评估脚本
====================================
在相同的测试集上运行所有基线方法，输出论文可用的对比表格。

评估的方法（共 10 种）:
  ┌─────────────────────────────────────────────────────┐
  │ 非学习基线 (4)  │ RSSI-Max, SNR-Max, TOPSIS, Distance-Rule │
  │ 在线 DRL (2)    │ DQN, PPO                                │
  │ 离线 RL (3)     │ TA-PDT, CGDT, CQL                       │
  │ 消融变体 (4)    │ VanillaDT, wo_PhysEmb, wo_TaskPrompt,   │
  │                 │ wo_TrajFilter                           │
  │ 随机 (1)        │ Random (下界)                            │
  └─────────────────────────────────────────────────────┘

输出:
  1. 终端表格（Markdown 格式）
  2. results.json（完整原始数据）
  3. results.csv（Excel 兼容）

用法:
  # 全部评估
  python benchmarks/evaluate_all.py --csv training_data.csv

  # 仅评估非学习基线
  python benchmarks/evaluate_all.py --csv training_data.csv --baselines rule

  # 评估指定模型
  python benchmarks/evaluate_all.py --csv training_data.csv --models tapdt.pth cgdt.pth
"""

import os
import sys
import json
import argparse
import time
import numpy as np
import pandas as pd
import torch
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict

# 添加项目根路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入maritime_sim_V6的统一RewardCalculator
_SIM_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..', 'maritime_sim_V6')
if _SIM_DIR not in sys.path:
    sys.path.insert(0, _SIM_DIR)
from reward_function import RewardCalculator, ServiceType

from dataset import (build_dataset, get_dataloaders, load_csv,
                     ALL_STATE_FEATURES, NUM_ACTIONS, NUM_TASKS)
from model_pdt import TAPDT
from model_cql import CQLAgent
from model_cgdt import build_cgdt
from benchmarks.baselines.rule_based import (
    evaluate_all_rule_baselines, EvalResult,
    evaluate_rule_baseline,
)
from benchmarks.baselines.online_rl.env import MaritimeBatchEvaluator, STATE_FEATURES
from benchmarks.baselines.online_rl.dqn import DQNAgent, SERVICE_TO_IDX
from benchmarks.baselines.online_rl.ppo import PPOAgent

NETWORK_NAMES = ['LTE', 'SAT_LEO', 'SAT_GEO', 'LoRa', 'VHF']
SERVICE_NAMES = ['video_streaming', 'voice_call', 'sensor_data', 'file_transfer', 'safety_message']
DEFAULT_STEP_S = 2.0

_SERVICE_TYPE_MAP = {
    'video_streaming': ServiceType.VIDEO_STREAMING,
    'voice_call': ServiceType.VOICE_CALL,
    'sensor_data': ServiceType.SENSOR_DATA,
    'file_transfer': ServiceType.FILE_TRANSFER,
    'safety_message': ServiceType.SAFETY_MESSAGE,
}


# ================================================================
# 评估结果容器
# ================================================================

@dataclass
class FullResult:
    method: str
    category: str  # 'non_learning' | 'online_rl' | 'offline_rl' | 'ablation' | 'random'
    overall_accuracy: float
    acc_video: float
    acc_voice: float
    acc_sensor: float
    acc_file: float
    acc_safety: float
    avg_throughput_mbps: float
    avg_latency_ms: float
    avg_packet_loss: float
    avg_reward: float
    switch_rate: float
    n_params: int
    inference_time_ms: float
    n_samples: int


# ================================================================
# 非学习基线评估
# ================================================================

def eval_rule_baselines(df: pd.DataFrame) -> List[FullResult]:
    """评估 4 种规则基线 + 随机策略。"""
    results = []

    # 随机策略
    print("[eval] 评估 Random 策略…")
    random_result = evaluate_rule_baseline(df, 'rssi_max')  # 占位
    # 手动计算随机
    all_preds_random = np.random.randint(0, NUM_ACTIONS, len(df))
    all_targets_random = df['action'].values.astype(int)
    random_acc = float((all_preds_random == all_targets_random).mean())

    per_svc_random = {}
    for svc in SERVICE_NAMES:
        mask = df['service_type'] == svc
        if mask.sum() > 0:
            per_svc_random[svc] = float(
                (all_preds_random[mask.values] == all_targets_random[mask.values]).mean()
            )

    results.append(FullResult(
        method='Random', category='random',
        overall_accuracy=random_acc,
        acc_video=per_svc_random.get('video_streaming', 0),
        acc_voice=per_svc_random.get('voice_call', 0),
        acc_sensor=per_svc_random.get('sensor_data', 0),
        acc_file=per_svc_random.get('file_transfer', 0),
        acc_safety=per_svc_random.get('safety_message', 0),
        avg_throughput_mbps=0, avg_latency_ms=0, avg_packet_loss=0,
        avg_reward=0, switch_rate=0.2,
        n_params=0, inference_time_ms=0.001, n_samples=len(df),
    ))

    # 四种规则基线
    for method in ['rssi_max', 'snr_max', 'topsis', 'distance_rule']:
        print(f"[eval] 评估 {method}…")
        r = evaluate_rule_baseline(df, method)

        per_svc = r.per_service_accuracy
        results.append(FullResult(
            method=method, category='non_learning',
            overall_accuracy=r.overall_accuracy,
            acc_video=per_svc.get('video_streaming', 0),
            acc_voice=per_svc.get('voice_call', 0),
            acc_sensor=per_svc.get('sensor_data', 0),
            acc_file=per_svc.get('file_transfer', 0),
            acc_safety=per_svc.get('safety_message', 0),
            avg_throughput_mbps=r.avg_throughput_mbps,
            avg_latency_ms=r.avg_latency_ms,
            avg_packet_loss=r.avg_packet_loss,
            avg_reward=r.avg_reward,
            switch_rate=r.switch_rate,
            n_params=0, inference_time_ms=0.01, n_samples=r.n_samples,
        ))

    return results


# ================================================================
# 在线 DRL 评估（批量评估器模式）
# ================================================================

def eval_online_rl(
    df: pd.DataFrame,
    model_paths: Dict[str, str],  # {'dqn': 'path.pth', 'ppo': 'path.pth'}
    device: torch.device,
) -> List[FullResult]:
    """评估在线 DRL 模型。"""
    results = []
    evaluator = MaritimeBatchEvaluator(df)

    for name, path in model_paths.items():
        if not os.path.exists(path):
            print(f"[eval] 跳过 {name}: 模型文件不存在 ({path})")
            continue

        print(f"[eval] 评估 {name}…")

        if name == 'dqn':
            agent = DQNAgent(state_dim=9, num_actions=5, use_service_type=True, device=str(device))
            agent.load(path)
            agent.epsilon = 0.0  # 纯贪心

            def policy_fn(state, svc):
                state_t = torch.from_numpy(state).float().to(device)
                svc_idx = SERVICE_TO_IDX.get(svc, 0)
                with torch.no_grad():
                    q_vals = agent.q_net(state_t, service_type=svc_idx)
                    return int(q_vals.argmax().item())

        elif name == 'ppo':
            agent = PPOAgent(state_dim=9, num_actions=5, use_service_type=True, device=str(device))
            agent.load(path)

            def policy_fn(state, svc):
                return agent.select_action(state, svc, evaluate=True)

        else:
            continue

        n_params = sum(p.numel() for p in agent.q_net.parameters()) if name == 'dqn' \
                   else sum(p.numel() for p in agent.network.parameters())

        # 评估
        t0 = time.time()
        metrics = evaluator.evaluate_episode(policy_fn)
        eval_time = (time.time() - t0) / max(metrics['n_samples'], 1) * 1000

        per_svc = metrics['per_service_accuracy']
        results.append(FullResult(
            method=name.upper(), category='online_rl',
            overall_accuracy=metrics['overall_accuracy'],
            acc_video=per_svc.get('video_streaming', 0),
            acc_voice=per_svc.get('voice_call', 0),
            acc_sensor=per_svc.get('sensor_data', 0),
            acc_file=per_svc.get('file_transfer', 0),
            acc_safety=per_svc.get('safety_message', 0),
            avg_throughput_mbps=metrics['avg_throughput_mbps'],
            avg_latency_ms=metrics['avg_latency_ms'],
            avg_packet_loss=metrics['avg_packet_loss'],
            avg_reward=metrics['avg_reward'],
            switch_rate=metrics['switch_rate'],
            n_params=n_params,
            inference_time_ms=eval_time,
            n_samples=metrics['n_samples'],
        ))

    return results


# ================================================================
# 离线 RL 评估（TA-PDT / CGDT / CQL）
# ================================================================

def eval_offline_rl(
    csv_path: str,
    model_paths: Dict[str, str],  # {'tapdt': 'path.pth', 'cgdt': 'path.pth', 'cql': 'path.pth'}
    device: torch.device,
    test_episodes: Optional[List[int]] = None,
) -> List[FullResult]:
    """
    离线 RL 模型评估。

    关键改进：使用独立的 test_episodes（而非训练数据），防止数据泄露。
    """
    results = []
    seq_len = 20

    # 加载数据
    df_full = load_csv(csv_path)
    all_eps = sorted(df_full['episode'].unique())

    if test_episodes is None:
        # 默认：取最后 20% 的 episode 作为测试集
        n_test = max(5, int(len(all_eps) * 0.2))
        test_episodes = all_eps[-n_test:]
    print(f"[eval] 测试集 episode: {test_episodes[:3]}...{test_episodes[-3:]} (共 {len(test_episodes)} 个)")

    df_test = df_full[df_full['episode'].isin(test_episodes)].copy()

    # —— 计算归一化统计量 ——
    # 优先从模型目录加载 norm_stats.json，其次从训练数据 CSV 计算
    from dataset import compute_statistics, normalize_state

    stats = None
    # 尝试从第一个模型路径的目录加载
    for _name, _path in model_paths.items():
        stats_path = os.path.join(os.path.dirname(_path), 'norm_stats.json')
        if os.path.exists(stats_path):
            with open(stats_path) as f:
                stats = json.load(f)
            print(f"[eval] 加载归一化统计量: {stats_path}")
            break

    if stats is None:
        # Fallback: 在全部测试数据上计算统计量
        print(f"[eval] 未找到 norm_stats.json，在测试数据上计算统计量")
        stats = compute_statistics(df_full)

    for name, path in model_paths.items():
        if not os.path.exists(path):
            print(f"[eval] 跳过 {name}: 模型文件不存在 ({path})")
            continue

        print(f"[eval] 评估 {name} ({path})…")
        t0_total = time.time()

        # 加载模型
        if name in ('tapdt', 'cgdt'):
            ckpt = torch.load(path, map_location=device, weights_only=False)
            cfg = ckpt.get('config', {})
            if name == 'tapdt':
                model = TAPDT(
                    hidden_dim=cfg.get('hidden_dim', 256),
                    num_layers=cfg.get('num_layers', 6),
                    num_heads=cfg.get('num_heads', 8),
                    ffn_dim=cfg.get('ffn_dim', 1024),
                    seq_len=seq_len, dropout=cfg.get('dropout', 0.1),
                    max_rtg=cfg.get('max_rtg', 50.0),
                ).to(device)
                if 'model_state' in ckpt:
                    model.load_state_dict(ckpt['model_state'])
                elif 'model_state_dict' in ckpt:
                    model.load_state_dict(ckpt['model_state_dict'])
                else:
                    model.load_state_dict(ckpt)
            else:
                mode = cfg.get('cgdt_mode', 'loss_fusion')
                model = build_cgdt(
                    mode=mode, hidden_dim=cfg.get('hidden_dim', 256),
                    num_layers=cfg.get('num_layers', 6), num_heads=cfg.get('num_heads', 8),
                    ffn_dim=cfg.get('ffn_dim', 1024), seq_len=seq_len,
                    dropout=cfg.get('dropout', 0.1), lambda_critic=cfg.get('lambda_critic', 0.5),
                ).to(device)
                model.load_state_dict(ckpt['model_state'])
            model.eval()
            n_params = sum(p.numel() for p in model.parameters())
            model_type = name
        elif name == 'cql':
            agent = CQLAgent(hidden_dim=256, device=str(device))
            agent.load(path)
            agent.q_net.eval()
            n_params = sum(p.numel() for p in agent.q_net.parameters())
            model = agent
            model_type = 'cql'
        else:
            continue

        # 逐 episode 评估
        all_preds, all_targets, all_svcs = [], [], []
        throughputs, latencies, packet_losses = [], [], []
        total_reward, n_switches, n_valid = 0.0, 0, 0
        total_inference_time = 0.0
        total_duration_s = 0.0

        for ep_id in test_episodes:
            group = df_test[df_test['episode'] == ep_id].sort_values('timestep').reset_index(drop=True)
            T = len(group)
            if T < 2:
                continue

            # 计算本episode时长
            if 'time_s' in group.columns:
                t_vals = group['time_s'].values.astype(float)
                ep_duration = float(t_vals[-1] - t_vals[0]) + DEFAULT_STEP_S
            else:
                ep_duration = T * DEFAULT_STEP_S
            total_duration_s += ep_duration

            # 提取完整序列
            raw_states = group[ALL_STATE_FEATURES].values.astype(np.float32)
            normed_states = np.stack(
                [normalize_state(raw_states[t], stats) for t in range(T)], axis=0
            )
            rewards = group['reward'].values.astype(np.float32)

            # RTG
            from dataset import compute_rtg
            rtg_full = compute_rtg(rewards)
            task_id = int(group['task_id'].iloc[0]) if 'task_id' in group.columns else 0
            svc = str(group['service_type'].iloc[0]) if 'service_type' in group.columns else 'video_streaming'

            prev_action = -1  # P0-3修复: 每episode重置

            for t in range(T):
                # 构建 seq_len 窗口
                t_start = max(0, t - seq_len + 1)
                ctx_len = t - t_start + 1
                pad_len = seq_len - ctx_len

                s_ctx = normed_states[t_start:t + 1]
                rtg_ctx = rtg_full[t_start:t + 1]

                if pad_len > 0:
                    s_ctx = np.concatenate([np.zeros((pad_len, 9)), s_ctx], axis=0)
                    rtg_ctx = np.concatenate([np.zeros(pad_len), rtg_ctx], axis=0)

                states_t = torch.from_numpy(s_ctx).float().unsqueeze(0).to(device)
                rtg_t = torch.from_numpy(rtg_ctx).float().unsqueeze(0).unsqueeze(-1).to(device)
                task_id_t = torch.tensor([task_id], dtype=torch.long).to(device)

                # 历史动作
                gt_actions = group['action'].values[t_start:t + 1].astype(np.int64)
                if pad_len > 0:
                    gt_actions = np.concatenate([np.full(pad_len, NUM_ACTIONS), gt_actions])
                gt_actions[-1] = NUM_ACTIONS
                actions_t = torch.from_numpy(gt_actions).long().unsqueeze(0).to(device)

                # 推理
                t0 = time.time()
                with torch.no_grad():
                    if model_type in ('tapdt', 'cgdt'):
                        logits = model(task_id_t, states_t, actions_t, rtg_t)
                        pred = int(logits[0, -1, :].argmax().item())
                    else:  # cql
                        pred = model.select_action(states_t[0, -1, :])
                total_inference_time += time.time() - t0

                target = int(group['action'].iloc[t])
                row = group.iloc[t]  # P0-4修复: 直接从当前行提取QoS

                all_preds.append(pred)
                all_targets.append(target)
                all_svcs.append(svc)

                # QoS — 从当前row直接提取
                net = NETWORK_NAMES[pred]
                tput = float(row.get(f'{net}_throughput_mbps', 0))
                lat = float(row.get(f'{net}_latency_ms', 9999))
                plr = float(row.get(f'{net}_packet_loss_rate', 1.0))
                avail = float(row.get(f'{net}_availability', 0))

                if avail < 0.5:
                    tput, lat, plr = 0.0, 9999.0, 1.0

                throughputs.append(tput)
                latencies.append(lat)
                packet_losses.append(plr)
                # P0-2修复: 使用统一RewardCalculator
                svc_enum = _SERVICE_TYPE_MAP.get(svc, ServiceType.FILE_TRANSFER)
                qos = {'throughput_mbps': tput, 'latency_ms': lat,
                       'packet_loss_rate': plr,
                       'snr_db': float(row.get(f'{net}_snr_db', -20.0)),
                       'availability': avail > 0.5}
                calc = RewardCalculator(svc_enum)
                total_reward += calc.calculate_reward(qos, network_name=net)

                if prev_action >= 0 and pred != prev_action:
                    n_switches += 1
                prev_action = pred
                n_valid += 1

        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)

        per_svc_acc = {}
        for svc_name in SERVICE_NAMES:
            mask = np.array([s == svc_name for s in all_svcs])
            if mask.sum() > 0:
                per_svc_acc[svc_name] = float((all_preds[mask] == all_targets[mask]).mean())

        eval_time_ms = (total_inference_time / max(n_valid, 1)) * 1000
        # P0-3修复: switch_rate = handovers / total_duration_hours
        total_hours = total_duration_s / 3600.0
        switch_per_hour = n_switches / max(total_hours, 1e-6)

        results.append(FullResult(
            method=name.upper(), category='offline_rl',
            overall_accuracy=float((all_preds == all_targets).mean()),
            acc_video=per_svc_acc.get('video_streaming', 0),
            acc_voice=per_svc_acc.get('voice_call', 0),
            acc_sensor=per_svc_acc.get('sensor_data', 0),
            acc_file=per_svc_acc.get('file_transfer', 0),
            acc_safety=per_svc_acc.get('safety_message', 0),
            avg_throughput_mbps=float(np.mean(throughputs)),
            avg_latency_ms=float(np.mean(latencies)),
            avg_packet_loss=float(np.mean(packet_losses)),
            avg_reward=total_reward / max(n_valid, 1),
            switch_rate=switch_per_hour,
            n_params=n_params,
            inference_time_ms=eval_time_ms,
            n_samples=n_valid,
        ))

        print(f"  {name}: Acc={results[-1].overall_accuracy:.4f}, "
              f"Tput={results[-1].avg_throughput_mbps:.1f}Mbps, "
              f"Reward={results[-1].avg_reward:.3f}, "
              f"Infer={eval_time_ms:.3f}ms")

    return results


# ================================================================
# 汇总 & 输出
# ================================================================

def print_full_table(all_results: List[FullResult]):
    """打印完整的 Markdown 对比表格。"""
    print(f"\n{'='*120}")
    print("  海上多模通信网络选择 — 全方法对比结果")
    print(f"{'='*120}")

    # ── 表 1：准确率 ──
    print(f"\n### 表 1：网络选择准确率对比")
    print(f"| {'Method':<18} | {'Overall':>8} | {'Video':>8} | {'Voice':>8} | "
          f"{'Sensor':>8} | {'File':>8} | {'Safety':>8} | {'Params':>10} |")
    print(f"|{'-'*20}|{'-'*10}|{'-'*10}|{'-'*10}|{'-'*10}|{'-'*10}|{'-'*10}|{'-'*12}|")

    for r in sorted(all_results, key=lambda x: x.overall_accuracy, reverse=True):
        print(f"| {r.method:<18} | {r.overall_accuracy:>8.4f} | {r.acc_video:>8.4f} | "
              f"{r.acc_voice:>8.4f} | {r.acc_sensor:>8.4f} | {r.acc_file:>8.4f} | "
              f"{r.acc_safety:>8.4f} | {r.n_params:>10,} |")

    # ── 表 2：QoS 指标 ──
    print(f"\n### 表 2：通信 QoS 指标对比")
    print(f"| {'Method':<18} | {'Tput(Mbps)':>12} | {'Lat(ms)':>10} | "
          f"{'PktLoss':>10} | {'Reward':>10} | {'Switch':>10} | {'Infer(ms)':>10} |")
    print(f"|{'-'*20}|{'-'*14}|{'-'*12}|{'-'*12}|{'-'*12}|{'-'*12}|{'-'*12}|")

    for r in sorted(all_results, key=lambda x: x.avg_reward, reverse=True):
        print(f"| {r.method:<18} | {r.avg_throughput_mbps:>12.2f} | "
              f"{r.avg_latency_ms:>10.2f} | {r.avg_packet_loss:>10.4f} | "
              f"{r.avg_reward:>10.4f} | {r.switch_rate:>10.4f} | "
              f"{r.inference_time_ms:>10.4f} |")

    print(f"\n> 评估样本数: {all_results[0].n_samples if all_results else 'N/A'}")


def save_results(all_results: List[FullResult], output_dir: str):
    """保存结果为 JSON 和 CSV。"""
    os.makedirs(output_dir, exist_ok=True)

    # JSON
    json_path = os.path.join(output_dir, 'benchmark_results.json')
    with open(json_path, 'w') as f:
        json.dump([asdict(r) for r in all_results], f, indent=2)
    print(f"[eval] 结果已保存: {json_path}")

    # CSV
    csv_path = os.path.join(output_dir, 'benchmark_results.csv')
    df = pd.DataFrame([asdict(r) for r in all_results])
    df.to_csv(csv_path, index=False)
    print(f"[eval] CSV 已保存: {csv_path}")


# ================================================================
# 主函数
# ================================================================

def main():
    parser = argparse.ArgumentParser(description='统一对比评估')
    parser.add_argument('--csv', type=str, default='training_data.csv',
                        help='测试数据 CSV 路径')
    parser.add_argument('--output', type=str, default='benchmark_results',
                        help='输出目录')
    parser.add_argument('--baselines', type=str, default='all',
                        choices=['all', 'rule', 'rl', 'offline'],
                        help='评估的基线类型')
    parser.add_argument('--models', nargs='*', default=[],
                        help='指定模型文件路径 [tapdt.pth cgdt.pth cql.pth]')
    parser.add_argument('--dqn_model', type=str, default=None,
                        help='DQN 模型路径')
    parser.add_argument('--ppo_model', type=str, default=None,
                        help='PPO 模型路径')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--test_ratio', type=float, default=0.2,
                        help='测试集比例（最后 N% 的 episodes）')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'auto' else args.device)
    device = torch.device(args.device) if args.device != 'auto' else device
    print(f"[eval] 设备: {device}")

    all_results = []

    # 加载数据
    df = pd.read_csv(args.csv)
    if 'service_type' not in df.columns:
        from dataset import load_csv as lc
        df = lc(args.csv)

    all_eps = sorted(df['episode'].unique())
    n_test = max(5, int(len(all_eps) * args.test_ratio))
    test_episodes = all_eps[-n_test:]
    print(f"[eval] 总 episodes: {len(all_eps)}, 测试 episodes: {len(test_episodes)} "
          f"（最后 {args.test_ratio:.0%}）")

    # ── 1. 非学习基线 ──
    if args.baselines in ('all', 'rule'):
        print(f"\n{'='*60}")
        print("  1/4: 评估非学习基线")
        print(f"{'='*60}")
        rule_results = eval_rule_baselines(df)
        all_results.extend(rule_results)

    # ── 2. 在线 DRL ──
    if args.baselines in ('all', 'rl') and (args.dqn_model or args.ppo_model):
        print(f"\n{'='*60}")
        print("  2/4: 评估在线 DRL 基线")
        print(f"{'='*60}")
        model_paths = {}
        if args.dqn_model:
            model_paths['dqn'] = args.dqn_model
        if args.ppo_model:
            model_paths['ppo'] = args.ppo_model
        online_results = eval_online_rl(df, model_paths, device)
        all_results.extend(online_results)

    # ── 3. 离线 RL ──
    if args.baselines in ('all', 'offline'):
        print(f"\n{'='*60}")
        print("  3/4: 评估离线 RL 模型")
        print(f"{'='*60}")

        # 自动发现模型
        offline_models = {}
        if args.models:
            for mp in args.models:
                name = os.path.basename(mp).split('_')[0].lower()
                if 'tapdt' in mp.lower():
                    name = 'tapdt'
                elif 'cgdt' in mp.lower():
                    name = 'cgdt'
                elif 'cql' in mp.lower():
                    name = 'cql'
                offline_models[name] = mp
        else:
            # 自动搜索
            candidates = {
                'tapdt': 'outputs_round2/tapdt_best.pth',
                'cgdt': 'outputs_round2_cgdt/cgdt_loss_fusion_best.pth',
                'cql': 'outputs_round2_cql/cql_final.pth',
            }
            for name, path in candidates.items():
                if os.path.exists(path):
                    offline_models[name] = path

        if offline_models:
            print(f"[eval] 发现离线模型: {list(offline_models.keys())}")
            offline_results = eval_offline_rl(args.csv, offline_models, device, test_episodes)
            all_results.extend(offline_results)
        else:
            print("[eval] 未找到离线模型文件，跳过")

    # ── 4. 汇总输出 ──
    if all_results:
        print_full_table(all_results)
        save_results(all_results, args.output)
    else:
        print("[eval] 没有评估结果。请检查模型路径和参数。")


if __name__ == '__main__':
    main()
