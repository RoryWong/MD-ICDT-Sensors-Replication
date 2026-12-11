#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export Training CSV - 训练专用数据导出模块
Export Clean Training-Ready CSV for Decision Transformer

功能:
1. 从现有仿真数据生成器获取原始数据
2. 过滤掉非数值字段（*_raw, phase, selected_network, timestamp 等）
3. 强制所有 availability 字段为 float (0.0 / 1.0)
4. 将不可用时的极端默认值替换为合理上限（如 latency 上限 5000ms）
5. 确保所有字段均为纯数值（float），满足 DT 的 state ∈ R^d 要求
6. 输出训练专用 CSV 以及数值范围统计报告

设计原则:
- 不修改上游模块（generate_training_data.py, maritime_continuous_simulator.py）
- 仅作为下游清洗 + 导出层
- 输出的 CSV 可直接用于 Decision Transformer 的 DataLoader

输出格式:
  每行 = 一个时间步的纯数值状态向量 + action (int) + reward (float)
  所有列严格为 float/int，无字符串、无 bool、无嵌套结构

作者: Maritime Communication Research
版本: 1.0.0
日期: 2025-01-13
"""

import csv
import argparse
import sys
import math
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional

from maritime_continuous_simulator import ContinuousSimulator
from qos_adapter import QoSAdapter
from reward_function import RewardCalculator, ServiceType
from generate_training_data import TrainingDataGenerator
from state_schema import (
    GLOBAL_STATE_SCHEMA, NETWORK_LABELS, QOS_FIELDS,
    ENV_STATE_FIELDS, DECISION_FIELDS
)


# =============================================================================
# 训练数据 Schema 定义
# =============================================================================

# 需要从训练数据中排除的字段（非数值 / 无训练意义）
EXCLUDED_FIELDS = {
    'phase',              # 字符串，非数值
    'selected_network',   # 字符串，非数值
    # 'episode' 保留: RL 训练需要按 episode 分段, 防止跨航次跳跃
    'timestep',           # 元数据，与 time_s 重复
}

# 需要检查并排除的模式（匹配 *_raw 等字段）
EXCLUDED_PATTERNS = [
    '_raw',               # 嵌套字典/调试信息，不可向量化
    '_ber',               # 某些信道 BER 为 None，且非统一字段
]

# 不可用时的合理默认值上限（避免极端值压缩正常范围）
# 文档建议: latency 不可用时用 5000ms 而不是 1e6
CLAMP_DEFAULTS = {
    'latency_ms': {
        'max': 5000.0,     # 不可用时最大延迟上限
        'replace_above': 5000.0,  # 超过此值的视为不可用，截断
    },
    'snr_db': {
        'min': -30.0,      # SNR 下限（避免极端负值）
        'replace_below': -30.0,
    },
    'rssi_dbm': {
        'min': -160.0,     # RSSI 下限
        'replace_below': -160.0,
    },
}


def build_training_schema() -> List[str]:
    """
    构建训练专用 Schema

    从 GLOBAL_STATE_SCHEMA 中移除非数值字段，只保留可直接喂入
    Decision Transformer 的纯数值列。

    Returns:
        训练专用字段名列表（固定顺序）
    """
    schema = []
    for field in GLOBAL_STATE_SCHEMA:
        # 排除明确指定的字段
        if field in EXCLUDED_FIELDS:
            continue
        # 排除匹配模式的字段
        if any(pattern in field for pattern in EXCLUDED_PATTERNS):
            continue
        schema.append(field)
    return schema


# 模块级常量：训练专用 Schema
TRAINING_SCHEMA: List[str] = build_training_schema()
TRAINING_DIM: int = len(TRAINING_SCHEMA)


# =============================================================================
# 数据清洗函数
# =============================================================================

def clean_value(value: Any) -> float:
    """
    将单个值清洗为纯 float

    处理规则:
    - bool → 0.0 / 1.0
    - None → 0.0
    - np.float64 等 → Python float
    - str → 尝试 float() 转换，失败则 0.0
    - inf / nan → 0.0

    Args:
        value: 原始值

    Returns:
        纯 Python float
    """
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float, np.integer, np.floating)):
        v = float(value)
        if math.isinf(v) or math.isnan(v):
            return 0.0
        return v
    if isinstance(value, str):
        try:
            v = float(value)
            if math.isinf(v) or math.isnan(v):
                return 0.0
            return v
        except (ValueError, TypeError):
            return 0.0
    return 0.0


def clamp_field(field_name: str, value: float) -> float:
    """
    对特定字段的值进行合理范围截断

    防止极端默认值（如 latency=1e6）在归一化时压缩正常值的分布。

    Args:
        field_name: 字段名
        value: 原始值

    Returns:
        截断后的值
    """
    for pattern, rules in CLAMP_DEFAULTS.items():
        if pattern in field_name:
            if 'max' in rules and value > rules['max']:
                return rules['replace_above']
            if 'min' in rules and value < rules['min']:
                return rules['replace_below']
    return value


def clean_row(raw_row: Dict[str, Any]) -> Dict[str, float]:
    """
    清洗一行数据为训练专用格式

    步骤:
    1. 只保留 TRAINING_SCHEMA 中的字段
    2. 所有值转为 float
    3. availability 强制 0.0 / 1.0
    4. 极端值截断

    Args:
        raw_row: 原始数据行

    Returns:
        清洗后的纯数值数据行
    """
    cleaned = {}
    for field in TRAINING_SCHEMA:
        raw_val = raw_row.get(field, 0.0)

        # 转为纯 float
        val = clean_value(raw_val)

        # availability 强制 0.0 / 1.0
        if 'availability' in field:
            val = 1.0 if val > 0.5 else 0.0

        # 极端值截断
        val = clamp_field(field, val)

        cleaned[field] = val

    return cleaned


# =============================================================================
# 数据统计报告
# =============================================================================

def compute_statistics(data: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """
    计算所有字段的统计信息

    用于训练前检查数据质量：
    - 是否存在全常数列
    - 是否存在异常范围
    - min-max 范围用于归一化参考

    Args:
        data: 清洗后的数据列表

    Returns:
        每个字段的统计字典: {field: {min, max, mean, std, zeros_pct}}
    """
    if not data:
        return {}

    stats = {}
    for field in TRAINING_SCHEMA:
        values = [row[field] for row in data]
        arr = np.array(values, dtype=np.float64)
        zeros_pct = float(np.sum(arr == 0.0)) / len(arr) * 100

        stats[field] = {
            'min': float(np.min(arr)),
            'max': float(np.max(arr)),
            'mean': float(np.mean(arr)),
            'std': float(np.std(arr)),
            'zeros_pct': zeros_pct,
        }

    return stats


def print_statistics(stats: Dict[str, Dict[str, float]]):
    """打印数据统计报告"""
    print("\n" + "=" * 90)
    print("训练数据统计报告 (df.describe 等价)")
    print("=" * 90)
    print(f"{'字段':<40s} {'min':>10s} {'max':>10s} {'mean':>10s} {'std':>10s} {'0%':>7s}")
    print("-" * 90)

    # 按类别分组打印
    categories = {
        '环境特征': [f for f in TRAINING_SCHEMA if f in ENV_STATE_FIELDS and f not in EXCLUDED_FIELDS],
        'LTE QoS': [f for f in TRAINING_SCHEMA if f.startswith('LTE_')],
        'SAT_LEO QoS': [f for f in TRAINING_SCHEMA if f.startswith('SAT_LEO_')],
        'SAT_GEO QoS': [f for f in TRAINING_SCHEMA if f.startswith('SAT_GEO_')],
        'LoRa QoS': [f for f in TRAINING_SCHEMA if f.startswith('LoRa_')],
        'VHF QoS': [f for f in TRAINING_SCHEMA if f.startswith('VHF_')],
        '决策/奖励': [f for f in TRAINING_SCHEMA if f in DECISION_FIELDS and f not in EXCLUDED_FIELDS],
    }

    for cat_name, fields in categories.items():
        if not fields:
            continue
        print(f"\n  [{cat_name}]")
        for field in fields:
            s = stats.get(field, {})
            print(f"  {field:<38s} {s.get('min',0):>10.3f} {s.get('max',0):>10.3f} "
                  f"{s.get('mean',0):>10.3f} {s.get('std',0):>10.3f} {s.get('zeros_pct',0):>6.1f}%")

    # 警告: 全常数列
    const_cols = [f for f, s in stats.items() if s['std'] == 0.0]
    if const_cols:
        print(f"\n⚠ 警告: 以下列为全常数（std=0），可能需要检查:")
        for c in const_cols:
            print(f"    {c} = {stats[c]['min']}")

    print("=" * 90)


# =============================================================================
# 主流程：生成 + 清洗 + 导出
# =============================================================================

def generate_training_csv(
    output_path: str = "maritime_channel_trace_train.csv",
    stats_path: Optional[str] = None,
    num_episodes: int = 10,
    duration_per_episode_s: float = 3600,
    step_s: float = 2.0,
    voyages_per_episode: int = 1,
    service_type: ServiceType = ServiceType.DATA,
    epsilon: float = 0.2,
    observation_noise: bool = True,
    random_seed: Optional[int] = None,
    verbose: bool = True,
) -> str:
    """
    端到端生成训练专用 CSV

    流程:
    1. 调用 TrainingDataGenerator 生成原始数据（不修改上游模块）
    2. 清洗每行数据（移除非数值字段、强制类型、截断极值）
    3. 写入训练专用 CSV（固定 Schema）
    4. 输出统计报告

    Args:
        output_path: 输出 CSV 文件路径
        stats_path: 统计报告输出路径（None 则不保存文件，只打印）
        num_episodes: Episode 数量
        duration_per_episode_s: 每 Episode 时长（秒）
        step_s: 时间步长（秒）
        voyages_per_episode: 每 Episode 航次数
        service_type: 业务类型
        epsilon: Epsilon-greedy 探索率
        observation_noise: 是否启用观测噪声
        random_seed: 随机种子
        verbose: 是否打印详细信息

    Returns:
        输出文件路径
    """
    # Step 1: 生成原始数据（使用现有生成器，不修改）
    generator = TrainingDataGenerator(
        service_type=service_type,
        epsilon=epsilon,
        observation_noise=observation_noise,
        random_seed=random_seed,
    )

    raw_data = generator.generate_multiple_episodes(
        num_episodes=num_episodes,
        duration_per_episode_s=duration_per_episode_s,
        step_s=step_s,
        voyages_per_episode=voyages_per_episode,
    )

    if not raw_data:
        print("错误: 未生成任何数据")
        return output_path

    # Step 2: 清洗数据
    if verbose:
        print(f"\n{'='*70}")
        print(f"开始数据清洗 → 训练专用格式")
        print(f"{'='*70}")
        print(f"  原始字段数: {len(raw_data[0].keys())}")
        print(f"  训练字段数: {TRAINING_DIM}")
        print(f"  移除的字段: {sorted(EXCLUDED_FIELDS)}")
        print(f"  移除的模式: {EXCLUDED_PATTERNS}")

    cleaned_data = []
    for row in raw_data:
        cleaned = clean_row(row)
        cleaned_data.append(cleaned)

    # Step 3: 验证清洗结果
    _validate_cleaned_data(cleaned_data, verbose)

    # Step 4: 写入 CSV
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=TRAINING_SCHEMA)
        writer.writeheader()
        writer.writerows(cleaned_data)

    if verbose:
        print(f"\n训练数据已保存到: {output_path}")
        print(f"  维度: ({len(cleaned_data)}, {TRAINING_DIM})")
        print(f"  文件大小: {out.stat().st_size / 1024:.1f} KB")

    # Step 5: 统计报告
    stats = compute_statistics(cleaned_data)
    print_statistics(stats)

    # 保存统计报告
    if stats_path:
        _save_stats(stats, stats_path)

    return output_path


def _validate_cleaned_data(data: List[Dict[str, float]], verbose: bool = True):
    """
    验证清洗后的数据质量
    
    对应修改意见3 修复6: 全面数据质量诊断
    """
    issues = []

    # 检查1: 所有行字段集一致
    schema_set = set(TRAINING_SCHEMA)
    for i, row in enumerate(data):
        if set(row.keys()) != schema_set:
            extra = set(row.keys()) - schema_set
            missing = schema_set - set(row.keys())
            issues.append(f"行 {i}: 字段不匹配 (多余={extra}, 缺失={missing})")
            break

    # 检查2: 无 *_raw 或 *_ber 列
    raw_cols = [f for f in (data[0].keys() if data else []) if '_raw' in f or '_ber' in f]
    if raw_cols:
        issues.append(f"存在 *_raw/*_ber 列: {raw_cols}")

    # 检查3: 所有值为 float/int（全量检查前100行）
    for i, row in enumerate(data[:100]):
        for k, v in row.items():
            if not isinstance(v, (int, float)):
                issues.append(f"行 {i}, 字段 {k}: 类型为 {type(v).__name__}, 值={repr(v)}")

    # 检查4: 无 NaN 或 Inf（全量检查）
    nan_count = 0
    inf_count = 0
    for i, row in enumerate(data):
        for k, v in row.items():
            if isinstance(v, float):
                if math.isnan(v):
                    nan_count += 1
                elif math.isinf(v):
                    inf_count += 1
    if nan_count > 0:
        issues.append(f"存在 {nan_count} 个 NaN 值")
    if inf_count > 0:
        issues.append(f"存在 {inf_count} 个 Inf 值")

    # 检查5: availability 全部为 0.0 或 1.0
    avail_fields = [f for f in TRAINING_SCHEMA if 'availability' in f]
    bad_avail = 0
    for i, row in enumerate(data):
        for af in avail_fields:
            v = row.get(af, -1)
            if v not in (0.0, 1.0):
                bad_avail += 1
    if bad_avail > 0:
        issues.append(f"availability 非 0.0/1.0 的值: {bad_avail} 个")

    # 检查6: latency 无极端值
    latency_fields = [f for f in TRAINING_SCHEMA if 'latency' in f]
    max_lat = CLAMP_DEFAULTS['latency_ms']['max']
    extreme_lat = 0
    for row in data:
        for lf in latency_fields:
            if row.get(lf, 0) > max_lat:
                extreme_lat += 1
    if extreme_lat > 0:
        issues.append(f"latency 超过上限 {max_lat} 的值: {extreme_lat} 个")

    # 检查7: SNR 范围合理 (-140 ~ +60 dB)
    snr_fields = [f for f in TRAINING_SCHEMA if 'snr_db' in f]
    for row in data:
        for sf in snr_fields:
            v = row.get(sf, 0)
            if v < -140 or v > 60:
                issues.append(f"SNR 超出合理范围 [-140, 60]: {sf}={v}")
                break

    # 检查8: throughput 不超过逻辑上限（根据信道带宽和频谱效率推算）
    # LEO: 200MHz * log2(1+SNR) * 0.6 ≈ max ~2000 Mbps
    # LTE: 20MHz * log2(1+SNR) * 0.8 ≈ max ~300 Mbps
    throughput_limits = {
        'LTE_throughput_mbps': 500.0,
        'SAT_LEO_throughput_mbps': 3000.0,
        'SAT_GEO_throughput_mbps': 50.0,
        'LoRa_throughput_mbps': 1.0,
        'VHF_throughput_mbps': 1.0,
    }
    for row in data:
        for tf, limit in throughput_limits.items():
            v = row.get(tf, 0)
            if v > limit:
                issues.append(f"throughput 超过逻辑上限: {tf}={v:.1f} > {limit}")
                break

    if verbose:
        if issues:
            print(f"\n⚠ 数据质量问题 ({len(issues)} 个):")
            for issue in issues[:30]:
                print(f"    {issue}")
        else:
            print(f"\n✓ 数据质量检查全部通过")
            print(f"    - 无 *_raw/*_ber 列")
            print(f"    - 无 NaN / Inf 值")
            print(f"    - availability 统一为 0.0/1.0")
            print(f"    - latency ≤ {max_lat}ms")
            print(f"    - SNR / throughput 在合理范围内")


def _save_stats(stats: Dict[str, Dict[str, float]], path: str):
    """保存统计报告为 CSV"""
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['field', 'min', 'max', 'mean', 'std', 'zeros_pct'])
        for field in TRAINING_SCHEMA:
            s = stats.get(field, {})
            writer.writerow([
                field, s.get('min', 0), s.get('max', 0),
                s.get('mean', 0), s.get('std', 0), s.get('zeros_pct', 0)
            ])
    print(f"\n统计报告已保存到: {path}")


# =============================================================================
# 从已有 CSV 清洗（支持 orchestrator 路径产出的 CSV）
# =============================================================================

def clean_existing_csv(
    input_path: str,
    output_path: str = "maritime_channel_trace_train.csv",
    verbose: bool = True,
) -> str:
    """
    清洗已有的 CSV 文件为训练专用格式

    适用于从 maritime_continuous_simulator.py 的 run_simulator_with_channels()
    直接产出的 CSV（包含 *_raw, *_ber, bool availability 等问题字段）。

    该函数会:
    - 自动检测并排除 *_raw, *_ber 列
    - 排除纯字符串列（phase 等）
    - 强制所有 availability 为 0.0/1.0
    - 截断极端延迟值
    - 将 SAT_ 前缀的字段保留（不拆分 LEO/GEO，因为 orchestrator 路径未拆分）

    Args:
        input_path: 输入 CSV 路径
        output_path: 输出训练 CSV 路径
        verbose: 是否打印详细信息

    Returns:
        输出文件路径
    """
    with open(input_path, 'r') as f:
        reader = csv.DictReader(f)
        input_fields = reader.fieldnames
        raw_rows = list(reader)

    if verbose:
        print(f"\n{'='*70}")
        print(f"清洗已有 CSV: {input_path}")
        print(f"{'='*70}")
        print(f"  原始字段数: {len(input_fields)}")
        print(f"  原始行数: {len(raw_rows)}")

    # 确定要保留的字段（排除非数值字段）
    keep_fields = []
    removed_fields = []
    for field in input_fields:
        # 排除 *_raw, *_ber 模式
        if any(p in field for p in EXCLUDED_PATTERNS):
            removed_fields.append(field)
            continue
        # 排除已知非数值字段
        if field in EXCLUDED_FIELDS:
            removed_fields.append(field)
            continue
        # 排除 'timestamp' (不同于 timestep)
        if field == 'timestamp':
            removed_fields.append(field)
            continue
        # 排除 bs_dynamic_active (bool metadata)
        if field == 'bs_dynamic_active':
            removed_fields.append(field)
            continue
        # 尝试确认是否为数值列（抽样前几行检测）
        sample_values = [raw_rows[i].get(field, '') for i in range(min(5, len(raw_rows)))]
        is_numeric = True
        for sv in sample_values:
            if sv in ('', 'None', 'True', 'False'):
                continue  # 这些可以转换
            try:
                float(sv)
            except (ValueError, TypeError):
                is_numeric = False
                break
        if not is_numeric:
            removed_fields.append(field)
            continue

        keep_fields.append(field)

    if verbose:
        print(f"  保留字段数: {len(keep_fields)}")
        print(f"  移除字段: {removed_fields}")

    # 清洗每行
    cleaned_rows = []
    for raw_row in raw_rows:
        cleaned = {}
        for field in keep_fields:
            raw_val = raw_row.get(field, '0.0')

            # 字符串 → float
            if raw_val in ('None', '', 'nan'):
                val = 0.0
            elif raw_val == 'True':
                val = 1.0
            elif raw_val == 'False':
                val = 0.0
            else:
                try:
                    val = float(raw_val)
                except (ValueError, TypeError):
                    val = 0.0

            # NaN / Inf 处理
            if math.isnan(val) or math.isinf(val):
                val = 0.0

            # availability 强制 0.0/1.0
            if 'availability' in field:
                val = 1.0 if val > 0.5 else 0.0

            # 极端值截断
            val = clamp_field(field, val)

            cleaned[field] = val
        cleaned_rows.append(cleaned)

    # 写入
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keep_fields)
        writer.writeheader()
        writer.writerows(cleaned_rows)

    if verbose:
        print(f"\n训练数据已保存到: {output_path}")
        print(f"  维度: ({len(cleaned_rows)}, {len(keep_fields)})")
        print(f"  文件大小: {out.stat().st_size / 1024:.1f} KB")

    # 统计
    stats = {}
    for field in keep_fields:
        values = [row[field] for row in cleaned_rows]
        arr = np.array(values, dtype=np.float64)
        stats[field] = {
            'min': float(np.min(arr)),
            'max': float(np.max(arr)),
            'mean': float(np.mean(arr)),
            'std': float(np.std(arr)),
            'zeros_pct': float(np.sum(arr == 0.0)) / len(arr) * 100,
        }

    # 打印简化统计
    print(f"\n{'字段':<40s} {'min':>10s} {'max':>10s} {'mean':>10s} {'std':>10s}")
    print("-" * 80)
    for field in keep_fields:
        s = stats[field]
        print(f"{field:<40s} {s['min']:>10.3f} {s['max']:>10.3f} {s['mean']:>10.3f} {s['std']:>10.3f}")

    return output_path


# =============================================================================
# CLI 入口
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='生成训练专用 CSV（纯数值、固定维度、DT 可用）',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    subparsers = parser.add_subparsers(dest='command', help='操作模式')

    # 子命令 1: 从仿真生成
    gen_parser = subparsers.add_parser('generate', help='从仿真器生成训练数据')
    gen_parser.add_argument('--output', '-o', type=str, default='maritime_channel_trace_train.csv',
                           help='输出训练 CSV 路径')
    gen_parser.add_argument('--stats', type=str, default=None,
                           help='统计报告输出路径（CSV 格式）')
    gen_parser.add_argument('--episodes', '-n', type=int, default=10,
                           help='Episode 数量')
    gen_parser.add_argument('--duration', '-d', type=float, default=3600,
                           help='每 Episode 时长（秒）')
    gen_parser.add_argument('--step', '-s', type=float, default=2.0,
                           help='时间步长（秒）')
    gen_parser.add_argument('--voyages', '-v', type=int, default=1,
                           help='每 Episode 航次数')
    gen_parser.add_argument('--service', type=str, default='data',
                           choices=['video', 'voice', 'data'],
                           help='业务类型')
    gen_parser.add_argument('--epsilon', '-e', type=float, default=0.2,
                           help='Epsilon-greedy 探索率')
    gen_parser.add_argument('--no-noise', action='store_true',
                           help='禁用观测噪声')
    gen_parser.add_argument('--seed', type=int, default=None,
                           help='随机种子')

    # 子命令 2: 清洗已有 CSV
    clean_parser = subparsers.add_parser('clean', help='清洗已有 CSV 为训练格式')
    clean_parser.add_argument('--input', '-i', type=str, required=True,
                             help='输入 CSV 路径')
    clean_parser.add_argument('--output', '-o', type=str, default='maritime_channel_trace_train.csv',
                             help='输出训练 CSV 路径')

    args = parser.parse_args()

    if args.command == 'generate':
        service_map = {
            'video': ServiceType.VIDEO,
            'voice': ServiceType.VOICE,
            'data': ServiceType.DATA,
        }
        generate_training_csv(
            output_path=args.output,
            stats_path=args.stats,
            num_episodes=args.episodes,
            duration_per_episode_s=args.duration,
            step_s=args.step,
            voyages_per_episode=args.voyages,
            service_type=service_map[args.service],
            epsilon=args.epsilon,
            observation_noise=not args.no_noise,
            random_seed=args.seed,
        )

    elif args.command == 'clean':
        clean_existing_csv(
            input_path=args.input,
            output_path=args.output,
        )

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
