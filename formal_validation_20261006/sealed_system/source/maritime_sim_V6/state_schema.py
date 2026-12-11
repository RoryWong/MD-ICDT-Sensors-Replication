#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
State Schema - 全局状态空间定义
Global State Space Schema Definition

功能:
1. 显式定义状态空间维度和字段集合
2. 为所有 adapter 提供标准字段定义
3. 为 CSV 输出提供固定 schema
4. 确保 Decision Transformer 训练数据的结构一致性

设计原则:
- 维度 d 固定且显式声明
- 每个 index 语义固定
- 所有样本结构一致
- St ∈ R^d，其中 d = len(GLOBAL_STATE_SCHEMA)

论文表达:
  S_t = [s_t^env, s_t^LTE, s_t^LEO, s_t^GEO, s_t^LoRa, s_t^VHF]
  其中:
    s_t^env = [distance_to_shore_m, distance_to_bs_m, sea_douglas, speed_kn, heading_deg, lat, lon]
    s_t^LTE = [snr_db, throughput_mbps, latency_ms, packet_loss_rate, rssi_dbm, availability]
    s_t^LEO = [snr_db, throughput_mbps, latency_ms, packet_loss_rate, rssi_dbm, availability]
    ...

作者: Maritime Communication Research
版本: 2.1.0
日期: 2025-01-12
"""

from typing import List, Dict, Any

# =============================================================================
# 每个 adapter 必须返回的标准字段集合
# =============================================================================

# 每种通信方式的 adapter 必须输出的字段及其含义
ADAPTER_REQUIRED_FIELDS = {
    'snr_db': 'Signal-to-Noise Ratio (dB)',
    'throughput_mbps': 'Throughput (Mbps)',
    'latency_ms': 'One-way latency (ms)',
    'packet_loss_rate': 'Packet loss rate (0-1)',
    'rssi_dbm': 'Received Signal Strength Indicator (dBm)',
    'availability': 'Channel availability (bool → 1/0)',
}

# 各通信方式不可用时的默认值
# 这些值代表"完全不可用"的物理含义
ADAPTER_DEFAULTS = {
    'LTE': {
        'snr_db': -20.0,
        'throughput_mbps': 0.0,
        'latency_ms': 5000.0,
        'packet_loss_rate': 1.0,
        'rssi_dbm': -150.0,
        'availability': 0.0,
    },
    'SAT_LEO': {
        'snr_db': -20.0,
        'throughput_mbps': 0.0,
        'latency_ms': 5000.0,
        'packet_loss_rate': 1.0,
        'rssi_dbm': -150.0,
        'availability': 0.0,
    },
    'SAT_GEO': {
        'snr_db': -20.0,
        'throughput_mbps': 0.0,
        'latency_ms': 5000.0,
        'packet_loss_rate': 1.0,
        'rssi_dbm': -150.0,
        'availability': 0.0,
    },
    'LoRa': {
        'snr_db': -20.0,
        'throughput_mbps': 0.0,
        'latency_ms': 5000.0,
        'packet_loss_rate': 1.0,
        'rssi_dbm': -150.0,
        'availability': 0.0,
    },
    'VHF': {
        'snr_db': -20.0,
        'throughput_mbps': 0.0,
        'latency_ms': 5000.0,
        'packet_loss_rate': 1.0,
        'rssi_dbm': -150.0,
        'availability': 0.0,
    },
}

# =============================================================================
# 全局状态空间 Schema（固定顺序、固定维度）
# =============================================================================

# 环境/航行状态字段
ENV_STATE_FIELDS = [
    'episode',
    'timestep',
    'time_s',
    'lat',
    'lon',
    'phase',
    'distance_to_shore_m',
    'distance_to_bs_m',
    'sea_douglas',
    'speed_kn',
    'heading_deg',
]

# 通信网络标签（固定顺序）
NETWORK_LABELS = ['LTE', 'SAT_LEO', 'SAT_GEO', 'LoRa', 'VHF']

# 每个通信网络的 QoS 指标字段（固定顺序）
QOS_FIELDS = ['snr_db', 'throughput_mbps', 'latency_ms', 'packet_loss_rate', 'rssi_dbm', 'availability']

# 决策与奖励字段
DECISION_FIELDS = [
    'action',
    'selected_network',
    'reward',
    'selected_throughput_mbps',
    'selected_latency_ms',
    'selected_packet_loss',
    'selected_availability',
]

# =============================================================================
# 生成完整的全局 Schema
# =============================================================================

def build_global_schema() -> List[str]:
    """
    构建完整的全局状态空间 Schema

    返回固定顺序的字段名列表，用于:
    - CSV 的 fieldnames
    - Decision Transformer 的状态维度定义
    - 数据对齐和验证

    Returns:
        固定顺序的字段名列表
    """
    schema = []

    # 1. 环境状态
    schema.extend(ENV_STATE_FIELDS)

    # 2. 各通信网络的 QoS 指标（按固定顺序展开）
    for net_label in NETWORK_LABELS:
        for qos_field in QOS_FIELDS:
            schema.append(f"{net_label}_{qos_field}")

    # 3. 决策和奖励
    schema.extend(DECISION_FIELDS)

    return schema


# 全局固定 Schema（模块级常量，导入即用）
GLOBAL_STATE_SCHEMA: List[str] = build_global_schema()

# 状态空间维度
STATE_DIM: int = len(GLOBAL_STATE_SCHEMA)

# 纯数值状态字段（排除 phase, selected_network 等分类字段）
NUMERIC_STATE_FIELDS: List[str] = [
    f for f in GLOBAL_STATE_SCHEMA
    if f not in ('phase', 'selected_network', 'episode')
]

# DT 输入需要的特征字段（纯数值，不含元数据和决策字段）
DT_FEATURE_FIELDS: List[str] = [
    f for f in GLOBAL_STATE_SCHEMA
    if f not in ENV_STATE_FIELDS and f not in DECISION_FIELDS
]

DT_FEATURE_DIM: int = len(DT_FEATURE_FIELDS)


# =============================================================================
# 数据对齐和验证工具函数
# =============================================================================

def align_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    将一行数据对齐到全局 Schema

    对于 Schema 中存在但 row 中缺失的字段，用默认值 0.0 填充。
    确保输出的 key 集合和顺序与 GLOBAL_STATE_SCHEMA 完全一致。

    Args:
        row: 原始数据行（可能字段不完整）

    Returns:
        对齐后的数据行（字段完整且有序）
    """
    aligned = {}
    for key in GLOBAL_STATE_SCHEMA:
        aligned[key] = row.get(key, 0.0)
    return aligned


def validate_row(row: Dict[str, Any], strict: bool = True) -> bool:
    """
    验证一行数据是否符合全局 Schema

    Args:
        row: 数据行
        strict: 严格模式下，row 中不允许出现 Schema 之外的字段

    Returns:
        是否通过验证

    Raises:
        ValueError: 验证失败时抛出，包含详细错误信息
    """
    row_keys = set(row.keys())
    schema_keys = set(GLOBAL_STATE_SCHEMA)

    # 检查是否有缺失字段
    missing = schema_keys - row_keys
    if missing:
        raise ValueError(f"缺失字段: {sorted(missing)}")

    # 严格模式：不允许多余字段
    if strict:
        extra = row_keys - schema_keys
        if extra:
            raise ValueError(f"未知字段（不在 Schema 中）: {sorted(extra)}")

    return True


def validate_adapter_output(network_label: str, output: Dict[str, Any]) -> bool:
    """
    验证单个 adapter 的输出是否包含所有必需字段

    Args:
        network_label: 通信网络标签（如 'LTE', 'SAT_LEO'）
        output: adapter 的输出字典

    Returns:
        是否通过验证

    Raises:
        ValueError: 验证失败时抛出
    """
    required = set(ADAPTER_REQUIRED_FIELDS.keys())
    actual = set(output.keys())

    missing = required - actual
    if missing:
        raise ValueError(
            f"Adapter [{network_label}] 输出缺失必需字段: {sorted(missing)}. "
            f"必须包含: {sorted(required)}"
        )

    return True


def get_adapter_defaults(network_label: str) -> Dict[str, Any]:
    """
    获取指定通信网络的默认值

    Args:
        network_label: 通信网络标签

    Returns:
        默认值字典
    """
    return dict(ADAPTER_DEFAULTS.get(network_label, {
        'snr_db': -20.0,
        'throughput_mbps': 0.0,
        'latency_ms': 5000.0,
        'packet_loss_rate': 1.0,
        'rssi_dbm': -150.0,
        'availability': 0.0,
    }))


# =============================================================================
# 打印 Schema 信息（用于调试和文档）
# =============================================================================

def print_schema_info():
    """打印 Schema 的详细信息"""
    print("=" * 70)
    print("全局状态空间 Schema")
    print("=" * 70)
    print(f"\n总字段数: {STATE_DIM}")
    print(f"DT 特征维度: {DT_FEATURE_DIM}")

    print(f"\n--- 环境状态字段 ({len(ENV_STATE_FIELDS)}) ---")
    for f in ENV_STATE_FIELDS:
        print(f"  {f}")

    print(f"\n--- 通信网络 QoS 字段 ({len(NETWORK_LABELS)} × {len(QOS_FIELDS)} = {len(NETWORK_LABELS) * len(QOS_FIELDS)}) ---")
    for net in NETWORK_LABELS:
        fields = [f"{net}_{q}" for q in QOS_FIELDS]
        print(f"  {net}: {fields}")

    print(f"\n--- 决策与奖励字段 ({len(DECISION_FIELDS)}) ---")
    for f in DECISION_FIELDS:
        print(f"  {f}")

    print(f"\n--- 完整 Schema ---")
    for i, f in enumerate(GLOBAL_STATE_SCHEMA):
        print(f"  [{i:2d}] {f}")
    print("=" * 70)


if __name__ == "__main__":
    print_schema_info()
