"""
rule_based.py — 规则/启发式网络选择基线
==========================================
四种非学习基线方法，用于论文对比实验：

1. RSSI-Max      : 选择接收信号强度最强的网络
2. SNR-Max       : 选择信噪比最高的网络
3. TOPSIS        : 多属性决策（综合考虑 throughput/latency/packet_loss/cost）
4. Distance-Rule : 基于距离的分段规则选网

用法：
    from benchmarks.baselines.rule_based import evaluate_rule_baselines
    results = evaluate_rule_baselines(csv_path)

v2.0 变更:
  - 修复P0-4: QoS直接从row提取，不再用重置后局部索引回查全局DataFrame
  - 统一奖励: 使用maritime_sim_V6的RewardCalculator，不再用简化版0.4/0.3/0.3
  - 修复切换单位: switch_count / total_duration_hours，prev_action每episode重置
"""

import numpy as np
import pandas as pd
import os, sys
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

# 确保可以导入maritime_sim_V6的RewardCalculator
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
_SIM_DIR = os.path.join(_PROJECT_ROOT, 'maritime_sim_V6')
if _SIM_DIR not in sys.path:
    sys.path.insert(0, _SIM_DIR)

from reward_function import RewardCalculator, ServiceType

# 网络索引与名称
NETWORK_NAMES = ['LTE', 'SAT_LEO', 'SAT_GEO', 'LoRa', 'VHF']
NUM_ACTIONS = 5

# 默认步长（秒），用于计算切换/小时
DEFAULT_STEP_S = 2.0

# 各网络的相对成本（与 reward_function.py 对齐）
NETWORK_COST = {
    'LTE': 0.40, 'SAT_LEO': 0.75, 'SAT_GEO': 0.90, 'LoRa': 0.10, 'VHF': 0.05
}

# 各网络的典型带宽 (Mbps) — 用于 TOPSIS 归一化
NETWORK_MAX_THROUGHPUT = {
    'LTE': 300, 'SAT_LEO': 220, 'SAT_GEO': 0.5, 'LoRa': 0.05, 'VHF': 0.01
}

# 各网络的典型延迟 (ms)
NETWORK_TYPICAL_LATENCY = {
    'LTE': 30, 'SAT_LEO': 40, 'SAT_GEO': 550, 'LoRa': 200, 'VHF': 100
}

# service_type字符串到ServiceType枚举的映射
_SERVICE_TYPE_MAP = {
    'video_streaming': ServiceType.VIDEO_STREAMING,
    'voice_call': ServiceType.VOICE_CALL,
    'sensor_data': ServiceType.SENSOR_DATA,
    'file_transfer': ServiceType.FILE_TRANSFER,
    'safety_message': ServiceType.SAFETY_MESSAGE,
}


# ================================================================
# 基线 1：RSSI-Max — 选择接收信号最强的网络
# ================================================================

def select_rssi_max(rssi_values: Dict[str, float]) -> int:
    """选择 RSSI 最高的网络索引。"""
    best_net = max(rssi_values, key=rssi_values.get)
    return NETWORK_NAMES.index(best_net)


# ================================================================
# 基线 2：SNR-Max — 选择信噪比最高的网络
# ================================================================

def select_snr_max(snr_values: Dict[str, float]) -> int:
    """选择 SNR 最高的网络索引。"""
    best_net = max(snr_values, key=snr_values.get)
    return NETWORK_NAMES.index(best_net)


# ================================================================
# 基线 3：TOPSIS — 多属性决策
# ================================================================

def select_topsis(
    snr: Dict[str, float],
    throughput: Dict[str, float],
    latency: Dict[str, float],
    packet_loss: Dict[str, float],
    service_type: str = 'video_streaming',
) -> int:
    """
    TOPSIS (Technique for Order Preference by Similarity to Ideal Solution).

    考虑的准则（4 个）:
      - SNR (效益型，越大越好)
      - Throughput (效益型，越大越好)
      - Latency (成本型，越小越好)
      - Packet Loss Rate (成本型，越小越好)
      - Cost (成本型，越小越好)

    权重根据业务类型动态调整。
    """
    # 业务相关权重
    WEIGHTS = {
        'video_streaming': [0.10, 0.40, 0.25, 0.15, 0.10],  # SNR, Tput, Lat, PLR, Cost
        'voice_call':      [0.10, 0.10, 0.40, 0.25, 0.15],
        'sensor_data':     [0.30, 0.05, 0.05, 0.15, 0.45],
        'file_transfer':   [0.05, 0.50, 0.05, 0.25, 0.15],
        'safety_message':  [0.10, 0.05, 0.15, 0.50, 0.20],
    }
    w = np.array(WEIGHTS.get(service_type, WEIGHTS['video_streaming']), dtype=np.float64)

    # 构建决策矩阵 (5 网络 × 5 准则)
    X = np.zeros((NUM_ACTIONS, 5), dtype=np.float64)
    for i, net in enumerate(NETWORK_NAMES):
        X[i, 0] = snr.get(net, -999)
        X[i, 1] = throughput.get(net, 0)
        X[i, 2] = latency.get(net, 9999)
        X[i, 3] = packet_loss.get(net, 1.0)
        X[i, 4] = NETWORK_COST[net]

    # 处理 unavailable 网络（SNR 极低时视为不可用）
    for i, net in enumerate(NETWORK_NAMES):
        if snr.get(net, -999) < -50 or throughput.get(net, 0) <= 0:
            X[i, :] = np.nan  # 标记为不可用

    # 归一化（向量归一化）
    norms = np.sqrt(np.nansum(X ** 2, axis=0))
    norms[norms == 0] = 1.0
    R = X / norms

    # 加权归一化矩阵
    V = R * w

    # 正理想解 A+（效益型取 max，成本型取 min）
    A_plus = np.zeros(5)
    A_minus = np.zeros(5)
    benefit_idx = [0, 1]  # SNR, Throughput
    cost_idx = [2, 3, 4]  # Latency, PLR, Cost

    for j in benefit_idx:
        A_plus[j] = np.nanmax(V[:, j])
        A_minus[j] = np.nanmin(V[:, j])
    for j in cost_idx:
        A_plus[j] = np.nanmin(V[:, j])
        A_minus[j] = np.nanmax(V[:, j])

    # 计算各方案到正/负理想解的距离
    D_plus = np.sqrt(np.nansum((V - A_plus) ** 2, axis=1))
    D_minus = np.sqrt(np.nansum((V - A_minus) ** 2, axis=1))

    # 贴近度
    C = D_minus / (D_plus + D_minus + 1e-10)

    # 处理全 NaN 行（不可用网络）
    C[np.isnan(C)] = -1.0

    return int(np.argmax(C))


# ================================================================
# 基线 4：Distance-Rule — 基于距离的分段规则
# ================================================================

def select_distance_rule(
    distance_to_shore_m: float,
    distance_to_bs_m: float,
    service_type: str = 'video_streaming',
    avail: Optional[Dict[str, bool]] = None,
) -> int:
    """
    基于距离和业务类型的规则选网。

    规则:
    - safety_message / sensor_data → 优先 VHF / LoRa
    - < 15km 近岸 → 优先 LTE
    - 15-50km 中距 → 优先 SAT_LEO
    - > 50km 远海 → 优先 SAT_GEO
    """
    if avail is None:
        avail = {n: True for n in NETWORK_NAMES}

    # 特殊业务：安全消息强制 VHF
    if service_type == 'safety_message':
        if avail.get('VHF', False):
            return NETWORK_NAMES.index('VHF')

    # 传感数据优先 LoRa
    if service_type == 'sensor_data':
        if avail.get('LoRa', False):
            return NETWORK_NAMES.index('LoRa')
        if avail.get('VHF', False):
            return NETWORK_NAMES.index('VHF')

    d_km = distance_to_shore_m / 1000.0

    if d_km < 15:
        # 近岸：LTE 最佳，备选 LoRa/VHF
        if avail.get('LTE', False):
            return NETWORK_NAMES.index('LTE')
        if avail.get('LoRa', False):
            return NETWORK_NAMES.index('LoRa')
        if avail.get('VHF', False):
            return NETWORK_NAMES.index('VHF')
    elif d_km < 50:
        # 中距离：LEO 最佳，备选 LTE/GEO
        if avail.get('SAT_LEO', False):
            return NETWORK_NAMES.index('SAT_LEO')
        if avail.get('LTE', False):
            return NETWORK_NAMES.index('LTE')
        if avail.get('SAT_GEO', False):
            return NETWORK_NAMES.index('SAT_GEO')
    else:
        # 远海：GEO 唯一选择
        if avail.get('SAT_GEO', False):
            return NETWORK_NAMES.index('SAT_GEO')
        if avail.get('SAT_LEO', False):
            return NETWORK_NAMES.index('SAT_LEO')

    # Fallback: 随便选一个可用的
    for net in NETWORK_NAMES:
        if avail.get(net, False):
            return NETWORK_NAMES.index(net)
    return 0  # 默认 LTE


# ================================================================
# 批量评估接口
# ================================================================

@dataclass
class EvalResult:
    """单次评估结果"""
    overall_accuracy: float
    per_service_accuracy: Dict[str, float]
    action_distribution: Dict[str, float]
    avg_throughput_mbps: float
    avg_latency_ms: float
    avg_packet_loss: float
    avg_reward: float
    switch_rate: float
    n_samples: int


def _extract_qos_from_row(row: pd.Series) -> Dict[str, Dict[str, float]]:
    """从 DataFrame 的一行(Series)中直接提取所有网络的 QoS 指标。

    P0-4修复: 不再使用局部索引回查全局DataFrame，直接从row读取。
    """
    qos = {}
    for net in NETWORK_NAMES:
        qos[net] = {
            'snr_db': float(row.get(f'{net}_snr_db', -20.0)),
            'throughput_mbps': float(row.get(f'{net}_throughput_mbps', 0.0)),
            'latency_ms': float(row.get(f'{net}_latency_ms', 9999.0)),
            'packet_loss_rate': float(row.get(f'{net}_packet_loss_rate', 1.0)),
            'rssi_dbm': float(row.get(f'{net}_rssi_dbm', -120.0)),
            'availability': float(row.get(f'{net}_availability', 0.0)),
        }
    return qos


def _compute_unified_reward(row: pd.Series, action: int) -> float:
    """使用统一的RewardCalculator计算奖励（与训练完全一致）。

    P0-2修复: 不再使用简化版0.4/0.3/0.3公式。
    """
    net_name = NETWORK_NAMES[action]
    service_type_str = str(row.get('service_type', 'video_streaming'))
    svc_enum = _SERVICE_TYPE_MAP.get(service_type_str, ServiceType.FILE_TRANSFER)

    # 构建qos字典
    qos = {
        'throughput_mbps': float(row.get(f'{net_name}_throughput_mbps', 0.0)),
        'latency_ms': float(row.get(f'{net_name}_latency_ms', 9999.0)),
        'packet_loss_rate': float(row.get(f'{net_name}_packet_loss_rate', 1.0)),
        'snr_db': float(row.get(f'{net_name}_snr_db', -20.0)),
        'availability': float(row.get(f'{net_name}_availability', 0.0)) > 0.5,
    }

    calc = RewardCalculator(svc_enum)
    return calc.calculate_reward(qos, network_name=net_name)


def _compute_total_duration_hours(episode_groups: list) -> float:
    """从episode分组计算总时长（小时）。

    优先使用time_s列，回退到step_count * DEFAULT_STEP_S。
    """
    total_seconds = 0.0
    for group in episode_groups:
        T = len(group)
        if T < 1:
            continue
        if 'time_s' in group.columns:
            t_vals = group['time_s'].values.astype(float)
            total_seconds += float(t_vals[-1] - t_vals[0] + (t_vals[1] - t_vals[0] if T > 1 else DEFAULT_STEP_S))
        else:
            total_seconds += T * DEFAULT_STEP_S
    return total_seconds / 3600.0


def evaluate_rule_baseline(
    df: pd.DataFrame,
    method: str = 'rssi_max',
) -> EvalResult:
    """
    在整个数据集上评估一个规则基线。

    v2.0修复:
      - QoS直接从row提取(P0-4)
      - 统一RewardCalculator(P0-2)
      - 切换率=handovers/total_hours，prev_action每episode重置(P0-3)

    参数:
        df: 包含仿真数据的 DataFrame
        method: 'rssi_max' | 'snr_max' | 'topsis' | 'distance_rule'

    返回:
        EvalResult 包含所有评估指标
    """
    predictions = []
    targets = []
    service_types = []
    throughputs = []
    latencies = []
    packet_losses = []
    rewards = []

    n_switches = 0
    n_valid = 0
    episode_groups = []

    for ep_id, group in df.groupby('episode'):
        group = group.sort_values('timestep').reset_index(drop=True)
        episode_groups.append(group)

        prev_action = None  # P0-3修复: 每个episode开头重置

        for t in range(len(group)):
            row = group.iloc[t]

            # P0-4修复: 直接从row提取QoS，不用局部索引回查全局df
            qos_dict = _extract_qos_from_row(row)

            # 提取各指标
            snr_vals = {n: qos_dict[n]['snr_db'] for n in NETWORK_NAMES}
            rssi_vals = {n: qos_dict[n]['rssi_dbm'] for n in NETWORK_NAMES}
            tput_vals = {n: qos_dict[n]['throughput_mbps'] for n in NETWORK_NAMES}
            lat_vals = {n: qos_dict[n]['latency_ms'] for n in NETWORK_NAMES}
            plr_vals = {n: qos_dict[n]['packet_loss_rate'] for n in NETWORK_NAMES}
            avail_vals = {n: qos_dict[n]['availability'] > 0.5 for n in NETWORK_NAMES}

            service_type = str(row.get('service_type', 'video_streaming'))
            distance_shore = float(row.get('distance_to_shore_m', 0))
            distance_bs = float(row.get('distance_to_bs_m', 0))

            # 按方法选网
            if method == 'rssi_max':
                pred = select_rssi_max(rssi_vals)
            elif method == 'snr_max':
                pred = select_snr_max(snr_vals)
            elif method == 'topsis':
                pred = select_topsis(snr_vals, tput_vals, lat_vals, plr_vals, service_type)
            elif method == 'distance_rule':
                pred = select_distance_rule(distance_shore, distance_bs, service_type, avail_vals)
            else:
                raise ValueError(f"未知方法: {method}")

            # Ground truth
            target = int(row['action'])

            predictions.append(pred)
            targets.append(target)
            service_types.append(service_type)

            # 获取所选网络的 QoS
            chosen_net = NETWORK_NAMES[pred]
            tput = tput_vals.get(chosen_net, 0)
            lat = lat_vals.get(chosen_net, 9999)
            plr = plr_vals.get(chosen_net, 1.0)

            if not avail_vals.get(chosen_net, False):
                tput, lat, plr = 0.0, 9999.0, 1.0

            throughputs.append(tput)
            latencies.append(lat)
            packet_losses.append(plr)

            # P0-2修复: 使用统一RewardCalculator计算奖励
            reward = _compute_unified_reward(row, pred)
            rewards.append(reward)

            # 切换统计 (prev_action已每episode重置)
            if prev_action is not None and pred != prev_action:
                n_switches += 1
            prev_action = pred
            n_valid += 1

    predictions = np.array(predictions)
    targets = np.array(targets)

    overall_acc = float((predictions == targets).mean())

    # 分业务准确率
    per_svc_acc = {}
    for svc in sorted(set(service_types)):
        mask = np.array([s == svc for s in service_types])
        if mask.sum() > 0:
            per_svc_acc[svc] = float((predictions[mask] == targets[mask]).mean())

    # 动作分布
    action_dist = {}
    for a in range(NUM_ACTIONS):
        action_dist[NETWORK_NAMES[a]] = float((predictions == a).mean())

    # P0-3修复: switch_rate = handovers / total_duration_hours
    total_hours = _compute_total_duration_hours(episode_groups)
    switch_per_hour = n_switches / max(total_hours, 1e-6)

    return EvalResult(
        overall_accuracy=overall_acc,
        per_service_accuracy=per_svc_acc,
        action_distribution=action_dist,
        avg_throughput_mbps=float(np.mean(throughputs)),
        avg_latency_ms=float(np.mean(latencies)),
        avg_packet_loss=float(np.mean(packet_losses)),
        avg_reward=float(np.mean(rewards)),
        switch_rate=switch_per_hour,
        n_samples=n_valid,
    )


def evaluate_all_rule_baselines(csv_path: str) -> Dict[str, EvalResult]:
    """评估全部 4 种规则基线。"""
    print(f"[rule_baselines] 加载数据: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"[rule_baselines] 数据规模: {len(df)} 行, {df['episode'].nunique()} episodes")

    results = {}
    for method in ['rssi_max', 'snr_max', 'topsis', 'distance_rule']:
        print(f"\n{'='*60}")
        print(f"  评估: {method}")
        print(f"{'='*60}")
        result = evaluate_rule_baseline(df, method)
        results[method] = result

        print(f"  准确率: {result.overall_accuracy:.4f} ({result.overall_accuracy*100:.2f}%)")
        print(f"  平均吞吐: {result.avg_throughput_mbps:.2f} Mbps")
        print(f"  平均延迟: {result.avg_latency_ms:.2f} ms")
        print(f"  平均丢包: {result.avg_packet_loss:.4f}")
        print(f"  平均奖励: {result.avg_reward:.4f}")
        print(f"  切换频率: {result.switch_rate:.4f}")
        print(f"  分业务准确率:")
        for svc, acc in result.per_service_accuracy.items():
            print(f"    {svc}: {acc:.4f}")

    return results


# ================================================================
# CLI 入口
# ================================================================
if __name__ == '__main__':
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else '../training_data.csv'
    results = evaluate_all_rule_baselines(csv_path)

    # 打印汇总对比
    print(f"\n{'='*80}")
    print("  规则基线汇总对比")
    print(f"{'='*80}")
    print(f"{'Method':<18} {'Acc':>8} {'Tput':>8} {'Lat':>8} {'PLR':>8} {'Reward':>8} {'Switch':>8}")
    print(f"{'-'*66}")
    for name, r in results.items():
        print(f"{name:<18} {r.overall_accuracy:>8.4f} {r.avg_throughput_mbps:>8.1f} "
              f"{r.avg_latency_ms:>8.1f} {r.avg_packet_loss:>8.4f} "
              f"{r.avg_reward:>8.4f} {r.switch_rate:>8.4f}")
