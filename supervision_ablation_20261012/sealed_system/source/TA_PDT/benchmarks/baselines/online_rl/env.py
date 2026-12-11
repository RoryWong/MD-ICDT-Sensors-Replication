"""
env.py — 海上多模通信网络选择的 Gym 环境
=========================================
将仿真数据包装为标准的 Gymnasium 环境，支持在线 RL 训练和评估。

环境类型：Contextual Bandit with Temporal Structure
- 状态转移独立于动作（船舶运动不受选网影响）
- 奖励由预计算的 QoS 数据确定（离线回放模式）
- 支持多业务类型（multi-task）

v2.0 变更:
  - 统一RewardCalculator替代简化版0.4/0.3/0.3公式
  - 切换率改为handovers/total_duration_hours
  - prev_action每episode重置

观测空间:
    Box(9,) — [dist_shore, dist_bs, sea_douglas, speed_kn,
               LTE_snr, SAT_LEO_snr, SAT_GEO_snr, LoRa_snr, VHF_snr]

动作空间:
    Discrete(5) — 0:LTE, 1:SAT_LEO, 2:SAT_GEO, 3:LoRa, 4:VHF

用法:
    from benchmarks.baselines.online_rl.env import MaritimeNetworkEnv
    env = MaritimeNetworkEnv(csv_path='training_data.csv')
    obs, info = env.reset()
    for _ in range(1000):
        action = agent.select_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)
"""

import numpy as np
import pandas as pd
import os, sys
from typing import Dict, Tuple, Optional, Any
from dataclasses import dataclass

# 确保可以导入maritime_sim_V6的RewardCalculator
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
_SIM_DIR = os.path.join(_PROJECT_ROOT, 'maritime_sim_V6')
if _SIM_DIR not in sys.path:
    sys.path.insert(0, _SIM_DIR)

from reward_function import RewardCalculator, ServiceType

# 网络名称
NETWORK_NAMES = ['LTE', 'SAT_LEO', 'SAT_GEO', 'LoRa', 'VHF']
NUM_ACTIONS = 5
STATE_DIM = 9

# 默认步长（秒）
DEFAULT_STEP_S = 2.0

# 状态特征列名（与 dataset.py ALL_STATE_FEATURES 对齐）
STATE_FEATURES = [
    'distance_to_shore_m',
    'distance_to_bs_m',
    'sea_douglas',
    'speed_kn',
    'LTE_snr_db',
    'SAT_LEO_snr_db',
    'SAT_GEO_snr_db',
    'LoRa_snr_db',
    'VHF_snr_db',
]

# QoS 指标列（所有网络通用）
QOS_FIELDS = ['throughput_mbps', 'latency_ms', 'packet_loss_rate', 'rssi_dbm', 'availability']

# service_type映射
_SERVICE_TYPE_MAP = {
    'video_streaming': ServiceType.VIDEO_STREAMING,
    'voice_call': ServiceType.VOICE_CALL,
    'sensor_data': ServiceType.SENSOR_DATA,
    'file_transfer': ServiceType.FILE_TRANSFER,
    'safety_message': ServiceType.SAFETY_MESSAGE,
}


@dataclass
class StepResult:
    """环境单步返回值"""
    state: np.ndarray      # (9,) 归一化状态
    reward: float          # 即时奖励
    action: int             # 所选动作
    info: Dict[str, Any]   # 额外信息


class MaritimeNetworkEnv:
    """
    海上多模通信网络选择 Gym 环境（回放模式）。

    从预生成的仿真 CSV 文件中读取轨迹，按 episode 顺序回放。
    环境本身不做物理仿真，所有信道数据从 CSV 预计算。
    这保证了不同算法之间的公平对比（同一数据、同一评测条件）。

    参数:
        csv_path      : 仿真数据 CSV 文件路径
        service_type  : 固定业务类型（None=按 CSV 中的 service_type 列）
        seed          : 随机种子（控制 episode 顺序）
        reward_scale  : 奖励缩放因子
    """

    def __init__(
        self,
        csv_path: str,
        service_type: Optional[str] = None,
        seed: int = 42,
        reward_scale: float = 1.0,
    ):
        self.csv_path = csv_path
        self.fixed_service_type = service_type
        self.reward_scale = reward_scale

        # 加载数据
        self.df = pd.read_csv(csv_path)
        self._rng = np.random.default_rng(seed)

        # 确保必要列存在
        self._validate_columns()

        # 规范化 service_type
        if 'service_type' not in self.df.columns:
            self.df['service_type'] = 'video_streaming'

        # 按 episode 分组
        self.episodes = sorted(self.df['episode'].unique())
        self._ep_idx = 0
        self._step_idx = 0
        self._current_ep_data = None
        self._current_ep_len = 0
        self._episode_order = None

        # 计算归一化统计量
        self._compute_norm_stats()

    def _validate_columns(self):
        """检查 CSV 是否包含所有必要列。"""
        required = STATE_FEATURES + [f'{n}_{f}' for n in NETWORK_NAMES for f in QOS_FIELDS]
        missing = [c for c in required if c not in self.df.columns]
        if missing:
            # 尝试自动补充缺失列
            for col in missing:
                if '_availability' in col:
                    self.df[col] = 1.0
                elif '_packet_loss_rate' in col:
                    self.df[col] = 0.0
                elif '_throughput_mbps' in col:
                    self.df[col] = 0.0
                elif '_latency_ms' in col:
                    self.df[col] = 9999.0
                elif '_rssi_dbm' in col:
                    self.df[col] = -120.0
                elif '_snr_db' in col:
                    self.df[col] = -20.0
                else:
                    self.df[col] = 0.0
            print(f"[env] 自动填充 {len(missing)} 个缺失列")

    def _compute_norm_stats(self):
        """计算状态归一化的均值/标准差。"""
        self.state_mean = np.zeros(STATE_DIM, dtype=np.float32)
        self.state_std = np.ones(STATE_DIM, dtype=np.float32)

        for i, col in enumerate(STATE_FEATURES):
            if col in self.df.columns:
                vals = self.df[col].values.astype(np.float32)
                self.state_mean[i] = float(np.mean(vals))
                std_val = float(np.std(vals))
                self.state_std[i] = std_val if std_val > 1e-6 else 1.0

    def _normalize_state(self, raw_state: np.ndarray) -> np.ndarray:
        """Z-Score 归一化。"""
        return (raw_state - self.state_mean) / self.state_std

    def _get_state(self, row: pd.Series) -> np.ndarray:
        """从 DataFrame 行提取原始状态向量。"""
        state = np.zeros(STATE_DIM, dtype=np.float32)
        for i, col in enumerate(STATE_FEATURES):
            state[i] = float(row.get(col, 0.0))
        return state

    def _get_qos_for_network(self, row: pd.Series, net_idx: int) -> Dict[str, float]:
        """获取指定网络的 QoS 指标。"""
        net = NETWORK_NAMES[net_idx]
        return {
            'throughput_mbps': float(row.get(f'{net}_throughput_mbps', 0)),
            'latency_ms': float(row.get(f'{net}_latency_ms', 9999)),
            'packet_loss_rate': float(row.get(f'{net}_packet_loss_rate', 1.0)),
            'rssi_dbm': float(row.get(f'{net}_rssi_dbm', -120)),
            'snr_db': float(row.get(f'{net}_snr_db', -20)),
            'availability': float(row.get(f'{net}_availability', 0)) > 0.5,
        }

    def _compute_reward(self, row: pd.Series, action: int) -> float:
        """
        统一奖励计算 — 使用maritime_sim_V6的RewardCalculator。

        v2.0修复: 不再使用简化版0.4/0.3/0.3公式，与训练完全一致。
        """
        net_name = NETWORK_NAMES[action]
        service_type_str = str(row.get('service_type', 'video_streaming'))
        svc_enum = _SERVICE_TYPE_MAP.get(service_type_str, ServiceType.FILE_TRANSFER)

        qos = {
            'throughput_mbps': float(row.get(f'{net_name}_throughput_mbps', 0.0)),
            'latency_ms': float(row.get(f'{net_name}_latency_ms', 9999.0)),
            'packet_loss_rate': float(row.get(f'{net_name}_packet_loss_rate', 1.0)),
            'snr_db': float(row.get(f'{net_name}_snr_db', -20.0)),
            'availability': float(row.get(f'{net_name}_availability', 0.0)) > 0.5,
        }

        calc = RewardCalculator(svc_enum)
        return calc.calculate_reward(qos, network_name=net_name)

    # ── Gym API ────────────────────────────────────────────

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        """
        重置环境到新 episode 的开始。

        返回:
            obs  : (9,) 归一化状态向量
            info : {'service_type': str, 'episode': int, 'step': int}
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # 首次调用时打乱 episode 顺序
        if self._episode_order is None:
            self._episode_order = self._rng.permutation(len(self.episodes)).tolist()

        # 选择下一个 episode
        if self._ep_idx >= len(self._episode_order):
            # 所有 episode 用完，重新 shuffle
            self._episode_order = self._rng.permutation(len(self.episodes)).tolist()
            self._ep_idx = 0

        ep_id = self.episodes[self._episode_order[self._ep_idx]]
        self._current_ep_data = self.df[self.df['episode'] == ep_id].sort_values('timestep')
        self._current_ep_len = len(self._current_ep_data)
        self._step_idx = 0

        row = self._current_ep_data.iloc[0]
        raw_state = self._get_state(row)
        obs = self._normalize_state(raw_state)

        service_type = str(row.get('service_type', 'video_streaming'))

        info = {
            'service_type': service_type,
            'episode': int(ep_id),
            'step': 0,
            'episode_len': self._current_ep_len,
        }

        return obs.astype(np.float32), info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        执行动作并返回下一步观测。

        参数:
            action : 0-4 的网络选择

        返回:
            obs, reward, terminated, truncated, info
        """
        row = self._current_ep_data.iloc[self._step_idx]

        # 计算奖励
        reward = self._compute_reward(row, action)

        # 是否可用（选择不可用网络时有额外惩罚）
        qos = self._get_qos_for_network(row, action)
        if not qos['availability']:
            reward = -1.0

        # 获取 ground truth action（用于后续准确率评估，训练时不用）
        gt_action = int(row['action']) if 'action' in row.index else 0

        # 前进到下一步
        self._step_idx += 1

        terminated = (self._step_idx >= self._current_ep_len)
        truncated = False

        if terminated:
            self._ep_idx += 1
            obs = np.zeros(STATE_DIM, dtype=np.float32)
            next_service_type = str(row.get('service_type', 'video_streaming'))
        else:
            next_row = self._current_ep_data.iloc[self._step_idx]
            raw_state = self._get_state(next_row)
            obs = self._normalize_state(raw_state)
            next_service_type = str(next_row.get('service_type', 'video_streaming'))

        info = {
            'gt_action': gt_action,
            'service_type': next_service_type,
            'chosen_network': NETWORK_NAMES[action],
            'throughput_mbps': qos['throughput_mbps'],
            'latency_ms': qos['latency_ms'],
            'packet_loss_rate': qos['packet_loss_rate'],
            'availability': qos['availability'],
            'episode': int(self._current_ep_data.iloc[0]['episode']),
            'step': self._step_idx,
        }

        return obs.astype(np.float32), reward, terminated, truncated, info

    def seed(self, seed: int = None):
        """设置随机种子。"""
        self._rng = np.random.default_rng(seed)
        self._episode_order = None

    @property
    def total_episodes(self) -> int:
        return len(self.episodes)

    @property
    def total_steps(self) -> int:
        return len(self.df)


# ================================================================
# 用于在线 RL 训练的批量环境（向量化评估）
# ================================================================

class MaritimeBatchEvaluator:
    """
    批量评估器：在全部 episode 上运行策略，返回汇总指标。

    与单步环境不同，这个评估器直接从 DataFrame 批量读取数据，
    大幅加速评估过程。适用于训练过程中的定期评估。
    """

    def __init__(self, csv_path_or_df):
        if isinstance(csv_path_or_df, pd.DataFrame):
            self.df = csv_path_or_df.copy()
        else:
            self.df = pd.read_csv(csv_path_or_df)
        self._compute_norm_stats()

    def _compute_norm_stats(self):
        """计算状态归一化统计量（与 MaritimeNetworkEnv 一致）。"""
        self.state_mean = np.zeros(STATE_DIM, dtype=np.float32)
        self.state_std = np.ones(STATE_DIM, dtype=np.float32)
        for i, col in enumerate(STATE_FEATURES):
            if col in self.df.columns:
                vals = self.df[col].values.astype(np.float32)
                self.state_mean[i] = float(np.mean(vals))
                std_val = float(np.std(vals))
                self.state_std[i] = std_val if std_val > 1e-6 else 1.0

    def _normalize_state(self, raw_state: np.ndarray) -> np.ndarray:
        return (raw_state - self.state_mean) / self.state_std

    def evaluate_episode(
        self,
        policy_fn,  # Callable[[np.ndarray, str], int] — (state, service_type) -> action
        ep_ids: Optional[list] = None,
    ) -> Dict[str, float]:
        """
        在指定 episode 上评估策略。

        v2.0修复:
          - 统一RewardCalculator(P0-2)
          - prev_action每episode重置(P0-3)
          - 切换率=handovers/total_duration_hours(P0-3)

        参数:
            policy_fn: 策略函数，接受 (state_9d, service_type_str) 返回 action 0-4
            ep_ids: 要评估的 episode 列表（None=全部）

        返回:
            评估指标字典
        """
        if ep_ids is None:
            ep_ids = sorted(self.df['episode'].unique())

        all_preds = []
        all_targets = []
        all_svcs = []
        throughputs = []
        latencies = []
        packet_losses = []
        n_switches = 0
        n_valid = 0
        total_reward = 0.0
        total_duration_s = 0.0

        for ep_id in ep_ids:
            group = self.df[self.df['episode'] == ep_id].sort_values('timestep')
            prev_action = None  # P0-3修复: 每episode重置

            T = len(group)
            if T < 1:
                continue
            # 计算本episode时长
            if 'time_s' in group.columns:
                t_vals = group['time_s'].values.astype(float)
                ep_duration = float(t_vals[-1] - t_vals[0]) + DEFAULT_STEP_S
            else:
                ep_duration = T * DEFAULT_STEP_S
            total_duration_s += ep_duration

            for _, row in group.iterrows():
                # 构建状态（归一化）
                raw_state = np.array([float(row.get(c, 0)) for c in STATE_FEATURES], dtype=np.float32)
                state = self._normalize_state(raw_state)
                svc = str(row.get('service_type', 'video_streaming'))

                # 策略决策
                action = policy_fn(state, svc)
                target = int(row['action']) if 'action' in row.index else 0

                all_preds.append(action)
                all_targets.append(target)
                all_svcs.append(svc)

                # QoS
                net = NETWORK_NAMES[action]
                tput = float(row.get(f'{net}_throughput_mbps', 0))
                lat = float(row.get(f'{net}_latency_ms', 9999))
                plr = float(row.get(f'{net}_packet_loss_rate', 1.0))
                avail = float(row.get(f'{net}_availability', 0)) > 0.5

                if not avail:
                    tput, lat, plr = 0.0, 9999.0, 1.0

                throughputs.append(tput)
                latencies.append(lat)
                packet_losses.append(plr)

                # P0-2修复: 使用统一RewardCalculator
                svc_enum = _SERVICE_TYPE_MAP.get(svc, ServiceType.FILE_TRANSFER)
                qos = {
                    'throughput_mbps': tput,
                    'latency_ms': lat,
                    'packet_loss_rate': plr,
                    'snr_db': float(row.get(f'{net}_snr_db', -20.0)),
                    'availability': avail,
                }
                calc = RewardCalculator(svc_enum)
                total_reward += calc.calculate_reward(qos, network_name=net)

                # P0-3修复: prev_action每episode重置
                if prev_action is not None and action != prev_action:
                    n_switches += 1
                prev_action = action
                n_valid += 1

        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)

        # 分业务准确率
        per_svc_acc = {}
        for svc in sorted(set(all_svcs)):
            mask = np.array([s == svc for s in all_svcs])
            if mask.sum() > 0:
                per_svc_acc[svc] = float((all_preds[mask] == all_targets[mask]).mean())

        # P0-3修复: switch_rate = handovers / total_duration_hours
        total_hours = total_duration_s / 3600.0
        switch_per_hour = n_switches / max(total_hours, 1e-6)

        return {
            'overall_accuracy': float((all_preds == all_targets).mean()),
            'per_service_accuracy': per_svc_acc,
            'avg_throughput_mbps': float(np.mean(throughputs)),
            'avg_latency_ms': float(np.mean(latencies)),
            'avg_packet_loss': float(np.mean(packet_losses)),
            'avg_reward': total_reward / max(n_valid, 1),
            'switch_rate': switch_per_hour,
            'n_switches': n_switches,
            'n_valid': n_valid,
            'total_duration_hours': total_hours,
            'n_samples': n_valid,
        }


# ================================================================
# 单元测试
# ================================================================
if __name__ == '__main__':
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else '../training_data.csv'

    # 测试单步环境
    print("=" * 60)
    print("  测试 MaritimeNetworkEnv（单步模式）")
    print("=" * 60)
    env = MaritimeNetworkEnv(csv_path)
    obs, info = env.reset()
    print(f"初始观测: shape={obs.shape}, service_type={info['service_type']}")

    total_reward = 0.0
    for i in range(10):
        action = np.random.randint(0, 5)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        print(f"  Step {i}: action={NETWORK_NAMES[action]}, "
              f"reward={reward:.3f}, terminated={terminated}",
              f"tput={info['throughput_mbps']:.1f}Mbps" if i < 3 else "")
        if terminated:
            break
    print(f"10步总奖励: {total_reward:.3f}")

    # 测试批量评估器
    print(f"\n{'='*60}")
    print("  测试 MaritimeBatchEvaluator（批量模式）")
    print(f"{'='*60}")
    evaluator = MaritimeBatchEvaluator(csv_path)

    def random_policy(state, svc):
        return np.random.randint(0, 5)

    result = evaluator.evaluate_episode(random_policy)
    print(f"随机策略: Acc={result['overall_accuracy']:.4f}, "
          f"Tput={result['avg_throughput_mbps']:.1f}Mbps, "
          f"Reward={result['avg_reward']:.3f}")
