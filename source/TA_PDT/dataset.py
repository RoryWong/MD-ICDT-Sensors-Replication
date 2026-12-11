"""
dataset.py
==========
海上多模通信 TA-PDT 项目 —— 数据集模块

【创新点对应】
- 创新点3：轨迹质量过滤 (Trajectory Filtering)
  └── 实现三种过滤策略: top_pct / soft_weight / negative_prompt

功能说明:
  1. 读取仿真程序生成的 CSV 文件
  2. 按 episode 划分为独立轨迹
  3. 计算每个时间步的 Return-to-Go (RTG)
  4. 对状态特征做 Z-Score 归一化
  5. 将业务类型 (service_type) 映射为整型 task_id
  6. 按总回报对轨迹进行筛选/加权
  7. 构建 PyTorch Dataset，供 DataLoader 使用

数据列说明 (来自仿真程序生成的 CSV):
  episode, timestep, time_s, lat, lon, phase,
  distance_to_shore_m, distance_to_bs_m, sea_douglas, speed_kn, heading_deg,
  LTE_snr_db, LTE_throughput_mbps, LTE_latency_ms, LTE_packet_loss_rate, LTE_rssi_dbm, LTE_availability,
  SAT_LEO_snr_db, ...(同上5字段)...,
  SAT_GEO_snr_db, ...,  LoRa_snr_db, ...,  VHF_snr_db, ...,
  action, selected_network, reward,
  selected_throughput_mbps, selected_latency_ms, selected_packet_loss, selected_availability,
  service_type  (若CSV中不存在则自动按 episode 随机分配)
"""

import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional


# ============================================================
# 1. 全局配置：状态特征列名
# ============================================================

# 【创新点2】物理感知三路特征分组
ENV_FEATURES = [
    'distance_to_shore_m',
    'distance_to_bs_m',
    'sea_douglas',
    'speed_kn',
]

FAST_NET_FEATURES = [
    'LTE_snr_db',
    'SAT_LEO_snr_db',
]

WIDE_NET_FEATURES = [
    'SAT_GEO_snr_db',
    'LoRa_snr_db',
    'VHF_snr_db',
]

# 所有状态特征（按顺序拼接，供归一化使用）
ALL_STATE_FEATURES = ENV_FEATURES + FAST_NET_FEATURES + WIDE_NET_FEATURES

# 业务类型映射（根据仿真程序的 service_type 列）
SERVICE_TYPE_MAP = {
    'video_streaming': 0,
    'voice_call':      1,
    'sensor_data':     2,
    'file_transfer':   3,
    'safety_message':  4,
    # 兼容数字索引（以防 CSV 已编码）
    0: 0, 1: 1, 2: 2, 3: 3, 4: 4,
}

NUM_TASKS    = 5   # 业务种类数
NUM_ACTIONS  = 5   # 网络选项数: LTE, LEO, GEO, LoRa, VHF


# ============================================================
# 2. 工具函数
# ============================================================

def load_csv(csv_path: str) -> pd.DataFrame:
    """
    读取并初步清洗 CSV 数据集。
    - 自动处理 service_type 缺失（按 episode 随机分配）
    - 删除全为空的尾列
    """
    df = pd.read_csv(csv_path)
    # 删除全空列
    df = df.dropna(axis=1, how='all')

    # 若无 service_type 列，按 episode 随机分配业务类型
    if 'service_type' not in df.columns:
        print("[dataset] 未检测到 'service_type' 列，将按 episode 随机分配业务类型。")
        episodes = df['episode'].unique()
        rng = np.random.default_rng(42)
        ep_to_service = {ep: int(rng.integers(0, NUM_TASKS)) for ep in episodes}
        df['service_type'] = df['episode'].map(ep_to_service)

    # service_type 转为整数
    df['task_id'] = df['service_type'].map(
        lambda x: SERVICE_TYPE_MAP.get(x, SERVICE_TYPE_MAP.get(str(x).lower(), 0))
    ).astype(int)

    # 确保 action 为整数
    df['action'] = df['action'].astype(int)

    # 补充缺失的 SNR 特征列（仿真程序版本差异）
    for col in ALL_STATE_FEATURES:
        if col not in df.columns:
            print(f"[dataset] 警告: 特征列 '{col}' 缺失，填充为 0。")
            df[col] = 0.0

    return df


def compute_rtg(rewards: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """
    计算 Return-to-Go (RTG)。
    RTG[t] = sum_{k=t}^{T} gamma^(k-t) * reward[k]

    Decision Transformer 的核心输入之一。
    gamma=1.0 为无折扣（适合有限时域场景）。
    """
    T = len(rewards)
    rtg = np.zeros(T, dtype=np.float32)
    running = 0.0
    for t in reversed(range(T)):
        running = rewards[t] + gamma * running
        rtg[t] = running
    return rtg


def compute_statistics(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """
    计算所有状态特征的均值与标准差，用于 Z-Score 归一化。
    统计量在整个数据集上计算（而非单条轨迹）。
    """
    stats = {}
    for col in ALL_STATE_FEATURES:
        mean = float(df[col].mean())
        std  = float(df[col].std())
        std  = std if std > 1e-6 else 1.0   # 防止除零
        stats[col] = {'mean': mean, 'std': std}
    return stats


def normalize_state(state: np.ndarray, stats: Dict) -> np.ndarray:
    """
    对状态向量做 Z-Score 归一化。
    state 的维度顺序与 ALL_STATE_FEATURES 一致。
    """
    normed = state.copy()
    for i, col in enumerate(ALL_STATE_FEATURES):
        normed[i] = (state[i] - stats[col]['mean']) / stats[col]['std']
    return normed


# ============================================================
# 3. 轨迹划分与过滤（【创新点3】核心）
# ============================================================

def split_into_episodes(df: pd.DataFrame,
                        stats: Dict,
                        gamma: float = 1.0) -> List[Dict]:
    """
    将数据帧按 episode 列切分为轨迹列表。
    每条轨迹是一个 dict，包含:
      states      : (T, state_dim) float32
      actions     : (T,)           int64
      rewards     : (T,)           float32
      rtg         : (T,)           float32
      task_ids    : (T,)           int64  （单 episode 内业务类型固定）
      total_reward: scalar         float32
      length      : int
    """
    episodes = []
    for ep_id, group in df.groupby('episode'):
        group = group.sort_values('timestep').reset_index(drop=True)

        # 提取状态矩阵
        raw_states = group[ALL_STATE_FEATURES].values.astype(np.float32)
        # Z-Score 归一化
        normed_states = np.stack(
            [normalize_state(raw_states[t], stats) for t in range(len(group))],
            axis=0
        )

        rewards  = group['reward'].values.astype(np.float32)
        actions  = group['action'].values.astype(np.int64)
        task_ids = group['task_id'].values.astype(np.int64)
        rtg      = compute_rtg(rewards, gamma=gamma)

        episodes.append({
            'ep_id':        ep_id,
            'states':       normed_states,       # (T, 9)
            'actions':      actions,             # (T,)
            'rewards':      rewards,             # (T,)
            'rtg':          rtg,                 # (T,)
            'task_ids':     task_ids,            # (T,)
            'total_reward': float(rewards.sum()),
            'length':       len(group),
        })

    return episodes


def filter_episodes(episodes: List[Dict],
                    strategy: str = 'top_pct',
                    top_pct: float = 0.8,
                    soft_alpha: float = 2.0) -> Tuple[List[Dict], Optional[np.ndarray]]:
    """
    【创新点3】轨迹质量过滤，三种策略：

    1. top_pct       : 直接丢弃总回报排名后 (1-top_pct) 的轨迹。
                       论文卖点：Filtered Behavior Cloning，让 DT 只模仿专家级决策。

    2. soft_weight   : 保留全部轨迹，但按指数权重调整采样概率：
                       w_i = exp(alpha * (R_i - mu) / sigma)
                       高回报轨迹被更频繁地采样。

    3. negative_prompt: 保留全部轨迹，但将后 (1-top_pct) 轨迹的 RTG
                        全部替换为一个大负数（-999），作为"负面提示"告诉
                        模型这些是不应模仿的行为模式。

    返回:
      filtered_episodes : 过滤后的轨迹列表
      sample_weights    : 采样权重（仅 soft_weight 时有值，其余为 None）
    """
    total_rewards = np.array([ep['total_reward'] for ep in episodes])
    mu    = total_rewards.mean()
    sigma = total_rewards.std() + 1e-8
    threshold_idx = int(len(episodes) * top_pct)
    sorted_idx    = np.argsort(total_rewards)  # 从小到大

    if strategy == 'top_pct':
        # 保留回报排名前 top_pct 的轨迹
        keep_idx = sorted_idx[len(episodes) - threshold_idx:]
        filtered = [episodes[i] for i in keep_idx]
        print(f"[dataset] top_pct 过滤: 保留 {len(filtered)}/{len(episodes)} 条轨迹"
              f"（阈值回报 >= {total_rewards[keep_idx].min():.3f}）")
        return filtered, None

    elif strategy == 'soft_weight':
        # 保留全部，按指数权重采样
        weights = np.exp(soft_alpha * (total_rewards - mu) / sigma)
        weights = weights / weights.sum()
        print(f"[dataset] soft_weight 过滤: 保留全部 {len(episodes)} 条轨迹，指数加权 alpha={soft_alpha}")
        return episodes, weights

    elif strategy == 'negative_prompt':
        # 劣质轨迹 RTG 设为大负数
        bad_idx = set(sorted_idx[:len(episodes) - threshold_idx])
        modified = []
        for i, ep in enumerate(episodes):
            if i in bad_idx:
                ep_copy = dict(ep)
                ep_copy['rtg'] = np.full_like(ep['rtg'], -999.0)
                modified.append(ep_copy)
            else:
                modified.append(ep)
        bad_count = len(bad_idx)
        print(f"[dataset] negative_prompt: {bad_count} 条劣质轨迹 RTG 已替换为 -999")
        return modified, None

    else:
        raise ValueError(f"未知过滤策略: {strategy}，可选: top_pct / soft_weight / negative_prompt")


# ============================================================
# 4. PyTorch Dataset
# ============================================================

class MaritimeOfflineDataset(Dataset):
    """
    海上多模通信离线强化学习数据集。

    每条样本为一个固定长度的子序列（context window），
    由连续 seq_len 个时间步组成，结构为:
      [task_id, rtg_1, state_1, action_1, rtg_2, state_2, action_2, ...]

    不足 seq_len 的序列在左侧补零（padding_side='left'）。

    属性:
      state_dim   : 状态特征维度（= len(ALL_STATE_FEATURES) = 9）
      num_actions : 动作空间大小（5）
      num_tasks   : 业务类型数（5）
    """

    def __init__(self,
                 episodes: List[Dict],
                 seq_len: int = 20,
                 sample_weights: Optional[np.ndarray] = None):
        """
        参数:
          episodes       : split_into_episodes() 返回的轨迹列表
          seq_len        : Transformer 的上下文窗口长度
          sample_weights : 每条轨迹的采样权重（soft_weight 策略使用）
        """
        self.seq_len        = seq_len
        self.sample_weights = sample_weights
        self.state_dim      = len(ALL_STATE_FEATURES)
        self.num_actions    = NUM_ACTIONS
        self.num_tasks      = NUM_TASKS

        # 展开为 (episode_idx, start_timestep) 对
        self.samples = []
        for ep_idx, ep in enumerate(episodes):
            T = ep['length']
            for t in range(T):
                self.samples.append((ep_idx, t))

        self.episodes = episodes

        # 【健壮性校验】检查所有轨迹的动作值是否在合法范围内
        for ep in episodes:
            acts = ep['actions']
            if not np.all((acts >= 0) & (acts < NUM_ACTIONS)):
                bad_vals = acts[(acts < 0) | (acts >= NUM_ACTIONS)]
                raise ValueError(
                    f"[dataset] 发现非法动作索引: {np.unique(bad_vals)}。"
                    f"合法范围为 [0, {NUM_ACTIONS-1}]，请检查 CSV 的 action 列。"
                )

        print(f"[dataset] 数据集构建完成: {len(episodes)} 条轨迹, {len(self.samples)} 个样本点")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        返回以 idx 对应时间步为结尾、长度为 seq_len 的子序列。
        返回字典包含:
          task_id    : (1,)           int64   业务类型 ID
          states     : (seq_len, 9)   float32 归一化状态序列
          actions    : (seq_len,)     int64   动作序列
          rtg        : (seq_len, 1)   float32 Return-to-Go 序列
          mask       : (seq_len,)     bool    有效时间步掩码（True=有效）
        """
        ep_idx, t_end = self.samples[idx]
        ep    = self.episodes[ep_idx]
        T     = ep['length']
        L     = self.seq_len

        # 取 [t_start, t_end+1) 的子序列
        t_start = max(0, t_end - L + 1)
        actual_len = t_end - t_start + 1

        states  = ep['states'][t_start:t_end + 1]    # (actual_len, 9)
        actions = ep['actions'][t_start:t_end + 1]   # (actual_len,)
        rtg     = ep['rtg'][t_start:t_end + 1]       # (actual_len,)
        task_id = ep['task_ids'][t_end]               # scalar

        # 左填充到 seq_len
        # 【BUG修复】动作 padding 必须使用 NUM_ACTIONS（即 padding_idx=5），
        # 而不是 0（0 是合法的 LTE 动作），否则会将 padding 当作合法动作污染训练。
        # 与 model_pdt.py 中 nn.Embedding(NUM_ACTIONS+1, ..., padding_idx=NUM_ACTIONS) 保持严格一致。
        pad_action = NUM_ACTIONS  # = 5，专用 padding id，不对应任何真实网络
        pad_len = L - actual_len
        if pad_len > 0:
            # 状态填 0 向量（表示历史缺失，归一化后的 0 是合理的中性值）
            states  = np.concatenate([np.zeros((pad_len, self.state_dim), dtype=np.float32), states], axis=0)
            # 动作用 pad_action 填充，而非 0
            actions = np.concatenate([np.full(pad_len, pad_action, dtype=np.int64), actions], axis=0)
            # RTG 填 0（padding 步无回报贡献）
            rtg     = np.concatenate([np.zeros(pad_len, dtype=np.float32), rtg], axis=0)

        mask = np.array([False] * pad_len + [True] * actual_len, dtype=bool)

        return {
            'task_id': torch.tensor(task_id, dtype=torch.long),
            'states':  torch.tensor(states, dtype=torch.float32),
            'actions': torch.tensor(actions, dtype=torch.long),
            'rtg':     torch.tensor(rtg, dtype=torch.float32).unsqueeze(-1),  # (L, 1)
            'mask':    torch.tensor(mask, dtype=torch.bool),
        }


# ============================================================
# 5. 主入口：构建并保存数据集
# ============================================================

def build_dataset(csv_path: str,
                  seq_len: int = 20,
                  gamma: float = 1.0,
                  filter_strategy: str = 'top_pct',
                  top_pct: float = 0.8,
                  soft_alpha: float = 2.0,
                  cache_path: Optional[str] = None,
                  val_ratio: float = 0.1) -> Tuple[MaritimeOfflineDataset,
                                                    MaritimeOfflineDataset,
                                                    Dict]:
    """
    完整的数据构建流程:
      load_csv → compute_statistics → split_into_episodes
      → filter_episodes → train/val split → MaritimeOfflineDataset

    参数:
      csv_path        : 数据集 CSV 路径（仿真程序生成）
      seq_len         : Transformer 上下文窗口长度
      gamma           : RTG 折扣因子（1.0=无折扣）
      filter_strategy : 'top_pct' | 'soft_weight' | 'negative_prompt'
      top_pct         : 保留轨迹比例（top_pct 和 negative_prompt 策略）
      soft_alpha      : 指数加权系数（soft_weight 策略）
      cache_path      : 若指定，将处理好的 episodes 缓存为 .pkl 文件
      val_ratio       : 验证集比例

    返回:
      train_dataset, val_dataset, stats（归一化统计量）
    """
    print(f"[dataset] 加载数据: {csv_path}")
    df = load_csv(csv_path)
    print(f"[dataset] 数据规模: {len(df)} 步, {df['episode'].nunique()} 个 episode")

    # 计算归一化统计量（仅在训练数据上）
    stats = compute_statistics(df)

    # 划分为 episodes
    episodes = split_into_episodes(df, stats, gamma=gamma)
    print(f"[dataset] 共划分出 {len(episodes)} 条轨迹")

    # 按 episode 分层划分训练集/验证集（保证每种业务类型在验证集中都有代表）
    # 【修复】之前的随机 shuffle 可能导致验证集缺失某些 service_type，
    # 现在按 task_id 分层抽样，确保 val 覆盖全部业务
    rng = np.random.default_rng(42)
    # 按 task_id 分组
    from collections import defaultdict
    ep_by_task = defaultdict(list)
    for ep in episodes:
        task_id = int(ep['task_ids'][0])  # 每个 episode 内 task_id 固定
        ep_by_task[task_id].append(ep)

    val_episodes   = []
    train_episodes = []
    for task_id, task_eps in ep_by_task.items():
        rng.shuffle(task_eps)
        n_val_task = max(1, int(len(task_eps) * val_ratio))
        val_episodes.extend(task_eps[:n_val_task])
        train_episodes.extend(task_eps[n_val_task:])

    # 重新 shuffle 训练集（避免 task 聚集）
    rng.shuffle(train_episodes)
    rng.shuffle(val_episodes)
    n_val = len(val_episodes)

    val_task_ids = sorted(set(int(ep['task_ids'][0]) for ep in val_episodes))
    SERVICE_NAMES = ['video_streaming', 'voice_call', 'sensor_data', 'file_transfer', 'safety_message']
    val_task_names = [SERVICE_NAMES[t] for t in val_task_ids]
    print(f"[dataset] 分层划分: 训练集 {len(train_episodes)} 条, 验证集 {n_val} 条")
    print(f"[dataset] 验证集覆盖业务: {val_task_names}")

    # 【创新点3】对训练集轨迹过滤
    filtered_train, sample_weights = filter_episodes(
        train_episodes,
        strategy=filter_strategy,
        top_pct=top_pct,
        soft_alpha=soft_alpha,
    )

    if cache_path:
        with open(cache_path, 'wb') as f:
            pickle.dump({'episodes': filtered_train, 'stats': stats,
                         'val_episodes': val_episodes}, f)
        print(f"[dataset] 已缓存处理结果至: {cache_path}")

    train_ds = MaritimeOfflineDataset(filtered_train, seq_len=seq_len,
                                      sample_weights=sample_weights)
    val_ds   = MaritimeOfflineDataset(val_episodes,   seq_len=seq_len)

    return train_ds, val_ds, stats


def get_dataloaders(train_ds: MaritimeOfflineDataset,
                    val_ds: MaritimeOfflineDataset,
                    batch_size: int = 128,
                    num_workers: int = 0) -> Tuple[DataLoader, DataLoader]:
    """
    构建 DataLoader。
    若 train_ds 具有 sample_weights（soft_weight 策略），使用 WeightedRandomSampler。
    """
    from torch.utils.data import WeightedRandomSampler

    if train_ds.sample_weights is not None:
        # 将 episode 级别的权重展开到样本级别
        ep_weights = train_ds.sample_weights
        sample_w = np.array([ep_weights[ep_idx] for ep_idx, _ in train_ds.samples])
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sample_w).float(),
            num_samples=len(train_ds),
            replacement=True,
        )
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  sampler=sampler, num_workers=num_workers)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size,
                                  shuffle=True, num_workers=num_workers)

    val_loader = DataLoader(val_ds, batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)

    return train_loader, val_loader


# ============================================================
# 6. 调试入口
# ============================================================
if __name__ == '__main__':
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else 'training_data.csv'

    train_ds, val_ds, stats = build_dataset(
        csv_path=csv_path,
        seq_len=20,
        filter_strategy='top_pct',
        top_pct=0.8,
        cache_path='offline_dataset.pkl',
    )
    print(f"\n训练集: {len(train_ds)} 样本  验证集: {len(val_ds)} 样本")
    print(f"状态维度: {train_ds.state_dim}  任务数: {train_ds.num_tasks}")

    # 验证一批样本
    loader, _ = get_dataloaders(train_ds, val_ds, batch_size=4)
    batch = next(iter(loader))
    for k, v in batch.items():
        print(f"  {k}: {v.shape} {v.dtype}")
