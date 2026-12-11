#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training Data Generator - 训练数据生成器
Generate Training Data for Network Selection

功能:
1. 使用ContinuousSimulator生成符合物理规律的航行轨迹
2. 调用qos_adapter获取各网络的QoS指标
3. 使用epsilon-greedy策略模拟决策
4. 计算奖励值
5. 保存为CSV格式供Decision Transformer训练

版本 2.0 新增:
- A/B/C 三类轨迹分层生成（平滑连续 / 短时突发 / 极端场景）
- 在 QoS 观测输出层注入突发衰减事件（不修改物理模型）
- 扩充场景矩阵，增加更多海况和地理场景组合

作者: Maritime Communication Research
版本: 2.0.0
日期: 2025-01-12
"""

import numpy as np
import csv
import argparse
import random
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

# 导入仿真模块
from maritime_continuous_simulator import ContinuousSimulator
from qos_adapter import QoSAdapter
from reward_function import RewardCalculator, ServiceType
from state_schema import (
    GLOBAL_STATE_SCHEMA, NETWORK_LABELS, QOS_FIELDS,
    ADAPTER_REQUIRED_FIELDS, align_row, validate_row
)


# =============================================================================
# 轨迹类型枚举 / Trajectory Type
# =============================================================================

TRAJ_TYPE_A = "A"   # 平滑连续（占比70%）
TRAJ_TYPE_B = "B"   # 短时突发事件（占比25%）
TRAJ_TYPE_C = "C"   # 极端/高密度跳变场景（占比5%）


# =============================================================================
# 突发事件调度器 / Incident Scheduler
# =============================================================================

class IncidentScheduler:
    """
    突发事件调度器 —— 在 QoS 观测输出层注入短时衰减事件
    
    设计原则（严格遵守）：
    ① 不修改物理模型参数（不改 sea_hs / 不改信道公式）
    ② 不破坏航迹的时间连续性
    ③ 仅在物理模型输出后叠加一次性的衰减系数，使用平滑窗口避免阶跃突变
    
    支持的事件类型：
    - link_block   : 某链路短时完全失效（availability→0, tput→0）
    - snr_drop     : 某链路 SNR 骤降（如天线遮挡、强干扰）
    - sat_beam_edge: 卫星波束边缘效应（LEO/GEO 同时轻度衰减）
    - multilink_jam: 多链路同时轻度干扰（模拟港口附近电磁拥挤）
    """

    # 各事件类型的默认参数
    EVENT_CONFIGS = {
        "link_block": {
            "duration_range": (2, 8),       # 持续步数范围（2~8步 = 4~16秒 @step=2s）
            "snr_drop_db": 40.0,            # 等效SNR骤降（使链路不可用）
            "tput_factor": 0.0,
            "avail": 0.0,
        },
        "snr_drop": {
            "duration_range": (4, 12),      # 4~12步
            "snr_drop_db_range": (10.0, 25.0),
            "tput_factor_range": (0.05, 0.35),
            "avail": None,  # 保持原始
        },
        "sat_beam_edge": {
            "duration_range": (10, 40),     # 10~40步
            "snr_drop_db_range": (5.0, 15.0),
            "tput_factor_range": (0.3, 0.7),
            "avail": None,
        },
        "multilink_jam": {
            "duration_range": (6, 20),
            "snr_drop_db_range": (3.0, 10.0),
            "tput_factor_range": (0.4, 0.8),
            "avail": None,
        },
    }

    # 链路分组（用于按类型随机选目标）
    LINK_GROUPS = {
        "cellular": ["LTE"],
        "satellite": ["SAT_LEO", "SAT_GEO"],
        "narrowband": ["LoRa", "VHF"],
        "all": ["LTE", "SAT_LEO", "SAT_GEO", "LoRa", "VHF"],
    }

    def __init__(self, traj_type: str = TRAJ_TYPE_A, total_steps: int = 1800):
        """
        Args:
            traj_type: 轨迹类型 A/B/C
            total_steps: episode 总步数（用于预先排布事件）
        """
        self.traj_type = traj_type
        self.total_steps = total_steps

        # 事件队列：{step_idx: [(event_type, target_links, params), ...]}
        self._events: Dict[int, List[Tuple]] = {}

        # 当前活跃事件：[(event_type, target_links, params, remaining_steps, total_steps)]
        self._active: List[Dict] = []

        # 根据轨迹类型预生成事件
        self._schedule_events()

    # ------------------------------------------------------------------
    # 事件预生成
    # ------------------------------------------------------------------

    def _schedule_events(self):
        """根据轨迹类型预先生成事件时间表"""
        if self.traj_type == TRAJ_TYPE_A:
            return  # A类：无事件

        elif self.traj_type == TRAJ_TYPE_B:
            # B类：低密度短时突发，平均每300~600步触发一次
            event_types_b = ["link_block", "snr_drop", "sat_beam_edge"]
            prob_per_step = 1.0 / random.uniform(300, 600)
            for step in range(self.total_steps):
                if random.random() < prob_per_step:
                    etype = random.choice(event_types_b)
                    links = self._sample_links(etype)
                    params = self._sample_params(etype)
                    self._events.setdefault(step, []).append((etype, links, params))

        elif self.traj_type == TRAJ_TYPE_C:
            # C类：高密度、多种事件，平均每80~200步触发一次，且可能并发
            all_types = list(self.EVENT_CONFIGS.keys())
            prob_per_step = 1.0 / random.uniform(80, 200)
            for step in range(self.total_steps):
                if random.random() < prob_per_step:
                    # C类可能同时触发多个事件（并发概率30%）
                    n_events = 2 if random.random() < 0.3 else 1
                    for _ in range(n_events):
                        etype = random.choice(all_types)
                        links = self._sample_links(etype)
                        params = self._sample_params(etype)
                        self._events.setdefault(step, []).append((etype, links, params))

    def _sample_links(self, etype: str) -> List[str]:
        """根据事件类型采样目标链路"""
        if etype == "link_block":
            # 随机封锁1~2条链路（卫星或蜂窝，不同时封锁全部）
            group = random.choice(["cellular", "narrowband", "satellite"])
            links = list(self.LINK_GROUPS[group])
            return random.sample(links, min(1, len(links)))
        elif etype == "sat_beam_edge":
            return list(self.LINK_GROUPS["satellite"])
        elif etype == "multilink_jam":
            # 3~5条链路受影响
            k = random.randint(2, 4)
            return random.sample(self.LINK_GROUPS["all"], k)
        else:  # snr_drop
            return random.sample(self.LINK_GROUPS["all"], random.randint(1, 2))

    def _sample_params(self, etype: str) -> Dict[str, Any]:
        """采样事件参数"""
        cfg = self.EVENT_CONFIGS[etype]
        duration = random.randint(*cfg["duration_range"])
        params = {"duration": duration, "type": etype}

        if etype == "link_block":
            params["snr_drop_db"] = cfg["snr_drop_db"]
            params["tput_factor"] = cfg["tput_factor"]
            params["avail"] = cfg["avail"]
        else:
            params["snr_drop_db"] = random.uniform(*cfg["snr_drop_db_range"])
            params["tput_factor"] = random.uniform(*cfg["tput_factor_range"])
            params["avail"] = cfg.get("avail", None)

        return params

    # ------------------------------------------------------------------
    # 每步调用
    # ------------------------------------------------------------------

    def tick(self, step: int):
        """推进一步：激活本步新事件，递减活跃事件计数"""
        # 激活本步计划事件
        for event_tuple in self._events.get(step, []):
            etype, links, params = event_tuple
            self._active.append({
                "type": etype,
                "links": links,
                "params": params,
                "remaining": params["duration"],
                "total": params["duration"],
            })

        # 递减存活计数
        still_active = []
        for ev in self._active:
            ev["remaining"] -= 1
            if ev["remaining"] > 0:
                still_active.append(ev)
        self._active = still_active

    def apply(self, qos_all: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """
        将当前活跃事件叠加到 QoS 观测上（输出层覆盖，不修改物理模型）
        
        使用软窗口（事件开始/结束各2步线性淡入淡出）避免阶跃跳变。
        
        Args:
            qos_all: 物理模型原始输出
        
        Returns:
            叠加事件效果后的 QoS 字典（深拷贝，不修改原始输入）
        """
        if not self._active:
            return qos_all

        import copy
        result = copy.deepcopy(qos_all)

        for ev in self._active:
            # 软窗口系数：事件前2步淡入，后2步淡出
            ramp_steps = min(2, ev["total"] // 3)
            elapsed = ev["total"] - ev["remaining"]
            if elapsed < ramp_steps:
                alpha = elapsed / ramp_steps          # 0 → 1 淡入
            elif ev["remaining"] <= ramp_steps:
                alpha = ev["remaining"] / ramp_steps  # 1 → 0 淡出
            else:
                alpha = 1.0

            params = ev["params"]
            for link in ev["links"]:
                if link not in result:
                    continue
                q = result[link]

                # SNR 降低（线性 dB 叠加）
                snr_delta = params["snr_drop_db"] * alpha
                q["snr_db"] = q.get("snr_db", 0.0) - snr_delta

                # 吞吐量因子衰减
                tput_factor = 1.0 - (1.0 - params["tput_factor"]) * alpha
                q["throughput_mbps"] = q.get("throughput_mbps", 0.0) * tput_factor
                q["throughput_mbps"] = max(0.0, q["throughput_mbps"])

                # availability（只在 link_block 时才覆盖）
                if params.get("avail") is not None and alpha > 0.5:
                    q["availability"] = params["avail"]

                # 丢包率随SNR降低而上升（简单线性映射）
                snr = q.get("snr_db", 0.0)
                if snr < 5.0:
                    q["packet_loss_rate"] = min(1.0,
                        q.get("packet_loss_rate", 0.0) + (5.0 - snr) * 0.02 * alpha)

        return result

    @property
    def has_active_events(self) -> bool:
        return len(self._active) > 0


class TrainingDataGenerator:
    """
    训练数据生成器

    结合航行模拟器、QoS适配器和奖励函数，生成训练数据。
    每个 episode 会被随机分配一种业务类型，并将 service_type 字符串
    写入 CSV，确保训练程序（dataset.py）能正确读取 task_id。
    """

    # 网络类型到数值的映射 (用于action编码)
    NETWORK_TO_ACTION = {
        'LTE': 0,
        'SAT_LEO': 1,
        'SAT_GEO': 2,
        'LoRa': 3,
        'VHF': 4
    }

    ACTION_TO_NETWORK = {v: k for k, v in NETWORK_TO_ACTION.items()}

    # 与 dataset.py SERVICE_TYPE_MAP 完全对齐的5种业务类型
    ALL_SERVICE_TYPES = [
        ServiceType.VIDEO_STREAMING,
        ServiceType.VOICE_CALL,
        ServiceType.SENSOR_DATA,
        ServiceType.FILE_TRANSFER,
        ServiceType.SAFETY_MESSAGE,
    ]

    def __init__(self,
                 service_type: ServiceType = None,
                 epsilon: float = 0.2,
                 observation_noise: bool = True,
                 random_seed: int = None):
        """
        初始化数据生成器

        Args:
            service_type: 固定业务类型（None=每个episode随机分配，推荐None）
            epsilon: epsilon-greedy策略的探索率
            observation_noise: 是否启用观测噪声
            random_seed: 随机种子
        """
        self.fixed_service_type = service_type  # None表示按episode随机分配
        self.epsilon = epsilon
        self.observation_noise = observation_noise
        self.random_seed = random_seed

        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)

        # 创建组件（reward_calculator在generate_episode内按episode动态创建）
        self.qos_adapter = QoSAdapter(observation_noise_enabled=observation_noise)
        # 保留一个默认calculator（兼容旧调用）
        self.reward_calculator = RewardCalculator(
            service_type=service_type if service_type is not None
            else ServiceType.FILE_TRANSFER
        )

    def _epsilon_greedy_action(self, qos_all: Dict[str, Dict[str, Any]],
                                reward_calc: 'RewardCalculator' = None) -> int:
        """
        使用epsilon-greedy策略选择动作

        Args:
            qos_all: 所有网络的QoS指标
            reward_calc: 当前episode的RewardCalculator（传入则使用，否则用默认）

        Returns:
            选择的动作 (0-4)
        """
        calc = reward_calc if reward_calc is not None else self.reward_calculator
        if random.random() < self.epsilon:
            return random.randint(0, 4)
        else:
            best_network, _ = calc.select_best_network(qos_all)
            return self.NETWORK_TO_ACTION[best_network]
    
    def generate_episode(self,
                        simulator: ContinuousSimulator,
                        duration_s: float,
                        step_s: float,
                        incident_scheduler: Optional['IncidentScheduler'] = None,
                        episode_service_type: Optional[ServiceType] = None) -> List[Dict[str, Any]]:
        """
        生成一个episode的数据

        所有数据点严格遵循 GLOBAL_STATE_SCHEMA 定义的字段集合和顺序，
        并额外附加 service_type 列供训练程序读取 task_id。

        Args:
            simulator: 航行模拟器
            duration_s: 总时长 (秒)
            step_s: 时间步长 (秒)
            incident_scheduler: 突发事件调度器（None=A类无事件）
            episode_service_type: 本episode的业务类型（None则用self.fixed_service_type）

        Returns:
            数据点列表（字段 = GLOBAL_STATE_SCHEMA + service_type）
        """
        # 确定本episode的业务类型和对应的reward计算器
        svc = episode_service_type or self.fixed_service_type or ServiceType.FILE_TRANSFER
        episode_reward_calc = RewardCalculator(service_type=svc)

        data_points = []
        num_steps = int(duration_s / step_s)
        traj_label = incident_scheduler.traj_type if incident_scheduler else TRAJ_TYPE_A

        print(f"生成episode [{traj_label}类 | {svc.value}]: "
              f"{num_steps}步 (时长={duration_s}s, 步长={step_s}s)")

        for step in range(num_steps):
            obs = simulator.step()

            if simulator.is_complete:
                print(f"  航程完成，提前结束 (步数={step})")
                break

            vessel_state_dict = obs

            env = {
                'lat': vessel_state_dict.get('lat', 30.0),
                'lon': vessel_state_dict.get('lon', 122.0),
                'distance_to_bs_m': vessel_state_dict.get('distance_to_bs_m', 0),
                'distance_to_shore_m': vessel_state_dict.get('distance_to_shore_m', 0),
                'sea_douglas': vessel_state_dict.get('sea_douglas', 4),
                'sea_hs_m': vessel_state_dict.get('sea_hs_m', 1.5),
                'wind_m_s': vessel_state_dict.get('wind_m_s', 10.0),
                'speed_kn': vessel_state_dict.get('speed_kn', 12.0),
                'heading_deg': vessel_state_dict.get('heading_deg', 0.0)
            }

            # 物理模型输出（不修改）
            qos_all = self.qos_adapter.get_all_channels_qos(env)

            # 突发事件叠加（仅在观测输出层）
            if incident_scheduler is not None:
                incident_scheduler.tick(step)
                qos_all = incident_scheduler.apply(qos_all)

            # ── ε-greedy 探索动作（保持轨迹多样性，不修改物理模型）──
            # 探索动作不记录为标签，仅用于驱动环境多样性
            _action_explore = self._epsilon_greedy_action(qos_all, reward_calc=episode_reward_calc)

            # ── Oracle 最优动作作为标签（消除 ε-greedy 噪声）────
            # 【Route 1 核心修复】标签始终使用 oracle 最优动作，
            # 不记录随机探索动作。这消除了 16% 的标签噪声，
            # 将理论准确率天花板从 84% 提升到 ~100%。
            # 方法学依据：DAgger / Expert Labeling 的标准做法。
            best_network, best_reward = episode_reward_calc.select_best_network(qos_all)
            action_label = self.NETWORK_TO_ACTION[best_network]
            oracle_qos = qos_all[best_network]

            # 标签使用 oracle 动作的 reward 和 QoS
            reward = best_reward

            # ===== 构建数据点（严格按照 GLOBAL_STATE_SCHEMA）=====
            data_point = {}

            data_point['episode'] = 0  # 后续会被覆盖
            data_point['timestep'] = step
            data_point['time_s'] = vessel_state_dict.get('time_s', step * step_s)
            data_point['lat'] = vessel_state_dict.get('lat', 30.0)
            data_point['lon'] = vessel_state_dict.get('lon', 122.0)
            data_point['phase'] = vessel_state_dict.get('phase', 'UNKNOWN')
            data_point['distance_to_shore_m'] = vessel_state_dict.get('distance_to_shore_m', 0)
            data_point['distance_to_bs_m'] = vessel_state_dict.get('distance_to_bs_m', 0)
            data_point['sea_douglas'] = vessel_state_dict.get('sea_douglas', 4)
            data_point['speed_kn'] = vessel_state_dict.get('speed_kn', 12.0)
            data_point['heading_deg'] = vessel_state_dict.get('heading_deg', 0.0)

            for net_label in NETWORK_LABELS:
                net_qos = qos_all.get(net_label, {})
                for qos_field in QOS_FIELDS:
                    key = f"{net_label}_{qos_field}"
                    data_point[key] = net_qos.get(qos_field, 0.0)

            data_point['action'] = action_label
            data_point['selected_network'] = best_network
            data_point['reward'] = reward
            data_point['selected_throughput_mbps'] = oracle_qos.get('throughput_mbps', 0)
            data_point['selected_latency_ms'] = oracle_qos.get('latency_ms', 9999)
            data_point['selected_packet_loss'] = oracle_qos.get('packet_loss_rate', 1.0)
            data_point['selected_availability'] = float(oracle_qos.get('availability', 0.0))

            # 对齐到全局 Schema
            data_point = align_row(data_point)

            # service_type 写在 schema 之外（额外列，训练程序可直接读取）
            data_point['service_type'] = svc.value

            # 一致性断言：只检查 GLOBAL_STATE_SCHEMA 的字段完整性
            schema_keys = set(GLOBAL_STATE_SCHEMA)
            missing = schema_keys - set(data_point.keys())
            assert not missing, f"数据点缺失字段: {missing}"

            data_points.append(data_point)

            if step % 100 == 0:
                print(f"  步数 {step}/{num_steps}, 阶段={vessel_state_dict.get('phase', 'UNKNOWN')}, "
                      f"Oracle标签={best_network}, 奖励={reward:.3f}")

        return data_points
    
    def _extract_state_features_from_dict(self,
                                         vessel_state_dict: Dict[str, Any],
                                         qos_all: Dict[str, Dict[str, Any]]) -> List[float]:
        """
        从字典提取状态特征
        
        Args:
            vessel_state_dict: 船舶状态字典
            qos_all: 所有网络的QoS指标
        
        Returns:
            状态特征列表 [海岸距离, 基站距离, 海况, 船速, LTE_SNR, LEO_SNR, GEO_SNR, LoRa_SNR, VHF_SNR]
        """
        # 基础环境特征
        distance_to_shore = vessel_state_dict.get('distance_to_shore_m', 0)
        distance_to_bs = vessel_state_dict.get('distance_to_bs_m', 0)
        sea_state = vessel_state_dict.get('sea_douglas', 4)
        speed_kn = vessel_state_dict.get('speed_kn', 12.0)
        
        # 各网络的SNR
        lte_snr = qos_all.get('LTE', {}).get('snr_db', -10)
        leo_snr = qos_all.get('SAT_LEO', {}).get('snr_db', -10)
        geo_snr = qos_all.get('SAT_GEO', {}).get('snr_db', -10)
        lora_snr = qos_all.get('LoRa', {}).get('snr_db', -10)
        vhf_snr = qos_all.get('VHF', {}).get('snr_db', -10)
        
        return [
            distance_to_shore,
            distance_to_bs,
            sea_state,
            speed_kn,
            lte_snr,
            leo_snr,
            geo_snr,
            lora_snr,
            vhf_snr
        ]
    
    def generate_multiple_episodes(self,
                                  num_episodes: int,
                                  duration_per_episode_s: float,
                                  step_s: float,
                                  voyages_per_episode: int = 1,
                                  traj_ratio: Tuple[float, float, float] = (0.70, 0.25, 0.05)
                                  ) -> List[Dict[str, Any]]:
        """
        生成多个episode的数据（A/B/C 三类轨迹分层生成）
        
        A类（默认70%）：平滑连续轨迹，无突发事件，保留物理真实性
        B类（默认25%）：在连续轨迹上叠加短时突发事件（遮挡/SNR骤降）
        C类（默认 5%）：极端场景初始化 + 高密度突发，用于鲁棒性测试
        
        注意：三类轨迹均基于同一物理连续模拟器，航迹本身始终保持连续性。
        突发事件仅在QoS观测输出层叠加，不修改物理模型。
        
        Args:
            num_episodes: episode数量
            duration_per_episode_s: 每个episode的时长 (秒)
            step_s: 时间步长 (秒)
            voyages_per_episode: 每个episode的航次数
            traj_ratio: (A类比例, B类比例, C类比例)，三者之和应为1.0
        
        Returns:
            所有episode的数据点列表
        """
        all_data = []
        p_a, p_b, _p_c = traj_ratio
        
        # 统计各类数量
        traj_counts = {TRAJ_TYPE_A: 0, TRAJ_TYPE_B: 0, TRAJ_TYPE_C: 0}
        
        print("=" * 70)
        print(f"开始生成训练数据 (A/B/C 三类轨迹分层)")
        print(f"  Episode数: {num_episodes}")
        print(f"  每episode时长: {duration_per_episode_s}s")
        print(f"  时间步长: {step_s}s")
        print(f"  每episode航次数: {voyages_per_episode}")
        svc_label = self.fixed_service_type.value if self.fixed_service_type else "auto（每episode轮换）"
        print(f"  业务类型: {svc_label}")
        print(f"  Epsilon: {self.epsilon}")
        print(f"  轨迹比例 A/B/C: {p_a:.0%}/{p_b:.0%}/{_p_c:.0%}")
        print("=" * 70)
        
        # ------------------------------------------------------------------
        # 扩展的场景矩阵（比原始版本覆盖更多场景组合）
        # 格式：(cruise_speed_kn, initial_sea_hs, start_port, description, is_extreme)
        # is_extreme=True 表示优先分配给 C 类
        # ------------------------------------------------------------------
        SCENARIO_PROFILES = [
            # ── 近岸平静场景（LTE/VHF/LoRa 全覆盖）──
            (8.0,  0.3, None, "近岸极静",      False),
            (10.0, 0.5, None, "近岸平静",      False),
            (12.0, 1.0, None, "沿海轻浪",      False),
            (14.0, 1.5, None, "标准巡航轻浪",  False),
            (14.0, 2.0, None, "标准巡航中浪",  False),
            # ── 中距离场景（LTE 边缘，依赖卫星辅助）──
            (14.0, 2.5, (30.8, 122.2), "离岸20km中浪",  False),
            (14.0, 3.0, (30.7, 122.3), "离岸30km中浪",  False),
            (16.0, 2.0, (30.6, 122.4), "离岸40km轻浪",  False),
            (18.0, 3.5, (30.5, 122.5), "离岸50km大浪",  False),
            (16.0, 2.5, (30.4, 122.6), "离岸60km中浪",  False),
            # ── 远海场景（全卫星依赖）──
            (14.0, 3.5, (30.2, 122.8), "远海70km中浪",  False),
            (14.0, 4.5, (30.0, 123.0), "远海80km大浪",  False),
            (12.0, 5.0, (29.8, 123.2), "远海100km大浪", False),
            (10.0, 5.5, (29.5, 123.5), "远海120km巨浪", False),
            (10.0, 4.0, (29.3, 123.8), "远海150km大浪", False),
            # ── 恶劣海况（各通信系统衰减）──
            (6.0,  6.5, None,           "近岸风暴",      True),
            (8.0,  7.0, (30.5, 122.5),  "中距风暴",      True),
            (6.0,  7.5, (30.0, 123.0),  "远海飓风",      True),
            # ── 极端场景（仅 C 类）──
            (4.0,  8.0, (29.5, 123.5),  "极端狂浪远海",  True),
            (14.0, 0.2, None,           "极好条件近岸",  False),
            (16.0, 0.3, (30.8, 122.2),  "极好条件中距",  False),
        ]

        # 分离普通场景和极端场景
        normal_profiles = [p for p in SCENARIO_PROFILES if not p[4]]
        extreme_profiles = [p for p in SCENARIO_PROFILES if p[4]] or normal_profiles

        num_steps = int(duration_per_episode_s / step_s)

        for episode in range(num_episodes):
            print(f"\nEpisode {episode + 1}/{num_episodes}")
            print("-" * 70)
            
            # ── 决定轨迹类型 ──
            rnd = random.random()
            if rnd < p_a:
                traj_type = TRAJ_TYPE_A
            elif rnd < p_a + p_b:
                traj_type = TRAJ_TYPE_B
            else:
                traj_type = TRAJ_TYPE_C

            traj_counts[traj_type] += 1

            # ── 选择场景（C类优先选极端场景）──
            profile_pool = extreme_profiles if traj_type == TRAJ_TYPE_C else normal_profiles
            profile_idx = episode % len(profile_pool)
            cruise_speed, initial_hs, start_port, desc, _ = profile_pool[profile_idx]

            # 使用不同的随机种子确保多样性
            episode_seed = None if self.random_seed is None else self.random_seed + episode
            
            # ── 为本episode分配业务类型（循环覆盖所有5种，保证每种均匀出现）──
            if self.fixed_service_type is not None:
                ep_service_type = self.fixed_service_type
            else:
                ep_service_type = self.ALL_SERVICE_TYPES[episode % len(self.ALL_SERVICE_TYPES)]

            # 对海况加入随机扰动（A/B类小扰动；C类允许较大扰动）
            hs_jitter = 0.5 if traj_type == TRAJ_TYPE_C else 0.3
            initial_hs += random.uniform(-hs_jitter, hs_jitter)
            initial_hs = max(0.1, min(8.5, initial_hs))

            print(f"  轨迹类型: {traj_type}类 | 业务: {ep_service_type.value} | "
                  f"场景: {desc} | 波高: {initial_hs:.1f}m | 速度: {cruise_speed}kn")
            
            # ── 构建仿真器 ──
            simulator = ContinuousSimulator(
                step_s=step_s,
                seed=episode_seed,
                max_voyages=voyages_per_episode,
                cruise_speed_kn=cruise_speed,
                initial_sea_hs=initial_hs
            )
            
            # 设置远海起始位置（直接进入巡航阶段）
            if start_port is not None:
                simulator.vessel.state.lat = start_port[0]
                simulator.vessel.state.lon = start_port[1]
                simulator.vessel.state.phase = "CRUISING"
                simulator.vessel.state.speed_kn = cruise_speed
            
            # ── 创建突发事件调度器（A类为None）──
            if traj_type == TRAJ_TYPE_A:
                scheduler = None
            else:
                scheduler = IncidentScheduler(
                    traj_type=traj_type,
                    total_steps=num_steps
                )
            
            # ── 生成这个episode的数据（传入业务类型）──
            episode_data = self.generate_episode(
                simulator, duration_per_episode_s, step_s,
                incident_scheduler=scheduler,
                episode_service_type=ep_service_type
            )
            
            # 为每个数据点添加episode标识
            for data_point in episode_data:
                data_point['episode'] = episode
            
            all_data.extend(episode_data)
            
            event_info = ""
            if scheduler is not None:
                total_sched = sum(len(v) for v in scheduler._events.values())
                event_info = f" | 预排事件: {total_sched}个"
            print(f"Episode {episode + 1}完成 [{traj_type}类 | {ep_service_type.value}]: "
                  f"{len(episode_data)}个数据点{event_info}")
        
        print("\n" + "=" * 70)
        print(f"数据生成完成: 总共 {len(all_data)} 个数据点")
        print(f"  A类（平滑连续）: {traj_counts[TRAJ_TYPE_A]}个episode")
        print(f"  B类（短时突发）: {traj_counts[TRAJ_TYPE_B]}个episode")
        print(f"  C类（极端场景）: {traj_counts[TRAJ_TYPE_C]}个episode")
        print("=" * 70)
        
        return all_data
    
    def save_to_csv(self, data: List[Dict[str, Any]], filename: str):
        """
        保存数据到CSV文件

        列名 = GLOBAL_STATE_SCHEMA + ['service_type']
        service_type 列存储业务类型字符串（如 'video_streaming'），
        训练程序 dataset.py 的 SERVICE_TYPE_MAP 可直接解析。

        Args:
            data: 数据点列表
            filename: 输出文件名
        """
        if not data:
            print("警告: 没有数据可保存")
            return

        output_path = Path(filename)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # service_type 作为额外列附在最后
        fieldnames = list(GLOBAL_STATE_SCHEMA) + ['service_type']

        with open(filename, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()

            for row in data:
                aligned = align_row(row)

                # 保留 service_type（align_row 不含此字段，需从原始 row 补充）
                aligned['service_type'] = row.get('service_type', ServiceType.FILE_TRANSFER.value)

                # === 写入前清洗 ===
                for key in list(aligned.keys()):
                    if key.lower().endswith('_raw') or key.lower().endswith('_ber'):
                        aligned.pop(key, None)

                for col in list(aligned.keys()):
                    if col == 'service_type':
                        continue  # 字符串列不做数值清洗
                    if col.endswith('_availability') or col == 'selected_availability':
                        val = aligned[col]
                        if val is None:
                            aligned[col] = 0.0
                        elif isinstance(val, bool):
                            aligned[col] = 1.0 if val else 0.0
                        elif isinstance(val, str):
                            aligned[col] = 1.0 if val.strip().lower() in ('true', '1', '1.0', 'yes') else 0.0
                        else:
                            try:
                                fv = float(val)
                                aligned[col] = 0.0 if (fv != fv) else (1.0 if fv > 0.5 else 0.0)
                            except (TypeError, ValueError):
                                aligned[col] = 0.0

                for col in list(aligned.keys()):
                    if col == 'service_type':
                        continue
                    val = aligned[col]
                    if val is None:
                        aligned[col] = 0.0
                    elif isinstance(val, float) and val != val:
                        aligned[col] = 0.0

                writer.writerow(aligned)
        
        print(f"\n数据已保存到: {filename}")
        print(f"  总行数: {len(data)}")
        print(f"  列数: {len(fieldnames)} (固定 Schema)")
        print(f"  文件大小: {output_path.stat().st_size / 1024:.1f} KB")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='生成海上通信网络选择训练数据',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--output', '-o', type=str, default='training_data.csv',
                       help='输出CSV文件路径')
    parser.add_argument('--episodes', '-n', type=int, default=50,
                       help='生成的episode数量')
    parser.add_argument('--duration', '-d', type=float, default=1800,
                       help='每个episode的时长(秒)，默认1800s=900步@2s')
    parser.add_argument('--step', '-s', type=float, default=2.0,
                       help='时间步长(秒)')
    parser.add_argument('--voyages', '-v', type=int, default=1,
                       help='每个episode的航次数')
    parser.add_argument('--service', type=str, default='auto',
                       choices=['auto', 'video_streaming', 'voice_call',
                                'sensor_data', 'file_transfer', 'safety_message'],
                       help='业务类型（auto=每episode自动轮换5种，推荐默认）')
    parser.add_argument('--epsilon', '-e', type=float, default=0.2,
                       help='Epsilon-greedy探索率')
    parser.add_argument('--no-noise', action='store_true',
                       help='禁用观测噪声')
    parser.add_argument('--seed', type=int, default=None,
                       help='随机种子')
    parser.add_argument('--traj-ratio', type=str, default='0.70,0.25,0.05',
                       help='A/B/C三类轨迹比例，逗号分隔，三者之和为1.0 (默认: 0.70,0.25,0.05)')

    args = parser.parse_args()

    # 解析轨迹比例
    try:
        parts = [float(x.strip()) for x in args.traj_ratio.split(',')]
        assert len(parts) == 3, "需要3个值"
        total = sum(parts)
        traj_ratio = tuple(p / total for p in parts)
    except Exception as e:
        print(f"[警告] --traj-ratio 解析失败({e})，使用默认 0.70/0.25/0.05")
        traj_ratio = (0.70, 0.25, 0.05)

    # 解析业务类型（auto=None，让生成器自动按episode轮换）
    service_type_map = {
        'auto':             None,
        'video_streaming':  ServiceType.VIDEO_STREAMING,
        'voice_call':       ServiceType.VOICE_CALL,
        'sensor_data':      ServiceType.SENSOR_DATA,
        'file_transfer':    ServiceType.FILE_TRANSFER,
        'safety_message':   ServiceType.SAFETY_MESSAGE,
    }
    service_type = service_type_map[args.service]

    # 创建数据生成器
    generator = TrainingDataGenerator(
        service_type=service_type,   # None = 自动轮换
        epsilon=args.epsilon,
        observation_noise=not args.no_noise,
        random_seed=args.seed
    )
    
    # 生成数据
    data = generator.generate_multiple_episodes(
        num_episodes=args.episodes,
        duration_per_episode_s=args.duration,
        step_s=args.step,
        voyages_per_episode=args.voyages,
        traj_ratio=traj_ratio
    )
    
    # 保存数据
    generator.save_to_csv(data, args.output)
    
    # 打印统计信息
    print("\n" + "=" * 70)
    print("数据统计")
    print("=" * 70)
    
    if data:
        # 动作分布
        action_counts = {}
        for point in data:
            action = point['action']
            network = point['selected_network']
            action_counts[network] = action_counts.get(network, 0) + 1
        
        print("\n动作分布:")
        for network, count in sorted(action_counts.items()):
            percentage = 100 * count / len(data)
            print(f"  {network:12s}: {count:5d} ({percentage:5.1f}%)")
        
        # 平均奖励
        avg_reward = sum(p['reward'] for p in data) / len(data)
        print(f"\n平均奖励: {avg_reward:.3f}")
        
        # 可用性统计
        available_count = sum(1 for p in data if p['selected_availability'])
        availability_rate = 100 * available_count / len(data)
        print(f"网络可用率: {availability_rate:.1f}%")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
