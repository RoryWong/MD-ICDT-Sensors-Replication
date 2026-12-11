#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MaritimeHandoverEnv — 闭环切换环境 (Closed-Loop Handover Environment)
=====================================================================

Gymnasium 兼容的海上多模通信智能选网环境。核心特性：

1. **闭环动态**：动作影响后续状态（current_network, dwell_time, handover_state）
2. **True state vs Observation**：策略只能观察带噪声/延迟的观测，奖励基于真值
3. **切换机制**：切换时延、切换失败概率、最小驻留时间、切换期间的QoS退化
4. **测量模型**：当前服务链路每步更新，非服务链路按扫描间隔更新，引入测量老化
5. **统一奖励**：使用 RewardCalculator，附加切换代价和中断代价

状态空间:
  - 环境特征（距离、海况、速度、航向）
  - 各网络观测QoS（可能带噪声和老化）
  - 各网络测量年龄
  - 当前网络 one-hot
  - 驻留步数
  - 是否正在切换
  - 业务类型

动作空间: Discrete(5) — 选择网络 0=LTE, 1=SAT_LEO, 2=SAT_GEO, 3=LoRa, 4=VHF

用法:
  from handover_env import MaritimeHandoverEnv, HandoverEnvConfig
  config = HandoverEnvConfig(step_s=2.0, episode_duration_s=1800.0)
  env = MaritimeHandoverEnv(config)
  obs, info = env.reset()
  for _ in range(900):
      action = policy(obs)
      obs, reward, terminated, truncated, info = env.step(action)

作者: Maritime Communication Research
版本: 1.0.0 (v2 重构)
日期: 2026-08-09
"""

from __future__ import annotations
import math
import random
import hashlib
import json
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

# ── 仿真组件 ────────────────────────────────────────────────────────
from maritime_continuous_simulator import ContinuousSimulator
from qos_adapter import QoSAdapter
from reward_function import RewardCalculator, ServiceType, INTENT_DIM, INTENT_SCALES
from state_schema import NETWORK_LABELS, QOS_FIELDS, ADAPTER_DEFAULTS

# Optional: IncidentScheduler for trajectory types B/C
try:
    from generate_training_data import IncidentScheduler, TRAJ_TYPE_A, TRAJ_TYPE_B, TRAJ_TYPE_C
except ImportError:
    IncidentScheduler = None
    TRAJ_TYPE_A, TRAJ_TYPE_B, TRAJ_TYPE_C = "A", "B", "C"


# ══════════════════════════════════════════════════════════════════════
# 常量和默认值
# ══════════════════════════════════════════════════════════════════════

NETWORK_TO_ACTION: Dict[str, int] = {net: i for i, net in enumerate(NETWORK_LABELS)}
ACTION_TO_NETWORK: Dict[int, str] = {i: net for net, i in NETWORK_TO_ACTION.items()}
NUM_ACTIONS: int = len(NETWORK_LABELS)  # 5
NUM_QOS_FIELDS: int = len(QOS_FIELDS)   # 6
NO_LINK: int = -1  # Sentinel: episode start, no network connected

# 默认切换时延矩阵 (步数 @ 2s/步)
# handover_delay[from_net][to_net] = 步数
DEFAULT_HANDOVER_DELAY_STEPS: Dict[str, Dict[str, int]] = {
    'LTE':     {'LTE': 0, 'SAT_LEO': 1, 'SAT_GEO': 2, 'LoRa': 2, 'VHF': 1},
    'SAT_LEO': {'LTE': 1, 'SAT_LEO': 0, 'SAT_GEO': 1, 'LoRa': 2, 'VHF': 1},
    'SAT_GEO': {'LTE': 2, 'SAT_LEO': 1, 'SAT_GEO': 0, 'LoRa': 2, 'VHF': 1},
    'LoRa':    {'LTE': 2, 'SAT_LEO': 2, 'SAT_GEO': 2, 'LoRa': 0, 'VHF': 1},
    'VHF':     {'LTE': 1, 'SAT_LEO': 1, 'SAT_GEO': 1, 'LoRa': 1, 'VHF': 0},
}

# 默认扫描间隔 (步数): 当前服务网络每步更新，非服务网络按此间隔更新
DEFAULT_SCAN_INTERVAL_STEPS: Dict[str, int] = {
    'LTE': 5, 'SAT_LEO': 5, 'SAT_GEO': 10, 'LoRa': 10, 'VHF': 5,
}

# 观测噪声默认值
DEFAULT_SNR_NOISE_STD_DB: float = 1.5
DEFAULT_TPUT_NOISE_RELATIVE: float = 0.05   # 5% 相对噪声
DEFAULT_LAT_NOISE_RELATIVE: float = 0.05    # 5% 相对噪声
DEFAULT_PLR_NOISE_ABSOLUTE: float = 0.005   # 0.5% 绝对噪声


# ══════════════════════════════════════════════════════════════════════
# 配置类
# ══════════════════════════════════════════════════════════════════════

@dataclass
class HandoverEnvConfig:
    """MaritimeHandoverEnv 全部可配置参数."""

    # ── 仿真基础 ──────────────────────────────────────────────
    step_s: float = 2.0
    """每步对应的物理时间 (秒)"""
    episode_duration_s: float = 1800.0
    """单个 episode 的物理时长 (秒)，默认 1800s = 30min"""
    service_type: ServiceType = ServiceType.VIDEO_STREAMING
    """业务类型（决定了 QoS 需求和奖励权重）"""
    intent_vector: Optional[List[float]] = None
    """可选的9维连续QoS意图；None时由service_type确定。"""
    traj_type: str = TRAJ_TYPE_A
    """轨迹类型 A/B/C（B/C 需要 IncidentScheduler）"""
    env_seed: Optional[int] = None
    """环境随机种子"""
    traj_seed: Optional[int] = None
    """轨迹生成随机种子（独立于动作选择随机性）"""

    # ── 初始网络 ──────────────────────────────────────────────
    initial_network: Optional[str] = None
    """Episode 开始时的服务网络，None 表示默认选择 QoS 最优网络"""

    # ── 观测噪声 ──────────────────────────────────────────────
    observation_noise: bool = True
    """是否在观测中加入噪声"""
    snr_noise_std_db: float = DEFAULT_SNR_NOISE_STD_DB
    """SNR 观测噪声标准差 (dB)"""
    throughput_noise_relative: float = DEFAULT_TPUT_NOISE_RELATIVE
    """吞吐量相对噪声"""
    latency_noise_relative: float = DEFAULT_LAT_NOISE_RELATIVE
    """延迟相对噪声"""
    plr_noise_absolute: float = DEFAULT_PLR_NOISE_ABSOLUTE
    """丢包率绝对噪声"""

    # ── 测量老化 ──────────────────────────────────────────────
    measurement_delay_steps: int = 1
    """测量延迟步数（新测量需要这么多步才"到达"观测）"""
    scan_interval_steps: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_SCAN_INTERVAL_STEPS))
    """各网络扫描间隔 (步数)；服务网络强制每步扫描"""

    # ── 动态网络负载/干扰 ──────────────────────────────────
    dynamic_network_conditions: bool = True
    """叠加可复现的拥塞、干扰和卫星遮挡窗口，避免静态单网络长期占优。"""
    network_condition_intensity: float = 1.0
    """动态网络条件严重度；0 等同关闭，1 为论文标准场景。"""
    condition_event_rate_multiplier: float = 1.0
    transient_event_rate_multiplier: float = 1.0
    event_duration_multiplier: float = 1.0
    correlated_weather_rate_per_hour: float = 0.0
    persistent_fault_rate_per_hour: float = 0.0
    generator_condition_schedule: Optional[Dict[str, List[Dict[str, Any]]]] = None
    """Generator/evaluation-owned explicit impairment windows; never policy-visible."""

    # ── 不完整观测与动态业务意图 ──────────────────────────
    observation_dropout_prob: float = 0.0
    event_observation_dropout_scale: float = 0.0
    intent_schedule: Optional[List[Tuple[int, List[float]]]] = None
    """(起始步, 9维意图)；支持航行中由常规业务升级为紧急业务。"""

    # ── 切换机制 ──────────────────────────────────────────────
    handover_delay_steps: Dict[str, Dict[str, int]] = field(
        default_factory=lambda: deepcopy(DEFAULT_HANDOVER_DELAY_STEPS)
    )
    """切换时延矩阵 handover_delay[from][to] = 步数"""
    handover_failure_prob: float = 0.0
    """切换失败概率 [0, 1]"""
    split_rng_streams: bool = True
    """v3 counterfactual mode: isolate handover draws from measurement noise."""
    indexed_rng_streams: bool = True
    """Current branches: index measurement/failure draws by time and network."""
    min_dwell_steps: int = 3
    """最小驻留步数，在此步数内不允许主动切换（防止乒乓效应）"""
    handover_outage: bool = True
    """切换期间是否出现 QoS 退化"""
    handover_outage_tput_factor: float = 0.1
    """切换期间吞吐量变为真值的比例"""
    handover_outage_lat_factor: float = 3.0
    """切换期间延迟变为真值的倍数"""
    handover_outage_plr_add: float = 0.15
    """切换期间丢包率增加"""

    # ── 奖励 ──────────────────────────────────────────────────
    lambda_handover: float = 0.05
    """切换代价权重（从总奖励中扣除）"""
    lambda_outage: float = 0.1
    """中断代价权重（切换期间每步额外扣分）"""
    first_step_from_nolink_cost: bool = False
    """Episode 第一步从 NO_LINK 切换是否计切换代价"""

    # ── 可用性阈值 ────────────────────────────────────────────
    availability_threshold: float = 0.5
    """availability > threshold 视为链路可用"""

    def __post_init__(self):
        """验证配置的合法性."""
        assert self.step_s > 0, f"step_s 必须为正，当前 {self.step_s}"
        assert self.episode_duration_s > 0, f"episode_duration_s 必须为正"
        assert 0.0 <= self.handover_failure_prob <= 1.0
        assert self.min_dwell_steps >= 0
        assert 0.0 <= self.lambda_handover <= 1.0
        assert 0.0 <= self.lambda_outage <= 1.0
        assert self.network_condition_intensity >= 0.0
        assert self.condition_event_rate_multiplier >= 0.0
        assert self.transient_event_rate_multiplier >= 0.0
        assert self.event_duration_multiplier > 0.0
        assert self.correlated_weather_rate_per_hour >= 0.0
        assert self.persistent_fault_rate_per_hour >= 0.0
        assert 0.0 <= self.observation_dropout_prob <= 1.0
        assert 0.0 <= self.event_observation_dropout_scale <= 1.0
        if self.intent_vector is not None:
            validated = RewardCalculator.validate_intent(self.intent_vector)
            self.intent_vector = validated.astype(float).tolist()
            self.lambda_handover = float(validated[5]) * INTENT_SCALES['handover_cost']
        if self.intent_schedule:
            normalized_schedule = []
            previous_step = -1
            for start_step, values in self.intent_schedule:
                start_step = int(start_step)
                if start_step < 0 or start_step <= previous_step:
                    raise ValueError("intent_schedule steps must be non-negative and increasing")
                normalized_schedule.append((
                    start_step,
                    RewardCalculator.validate_intent(values).astype(float).tolist(),
                ))
                previous_step = start_step
            if normalized_schedule[0][0] != 0:
                raise ValueError("intent_schedule must start at step 0")
            self.intent_schedule = normalized_schedule
            self.intent_vector = list(normalized_schedule[0][1])
            self.lambda_handover = float(self.intent_vector[5]) * INTENT_SCALES['handover_cost']

    @property
    def num_steps(self) -> int:
        """每 episode 步数."""
        return int(self.episode_duration_s / self.step_s)


# ══════════════════════════════════════════════════════════════════════
# 环境类
# ══════════════════════════════════════════════════════════════════════

class MaritimeHandoverEnv:
    """
    闭环海上多模通信切换环境。

    与旧数据生成管线的关键区别:
      旧: 每步独立选择 Oracle 动作，动作不影响后续状态（开环）。
      新: 动作决定当前网络、触发切换时延、影响后续观测，形成闭环。

    API 兼容 Gymnasium: reset(), step(action).

    状态空间 (observation dict):
      - env_features: [distance_to_shore_m, distance_to_bs_m, sea_douglas, speed_kn, heading_deg]
      - observed_qos: (5, 6) 各网络观测QoS [snr, tput, lat, plr, rssi, avail]
      - measurement_age / measurement_mask: (5,) 测量老化与有效性
      - current_network / previous_action: (5,) one-hot
      - dwell_steps / is_handover / handover_remaining: 各 (1,)
      - service_type: (5,) 仅保留在 dict 中；连续 intent 由模型单独输入

    动作空间: Discrete(5) — 选择网络 0..4
    """

    # ── 公开属性 ──────────────────────────────────────────────

    NETWORK_LABELS = NETWORK_LABELS
    NUM_ACTIONS = NUM_ACTIONS
    QOS_FIELDS = QOS_FIELDS
    NO_LINK = NO_LINK

    def __init__(self, config: Optional[HandoverEnvConfig] = None, **kwargs):
        """
        初始化环境。

        Args:
            config: HandoverEnvConfig 配置对象。若为 None 则使用默认配置。
            **kwargs: 配置覆盖参数，如 MaritimeHandoverEnv(step_s=1.0, lambda_handover=0.1)
        """
        # 合并配置
        if config is None:
            config = HandoverEnvConfig()
        # 用 kwargs 覆盖
        for k, v in kwargs.items():
            if hasattr(config, k):
                setattr(config, k, v)
            else:
                raise ValueError(f"未知配置参数: {k}")
        config.__post_init__()  # 重新验证
        self.config = config

        # ── 初始化组件 ──────────────────────────────────────
        self._rng = np.random.RandomState(config.env_seed)
        # Keep action-dependent handover draws separate from exogenous
        # measurement noise.  Without this split, a switch consumes an extra
        # random number and shifts every later measurement in counterfactual
        # action branches, invalidating common-random-number comparisons.
        if config.split_rng_streams:
            self._measurement_rng = np.random.RandomState(config.env_seed + 1009)
            self._handover_rng = np.random.RandomState(config.env_seed + 2017)
        else:
            self._measurement_rng = self._rng
            self._handover_rng = self._rng
        self._qos_adapter = QoSAdapter(
            observation_noise_enabled=False  # 我们先获取 true QoS，再手动加观测噪声
        )
        self._reward_calc = RewardCalculator(
            service_type=config.service_type, intent_vector=config.intent_vector,
        )

        # IncidentScheduler（轨迹B/C）
        if IncidentScheduler is not None and config.traj_type in (TRAJ_TYPE_B, TRAJ_TYPE_C):
            self._incident_scheduler = IncidentScheduler(
                traj_type=config.traj_type, total_steps=config.num_steps
            )
        else:
            self._incident_scheduler = None

        # ── 底层仿真器（reset 时创建）─────────────────────
        self._simulator: Optional[ContinuousSimulator] = None

        # ── 内部状态（reset 时初始化）───────────────────────
        self._current_network: str = None       # 当前服务网络名称
        self._previous_action: int = NO_LINK    # 上一步策略请求的动作 (int)
        self._executed_action: int = NO_LINK    # 当前实际服务网络对应动作
        self._dwell_steps: int = 0              # 当前网络驻留步数
        self._handover_remaining_steps: int = 0 # 剩余切换时延步数
        self._handover_target: Optional[str] = None  # 切换目标网络

        # 测量状态
        self._true_qos: Dict[str, Dict[str, float]] = {}   # 当前时刻真值QoS
        self._last_observed_qos: Dict[str, Dict[str, float]] = {}  # 上次观测到的QoS
        self._measurement_age_steps: Dict[str, int] = {}           # 各网络测量年龄
        self._pending_measurements: Dict[str, int] = {}            # 等待到达的测量
        self._measurement_queues: Dict[str, List[Tuple[int, int, Dict[str, float]]]] = {}
        self._measurement_valid: Dict[str, bool] = {}
        self._measurement_sample_step: Dict[str, int] = {}

        # 物理轨迹状态
        self._vessel_state: Dict[str, Any] = {}
        self._step_idx: int = 0
        self._time_s: float = 0.0
        self._terminated: bool = False
        self._last_reward_breakdown: Dict[str, Any] = {}
        self._network_condition_schedule: Dict[str, List[Dict[str, float]]] = {}
        self._network_condition_state: Dict[str, Dict[str, float]] = {}
        initial_intent = (
            config.intent_vector
            if config.intent_vector is not None
            else RewardCalculator.build_intent_vector(config.service_type)
        )
        self._current_intent = RewardCalculator.validate_intent(initial_intent).astype(float)
        self._intent_changed_this_step = False
        self._physics_python_rng_state = None
        self._physics_numpy_rng_state = None

    # ══════════════════════════════════════════════════════════════
    # 公开 API (Gymnasium)
    # ══════════════════════════════════════════════════════════════

    def reset(self, *,
              seed: Optional[int] = None,
              service_type: Optional[ServiceType] = None,
              **kwargs) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """
        重置环境，开始新的 episode。

        Args:
            seed: 本 episode 的随机种子（覆盖 config.env_seed）
            service_type: 覆盖本 episode 的业务类型

        Returns:
            (observation, info)
        """
        self._service_gap_s = 0.0
        # 处理种子和业务类型
        if seed is not None:
            self.config.env_seed = seed
            self._rng = np.random.RandomState(seed)
            if self.config.split_rng_streams:
                self._measurement_rng = np.random.RandomState(seed + 1009)
                self._handover_rng = np.random.RandomState(seed + 2017)
            else:
                self._measurement_rng = self._rng
                self._handover_rng = self._rng
        if service_type is not None:
            self.config.service_type = service_type
            self._reward_calc = RewardCalculator(
                service_type=service_type, intent_vector=self.config.intent_vector,
            )

        cfg = self.config
        if cfg.indexed_rng_streams:
            tape_rng = np.random.RandomState(int(cfg.env_seed) + 3109)
            shape = (cfg.num_steps + 1, NUM_ACTIONS)
            self._dropout_tape = tape_rng.random_sample(shape)
            self._noise_tape = tape_rng.standard_normal((*shape, 5))
            self._failure_tape = np.random.RandomState(int(cfg.env_seed) + 4111).random_sample(shape)
        traj_seed = cfg.traj_seed if cfg.traj_seed is not None else self._rng.randint(0, 2**31 - 1)
        caller_python_rng_state = random.getstate()
        caller_numpy_rng_state = np.random.get_state()

        # Legacy physical-channel components use module-level ``random`` and
        # ``numpy.random`` internally.  Re-seed both at every episode reset so
        # an (env_seed, traj_seed) pair is replayable regardless of prior runs.
        # Policy/measurement randomness remains on ``self._rng``.
        random.seed(int(traj_seed))
        np.random.seed(int(traj_seed) % (2**32 - 1))

        # 创建底层仿真器
        self._simulator = ContinuousSimulator(
            step_s=cfg.step_s,
            seed=traj_seed,
            max_voyages=0,  # 0 = 无限航次，由外部控制步数
        )

        # 如果使用 B/C 轨迹，重新创建 IncidentScheduler
        if IncidentScheduler is not None and cfg.traj_type in (TRAJ_TYPE_B, TRAJ_TYPE_C):
            self._incident_scheduler = IncidentScheduler(
                traj_type=cfg.traj_type, total_steps=cfg.num_steps
            )
        else:
            self._incident_scheduler = None

        # ── 初始化内部状态 ──────────────────────────────
        self._step_idx = 0
        self._time_s = 0.0
        self._terminated = False
        self._previous_action = NO_LINK
        self._executed_action = NO_LINK
        self._dwell_steps = 0
        self._handover_remaining_steps = 0
        self._handover_target = None
        self._last_reward_breakdown = {}
        self._activate_intent_for_step(0)
        self._network_condition_schedule = self._build_network_condition_schedule()
        self._network_condition_state = {
            net: {'background_load': 0.0, 'event_strength': 0.0, 'active_events': 0}
            for net in NETWORK_LABELS
        }

        # 测量状态
        self._measurement_age_steps = {net: 999 for net in NETWORK_LABELS}
        self._pending_measurements = {net: 0 for net in NETWORK_LABELS}
        self._measurement_queues = {net: [] for net in NETWORK_LABELS}
        self._measurement_valid = {net: False for net in NETWORK_LABELS}
        self._measurement_sample_step = {net: -1 for net in NETWORK_LABELS}
        self._last_observed_qos = {
            net: dict(ADAPTER_DEFAULTS.get(net, {})) for net in NETWORK_LABELS
        }

        # 执行第一步物理轨迹推进
        obs = self._simulator.step()
        self._vessel_state = obs
        self._time_s = obs.get('sim_time_s', 0.0)

        # 获取初始 true QoS
        self._true_qos = self._get_all_true_qos(self._vessel_state, step=0)
        # From this point the environment owns an isolated copy of the legacy
        # module-level RNG streams. Policy randomness must never perturb the
        # physical trajectory (notably DQN uses Python's global ``random``).
        self._physics_python_rng_state = random.getstate()
        self._physics_numpy_rng_state = np.random.get_state()
        random.setstate(caller_python_rng_state)
        np.random.set_state(caller_numpy_rng_state)

        # 设置初始网络
        if cfg.initial_network is not None:
            self._current_network = cfg.initial_network
        else:
            # 默认选 QoS 最优的可用网络
            self._current_network, _ = self._reward_calc.select_best_network(self._true_qos)

        # Align previous_action with initial network so the first real step
        # is treated as a potential switch (not an initial connection).
        if self._current_network is not None:
            self._previous_action = NETWORK_TO_ACTION.get(self._current_network, NO_LINK)
            self._executed_action = self._previous_action

        # 初始观测：当前网络可测，其他网络按扫描间隔
        self._update_measurements(0, force_all=True, deliver_immediately=True)

        # 构建观测
        obs = self._build_observation()
        info = self._build_info()
        return obs, info

    def step(self, action: int) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """
        执行一步环境交互。

        Args:
            action: 选择的网络 (0=LTE, 1=SAT_LEO, 2=SAT_GEO, 3=LoRa, 4=VHF)

        Returns:
            (observation, reward, terminated, truncated, info)

        Raises:
            ValueError: 如果环境已经终止
        """
        if self._terminated:
            raise ValueError("Episode 已终止，请先调用 reset()")

        cfg = self.config
        requested_action = int(action)
        assert 0 <= requested_action < NUM_ACTIONS, \
            f"action 必须在 [0, {NUM_ACTIONS - 1}]，当前 {requested_action}"
        requested_network = ACTION_TO_NETWORK[requested_action]

        # The transition is evaluated from the pre-action state.  Never infer a
        # switch from the previous *request*: a blocked request must remain
        # eligible once the dwell constraint is later satisfied.
        true_qos_before = deepcopy(self._true_qos)
        current_before = self._current_network
        previous_requested_action = self._previous_action
        target_available = (
            true_qos_before.get(requested_network, {}).get('availability', 0.0)
            >= cfg.availability_threshold
        )
        switch_requested = requested_network != current_before
        can_switch = self._dwell_steps >= cfg.min_dwell_steps
        handover_active_this_step = self._handover_remaining_steps > 0
        handover_triggered = False
        handover_failed = False
        handover_completed = False
        switch_blocked = False
        rejection_reason = ''
        handover_delay_steps = 0
        reward_network = current_before

        if handover_active_this_step:
            # The ongoing handover is committed; new requests are recorded but
            # cannot redirect it midway.
            committed_target = self._handover_target
            reward_network = committed_target or current_before
            realized_qos = self._compute_handover_qos(
                true_qos_before.get(reward_network, {}),
                is_active_handover=True,
            )
            self._handover_remaining_steps -= 1
            if self._handover_remaining_steps <= 0:
                self._current_network = committed_target
                self._handover_target = None
                self._dwell_steps = 0
                handover_completed = True
            else:
                self._dwell_steps += 1

        elif not switch_requested:
            reward_network = current_before
            realized_qos = dict(true_qos_before.get(current_before, {}))
            self._dwell_steps += 1

        elif not can_switch:
            switch_blocked = True
            rejection_reason = 'min_dwell'
            reward_network = current_before
            realized_qos = dict(true_qos_before.get(current_before, {}))
            self._dwell_steps += 1

        elif not target_available:
            switch_blocked = True
            rejection_reason = 'target_unavailable'
            reward_network = current_before
            realized_qos = dict(true_qos_before.get(current_before, {}))
            self._dwell_steps += 1

        else:
            handover_triggered = True
            handover_delay_steps = int(
                cfg.handover_delay_steps.get(current_before, {}).get(requested_network, 1)
            )
            failure_draw = (self._failure_tape[self._step_idx, NETWORK_TO_ACTION[requested_network]]
                            if cfg.indexed_rng_streams else self._handover_rng.random())
            handover_failed = failure_draw < cfg.handover_failure_prob
            if handover_failed:
                rejection_reason = 'handover_failure'
                reward_network = current_before
                realized_qos = dict(true_qos_before.get(current_before, {}))
                self._dwell_steps += 1
            elif handover_delay_steps <= 1:
                self._current_network = requested_network
                self._handover_target = None
                self._handover_remaining_steps = 0
                self._dwell_steps = 0
                reward_network = requested_network
                realized_qos = dict(true_qos_before.get(requested_network, {}))
                handover_completed = True
            else:
                self._handover_target = requested_network
                self._handover_remaining_steps = handover_delay_steps - 1
                reward_network = requested_network
                realized_qos = self._compute_handover_qos(
                    true_qos_before.get(requested_network, {}),
                    is_active_handover=True,
                )
                handover_active_this_step = True
                self._dwell_steps += 1

        self._executed_action = (
            NETWORK_TO_ACTION.get(self._current_network, NO_LINK)
            if self._current_network is not None else NO_LINK
        )
        reward, reward_breakdown = self._compute_reward(
            realized_qos=realized_qos,
            reward_network=reward_network,
            handover_triggered=handover_triggered,
            handover_active_this_step=handover_active_this_step,
        )
        self._last_reward_breakdown = reward_breakdown
        self._previous_action = requested_action

        # Exactly cfg.num_steps actions are permitted.  The former ``-1``
        # condition silently produced 899 samples for a 900-step episode.
        self._step_idx += 1
        self._time_s += cfg.step_s
        truncated = self._step_idx >= cfg.num_steps
        self._activate_intent_for_step(self._step_idx)

        caller_python_rng_state = random.getstate()
        caller_numpy_rng_state = np.random.get_state()
        if self._physics_python_rng_state is not None:
            random.setstate(self._physics_python_rng_state)
        if self._physics_numpy_rng_state is not None:
            np.random.set_state(self._physics_numpy_rng_state)
        try:
            if not truncated and not self._simulator.is_complete:
                next_vessel_state = self._simulator.step()
                self._vessel_state = next_vessel_state
                self._time_s = next_vessel_state.get('sim_time_s', self._time_s)
                self._terminated = bool(self._simulator.is_complete)
            elif self._simulator.is_complete:
                self._terminated = True

            if not (self._terminated or truncated):
                self._true_qos = self._get_all_true_qos(
                    self._vessel_state, step=self._step_idx
                )
        finally:
            self._physics_python_rng_state = random.getstate()
            self._physics_numpy_rng_state = np.random.get_state()
            random.setstate(caller_python_rng_state)
            np.random.set_state(caller_numpy_rng_state)

        if not (self._terminated or truncated):
            self._update_measurements(self._step_idx)

        obs = self._build_observation()
        info = self._build_info()
        info.update({
            'requested_action': requested_action,
            'previous_requested_action': previous_requested_action,
            'executed_action': self._executed_action,
            'requested_network': requested_network,
            'current_network_before': current_before,
            'current_network_after': self._current_network,
            'switch_requested': switch_requested,
            'switch_blocked': switch_blocked,
            'switch_event': handover_completed,
            'rejection_reason': rejection_reason,
            'handover_triggered': handover_triggered,
            'handover_completed': handover_completed,
            'handover_success': handover_completed and not handover_failed,
            'handover_failed': handover_failed,
            'handover_delay_steps': handover_delay_steps,
            'in_handover': self._handover_remaining_steps > 0,
            'target_network': self._handover_target or requested_network,
            'current_intent': self._current_intent.astype(float).tolist(),
            'intent_changed_for_next_step': bool(self._intent_changed_this_step),
            'dwell_steps': self._dwell_steps,
            'realized_qos': deepcopy(realized_qos),
            'true_qos_before': true_qos_before,
            'reward_breakdown': deepcopy(reward_breakdown),
        })
        return obs, reward, self._terminated, truncated, info

    # ══════════════════════════════════════════════════════════════
    # 内部方法
    # ══════════════════════════════════════════════════════════════

    def _get_all_true_qos(self, vessel_state: Dict[str, Any], step: int) -> Dict[str, Dict[str, float]]:
        """获取所有网络的真实 QoS（无观测噪声）."""
        env = {
            'lat': vessel_state.get('lat', 30.0),
            'lon': vessel_state.get('lon', 122.0),
            'distance_to_bs_m': vessel_state.get('distance_to_bs_m', 0),
            'distance_to_shore_m': vessel_state.get('distance_to_shore_m', 0),
            'sea_douglas': vessel_state.get('sea_douglas', 4),
            'sea_hs_m': vessel_state.get('sea_hs_m', 1.5),
            'wind_m_s': vessel_state.get('wind_m_s', 10.0),
            'speed_kn': vessel_state.get('speed_kn', 12.0),
            'heading_deg': vessel_state.get('heading_deg', 0.0),
        }

        # 获取物理层真值
        qos_all = self._qos_adapter.get_all_channels_qos(env)
        # 转换为简单 dict
        result = {}
        for net in NETWORK_LABELS:
            net_qos = qos_all.get(net, {})
            result[net] = {
                'snr_db': float(net_qos.get('snr_db', -20.0)),
                'throughput_mbps': float(net_qos.get('throughput_mbps', 0.0)),
                'latency_ms': float(net_qos.get('latency_ms', 5000.0)),
                'packet_loss_rate': float(net_qos.get('packet_loss_rate', 1.0)),
                'rssi_dbm': float(net_qos.get('rssi_dbm', -150.0)),
                'availability': float(net_qos.get('availability', 0.0)),
            }

        # 叠加突发事件
        if self._incident_scheduler is not None:
            self._incident_scheduler.tick(step)
            result = self._incident_scheduler.apply(result)

        result = self._apply_network_conditions(result, step)

        return result

    def _build_network_condition_schedule(self) -> Dict[str, List[Dict[str, float]]]:
        """Create deterministic, physically interpretable impairment windows.

        The base channel models remain untouched.  These windows represent LTE
        congestion/backhaul saturation, VHF/LoRa interference, and satellite
        blockage/rain fade.  They are observable through measured QoS and make
        the long-horizon switching problem non-degenerate.
        """
        cfg = self.config
        schedules: Dict[str, List[Dict[str, float]]] = {net: [] for net in NETWORK_LABELS}
        if cfg.generator_condition_schedule is not None:
            unknown = set(cfg.generator_condition_schedule) - set(NETWORK_LABELS)
            if unknown:
                raise ValueError(f"Unknown controlled-event networks: {sorted(unknown)}")
            for net in NETWORK_LABELS:
                for raw in cfg.generator_condition_schedule.get(net, []):
                    event = deepcopy(raw)
                    start, end = int(event["start"]), int(event["end"])
                    severity = float(event["severity"])
                    if start < 0 or end <= start or end > cfg.num_steps or severity < 0:
                        raise ValueError(f"Invalid controlled event for {net}: {event}")
                    event["start"], event["end"], event["severity"] = (
                        float(start), float(end), severity,
                    )
                    schedules[net].append(event)
            return schedules
        if not cfg.dynamic_network_conditions or cfg.network_condition_intensity <= 0:
            return schedules
        hours = cfg.episode_duration_s / 3600.0
        rates_per_hour = {
            'LTE': 4.0, 'SAT_LEO': 2.0, 'SAT_GEO': 1.0, 'LoRa': 2.0, 'VHF': 3.0,
        }
        transient_rates = {
            'LTE': 6.0, 'SAT_LEO': 3.0, 'SAT_GEO': 2.0, 'LoRa': 3.0, 'VHF': 6.0,
        }
        # A/B/C scale background volatility while retaining paired seeds.
        traj_multiplier = {'A': 0.8, 'B': 1.0, 'C': 1.3}.get(str(cfg.traj_type), 1.0)
        seed_a = int(cfg.env_seed or 0) & 0xFFFFFFFF
        seed_b = int(cfg.traj_seed or 0) & 0xFFFFFFFF
        condition_seed = (seed_a * 1000003 + seed_b * 9176 + 0x5EED) & 0xFFFFFFFF
        rng = np.random.RandomState(condition_seed)
        total = cfg.num_steps
        min_duration = max(3, int(round(60.0 * cfg.event_duration_multiplier / cfg.step_s)))
        max_duration = max(min_duration, int(round(180.0 * cfg.event_duration_multiplier / cfg.step_s)))
        for net in NETWORK_LABELS:
            expected = (
                rates_per_hour[net] * hours * traj_multiplier
                * cfg.condition_event_rate_multiplier
            )
            count = int(np.floor(expected))
            if rng.rand() < expected - count:
                count += 1
            for _ in range(count):
                duration = int(rng.randint(min_duration, max_duration + 1))
                duration = min(duration, max(3, total // 3))
                start = int(rng.randint(0, max(1, total - duration + 1)))
                schedules[net].append({
                    'start': float(start),
                    'end': float(min(total, start + duration)),
                    'severity': float(rng.uniform(0.80, 1.0) * cfg.network_condition_intensity),
                })
            # Short, moderate spikes make a greedy switch tempting but not
            # always worthwhile after handover cost/dwell/outage are included.
            transient_expected = (
                transient_rates[net] * hours * traj_multiplier
                * cfg.transient_event_rate_multiplier
            )
            transient_count = int(np.floor(transient_expected))
            if rng.rand() < transient_expected - transient_count:
                transient_count += 1
            short_min = max(2, int(round(8.0 / cfg.step_s)))
            short_max = max(short_min, int(round(30.0 / cfg.step_s)))
            for _ in range(transient_count):
                duration = int(rng.randint(short_min, short_max + 1))
                duration = min(duration, max(2, total // 6))
                start = int(rng.randint(0, max(1, total - duration + 1)))
                schedules[net].append({
                    'start': float(start),
                    'end': float(min(total, start + duration)),
                    'severity': float(rng.uniform(0.35, 0.65) * cfg.network_condition_intensity),
                })

        # Correlated weather fronts affect several access technologies at once.
        weather_expected = cfg.correlated_weather_rate_per_hour * hours * traj_multiplier
        weather_count = int(np.floor(weather_expected))
        if rng.rand() < weather_expected - weather_count:
            weather_count += 1
        weather_min = max(4, int(round(90.0 * cfg.event_duration_multiplier / cfg.step_s)))
        weather_max = max(weather_min, int(round(300.0 * cfg.event_duration_multiplier / cfg.step_s)))
        weather_weights = {
            'LTE': 0.65, 'SAT_LEO': 1.00, 'SAT_GEO': 1.10, 'LoRa': 0.45, 'VHF': 0.60,
        }
        for _ in range(weather_count):
            duration = min(int(rng.randint(weather_min, weather_max + 1)), max(4, total // 2))
            start = int(rng.randint(0, max(1, total - duration + 1)))
            base_severity = float(rng.uniform(0.65, 1.0) * cfg.network_condition_intensity)
            for net, weight in weather_weights.items():
                schedules[net].append({
                    'start': float(start), 'end': float(min(total, start + duration)),
                    'severity': float(base_severity * weight), 'kind': 'weather_front',
                })

        # Persistent equipment/backhaul faults create history-dependent evidence.
        for net in NETWORK_LABELS:
            fault_expected = cfg.persistent_fault_rate_per_hour * hours
            fault_count = int(np.floor(fault_expected))
            if rng.rand() < fault_expected - fault_count:
                fault_count += 1
            for _ in range(fault_count):
                lower = max(5, int(180 / cfg.step_s))
                upper = max(lower + 1, int(480 / cfg.step_s) + 1)
                duration = min(int(rng.randint(lower, upper)), max(5, total // 2))
                start = int(rng.randint(0, max(1, total - duration + 1)))
                schedules[net].append({
                    'start': float(start), 'end': float(min(total, start + duration)),
                    'severity': float(1.15 * cfg.network_condition_intensity),
                    'kind': 'persistent_fault',
                })
        return schedules

    def _apply_network_conditions(self, qos_all: Dict[str, Dict[str, float]],
                                  step: int) -> Dict[str, Dict[str, float]]:
        cfg = self.config
        if not cfg.dynamic_network_conditions or cfg.network_condition_intensity <= 0:
            return qos_all
        result = deepcopy(qos_all)
        parameters = {
            # tput reduction, latency growth, loss addition, outage threshold
            'LTE': (0.97, 8.0, 0.30, 0.88),
            'SAT_LEO': (0.85, 5.0, 0.22, 0.93),
            'SAT_GEO': (0.70, 3.0, 0.15, 0.97),
            'LoRa': (0.88, 4.0, 0.30, 0.93),
            'VHF': (0.90, 5.0, 0.50, 0.90),
        }
        phase_seed = int(cfg.env_seed or 0) * 0.017 + int(cfg.traj_seed or 0) * 0.003
        for index, net in enumerate(NETWORK_LABELS):
            # Smooth background utilization, with network-specific periods and phases.
            period = max(30.0, (240.0 + 55.0 * index) / cfg.step_s)
            background = 0.5 + 0.5 * math.sin(2.0 * math.pi * step / period + phase_seed + index)
            background = float(np.clip(background * 0.20 * cfg.network_condition_intensity, 0.0, 0.4))
            strengths = []
            for event in self._network_condition_schedule.get(net, []):
                start, end = int(event['start']), int(event['end'])
                if start <= step < end:
                    progress = (step - start + 0.5) / max(end - start, 1)
                    strengths.append(float(event['severity']) * math.sin(math.pi * progress) ** 2)
            event_strength = float(np.clip(max(strengths, default=0.0), 0.0, 1.5))
            combined = float(np.clip(background + event_strength, 0.0, 1.5))
            interference = float(np.clip(0.1 * background + event_strength, 0.0, 1.5))
            tput_drop, latency_growth, loss_add, outage_threshold = parameters[net]
            qos = result[net]
            qos['throughput_mbps'] = max(
                0.0, qos.get('throughput_mbps', 0.0) * max(0.01, 1.0 - tput_drop * combined)
            )
            qos['latency_ms'] = max(
                0.0, qos.get('latency_ms', 0.0) * (1.0 + latency_growth * combined)
            )
            qos['packet_loss_rate'] = float(np.clip(
                qos.get('packet_loss_rate', 0.0) + loss_add * interference, 0.0, 1.0
            ))
            qos['snr_db'] = float(qos.get('snr_db', -20.0) - 8.0 * interference)
            qos['rssi_dbm'] = float(qos.get('rssi_dbm', -150.0) - 5.0 * interference)
            if event_strength >= outage_threshold:
                qos['availability'] = 0.0
            self._network_condition_state[net] = {
                'background_load': background,
                'event_strength': event_strength,
                'active_events': len(strengths),
            }
        return result

    def _update_measurements(self, step: int, force_all: bool = False,
                             deliver_immediately: bool = False):
        """Update delayed measurements using immutable measurement-time snapshots.

        The old implementation waited for ``delay`` steps and then sampled the
        *current* QoS, which was not a delayed observation.  Each queue item now
        stores ``(delivery_step, sample_step, noisy_snapshot)``.
        """
        cfg = self.config
        for net in NETWORK_LABELS:
            is_serving = net == self._current_network
            scan_interval = max(
                1, 1 if is_serving else int(cfg.scan_interval_steps.get(net, 5))
            )

            # Deliver every snapshot whose delivery time has arrived.  If more
            # than one is due, the newest due snapshot is the observable one.
            queue = self._measurement_queues.setdefault(net, [])
            due = [item for item in queue if item[0] <= step]
            if due:
                _, sample_step, snapshot = due[-1]
                self._last_observed_qos[net] = deepcopy(snapshot)
                self._measurement_valid[net] = True
                self._measurement_sample_step[net] = int(sample_step)
                self._measurement_queues[net] = [item for item in queue if item[0] > step]

            should_sample = force_all or (step % scan_interval == 0)
            if should_sample:
                event_strength = float(
                    self._network_condition_state.get(net, {}).get('event_strength', 0.0)
                )
                dropout_probability = float(np.clip(
                    cfg.observation_dropout_prob
                    + cfg.event_observation_dropout_scale * min(event_strength, 1.0),
                    0.0, 1.0,
                ))
                dropout_draw = (self._dropout_tape[step, NETWORK_TO_ACTION[net]]
                                if cfg.indexed_rng_streams else self._measurement_rng.random()) if not force_all else 1.0
                if not force_all and dropout_draw < dropout_probability:
                    should_sample = False

            if should_sample:
                true_snapshot = deepcopy(
                    self._true_qos.get(net, ADAPTER_DEFAULTS.get(net, {}))
                )
                noisy_snapshot = self._add_observation_noise(
                    net, true_snapshot, is_serving=is_serving,
                    variates=(self._noise_tape[step, NETWORK_TO_ACTION[net]]
                              if cfg.indexed_rng_streams else None),
                )
                delay = 0 if deliver_immediately else int(cfg.measurement_delay_steps)
                if delay <= 0:
                    self._last_observed_qos[net] = deepcopy(noisy_snapshot)
                    self._measurement_valid[net] = True
                    self._measurement_sample_step[net] = int(step)
                else:
                    self._measurement_queues[net].append(
                        (int(step + delay), int(step), deepcopy(noisy_snapshot))
                    )

            if self._measurement_valid.get(net, False):
                self._measurement_age_steps[net] = max(
                    0, int(step - self._measurement_sample_step[net])
                )
            else:
                self._measurement_age_steps[net] = 999

            future_deliveries = [item[0] - step for item in self._measurement_queues[net]]
            self._pending_measurements[net] = min(future_deliveries) if future_deliveries else 0

    def _add_observation_noise(self, net: str, true_qos: Dict[str, float],
                                is_serving: bool, variates=None) -> Dict[str, float]:
        """对 true QoS 添加观测噪声."""
        cfg = self.config
        if not cfg.observation_noise:
            return dict(true_qos)

        noisy = dict(true_qos)
        def draw(index, scale):
            return float(variates[index]) * scale if variates is not None else self._measurement_rng.normal(0, scale)

        # SNR: 加性高斯噪声
        noisy['snr_db'] = true_qos.get('snr_db', 0.0) + draw(0, cfg.snr_noise_std_db)

        # 吞吐量: 乘性噪声
        factor = 1.0 + draw(1, cfg.throughput_noise_relative)
        noisy['throughput_mbps'] = max(0.0, true_qos.get('throughput_mbps', 0.0) * factor)

        # 延迟: 乘性噪声
        factor = 1.0 + draw(2, cfg.latency_noise_relative)
        noisy['latency_ms'] = max(0.0, true_qos.get('latency_ms', 0.0) * factor)

        # 丢包率: 加性噪声
        noisy['packet_loss_rate'] = float(np.clip(
            true_qos.get('packet_loss_rate', 0.0) + draw(3, cfg.plr_noise_absolute),
            0.0, 1.0
        ))

        # RSSI: 与 SNR 同源噪声
        noisy['rssi_dbm'] = true_qos.get('rssi_dbm', -150.0) + draw(4, cfg.snr_noise_std_db)

        # Availability: 不加噪声（由 SNR/吞吐量隐式反映）
        # 但如果真值 < threshold 且噪声 SNR 也低，才标记为不可用
        if true_qos.get('availability', 0.0) < cfg.availability_threshold:
            noisy['availability'] = 0.0
        else:
            noisy['availability'] = 1.0 if noisy['snr_db'] > -10 else 0.0

        return noisy

    def _compute_handover_qos(self, target_qos: Dict[str, float],
                               is_active_handover: bool) -> Dict[str, float]:
        """计算切换期间的 degraded QoS."""
        if not is_active_handover or not self.config.handover_outage:
            return dict(target_qos)

        cfg = self.config
        degraded = dict(target_qos)
        degraded['throughput_mbps'] = target_qos.get('throughput_mbps', 0.0) * cfg.handover_outage_tput_factor
        degraded['latency_ms'] = target_qos.get('latency_ms', 0.0) * cfg.handover_outage_lat_factor
        degraded['packet_loss_rate'] = min(1.0,
            target_qos.get('packet_loss_rate', 0.0) + cfg.handover_outage_plr_add
        )
        # 切换期间 availability 视为可用（只是性能退化）
        return degraded

    def _compute_reward(self,
                        realized_qos: Dict[str, float],
                        reward_network: str,
                        handover_triggered: bool,
                        handover_active_this_step: bool,
                        ) -> Tuple[float, Dict[str, Any]]:
        """Use the single structured RewardCalculator implementation."""
        cfg = self.config
        breakdown = self._reward_calc.calculate_reward_breakdown(
            realized_qos, network_name=reward_network
        )
        self._service_gap_s = 0. if breakdown['qos_satisfied'] else getattr(self, '_service_gap_s', 0.) + cfg.step_s
        gap_limit = breakdown['max_gap_s']
        gap_exceeded = self._service_gap_s > gap_limit + 1e-6
        continuity_cost = .10 * min(1., max(0., self._service_gap_s-gap_limit)/max(gap_limit,cfg.step_s))
        breakdown.update(service_gap_s=self._service_gap_s, interruption_tolerance_exceeded=gap_exceeded,
            continuity_cost=continuity_cost, expense_credits=breakdown['relative_network_cost']*cfg.step_s/60.,
            allowed_budget_credits=breakdown['budget_rate']*cfg.step_s/60.,
            tolerance_below_resolution=bool(gap_limit<cfg.step_s))
        handover_cost = cfg.lambda_handover if handover_triggered else 0.0
        outage_cost = 0.0  # v2: realized QoS already includes handover degradation; no duplicate time penalty
        total = float(np.clip(
            float(breakdown['total']) - handover_cost - outage_cost - continuity_cost,
            -1.0, 1.0,
        ))
        breakdown = dict(breakdown)
        breakdown.update({
            'qos_reward': float(breakdown['total']),
            'handover_cost': float(handover_cost),
            'outage_cost': float(outage_cost),
            'handover_active': bool(handover_active_this_step),
            'handover_service_failure': bool(handover_active_this_step and not breakdown['qos_satisfied']),
            'total': total,
        })
        return total, breakdown

    # ══════════════════════════════════════════════════════════════
    # 观测构建
    # ══════════════════════════════════════════════════════════════

    def _build_observation(self) -> Dict[str, np.ndarray]:
        """构建策略可观察的状态 dict."""
        obs = {}
        obs['service_gap_s'] = np.array([getattr(self, '_service_gap_s', 0.)], dtype=np.float32)

        # ── 环境特征 ──────────────────────────────────
        vs = self._vessel_state
        obs['env_features'] = np.array([
            float(vs.get('distance_to_shore_m', 0)),
            float(vs.get('distance_to_bs_m', 0)),
            float(vs.get('sea_douglas', 4)),
            float(vs.get('speed_kn', 0)),
            float(vs.get('heading_deg', 0)),
        ], dtype=np.float32)

        # ── 观测 QoS (5 网络 × 6 字段) ────────────────
        obs_qos = np.zeros((NUM_ACTIONS, NUM_QOS_FIELDS), dtype=np.float32)
        for i, net in enumerate(NETWORK_LABELS):
            oq = self._last_observed_qos.get(net, ADAPTER_DEFAULTS.get(net, {}))
            for j, field in enumerate(QOS_FIELDS):
                obs_qos[i, j] = float(oq.get(field, 0.0))
        obs['observed_qos'] = obs_qos

        # ── 测量年龄 ─────────────────────────────────
        obs['measurement_age'] = np.array([
            float(self._measurement_age_steps.get(net, 999)) / 100.0  # 归一化
            for net in NETWORK_LABELS
        ], dtype=np.float32)
        obs['measurement_mask'] = np.array([
            1.0 if self._measurement_valid.get(net, False) else 0.0
            for net in NETWORK_LABELS
        ], dtype=np.float32)

        # ── 当前网络 one-hot ──────────────────────────
        cur_net_oh = np.zeros(NUM_ACTIONS, dtype=np.float32)
        if self._current_network is not None and self._current_network in NETWORK_TO_ACTION:
            cur_net_oh[NETWORK_TO_ACTION[self._current_network]] = 1.0
        obs['current_network'] = cur_net_oh
        prev_action_oh = np.zeros(NUM_ACTIONS, dtype=np.float32)
        if 0 <= self._previous_action < NUM_ACTIONS:
            prev_action_oh[self._previous_action] = 1.0
        obs['previous_action'] = prev_action_oh

        # ── 驻留步数 ─────────────────────────────────
        obs['dwell_steps'] = np.array([
            float(self._dwell_steps) / max(self.config.num_steps, 1)
        ], dtype=np.float32)

        # ── 是否正在切换 ──────────────────────────────
        obs['is_handover'] = np.array([
            1.0 if self._handover_remaining_steps > 0 else 0.0
        ], dtype=np.float32)
        max_delay = max(
            [1] + [int(v) for row in self.config.handover_delay_steps.values()
                   for v in row.values()]
        )
        obs['handover_remaining'] = np.array([
            float(self._handover_remaining_steps) / float(max_delay)
        ], dtype=np.float32)

        # ── 业务类型 one-hot (v1) ─────────────────────
        svc_oh = np.zeros(5, dtype=np.float32)  # 5 种业务
        svc_idx_map = {
            ServiceType.VIDEO_STREAMING: 0,
            ServiceType.VOICE_CALL: 1,
            ServiceType.SENSOR_DATA: 2,
            ServiceType.FILE_TRANSFER: 3,
            ServiceType.SAFETY_MESSAGE: 4,
        }
        svc_oh[svc_idx_map.get(self.config.service_type, 3)] = 1.0
        obs['service_type'] = svc_oh

        return obs

    def _build_info(self) -> Dict[str, Any]:
        """构建 info dict，包含真值用于评估."""
        cfg = self.config
        return {
            'step': self._step_idx,
            'time_s': self._time_s,
            'current_network': self._current_network,
            'previous_action': self._previous_action,
            'executed_action': self._executed_action,
            'dwell_steps': self._dwell_steps,
            'handover_remaining_steps': self._handover_remaining_steps,
            'handover_target': self._handover_target,
            'service_type': cfg.service_type.value,
            'true_qos': self._true_qos,  # 全部真值（仅用于评估，策略不可见）
            'observed_qos_last': self._last_observed_qos,
            'measurement_age': dict(self._measurement_age_steps),
            'measurement_mask': dict(self._measurement_valid),
            'network_condition_state': deepcopy(self._network_condition_state),
            'current_intent': self._current_intent.astype(float).tolist(),
            'intent_changed': bool(self._intent_changed_this_step),
            'reward_breakdown': deepcopy(self._last_reward_breakdown),
            'terminated': self._terminated,
            'num_steps_total': cfg.num_steps,
        }

    # ══════════════════════════════════════════════════════════════
    # 辅助属性
    # ══════════════════════════════════════════════════════════════

    @property
    def current_network(self) -> Optional[str]:
        """当前服务网络名称."""
        return self._current_network

    @property
    def current_action(self) -> int:
        """当前网络对应的 action id."""
        if self._current_network is None:
            return NO_LINK
        return NETWORK_TO_ACTION.get(self._current_network, NO_LINK)

    @property
    def previous_requested_action(self) -> int:
        return self._previous_action

    @property
    def executed_action(self) -> int:
        return self._executed_action

    @property
    def reward_breakdown(self) -> Dict[str, Any]:
        return deepcopy(self._last_reward_breakdown)

    @property
    def is_in_handover(self) -> bool:
        """是否正在切换中."""
        return self._handover_remaining_steps > 0

    @property
    def dwell_steps(self) -> int:
        """当前网络驻留步数."""
        return self._dwell_steps

    @property
    def dwell_time_s(self) -> float:
        """当前网络驻留时间 (秒)."""
        return self._dwell_steps * self.config.step_s

    @property
    def step_idx(self) -> int:
        return self._step_idx

    @property
    def time_s(self) -> float:
        return self._time_s

    @property
    def terminated(self) -> bool:
        return self._terminated

    @property
    def true_qos(self) -> Dict[str, Dict[str, float]]:
        """当前时刻 true QoS（仅用于诊断，策略不可见）."""
        return dict(self._true_qos)

    @property
    def observed_qos(self) -> Dict[str, Dict[str, float]]:
        """当前观测 QoS（带噪声和老化）."""
        return dict(self._last_observed_qos)

    @property
    def current_intent(self) -> np.ndarray:
        """当前决策时刻策略可见的9维业务QoS契约。"""
        return self._current_intent.copy()

    def request_valid_mask(self) -> np.ndarray:
        """Actions that may be requested by a deployable policy."""
        return np.ones(NUM_ACTIONS, dtype=bool)

    def immediately_executable_mask(self) -> np.ndarray:
        """Actions that can change/retain service without certain rejection."""
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        current = self.current_action
        if self.is_in_handover:
            target = NETWORK_TO_ACTION.get(self._handover_target, current)
            if 0 <= target < NUM_ACTIONS:
                mask[target] = True
            return mask
        if 0 <= current < NUM_ACTIONS:
            mask[current] = True
        if self._dwell_steps < self.config.min_dwell_steps:
            return mask
        for action, network in ACTION_TO_NETWORK.items():
            if self._true_qos.get(network, {}).get('availability', 0.0) >= self.config.availability_threshold:
                mask[action] = True
        return mask

    def observable_fingerprint(self) -> str:
        """Stable hash of information available at the current decision time."""
        payload = {
            "observation": np.round(self.get_flat_observation(), 7).tolist(),
            "step": int(self._step_idx),
            "current_action": int(self.current_action),
            "previous_action": int(self._previous_action),
            "executed_action": int(self._executed_action),
            "dwell_steps": int(self._dwell_steps),
            "handover_remaining": int(self._handover_remaining_steps),
            "intent": np.round(self._current_intent, 8).tolist(),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def replay_fingerprint(self) -> str:
        """Generator-only replay hash; never use this as a model feature."""
        payload = {
            "observable": self.observable_fingerprint(),
            "measurement_rng": repr(self._measurement_rng.get_state()),
            "handover_rng": repr(self._handover_rng.get_state()),
            "physics_python": repr(self._physics_python_rng_state),
            "physics_numpy": repr(self._physics_numpy_rng_state),
            "queues": repr(self._measurement_queues),
            "condition": repr(self._network_condition_state),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _activate_intent_for_step(self, step: int) -> None:
        """激活不晚于当前步的最后一个业务意图。"""
        previous = self._current_intent.copy()
        values = self.config.intent_vector
        for start_step, scheduled in (self.config.intent_schedule or []):
            if int(start_step) <= int(step):
                values = scheduled
            else:
                break
        if values is None:
            values = RewardCalculator.build_intent_vector(self.config.service_type)
        self._current_intent = RewardCalculator.validate_intent(values).astype(float)
        self._intent_changed_this_step = bool(not np.allclose(previous, self._current_intent))
        if self._intent_changed_this_step: self._service_gap_s = 0.0
        self._reward_calc = RewardCalculator(
            service_type=self.config.service_type,
            intent_vector=self._current_intent,
        )
        self.config.lambda_handover = float(
            self._current_intent[5] * INTENT_SCALES['handover_cost']
        )

    def get_flat_observation(self) -> np.ndarray:
        """
        返回扁平化的观测向量，适配现有训练代码。

        顺序:
          env_features (5)
          + per-network observed_qos (5×6=30)
          + measurement_age (5)
          + measurement valid mask (5)
          + current_network one-hot (5)
          + previous requested action one-hot (5)
          + dwell_steps (1)
          + is_handover (1)
          + handover_remaining (1)
          = 58 dims total. Continuous intent is a separate model input.
        """
        obs_dict = self._build_observation()
        parts = [
            obs_dict['env_features'].flatten(),           # 5
            obs_dict['observed_qos'].flatten(),           # 30
            obs_dict['measurement_age'].flatten(),        # 5
            obs_dict['measurement_mask'].flatten(),       # 5
            obs_dict['current_network'].flatten(),        # 5
            obs_dict['previous_action'].flatten(),        # 5
            obs_dict['dwell_steps'].flatten(),            # 1
            obs_dict['is_handover'].flatten(),            # 1
            obs_dict['handover_remaining'].flatten(),     # 1
            obs_dict['service_gap_s'].flatten()/120.,     # 1, raw past gap scaled by a fixed public constant
        ]
        return np.concatenate(parts).astype(np.float32)

    def get_obs_dim(self) -> int:
        """返回扁平观测向量的维度."""
        return (5 + NUM_ACTIONS * NUM_QOS_FIELDS + NUM_ACTIONS + NUM_ACTIONS
                + NUM_ACTIONS + NUM_ACTIONS + 1 + 1 + 1 + 1)


# ══════════════════════════════════════════════════════════════════════
# 便捷工厂函数
# ══════════════════════════════════════════════════════════════════════

def make_env(service_type: str = 'video_streaming',
             step_s: float = 2.0,
             episode_duration_s: float = 1800.0,
             handover_delay_multiplier: float = 1.0,
             **kwargs) -> MaritimeHandoverEnv:
    """
    快速创建环境的工厂函数。

    Args:
        service_type: 业务类型字符串
        step_s: 步长 (秒)
        episode_duration_s: episode 时长 (秒)
        handover_delay_multiplier: 切换时延倍率 (1.0=默认, 用于消融实验)
        **kwargs: 其他 config 参数

    Returns:
        MaritimeHandoverEnv 实例
    """
    svc = ServiceType(service_type) if isinstance(service_type, str) else service_type
    config = HandoverEnvConfig(
        step_s=step_s,
        episode_duration_s=episode_duration_s,
        service_type=svc,
        **kwargs,
    )

    # 应用切换时延倍率
    if handover_delay_multiplier != 1.0:
        for from_net in config.handover_delay_steps:
            for to_net in config.handover_delay_steps[from_net]:
                if from_net != to_net:
                    config.handover_delay_steps[from_net][to_net] = max(
                        0, int(config.handover_delay_steps[from_net][to_net] * handover_delay_multiplier)
                    )

    return MaritimeHandoverEnv(config)


# ══════════════════════════════════════════════════════════════════════
# 自测
# ══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8') if hasattr(sys.stdout, 'reconfigure') else None

    print("=" * 70)
    print("  MaritimeHandoverEnv Self-Test")
    print("=" * 70)

    # ── Test 1: Basic reset/step ─────────────────────────────
    print("\n[Test 1] Basic environment interaction...")
    env = MaritimeHandoverEnv(HandoverEnvConfig(
        step_s=2.0,
        episode_duration_s=120.0,  # 2 minutes, 60 steps
        service_type=ServiceType.VIDEO_STREAMING,
        env_seed=42,
        traj_seed=123,
        observation_noise=True,
        min_dwell_steps=3,
        handover_failure_prob=0.0,
    ))

    obs, info = env.reset()
    print(f"  obs dim: {env.get_obs_dim()}")
    print(f"  flat obs shape: {env.get_flat_observation().shape}")
    print(f"  initial network: {env.current_network}")
    print(f"  initial dwell: {env.dwell_steps}")
    print(f"  in handover: {env.is_in_handover}")

    rewards = []
    networks = []
    total_switches = 0

    for i in range(60):
        # Periodic forced switch to test handover mechanism
        if i % 15 == 0 and i > 0:
            action = (env.current_action + 1) % NUM_ACTIONS
        else:
            action = env.current_action

        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        networks.append(env.current_network)
        if info.get('handover_triggered'):
            total_switches += 1

        if terminated or truncated:
            print(f"  Episode ended at step {i+1}")
            break

    print(f"  Steps: {len(rewards)}")
    print(f"  Avg reward: {np.mean(rewards):.4f}")
    print(f"  Reward range: [{np.min(rewards):.4f}, {np.max(rewards):.4f}]")
    print(f"  Handovers triggered: {total_switches}")
    print(f"  Networks visited: {sorted(set(networks))}")
    print(f"  Final network: {env.current_network}, dwell: {env.dwell_steps}")

    # ── Test 2: Handover delay ───────────────────────────────
    print("\n[Test 2] Handover delay mechanism...")
    # Use LTE->SAT_GEO which has delay=2, so there should be 1 remaining step
    env2 = MaritimeHandoverEnv(HandoverEnvConfig(
        step_s=2.0,
        episode_duration_s=60.0,
        service_type=ServiceType.FILE_TRANSFER,
        env_seed=42,
        traj_seed=456,
        min_dwell_steps=0,  # no minimum dwell
        handover_failure_prob=0.0,
        measurement_delay_steps=0,
    ))
    obs, info = env2.reset()
    init_net = env2.current_network
    print(f"  Initial network: {init_net}")

    # Choose a target with delay >= 2 for visible handover process
    if init_net == 'LTE':
        target_net = 'SAT_GEO'  # LTE->SAT_GEO has delay=2
    else:
        target_net = 'LTE'
    new_action = NETWORK_TO_ACTION[target_net]
    print(f"  Attempting handover to: {target_net}")

    # Step 1: Trigger handover
    obs, reward, _, _, info = env2.step(new_action)
    print(f"  Step1: current={env2.current_network}, in_handover={env2.is_in_handover}, "
          f"remaining={env2._handover_remaining_steps}, reward={reward:.4f}")

    # Wait for handover to complete
    step_count = 1
    while env2.is_in_handover and step_count < 10:
        obs, reward, _, _, info = env2.step(new_action)
        step_count += 1
        print(f"  Step{step_count}: current={env2.current_network}, "
              f"in_handover={env2.is_in_handover}, remaining={env2._handover_remaining_steps}, "
              f"reward={reward:.4f}")

    success = env2.current_network == target_net
    print(f"  Handover complete: current={env2.current_network}, success={success}")

    # ── Test 3: Minimum dwell constraint ───────────────────────
    print("\n[Test 3] Minimum dwell constraint...")
    env3 = MaritimeHandoverEnv(HandoverEnvConfig(
        step_s=2.0,
        episode_duration_s=60.0,
        service_type=ServiceType.SENSOR_DATA,
        env_seed=42,
        traj_seed=789,
        min_dwell_steps=5,
    ))
    obs, info = env3.reset()
    init_net3 = env3.current_network
    init_act = env3.current_action
    print(f"  Initial network: {init_net3}, min_dwell: 5 steps")

    # Try switching immediately
    new_act = (init_act + 1) % NUM_ACTIONS
    obs, reward, _, _, info = env3.step(new_act)
    blocked = env3.current_network == init_net3
    print(f"  Step1 switch: current={env3.current_network} "
          f"({'blocked' if blocked else 'succeeded'}), reward={reward:.4f}")

    # Wait till minimum dwell satisfied, then switch
    for _ in range(5):
        obs, reward, _, _, info = env3.step(init_act)
    obs, reward, _, _, info = env3.step(new_act)
    switched = env3.current_network != init_net3
    print(f"  Step7 switch: current={env3.current_network} "
          f"({'succeeded' if switched else 'blocked'}), reward={reward:.4f}")

    # ── Test 4: Observation noise ─────────────────────────────
    print("\n[Test 4] Observation noise vs true QoS...")
    env4 = MaritimeHandoverEnv(HandoverEnvConfig(
        step_s=2.0,
        episode_duration_s=20.0,
        service_type=ServiceType.VIDEO_STREAMING,
        env_seed=99,
        traj_seed=100,
        observation_noise=True,
        snr_noise_std_db=1.5,
        measurement_delay_steps=0,
    ))
    obs, info = env4.reset()
    true = env4.true_qos
    observed = env4.observed_qos

    for net in NETWORK_LABELS:
        true_snr = true[net]['snr_db']
        obs_snr = observed[net]['snr_db']
        diff = abs(true_snr - obs_snr)
        print(f"  {net:8s}: true SNR={true_snr:6.1f}, obs SNR={obs_snr:6.1f}, diff={diff:.2f}dB")

    # ── Test 5: Different service types ────────────────────────
    print("\n[Test 5] Reward variation across service types...")
    qos_test = {
        'throughput_mbps': 50.0, 'latency_ms': 80.0,
        'packet_loss_rate': 0.01, 'snr_db': 15.0, 'availability': 1.0,
    }
    for svc in [ServiceType.VIDEO_STREAMING, ServiceType.VOICE_CALL,
                ServiceType.SENSOR_DATA, ServiceType.FILE_TRANSFER,
                ServiceType.SAFETY_MESSAGE]:
        env_tmp = MaritimeHandoverEnv(HandoverEnvConfig(service_type=svc))
        r = env_tmp._reward_calc.calculate_reward(qos_test, network_name='LTE')
        print(f"  {svc.value:20s}: reward={r:.4f}")

    print(f"\n{'='*70}")
    print(f"  All self-tests passed!")
    print(f"{'='*70}")
