"""
海上卫星通信信道仿真模型 - 船舶运动模型
Maritime Satellite Communication Channel Simulation Model - Vessel Motion Models

本模块实现了船舶运动对卫星通信的影响，包括:
- 船舶六自由度运动模型
- 海况与船舶运动关系
- 天线指向误差计算
- 运动引起的信号衰落

参考文献:
---------
[1] IMO MSC/Circ.1228: Revised guidance to masters for avoiding dangerous 
    situations in adverse weather and sea conditions
[2] DNV GL Rules for Classification of Ships
[3] Fossen, T.I. (2011). Handbook of Marine Craft Hydrodynamics and 
    Motion Control
[4] Y. Karasawa & T. Shiokawa (1984), IEEE Trans. AP
[5] Douglas Sea Scale (WMO Code 3700)

作者: Maritime Satellite Channel Simulator
版本: 1.0.0
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass
from enum import Enum

from ..constants import (
    SEA_STATE_PARAMS, 
    VESSEL_MOTION_PARAMS,
    VesselMotionParams,
    SeaStateParams
)


# =============================================================================
# 船舶类型和尺寸 (Vessel Types)
# =============================================================================

class VesselSize(Enum):
    """船舶尺寸分类"""
    SMALL = "small"      # < 50m
    MEDIUM = "medium"    # 50-150m  
    LARGE = "large"      # > 150m


@dataclass
class VesselConfig:
    """
    船舶配置
    
    Attributes:
        name: 船名
        size: 尺寸分类
        length: 船长 [m]
        beam: 船宽 [m]
        draft: 吃水 [m]
        displacement: 排水量 [tons]
        antenna_height: 天线高度 [m]
    """
    name: str
    size: VesselSize
    length: float
    beam: float = 0.0
    draft: float = 0.0
    displacement: float = 0.0
    antenna_height: float = 10.0
    
    def __post_init__(self):
        """自动估算参数"""
        if self.beam == 0:
            self.beam = self.length / 6  # 典型长宽比
        if self.draft == 0:
            self.draft = self.beam / 2.5  # 典型吃水
        if self.displacement == 0:
            # 简化估算
            self.displacement = 0.5 * self.length * self.beam * self.draft


# 预定义船舶类型
VESSEL_TYPES = {
    "fishing_boat": VesselConfig(
        name="Fishing Boat",
        size=VesselSize.SMALL,
        length=25.0,
        antenna_height=8.0
    ),
    "cargo_feeder": VesselConfig(
        name="Feeder Container Ship",
        size=VesselSize.MEDIUM,
        length=100.0,
        antenna_height=25.0
    ),
    "tanker_vlcc": VesselConfig(
        name="VLCC Tanker",
        size=VesselSize.LARGE,
        length=330.0,
        antenna_height=45.0
    ),
    "cruise_ship": VesselConfig(
        name="Cruise Ship",
        size=VesselSize.LARGE,
        length=300.0,
        antenna_height=60.0
    ),
    "offshore_supply": VesselConfig(
        name="Offshore Supply Vessel",
        size=VesselSize.MEDIUM,
        length=80.0,
        antenna_height=20.0
    ),
}


# =============================================================================
# 船舶运动状态 (Vessel Motion State)
# =============================================================================

@dataclass
class VesselMotionState:
    """
    船舶运动瞬时状态
    
    六自由度运动:
    - 线性运动: surge (纵荡), sway (横荡), heave (垂荡)
    - 角度运动: roll (横摇), pitch (纵摇), yaw (艏摇)
    
    Attributes:
        time: 时间 [s]
        roll_deg: 横摇角 [度]
        pitch_deg: 纵摇角 [度]
        yaw_deg: 艏摇角 [度]
        heave_m: 垂荡位移 [m]
        surge_m: 纵荡位移 [m]
        sway_m: 横荡位移 [m]
    """
    time: float
    roll_deg: float
    pitch_deg: float
    yaw_deg: float
    heave_m: float = 0.0
    surge_m: float = 0.0
    sway_m: float = 0.0


# =============================================================================
# 简谐运动模型 (Sinusoidal Motion Model)
# =============================================================================

class SinusoidalMotionModel:
    """
    简谐运动模型
    
    将船舶运动建模为多个正弦波的叠加。
    
    Reference:
        基本船舶动力学
        DNV GL Rules
    
    模型:
        θ(t) = Σ Aᵢ · sin(2π·t/Tᵢ + φᵢ)
    """
    
    def __init__(
        self,
        motion_params: VesselMotionParams,
        seed: Optional[int] = None
    ):
        """
        初始化运动模型
        
        Args:
            motion_params: 运动参数
            seed: 随机数种子
        """
        self.params = motion_params
        self.rng = np.random.default_rng(seed)
        
        # 随机相位
        self.roll_phase = self.rng.uniform(0, 2*np.pi)
        self.pitch_phase = self.rng.uniform(0, 2*np.pi)
        self.yaw_phase = self.rng.uniform(0, 2*np.pi)
        
    def get_state(self, time: float) -> VesselMotionState:
        """
        获取指定时刻的运动状态
        
        Args:
            time: 时间 [秒]
            
        Returns:
            VesselMotionState 运动状态
        """
        # 横摇
        roll = self.params.roll_amplitude * np.sin(
            2 * np.pi * time / self.params.roll_period + self.roll_phase
        )
        
        # 纵摇
        pitch = self.params.pitch_amplitude * np.sin(
            2 * np.pi * time / self.params.pitch_period + self.pitch_phase
        )
        
        # 艏摇 (周期约为横摇的2-3倍)
        yaw_period = self.params.roll_period * 2.5
        yaw = self.params.yaw_amplitude * np.sin(
            2 * np.pi * time / yaw_period + self.yaw_phase
        )
        
        return VesselMotionState(
            time=time,
            roll_deg=roll,
            pitch_deg=pitch,
            yaw_deg=yaw
        )
    
    def generate_time_series(
        self,
        duration_s: float,
        sample_rate_hz: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        生成运动时间序列
        
        Args:
            duration_s: 持续时间 [秒]
            sample_rate_hz: 采样率 [Hz]
            
        Returns:
            (时间, 横摇, 纵摇, 艏摇) 数组
        """
        n_samples = int(duration_s * sample_rate_hz)
        t = np.arange(n_samples) / sample_rate_hz
        
        # 横摇
        roll = self.params.roll_amplitude * np.sin(
            2 * np.pi * t / self.params.roll_period + self.roll_phase
        )
        
        # 纵摇
        pitch = self.params.pitch_amplitude * np.sin(
            2 * np.pi * t / self.params.pitch_period + self.pitch_phase
        )
        
        # 艏摇
        yaw_period = self.params.roll_period * 2.5
        yaw = self.params.yaw_amplitude * np.sin(
            2 * np.pi * t / yaw_period + self.yaw_phase
        )
        
        return t, roll, pitch, yaw


# =============================================================================
# 不规则波浪运动模型 (Irregular Wave Motion Model)
# =============================================================================

class IrregularWaveMotionModel:
    """
    基于海浪谱的不规则运动模型
    
    使用Pierson-Moskowitz谱或JONSWAP谱生成更真实的船舶运动。
    
    Reference:
        Pierson, W.J. & Moskowitz, L. (1964)
        Fossen, T.I. (2011), Chapter 8
    
    谱模型:
        S(ω) = (α·g²/ω⁵) · exp(-β(ω₀/ω)⁴)
    """
    
    def __init__(
        self,
        vessel_config: VesselConfig,
        sea_state: int,
        seed: Optional[int] = None
    ):
        """
        初始化模型
        
        Args:
            vessel_config: 船舶配置
            sea_state: 海况等级 (0-9)
            seed: 随机数种子
        """
        self.vessel = vessel_config
        self.sea_state = sea_state
        self.rng = np.random.default_rng(seed)
        
        # 获取海况参数
        self.sea_params = SEA_STATE_PARAMS.get(sea_state, SEA_STATE_PARAMS[3])
        
        # 获取船舶运动参数
        size_key = vessel_config.size.value
        motion_dict = VESSEL_MOTION_PARAMS.get(size_key, VESSEL_MOTION_PARAMS["medium"])
        self.motion_params = motion_dict.get(sea_state, motion_dict[3])
        
        # 谱参数
        self.n_components = 20  # 频率分量数
        self._initialize_spectrum()
        
    def _initialize_spectrum(self):
        """初始化海浪谱分量"""
        # 频率范围 (rad/s)
        omega_min = 0.3
        omega_max = 2.0
        self.omega = np.linspace(omega_min, omega_max, self.n_components)
        
        # Pierson-Moskowitz谱
        Hs = self.sea_params.Hs_typical
        if Hs < 0.01:
            Hs = 0.01  # 避免除零
            
        # 峰值频率
        omega_p = 0.7 * np.sqrt(9.81 / Hs)
        
        # 谱密度
        alpha = 0.0081
        beta = 0.74
        g = 9.81
        
        S = (alpha * g**2 / self.omega**5) * np.exp(
            -beta * (omega_p / self.omega)**4
        )
        
        # 生成随机相位
        self.phases = self.rng.uniform(0, 2*np.pi, self.n_components)
        
        # 频率间隔
        d_omega = (omega_max - omega_min) / (self.n_components - 1)
        
        # 分量幅度
        self.amplitudes = np.sqrt(2 * S * d_omega)
        
        # RAO (Response Amplitude Operators) - 简化模型
        # 将海浪谱转换为船舶运动响应
        omega_roll = 2 * np.pi / self.motion_params.roll_period
        omega_pitch = 2 * np.pi / self.motion_params.pitch_period
        
        # 横摇RAO (共振峰)
        damping_roll = 0.1
        self.rao_roll = 1 / np.sqrt(
            (1 - (self.omega/omega_roll)**2)**2 + 
            (2*damping_roll*self.omega/omega_roll)**2
        )
        self.rao_roll *= self.motion_params.roll_amplitude / np.max(self.rao_roll)
        
        # 纵摇RAO
        damping_pitch = 0.15
        self.rao_pitch = 1 / np.sqrt(
            (1 - (self.omega/omega_pitch)**2)**2 + 
            (2*damping_pitch*self.omega/omega_pitch)**2
        )
        self.rao_pitch *= self.motion_params.pitch_amplitude / np.max(self.rao_pitch)
        
    def get_state(self, time: float) -> VesselMotionState:
        """
        获取指定时刻的运动状态
        
        Args:
            time: 时间 [秒]
            
        Returns:
            VesselMotionState
        """
        # 横摇 - 多频率分量叠加
        roll = np.sum(
            self.amplitudes * self.rao_roll * 
            np.sin(self.omega * time + self.phases)
        )
        
        # 纵摇
        pitch = np.sum(
            self.amplitudes * self.rao_pitch * 
            np.sin(self.omega * time + self.phases + np.pi/4)
        )
        
        # 艏摇 (较小)
        yaw = self.motion_params.yaw_amplitude * np.sin(
            self.omega[self.n_components//2] * time / 2
        ) * 0.3
        
        return VesselMotionState(
            time=time,
            roll_deg=roll,
            pitch_deg=pitch,
            yaw_deg=yaw
        )
    
    def generate_time_series(
        self,
        duration_s: float,
        sample_rate_hz: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        生成运动时间序列
        
        Args:
            duration_s: 持续时间 [秒]
            sample_rate_hz: 采样率 [Hz]
            
        Returns:
            (时间, 横摇, 纵摇, 艏摇) 数组
        """
        n_samples = int(duration_s * sample_rate_hz)
        t = np.arange(n_samples) / sample_rate_hz
        
        # 预分配
        roll = np.zeros(n_samples)
        pitch = np.zeros(n_samples)
        
        # 多频率分量叠加
        for i in range(self.n_components):
            roll += self.amplitudes[i] * self.rao_roll[i] * \
                    np.sin(self.omega[i] * t + self.phases[i])
            pitch += self.amplitudes[i] * self.rao_pitch[i] * \
                     np.sin(self.omega[i] * t + self.phases[i] + np.pi/4)
        
        # 艏摇
        yaw = self.motion_params.yaw_amplitude * \
              np.sin(self.omega[self.n_components//2] * t / 2) * 0.3
        
        return t, roll, pitch, yaw


# =============================================================================
# 天线指向误差计算 (Antenna Pointing Error)
# =============================================================================

def calculate_antenna_pointing_error(
    roll_deg: float,
    pitch_deg: float,
    satellite_azimuth_deg: float,
    satellite_elevation_deg: float,
    stabilization: bool = False,
    stabilization_bandwidth_hz: float = 1.0
) -> Tuple[float, float]:
    """
    计算船舶运动引起的天线指向误差
    
    Reference:
        几何学
        天线稳定平台规范
    
    考虑因素:
        - 船舶姿态变化
        - 天线稳定平台响应
        - 卫星方向相关性
    
    Args:
        roll_deg: 横摇角 [度]
        pitch_deg: 纵摇角 [度]
        satellite_azimuth_deg: 卫星方位角 [度]
        satellite_elevation_deg: 卫星仰角 [度]
        stabilization: 是否有稳定平台
        stabilization_bandwidth_hz: 稳定平台带宽 [Hz]
        
    Returns:
        (方位误差, 仰角误差) [度]
    """
    # 转换为弧度
    roll = np.radians(roll_deg)
    pitch = np.radians(pitch_deg)
    az = np.radians(satellite_azimuth_deg)
    el = np.radians(satellite_elevation_deg)
    
    # 船舶坐标系到大地坐标系的旋转
    # 简化模型: 仅考虑一阶效应
    
    # 方位误差 (主要受艏摇和横摇影响)
    # 对于船舶正横方向的卫星,横摇影响最大
    az_error = roll * np.sin(az) * np.cos(el) + \
               pitch * np.cos(az) * np.cos(el)
    
    # 仰角误差 (主要受纵摇影响)
    el_error = pitch * np.cos(az) + roll * np.sin(az)
    
    # 稳定平台效果
    if stabilization:
        # 假设稳定平台能减少90%的低频误差
        reduction_factor = 0.1
        az_error *= reduction_factor
        el_error *= reduction_factor
    
    return np.degrees(az_error), np.degrees(el_error)


def calculate_pointing_statistics(
    motion_model,
    duration_s: float,
    sample_rate_hz: float,
    satellite_azimuth_deg: float,
    satellite_elevation_deg: float,
    stabilization: bool = False
) -> Tuple[float, float, float]:
    """
    计算指向误差统计特性
    
    Args:
        motion_model: 运动模型实例
        duration_s: 仿真时长 [秒]
        sample_rate_hz: 采样率 [Hz]
        satellite_azimuth_deg: 卫星方位角 [度]
        satellite_elevation_deg: 卫星仰角 [度]
        stabilization: 是否有稳定平台
        
    Returns:
        (RMS误差, 最大误差, 99%误差) [度]
    """
    t, roll, pitch, yaw = motion_model.generate_time_series(
        duration_s, sample_rate_hz
    )
    
    errors = []
    for i in range(len(t)):
        az_err, el_err = calculate_antenna_pointing_error(
            roll[i], pitch[i],
            satellite_azimuth_deg, satellite_elevation_deg,
            stabilization
        )
        total_error = np.sqrt(az_err**2 + el_err**2)
        errors.append(total_error)
    
    errors = np.array(errors)
    
    rms_error = np.sqrt(np.mean(errors**2))
    max_error = np.max(errors)
    p99_error = np.percentile(errors, 99)
    
    return rms_error, max_error, p99_error


# =============================================================================
# 运动引起的信号衰落 (Motion-Induced Fading)
# =============================================================================

def calculate_motion_induced_fading(
    pointing_error_deg: float,
    beamwidth_3dB_deg: float
) -> float:
    """
    计算运动引起的信号衰落
    
    Reference:
        天线方向图理论
    
    Args:
        pointing_error_deg: 指向误差 [度]
        beamwidth_3dB_deg: 3dB波束宽度 [度]
        
    Returns:
        衰落量 [dB]
    """
    if beamwidth_3dB_deg <= 0:
        return 0.0
    
    # 高斯近似
    fading = 12 * (pointing_error_deg / beamwidth_3dB_deg) ** 2
    
    return fading


def generate_motion_fading_series(
    motion_model,
    duration_s: float,
    sample_rate_hz: float,
    satellite_azimuth_deg: float,
    satellite_elevation_deg: float,
    beamwidth_3dB_deg: float,
    stabilization: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成运动引起的衰落时间序列
    
    Args:
        motion_model: 运动模型实例
        duration_s: 持续时间 [秒]
        sample_rate_hz: 采样率 [Hz]
        satellite_azimuth_deg: 卫星方位角 [度]
        satellite_elevation_deg: 卫星仰角 [度]
        beamwidth_3dB_deg: 3dB波束宽度 [度]
        stabilization: 是否有稳定平台
        
    Returns:
        (时间, 衰落dB) 数组
    """
    t, roll, pitch, yaw = motion_model.generate_time_series(
        duration_s, sample_rate_hz
    )
    
    fading = np.zeros(len(t))
    
    for i in range(len(t)):
        az_err, el_err = calculate_antenna_pointing_error(
            roll[i], pitch[i],
            satellite_azimuth_deg, satellite_elevation_deg,
            stabilization
        )
        total_error = np.sqrt(az_err**2 + el_err**2)
        fading[i] = calculate_motion_induced_fading(
            total_error, beamwidth_3dB_deg
        )
    
    return t, fading


# =============================================================================
# 工厂函数 (Factory Functions)
# =============================================================================

def create_vessel_motion_model(
    vessel_type: str = "cargo_feeder",
    sea_state: int = 4,
    model_type: str = "irregular",
    seed: Optional[int] = None
):
    """
    创建船舶运动模型
    
    Args:
        vessel_type: 船舶类型
        sea_state: 海况等级
        model_type: 模型类型 ("sinusoidal", "irregular")
        seed: 随机数种子
        
    Returns:
        运动模型实例
    """
    # 获取船舶配置
    if vessel_type in VESSEL_TYPES:
        vessel = VESSEL_TYPES[vessel_type]
    else:
        vessel = VESSEL_TYPES["cargo_feeder"]
    
    if model_type == "sinusoidal":
        # 获取运动参数
        size_key = vessel.size.value
        motion_dict = VESSEL_MOTION_PARAMS.get(size_key, VESSEL_MOTION_PARAMS["medium"])
        motion_params = motion_dict.get(sea_state, motion_dict[3])
        return SinusoidalMotionModel(motion_params, seed)
    else:
        return IrregularWaveMotionModel(vessel, sea_state, seed)


def get_vessel_config(vessel_type: str) -> VesselConfig:
    """获取船舶配置"""
    if vessel_type in VESSEL_TYPES:
        return VESSEL_TYPES[vessel_type]
    raise ValueError(f"Unknown vessel type: {vessel_type}")
