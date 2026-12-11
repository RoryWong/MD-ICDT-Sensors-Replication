"""
海上卫星通信信道仿真模型 - 电离层效应模型
Maritime Satellite Communication Channel Simulation Model - Ionospheric Effects

本模块实现了电离层对卫星通信的影响，包括:
- 电离层时延 (Ionospheric delay)
- 法拉第旋转 (Faraday rotation)  
- 电离层闪烁 (Ionospheric scintillation)
- TEC (Total Electron Content) 模型

参考文献:
---------
[1] ITU-R P.531-14 (2019): Ionospheric propagation data and prediction 
    methods required for the design of satellite services and systems
[2] ITU-R P.680-4 (2019): Propagation data required for the design of 
    Earth-space maritime mobile telecommunication systems
[3] 3GPP TR 38.811 V15.4.0, Section 6.6.5 "Ionospheric effects"
[4] Klobuchar, J.A. (1987): Ionospheric Time-Delay Algorithm for 
    Single-Frequency GPS Users

电离层效应概述:
--------------
电离层效应主要影响低频段(L/S波段),与频率平方成反比。
主要效应:
1. 群时延: 导致信号延迟
2. 法拉第旋转: 导致极化平面旋转
3. 闪烁: 导致信号幅度和相位快速波动

作者: Maritime Satellite Channel Simulator
版本: 1.0.0
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass
from enum import Enum

from ..constants import PhysicalConstants


# =============================================================================
# 常数定义 (Constants)
# =============================================================================

# 电离层常数 K = 40.3 m³/s²
# Reference: ITU-R P.531-14 Section 1
IONOSPHERE_K = 40.3

# 1 TECU = 10^16 el/m²
TECU = 1e16


# =============================================================================
# 电离层活动等级 (Ionospheric Activity Level)
# =============================================================================

class IonosphericActivityLevel(Enum):
    """
    电离层活动等级
    
    Reference: ITU-R P.531-14, Table 1
    """
    LOW = "low"         # 太阳活动低年
    MEDIUM = "medium"   # 太阳活动中等
    HIGH = "high"       # 太阳活动峰年


# =============================================================================
# TEC模型 (Total Electron Content)
# =============================================================================

@dataclass
class TECParameters:
    """
    TEC参数
    
    Attributes:
        vertical_tec: 垂直方向TEC [TECU]
        slant_tec: 斜路径TEC [TECU]
        mapping_factor: 斜路径映射因子
    """
    vertical_tec: float
    slant_tec: float
    mapping_factor: float


def estimate_vertical_tec(
    latitude: float,
    longitude: float,
    hour_local: float,
    activity_level: IonosphericActivityLevel = IonosphericActivityLevel.MEDIUM
) -> float:
    """
    估算垂直方向TEC值
    
    使用简化的Klobuchar模型。
    
    Reference:
        - Klobuchar, J.A. (1987), "Ionospheric Time-Delay Algorithm for 
          Single-Frequency GPS Users"
        - ITU-R P.531-14, Section 3.3
    
    模型说明:
        - TEC具有日变化特性,午后达到峰值
        - TEC随纬度变化,赤道异常区域TEC最大
        - TEC随太阳活动周期变化
    
    简化模型:
        VTEC = VTEC_0 * [1 + cos(2π(t-14)/24)] * F(lat) * S_factor
        
    Args:
        latitude: 纬度 [度]
        longitude: 经度 [度]
        hour_local: 当地时间 [小时]
        activity_level: 电离层活动等级
        
    Returns:
        垂直TEC [TECU]
    """
    # 基础TEC值 (取决于太阳活动)
    # Reference: ITU-R P.531-14 Table 1
    base_tec = {
        IonosphericActivityLevel.LOW: 10.0,
        IonosphericActivityLevel.MEDIUM: 25.0,
        IonosphericActivityLevel.HIGH: 50.0,
    }[activity_level]
    
    # 日变化因子 (正弦模型,14时为峰值)
    day_factor = 0.5 * (1 + np.cos(2 * np.pi * (hour_local - 14) / 24))
    day_factor = 0.3 + 0.7 * day_factor  # 夜间为白天的30%
    
    # 纬度因子 (赤道异常)
    # 赤道区域TEC较高
    lat_rad = np.radians(latitude)
    if abs(latitude) < 20:
        # 赤道异常区
        lat_factor = 1.5
    elif abs(latitude) < 40:
        lat_factor = 1.2
    else:
        lat_factor = 1.0 - 0.5 * (abs(latitude) - 40) / 50
        lat_factor = max(0.5, lat_factor)
    
    # 季节因子 (简化)
    season_factor = 1.0
    
    vtec = base_tec * day_factor * lat_factor * season_factor
    
    return vtec


def calculate_tec_mapping_factor(elevation_deg: float) -> float:
    """
    计算TEC斜路径映射因子
    
    将垂直TEC转换为斜路径TEC。
    
    Reference:
        ITU-R P.531-14, Section 3.2
        
    公式 (薄壳模型):
        M(El) = 1 / sqrt(1 - (R_e*cos(El)/(R_e + h_iono))²)
        
    其中 h_iono ≈ 350 km (电离层等效高度)
    
    Args:
        elevation_deg: 仰角 [度]
        
    Returns:
        映射因子
    """
    R_e = PhysicalConstants.R_EARTH / 1000  # km
    h_iono = 350  # km, 电离层等效高度
    
    el_rad = np.radians(elevation_deg)
    
    cos_z = np.cos(el_rad) * R_e / (R_e + h_iono)
    
    if abs(cos_z) >= 1:
        return 1.0
    
    mapping_factor = 1 / np.sqrt(1 - cos_z**2)
    
    return mapping_factor


def calculate_slant_tec(
    latitude: float,
    longitude: float,
    elevation_deg: float,
    hour_local: float = 12.0,
    activity_level: IonosphericActivityLevel = IonosphericActivityLevel.MEDIUM
) -> TECParameters:
    """
    计算斜路径TEC
    
    Args:
        latitude: 观测点纬度 [度]
        longitude: 观测点经度 [度]
        elevation_deg: 仰角 [度]
        hour_local: 当地时间 [小时]
        activity_level: 电离层活动等级
        
    Returns:
        TECParameters 包含VTEC、STEC和映射因子
    """
    vtec = estimate_vertical_tec(latitude, longitude, hour_local, activity_level)
    mapping_factor = calculate_tec_mapping_factor(elevation_deg)
    stec = vtec * mapping_factor
    
    return TECParameters(
        vertical_tec=vtec,
        slant_tec=stec,
        mapping_factor=mapping_factor
    )


# =============================================================================
# 电离层时延 (Ionospheric Delay)
# =============================================================================

def calculate_ionospheric_group_delay(
    frequency_hz: float,
    tec_tecu: float
) -> float:
    """
    计算电离层群时延
    
    Reference:
        ITU-R P.531-14, Section 2, Equation (1)
    
    公式:
        τ_g = (K * TEC) / (c * f²)
        
    其中 K = 40.3 m³/s²
    
    Args:
        frequency_hz: 载波频率 [Hz]
        tec_tecu: 斜路径TEC [TECU]
        
    Returns:
        群时延 [秒]
    """
    tec = tec_tecu * TECU  # 转换为 el/m²
    
    # τ = 40.3 * TEC / (c * f²)
    delay = IONOSPHERE_K * tec / (PhysicalConstants.C * frequency_hz**2)
    
    return delay


def calculate_ionospheric_range_error(
    frequency_hz: float,
    tec_tecu: float
) -> float:
    """
    计算电离层距离误差
    
    Reference:
        ITU-R P.531-14, Section 2
        GPS ICD-200
    
    公式:
        Δr = K * TEC / f²
        
    Args:
        frequency_hz: 载波频率 [Hz]
        tec_tecu: 斜路径TEC [TECU]
        
    Returns:
        距离误差 [米]
    """
    tec = tec_tecu * TECU
    range_error = IONOSPHERE_K * tec / (frequency_hz**2)
    
    return range_error


# =============================================================================
# 法拉第旋转 (Faraday Rotation)
# =============================================================================

def calculate_faraday_rotation(
    frequency_hz: float,
    tec_tecu: float,
    magnetic_field_t: float = 50e-6
) -> float:
    """
    计算法拉第旋转角
    
    法拉第旋转是由于电离层的双折射效应导致的极化平面旋转。
    
    Reference:
        ITU-R P.531-14, Section 2, Equation (4)
    
    公式:
        Ω = (2.36 × 10⁴) * B_av * TEC / f²  [rad]
        
    其中:
        B_av = 沿路径平均地磁场强度 [T]
        典型值约 50 μT
    
    物理意义:
        - 线极化波经过电离层后极化方向旋转
        - 对圆极化影响较小 (相位差)
        - 低频段影响显著 (与f²成反比)
    
    Args:
        frequency_hz: 载波频率 [Hz]
        tec_tecu: 斜路径TEC [TECU]
        magnetic_field_t: 平均地磁场强度 [T]
        
    Returns:
        法拉第旋转角 [度]
    """
    tec = tec_tecu * TECU
    
    # Ω = 2.36e4 * B * TEC / f²
    rotation_rad = 2.36e4 * magnetic_field_t * tec / (frequency_hz**2)
    rotation_deg = np.degrees(rotation_rad)
    
    return rotation_deg


# =============================================================================
# 电离层闪烁 (Ionospheric Scintillation)
# =============================================================================

@dataclass
class ScintillationParameters:
    """
    闪烁参数
    
    Attributes:
        S4_index: 强度闪烁指数 S4
        sigma_phi: 相位闪烁标准差 [rad]
        fade_depth_db: 深衰落深度 [dB]
        correlation_time_s: 相关时间 [秒]
    """
    S4_index: float
    sigma_phi: float
    fade_depth_db: float
    correlation_time_s: float


def calculate_scintillation_s4(
    latitude: float,
    hour_local: float,
    frequency_ghz: float,
    elevation_deg: float,
    activity_level: IonosphericActivityLevel = IonosphericActivityLevel.MEDIUM
) -> float:
    """
    计算闪烁指数S4
    
    S4是信号强度归一化标准差,用于量化幅度闪烁。
    
    Reference:
        ITU-R P.531-14, Section 4 "Ionospheric scintillation"
        Aarons, J. (1982), "Global morphology of ionospheric scintillations"
    
    S4定义:
        S4 = sqrt(<I²> - <I>²) / <I>
        其中 I = 信号强度
    
    S4分类:
        < 0.2: 弱闪烁
        0.2-0.4: 中等闪烁
        0.4-0.7: 强闪烁
        > 0.7: 饱和闪烁
    
    Args:
        latitude: 观测点纬度 [度]
        hour_local: 当地时间 [小时]
        frequency_ghz: 频率 [GHz]
        elevation_deg: 仰角 [度]
        activity_level: 电离层活动等级
        
    Returns:
        S4闪烁指数
    """
    # 基础S4 (取决于太阳活动)
    base_s4 = {
        IonosphericActivityLevel.LOW: 0.1,
        IonosphericActivityLevel.MEDIUM: 0.25,
        IonosphericActivityLevel.HIGH: 0.5,
    }[activity_level]
    
    # 纬度因子 (赤道和极光区域闪烁强)
    if abs(latitude) < 20:
        # 赤道区
        lat_factor = 2.0
    elif abs(latitude) > 60:
        # 极光区
        lat_factor = 1.5
    else:
        # 中纬度
        lat_factor = 0.5
    
    # 时间因子 (夜间闪烁强)
    if 19 <= hour_local or hour_local <= 6:
        time_factor = 1.5
    else:
        time_factor = 0.5
    
    # 频率缩放 (S4 ∝ f^(-1.5))
    freq_factor = (1.0 / frequency_ghz) ** 1.5
    
    # 仰角因子 (低仰角闪烁强)
    el_factor = np.sin(np.radians(elevation_deg)) ** (-0.5)
    el_factor = min(el_factor, 3.0)  # 限制最大值
    
    s4 = base_s4 * lat_factor * time_factor * freq_factor * el_factor
    s4 = min(s4, 1.0)  # S4不超过1
    
    return s4


def calculate_scintillation_parameters(
    latitude: float,
    longitude: float,
    elevation_deg: float,
    frequency_ghz: float,
    hour_local: float = 20.0,
    activity_level: IonosphericActivityLevel = IonosphericActivityLevel.MEDIUM
) -> ScintillationParameters:
    """
    计算完整的闪烁参数
    
    Reference:
        ITU-R P.531-14, Section 4
        ITU-R P.680-4, Section 2.2.3
    
    Args:
        latitude: 纬度 [度]
        longitude: 经度 [度]
        elevation_deg: 仰角 [度]
        frequency_ghz: 频率 [GHz]
        hour_local: 当地时间 [小时]
        activity_level: 电离层活动等级
        
    Returns:
        ScintillationParameters 闪烁参数
    """
    # S4指数
    s4 = calculate_scintillation_s4(
        latitude, hour_local, frequency_ghz, elevation_deg, activity_level
    )
    
    # 相位闪烁标准差
    # Reference: ITU-R P.531-14
    # σ_φ ≈ S4 / sqrt(2) for weak-moderate scintillation
    if s4 < 0.3:
        sigma_phi = s4 / np.sqrt(2)
    else:
        # 强闪烁时相位闪烁饱和
        sigma_phi = 0.3 + 0.5 * (s4 - 0.3)
    
    # 深衰落深度 (dB)
    # 对于Nakagami-m分布
    if s4 < 0.5:
        fade_depth = 20 * np.log10(1 - s4)
    else:
        fade_depth = 20 * np.log10(0.1)  # 约-20 dB
    
    # 相关时间 (秒)
    # Reference: Typical values
    correlation_time = 1.0 / frequency_ghz  # 简化模型
    
    return ScintillationParameters(
        S4_index=s4,
        sigma_phi=sigma_phi,
        fade_depth_db=abs(fade_depth),
        correlation_time_s=correlation_time
    )


def generate_scintillation_fade(
    s4_index: float,
    duration_s: float,
    sample_rate_hz: float,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    生成闪烁衰落时间序列
    
    使用Nakagami-m分布模拟幅度闪烁。
    
    Reference:
        ITU-R P.531-14, Section 4.3
        
    Nakagami-m分布:
        m = 1/S4² (弱闪烁时)
        m → 0.5 (强闪烁饱和时,趋向瑞利分布)
    
    Args:
        s4_index: S4闪烁指数
        duration_s: 持续时间 [秒]
        sample_rate_hz: 采样率 [Hz]
        seed: 随机数种子
        
    Returns:
        衰落时间序列 [dB]
    """
    if seed is not None:
        np.random.seed(seed)
    
    n_samples = int(duration_s * sample_rate_hz)
    
    # Nakagami-m参数
    if s4_index > 0.01:
        m = 1 / (s4_index**2)
        m = max(0.5, min(m, 100))  # 限制范围
    else:
        m = 100  # 接近无闪烁
    
    # 生成Nakagami-m分布样本
    # 使用Gamma分布: X ~ Nakagami(m, Ω) => X² ~ Gamma(m, Ω/m)
    omega = 1.0  # 归一化功率
    power = np.random.gamma(m, omega/m, n_samples)
    amplitude = np.sqrt(power)
    
    # 转换为dB
    fade_db = 20 * np.log10(amplitude)
    
    # 低通滤波以添加时间相关性
    # (简化实现)
    from scipy.ndimage import gaussian_filter1d
    correlation_samples = max(1, int(sample_rate_hz * 0.5))  # 0.5s相关时间
    fade_db = gaussian_filter1d(fade_db, correlation_samples / 4)
    
    return fade_db


# =============================================================================
# 电离层总效应 (Total Ionospheric Effects)
# =============================================================================

@dataclass
class IonosphericEffects:
    """
    电离层总效应
    
    Attributes:
        group_delay_s: 群时延 [秒]
        range_error_m: 距离误差 [米]
        faraday_rotation_deg: 法拉第旋转 [度]
        scintillation: 闪烁参数
        tec: TEC参数
    """
    group_delay_s: float
    range_error_m: float
    faraday_rotation_deg: float
    scintillation: ScintillationParameters
    tec: TECParameters


def calculate_ionospheric_effects(
    frequency_hz: float,
    elevation_deg: float,
    latitude: float,
    longitude: float,
    hour_local: float = 12.0,
    activity_level: IonosphericActivityLevel = IonosphericActivityLevel.MEDIUM
) -> IonosphericEffects:
    """
    计算所有电离层效应
    
    Reference:
        ITU-R P.531-14 (2019)
        3GPP TR 38.811 Section 6.6.5
    
    注意:
        电离层效应与f²成反比,主要影响L/S波段
        Ku/Ka波段影响可忽略
    
    Args:
        frequency_hz: 载波频率 [Hz]
        elevation_deg: 仰角 [度]
        latitude: 观测点纬度 [度]
        longitude: 观测点经度 [度]
        hour_local: 当地时间 [小时]
        activity_level: 电离层活动等级
        
    Returns:
        IonosphericEffects 完整的电离层效应
    """
    frequency_ghz = frequency_hz / 1e9
    
    # 计算TEC
    tec = calculate_slant_tec(
        latitude, longitude, elevation_deg, hour_local, activity_level
    )
    
    # 群时延
    group_delay = calculate_ionospheric_group_delay(frequency_hz, tec.slant_tec)
    
    # 距离误差
    range_error = calculate_ionospheric_range_error(frequency_hz, tec.slant_tec)
    
    # 法拉第旋转
    faraday = calculate_faraday_rotation(frequency_hz, tec.slant_tec)
    
    # 闪烁
    scintillation = calculate_scintillation_parameters(
        latitude, longitude, elevation_deg, frequency_ghz, 
        hour_local, activity_level
    )
    
    return IonosphericEffects(
        group_delay_s=group_delay,
        range_error_m=range_error,
        faraday_rotation_deg=faraday,
        scintillation=scintillation,
        tec=tec
    )


def is_ionospheric_effect_significant(frequency_ghz: float) -> bool:
    """
    判断电离层效应是否显著
    
    Reference: General rule of thumb
    
    Args:
        frequency_ghz: 频率 [GHz]
        
    Returns:
        True如果电离层效应需要考虑
    """
    # 一般认为3GHz以上电离层效应可忽略
    return frequency_ghz < 3.0
