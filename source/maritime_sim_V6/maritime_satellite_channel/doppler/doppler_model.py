"""
海上卫星通信信道仿真模型 - 多普勒效应模型
Maritime Satellite Communication Channel Simulation Model - Doppler Effect Models

本模块实现了卫星通信的多普勒效应计算，包括:
- LEO卫星多普勒频移
- GEO卫星残余多普勒
- 多普勒频移率
- 多普勒补偿

参考文献:
---------
[1] 3GPP TR 38.811 V15.4.0, Section 6.7.1 "Doppler shift"
[2] 3GPP TR 38.821 V16.0.0, Section 6.4 "Doppler compensation"
[3] Maral, G. & Bousquet, M. (2009). Satellite Communications Systems, Chapter 5

多普勒效应概述:
--------------
LEO卫星由于高速运动,产生显著的多普勒频移(可达±50 kHz @ 2 GHz)
GEO卫星理想情况下多普勒为零,但轨道倾角会引起残余多普勒

作者: Maritime Satellite Channel Simulator
版本: 1.0.0
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass

from ..constants import PhysicalConstants
from ..satellite_systems import SatelliteSystemConfig, SatelliteOrbitType


# =============================================================================
# 数据类定义 (Data Classes)
# =============================================================================

@dataclass
class DopplerParameters:
    """
    多普勒参数
    
    Attributes:
        frequency_shift_hz: 多普勒频移 [Hz]
        frequency_rate_hz_s: 多普勒频移率 [Hz/s]
        normalized_shift_ppm: 归一化频移 [ppm]
        velocity_radial_mps: 径向速度 [m/s]
    """
    frequency_shift_hz: float
    frequency_rate_hz_s: float
    normalized_shift_ppm: float
    velocity_radial_mps: float


@dataclass
class DopplerCompensation:
    """
    多普勒补偿参数
    
    Attributes:
        pre_compensation_hz: 预补偿值 [Hz]
        residual_doppler_hz: 残余多普勒 [Hz]
        compensation_accuracy_ppm: 补偿精度 [ppm]
    """
    pre_compensation_hz: float
    residual_doppler_hz: float
    compensation_accuracy_ppm: float


# =============================================================================
# LEO卫星多普勒计算 (LEO Satellite Doppler)
# =============================================================================

def calculate_orbital_velocity(orbit_altitude_km: float) -> float:
    """
    计算圆轨道速度
    
    Reference:
        Orbital mechanics: v = sqrt(μ/r)
    
    Args:
        orbit_altitude_km: 轨道高度 [km]
        
    Returns:
        轨道速度 [m/s]
    """
    r = PhysicalConstants.R_EARTH + orbit_altitude_km * 1000  # m
    v = np.sqrt(PhysicalConstants.MU / r)
    return v


def calculate_leo_doppler_shift(
    frequency_hz: float,
    orbit_altitude_km: float,
    elevation_deg: float,
    azimuth_deg: float = 0.0,
    satellite_heading_deg: float = 0.0
) -> float:
    """
    计算LEO卫星多普勒频移
    
    Reference:
        3GPP TR 38.811 V15.4.0, Section 6.7.1, Equation (6.7.1-1)
    
    多普勒频移公式:
        f_d = (v_r / c) * f_c
        
    其中径向速度:
        v_r = v_sat * cos(γ)
        γ = 卫星运动方向与视线方向的夹角
    
    简化模型 (假设卫星正上方过顶):
        f_d = (v_sat / c) * (R_E / (R_E + h)) * cos(El) * f_c
    
    Args:
        frequency_hz: 载波频率 [Hz]
        orbit_altitude_km: 轨道高度 [km]
        elevation_deg: 仰角 [度]
        azimuth_deg: 方位角 [度] (用于精确计算)
        satellite_heading_deg: 卫星运动方向 [度]
        
    Returns:
        多普勒频移 [Hz] (正值表示接近,负值表示远离)
    """
    c = PhysicalConstants.C
    R_E = PhysicalConstants.R_EARTH
    h = orbit_altitude_km * 1000
    
    # 轨道速度
    v_orbital = calculate_orbital_velocity(orbit_altitude_km)
    
    # 简化模型: 最大多普勒在地平线,天顶为零
    # Reference: 3GPP TR 38.811 Section 6.7.1
    el_rad = np.radians(elevation_deg)
    
    # 考虑卫星运动方向与观测者方位的关系
    # 完整模型需要考虑卫星轨道倾角和观测者纬度
    heading_factor = np.cos(np.radians(azimuth_deg - satellite_heading_deg))
    
    # 径向速度分量
    v_radial = v_orbital * (R_E / (R_E + h)) * np.cos(el_rad) * heading_factor
    
    # 多普勒频移
    f_doppler = (v_radial / c) * frequency_hz
    
    return f_doppler


def calculate_max_doppler_shift(
    frequency_hz: float,
    orbit_altitude_km: float
) -> float:
    """
    计算最大多普勒频移
    
    发生在卫星位于地平线时 (仰角=0°)
    
    Reference:
        3GPP TR 38.811 Section 6.7.1
    
    Args:
        frequency_hz: 载波频率 [Hz]
        orbit_altitude_km: 轨道高度 [km]
        
    Returns:
        最大多普勒频移 [Hz]
    """
    return abs(calculate_leo_doppler_shift(
        frequency_hz, orbit_altitude_km, 0.0
    ))


def calculate_doppler_rate(
    frequency_hz: float,
    orbit_altitude_km: float,
    elevation_deg: float = 90.0
) -> float:
    """
    计算多普勒频移率
    
    多普勒频移率在天顶过顶时最大。
    
    Reference:
        3GPP TR 38.811 Section 6.7.1
        
    公式:
        df/dt = (f * v / c) * ω
        
    其中 ω = v / r 为轨道角速度
    
    典型值:
        - 550 km LEO @ 2 GHz: ~370 Hz/s
        - 780 km LEO @ 2 GHz: ~280 Hz/s
    
    Args:
        frequency_hz: 载波频率 [Hz]
        orbit_altitude_km: 轨道高度 [km]
        elevation_deg: 仰角 [度]
        
    Returns:
        多普勒频移率 [Hz/s]
    """
    c = PhysicalConstants.C
    R_E = PhysicalConstants.R_EARTH
    h = orbit_altitude_km * 1000
    r = R_E + h
    
    # 轨道速度和角速度
    v_orbital = calculate_orbital_velocity(orbit_altitude_km)
    omega = v_orbital / r  # rad/s
    
    # 天顶时的多普勒率最大
    # Reference: Derivative of Doppler formula
    el_rad = np.radians(elevation_deg)
    
    # 简化: 天顶处多普勒率
    doppler_rate = (frequency_hz * v_orbital / c) * omega * (R_E / r)
    
    # 仰角修正 (天顶最大)
    doppler_rate *= np.sin(el_rad)
    
    return abs(doppler_rate)


# =============================================================================
# GEO卫星残余多普勒 (GEO Residual Doppler)
# =============================================================================

def calculate_geo_residual_doppler(
    frequency_hz: float,
    inclination_deg: float = 0.1,
    time_of_day_hours: float = 0.0
) -> float:
    """
    计算GEO卫星残余多普勒
    
    理想GEO (倾角=0, 离心率=0) 多普勒为零。
    实际GEO由于轨道倾角存在残余多普勒。
    
    Reference:
        Maral & Bousquet (2009), Section 5.2.3
    
    公式:
        v_inclination = 2π * R_GEO * sin(i) / T
        f_d = (f * v) / c * sin(2π*t/T)
        
    其中:
        i = 轨道倾角
        T = 恒星日 = 86164.09 s
    
    典型值:
        倾角0.1°时,L波段变化约 ±2-3 Hz
    
    Args:
        frequency_hz: 载波频率 [Hz]
        inclination_deg: 轨道倾角 [度]
        time_of_day_hours: 一天中的时间 [小时]
        
    Returns:
        残余多普勒 [Hz]
    """
    if inclination_deg < 0.001:
        return 0.0
    
    c = PhysicalConstants.C
    R_GEO = PhysicalConstants.R_EARTH + PhysicalConstants.H_GEO  # m
    T_sidereal = 86164.09  # 恒星日 [秒]
    
    # 倾角引起的南北向速度分量
    i_rad = np.radians(inclination_deg)
    v_inclination = 2 * np.pi * R_GEO * np.sin(i_rad) / T_sidereal
    
    # 时变因子 (日周期)
    t_seconds = time_of_day_hours * 3600
    time_factor = np.sin(2 * np.pi * t_seconds / T_sidereal)
    
    # 残余多普勒
    f_residual = (frequency_hz * v_inclination / c) * time_factor
    
    return f_residual


# =============================================================================
# 完整多普勒分析 (Complete Doppler Analysis)
# =============================================================================

def calculate_doppler_parameters(
    frequency_hz: float,
    satellite_config: SatelliteSystemConfig,
    elevation_deg: float,
    azimuth_deg: float = 0.0,
    satellite_heading_deg: float = 0.0,
    time_of_day_hours: float = 12.0
) -> DopplerParameters:
    """
    计算完整的多普勒参数
    
    Reference:
        3GPP TR 38.811 Section 6.7.1
        3GPP TR 38.821 Section 6.4
    
    Args:
        frequency_hz: 载波频率 [Hz]
        satellite_config: 卫星系统配置
        elevation_deg: 仰角 [度]
        azimuth_deg: 方位角 [度]
        satellite_heading_deg: 卫星运动方向 [度]
        time_of_day_hours: 一天中的时间 [小时]
        
    Returns:
        DopplerParameters 多普勒参数
    """
    c = PhysicalConstants.C
    
    if satellite_config.orbit_type == SatelliteOrbitType.GEO:
        # GEO卫星
        inclination = satellite_config.orbital_elements.inclination
        freq_shift = calculate_geo_residual_doppler(
            frequency_hz, inclination, time_of_day_hours
        )
        freq_rate = 0.0  # GEO多普勒率可忽略
        v_radial = freq_shift * c / frequency_hz
        
    else:
        # LEO卫星
        orbit_alt = satellite_config.orbital_elements.altitude
        
        freq_shift = calculate_leo_doppler_shift(
            frequency_hz, orbit_alt, elevation_deg,
            azimuth_deg, satellite_heading_deg
        )
        
        freq_rate = calculate_doppler_rate(
            frequency_hz, orbit_alt, elevation_deg
        )
        
        v_radial = freq_shift * c / frequency_hz
    
    # 归一化频移 (ppm)
    normalized_ppm = (freq_shift / frequency_hz) * 1e6
    
    return DopplerParameters(
        frequency_shift_hz=freq_shift,
        frequency_rate_hz_s=freq_rate,
        normalized_shift_ppm=normalized_ppm,
        velocity_radial_mps=v_radial
    )


# =============================================================================
# 多普勒补偿 (Doppler Compensation)
# =============================================================================

def calculate_doppler_compensation(
    doppler_params: DopplerParameters,
    beam_diameter_km: float = 50.0,
    orbit_altitude_km: float = 600.0
) -> DopplerCompensation:
    """
    计算多普勒预补偿和残余多普勒
    
    3GPP NTN定义了基于公共参考点的多普勒预补偿方案。
    
    Reference:
        3GPP TR 38.821 V16.0.0, Section 6.4.2
        "Doppler pre-compensation at the satellite"
    
    补偿方案:
        - 卫星端在下行链路预补偿波束中心的多普勒
        - 终端需要处理残余多普勒
        
    残余多普勒取决于:
        - 波束大小 (越大残余越大)
        - 终端在波束内的位置
    
    典型残余多普勒 (3GPP TR 38.821 Table 6.4.2-1):
        - LEO 600km, 50km波束: 0.94 ppm
        - LEO 600km, 100km波束: 1.88 ppm
    
    Args:
        doppler_params: 多普勒参数
        beam_diameter_km: 波束直径 [km]
        orbit_altitude_km: 轨道高度 [km]
        
    Returns:
        DopplerCompensation 补偿参数
    """
    # 预补偿 (波束中心多普勒)
    pre_compensation = doppler_params.frequency_shift_hz
    
    # 残余多普勒估算
    # Reference: 3GPP TR 38.821 Table 6.4.2-1
    # 残余多普勒与波束直径和轨道高度相关
    
    # 简化模型: 残余多普勒 ∝ 波束直径 / 轨道高度
    residual_factor = beam_diameter_km / orbit_altitude_km
    
    # 典型基准: 600km高度,50km波束 -> 0.94 ppm残余
    base_residual_ppm = 0.94
    residual_ppm = base_residual_ppm * residual_factor / (50.0 / 600.0)
    
    # 转换为Hz
    residual_hz = abs(doppler_params.frequency_shift_hz) * residual_ppm / abs(doppler_params.normalized_shift_ppm) if abs(doppler_params.normalized_shift_ppm) > 0.001 else 0.0
    
    return DopplerCompensation(
        pre_compensation_hz=pre_compensation,
        residual_doppler_hz=residual_hz,
        compensation_accuracy_ppm=residual_ppm
    )


# =============================================================================
# 船舶运动引起的多普勒 (Vessel Motion Doppler)
# =============================================================================

def calculate_vessel_doppler(
    frequency_hz: float,
    vessel_speed_knots: float,
    vessel_heading_deg: float,
    satellite_azimuth_deg: float,
    satellite_elevation_deg: float
) -> float:
    """
    计算船舶运动引起的多普勒频移
    
    对于海事卫星通信,船舶自身运动也会产生多普勒。
    
    Reference:
        ITU-R P.680-4, Section 2.1
    
    公式:
        f_d = (v_vessel / c) * f_c * cos(θ)
        
    其中 θ 为船舶运动方向与卫星方向的夹角
    
    典型值:
        20 knots船速 @ L波段: 最大约 ±50 Hz
    
    Args:
        frequency_hz: 载波频率 [Hz]
        vessel_speed_knots: 船速 [节]
        vessel_heading_deg: 船舶航向 [度]
        satellite_azimuth_deg: 卫星方位角 [度]
        satellite_elevation_deg: 卫星仰角 [度]
        
    Returns:
        多普勒频移 [Hz]
    """
    c = PhysicalConstants.C
    
    # 船速转换: 1 knot = 0.514444 m/s
    vessel_speed_mps = vessel_speed_knots * 0.514444
    
    # 计算船舶运动方向与卫星视线的夹角
    # 水平分量
    azimuth_diff = np.radians(satellite_azimuth_deg - vessel_heading_deg)
    horizontal_angle = np.cos(azimuth_diff)
    
    # 考虑仰角 (仰角越高,水平速度分量贡献越小)
    el_rad = np.radians(satellite_elevation_deg)
    effective_angle = horizontal_angle * np.cos(el_rad)
    
    # 径向速度分量
    v_radial = vessel_speed_mps * effective_angle
    
    # 多普勒频移
    f_doppler = (v_radial / c) * frequency_hz
    
    return f_doppler


# =============================================================================
# 总多普勒分析 (Total Doppler)
# =============================================================================

def calculate_total_doppler(
    frequency_hz: float,
    satellite_config: SatelliteSystemConfig,
    elevation_deg: float,
    azimuth_deg: float,
    vessel_speed_knots: float = 0.0,
    vessel_heading_deg: float = 0.0,
    satellite_heading_deg: float = 0.0
) -> Tuple[float, float, float]:
    """
    计算总多普勒频移
    
    包括卫星运动和船舶运动引起的多普勒。
    
    Args:
        frequency_hz: 载波频率 [Hz]
        satellite_config: 卫星系统配置
        elevation_deg: 仰角 [度]
        azimuth_deg: 方位角 [度]
        vessel_speed_knots: 船速 [节]
        vessel_heading_deg: 船舶航向 [度]
        satellite_heading_deg: 卫星运动方向 [度]
        
    Returns:
        (总多普勒, 卫星多普勒, 船舶多普勒) [Hz]
    """
    # 卫星多普勒
    sat_doppler_params = calculate_doppler_parameters(
        frequency_hz, satellite_config, elevation_deg,
        azimuth_deg, satellite_heading_deg
    )
    sat_doppler = sat_doppler_params.frequency_shift_hz
    
    # 船舶多普勒
    vessel_doppler = calculate_vessel_doppler(
        frequency_hz, vessel_speed_knots, vessel_heading_deg,
        azimuth_deg, elevation_deg
    )
    
    # 总多普勒
    total_doppler = sat_doppler + vessel_doppler
    
    return (total_doppler, sat_doppler, vessel_doppler)
