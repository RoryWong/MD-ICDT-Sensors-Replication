"""
海上卫星通信信道仿真模型 - 卫星几何计算
Maritime Satellite Communication Channel Simulation Model - Satellite Geometry Calculations

本模块提供卫星与地面站之间几何关系的计算功能，包括:
- 仰角和方位角计算
- 斜距计算
- LEO卫星轨道位置预测
- 可见性判断

参考文献:
---------
[1] Bate, R.R., Mueller, D.D., & White, J.E. (1971). Fundamentals of Astrodynamics
[2] Vallado, D.A. (2013). Fundamentals of Astrodynamics and Applications
[3] 3GPP TR 38.811 V15.4.0, Section 6.1 Deployment scenarios

作者: Maritime Satellite Channel Simulator
版本: 1.0.0
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, List, Optional
from datetime import datetime, timedelta

from ..constants import PhysicalConstants
from ..satellite_systems import (
    SatelliteSystemConfig, SatelliteOrbitType, OrbitalElements,
    GEOSatellitePosition
)


# =============================================================================
# 数据类定义 (Data Classes)
# =============================================================================

@dataclass
class GeodeticPosition:
    """
    大地坐标位置
    
    Attributes:
        latitude: 纬度 [度] (-90 to 90)
        longitude: 经度 [度] (-180 to 180)
        altitude: 海拔高度 [m] (海面为0)
    """
    latitude: float
    longitude: float
    altitude: float = 0.0
    
    def to_ecef(self) -> Tuple[float, float, float]:
        """
        转换为地心地固坐标系 (ECEF)
        
        Reference: WGS-84 coordinate transformation
        
        Returns:
            (x, y, z) in meters
        """
        lat_rad = np.radians(self.latitude)
        lon_rad = np.radians(self.longitude)
        
        # WGS-84参数
        a = 6378137.0  # 赤道半径 [m]
        f = 1 / 298.257223563  # 扁率
        e2 = 2*f - f**2  # 第一偏心率平方
        
        N = a / np.sqrt(1 - e2 * np.sin(lat_rad)**2)
        
        x = (N + self.altitude) * np.cos(lat_rad) * np.cos(lon_rad)
        y = (N + self.altitude) * np.cos(lat_rad) * np.sin(lon_rad)
        z = (N * (1 - e2) + self.altitude) * np.sin(lat_rad)
        
        return (x, y, z)


@dataclass
class SatelliteViewAngles:
    """
    卫星视角信息
    
    Attributes:
        elevation: 仰角 [度] (0-90)
        azimuth: 方位角 [度] (0-360, 北为0, 顺时针)
        slant_range: 斜距 [km]
        is_visible: 是否可见
    """
    elevation: float
    azimuth: float
    slant_range: float
    is_visible: bool


@dataclass
class LEOSatelliteState:
    """
    LEO卫星瞬时状态
    
    Attributes:
        latitude: 星下点纬度 [度]
        longitude: 星下点经度 [度]
        altitude: 轨道高度 [km]
        velocity: 轨道速度 [m/s]
        heading: 运动方向 [度]
    """
    latitude: float
    longitude: float
    altitude: float
    velocity: float
    heading: float


# =============================================================================
# GEO卫星几何计算 (GEO Satellite Geometry)
# =============================================================================

def calculate_geo_elevation_azimuth(
    observer: GeodeticPosition,
    sat_longitude: float
) -> SatelliteViewAngles:
    """
    计算GEO卫星的仰角和方位角
    
    基于球面几何的精确计算方法。
    
    Reference:
        - ITU-R S.1503 Method for calculating the link budget
        - Pratt, T., & Bostian, C. (2002). Satellite Communications
    
    公式来源:
        仰角: El = arctan((cos(ψ) - R_E/(R_E+h)) / sin(ψ))
        方位角: Az = arctan(tan(Δλ) / sin(φ))
        其中 ψ = arccos(cos(φ)cos(Δλ))
    
    Args:
        observer: 观测点位置
        sat_longitude: GEO卫星经度 [度]
        
    Returns:
        SatelliteViewAngles 包含仰角、方位角、斜距和可见性
    """
    # 常数
    R_E = PhysicalConstants.R_EARTH / 1000  # km
    h = PhysicalConstants.H_GEO / 1000       # km
    R_s = R_E + h  # GEO轨道半径
    
    # 转换为弧度
    lat_rad = np.radians(observer.latitude)
    delta_lon_rad = np.radians(sat_longitude - observer.longitude)
    
    # 计算地心角 ψ
    # Reference: Spherical trigonometry
    cos_psi = np.cos(lat_rad) * np.cos(delta_lon_rad)
    psi = np.arccos(np.clip(cos_psi, -1, 1))
    
    # 计算仰角
    # Reference: ITU-R S.1503
    if np.sin(psi) < 1e-10:
        # 星下点位置
        elevation = 90.0
    else:
        elevation = np.degrees(np.arctan(
            (cos_psi - R_E / R_s) / np.sin(psi)
        ))
    
    # 计算方位角
    # Reference: Spherical trigonometry
    if abs(observer.latitude) > 89.9:
        # 极点附近
        azimuth = 180.0 if sat_longitude > observer.longitude else 0.0
    else:
        azimuth_rad = np.arctan2(
            np.sin(delta_lon_rad),
            np.tan(lat_rad) * np.cos(delta_lon_rad) - np.sin(lat_rad) * 0
        )
        azimuth = np.degrees(azimuth_rad)
        
        # 北半球卫星在南方
        if observer.latitude > 0:
            azimuth = 180 - azimuth
        else:
            azimuth = 360 - azimuth if azimuth < 0 else azimuth
    
    # 标准化方位角到 [0, 360)
    azimuth = azimuth % 360
    
    # 计算斜距
    # Reference: Law of cosines in triangle Earth center - Observer - Satellite
    r_obs = R_E + observer.altitude / 1000  # km
    slant_range = np.sqrt(
        r_obs**2 + R_s**2 - 2 * r_obs * R_s * np.cos(psi)
    )
    
    # 可见性判断 (仰角>0°)
    is_visible = elevation > 0
    
    return SatelliteViewAngles(
        elevation=elevation,
        azimuth=azimuth,
        slant_range=slant_range,
        is_visible=is_visible
    )


def calculate_geo_slant_range(
    observer: GeodeticPosition,
    sat_longitude: float
) -> float:
    """
    计算到GEO卫星的斜距
    
    Reference: 3GPP TR 38.811 Section 6.1.2
    
    Args:
        observer: 观测点位置
        sat_longitude: GEO卫星经度 [度]
        
    Returns:
        斜距 [km]
    """
    view = calculate_geo_elevation_azimuth(observer, sat_longitude)
    return view.slant_range


# =============================================================================
# LEO卫星几何计算 (LEO Satellite Geometry)
# =============================================================================

def calculate_leo_satellite_position(
    orbital_elements: OrbitalElements,
    time_from_epoch: float
) -> LEOSatelliteState:
    """
    计算LEO卫星在给定时刻的位置
    
    使用简化的圆轨道模型计算卫星星下点位置。
    
    Reference:
        - Bate, R.R., Mueller, D.D., & White, J.E. (1971). 
          Fundamentals of Astrodynamics, Chapter 4
        - Vallado, D.A. (2013). Fundamentals of Astrodynamics, 
          Chapter 2 (Two-Body Problem)
    
    Args:
        orbital_elements: 轨道根数
        time_from_epoch: 从历元起算的时间 [秒]
        
    Returns:
        LEOSatelliteState 卫星状态
    """
    # 轨道参数
    a = orbital_elements.semi_major_axis * 1000  # m
    i = np.radians(orbital_elements.inclination)
    raan = np.radians(orbital_elements.raan)
    
    # 计算平均角速度 (mean motion)
    # n = sqrt(μ/a³)
    n = np.sqrt(PhysicalConstants.MU / a**3)
    
    # 计算当前真近点角
    # M = n * t (平近点角)
    M = n * time_from_epoch
    # 对于圆轨道 e≈0, ν ≈ M
    nu = M % (2 * np.pi)
    
    # 地球自转角速度
    omega_earth = 2 * np.pi / 86164.0905  # rad/s (恒星日)
    
    # 升交点赤经修正 (考虑地球自转)
    raan_corrected = raan - omega_earth * time_from_epoch
    
    # 卫星在轨道平面内的位置
    u = nu + np.radians(orbital_elements.arg_perigee)  # 纬度幅角
    
    # 转换到地心惯性坐标系 (ECI)
    # Reference: Vallado (2013), Equation 2-46
    x_eci = a * (np.cos(raan_corrected) * np.cos(u) - 
                 np.sin(raan_corrected) * np.sin(u) * np.cos(i))
    y_eci = a * (np.sin(raan_corrected) * np.cos(u) + 
                 np.cos(raan_corrected) * np.sin(u) * np.cos(i))
    z_eci = a * np.sin(u) * np.sin(i)
    
    # ECI转ECEF (考虑地球自转)
    theta_earth = omega_earth * time_from_epoch
    x_ecef = x_eci * np.cos(theta_earth) + y_eci * np.sin(theta_earth)
    y_ecef = -x_eci * np.sin(theta_earth) + y_eci * np.cos(theta_earth)
    z_ecef = z_eci
    
    # ECEF转经纬度
    r = np.sqrt(x_ecef**2 + y_ecef**2 + z_ecef**2)
    longitude = np.degrees(np.arctan2(y_ecef, x_ecef))
    latitude = np.degrees(np.arcsin(z_ecef / r))
    altitude = r / 1000 - PhysicalConstants.R_EARTH / 1000  # km
    
    # 计算轨道速度
    velocity = np.sqrt(PhysicalConstants.MU / a)
    
    # 计算运动方向 (简化)
    heading = np.degrees(raan_corrected + np.pi/2) % 360
    
    return LEOSatelliteState(
        latitude=latitude,
        longitude=longitude,
        altitude=altitude,
        velocity=velocity,
        heading=heading
    )


def calculate_leo_elevation_azimuth(
    observer: GeodeticPosition,
    satellite: LEOSatelliteState
) -> SatelliteViewAngles:
    """
    计算LEO卫星的仰角和方位角
    
    Reference:
        - 3GPP TR 38.811 Section 6.1
        - Pratt, T., & Bostian, C. (2002). Satellite Communications
    
    Args:
        observer: 观测点位置
        satellite: 卫星状态
        
    Returns:
        SatelliteViewAngles 视角信息
    """
    # 转换为ECEF坐标
    obs_ecef = observer.to_ecef()
    
    # 卫星ECEF坐标 (简化计算)
    sat_lat_rad = np.radians(satellite.latitude)
    sat_lon_rad = np.radians(satellite.longitude)
    sat_r = (PhysicalConstants.R_EARTH + satellite.altitude * 1000)
    
    sat_x = sat_r * np.cos(sat_lat_rad) * np.cos(sat_lon_rad)
    sat_y = sat_r * np.cos(sat_lat_rad) * np.sin(sat_lon_rad)
    sat_z = sat_r * np.sin(sat_lat_rad)
    
    # 计算观测者到卫星的向量
    dx = sat_x - obs_ecef[0]
    dy = sat_y - obs_ecef[1]
    dz = sat_z - obs_ecef[2]
    
    slant_range = np.sqrt(dx**2 + dy**2 + dz**2) / 1000  # km
    
    # 转换到本地坐标系 (ENU: East-North-Up)
    lat_rad = np.radians(observer.latitude)
    lon_rad = np.radians(observer.longitude)
    
    # 旋转矩阵 ECEF -> ENU
    # Reference: GPS satellite surveying textbooks
    e = -np.sin(lon_rad) * dx + np.cos(lon_rad) * dy
    n = (-np.sin(lat_rad) * np.cos(lon_rad) * dx - 
         np.sin(lat_rad) * np.sin(lon_rad) * dy + 
         np.cos(lat_rad) * dz)
    u = (np.cos(lat_rad) * np.cos(lon_rad) * dx + 
         np.cos(lat_rad) * np.sin(lon_rad) * dy + 
         np.sin(lat_rad) * dz)
    
    # 计算仰角和方位角
    horizontal_distance = np.sqrt(e**2 + n**2)
    elevation = np.degrees(np.arctan2(u, horizontal_distance))
    azimuth = np.degrees(np.arctan2(e, n)) % 360
    
    # 可见性判断
    is_visible = elevation > 0
    
    return SatelliteViewAngles(
        elevation=elevation,
        azimuth=azimuth,
        slant_range=slant_range,
        is_visible=is_visible
    )


def calculate_leo_slant_range(
    observer: GeodeticPosition,
    orbit_altitude_km: float,
    elevation_deg: float
) -> float:
    """
    根据仰角计算LEO卫星斜距
    
    使用球面几何精确公式。
    
    Reference:
        - 3GPP TR 38.811 Section 6.6.2
        - Geometry: Law of sines in triangle
    
    公式:
        d = sqrt((R_E + h)² - R_E²·cos²(El)) - R_E·sin(El)
    
    Args:
        observer: 观测点位置
        orbit_altitude_km: 轨道高度 [km]
        elevation_deg: 仰角 [度]
        
    Returns:
        斜距 [km]
    """
    R_E = PhysicalConstants.R_EARTH / 1000  # km
    h = orbit_altitude_km
    el_rad = np.radians(elevation_deg)
    
    # 精确公式
    # Reference: 3GPP TR 38.811 Section 6.6.2
    term1 = (R_E + h)**2 - (R_E * np.cos(el_rad))**2
    slant_range = np.sqrt(term1) - R_E * np.sin(el_rad)
    
    return slant_range


# =============================================================================
# 仰角与斜距转换 (Elevation-Range Conversion)
# =============================================================================

def elevation_to_slant_range(
    elevation_deg: float,
    orbit_altitude_km: float
) -> float:
    """
    仰角转斜距
    
    Reference: 3GPP TR 38.811 Section 6.6.2
    
    Args:
        elevation_deg: 仰角 [度]
        orbit_altitude_km: 轨道高度 [km]
        
    Returns:
        斜距 [km]
    """
    R_E = PhysicalConstants.R_EARTH / 1000
    h = orbit_altitude_km
    el_rad = np.radians(elevation_deg)
    
    term1 = (R_E + h)**2 - (R_E * np.cos(el_rad))**2
    return np.sqrt(term1) - R_E * np.sin(el_rad)


def slant_range_to_elevation(
    slant_range_km: float,
    orbit_altitude_km: float
) -> float:
    """
    斜距转仰角
    
    Reference: Inverse of 3GPP TR 38.811 formula
    
    Args:
        slant_range_km: 斜距 [km]
        orbit_altitude_km: 轨道高度 [km]
        
    Returns:
        仰角 [度]
    """
    R_E = PhysicalConstants.R_EARTH / 1000
    h = orbit_altitude_km
    d = slant_range_km
    
    # 使用余弦定理
    # (R_E + h)² = R_E² + d² - 2·R_E·d·cos(90° + El)
    # cos(90° + El) = -sin(El)
    cos_gamma = (d**2 + R_E**2 - (R_E + h)**2) / (2 * d * R_E)
    gamma = np.arccos(np.clip(cos_gamma, -1, 1))
    
    elevation = np.degrees(gamma) - 90
    return max(0, elevation)


# =============================================================================
# 可见性分析 (Visibility Analysis)
# =============================================================================

def calculate_minimum_elevation(orbit_altitude_km: float) -> float:
    """
    计算理论最小仰角 (地平线)
    
    Reference: Spherical geometry
    
    Args:
        orbit_altitude_km: 轨道高度 [km]
        
    Returns:
        最小仰角 [度]
    """
    R_E = PhysicalConstants.R_EARTH / 1000
    h = orbit_altitude_km
    
    # 最小仰角对应卫星在地平线
    min_el = np.degrees(np.arccos(R_E / (R_E + h))) - 90
    return min_el


def calculate_coverage_radius(
    orbit_altitude_km: float,
    min_elevation_deg: float
) -> float:
    """
    计算卫星覆盖半径
    
    Reference: 3GPP TR 38.811 Section 6.1.1
    
    Args:
        orbit_altitude_km: 轨道高度 [km]
        min_elevation_deg: 最小仰角 [度]
        
    Returns:
        地球表面覆盖半径 [km]
    """
    R_E = PhysicalConstants.R_EARTH / 1000
    h = orbit_altitude_km
    el_rad = np.radians(min_elevation_deg)
    
    # 中心角
    central_angle = np.arccos(R_E * np.cos(el_rad) / (R_E + h)) - el_rad
    
    # 地球表面弧长
    coverage_radius = R_E * central_angle
    
    return coverage_radius


def calculate_leo_pass_duration(
    orbit_altitude_km: float,
    min_elevation_deg: float = 5.0
) -> float:
    """
    计算LEO卫星过境持续时间
    
    假设卫星从地平线一侧到另一侧的直接过境。
    
    Reference: 
        - Orbital mechanics
        - 3GPP TR 38.821 Section 6
    
    Args:
        orbit_altitude_km: 轨道高度 [km]
        min_elevation_deg: 最小仰角 [度]
        
    Returns:
        过境时间 [秒]
    """
    R_E = PhysicalConstants.R_EARTH / 1000
    h = orbit_altitude_km
    
    # 覆盖半径
    coverage = calculate_coverage_radius(h, min_elevation_deg)
    
    # 卫星地面轨迹速度
    orbital_velocity = np.sqrt(PhysicalConstants.MU / ((R_E + h) * 1000))
    ground_velocity = orbital_velocity * R_E / (R_E + h)  # m/s
    
    # 过境时间
    pass_duration = (2 * coverage * 1000) / ground_velocity
    
    return pass_duration


# =============================================================================
# 卫星星座覆盖分析 (Constellation Coverage)
# =============================================================================

def estimate_visible_leo_satellites(
    observer: GeodeticPosition,
    constellation_size: int,
    orbit_altitude_km: float,
    inclination_deg: float,
    min_elevation_deg: float = 10.0
) -> int:
    """
    估算同时可见的LEO卫星数量
    
    基于统计模型的简化估算。
    
    Reference:
        - Walker constellation theory
        - Monte Carlo simulation results (approximated)
    
    Args:
        observer: 观测点位置
        constellation_size: 星座总卫星数
        orbit_altitude_km: 轨道高度 [km]
        inclination_deg: 轨道倾角 [度]
        min_elevation_deg: 最小仰角 [度]
        
    Returns:
        估算的可见卫星数量
    """
    # 计算单颗卫星覆盖面积
    coverage_radius = calculate_coverage_radius(orbit_altitude_km, min_elevation_deg)
    coverage_area = np.pi * coverage_radius**2
    
    # 地球表面积
    earth_surface = 4 * np.pi * (PhysicalConstants.R_EARTH / 1000)**2
    
    # 纬度因子 (高纬度覆盖密度更高)
    lat_factor = 1.0
    if abs(observer.latitude) > 45:
        lat_factor = 1.2
    if abs(observer.latitude) > inclination_deg:
        lat_factor = 0.5  # 超出轨道倾角覆盖
    
    # 估算可见卫星数
    visible_estimate = (coverage_area / earth_surface) * constellation_size * lat_factor
    
    return max(1, int(np.round(visible_estimate)))


# =============================================================================
# 传播时延计算 (Propagation Delay)
# =============================================================================

def calculate_propagation_delay(slant_range_km: float) -> float:
    """
    计算电波传播时延
    
    Reference: 基本物理定律 d = c * t
    
    Args:
        slant_range_km: 斜距 [km]
        
    Returns:
        传播时延 [ms]
    """
    return (slant_range_km * 1000 / PhysicalConstants.C) * 1000


def calculate_round_trip_delay(slant_range_km: float) -> float:
    """
    计算往返时延 (RTT)
    
    Args:
        slant_range_km: 斜距 [km]
        
    Returns:
        RTT [ms]
    """
    return 2 * calculate_propagation_delay(slant_range_km)


# =============================================================================
# 辅助函数 (Utility Functions)
# =============================================================================

def normalize_longitude(longitude: float) -> float:
    """将经度规范化到 [-180, 180) 范围"""
    lon = longitude % 360
    if lon >= 180:
        lon -= 360
    return lon


def haversine_distance(
    lat1: float, lon1: float,
    lat2: float, lon2: float
) -> float:
    """
    使用Haversine公式计算地球表面两点距离
    
    Reference: Haversine formula for great-circle distance
    
    Args:
        lat1, lon1: 点1的纬度和经度 [度]
        lat2, lon2: 点2的纬度和经度 [度]
        
    Returns:
        地表距离 [km]
    """
    R = PhysicalConstants.R_EARTH / 1000  # km
    
    lat1_rad = np.radians(lat1)
    lat2_rad = np.radians(lat2)
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    
    a = np.sin(dlat/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    
    return R * c
