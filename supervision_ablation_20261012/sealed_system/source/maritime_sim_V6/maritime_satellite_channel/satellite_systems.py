"""
海上卫星通信信道仿真模型 - 卫星系统定义
Maritime Satellite Communication Channel Simulation Model - Satellite System Definitions

本模块定义了支持的卫星通信系统及其轨道和链路参数。

支持的卫星系统:
- Inmarsat (GEO, L波段)
- 天通一号 Tiantong-1 (GEO, S波段)
- Starlink (LEO, Ku/Ka波段)
- 铱星 Iridium (LEO, L波段)
- 中国星网 China SatNet (LEO, Ku/Ka波段)

参考文献:
---------
[1] Inmarsat official specifications and FCC filings
[2] 天通一号公开技术资料
[3] SpaceX FCC filings for Starlink
[4] Iridium NEXT specifications
[5] ITU filings for China SatNet (GW constellation)
[6] 3GPP TR 38.821 V16.0.0 Section 6

作者: Maritime Satellite Channel Simulator
版本: 1.0.0
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from enum import Enum
from datetime import datetime

from .constants import (
    PhysicalConstants, FrequencyBand, FREQUENCY_BANDS
)


# =============================================================================
# 卫星类型定义 (Satellite Type Definitions)
# =============================================================================

class SatelliteOrbitType(Enum):
    """卫星轨道类型"""
    GEO = "GEO"    # 地球同步轨道 (Geostationary)
    LEO = "LEO"    # 低地球轨道 (Low Earth Orbit)
    MEO = "MEO"    # 中地球轨道 (Medium Earth Orbit)


class SatelliteSystem(Enum):
    """支持的卫星系统"""
    INMARSAT = "Inmarsat"
    TIANTONG = "Tiantong"
    STARLINK = "Starlink"
    IRIDIUM = "Iridium"
    CHINA_SATNET = "ChinaSatNet"


# =============================================================================
# 轨道参数数据类 (Orbital Parameters)
# =============================================================================

@dataclass
class OrbitalElements:
    """
    卫星轨道根数
    
    Reference: Orbital mechanics standard (Keplerian elements)
    
    Attributes:
        semi_major_axis: 半长轴 [km]
        eccentricity: 轨道离心率 
        inclination: 轨道倾角 [度]
        raan: 升交点赤经 (Right Ascension of Ascending Node) [度]
        arg_perigee: 近地点幅角 [度]
        true_anomaly: 真近点角 [度]
    """
    semi_major_axis: float
    eccentricity: float = 0.0
    inclination: float = 0.0
    raan: float = 0.0
    arg_perigee: float = 0.0
    true_anomaly: float = 0.0
    
    @property
    def altitude(self) -> float:
        """轨道高度 [km] (假设圆轨道)"""
        return self.semi_major_axis - PhysicalConstants.R_EARTH / 1000
    
    @property
    def orbital_period(self) -> float:
        """
        轨道周期 [秒]
        
        Reference: Kepler's third law
        T = 2π * sqrt(a³/μ)
        """
        a_m = self.semi_major_axis * 1000  # 转换为米
        return 2 * np.pi * np.sqrt(a_m**3 / PhysicalConstants.MU)
    
    @property
    def orbital_velocity(self) -> float:
        """
        轨道速度 [m/s]
        
        Reference: Circular orbit velocity
        v = sqrt(μ/r)
        """
        r_m = self.semi_major_axis * 1000
        return np.sqrt(PhysicalConstants.MU / r_m)


# =============================================================================
# 链路参数数据类 (Link Parameters)
# =============================================================================

@dataclass
class DownlinkParams:
    """
    下行链路参数
    
    Attributes:
        freq_min: 最低频率 [MHz]
        freq_max: 最高频率 [MHz]
        freq_center: 中心频率 [MHz]
        bandwidth: 带宽 [MHz]
        satellite_eirp: 卫星EIRP [dBW]
        polarization: 极化方式
    """
    freq_min: float
    freq_max: float
    freq_center: float
    bandwidth: float
    satellite_eirp: float
    polarization: str = "RHCP"  # Right-Hand Circular Polarization


@dataclass
class UplinkParams:
    """
    上行链路参数
    
    Attributes:
        freq_min: 最低频率 [MHz]
        freq_max: 最高频率 [MHz]
        freq_center: 中心频率 [MHz]
        bandwidth: 带宽 [MHz]
        max_terminal_eirp: 最大终端EIRP [dBW]
        polarization: 极化方式
    """
    freq_min: float
    freq_max: float
    freq_center: float
    bandwidth: float
    max_terminal_eirp: float
    polarization: str = "RHCP"


@dataclass
class TerminalParams:
    """
    终端参数
    
    Reference: Various maritime VSAT specifications
    
    Attributes:
        g_t: 品质因数 G/T [dB/K]
        antenna_gain: 天线增益 [dBi]
        antenna_diameter: 天线口径 [m]
        noise_figure: 噪声系数 [dB]
        eirp: 发射等效全向辐射功率 [dBW]
    """
    g_t: float
    antenna_gain: float
    antenna_diameter: float = 0.0
    noise_figure: float = 2.0
    eirp: float = 20.0


# =============================================================================
# 卫星系统完整定义 (Complete Satellite System Definition)
# =============================================================================

@dataclass
class SatelliteSystemConfig:
    """
    卫星系统完整配置
    
    Attributes:
        name: 系统名称
        system_type: 系统类型枚举
        orbit_type: 轨道类型
        frequency_band: 主要频段
        orbital_elements: 轨道根数
        downlink: 下行链路参数
        uplink: 上行链路参数
        terminal: 终端参数
        constellation_size: 星座规模
        coverage_latitude: 覆盖纬度范围 [度]
        one_way_delay_ms: 单向时延 [ms]
        handover_interval_s: 切换周期 [秒] (LEO)
        doppler_max_khz: 最大多普勒频移 [kHz] (LEO)
        description: 系统描述
        references: 参考资料列表
    """
    name: str
    system_type: SatelliteSystem
    orbit_type: SatelliteOrbitType
    frequency_band: FrequencyBand
    orbital_elements: OrbitalElements
    downlink: DownlinkParams
    uplink: UplinkParams
    terminal: TerminalParams
    constellation_size: int = 1
    coverage_latitude: float = 90.0
    one_way_delay_ms: float = 0.0
    handover_interval_s: float = 0.0
    doppler_max_khz: float = 0.0
    description: str = ""
    references: List[str] = field(default_factory=list)
    
    @property
    def is_geo(self) -> bool:
        return self.orbit_type == SatelliteOrbitType.GEO
    
    @property
    def is_leo(self) -> bool:
        return self.orbit_type == SatelliteOrbitType.LEO
    
    def calculate_propagation_delay(self, distance_km: float) -> float:
        """
        计算传播时延
        
        Args:
            distance_km: 传播距离 [km]
            
        Returns:
            传播时延 [ms]
        """
        return (distance_km * 1000 / PhysicalConstants.C) * 1000


# =============================================================================
# 预定义卫星系统配置 (Predefined Satellite System Configurations)
# =============================================================================

# -----------------------------------------------------------------------------
# Inmarsat (GEO, L波段)
# Reference: 
#   - Inmarsat FleetBroadband specifications
#   - FCC filing SAT-LOI-20070501-00059
# -----------------------------------------------------------------------------
INMARSAT_CONFIG = SatelliteSystemConfig(
    name="Inmarsat FleetBroadband",
    system_type=SatelliteSystem.INMARSAT,
    orbit_type=SatelliteOrbitType.GEO,
    frequency_band=FrequencyBand.L_BAND,
    orbital_elements=OrbitalElements(
        semi_major_axis=42164.0,  # km (GEO轨道)
        eccentricity=0.0,
        inclination=0.0,  # 理想赤道轨道
    ),
    downlink=DownlinkParams(
        freq_min=1525.0,     # MHz
        freq_max=1559.0,     # MHz
        freq_center=1542.0,  # MHz
        bandwidth=34.0,      # MHz
        satellite_eirp=32.0, # dBW per-user (spot beam ~62 dBW shared among users)
        polarization="RHCP"
    ),
    uplink=UplinkParams(
        freq_min=1626.5,     # MHz
        freq_max=1660.5,     # MHz
        freq_center=1643.5,  # MHz
        bandwidth=34.0,      # MHz
        max_terminal_eirp=22.0,  # dBW (FleetBroadband 500)
        polarization="RHCP"
    ),
    terminal=TerminalParams(
        g_t=-7.0,            # dB/K @ 5° elevation (FB500)
        antenna_gain=15.0,   # dBi
        antenna_diameter=0.25,  # m (典型海事终端)
        noise_figure=2.5,
        eirp=22.0
    ),
    constellation_size=4,    # I-4卫星星座
    coverage_latitude=82.0,  # ±82°纬度
    one_way_delay_ms=260.0,  # 典型单向时延
    handover_interval_s=0.0, # GEO无需切换
    doppler_max_khz=0.0,     # GEO多普勒可忽略
    description="Inmarsat FleetBroadband maritime communication system",
    references=[
        "Inmarsat-4 Technical Specifications",
        "FCC SAT-LOI-20070501-00059",
        "ITU-R M.1188 Inmarsat system description"
    ]
)


# -----------------------------------------------------------------------------
# 天通一号 Tiantong-1 (GEO, S波段)
# Reference:
#   - 公开技术资料
#   - ITU filing 资料
# -----------------------------------------------------------------------------
TIANTONG_CONFIG = SatelliteSystemConfig(
    name="天通一号 Tiantong-1",
    system_type=SatelliteSystem.TIANTONG,
    orbit_type=SatelliteOrbitType.GEO,
    frequency_band=FrequencyBand.S_BAND,
    orbital_elements=OrbitalElements(
        semi_major_axis=42164.0,  # km
        eccentricity=0.0,
        inclination=0.0,
        raan=101.4,  # 01星轨位
    ),
    downlink=DownlinkParams(
        freq_min=2170.0,     # MHz
        freq_max=2200.0,     # MHz
        freq_center=2185.0,  # MHz
        bandwidth=30.0,      # MHz
        satellite_eirp=30.0, # dBW per-user (spot beam shared)
        polarization="RHCP"
    ),
    uplink=UplinkParams(
        freq_min=1980.0,     # MHz
        freq_max=2010.0,     # MHz
        freq_center=1995.0,  # MHz
        bandwidth=30.0,      # MHz
        max_terminal_eirp=20.0,
        polarization="RHCP"
    ),
    terminal=TerminalParams(
        g_t=-10.0,           # dB/K (估计)
        antenna_gain=12.0,   # dBi
        antenna_diameter=0.2,
        noise_figure=2.5,
        eirp=20.0
    ),
    constellation_size=3,    # 01星, 02星, 03星
    coverage_latitude=75.0,  # 中国及周边海域
    one_way_delay_ms=250.0,
    handover_interval_s=0.0,
    doppler_max_khz=0.0,
    description="中国天通一号卫星移动通信系统",
    references=[
        "天通一号卫星系统技术标准",
        "ITU filing for Tiantong",
        "中国卫星移动通信有限公司技术规范"
    ]
)


# -----------------------------------------------------------------------------
# Starlink (LEO, Ku/Ka波段)
# Reference:
#   - SpaceX FCC filings
#   - FCC-18-38 and subsequent modifications
#   - 3GPP TR 38.821 Table 6.1-1
# -----------------------------------------------------------------------------
STARLINK_CONFIG = SatelliteSystemConfig(
    name="Starlink",
    system_type=SatelliteSystem.STARLINK,
    orbit_type=SatelliteOrbitType.LEO,
    frequency_band=FrequencyBand.KU_BAND,
    orbital_elements=OrbitalElements(
        semi_major_axis=6921.0,  # km (550km + 6371km)
        eccentricity=0.0,
        inclination=53.0,    # 主壳层倾角
    ),
    downlink=DownlinkParams(
        freq_min=10700.0,    # MHz
        freq_max=12700.0,    # MHz
        freq_center=11700.0, # MHz
        bandwidth=2000.0,    # MHz
        satellite_eirp=34.0,  # dBW per-user (per-beam ~42 dBW, ~20 users/beam, 42-13=29+5 margin)
        polarization="RHCP"
    ),
    uplink=UplinkParams(
        freq_min=14000.0,    # MHz
        freq_max=14500.0,    # MHz
        freq_center=14250.0, # MHz
        bandwidth=500.0,     # MHz
        max_terminal_eirp=43.0,  # dBW — 海事版/企业版相控阵全功率 (FCC标准用户终端为38.2 dBW)
        polarization="RHCP"
    ),
    terminal=TerminalParams(
        g_t=10.0,            # dB/K (相控阵)
        antenna_gain=35.0,   # dBi (相控阵)
        antenna_diameter=0.5,  # m (方形相控阵等效)
        noise_figure=1.5,
        eirp=43.0  # dBW — 海事版/企业版 (标准版38.2 dBW per FCC filing)
    ),
    constellation_size=4408,  # 第一代星座规模
    coverage_latitude=57.0,   # 53°倾角覆盖约±57°
    one_way_delay_ms=3.0,     # 2-4ms典型值
    handover_interval_s=15.0, # 约15秒切换一次
    doppler_max_khz=50.0,     # 最大多普勒频移
    description="SpaceX Starlink LEO broadband constellation",
    references=[
        "SpaceX FCC filing SAT-MOD-20190830-00087",
        "FCC-18-38 Starlink Authorization",
        "3GPP TR 38.821 Table 6.1-1"
    ]
)


# -----------------------------------------------------------------------------
# 铱星 Iridium NEXT (LEO, L波段)
# Reference:
#   - Iridium NEXT specifications
#   - FCC filings
#   - 3GPP TR 38.821
# -----------------------------------------------------------------------------
IRIDIUM_CONFIG = SatelliteSystemConfig(
    name="Iridium NEXT",
    system_type=SatelliteSystem.IRIDIUM,
    orbit_type=SatelliteOrbitType.LEO,
    frequency_band=FrequencyBand.L_BAND,
    orbital_elements=OrbitalElements(
        semi_major_axis=7151.0,  # km (780km + 6371km)
        eccentricity=0.0,
        inclination=86.4,    # 近极地轨道
    ),
    downlink=DownlinkParams(
        freq_min=1616.0,     # MHz
        freq_max=1626.5,     # MHz
        freq_center=1621.25, # MHz
        bandwidth=10.5,      # MHz
        satellite_eirp=25.0, # dBW
        polarization="RHCP"
    ),
    uplink=UplinkParams(
        freq_min=1616.0,     # MHz (TDD)
        freq_max=1626.5,     # MHz
        freq_center=1621.25, # MHz
        bandwidth=10.5,      # MHz
        max_terminal_eirp=7.0,
        polarization="RHCP"
    ),
    terminal=TerminalParams(
        g_t=-23.0,           # dB/K (手持终端)
        antenna_gain=3.0,    # dBi (全向天线)
        antenna_diameter=0.0,
        noise_figure=3.0,
        eirp=7.0
    ),
    constellation_size=66,   # 6轨道面 × 11颗
    coverage_latitude=90.0,  # 全球覆盖
    one_way_delay_ms=6.0,    # 2.6-9.1ms
    handover_interval_s=9.0, # 约9分钟过境时间
    doppler_max_khz=45.0,    # 多普勒补偿范围
    description="Iridium NEXT LEO constellation for global voice and data",
    references=[
        "Iridium NEXT System Description",
        "FCC filing for Iridium NEXT",
        "3GPP TR 38.821 Table 6.1-1"
    ]
)


# -----------------------------------------------------------------------------
# 中国星网 China SatNet (LEO, Ku/Ka波段)
# Reference:
#   - ITU filing (GW constellation)
#   - 公开报道
# -----------------------------------------------------------------------------
CHINA_SATNET_CONFIG = SatelliteSystemConfig(
    name="中国星网 China SatNet",
    system_type=SatelliteSystem.CHINA_SATNET,
    orbit_type=SatelliteOrbitType.LEO,
    frequency_band=FrequencyBand.KU_BAND,
    orbital_elements=OrbitalElements(
        semi_major_axis=6921.0,  # km (假设550km轨道)
        eccentricity=0.0,
        inclination=55.0,    # 估计值
    ),
    downlink=DownlinkParams(
        freq_min=10700.0,    # MHz (Ku波段)
        freq_max=12700.0,    # MHz
        freq_center=11700.0, # MHz
        bandwidth=2000.0,    # MHz
        satellite_eirp=36.0, # dBW (每波束 EIRP, 参考 Starlink FCC filing)
        polarization="RHCP"
    ),
    uplink=UplinkParams(
        freq_min=14000.0,    # MHz
        freq_max=14500.0,    # MHz
        freq_center=14250.0, # MHz
        bandwidth=500.0,     # MHz
        max_terminal_eirp=40.0,
        polarization="RHCP"
    ),
    terminal=TerminalParams(
        g_t=8.0,
        antenna_gain=32.0,
        antenna_diameter=0.4,
        noise_figure=2.0,
        eirp=40.0
    ),
    constellation_size=12992,  # 规划总数
    coverage_latitude=65.0,
    one_way_delay_ms=4.0,
    handover_interval_s=15.0,
    doppler_max_khz=48.0,
    description="中国卫星网络集团LEO宽带星座",
    references=[
        "ITU filing for GW constellation",
        "中国星网公开资料",
        "SpaceNews reports on China SatNet"
    ]
)


# =============================================================================
# 卫星系统注册表 (Satellite System Registry)
# =============================================================================

SATELLITE_SYSTEMS: Dict[SatelliteSystem, SatelliteSystemConfig] = {
    SatelliteSystem.INMARSAT: INMARSAT_CONFIG,
    SatelliteSystem.TIANTONG: TIANTONG_CONFIG,
    SatelliteSystem.STARLINK: STARLINK_CONFIG,
    SatelliteSystem.IRIDIUM: IRIDIUM_CONFIG,
    SatelliteSystem.CHINA_SATNET: CHINA_SATNET_CONFIG,
}


def get_satellite_system(system: SatelliteSystem) -> SatelliteSystemConfig:
    """获取卫星系统配置"""
    return SATELLITE_SYSTEMS[system]


def get_all_geo_systems() -> List[SatelliteSystemConfig]:
    """获取所有GEO卫星系统"""
    return [s for s in SATELLITE_SYSTEMS.values() if s.is_geo]


def get_all_leo_systems() -> List[SatelliteSystemConfig]:
    """获取所有LEO卫星系统"""
    return [s for s in SATELLITE_SYSTEMS.values() if s.is_leo]


# =============================================================================
# GEO卫星具体位置 (GEO Satellite Positions)
# =============================================================================

@dataclass
class GEOSatellitePosition:
    """
    GEO卫星位置信息
    
    Attributes:
        name: 卫星名称
        longitude: 星下点经度 [度]
        coverage_region: 覆盖区域描述
    """
    name: str
    longitude: float
    coverage_region: str


# Inmarsat-4 星座位置
# Reference: Inmarsat official website
INMARSAT_POSITIONS = [
    GEOSatellitePosition("I-4 F1 (APAC)", 143.5, "亚太地区"),
    GEOSatellitePosition("I-4 F2 (EMEA)", 64.0, "欧洲/中东/非洲"),
    GEOSatellitePosition("I-4 F3 (Americas)", -98.0, "美洲"),
    GEOSatellitePosition("I-4 F4 (Alphasat)", 25.0, "欧洲/中东补充"),
]

# 天通一号位置
# Reference: 公开资料
TIANTONG_POSITIONS = [
    GEOSatellitePosition("天通一号01星", 101.4, "亚太地区"),
    GEOSatellitePosition("天通一号02星", 91.5, "亚太地区"),
    GEOSatellitePosition("天通一号03星", 81.5, "亚洲/中东"),
]


def get_visible_geo_satellites(longitude: float, latitude: float, 
                               system: SatelliteSystem = None) -> List[GEOSatellitePosition]:
    """
    获取给定位置可见的GEO卫星
    
    Args:
        longitude: 观测点经度 [度]
        latitude: 观测点纬度 [度]
        system: 指定卫星系统 (可选)
        
    Returns:
        可见卫星列表
    """
    visible = []
    
    # 简化的可见性判断: 经度差<80°且纬度在覆盖范围内
    if system == SatelliteSystem.INMARSAT or system is None:
        for sat in INMARSAT_POSITIONS:
            lon_diff = abs(longitude - sat.longitude)
            if lon_diff > 180:
                lon_diff = 360 - lon_diff
            if lon_diff < 80 and abs(latitude) < 82:
                visible.append(sat)
    
    if system == SatelliteSystem.TIANTONG or system is None:
        for sat in TIANTONG_POSITIONS:
            lon_diff = abs(longitude - sat.longitude)
            if lon_diff > 180:
                lon_diff = 360 - lon_diff
            if lon_diff < 80 and abs(latitude) < 75:
                visible.append(sat)
    
    return visible
