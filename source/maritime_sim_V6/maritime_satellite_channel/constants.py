"""
海上卫星通信信道仿真模型 - 物理常数与系统参数定义
Maritime Satellite Communication Channel Simulation Model - Physical Constants and System Parameters

本模块定义了仿真所需的所有物理常数和卫星系统参数。

参考文献 (References):
-----------------------
[1] 3GPP TR 38.811 V15.4.0 (2020-09): Study on New Radio (NR) to support non-terrestrial networks
[2] 3GPP TR 38.821 V16.0.0 (2021-03): Solutions for NR to support non-terrestrial networks (NTN)
[3] ITU-R P.618-14 (2023): Propagation data required for the design of Earth-space systems
[4] ITU-R P.676-13 (2022): Attenuation by atmospheric gases and related effects
[5] ITU-R P.838-3 (2005): Specific attenuation model for rain
[6] ITU-R P.531-14 (2019): Ionospheric propagation data for satellite systems
[7] ITU-R P.453-14 (2019): The radio refractive index

作者: Maritime Satellite Channel Simulator
版本: 1.0.0
"""

import numpy as np
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Tuple, Optional


# =============================================================================
# 基本物理常数 (Fundamental Physical Constants)
# =============================================================================

class PhysicalConstants:
    """
    基本物理常数
    
    References:
        - CODATA 2018 recommended values
        - ITU-R P.676-13 for atmospheric constants
    """
    # 光速 (Speed of light in vacuum) [m/s]
    C = 299792458.0
    
    # 地球引力常数 (Earth's gravitational parameter) [m³/s²]
    # Reference: WGS-84
    MU = 3.986004418e14
    
    # 地球平均半径 (Mean Earth radius) [m]
    # Reference: WGS-84 mean radius
    R_EARTH = 6371000.0
    
    # 地球赤道半径 (Earth's equatorial radius) [m]
    # Reference: WGS-84
    R_EARTH_EQUATORIAL = 6378137.0
    
    # 玻尔兹曼常数 (Boltzmann constant) [J/K]
    K_BOLTZMANN = 1.380649e-23
    
    # 标准大气压 (Standard atmospheric pressure) [hPa]
    P_STANDARD = 1013.25
    
    # 标准大气温度 (Standard atmospheric temperature) [K]
    T_STANDARD = 288.15
    
    # GEO轨道高度 (GEO orbit altitude) [m]
    # Reference: Geostationary orbit definition
    H_GEO = 35786000.0
    
    # 电离层常数 (Ionospheric constant) [m³/s²]
    # Reference: ITU-R P.531-14, Equation 1
    # 用于计算电离层时延: τ = 40.3 * TEC / (c * f²)
    IONOSPHERE_CONST = 40.3


# =============================================================================
# 频段定义 (Frequency Band Definitions)
# =============================================================================

class FrequencyBand(Enum):
    """
    卫星通信频段定义
    
    Reference: ITU Radio Regulations, 3GPP TS 38.101-5
    """
    L_BAND = "L"      # 1-2 GHz (移动卫星服务)
    S_BAND = "S"      # 2-4 GHz (天通一号等)
    KU_BAND = "Ku"    # 12-18 GHz (Starlink下行, VSAT)
    KA_BAND = "Ka"    # 26.5-40 GHz (高通量卫星)


@dataclass
class FrequencyBandParams:
    """
    频段参数
    
    Attributes:
        name: 频段名称
        freq_min: 最低频率 [Hz]
        freq_max: 最高频率 [Hz]
        typical_freq: 典型工作频率 [Hz]
        wavelength: 对应波长 [m]
    """
    name: str
    freq_min: float
    freq_max: float
    typical_freq: float
    
    @property
    def wavelength(self) -> float:
        """计算典型工作频率对应的波长"""
        return PhysicalConstants.C / self.typical_freq


# 预定义频段参数
# Reference: ITU Radio Regulations Article 5, 3GPP TS 38.101-5
FREQUENCY_BANDS: Dict[FrequencyBand, FrequencyBandParams] = {
    FrequencyBand.L_BAND: FrequencyBandParams(
        name="L-Band",
        freq_min=1.0e9,
        freq_max=2.0e9,
        typical_freq=1.545e9  # Inmarsat下行中心频率
    ),
    FrequencyBand.S_BAND: FrequencyBandParams(
        name="S-Band",
        freq_min=2.0e9,
        freq_max=4.0e9,
        typical_freq=2.185e9  # 天通一号下行中心频率
    ),
    FrequencyBand.KU_BAND: FrequencyBandParams(
        name="Ku-Band",
        freq_min=12.0e9,
        freq_max=18.0e9,
        typical_freq=11.7e9  # Starlink用户下行典型频率
    ),
    FrequencyBand.KA_BAND: FrequencyBandParams(
        name="Ka-Band",
        freq_min=26.5e9,
        freq_max=40.0e9,
        typical_freq=20.0e9  # Ka波段典型下行频率
    ),
}


# =============================================================================
# 雨衰系数 (Rain Attenuation Coefficients)
# =============================================================================

@dataclass
class RainCoefficients:
    """
    ITU-R P.838-3 雨衰系数
    
    Reference: ITU-R P.838-3 (2005), Table 1 & Table 2
    γ_R = k * R^α [dB/km]
    
    Attributes:
        kH: 水平极化k系数
        kV: 垂直极化k系数
        alphaH: 水平极化α系数
        alphaV: 垂直极化α系数
    """
    kH: float
    kV: float
    alphaH: float
    alphaV: float


# ITU-R P.838-3 Table 1 & Table 2 数据 (部分频点)
# 完整数据可通过ITU-R P.838-3中的回归公式计算
RAIN_COEFFICIENTS: Dict[float, RainCoefficients] = {
    # freq_ghz: RainCoefficients(kH, kV, alphaH, alphaV)
    1.5: RainCoefficients(3.87e-5, 3.52e-5, 0.912, 0.880),
    2.0: RainCoefficients(1.54e-4, 1.38e-4, 0.963, 0.923),
    4.0: RainCoefficients(8.01e-4, 7.14e-4, 1.327, 1.276),
    6.0: RainCoefficients(1.88e-3, 1.64e-3, 1.216, 1.185),
    8.0: RainCoefficients(4.54e-3, 3.99e-3, 1.174, 1.145),
    10.0: RainCoefficients(9.79e-3, 8.55e-3, 1.129, 1.107),
    12.0: RainCoefficients(0.0188, 0.0168, 1.217, 1.200),
    14.0: RainCoefficients(0.0367, 0.0335, 1.154, 1.128),
    18.0: RainCoefficients(0.0751, 0.0691, 1.099, 1.065),
    20.0: RainCoefficients(0.0963, 0.0887, 1.073, 1.043),
    26.0: RainCoefficients(0.187, 0.175, 1.021, 0.988),
    30.0: RainCoefficients(0.267, 0.254, 0.979, 0.945),
    40.0: RainCoefficients(0.397, 0.375, 0.908, 0.876),
}


# =============================================================================
# 大气气体衰减系数 (Atmospheric Gas Attenuation)
# =============================================================================

@dataclass
class GasAttenuation:
    """
    ITU-R P.676-13 大气气体衰减
    
    Reference: ITU-R P.676-13 (2022), Figure 1 & Annex 2
    
    Attributes:
        gamma_o: 氧气比衰减 [dB/km]
        gamma_w: 水汽比衰减 [dB/km] (标准水汽密度7.5 g/m³)
    """
    gamma_o: float
    gamma_w: float
    
    @property
    def total(self) -> float:
        """总比衰减"""
        return self.gamma_o + self.gamma_w


# ITU-R P.676-13 标准大气条件下的典型值
# 温度: 15°C, 气压: 1013.25 hPa, 水汽密度: 7.5 g/m³
GAS_ATTENUATION: Dict[float, GasAttenuation] = {
    # freq_ghz: GasAttenuation(gamma_o, gamma_w)
    1.5: GasAttenuation(0.0055, 0.0008),
    2.0: GasAttenuation(0.0066, 0.0011),
    4.0: GasAttenuation(0.0069, 0.0020),
    6.0: GasAttenuation(0.0072, 0.0035),
    8.0: GasAttenuation(0.0077, 0.0060),
    10.0: GasAttenuation(0.0085, 0.0100),
    12.0: GasAttenuation(0.0096, 0.0160),
    14.0: GasAttenuation(0.0109, 0.0230),
    18.0: GasAttenuation(0.0134, 0.0380),
    20.0: GasAttenuation(0.0120, 0.0500),
    22.0: GasAttenuation(0.0180, 0.1800),  # 水汽吸收峰
    26.0: GasAttenuation(0.0140, 0.0700),
    30.0: GasAttenuation(0.0180, 0.1000),
}


# =============================================================================
# 阴影衰落参数 (Shadow Fading Parameters)
# =============================================================================

@dataclass
class ShadowFadingParams:
    """
    3GPP TR 38.811 阴影衰落参数
    
    Reference: 3GPP TR 38.811 V15.4.0, Table 6.6.2-1
    
    Attributes:
        sigma_10: 10°仰角时的标准差 [dB]
        sigma_50: 50°仰角时的标准差 [dB]
        sigma_90: 90°仰角时的标准差 [dB]
    """
    sigma_10: float
    sigma_50: float
    sigma_90: float
    
    def get_sigma(self, elevation_deg: float) -> float:
        """
        根据仰角插值计算阴影衰落标准差
        
        Args:
            elevation_deg: 仰角 [度]
            
        Returns:
            阴影衰落标准差 [dB]
        """
        if elevation_deg <= 10:
            return self.sigma_10
        elif elevation_deg <= 50:
            # 10°到50°之间线性插值
            return self.sigma_10 + (self.sigma_50 - self.sigma_10) * (elevation_deg - 10) / 40
        elif elevation_deg <= 90:
            # 50°到90°之间线性插值
            return self.sigma_50 + (self.sigma_90 - self.sigma_50) * (elevation_deg - 50) / 40
        else:
            return self.sigma_90


# 3GPP TR 38.811 Table 6.6.2-1 阴影衰落参数 (S波段)
# Reference: 3GPP TR 38.811 V15.4.0, Section 6.6.2
SHADOW_FADING_PARAMS = {
    "dense_urban_los": ShadowFadingParams(3.0, 2.5, 2.0),
    "dense_urban_nlos": ShadowFadingParams(9.0, 7.0, 5.0),
    "urban_los": ShadowFadingParams(2.0, 1.5, 1.0),
    "urban_nlos": ShadowFadingParams(8.0, 6.0, 4.0),
    "suburban_los": ShadowFadingParams(1.5, 1.0, 0.5),
    "suburban_nlos": ShadowFadingParams(7.0, 5.0, 3.0),
    "rural_los": ShadowFadingParams(1.5, 1.0, 0.65),
    "rural_nlos": ShadowFadingParams(6.0, 4.0, 3.0),
    # 海洋环境 (LOS条件) - 阴影衰落较小
    # Reference: 3GPP TR 38.811 Section 6.6.2, maritime environment extrapolation
    "maritime_los": ShadowFadingParams(0.75, 0.4, 0.25),
    "maritime_nlos": ShadowFadingParams(2.0, 1.5, 1.0),
}


# =============================================================================
# 时延扩展参数 (Delay Spread Parameters)
# =============================================================================

# 3GPP TR 38.811 Section 6.7.2 时延扩展参数
# Reference: 3GPP TR 38.811 V15.4.0, Table 6.7.2-1
DELAY_SPREAD = {
    "rural_los": 30e-9,      # 30 ns
    "suburban_los": 50e-9,   # 50 ns
    "urban_los": 100e-9,     # 100 ns
    "urban_nlos": 300e-9,    # 300 ns
    "maritime_los": 20e-9,   # 20 ns - 海洋环境多径较少
    "maritime_nlos": 50e-9,  # 50 ns
}


# =============================================================================
# NTN-TDL信道模型参数 (NTN-TDL Channel Model)
# =============================================================================

@dataclass
class NTN_TDL_Model:
    """
    3GPP NTN-TDL信道模型参数
    
    Reference: 3GPP TR 38.811 V15.4.0, Section 6.9.2
    
    Attributes:
        name: 模型名称
        delays_normalized: 归一化时延 (τ/DS)
        powers_dB: 各径功率 [dB]
        K_factor_dB: 第一径莱斯K因子 [dB]
        description: 模型描述
    """
    name: str
    delays_normalized: list
    powers_dB: list
    K_factor_dB: float
    description: str


# 3GPP TR 38.811 NTN-TDL信道模型 (LOS条件, 50°仰角)
# Reference: 3GPP TR 38.811 V15.4.0, Table 6.9.2-1 to 6.9.2-4
NTN_TDL_MODELS = {
    "NTN-TDL-A": NTN_TDL_Model(
        name="NTN-TDL-A",
        delays_normalized=[0.0, 0.3819, 0.4025, 0.5868],
        powers_dB=[0.0, -13.6, -14.2, -17.4],
        K_factor_dB=float('inf'),  # NLOS
        description="NLOS, 农村/郊区环境"
    ),
    "NTN-TDL-B": NTN_TDL_Model(
        name="NTN-TDL-B",
        delays_normalized=[0.0, 0.4000, 0.8000, 1.2000],
        powers_dB=[0.0, -10.0, -15.0, -20.0],
        K_factor_dB=float('inf'),  # NLOS
        description="NLOS, 城市环境"
    ),
    "NTN-TDL-C": NTN_TDL_Model(
        name="NTN-TDL-C",
        delays_normalized=[0.0, 0.6252, 1.1620],
        powers_dB=[0.0, -6.582, -11.524],
        K_factor_dB=10.0,  # LOS
        description="LOS, 高仰角 (>50°)"
    ),
    "NTN-TDL-D": NTN_TDL_Model(
        name="NTN-TDL-D",
        delays_normalized=[0.0, 0.5, 1.0],
        powers_dB=[0.0, -8.0, -15.0],
        K_factor_dB=12.0,  # 强LOS
        description="强LOS, 开阔海洋环境"
    ),
}


# =============================================================================
# 船舶运动参数 (Vessel Motion Parameters)
# =============================================================================

@dataclass
class VesselMotionParams:
    """
    船舶运动参数 (基于海况等级)
    
    Reference: 
        - Douglas Sea Scale (WMO Code 3700)
        - IMO MSC/Circ.1228
        - Karasawa & Shiokawa, IEEE Trans. AP, 1984
    
    Attributes:
        roll_amplitude: 横摇幅度 [度]
        pitch_amplitude: 纵摇幅度 [度]
        yaw_amplitude: 艏摇幅度 [度]
        roll_period: 横摇周期 [秒]
        pitch_period: 纵摇周期 [秒]
    """
    roll_amplitude: float
    pitch_amplitude: float
    yaw_amplitude: float
    roll_period: float
    pitch_period: float


# 不同船型和海况下的典型运动参数
# Reference: Various naval architecture references, DNV GL rules
VESSEL_MOTION_PARAMS = {
    # 小型船 (<50m)
    "small": {
        0: VesselMotionParams(0.5, 0.3, 0.1, 6.0, 5.0),    # 平静海况
        1: VesselMotionParams(2.0, 1.0, 0.5, 6.0, 5.0),    # 轻微
        2: VesselMotionParams(5.0, 3.0, 1.0, 7.0, 5.5),    # 轻微
        3: VesselMotionParams(10.0, 6.0, 2.0, 8.0, 6.0),   # 轻浪
        4: VesselMotionParams(15.0, 8.0, 3.0, 9.0, 7.0),   # 中浪
        5: VesselMotionParams(25.0, 12.0, 4.0, 10.0, 8.0), # 大浪
        6: VesselMotionParams(30.0, 15.0, 5.0, 12.0, 9.0), # 巨浪
    },
    # 中型船 (50-150m)
    "medium": {
        0: VesselMotionParams(0.3, 0.2, 0.05, 10.0, 6.0),
        1: VesselMotionParams(1.0, 0.5, 0.2, 10.0, 6.0),
        2: VesselMotionParams(3.0, 1.5, 0.5, 11.0, 7.0),
        3: VesselMotionParams(6.0, 3.0, 1.0, 12.0, 8.0),
        4: VesselMotionParams(10.0, 5.0, 2.0, 13.0, 9.0),
        5: VesselMotionParams(15.0, 8.0, 3.0, 14.0, 10.0),
        6: VesselMotionParams(18.0, 10.0, 4.0, 15.0, 11.0),
    },
    # 大型船 (>150m)
    "large": {
        0: VesselMotionParams(0.2, 0.1, 0.02, 15.0, 8.0),
        1: VesselMotionParams(0.5, 0.3, 0.1, 15.0, 8.0),
        2: VesselMotionParams(1.5, 0.8, 0.3, 16.0, 9.0),
        3: VesselMotionParams(4.0, 2.0, 0.5, 17.0, 10.0),
        4: VesselMotionParams(7.0, 3.5, 1.0, 18.0, 11.0),
        5: VesselMotionParams(10.0, 5.0, 2.0, 20.0, 12.0),
        6: VesselMotionParams(12.0, 6.0, 3.0, 22.0, 13.0),
    },
}


# =============================================================================
# 道格拉斯海况等级 (Douglas Sea Scale)
# =============================================================================

@dataclass
class SeaStateParams:
    """
    道格拉斯海况等级参数
    
    Reference: WMO Code 3700, Douglas Sea Scale
    
    Attributes:
        description: 海况描述
        Hs_min: 最小有效波高 [m]
        Hs_max: 最大有效波高 [m]
        Hs_typical: 典型有效波高 [m]
        wind_speed_min: 对应最小风速 [m/s]
        wind_speed_max: 对应最大风速 [m/s]
    """
    description: str
    Hs_min: float
    Hs_max: float
    Hs_typical: float
    wind_speed_min: float
    wind_speed_max: float
    
    @property
    def sigma_h(self) -> float:
        """RMS波高 (σh ≈ Hs/4)"""
        return self.Hs_typical / 4.0


# 道格拉斯海况等级定义
# Reference: WMO Code 3700
SEA_STATE_PARAMS = {
    0: SeaStateParams("Calm (glassy)", 0.0, 0.0, 0.0, 0.0, 0.3),
    1: SeaStateParams("Calm (rippled)", 0.0, 0.1, 0.05, 0.3, 1.5),
    2: SeaStateParams("Smooth (wavelets)", 0.1, 0.5, 0.3, 1.6, 3.3),
    3: SeaStateParams("Slight", 0.5, 1.25, 0.88, 3.4, 5.4),
    4: SeaStateParams("Moderate", 1.25, 2.5, 1.88, 5.5, 7.9),
    5: SeaStateParams("Rough", 2.5, 4.0, 3.25, 8.0, 10.7),
    6: SeaStateParams("Very rough", 4.0, 6.0, 5.0, 10.8, 13.8),
    7: SeaStateParams("High", 6.0, 9.0, 7.5, 13.9, 17.1),
    8: SeaStateParams("Very high", 9.0, 14.0, 11.5, 17.2, 20.7),
    9: SeaStateParams("Phenomenal", 14.0, 99.0, 14.0, 20.8, 99.0),
}


# =============================================================================
# 海水介电常数 (Seawater Dielectric Constant)
# =============================================================================

def seawater_permittivity(frequency_ghz: float, temperature_c: float = 20.0, 
                          salinity_ppt: float = 35.0) -> complex:
    """
    计算海水的复介电常数
    
    Reference:
        - Meissner & Wentz, IEEE TGRS, 2004
        - Klein & Swift, IEEE TAP, 1977
    
    Args:
        frequency_ghz: 频率 [GHz]
        temperature_c: 温度 [°C]
        salinity_ppt: 盐度 [ppt]
        
    Returns:
        复介电常数 ε = ε' - jε''
    """
    # 简化的Debye模型 (适用于微波频段)
    # Reference: Klein & Swift (1977)
    
    f = frequency_ghz * 1e9  # Hz
    T = temperature_c + 273.15  # K
    
    # 静态介电常数
    eps_s = 88.045 - 0.4147 * temperature_c + 6.295e-4 * temperature_c**2 + \
            1.075e-5 * temperature_c**3
    
    # 光学介电常数
    eps_inf = 4.9
    
    # 弛豫时间
    tau = 1.1109e-10 - 3.824e-12 * temperature_c + 6.938e-14 * temperature_c**2
    
    # 盐度修正
    sigma = 0.18252 * salinity_ppt  # 电导率 [S/m]
    
    # Debye公式
    omega = 2 * np.pi * f
    eps_prime = eps_inf + (eps_s - eps_inf) / (1 + (omega * tau)**2)
    eps_double_prime = (eps_s - eps_inf) * omega * tau / (1 + (omega * tau)**2) + \
                       sigma / (omega * 8.854e-12)
    
    return complex(eps_prime, -eps_double_prime)


# L波段典型海水介电常数
# Reference: Karasawa & Shiokawa, IEEE TAP, 1984
SEAWATER_PERMITTIVITY_L_BAND = complex(70, -60)  # 1.5 GHz, 20°C


# =============================================================================
# 链路预算参数 (Link Budget Parameters)
# =============================================================================

@dataclass 
class LinkBudgetParams:
    """
    链路预算相关参数
    
    Attributes:
        noise_figure: 接收机噪声系数 [dB]
        implementation_loss: 实现损耗 [dB]
        pointing_loss_margin: 指向损耗余量 [dB]
        fade_margin: 衰落余量 [dB]
    """
    noise_figure: float = 2.0
    implementation_loss: float = 2.0
    pointing_loss_margin: float = 1.0
    fade_margin: float = 3.0


# 系统温度参数
# Reference: Various satellite communication standards
SYSTEM_NOISE_TEMPS = {
    "clear_sky": 290.0,      # K, 晴空条件
    "light_rain": 300.0,     # K, 小雨
    "moderate_rain": 320.0,  # K, 中雨
    "heavy_rain": 350.0,     # K, 大雨
}
