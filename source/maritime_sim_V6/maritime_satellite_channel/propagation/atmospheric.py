"""
海上卫星通信信道仿真模型 - 大气衰减模型
Maritime Satellite Communication Channel Simulation Model - Atmospheric Attenuation Models

本模块实现了完整的大气衰减计算，包括:
- 雨衰减 (Rain Attenuation) - ITU-R P.618, P.838
- 大气气体衰减 (Gaseous Attenuation) - ITU-R P.676
- 云雾衰减 (Cloud/Fog Attenuation) - ITU-R P.840

参考文献:
---------
[1] ITU-R P.618-14 (2023): Propagation data and prediction methods required for 
    the design of Earth-space telecommunication systems
[2] ITU-R P.838-3 (2005): Specific attenuation model for rain for use in 
    prediction methods
[3] ITU-R P.676-13 (2022): Attenuation by atmospheric gases and related effects
[4] ITU-R P.840-8 (2019): Attenuation due to clouds and fog
[5] ITU-R P.837-7 (2017): Characteristics of precipitation for propagation modelling

作者: Maritime Satellite Channel Simulator
版本: 1.0.0
"""

import numpy as np
from typing import Tuple, Optional, Dict
from dataclasses import dataclass

from ..constants import (
    PhysicalConstants, 
    RAIN_COEFFICIENTS, 
    GAS_ATTENUATION,
    RainCoefficients,
    GasAttenuation
)


# =============================================================================
# 雨衰减模型 (Rain Attenuation Model)
# =============================================================================

def get_rain_coefficients(frequency_ghz: float) -> RainCoefficients:
    """
    获取雨衰系数k和α
    
    根据ITU-R P.838-3中的回归公式计算,或从预定义表格插值。
    
    Reference:
        ITU-R P.838-3 (2005), Section 1 "Specific attenuation model"
        Table 1: Coefficients for kH and kV
        Table 2: Coefficients for αH and αV
    
    系数使用频率范围: 1-1000 GHz
    
    Args:
        frequency_ghz: 频率 [GHz]
        
    Returns:
        RainCoefficients 包含kH, kV, αH, αV
    """
    # 检查预定义表格
    if frequency_ghz in RAIN_COEFFICIENTS:
        return RAIN_COEFFICIENTS[frequency_ghz]
    
    # 使用ITU-R P.838-3回归公式
    # Reference: ITU-R P.838-3 Equations (2a)-(2d)
    
    f = frequency_ghz
    log_f = np.log10(f)
    
    # 水平极化 k 系数
    # k_H = 10^(sum(a_j * exp(-((log10(f) - b_j)/c_j)^2)) + m_k*log10(f) + c_k)
    # 简化公式 (近似)
    if f < 2.9:
        kH = 4.21e-5 * f**2.42
    elif f < 54:
        kH = 4.09e-2 * f**0.699
    else:
        kH = 0.319 * f**0.025
    
    if f < 2.9:
        kV = 3.37e-5 * f**2.32
    elif f < 54:
        kV = 3.47e-2 * f**0.720
    else:
        kV = 0.304 * f**0.031
    
    # α系数
    if f < 8.5:
        alphaH = 1.41 * f**0.0779
    elif f < 25:
        alphaH = 1.0 + 0.00176 * f
    else:
        alphaH = 0.98 - 0.001 * (f - 25)
    
    if f < 8.5:
        alphaV = 1.34 * f**0.0817
    elif f < 25:
        alphaV = 0.93 + 0.00224 * f
    else:
        alphaV = 0.95 - 0.00085 * (f - 25)
    
    return RainCoefficients(kH, kV, alphaH, alphaV)


def calculate_rain_specific_attenuation(
    rain_rate: float,
    frequency_ghz: float,
    elevation_deg: float,
    polarization_tilt_deg: float = 45.0
) -> float:
    """
    计算雨的比衰减 (γ_R)
    
    Reference:
        ITU-R P.838-3 (2005), Section 1
        
    公式:
        γ_R = k * R^α [dB/km]
        
        对于任意极化:
        k = [k_H + k_V + (k_H - k_V)cos²θ cos2τ] / 2
        α = [k_H*α_H + k_V*α_V + (k_H*α_H - k_V*α_V)cos²θ cos2τ] / (2k)
        
        其中 θ = 仰角, τ = 极化倾角
    
    Args:
        rain_rate: 雨强 [mm/h]
        frequency_ghz: 频率 [GHz]
        elevation_deg: 仰角 [度]
        polarization_tilt_deg: 极化倾角 [度] (圆极化=45°)
        
    Returns:
        比衰减 γ_R [dB/km]
    """
    if rain_rate <= 0:
        return 0.0
    
    # 获取系数
    coeff = get_rain_coefficients(frequency_ghz)
    
    # 角度转弧度
    theta = np.radians(elevation_deg)
    tau = np.radians(polarization_tilt_deg)
    
    # 有效k和α (任意极化)
    # Reference: ITU-R P.838-3 Equations (4)-(5)
    cos2_theta = np.cos(theta) ** 2
    cos_2tau = np.cos(2 * tau)
    
    k = (coeff.kH + coeff.kV + (coeff.kH - coeff.kV) * cos2_theta * cos_2tau) / 2
    
    alpha_num = (coeff.kH * coeff.alphaH + coeff.kV * coeff.alphaV + 
                 (coeff.kH * coeff.alphaH - coeff.kV * coeff.alphaV) * cos2_theta * cos_2tau)
    alpha = alpha_num / (2 * k) if k > 0 else 1.0
    
    # 比衰减
    gamma_R = k * (rain_rate ** alpha)
    
    return gamma_R


def calculate_rain_attenuation_p618(
    rain_rate_001: float,
    frequency_ghz: float,
    elevation_deg: float,
    station_height_km: float = 0.0,
    rain_height_km: Optional[float] = None,
    latitude: float = 0.0,
    polarization_tilt_deg: float = 45.0
) -> float:
    """
    使用ITU-R P.618方法计算雨衰减
    
    Reference:
        ITU-R P.618-14 (2023), Section 2.2.1.1
        "Rain attenuation prediction on a slant path"
    
    该方法预测0.01%时间超出的雨衰减A_0.01。
    
    计算步骤:
        1. 确定雨高 h_R
        2. 计算斜路径长度 L_s
        3. 计算水平投影长度 L_G
        4. 计算比衰减 γ_R
        5. 计算有效路径长度因子 r
        6. 计算雨衰减 A = γ_R * L_s * r
    
    Args:
        rain_rate_001: 0.01%时间超出的雨强 R_0.01 [mm/h]
        frequency_ghz: 频率 [GHz]
        elevation_deg: 仰角 [度]
        station_height_km: 地面站高度 [km]
        rain_height_km: 雨高 [km] (None时自动计算)
        latitude: 纬度 [度] (用于计算雨高)
        polarization_tilt_deg: 极化倾角 [度]
        
    Returns:
        雨衰减 A_0.01 [dB]
    """
    if rain_rate_001 <= 0 or elevation_deg < 0:
        return 0.0
    
    # Step 1: 确定等效雨高 h_R
    # Reference: ITU-R P.839-4 (2013)
    if rain_height_km is None:
        # 0°C等温层高度 + 0.36 km
        if latitude >= 0:
            h_0 = 5 - 0.075 * (latitude - 23) if latitude > 23 else 5.0
        else:
            h_0 = 5 + 0.1 * (latitude + 21) if latitude < -21 else 5.0
        rain_height_km = h_0 + 0.36
    
    h_R = rain_height_km
    h_s = station_height_km
    
    if h_R <= h_s:
        return 0.0
    
    el_rad = np.radians(elevation_deg)
    
    # Step 2: 计算斜路径长度 L_s [km]
    # Reference: ITU-R P.618-14 Equation (1)
    if elevation_deg >= 5:
        L_s = (h_R - h_s) / np.sin(el_rad)
    else:
        # 低仰角修正
        R_E = PhysicalConstants.R_EARTH / 1000  # km
        L_s = 2 * (h_R - h_s) / (
            np.sqrt(np.sin(el_rad)**2 + 2*(h_R - h_s)/R_E) + np.sin(el_rad)
        )
    
    # Step 3: 水平投影 L_G [km]
    L_G = L_s * np.cos(el_rad)
    
    # Step 4: 计算比衰减 γ_R
    gamma_R = calculate_rain_specific_attenuation(
        rain_rate_001, frequency_ghz, elevation_deg, polarization_tilt_deg
    )
    
    # Step 5: 有效路径长度缩减因子 r
    # Reference: ITU-R P.618-14 Equation (4)
    if L_G > 0 and gamma_R > 0:
        r = 1 / (1 + 0.78 * np.sqrt(L_G * gamma_R / frequency_ghz) - 
                 0.38 * (1 - np.exp(-2 * L_G)))
    else:
        r = 1.0
    
    # Step 6: 雨衰减
    A_001 = gamma_R * L_s * r
    
    return A_001


def scale_rain_attenuation(
    A_001: float,
    percentage: float,
    latitude: float = 0.0,
    elevation_deg: float = 30.0
) -> float:
    """
    将0.01%时间超出的雨衰减缩放到其他概率
    
    Reference:
        ITU-R P.618-14 (2023), Section 2.2.1.1, Equation (10)
    
    公式:
        A_p = A_0.01 * (p/0.01)^(-(0.655 + 0.033*ln(p) - 0.045*ln(A_0.01) - β*(1-p)*sin(El)))
    
    Args:
        A_001: 0.01%时间超出的雨衰减 [dB]
        percentage: 目标时间百分比 (如 0.1, 1.0, 99.0)
        latitude: 纬度 [度]
        elevation_deg: 仰角 [度]
        
    Returns:
        目标百分比时间超出的雨衰减 [dB]
    """
    if A_001 <= 0 or percentage <= 0:
        return 0.0
    
    p = percentage
    
    # β系数
    if abs(latitude) >= 36:
        beta = 0.005 if p >= 1 else 0.005 + (0.035 - 0.005) * (1 - p)
    else:
        beta = 0.005 if p >= 1 else 0.005 + (0.015 - 0.005) * (1 - p)
    
    # 缩放指数
    exponent = -(0.655 + 0.033 * np.log(p) - 0.045 * np.log(A_001) - 
                 beta * (1 - p) * np.sin(np.radians(elevation_deg)))
    
    A_p = A_001 * (p / 0.01) ** exponent
    
    return A_p


# =============================================================================
# 大气气体衰减模型 (Gaseous Attenuation Model)
# =============================================================================

def get_gaseous_attenuation(frequency_ghz: float) -> GasAttenuation:
    """
    获取大气气体衰减系数
    
    Reference:
        ITU-R P.676-13 (2022), Annex 2
    
    Args:
        frequency_ghz: 频率 [GHz]
        
    Returns:
        GasAttenuation 包含氧气和水汽衰减
    """
    # 检查预定义表格
    if frequency_ghz in GAS_ATTENUATION:
        return GAS_ATTENUATION[frequency_ghz]
    
    # 线性插值
    freqs = sorted(GAS_ATTENUATION.keys())
    
    if frequency_ghz <= freqs[0]:
        return GAS_ATTENUATION[freqs[0]]
    if frequency_ghz >= freqs[-1]:
        return GAS_ATTENUATION[freqs[-1]]
    
    # 找到相邻频点
    for i in range(len(freqs) - 1):
        if freqs[i] <= frequency_ghz <= freqs[i + 1]:
            f1, f2 = freqs[i], freqs[i + 1]
            g1, g2 = GAS_ATTENUATION[f1], GAS_ATTENUATION[f2]
            
            # 插值比例
            t = (frequency_ghz - f1) / (f2 - f1)
            
            gamma_o = g1.gamma_o + t * (g2.gamma_o - g1.gamma_o)
            gamma_w = g1.gamma_w + t * (g2.gamma_w - g1.gamma_w)
            
            return GasAttenuation(gamma_o, gamma_w)
    
    return GasAttenuation(0.01, 0.01)


def calculate_gaseous_attenuation_p676(
    frequency_ghz: float,
    elevation_deg: float,
    pressure_hpa: float = 1013.25,
    temperature_k: float = 288.15,
    water_vapor_density: float = 7.5
) -> Tuple[float, float, float]:
    """
    使用ITU-R P.676计算大气气体衰减
    
    Reference:
        ITU-R P.676-13 (2022), Annex 1 "Line-by-line calculation"
        and Annex 2 "Approximate estimation"
    
    模型说明:
        - 氧气衰减主要在60 GHz附近有吸收峰
        - 水汽衰减在22 GHz和183 GHz有吸收峰
        - 衰减与斜路径长度成正比
    
    天顶衰减公式 (简化):
        A_gas = (γ_o + γ_w) * h_eq
        其中 h_eq 为等效高度
    
    Args:
        frequency_ghz: 频率 [GHz]
        elevation_deg: 仰角 [度]
        pressure_hpa: 气压 [hPa]
        temperature_k: 温度 [K]
        water_vapor_density: 水汽密度 [g/m³]
        
    Returns:
        (氧气衰减, 水汽衰减, 总衰减) [dB]
    """
    if elevation_deg <= 0:
        # 地平线以下
        return (0.0, 0.0, 0.0)
    
    # 获取比衰减系数
    gas = get_gaseous_attenuation(frequency_ghz)
    
    # 修正气压和温度的影响
    # Reference: ITU-R P.676-13 Section 2
    P_ratio = pressure_hpa / 1013.25
    T_ratio = 288.15 / temperature_k
    rho_ratio = water_vapor_density / 7.5
    
    gamma_o_corrected = gas.gamma_o * P_ratio * (T_ratio ** 0.8)
    gamma_w_corrected = gas.gamma_w * rho_ratio * (T_ratio ** 1.5)
    
    # 等效高度 [km]
    # Reference: ITU-R P.676-13 Annex 2
    h_o = 6.1  # 氧气等效高度 [km]
    h_w = 1.6  # 水汽等效高度 [km] (典型值)
    
    # 天顶衰减
    A_o_zenith = gamma_o_corrected * h_o
    A_w_zenith = gamma_w_corrected * h_w
    
    # 斜路径衰减
    el_rad = np.radians(elevation_deg)
    
    if elevation_deg >= 10:
        # 简单余割修正
        slant_factor = 1 / np.sin(el_rad)
    else:
        # 低仰角使用更精确的公式
        # Reference: ITU-R P.676-13 Equation (17)
        R_E = PhysicalConstants.R_EARTH / 1000  # km
        h_avg = (h_o + h_w) / 2
        slant_factor = -0.0219 + 1.054 / np.sqrt(
            np.sin(el_rad)**2 + 0.0014 * (2 * h_avg / R_E)
        )
    
    A_o = A_o_zenith * slant_factor
    A_w = A_w_zenith * slant_factor
    A_total = A_o + A_w
    
    return (A_o, A_w, A_total)


# =============================================================================
# 云雾衰减模型 (Cloud and Fog Attenuation)
# =============================================================================

def calculate_cloud_attenuation_p840(
    frequency_ghz: float,
    elevation_deg: float,
    cloud_water_content: float = 0.3,  # kg/m³
    temperature_c: float = 10.0
) -> float:
    """
    使用ITU-R P.840计算云雾衰减
    
    Reference:
        ITU-R P.840-8 (2019), Section 2 "Specific attenuation model"
    
    公式:
        A_c = L * K_l
        
        K_l = 0.819*f / (ε'' * (1 + (ε'/ε'')²))
        
    其中 f = 频率 [GHz], ε' 和 ε'' 为复介电常数的实部和虚部
    
    Args:
        frequency_ghz: 频率 [GHz]
        elevation_deg: 仰角 [度]
        cloud_water_content: 液态水含量 [g/m³]
        temperature_c: 云层温度 [°C]
        
    Returns:
        云衰减 [dB]
    """
    if elevation_deg <= 0 or cloud_water_content <= 0:
        return 0.0
    
    f = frequency_ghz
    T = temperature_c
    
    # 云的复介电常数 (Debye模型)
    # Reference: ITU-R P.840-8 Section 2.1
    theta = 300 / (T + 273.15)
    
    eps0 = 77.66 + 103.3 * (theta - 1)
    eps1 = 0.0671 * eps0
    eps2 = 3.52
    
    # 主弛豫频率
    fp = 20.20 - 146 * (theta - 1) + 316 * (theta - 1)**2
    fs = 39.8 * fp
    
    # 复介电常数
    eps_prime = (eps0 - eps1) / (1 + (f/fp)**2) + \
                (eps1 - eps2) / (1 + (f/fs)**2) + eps2
    eps_double_prime = f * (eps0 - eps1) / (fp * (1 + (f/fp)**2)) + \
                       f * (eps1 - eps2) / (fs * (1 + (f/fs)**2))
    
    # 比衰减系数
    K_l = 0.819 * f / (eps_double_prime * (1 + (eps_prime/eps_double_prime)**2))
    
    # 假设云层厚度 (典型值)
    # Reference: ITU-R P.840-8 Table 1
    cloud_layer_height_km = 1.0  # km
    
    # 斜路径长度
    L = cloud_layer_height_km / np.sin(np.radians(elevation_deg))
    
    # 云衰减
    A_cloud = K_l * L * (cloud_water_content / 1000)  # 转换单位
    
    return A_cloud


# =============================================================================
# 总大气衰减 (Total Atmospheric Attenuation)
# =============================================================================

@dataclass
class AtmosphericAttenuation:
    """
    大气衰减组成分量
    
    Attributes:
        rain: 雨衰减 [dB]
        oxygen: 氧气衰减 [dB]
        water_vapor: 水汽衰减 [dB]
        cloud: 云雾衰减 [dB]
        total: 总大气衰减 [dB]
    """
    rain: float
    oxygen: float
    water_vapor: float
    cloud: float
    total: float


def calculate_total_atmospheric_attenuation(
    frequency_ghz: float,
    elevation_deg: float,
    rain_rate_mmph: float = 0.0,
    latitude: float = 0.0,
    availability_percentage: float = 99.0,
    cloud_present: bool = False,
    temperature_c: float = 15.0,
    pressure_hpa: float = 1013.25
) -> AtmosphericAttenuation:
    """
    计算总大气衰减
    
    综合ITU-R P.618, P.676, P.840等模型。
    
    Reference:
        - ITU-R P.618-14 Section 2.2 for combining attenuations
    
    总衰减公式 (统计):
        A_T = A_G + sqrt(A_R² + A_C²)
        
    其中 A_G = 气体衰减 (确定性)
         A_R = 雨衰减 (随机)
         A_C = 云衰减 (随机)
    
    Args:
        frequency_ghz: 频率 [GHz]
        elevation_deg: 仰角 [度]
        rain_rate_mmph: 雨强 [mm/h]
        latitude: 纬度 [度]
        availability_percentage: 可用性百分比
        cloud_present: 是否有云
        temperature_c: 温度 [°C]
        pressure_hpa: 气压 [hPa]
        
    Returns:
        AtmosphericAttenuation 大气衰减分量
    """
    # 气体衰减 (总是存在)
    temperature_k = temperature_c + 273.15
    A_o, A_w, A_gas = calculate_gaseous_attenuation_p676(
        frequency_ghz, elevation_deg, pressure_hpa, temperature_k
    )
    
    # 雨衰减
    if rain_rate_mmph > 0:
        A_rain_001 = calculate_rain_attenuation_p618(
            rain_rate_mmph, frequency_ghz, elevation_deg,
            station_height_km=0.0, latitude=latitude
        )
        # 缩放到目标可用性
        outage_percentage = 100 - availability_percentage
        if outage_percentage > 0:
            A_rain = scale_rain_attenuation(A_rain_001, outage_percentage, 
                                           latitude, elevation_deg)
        else:
            A_rain = 0.0
    else:
        A_rain = 0.0
    
    # 云衰减
    if cloud_present:
        A_cloud = calculate_cloud_attenuation_p840(
            frequency_ghz, elevation_deg, 
            cloud_water_content=0.3, temperature_c=temperature_c
        )
    else:
        A_cloud = 0.0
    
    # 总衰减 (考虑相关性)
    # Reference: ITU-R P.618-14 Section 2.2.3
    A_total = A_gas + np.sqrt(A_rain**2 + A_cloud**2)
    
    return AtmosphericAttenuation(
        rain=A_rain,
        oxygen=A_o,
        water_vapor=A_w,
        cloud=A_cloud,
        total=A_total
    )
