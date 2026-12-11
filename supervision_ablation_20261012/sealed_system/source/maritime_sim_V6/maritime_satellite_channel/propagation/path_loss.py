"""
海上卫星通信信道仿真模型 - 路径损耗模型
Maritime Satellite Communication Channel Simulation Model - Path Loss Models

本模块实现了卫星通信的路径损耗计算，包括:
- 自由空间路径损耗 (FSPL)
- 阴影衰落
- 杂波损耗
- NTN总路径损耗模型

参考文献:
---------
[1] 3GPP TR 38.811 V15.4.0 (2020-09), Section 6.6 "Propagation channel model"
[2] 3GPP TR 38.821 V16.0.0 (2021-03), Section 6.5 "Channel model"
[3] ITU-R P.619-5 (2021), "Propagation data for interference evaluations"
[4] Friis, H.T. (1946), "A Note on a Simple Transmission Formula"

作者: Maritime Satellite Channel Simulator
版本: 1.0.0
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass

from ..constants import (
    PhysicalConstants,
    SHADOW_FADING_PARAMS,
    ShadowFadingParams
)


# =============================================================================
# 自由空间路径损耗 (Free Space Path Loss)
# =============================================================================

def calculate_fspl(
    distance_km: float,
    frequency_hz: float
) -> float:
    """
    计算自由空间路径损耗 (FSPL)
    
    Friis传输公式的对数形式。
    
    Reference:
        - 3GPP TR 38.811 V15.4.0, Section 6.6.2, Equation (6.6.2-1)
        - Friis, H.T. (1946), "A Note on a Simple Transmission Formula",
          Proc. IRE, vol. 34, pp. 254-256
    
    公式:
        FSPL(dB) = 20·log10(4π·d·f/c)
                 = 32.45 + 20·log10(f_MHz) + 20·log10(d_km)
    
    物理原理:
        自由空间中电磁波功率密度与距离平方成反比,
        接收天线有效面积与波长平方成正比。
    
    Args:
        distance_km: 传播距离 [km]
        frequency_hz: 载波频率 [Hz]
        
    Returns:
        自由空间路径损耗 [dB]
        
    Raises:
        ValueError: 距离或频率为非正数时
    """
    if distance_km <= 0 or frequency_hz <= 0:
        raise ValueError("Distance and frequency must be positive")
    
    # 使用标准公式
    # FSPL = 20*log10(4*pi*d*f/c)
    wavelength = PhysicalConstants.C / frequency_hz
    fspl_linear = (4 * np.pi * distance_km * 1000 / wavelength) ** 2
    fspl_db = 10 * np.log10(fspl_linear)
    
    return fspl_db


def calculate_fspl_simplified(
    distance_km: float,
    frequency_mhz: float
) -> float:
    """
    简化的FSPL计算公式
    
    Reference: 3GPP TR 38.811 Section 6.6.2
    
    公式: FSPL(dB) = 32.45 + 20·log10(f_MHz) + 20·log10(d_km)
    
    Args:
        distance_km: 传播距离 [km]
        frequency_mhz: 载波频率 [MHz]
        
    Returns:
        FSPL [dB]
    """
    return 32.45 + 20 * np.log10(frequency_mhz) + 20 * np.log10(distance_km)


# =============================================================================
# 阴影衰落 (Shadow Fading)
# =============================================================================

def calculate_shadow_fading(
    elevation_deg: float,
    scenario: str = "maritime_los",
    seed: Optional[int] = None
) -> float:
    """
    生成阴影衰落样本
    
    阴影衰落服从对数正态分布,标准差随仰角变化。
    
    Reference:
        - 3GPP TR 38.811 V15.4.0, Section 6.6.2, Table 6.6.2-1
        - 3GPP TR 38.901 V16.1.0, Section 7.4 "Large scale parameters"
    
    模型说明:
        SF(dB) ~ N(0, σ²)
        σ随仰角增加而减小(高仰角时阴影效应减弱)
        海洋环境由于开阔,σ值较小
    
    Args:
        elevation_deg: 仰角 [度]
        scenario: 场景类型 (如 "maritime_los", "urban_nlos" 等)
        seed: 随机数种子 (用于可重复性)
        
    Returns:
        阴影衰落值 [dB] (正值表示衰落,负值表示增强)
    """
    if seed is not None:
        np.random.seed(seed)
    
    # 获取场景参数
    if scenario in SHADOW_FADING_PARAMS:
        params = SHADOW_FADING_PARAMS[scenario]
    else:
        # 默认使用海洋LOS参数
        params = SHADOW_FADING_PARAMS["maritime_los"]
    
    # 根据仰角计算标准差
    sigma = params.get_sigma(elevation_deg)
    
    # 生成对数正态分布样本 (零均值)
    shadow_fading = np.random.normal(0, sigma)
    
    return shadow_fading


def get_shadow_fading_std(
    elevation_deg: float,
    scenario: str = "maritime_los"
) -> float:
    """
    获取阴影衰落标准差
    
    Reference: 3GPP TR 38.811 Table 6.6.2-1
    
    Args:
        elevation_deg: 仰角 [度]
        scenario: 场景类型
        
    Returns:
        标准差 [dB]
    """
    if scenario in SHADOW_FADING_PARAMS:
        params = SHADOW_FADING_PARAMS[scenario]
    else:
        params = SHADOW_FADING_PARAMS["maritime_los"]
    
    return params.get_sigma(elevation_deg)


# =============================================================================
# 杂波损耗 (Clutter Loss)
# =============================================================================

def calculate_clutter_loss(
    elevation_deg: float,
    frequency_ghz: float,
    scenario: str = "maritime"
) -> float:
    """
    计算杂波损耗
    
    杂波损耗模拟建筑物、植被等对信号的阻挡和散射效应。
    在海洋环境中,杂波损耗通常可忽略。
    
    Reference:
        - 3GPP TR 38.811 V15.4.0, Section 6.6.3
        - ITU-R P.2108-0 (2017), "Prediction of clutter loss"
    
    公式 (统计模型):
        CL = -5·log10(10^(-L_ces/10) + 10^(-L_twl/10))
        其中 L_ces: 天空遮蔽损耗, L_twl: 穿透损耗
    
    Args:
        elevation_deg: 仰角 [度]
        frequency_ghz: 频率 [GHz]
        scenario: 场景类型
        
    Returns:
        杂波损耗 [dB]
    """
    if scenario == "maritime":
        # 海洋环境: 开阔,无杂波
        return 0.0
    
    # 基本杂波损耗模型 (城市/郊区环境)
    # Reference: 3GPP TR 38.811 Section 6.6.3
    
    # 仰角因子
    el_factor = np.maximum(0, 1 - elevation_deg / 90)
    
    # 频率因子 (高频衰减更大)
    freq_factor = np.log10(frequency_ghz / 2 + 1)
    
    # 场景系数
    scenario_coeff = {
        "dense_urban": 15.0,
        "urban": 10.0,
        "suburban": 5.0,
        "rural": 2.0,
        "maritime": 0.0
    }
    
    coeff = scenario_coeff.get(scenario, 0.0)
    clutter_loss = coeff * el_factor * freq_factor
    
    return clutter_loss


# =============================================================================
# NTN总路径损耗模型 (NTN Total Path Loss Model)
# =============================================================================

@dataclass
class PathLossComponents:
    """
    路径损耗组成分量
    
    Attributes:
        fspl: 自由空间路径损耗 [dB]
        shadow_fading: 阴影衰落 [dB]
        clutter_loss: 杂波损耗 [dB]
        atmospheric_loss: 大气衰减 [dB]
        scintillation_loss: 闪烁损耗 [dB]
        total: 总路径损耗 [dB]
    """
    fspl: float
    shadow_fading: float
    clutter_loss: float
    atmospheric_loss: float
    scintillation_loss: float
    total: float


def calculate_ntn_path_loss(
    distance_km: float,
    frequency_hz: float,
    elevation_deg: float,
    scenario: str = "maritime_los",
    atmospheric_loss: float = 0.0,
    scintillation_loss: float = 0.0,
    include_shadow_fading: bool = True,
    seed: Optional[int] = None
) -> PathLossComponents:
    """
    计算NTN总路径损耗
    
    Reference:
        - 3GPP TR 38.811 V15.4.0, Section 6.6 "Propagation channel model"
        - 3GPP TR 38.821 V16.0.0, Section 6.5.1
    
    总路径损耗模型:
        PL_total = FSPL + SF + CL + AL + SL
    
    其中:
        - FSPL: 自由空间路径损耗 (Free Space Path Loss)
        - SF: 阴影衰落 (Shadow Fading) - 随机分量
        - CL: 杂波损耗 (Clutter Loss)
        - AL: 大气吸收损耗 (Atmospheric Loss)
        - SL: 闪烁损耗 (Scintillation Loss)
    
    模型假设:
        - 单次反射/散射忽略
        - 对流层/电离层效应通过AL和SL考虑
        - 海洋LOS场景下CL为0
    
    Args:
        distance_km: 传播距离 [km]
        frequency_hz: 载波频率 [Hz]
        elevation_deg: 仰角 [度]
        scenario: 场景类型 ("maritime_los", "urban_los", etc.)
        atmospheric_loss: 大气损耗 [dB] (由atmospheric模块计算)
        scintillation_loss: 闪烁损耗 [dB] (由ionospheric模块计算)
        include_shadow_fading: 是否包含阴影衰落
        seed: 随机数种子
        
    Returns:
        PathLossComponents 包含各分量的路径损耗
    """
    # 1. 自由空间路径损耗
    fspl = calculate_fspl(distance_km, frequency_hz)
    
    # 2. 阴影衰落
    if include_shadow_fading:
        sf = calculate_shadow_fading(elevation_deg, scenario, seed)
    else:
        sf = 0.0
    
    # 3. 杂波损耗
    frequency_ghz = frequency_hz / 1e9
    cl = calculate_clutter_loss(elevation_deg, frequency_ghz, 
                                scenario.split('_')[0])  # 提取场景名称
    
    # 4. 总路径损耗
    total = fspl + sf + cl + atmospheric_loss + scintillation_loss
    
    return PathLossComponents(
        fspl=fspl,
        shadow_fading=sf,
        clutter_loss=cl,
        atmospheric_loss=atmospheric_loss,
        scintillation_loss=scintillation_loss,
        total=total
    )


# =============================================================================
# 链路预算辅助函数 (Link Budget Helpers)
# =============================================================================

def calculate_received_power(
    tx_power_dbw: float,
    tx_gain_dbi: float,
    rx_gain_dbi: float,
    path_loss_db: float,
    additional_loss_db: float = 0.0
) -> float:
    """
    计算接收功率
    
    Reference: Friis transmission equation (dB form)
    
    公式: Pr = Pt + Gt + Gr - PL - L_additional
    
    Args:
        tx_power_dbw: 发射功率 [dBW]
        tx_gain_dbi: 发射天线增益 [dBi]
        rx_gain_dbi: 接收天线增益 [dBi]
        path_loss_db: 路径损耗 [dB]
        additional_loss_db: 额外损耗 [dB]
        
    Returns:
        接收功率 [dBW]
    """
    return tx_power_dbw + tx_gain_dbi + rx_gain_dbi - path_loss_db - additional_loss_db


def calculate_cnr(
    received_power_dbw: float,
    noise_bandwidth_hz: float,
    noise_temperature_k: float = 290.0
) -> float:
    """
    计算载噪比 (C/N)
    
    Reference: Basic communication theory
    
    公式: C/N = Pr - kTB
    
    Args:
        received_power_dbw: 接收功率 [dBW]
        noise_bandwidth_hz: 噪声带宽 [Hz]
        noise_temperature_k: 等效噪声温度 [K]
        
    Returns:
        载噪比 [dB]
    """
    # 噪声功率 N = kTB
    noise_power_dbw = (10 * np.log10(PhysicalConstants.K_BOLTZMANN) + 
                       10 * np.log10(noise_temperature_k) + 
                       10 * np.log10(noise_bandwidth_hz))
    
    return received_power_dbw - noise_power_dbw


def calculate_eirp(
    tx_power_dbw: float,
    tx_gain_dbi: float
) -> float:
    """
    计算等效全向辐射功率 (EIRP)
    
    Reference: Standard definition
    
    公式: EIRP = Pt + Gt
    
    Args:
        tx_power_dbw: 发射功率 [dBW]
        tx_gain_dbi: 天线增益 [dBi]
        
    Returns:
        EIRP [dBW]
    """
    return tx_power_dbw + tx_gain_dbi


def calculate_g_over_t(
    rx_gain_dbi: float,
    noise_temperature_k: float
) -> float:
    """
    计算接收品质因数 (G/T)
    
    Reference: Standard definition
    
    公式: G/T = Gr - 10·log10(T)
    
    Args:
        rx_gain_dbi: 接收天线增益 [dBi]
        noise_temperature_k: 系统噪声温度 [K]
        
    Returns:
        G/T [dB/K]
    """
    return rx_gain_dbi - 10 * np.log10(noise_temperature_k)
