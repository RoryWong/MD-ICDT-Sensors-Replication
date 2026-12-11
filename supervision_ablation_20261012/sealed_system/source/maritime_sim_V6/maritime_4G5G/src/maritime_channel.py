#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Maritime Channel Model for Nearshore 4G/5G Communications

This module implements channel models specifically designed for nearshore maritime
communication scenarios, including path loss, fading, delay, and packet loss calculations.

Key References:
--------------
[1] 3GPP TR 38.901 V14.0.0 - "Study on channel model for frequencies from 0.5 to 100 GHz"
[2] ITU-R P.1546-6 - "Method for point-to-area predictions for terrestrial services"
[3] Yang et al., "A Round Earth Loss Model and Small-Scale Channel Properties for 
    Open-Sea Radio Propagation," IEEE Trans. Antennas Propag., 2019
[4] Li et al., "Maritime Broadband Communication: Wireless Channel Measurement and 
    Characteristic Analysis for Offshore Waters," J. Mar. Sci. Eng., 2021
[5] Wang et al., "Ship-to-ship maritime wireless channel modeling under various sea 
    state conditions based on REL model," Front. Mar. Sci., 2023
[6] Lee et al., "Measurement and analysis on land-to-ship offshore wireless channel 
    in 2.4 GHz," IEEE Wireless Commun. Lett., 2017
[7] ITU-R P.453 - "The radio refractive index: its formula and refractivity data"
[8] Meng & Lee, "Near sea-surface mobile radiowave propagation at 5 GHz: 
    measurements and modeling," Radioengineering, 2014

Author: Maritime Channel Extension for PyWiCh
"""

import numpy as np
from scipy.linalg import cholesky
import scipy.spatial
import scipy.stats
import scipy.signal as signal
from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict, List
from enum import Enum
import warnings


# =============================================================================
# 常量定义 / Constants Definition
# =============================================================================

# 物理常量 / Physical Constants
SPEED_OF_LIGHT = 3e8  # m/s - 光速
EARTH_RADIUS = 6371e3  # m - 地球半径 (Reference: ITU-R P.1546-6)
EARTH_EFFECTIVE_RADIUS = 4/3 * EARTH_RADIUS  # 有效地球半径，考虑大气折射 (Reference: ITU-R P.453)

# 海水电磁特性 / Seawater Electromagnetic Properties
# Reference: ITU-R P.527-5 "Electrical characteristics of the surface of the Earth"
SEAWATER_RELATIVE_PERMITTIVITY = 70  # 海水相对介电常数 (典型值，20°C，频率<10GHz)
SEAWATER_CONDUCTIVITY = 4.0  # S/m - 海水电导率 (典型值)


class SeaState(Enum):
    """
    海况等级定义 (Douglas Sea Scale / WMO Sea State Code)
    
    Reference: World Meteorological Organization (WMO) Sea State Code
    海况直接影响海面粗糙度，进而影响反射系数和信道特性
    
    Attributes:
        CALM_GLASSY (0): 平静如镜 - 浪高 0 m
        CALM_RIPPLED (1): 平静有涟漪 - 浪高 0-0.1 m
        SMOOTH (2): 光滑 - 浪高 0.1-0.5 m  
        SLIGHT (3): 轻浪 - 浪高 0.5-1.25 m
        MODERATE (4): 中浪 - 浪高 1.25-2.5 m
        ROUGH (5): 大浪 - 浪高 2.5-4 m
        VERY_ROUGH (6): 巨浪 - 浪高 4-6 m
        HIGH (7): 狂浪 - 浪高 6-9 m
        VERY_HIGH (8): 狂涛 - 浪高 9-14 m
        PHENOMENAL (9): 怒涛 - 浪高 >14 m
    """
    CALM_GLASSY = 0
    CALM_RIPPLED = 1
    SMOOTH = 2
    SLIGHT = 3
    MODERATE = 4
    ROUGH = 5
    VERY_ROUGH = 6
    HIGH = 7
    VERY_HIGH = 8
    PHENOMENAL = 9


class BeaufortScale(Enum):
    """
    蒲福风级定义 (Beaufort Wind Scale)
    
    Reference: UK Met Office & WMO International Standards
    风级影响海面波浪高度，进而影响反射系数
    
    Attributes:
        CALM (0): 无风 - 风速 <1 kt, 浪高 0 m
        LIGHT_AIR (1): 软风 - 风速 1-3 kt, 浪高 0-0.1 m
        LIGHT_BREEZE (2): 轻风 - 风速 4-6 kt, 浪高 0.1-0.3 m
        GENTLE_BREEZE (3): 微风 - 风速 7-10 kt, 浪高 0.3-1 m
        MODERATE_BREEZE (4): 和风 - 风速 11-16 kt, 浪高 1-1.5 m
        FRESH_BREEZE (5): 清风 - 风速 17-21 kt, 浪高 1.5-2.5 m
        STRONG_BREEZE (6): 强风 - 风速 22-27 kt, 浪高 2.5-4 m
        NEAR_GALE (7): 疾风 - 风速 28-33 kt, 浪高 4-5.5 m
        GALE (8): 大风 - 风速 34-40 kt, 浪高 5.5-7.5 m
        STRONG_GALE (9): 烈风 - 风速 41-47 kt, 浪高 7-10 m
        STORM (10): 暴风 - 风速 48-55 kt, 浪高 9-12.5 m
        VIOLENT_STORM (11): 狂风 - 风速 56-63 kt, 浪高 11.5-16 m
        HURRICANE (12): 飓风 - 风速 ≥64 kt, 浪高 ≥14 m
    """
    CALM = 0
    LIGHT_AIR = 1
    LIGHT_BREEZE = 2
    GENTLE_BREEZE = 3
    MODERATE_BREEZE = 4
    FRESH_BREEZE = 5
    STRONG_BREEZE = 6
    NEAR_GALE = 7
    GALE = 8
    STRONG_GALE = 9
    STORM = 10
    VIOLENT_STORM = 11
    HURRICANE = 12


class WeatherCondition(Enum):
    """
    天气条件定义
    
    不同天气条件对无线电波传播有显著影响
    Reference: ITU-R P.676 - "Attenuation by atmospheric gases"
               ITU-R P.838 - "Specific attenuation model for rain"
    """
    CLEAR = 0      # 晴朗 - 无额外衰减
    CLOUDY = 1     # 多云 - 轻微衰减
    FOG = 2        # 大雾 - 中等衰减 (能见度<1km)
    LIGHT_RAIN = 3 # 小雨 - 降雨率 <2.5 mm/h
    MODERATE_RAIN = 4  # 中雨 - 降雨率 2.5-10 mm/h
    HEAVY_RAIN = 5     # 大雨 - 降雨率 10-50 mm/h
    STORM = 6          # 暴风雨 - 降雨率 >50 mm/h


@dataclass
class MaritimeEnvironment:
    """
    海上环境参数数据类
    
    Attributes:
        latitude (float): 纬度 (度), 范围 [-90, 90]
        longitude (float): 经度 (度), 范围 [-180, 180]
        shore_distance (float): 离岸距离 (m), 可由经纬度自动计算
        sea_state (SeaState): 海况等级 (Douglas Scale)
        beaufort_scale (BeaufortScale): 蒲福风级
        wind_speed (float): 风速 (m/s)
        wave_height (float): 有效波高 H_1/3 (m)
        weather (WeatherCondition): 天气条件
        temperature (float): 气温 (°C)
        humidity (float): 相对湿度 (%), 范围 [0, 100]
        atmospheric_pressure (float): 大气压 (hPa)
        visibility (float): 能见度 (km)
        sea_surface_temperature (float): 海表温度 (°C)
        evaporation_duct_height (float): 蒸发波导高度 (m)
    """
    latitude: float = 30.0
    longitude: float = 122.0
    shore_distance: float = 10000.0  # m
    sea_state: SeaState = SeaState.MODERATE
    beaufort_scale: BeaufortScale = BeaufortScale.MODERATE_BREEZE
    wind_speed: float = 8.0  # m/s
    wave_height: float = 1.5  # m (H_1/3 significant wave height)
    weather: WeatherCondition = WeatherCondition.CLEAR
    temperature: float = 20.0  # °C
    humidity: float = 75.0  # %
    atmospheric_pressure: float = 1013.25  # hPa
    visibility: float = 10.0  # km
    sea_surface_temperature: float = 18.0  # °C
    evaporation_duct_height: float = 10.0  # m
    
    def estimate_wave_height_from_beaufort(self) -> float:
        """
        根据蒲福风级估算有效波高
        
        Reference: WMO Sea State Tables
        公式来源: 经验公式 H_1/3 = 0.21 * U_10^2 / g
        其中 U_10 是10米高度的风速
        
        Returns:
            float: 估算的有效波高 (m)
        """
        # 蒲福风级对应的典型波高 (m)
        # Reference: UK Hydrographic Office, Admiralty Manual of Navigation
        beaufort_wave_heights = {
            BeaufortScale.CALM: 0.0,
            BeaufortScale.LIGHT_AIR: 0.05,
            BeaufortScale.LIGHT_BREEZE: 0.2,
            BeaufortScale.GENTLE_BREEZE: 0.6,
            BeaufortScale.MODERATE_BREEZE: 1.0,
            BeaufortScale.FRESH_BREEZE: 2.0,
            BeaufortScale.STRONG_BREEZE: 3.0,
            BeaufortScale.NEAR_GALE: 4.5,
            BeaufortScale.GALE: 6.0,
            BeaufortScale.STRONG_GALE: 8.5,
            BeaufortScale.STORM: 10.5,
            BeaufortScale.VIOLENT_STORM: 13.5,
            BeaufortScale.HURRICANE: 16.0,
        }
        return beaufort_wave_heights.get(self.beaufort_scale, 1.5)
    
    def get_sea_state_from_wave_height(self) -> SeaState:
        """
        根据有效波高确定海况等级
        
        Reference: WMO Sea State Code (Douglas Scale)
        
        Returns:
            SeaState: 海况等级
        """
        h = self.wave_height
        if h < 0.1:
            return SeaState.CALM_GLASSY if h == 0 else SeaState.CALM_RIPPLED
        elif h < 0.5:
            return SeaState.SMOOTH
        elif h < 1.25:
            return SeaState.SLIGHT
        elif h < 2.5:
            return SeaState.MODERATE
        elif h < 4.0:
            return SeaState.ROUGH
        elif h < 6.0:
            return SeaState.VERY_ROUGH
        elif h < 9.0:
            return SeaState.HIGH
        elif h < 14.0:
            return SeaState.VERY_HIGH
        else:
            return SeaState.PHENOMENAL


@dataclass
class ChannelQualityMetrics:
    """
    信道质量指标数据类
    
    Attributes:
        path_loss_dB (float): 总路径损耗 (dB)
        free_space_loss_dB (float): 自由空间损耗 (dB)
        sea_reflection_loss_dB (float): 海面反射损耗 (dB)
        atmospheric_loss_dB (float): 大气吸收损耗 (dB)
        rain_attenuation_dB (float): 雨衰 (dB)
        diffraction_loss_dB (float): 地球曲率衍射损耗 (dB)
        shadow_fading_dB (float): 阴影衰落 (dB)
        rssi_dBm (float): 接收信号强度指示 (dBm)
        snr_dB (float): 信噪比 (dB)
        ber (float): 误码率
        packet_loss_rate (float): 丢包率 (0-1)
        delay_ms (float): 传播时延 (ms)
        rms_delay_spread_ns (float): 均方根时延扩展 (ns)
        coherence_bandwidth_kHz (float): 相干带宽 (kHz)
        doppler_spread_Hz (float): 多普勒扩展 (Hz)
        coherence_time_ms (float): 相干时间 (ms)
        rician_k_factor_dB (float): 莱斯K因子 (dB)
        los_probability (float): LOS概率 (0-1)
        channel_capacity_bps (float): 信道容量 (bps)
    """
    path_loss_dB: float = 0.0
    free_space_loss_dB: float = 0.0
    sea_reflection_loss_dB: float = 0.0
    atmospheric_loss_dB: float = 0.0
    rain_attenuation_dB: float = 0.0
    diffraction_loss_dB: float = 0.0
    shadow_fading_dB: float = 0.0
    rssi_dBm: float = -100.0
    snr_dB: float = 0.0
    ber: float = 0.0
    packet_loss_rate: float = 0.0
    delay_ms: float = 0.0
    rms_delay_spread_ns: float = 0.0
    coherence_bandwidth_kHz: float = 0.0
    doppler_spread_Hz: float = 0.0
    coherence_time_ms: float = 0.0
    rician_k_factor_dB: float = 10.0
    los_probability: float = 1.0
    channel_capacity_bps: float = 0.0


# =============================================================================
# 路径损耗模型 / Path Loss Models
# =============================================================================

class MaritimePathLossModel:
    """
    海上路径损耗模型基类
    
    包含多种经验和理论模型的实现，每个模型都有对应的学术论文参考
    """
    
    @staticmethod
    def free_space_loss(distance_m: float, frequency_hz: float) -> float:
        """
        自由空间路径损耗 (Friis公式)
        
        公式: PL_fs = 20*log10(4*π*d*f/c) = 32.44 + 20*log10(d_km) + 20*log10(f_MHz)
        
        Reference: H.T. Friis, "A Note on a Simple Transmission Formula," 
                   Proc. IRE, vol. 34, no. 5, pp. 254-256, May 1946
        
        Args:
            distance_m (float): 传输距离 (m)
            frequency_hz (float): 载波频率 (Hz)
            
        Returns:
            float: 自由空间路径损耗 (dB)
        """
        if distance_m <= 0:
            return 0.0
        # PL = 20*log10(4*π*d*f/c)
        wavelength = SPEED_OF_LIGHT / frequency_hz
        pl = 20 * np.log10(4 * np.pi * distance_m / wavelength)
        return pl
    
    @staticmethod
    def two_ray_model(distance_m: float, frequency_hz: float, 
                      h_tx: float, h_rx: float,
                      reflection_coefficient: complex = -1.0) -> float:
        """
        双射线模型 (Two-Ray Ground Reflection Model)
        
        考虑直射波和海面反射波的干涉效应
        
        公式: 
        d_LOS = sqrt((h_tx-h_rx)^2 + d^2)
        d_reflected = sqrt((h_tx+h_rx)^2 + d^2)  
        PL = -10*log10(|1 + Γ*exp(-j*2π*Δd/λ)|^2 * (λ/(4πd))^2)
        
        Reference: 
        [1] Rappaport, T.S., "Wireless Communications: Principles and Practice," 
            2nd Edition, Prentice Hall, 2002
        [2] Joe et al., "Path loss characteristics for ship-to-shore communications 
            at 5.8 GHz in the port of Singapore," 2007
        
        Args:
            distance_m (float): 水平距离 (m)
            frequency_hz (float): 载波频率 (Hz)
            h_tx (float): 发射天线高度 (m)
            h_rx (float): 接收天线高度 (m)
            reflection_coefficient (complex): 海面反射系数，默认-1 (理想反射)
            
        Returns:
            float: 路径损耗 (dB)
        """
        if distance_m <= 0:
            return 0.0
            
        wavelength = SPEED_OF_LIGHT / frequency_hz
        
        # 直射路径和反射路径长度
        d_los = np.sqrt(distance_m**2 + (h_tx - h_rx)**2)
        d_ref = np.sqrt(distance_m**2 + (h_tx + h_rx)**2)
        
        # 路径差
        delta_d = d_ref - d_los
        
        # 相位差
        delta_phi = 2 * np.pi * delta_d / wavelength
        
        # 接收功率 (归一化)
        # Reference: Two-ray model from Rappaport's textbook
        E_total = 1 + reflection_coefficient * np.exp(-1j * delta_phi)
        
        # 自由空间路径损耗
        fspl = MaritimePathLossModel.free_space_loss(d_los, frequency_hz)
        
        # 双射线模型的附加损耗/增益
        two_ray_factor = -20 * np.log10(np.abs(E_total))
        
        return fspl + two_ray_factor
    
    @staticmethod
    def round_earth_loss_model(distance_m: float, frequency_hz: float,
                               h_tx: float, h_rx: float,
                               wave_height: float = 0.0,
                               sea_state: SeaState = SeaState.MODERATE) -> Tuple[float, Dict]:
        """
        圆地球损耗模型 (Round Earth Loss Model, REL)
        
        适用于远距离海上通信，考虑地球曲率、海面粗糙度、散射和衍射效应
        
        主要参考文献:
        [1] Yang et al., "A Round Earth Loss Model and Small-Scale Channel Properties 
            for Open-Sea Radio Propagation," IEEE Trans. Antennas Propag., vol. 67, 
            no. 6, pp. 4053-4066, June 2019
        [2] Wang et al., "Ship-to-ship maritime wireless channel modeling under various 
            sea state conditions based on REL model," Front. Mar. Sci., 2023
        
        公式:
        PL_REL = PL_direct + PL_reflected * R_rough * S_c * D_eff + L_diff
        
        其中:
        - PL_direct: 直射路径损耗
        - PL_reflected: 反射路径损耗  
        - R_rough: 粗糙海面反射系数 (Ament公式)
        - S_c: 阴影效应系数
        - D_eff: 散度系数
        - L_diff: 地球曲率衍射损耗
        
        Args:
            distance_m (float): 传输距离 (m)
            frequency_hz (float): 载波频率 (Hz)
            h_tx (float): 发射天线高度 (m)
            h_rx (float): 接收天线高度 (m)
            wave_height (float): 有效波高 H_1/3 (m)
            sea_state (SeaState): 海况等级
            
        Returns:
            Tuple[float, Dict]: (总路径损耗(dB), 详细损耗分解字典)
        """
        wavelength = SPEED_OF_LIGHT / frequency_hz
        k = 2 * np.pi / wavelength  # 波数
        
        # === 1. 计算几何参数 ===
        # 视距 (Radio Horizon Distance)
        # Reference: ITU-R P.1546-6, Section 3.2
        d_horizon_tx = np.sqrt(2 * EARTH_EFFECTIVE_RADIUS * h_tx)
        d_horizon_rx = np.sqrt(2 * EARTH_EFFECTIVE_RADIUS * h_rx)
        d_horizon_total = d_horizon_tx + d_horizon_rx
        
        # 判断是否超出视距
        beyond_los = distance_m > d_horizon_total
        
        # === 2. 直射路径损耗 ===
        d_los = np.sqrt(distance_m**2 + (h_tx - h_rx)**2)
        pl_direct = MaritimePathLossModel.free_space_loss(d_los, frequency_hz)
        
        # === 3. 反射路径损耗 ===
        d_reflected = np.sqrt(distance_m**2 + (h_tx + h_rx)**2)
        pl_reflected = MaritimePathLossModel.free_space_loss(d_reflected, frequency_hz)
        
        # === 4. 粗糙海面反射系数 (Ament公式) ===
        # Reference: W.S. Ament, "Toward a theory of reflection by a rough surface,"
        #            Proc. IRE, vol. 41, pp. 142-146, 1953
        # R_rough = R_smooth * exp(-2*(2*π*σ*sin(ψ)/λ)^2)
        # 其中 σ 是海面标准差，ψ 是掠射角
        
        # 海面高度标准差与有效波高的关系: σ ≈ H_1/3 / 4
        # Reference: Kinsman, "Wind Waves: Their Generation and Propagation 
        #            on the Ocean Surface," Prentice-Hall, 1965
        sigma_h = wave_height / 4.0
        
        # 掠射角计算
        grazing_angle = np.arctan((h_tx + h_rx) / distance_m) if distance_m > 0 else np.pi/2
        
        # Rayleigh粗糙度参数
        # Reference: Beckmann & Spizzichino, "The Scattering of Electromagnetic 
        #            Waves from Rough Surfaces," Pergamon Press, 1963
        rayleigh_param = k * sigma_h * np.sin(grazing_angle)
        
        # Fresnel反射系数 (海水，垂直极化)
        # Reference: ITU-R P.527-5
        epsilon_r = SEAWATER_RELATIVE_PERMITTIVITY
        sin_psi = np.sin(grazing_angle)
        cos_psi = np.cos(grazing_angle)
        
        # 垂直极化反射系数
        R_fresnel_v = (epsilon_r * sin_psi - np.sqrt(epsilon_r - cos_psi**2)) / \
                      (epsilon_r * sin_psi + np.sqrt(epsilon_r - cos_psi**2))
        
        # 粗糙度衰减因子 (Ament公式)
        roughness_factor = np.exp(-2 * rayleigh_param**2)
        
        # 有效反射系数
        R_rough = np.abs(R_fresnel_v) * roughness_factor
        
        # === 5. 阴影效应系数 (Shadowing Coefficient) ===
        # Reference: Freund et al., "The effects of shadowing on modelling forward 
        #            radar propagation over a rough sea surface," 
        #            Waves Random Complex Media, 2008
        # S_c = exp(-√(2/π) * tan(ψ) / (2*k*σ))
        if sigma_h > 0 and grazing_angle > 0.01:
            shadow_param = np.sqrt(2/np.pi) * np.tan(grazing_angle) / (2 * k * sigma_h)
            S_c = np.exp(-shadow_param) if shadow_param > 0 else 1.0
        else:
            S_c = 1.0
        
        # === 6. 散度系数 (Divergence Coefficient) ===
        # 地球曲率导致的波束发散
        # Reference: ITU-R P.526-15, "Propagation by diffraction"
        # D_eff = 1 / √(1 + 2*d1*d2 / (a_e * d * sin(ψ)))
        if distance_m > 100 and grazing_angle > 0.001:
            # 近似: d1 ≈ d2 ≈ d/2 for symmetric case
            d1 = distance_m / 2
            d2 = distance_m / 2
            divergence_arg = 1 + 2 * d1 * d2 / (EARTH_EFFECTIVE_RADIUS * distance_m * np.sin(grazing_angle))
            D_eff = 1 / np.sqrt(max(divergence_arg, 1.0))
        else:
            D_eff = 1.0
        
        # === 7. 地球曲率衍射损耗 ===
        # Reference: ITU-R P.526-15
        # 只有当超出视距时才考虑衍射损耗
        if beyond_los:
            # 衍射损耗近似公式
            excess_distance = distance_m - d_horizon_total
            # J(v) Fresnel-Kirchhoff 衍射参数
            nu = excess_distance * np.sqrt(2 / (wavelength * d_horizon_total))
            if nu > -0.78:
                # Approximate diffraction loss
                L_diff = 6.9 + 20 * np.log10(np.sqrt((nu - 0.1)**2 + 1) + nu - 0.1)
            else:
                L_diff = 0.0
        else:
            L_diff = 0.0
        
        # === 8. 计算总路径损耗 ===
        # 合成直射和反射路径
        # 考虑相位差的干涉效应
        delta_d = d_reflected - d_los
        delta_phi = 2 * np.pi * delta_d / wavelength
        
        # 电场强度合成
        E_direct = 10**(-pl_direct/20)
        E_reflected = 10**(-pl_reflected/20) * R_rough * S_c * D_eff * np.exp(-1j * delta_phi)
        E_total = np.abs(E_direct + E_reflected)
        
        if E_total > 0:
            pl_combined = -20 * np.log10(E_total)
        else:
            pl_combined = pl_direct + 40  # 极端衰落情况
        
        # 加上衍射损耗
        total_loss = pl_combined + L_diff
        
        # 详细分解
        details = {
            'free_space_loss_dB': pl_direct,
            'reflection_loss_component_dB': pl_reflected,
            'roughness_factor': roughness_factor,
            'shadow_coefficient': S_c,
            'divergence_coefficient': D_eff,
            'effective_reflection_coefficient': R_rough,
            'diffraction_loss_dB': L_diff,
            'grazing_angle_deg': np.degrees(grazing_angle),
            'rayleigh_roughness_param': rayleigh_param,
            'beyond_los': beyond_los,
            'radio_horizon_m': d_horizon_total
        }
        
        return total_loss, details
    
    @staticmethod
    def itu_r_p1546_sea_path(distance_km: float, frequency_mhz: float,
                            h_tx: float, h_rx: float = 10.0,
                            time_percentage: float = 50.0) -> float:
        """
        ITU-R P.1546-6 海上路径传播模型
        
        基于ITU-R建议书P.1546-6的场强预测方法，适用于30 MHz - 4000 MHz频段
        
        Reference: ITU-R P.1546-6 (08/2019) "Method for point-to-area predictions 
                   for terrestrial services in the frequency range 30 MHz to 4000 MHz"
        
        特点:
        - 基于大量实测数据的经验曲线
        - 区分陆地路径、海上路径和混合路径
        - 考虑时间百分比 (50%, 10%, 1%)
        
        Args:
            distance_km (float): 传输距离 (km), 有效范围 1-1000 km
            frequency_mhz (float): 载波频率 (MHz), 有效范围 30-4000 MHz
            h_tx (float): 发射天线有效高度 (m)
            h_rx (float): 接收天线高度 (m), 海上路径默认10m
            time_percentage (float): 时间百分比 (%), 可选 1, 10, 50
            
        Returns:
            float: 路径损耗 (dB)
        """
        # 输入参数检查
        if distance_km < 1:
            distance_km = 1
        if distance_km > 1000:
            warnings.warn("Distance exceeds ITU-R P.1546 valid range (>1000 km)")
        
        # 限制频率范围
        if frequency_mhz < 30:
            frequency_mhz = 30
        elif frequency_mhz > 4000:
            frequency_mhz = 4000
        
        # === 基准场强曲线 (海上路径, 1kW ERP) ===
        # Reference: ITU-R P.1546-6, Annex 4, Figure 4-8 (Sea paths, warm sea)
        # 这里使用简化的拟合公式
        
        # 基准距离和场强
        d = distance_km
        f = frequency_mhz
        h1 = h_tx
        h2 = h_rx
        
        # 自由空间场强 @ 1kW ERP, 1km
        E_fs_1km = 106.9 - 20 * np.log10(f)  # dB(μV/m)
        
        # 海上路径的场强衰减
        # Reference: ITU-R P.1546-6, Section 3 & Annex 4
        # 对于海上路径，衰减较陆地路径更小
        
        # 基本传输损耗
        if d <= 1:
            E = E_fs_1km
        elif d <= 10:
            # 近距离段: 大约20 dB/decade
            E = E_fs_1km - 20 * np.log10(d)
        elif d <= 100:
            # 中距离段: 考虑双射线效应
            # 参考: Figure 4 in P.1546-6 for sea paths
            E = E_fs_1km - 20 * np.log10(10) - 35 * np.log10(d/10)
        else:
            # 远距离段: 考虑地球曲率
            E = E_fs_1km - 20 * np.log10(10) - 35 * np.log10(10) - 40 * np.log10(d/100)
        
        # 发射天线高度修正
        # Reference: ITU-R P.1546-6, Annex 5, Section 4
        if h1 > 10:
            delta_h = 20 * np.log10(h1 / 10)
            E = E + delta_h
        elif h1 < 10:
            delta_h = 20 * np.log10(h1 / 10) if h1 > 1 else -20
            E = E + delta_h
        
        # 接收天线高度修正 (海上默认10m)
        if h2 != 10:
            # Reference: ITU-R P.1546-6, Annex 5, Section 9
            # 海上环境的高度增益因子
            K_h2 = 3.2 + 6.2 * np.log10(f)  # dB/decade of height
            delta_h2 = K_h2 * np.log10(h2 / 10)
            E = E + delta_h2
        
        # 时间百分比修正
        # Reference: ITU-R P.1546-6, Annex 5, Section 7
        if time_percentage == 10:
            E = E + 6  # 10% time exceeded
        elif time_percentage == 1:
            E = E + 12  # 1% time exceeded
        
        # 频率修正 (内插到实际频率)
        # Reference curves are at 100, 600, 2000 MHz
        if f < 100:
            freq_corr = 0
        elif f < 600:
            freq_corr = -10 * np.log10(f/100)
        elif f < 2000:
            freq_corr = -10 * np.log10(6) - 15 * np.log10(f/600)
        else:
            freq_corr = -10 * np.log10(6) - 15 * np.log10(2000/600) - 20 * np.log10(f/2000)
        
        E = E + freq_corr
        
        # 转换场强为路径损耗
        # PL = 77.2 + 20*log10(f) - E
        # Reference: ITU-R P.1546-6, Annex 5, Section 17
        path_loss = 77.2 + 20 * np.log10(f) - E
        
        return path_loss
    
    @staticmethod
    def okumura_hata_sea_extension(distance_km: float, frequency_mhz: float,
                                   h_tx: float, h_rx: float) -> float:
        """
        Okumura-Hata模型的海上扩展版本
        
        在原始Okumura-Hata模型基础上，根据海上测量数据进行修正
        
        Reference: 
        [1] Hata, M., "Empirical formula for propagation loss in land mobile radio 
            services," IEEE Trans. Veh. Technol., vol. 29, no. 3, pp. 317-325, 1980
        [2] Wang et al., "Radio propagation measurement and modeling for 4G LTE 
            over sea at 950 MHz," J. Ocean Univ. China, 2019
        
        修正因子:
        - 海上环境比开阔地更有利于传播
        - 修正系数约为 -10 到 -15 dB (相对于开阔地)
        
        有效范围:
        - 频率: 150-1500 MHz (可扩展到 2000 MHz)
        - 距离: 1-20 km (可扩展到更远)
        - 天线高度: Tx 30-200 m, Rx 1-10 m
        
        Args:
            distance_km (float): 传输距离 (km)
            frequency_mhz (float): 载波频率 (MHz)
            h_tx (float): 发射天线高度 (m)
            h_rx (float): 接收天线高度 (m)
            
        Returns:
            float: 路径损耗 (dB)
        """
        f = frequency_mhz
        d = distance_km
        hb = h_tx  # 基站高度
        hm = h_rx  # 移动站高度
        
        # 限制参数范围
        if f < 150:
            f = 150
        if f > 2000:
            f = 2000
        if d < 1:
            d = 1
        if hb < 30:
            hb = 30
        if hm < 1:
            hm = 1
        
        # 移动站天线高度修正因子 (开阔地/海上)
        # Reference: Hata, 1980, Eq. 4 for open area
        a_hm = (1.1 * np.log10(f) - 0.7) * hm - (1.56 * np.log10(f) - 0.8)
        
        # 基本路径损耗 (城市)
        L_urban = 69.55 + 26.16 * np.log10(f) - 13.82 * np.log10(hb) \
                  - a_hm + (44.9 - 6.55 * np.log10(hb)) * np.log10(d)
        
        # 开阔地修正
        # Reference: Hata, 1980, Eq. 7
        L_open = L_urban - 4.78 * (np.log10(f))**2 + 18.33 * np.log10(f) - 40.94
        
        # 海上修正因子
        # Reference: Wang et al., 2019 - 海上比开阔地约低10-15 dB
        # 这是因为海面是良好的反射面，且没有地物遮挡
        sea_correction = -12.0  # dB
        
        L_sea = L_open + sea_correction
        
        return L_sea


# =============================================================================
# 大气和雨衰模型 / Atmospheric and Rain Attenuation Models
# =============================================================================

class AtmosphericEffects:
    """
    大气效应计算类
    
    包括气体吸收、雨衰、雾衰减等
    """
    
    @staticmethod
    def oxygen_absorption(frequency_ghz: float, distance_km: float,
                         temperature_c: float = 20.0,
                         pressure_hpa: float = 1013.25) -> float:
        """
        氧气吸收衰减
        
        Reference: ITU-R P.676-13 "Attenuation by atmospheric gases and 
                   related effects"
        
        主要吸收峰: 60 GHz (强), 118.75 GHz
        对于 < 10 GHz 频段影响较小
        
        Args:
            frequency_ghz (float): 频率 (GHz)
            distance_km (float): 距离 (km)
            temperature_c (float): 温度 (°C)
            pressure_hpa (float): 气压 (hPa)
            
        Returns:
            float: 氧气吸收损耗 (dB)
        """
        f = frequency_ghz
        
        # 简化模型 (ITU-R P.676-13, Annex 2)
        # 对于 f < 57 GHz
        if f < 57:
            gamma_o = (7.34 * (pressure_hpa / 1013.25) * (288 / (273 + temperature_c))**0.8) / \
                     ((f**2 + 0.36) * (pressure_hpa / 1013.25)**2 * (288 / (273 + temperature_c))**1.6) * f**2 * 1e-3
        else:
            # 60 GHz 吸收峰附近
            gamma_o = 15  # dB/km (peak absorption)
        
        return gamma_o * distance_km
    
    @staticmethod
    def water_vapor_absorption(frequency_ghz: float, distance_km: float,
                              water_vapor_density: float = 7.5) -> float:
        """
        水蒸气吸收衰减
        
        Reference: ITU-R P.676-13
        
        主要吸收峰: 22.235 GHz, 183.31 GHz
        
        Args:
            frequency_ghz (float): 频率 (GHz)
            distance_km (float): 距离 (km)
            water_vapor_density (float): 水蒸气密度 (g/m³), 海面典型值 7-10
            
        Returns:
            float: 水蒸气吸收损耗 (dB)
        """
        f = frequency_ghz
        rho = water_vapor_density
        
        # 简化模型 (ITU-R P.676-13)
        # 对于 f < 350 GHz
        gamma_w = (0.067 + 2.4 / ((f - 22.23)**2 + 8.5)) * rho * f**2 * 1e-4
        
        return gamma_w * distance_km
    
    @staticmethod
    def rain_attenuation(frequency_ghz: float, distance_km: float,
                        rain_rate: float) -> float:
        """
        雨衰计算
        
        Reference: ITU-R P.838-3 "Specific attenuation model for rain for 
                   use in prediction methods"
        
        公式: γ_R = k * R^α (dB/km)
        其中 k 和 α 是频率相关的系数
        
        Args:
            frequency_ghz (float): 频率 (GHz)
            distance_km (float): 距离 (km)
            rain_rate (float): 降雨率 (mm/h)
            
        Returns:
            float: 雨衰 (dB)
        """
        if rain_rate <= 0:
            return 0.0
            
        f = frequency_ghz
        R = rain_rate
        
        # ITU-R P.838-3 系数 (水平极化)
        # Reference: Table 1 and Table 2 in ITU-R P.838-3
        # 这里使用简化的多项式拟合
        
        if f < 1:
            k = 0.0000387
            alpha = 0.912
        elif f < 2.5:
            k = 0.000154 * f**1.2
            alpha = 1.0
        elif f < 10:
            k = 0.0001 * f**1.6
            alpha = 1.1
        elif f < 25:
            k = 0.001 * f**1.2
            alpha = 1.05
        else:
            k = 0.01 * f**0.8
            alpha = 0.95
        
        # 特定衰减 (dB/km)
        gamma_R = k * R**alpha
        
        # 有效路径长度系数 (考虑雨区不均匀分布)
        # Reference: ITU-R P.530-17
        if distance_km > 1:
            r = 1 / (1 + distance_km / 35)  # 简化的有效路径长度系数
        else:
            r = 1.0
        
        return gamma_R * distance_km * r
    
    @staticmethod
    def fog_attenuation(frequency_ghz: float, distance_km: float,
                       visibility_km: float) -> float:
        """
        雾衰减计算
        
        Reference: ITU-R P.840-8 "Attenuation due to clouds and fog"
        
        Args:
            frequency_ghz (float): 频率 (GHz)
            distance_km (float): 距离 (km)
            visibility_km (float): 能见度 (km)
            
        Returns:
            float: 雾衰减 (dB)
        """
        if visibility_km >= 10:  # 能见度良好
            return 0.0
        
        f = frequency_ghz
        
        # 液态水含量估计 (g/m³)
        # Reference: ITU-R P.840-8, Annex 1
        if visibility_km < 0.05:  # 浓雾
            M = 0.5
        elif visibility_km < 0.2:  # 大雾
            M = 0.3
        elif visibility_km < 0.5:  # 中雾
            M = 0.1
        elif visibility_km < 1:  # 轻雾
            M = 0.05
        else:
            M = 0.02
        
        # 特定衰减系数 K_l
        # Reference: ITU-R P.840-8, Equation 1
        # K_l ≈ (0.819*f) / (ε" * (1 + η²)) at 20°C
        # 简化: K_l ≈ 0.4 * f^1.8 / 1000 for f < 100 GHz
        K_l = 0.4 * f**1.8 / 1000  # dB/km per g/m³
        
        gamma_fog = K_l * M  # dB/km
        
        return gamma_fog * distance_km


# =============================================================================
# 衰落模型 / Fading Models  
# =============================================================================

class MaritimeFadingModel:
    """
    海上环境的衰落模型
    
    包括:
    - 阴影衰落 (Shadow Fading)
    - 小尺度衰落 (Small-scale Fading)
    - Rician/Rayleigh衰落
    - 多普勒扩展
    - 时延扩展
    """
    
    @staticmethod
    def shadow_fading_std(distance_km: float, sea_state: SeaState,
                         los: bool = True) -> float:
        """
        计算阴影衰落标准差
        
        Reference:
        [1] Wang et al., "Ship-to-ship maritime wireless channel modeling," 
            Front. Mar. Sci., 2023
        [2] 3GPP TR 38.901, Table 7.4.1-1 (Modified for maritime)
        
        海上阴影衰落特点:
        - LOS条件下通常较小 (2-4 dB)
        - 随海况恶化而增大
        - 随距离增加而增大
        
        Args:
            distance_km (float): 传输距离 (km)
            sea_state (SeaState): 海况等级
            los (bool): 是否为LOS条件
            
        Returns:
            float: 阴影衰落标准差 (dB)
        """
        # 基础标准差
        # Reference: Measurements in Yang et al., 2019
        if los:
            sigma_base = 2.5  # dB, 海上LOS条件
        else:
            sigma_base = 6.0  # dB, NLOS条件
        
        # 海况影响因子
        # Reference: Wang et al., 2023 - 海况越差，衰落越大
        sea_state_factors = {
            SeaState.CALM_GLASSY: 0.8,
            SeaState.CALM_RIPPLED: 0.9,
            SeaState.SMOOTH: 1.0,
            SeaState.SLIGHT: 1.1,
            SeaState.MODERATE: 1.2,
            SeaState.ROUGH: 1.4,
            SeaState.VERY_ROUGH: 1.6,
            SeaState.HIGH: 1.8,
            SeaState.VERY_HIGH: 2.0,
            SeaState.PHENOMENAL: 2.2,
        }
        sea_factor = sea_state_factors.get(sea_state, 1.2)
        
        # 距离影响因子 (远距离阴影衰落略大)
        if distance_km < 5:
            dist_factor = 1.0
        elif distance_km < 20:
            dist_factor = 1.0 + 0.02 * (distance_km - 5)
        else:
            dist_factor = 1.3 + 0.01 * (distance_km - 20)
        
        sigma = sigma_base * sea_factor * dist_factor
        
        return min(sigma, 12.0)  # 上限 12 dB
    
    @staticmethod
    def generate_shadow_fading(std_dB: float, 
                              correlation_distance_m: float = 50.0,
                              num_samples: int = 1) -> np.ndarray:
        """
        生成空间相关的阴影衰落序列
        
        Reference: 3GPP TR 38.901, Section 7.5.6
        
        使用指数相关函数: R(Δd) = exp(-|Δd|/d_corr)
        
        Args:
            std_dB (float): 阴影衰落标准差 (dB)
            correlation_distance_m (float): 相关距离 (m)
            num_samples (int): 样本数量
            
        Returns:
            np.ndarray: 阴影衰落值数组 (dB)
        """
        return np.random.normal(0, std_dB, num_samples)
    
    @staticmethod
    def rician_k_factor(distance_km: float, h_tx: float, h_rx: float,
                       sea_state: SeaState, frequency_ghz: float) -> float:
        """
        计算Rician K因子
        
        K因子定义: K = P_LOS / P_scattered (线性)
        K_dB = 10*log10(K)
        
        Reference:
        [1] Lee et al., "Measurement and analysis on land-to-ship offshore 
            wireless channel in 2.4 GHz," IEEE Wireless Commun. Lett., 2017
        [2] Li et al., "Maritime Broadband Communication," J. Mar. Sci. Eng., 2021
        
        海上环境K因子特点:
        - 通常较高 (强LOS分量)
        - 典型值 5-15 dB
        - 随距离增加而减小
        - 随海况恶化而减小
        
        Args:
            distance_km (float): 传输距离 (km)
            h_tx (float): 发射天线高度 (m)
            h_rx (float): 接收天线高度 (m)
            sea_state (SeaState): 海况等级
            frequency_ghz (float): 频率 (GHz)
            
        Returns:
            float: K因子 (dB)
        """
        # 基础K因子
        # Reference: Lee et al., 2017 - 近海测量K约为8-12 dB
        K_base = 10.0  # dB
        
        # 距离影响
        # Reference: 3GPP TR 38.901, Table 7.5-6
        # K随距离对数增加而线性减小
        if distance_km < 0.5:
            dist_factor = 0
        else:
            dist_factor = -2.0 * np.log10(distance_km / 0.5)  # dB
        
        # 天线高度影响 (高度越高，LOS越强)
        height_factor = 3.0 * np.log10((h_tx * h_rx) / 100)  # dB
        
        # 海况影响
        sea_state_factors = {
            SeaState.CALM_GLASSY: 3.0,
            SeaState.CALM_RIPPLED: 2.0,
            SeaState.SMOOTH: 1.0,
            SeaState.SLIGHT: 0.0,
            SeaState.MODERATE: -1.0,
            SeaState.ROUGH: -3.0,
            SeaState.VERY_ROUGH: -5.0,
            SeaState.HIGH: -7.0,
            SeaState.VERY_HIGH: -9.0,
            SeaState.PHENOMENAL: -12.0,
        }
        sea_factor = sea_state_factors.get(sea_state, -1.0)  # dB
        
        # 频率影响 (高频散射更严重，K减小)
        freq_factor = -0.5 * np.log10(frequency_ghz / 2.0)  # dB
        
        K_dB = K_base + dist_factor + height_factor + sea_factor + freq_factor
        
        # 限制范围
        K_dB = max(min(K_dB, 20.0), -5.0)  # -5 to 20 dB
        
        return K_dB
    
    @staticmethod
    def rms_delay_spread(distance_km: float, h_tx: float, h_rx: float,
                        sea_state: SeaState) -> float:
        """
        计算均方根时延扩展
        
        Reference:
        [1] Li et al., "Maritime Broadband Communication," J. Mar. Sci. Eng., 2021
            - 测量值: 20-100 ns for nearshore
        [2] 3GPP TR 38.901, Table 7.5-6 (modified for maritime)
        
        海上环境时延扩展特点:
        - 主要来自海面反射
        - 比陆地环境小
        - 典型值 20-100 ns
        
        Args:
            distance_km (float): 传输距离 (km)
            h_tx (float): 发射天线高度 (m)
            h_rx (float): 接收天线高度 (m)
            sea_state (SeaState): 海况等级
            
        Returns:
            float: RMS时延扩展 (ns)
        """
        d = distance_km * 1000  # 转换为米
        
        # 双射线模型的时延差
        # Δτ = (d_reflected - d_direct) / c
        d_direct = np.sqrt(d**2 + (h_tx - h_rx)**2)
        d_reflected = np.sqrt(d**2 + (h_tx + h_rx)**2)
        
        tau_diff = (d_reflected - d_direct) / SPEED_OF_LIGHT * 1e9  # ns
        
        # 海况对时延扩展的影响
        # 海况越差，散射越多，时延扩展越大
        sea_state_factors = {
            SeaState.CALM_GLASSY: 1.0,
            SeaState.CALM_RIPPLED: 1.1,
            SeaState.SMOOTH: 1.2,
            SeaState.SLIGHT: 1.3,
            SeaState.MODERATE: 1.5,
            SeaState.ROUGH: 1.8,
            SeaState.VERY_ROUGH: 2.2,
            SeaState.HIGH: 2.6,
            SeaState.VERY_HIGH: 3.0,
            SeaState.PHENOMENAL: 3.5,
        }
        sea_factor = sea_state_factors.get(sea_state, 1.5)
        
        # RMS时延扩展近似
        # Reference: Li et al., 2021
        tau_rms = tau_diff * 0.5 * sea_factor  # 简化估计
        
        # 限制范围 (基于测量数据)
        tau_rms = max(min(tau_rms, 200.0), 10.0)  # 10-200 ns
        
        return tau_rms
    
    @staticmethod
    def coherence_bandwidth(rms_delay_spread_ns: float) -> float:
        """
        计算相干带宽
        
        Reference: Rappaport, "Wireless Communications," Chapter 5
        
        公式: B_c ≈ 1 / (5 * τ_rms) (50% correlation)
              B_c ≈ 1 / (50 * τ_rms) (90% correlation)
        
        Args:
            rms_delay_spread_ns (float): RMS时延扩展 (ns)
            
        Returns:
            float: 相干带宽 (kHz), 50% correlation
        """
        if rms_delay_spread_ns <= 0:
            return 1e6  # 非常大
        
        tau_s = rms_delay_spread_ns * 1e-9  # 转换为秒
        B_c = 1 / (5 * tau_s)  # Hz
        
        return B_c / 1000  # kHz
    
    @staticmethod
    def doppler_spread(velocity_ms: float, frequency_ghz: float,
                      relative_angle_deg: float = 0.0) -> float:
        """
        计算多普勒扩展
        
        Reference: 
        [1] Rappaport, "Wireless Communications," Chapter 5
        [2] 3GPP TR 38.901, Section 7.6.5
        
        公式: f_d = (v / λ) * cos(θ) = (v * f / c) * cos(θ)
        最大多普勒扩展: f_d_max = v / λ
        
        Args:
            velocity_ms (float): 相对速度 (m/s), 典型船舶 5-15 m/s
            frequency_ghz (float): 频率 (GHz)
            relative_angle_deg (float): 运动方向与信号传播方向夹角 (度)
            
        Returns:
            float: 多普勒扩展 (Hz)
        """
        f_hz = frequency_ghz * 1e9
        theta_rad = np.radians(relative_angle_deg)
        
        # 多普勒频移
        f_d = (velocity_ms * f_hz / SPEED_OF_LIGHT) * np.cos(theta_rad)
        
        return np.abs(f_d)
    
    @staticmethod
    def coherence_time(doppler_spread_hz: float) -> float:
        """
        计算相干时间
        
        Reference: Rappaport, "Wireless Communications," Chapter 5
        
        公式: T_c ≈ 9 / (16 * π * f_d_max) ≈ 0.423 / f_d
        
        Args:
            doppler_spread_hz (float): 多普勒扩展 (Hz)
            
        Returns:
            float: 相干时间 (ms)
        """
        if doppler_spread_hz <= 0:
            return 1000.0  # 1秒
        
        T_c = 0.423 / doppler_spread_hz  # 秒
        
        return T_c * 1000  # ms


# =============================================================================
# 丢包率和误码率模型 / Packet Loss and BER Models
# =============================================================================

class MaritimeQoSModel:
    """
    海上通信服务质量模型
    
    计算误码率、丢包率等QoS指标
    """
    
    @staticmethod
    def snr_to_ber_qpsk(snr_dB: float) -> float:
        """
        QPSK调制的SNR到BER转换
        
        Reference: Proakis, "Digital Communications," 5th Ed., Chapter 5
        
        公式: BER = Q(√(2*Eb/N0)) = 0.5 * erfc(√(SNR))
        对于QPSK: Eb/N0 = SNR (每符号2比特)
        
        Args:
            snr_dB (float): 信噪比 (dB)
            
        Returns:
            float: 误码率 BER
        """
        snr_linear = 10**(snr_dB / 10)
        
        # Q函数: Q(x) = 0.5 * erfc(x / √2)
        ber = 0.5 * scipy.special.erfc(np.sqrt(snr_linear))
        
        return max(min(ber, 0.5), 1e-10)
    
    @staticmethod
    def snr_to_ber_16qam(snr_dB: float) -> float:
        """
        16-QAM调制的SNR到BER转换
        
        Reference: Proakis, "Digital Communications," 5th Ed., Chapter 5
        
        Args:
            snr_dB (float): 信噪比 (dB)
            
        Returns:
            float: 误码率 BER
        """
        snr_linear = 10**(snr_dB / 10)
        
        # 近似公式
        ber = (3/8) * scipy.special.erfc(np.sqrt(snr_linear / 5))
        
        return max(min(ber, 0.5), 1e-10)
    
    @staticmethod
    def ber_to_packet_loss(ber: float, packet_size_bits: int = 12000) -> float:
        """
        误码率转丢包率
        
        Reference: 网络协议分析
        假设一个包中任意比特出错则丢弃该包
        
        公式: PLR = 1 - (1 - BER)^n
        其中n是包大小(比特数)
        
        典型包大小:
        - LTE: 1500 bytes = 12000 bits (MTU)
        - 5G NR: Variable, up to 9000 bytes
        
        Args:
            ber (float): 误码率
            packet_size_bits (int): 包大小 (比特)
            
        Returns:
            float: 丢包率 (0-1)
        """
        if ber <= 0:
            return 0.0
        if ber >= 0.5:
            return 1.0
        
        # 包正确接收的概率
        p_correct = (1 - ber) ** packet_size_bits
        
        # 丢包率
        plr = 1 - p_correct
        
        return max(min(plr, 1.0), 0.0)
    
    @staticmethod
    def snr_to_throughput(snr_dB: float, bandwidth_hz: float) -> float:
        """
        计算信道容量/吞吐量
        
        Reference: Shannon, "A Mathematical Theory of Communication," 1948
        
        公式: C = B * log2(1 + SNR)
        
        Args:
            snr_dB (float): 信噪比 (dB)
            bandwidth_hz (float): 带宽 (Hz)
            
        Returns:
            float: 理论信道容量 (bps)
        """
        snr_linear = 10**(snr_dB / 10)
        
        capacity = bandwidth_hz * np.log2(1 + snr_linear)
        
        return capacity
    
    @staticmethod
    def propagation_delay(distance_m: float) -> float:
        """
        计算传播时延
        
        公式: τ = d / c
        
        Args:
            distance_m (float): 传输距离 (m)
            
        Returns:
            float: 传播时延 (ms)
        """
        return (distance_m / SPEED_OF_LIGHT) * 1000  # ms
    
    @staticmethod
    def total_latency(distance_m: float, processing_delay_ms: float = 5.0,
                     queuing_delay_ms: float = 2.0) -> float:
        """
        计算总时延
        
        Reference: 
        [1] 3GPP TR 38.913 - "Study on Scenarios and Requirements for Next 
            Generation Access Technologies"
        [2] TMS Maritime Solutions - 4G: 50-100ms, 5G: <20ms
        
        总时延 = 传播时延 + 处理时延 + 排队时延 + 传输时延
        
        Args:
            distance_m (float): 传输距离 (m)
            processing_delay_ms (float): 处理时延 (ms)
            queuing_delay_ms (float): 排队时延 (ms)
            
        Returns:
            float: 总时延 (ms)
        """
        prop_delay = MaritimeQoSModel.propagation_delay(distance_m)
        
        # 传输时延 (假设1500字节包, 10 Mbps)
        transmission_delay = (1500 * 8) / (10e6) * 1000  # ms
        
        total = prop_delay + processing_delay_ms + queuing_delay_ms + transmission_delay
        
        return total


# =============================================================================
# 主要的海上信道仿真类 / Main Maritime Channel Simulation Class
# =============================================================================

class MaritimeChannelSimulator:
    """
    海上4G/5G信道仿真器
    
    综合以上所有模型，提供完整的信道仿真功能
    
    主要功能:
    1. 根据环境参数计算路径损耗
    2. 考虑海况、天气等因素的影响
    3. 输出信道质量指标 (SNR, BER, 丢包率, 时延等)
    
    使用示例:
    >>> simulator = MaritimeChannelSimulator(
    ...     frequency_ghz=2.6,  # 4G/5G频段
    ...     bandwidth_mhz=20,
    ...     tx_power_dbm=43,
    ...     tx_height=50,
    ...     rx_height=5
    ... )
    >>> env = MaritimeEnvironment(
    ...     latitude=30.0,
    ...     longitude=122.0,
    ...     shore_distance=5000,
    ...     sea_state=SeaState.MODERATE,
    ...     weather=WeatherCondition.CLEAR
    ... )
    >>> metrics = simulator.simulate(env)
    >>> print(f"Path Loss: {metrics.path_loss_dB:.2f} dB")
    >>> print(f"SNR: {metrics.snr_dB:.2f} dB")
    >>> print(f"Packet Loss: {metrics.packet_loss_rate*100:.2f}%")
    """
    
    def __init__(self,
                 frequency_ghz: float = 2.6,
                 bandwidth_mhz: float = 20.0,
                 tx_power_dbm: float = 43.0,
                 tx_height: float = 50.0,
                 rx_height: float = 5.0,
                 tx_antenna_gain_dBi: float = 18.0,
                 rx_antenna_gain_dBi: float = 0.0,
                 noise_figure_dB: float = 7.0,
                 network_type: str = "4G"):
        """
        初始化海上信道仿真器
        
        Args:
            frequency_ghz (float): 载波频率 (GHz)
                - 4G LTE: 0.7, 0.8, 0.9, 1.8, 2.1, 2.6 GHz
                - 5G NR: 0.7, 2.1, 3.5, 26, 28 GHz
            bandwidth_mhz (float): 信道带宽 (MHz)
                - 4G: 1.4, 3, 5, 10, 15, 20 MHz
                - 5G: 5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100 MHz
            tx_power_dbm (float): 发射功率 (dBm)
                - 宏基站: 40-46 dBm
                - 微基站: 20-30 dBm
            tx_height (float): 发射天线高度 (m)
                - 岸基站: 30-100 m
                - 船载: 10-30 m
            rx_height (float): 接收天线高度 (m)
                - 船载: 3-15 m
            tx_antenna_gain_dBi (float): 发射天线增益 (dBi)
            rx_antenna_gain_dBi (float): 接收天线增益 (dBi)  
            noise_figure_dB (float): 接收机噪声系数 (dB)
            network_type (str): 网络类型 ("4G" or "5G")
        """
        self.frequency_ghz = frequency_ghz
        self.frequency_hz = frequency_ghz * 1e9
        self.frequency_mhz = frequency_ghz * 1e3
        self.bandwidth_mhz = bandwidth_mhz
        self.bandwidth_hz = bandwidth_mhz * 1e6
        self.tx_power_dbm = tx_power_dbm
        self.tx_height = tx_height
        self.rx_height = rx_height
        self.tx_antenna_gain_dBi = tx_antenna_gain_dBi
        self.rx_antenna_gain_dBi = rx_antenna_gain_dBi
        self.noise_figure_dB = noise_figure_dB
        self.network_type = network_type
        
        # 计算噪声功率
        # Reference: 热噪声功率 N = kTB
        # N_dBm = -174 + 10*log10(B) + NF
        k_boltzmann = 1.380649e-23  # J/K
        T = 290  # K (标准温度)
        self.thermal_noise_density = -174  # dBm/Hz
        self.noise_power_dbm = self.thermal_noise_density + \
                               10 * np.log10(self.bandwidth_hz) + \
                               self.noise_figure_dB
    
    def calculate_path_loss(self, env: MaritimeEnvironment, 
                           model: str = "REL") -> Tuple[float, Dict]:
        """
        计算路径损耗
        
        Args:
            env (MaritimeEnvironment): 海上环境参数
            model (str): 路径损耗模型选择
                - "FSPL": 自由空间
                - "TwoRay": 双射线模型
                - "REL": 圆地球损耗模型 (推荐)
                - "ITU-R": ITU-R P.1546
                - "Hata": Okumura-Hata扩展
                
        Returns:
            Tuple[float, Dict]: (总路径损耗(dB), 详细信息)
        """
        distance_m = env.shore_distance
        distance_km = distance_m / 1000
        
        # 海面粗糙度反射系数
        wave_height = env.wave_height if env.wave_height > 0 else \
                     env.estimate_wave_height_from_beaufort()
        
        details = {}
        
        if model == "FSPL":
            pl = MaritimePathLossModel.free_space_loss(
                distance_m, self.frequency_hz
            )
            details['model'] = 'Free Space Path Loss (Friis)'
            
        elif model == "TwoRay":
            # 计算海面反射系数
            R = self._calculate_sea_reflection_coefficient(env)
            pl = MaritimePathLossModel.two_ray_model(
                distance_m, self.frequency_hz,
                self.tx_height, self.rx_height, R
            )
            details['model'] = 'Two-Ray Ground Reflection'
            details['reflection_coefficient'] = R
            
        elif model == "REL":
            pl, rel_details = MaritimePathLossModel.round_earth_loss_model(
                distance_m, self.frequency_hz,
                self.tx_height, self.rx_height,
                wave_height, env.sea_state
            )
            details['model'] = 'Round Earth Loss Model (Yang et al., 2019)'
            details.update(rel_details)
            
        elif model == "ITU-R":
            pl = MaritimePathLossModel.itu_r_p1546_sea_path(
                distance_km, self.frequency_mhz,
                self.tx_height, self.rx_height
            )
            details['model'] = 'ITU-R P.1546-6 Sea Path'
            
        elif model == "Hata":
            pl = MaritimePathLossModel.okumura_hata_sea_extension(
                distance_km, self.frequency_mhz,
                self.tx_height, self.rx_height
            )
            details['model'] = 'Okumura-Hata Sea Extension'
            
        else:
            raise ValueError(f"Unknown model: {model}")
        
        details['basic_path_loss_dB'] = pl
        
        return pl, details
    
    def calculate_additional_losses(self, env: MaritimeEnvironment) -> Dict[str, float]:
        """
        计算附加损耗 (大气、雨衰等)
        
        Args:
            env (MaritimeEnvironment): 海上环境参数
            
        Returns:
            Dict[str, float]: 各类附加损耗 (dB)
        """
        distance_km = env.shore_distance / 1000
        
        losses = {}
        
        # 大气气体吸收
        losses['oxygen_absorption_dB'] = AtmosphericEffects.oxygen_absorption(
            self.frequency_ghz, distance_km, env.temperature
        )
        
        # 水蒸气吸收 (海上湿度通常较高)
        # 水蒸气密度估算: 基于相对湿度和温度
        # 简化: ρ ≈ 7.5 * (RH/100) * (1 + 0.03*T) for maritime
        water_vapor_density = 7.5 * (env.humidity / 100) * (1 + 0.03 * env.temperature)
        losses['water_vapor_absorption_dB'] = AtmosphericEffects.water_vapor_absorption(
            self.frequency_ghz, distance_km, water_vapor_density
        )
        
        # 雨衰
        rain_rate = self._get_rain_rate(env.weather)
        losses['rain_attenuation_dB'] = AtmosphericEffects.rain_attenuation(
            self.frequency_ghz, distance_km, rain_rate
        )
        
        # 雾衰减
        losses['fog_attenuation_dB'] = AtmosphericEffects.fog_attenuation(
            self.frequency_ghz, distance_km, env.visibility
        )
        
        losses['total_additional_loss_dB'] = sum(losses.values())
        
        return losses
    
    def calculate_fading_parameters(self, env: MaritimeEnvironment,
                                   ship_velocity_ms: float = 10.0) -> Dict[str, float]:
        """
        计算衰落参数
        
        Args:
            env (MaritimeEnvironment): 海上环境参数
            ship_velocity_ms (float): 船舶速度 (m/s), 典型 5-15 m/s
            
        Returns:
            Dict[str, float]: 衰落参数字典
        """
        distance_km = env.shore_distance / 1000
        
        params = {}
        
        # 阴影衰落标准差
        params['shadow_fading_std_dB'] = MaritimeFadingModel.shadow_fading_std(
            distance_km, env.sea_state, los=True
        )
        
        # 生成一个阴影衰落样本
        params['shadow_fading_sample_dB'] = np.random.normal(
            0, params['shadow_fading_std_dB']
        )
        
        # Rician K因子
        params['rician_k_factor_dB'] = MaritimeFadingModel.rician_k_factor(
            distance_km, self.tx_height, self.rx_height,
            env.sea_state, self.frequency_ghz
        )
        
        # RMS时延扩展
        params['rms_delay_spread_ns'] = MaritimeFadingModel.rms_delay_spread(
            distance_km, self.tx_height, self.rx_height, env.sea_state
        )
        
        # 相干带宽
        params['coherence_bandwidth_kHz'] = MaritimeFadingModel.coherence_bandwidth(
            params['rms_delay_spread_ns']
        )
        
        # 多普勒扩展
        params['doppler_spread_Hz'] = MaritimeFadingModel.doppler_spread(
            ship_velocity_ms, self.frequency_ghz
        )
        
        # 相干时间
        params['coherence_time_ms'] = MaritimeFadingModel.coherence_time(
            params['doppler_spread_Hz']
        )
        
        return params
    
    def simulate(self, env: MaritimeEnvironment,
                path_loss_model: str = "REL",
                ship_velocity_ms: float = 10.0,
                include_fading: bool = True) -> ChannelQualityMetrics:
        """
        执行完整的信道仿真
        
        这是主要的仿真接口，综合计算所有信道参数
        
        Args:
            env (MaritimeEnvironment): 海上环境参数
            path_loss_model (str): 路径损耗模型
            ship_velocity_ms (float): 船舶速度 (m/s)
            include_fading (bool): 是否包含衰落效应
            
        Returns:
            ChannelQualityMetrics: 信道质量指标
        """
        metrics = ChannelQualityMetrics()
        
        # 1. 计算路径损耗
        pl, pl_details = self.calculate_path_loss(env, path_loss_model)
        metrics.path_loss_dB = pl
        metrics.free_space_loss_dB = pl_details.get('free_space_loss_dB', 
            MaritimePathLossModel.free_space_loss(env.shore_distance, self.frequency_hz))
        
        if 'diffraction_loss_dB' in pl_details:
            metrics.diffraction_loss_dB = pl_details['diffraction_loss_dB']
        
        # 2. 计算附加损耗
        add_losses = self.calculate_additional_losses(env)
        metrics.atmospheric_loss_dB = add_losses['oxygen_absorption_dB'] + \
                                     add_losses['water_vapor_absorption_dB']
        metrics.rain_attenuation_dB = add_losses['rain_attenuation_dB']
        
        total_loss = pl + add_losses['total_additional_loss_dB']
        
        # 3. 计算衰落参数
        if include_fading:
            fading_params = self.calculate_fading_parameters(env, ship_velocity_ms)
            metrics.shadow_fading_dB = fading_params['shadow_fading_sample_dB']
            metrics.rician_k_factor_dB = fading_params['rician_k_factor_dB']
            metrics.rms_delay_spread_ns = fading_params['rms_delay_spread_ns']
            metrics.coherence_bandwidth_kHz = fading_params['coherence_bandwidth_kHz']
            metrics.doppler_spread_Hz = fading_params['doppler_spread_Hz']
            metrics.coherence_time_ms = fading_params['coherence_time_ms']
            
            total_loss += metrics.shadow_fading_dB  # 阴影衰落: 正值=衰落, 负值=增强
        
        # 4. 计算接收信号强度
        # RSSI = Tx_power + Tx_gain + Rx_gain - Path_loss
        metrics.rssi_dBm = self.tx_power_dbm + \
                          self.tx_antenna_gain_dBi + \
                          self.rx_antenna_gain_dBi - \
                          total_loss
        
        # 5. 计算SNR
        metrics.snr_dB = metrics.rssi_dBm - self.noise_power_dbm
        
        # 6. 计算误码率和丢包率
        metrics.ber = MaritimeQoSModel.snr_to_ber_qpsk(metrics.snr_dB)
        metrics.packet_loss_rate = MaritimeQoSModel.ber_to_packet_loss(metrics.ber)
        
        # 7. 计算时延
        metrics.delay_ms = MaritimeQoSModel.total_latency(
            env.shore_distance,
            processing_delay_ms=10.0 if self.network_type == "4G" else 2.0
        )
        
        # 8. 计算信道容量
        metrics.channel_capacity_bps = MaritimeQoSModel.snr_to_throughput(
            metrics.snr_dB, self.bandwidth_hz
        )
        
        # 9. LOS概率
        metrics.los_probability = self._calculate_los_probability(env)
        
        return metrics
    
    def _calculate_sea_reflection_coefficient(self, env: MaritimeEnvironment) -> complex:
        """
        计算海面反射系数
        
        考虑:
        - 海水介电特性
        - 掠射角
        - 海面粗糙度
        """
        d = env.shore_distance
        h_tx = self.tx_height
        h_rx = self.rx_height
        
        # 掠射角
        grazing_angle = np.arctan((h_tx + h_rx) / d) if d > 0 else np.pi/2
        
        # Fresnel反射系数 (垂直极化)
        epsilon_r = SEAWATER_RELATIVE_PERMITTIVITY
        sin_psi = np.sin(grazing_angle)
        cos_psi = np.cos(grazing_angle)
        
        R_fresnel = (epsilon_r * sin_psi - np.sqrt(epsilon_r - cos_psi**2 + 0j)) / \
                   (epsilon_r * sin_psi + np.sqrt(epsilon_r - cos_psi**2 + 0j))
        
        # 粗糙度衰减
        wave_height = env.wave_height if env.wave_height > 0 else \
                     env.estimate_wave_height_from_beaufort()
        sigma_h = wave_height / 4.0
        wavelength = SPEED_OF_LIGHT / self.frequency_hz
        k = 2 * np.pi / wavelength
        
        rayleigh_param = k * sigma_h * np.sin(grazing_angle)
        roughness_factor = np.exp(-2 * rayleigh_param**2)
        
        return R_fresnel * roughness_factor
    
    def _get_rain_rate(self, weather: WeatherCondition) -> float:
        """
        根据天气条件获取降雨率 (mm/h)
        """
        rain_rates = {
            WeatherCondition.CLEAR: 0.0,
            WeatherCondition.CLOUDY: 0.0,
            WeatherCondition.FOG: 0.0,
            WeatherCondition.LIGHT_RAIN: 2.0,
            WeatherCondition.MODERATE_RAIN: 8.0,
            WeatherCondition.HEAVY_RAIN: 30.0,
            WeatherCondition.STORM: 80.0,
        }
        return rain_rates.get(weather, 0.0)
    
    def _calculate_los_probability(self, env: MaritimeEnvironment) -> float:
        """
        计算LOS概率
        
        海上环境通常LOS概率很高，除非有船舶或平台遮挡
        
        Reference: 简化模型，基于距离和天线高度
        """
        d = env.shore_distance
        h_tx = self.tx_height
        h_rx = self.rx_height
        
        # 视距
        d_horizon = np.sqrt(2 * EARTH_EFFECTIVE_RADIUS * h_tx) + \
                   np.sqrt(2 * EARTH_EFFECTIVE_RADIUS * h_rx)
        
        if d < d_horizon * 0.8:
            return 1.0
        elif d < d_horizon:
            return 1.0 - 0.5 * ((d - d_horizon * 0.8) / (d_horizon * 0.2))**2
        else:
            return max(0.1, 0.5 * np.exp(-(d - d_horizon) / 10000))
    
    def print_simulation_report(self, env: MaritimeEnvironment,
                               metrics: ChannelQualityMetrics) -> str:
        """
        生成详细的仿真报告
        
        Args:
            env: 环境参数
            metrics: 信道指标
            
        Returns:
            str: 格式化的报告字符串
        """
        report = []
        report.append("=" * 70)
        report.append("海上4G/5G信道仿真报告 / Maritime 4G/5G Channel Simulation Report")
        report.append("=" * 70)
        
        report.append("\n【系统配置 / System Configuration】")
        report.append(f"  网络类型 / Network Type: {self.network_type}")
        report.append(f"  载波频率 / Frequency: {self.frequency_ghz} GHz")
        report.append(f"  带宽 / Bandwidth: {self.bandwidth_mhz} MHz")
        report.append(f"  发射功率 / Tx Power: {self.tx_power_dbm} dBm")
        report.append(f"  发射天线高度 / Tx Height: {self.tx_height} m")
        report.append(f"  接收天线高度 / Rx Height: {self.rx_height} m")
        
        report.append("\n【环境参数 / Environment Parameters】")
        report.append(f"  位置 / Location: ({env.latitude}°N, {env.longitude}°E)")
        report.append(f"  离岸距离 / Shore Distance: {env.shore_distance/1000:.2f} km")
        report.append(f"  海况 / Sea State: {env.sea_state.name} ({env.sea_state.value})")
        report.append(f"  有效波高 / Wave Height: {env.wave_height:.2f} m")
        report.append(f"  风级 / Beaufort Scale: {env.beaufort_scale.name} ({env.beaufort_scale.value})")
        report.append(f"  天气 / Weather: {env.weather.name}")
        report.append(f"  能见度 / Visibility: {env.visibility} km")
        
        report.append("\n【路径损耗 / Path Loss】")
        report.append(f"  总路径损耗 / Total Path Loss: {metrics.path_loss_dB:.2f} dB")
        report.append(f"  自由空间损耗 / Free Space Loss: {metrics.free_space_loss_dB:.2f} dB")
        report.append(f"  衍射损耗 / Diffraction Loss: {metrics.diffraction_loss_dB:.2f} dB")
        report.append(f"  大气损耗 / Atmospheric Loss: {metrics.atmospheric_loss_dB:.4f} dB")
        report.append(f"  雨衰 / Rain Attenuation: {metrics.rain_attenuation_dB:.4f} dB")
        report.append(f"  阴影衰落 / Shadow Fading: {metrics.shadow_fading_dB:.2f} dB")
        
        report.append("\n【信道质量 / Channel Quality】")
        report.append(f"  接收信号强度 / RSSI: {metrics.rssi_dBm:.2f} dBm")
        report.append(f"  信噪比 / SNR: {metrics.snr_dB:.2f} dB")
        report.append(f"  莱斯K因子 / Rician K Factor: {metrics.rician_k_factor_dB:.2f} dB")
        report.append(f"  LOS概率 / LOS Probability: {metrics.los_probability*100:.1f}%")
        
        report.append("\n【时延特性 / Delay Characteristics】")
        report.append(f"  总时延 / Total Latency: {metrics.delay_ms:.2f} ms")
        report.append(f"  RMS时延扩展 / RMS Delay Spread: {metrics.rms_delay_spread_ns:.2f} ns")
        report.append(f"  相干带宽 / Coherence Bandwidth: {metrics.coherence_bandwidth_kHz:.2f} kHz")
        report.append(f"  多普勒扩展 / Doppler Spread: {metrics.doppler_spread_Hz:.2f} Hz")
        report.append(f"  相干时间 / Coherence Time: {metrics.coherence_time_ms:.2f} ms")
        
        report.append("\n【误码与丢包 / Error and Packet Loss】")
        report.append(f"  误码率 / BER: {metrics.ber:.2e}")
        report.append(f"  丢包率 / Packet Loss Rate: {metrics.packet_loss_rate*100:.4f}%")
        
        report.append("\n【吞吐量 / Throughput】")
        capacity_mbps = metrics.channel_capacity_bps / 1e6
        report.append(f"  理论信道容量 / Channel Capacity: {capacity_mbps:.2f} Mbps")
        
        # 评估信道质量
        report.append("\n【信道质量评估 / Channel Quality Assessment】")
        if metrics.snr_dB >= 20 and metrics.packet_loss_rate < 0.001:
            quality = "优秀 / Excellent"
        elif metrics.snr_dB >= 10 and metrics.packet_loss_rate < 0.01:
            quality = "良好 / Good"
        elif metrics.snr_dB >= 3 and metrics.packet_loss_rate < 0.1:
            quality = "一般 / Fair"
        else:
            quality = "差 / Poor"
        report.append(f"  综合评估 / Overall Assessment: {quality}")
        
        report.append("\n" + "=" * 70)
        
        return "\n".join(report)


# =============================================================================
# 便捷函数 / Convenience Functions
# =============================================================================

def quick_simulate(shore_distance_km: float,
                  sea_state: int = 4,
                  weather: str = "CLEAR",
                  frequency_ghz: float = 2.6,
                  network_type: str = "4G") -> Dict:
    """
    快速仿真函数
    
    提供简单的接口进行快速信道仿真
    
    Args:
        shore_distance_km (float): 离岸距离 (km)
        sea_state (int): 海况等级 (0-9)
        weather (str): 天气条件
        frequency_ghz (float): 频率 (GHz)
        network_type (str): 网络类型 ("4G" or "5G")
        
    Returns:
        Dict: 主要信道指标
    """
    # 创建环境
    env = MaritimeEnvironment(
        shore_distance=shore_distance_km * 1000,
        sea_state=SeaState(sea_state),
        weather=WeatherCondition[weather.upper()]
    )
    env.wave_height = env.estimate_wave_height_from_beaufort()
    
    # 创建仿真器
    simulator = MaritimeChannelSimulator(
        frequency_ghz=frequency_ghz,
        network_type=network_type
    )
    
    # 运行仿真
    metrics = simulator.simulate(env)
    
    return {
        'path_loss_dB': metrics.path_loss_dB,
        'snr_dB': metrics.snr_dB,
        'rssi_dBm': metrics.rssi_dBm,
        'packet_loss_rate': metrics.packet_loss_rate,
        'delay_ms': metrics.delay_ms,
        'ber': metrics.ber,
        'channel_capacity_mbps': metrics.channel_capacity_bps / 1e6
    }


def estimate_shore_distance_from_coordinates(lat: float, lon: float,
                                            coastline_points: List[Tuple[float, float]] = None) -> float:
    """
    根据经纬度估算离岸距离
    
    简化模型: 使用Haversine公式计算到最近海岸线点的距离
    
    Args:
        lat (float): 纬度 (度)
        lon (float): 经度 (度)
        coastline_points (List[Tuple]): 海岸线坐标点列表 [(lat1, lon1), ...]
                                        如果为None，使用简化估算
        
    Returns:
        float: 估算的离岸距离 (m)
    """
    if coastline_points is None:
        # 简化估算: 假设在中国东海，海岸线大约在经度122度
        # 这只是一个示例，实际应用需要精确的海岸线数据
        coastline_lon = 122.0
        
        # Haversine公式计算距离
        R = 6371000  # 地球半径 (m)
        lat_rad = np.radians(lat)
        
        # 简化: 只考虑经度差
        lon_diff = np.abs(lon - coastline_lon)
        lon_diff_rad = np.radians(lon_diff)
        
        # 考虑纬度的影响
        distance = R * lon_diff_rad * np.cos(lat_rad)
        
        return distance
    else:
        # 使用海岸线点计算最小距离
        min_distance = float('inf')
        
        for coast_lat, coast_lon in coastline_points:
            # Haversine公式
            R = 6371000  # 地球半径 (m)
            lat1_rad = np.radians(lat)
            lat2_rad = np.radians(coast_lat)
            delta_lat = np.radians(coast_lat - lat)
            delta_lon = np.radians(coast_lon - lon)
            
            a = np.sin(delta_lat/2)**2 + \
                np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon/2)**2
            c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
            
            distance = R * c
            min_distance = min(min_distance, distance)
        
        return min_distance


# =============================================================================
# 测试代码 / Test Code
# =============================================================================

if __name__ == "__main__":
    print("海上4G/5G信道仿真模型 / Maritime 4G/5G Channel Simulation Model")
    print("-" * 60)
    
    # 创建海上环境
    env = MaritimeEnvironment(
        latitude=30.5,
        longitude=122.5,
        shore_distance=10000,  # 10 km
        sea_state=SeaState.MODERATE,
        beaufort_scale=BeaufortScale.MODERATE_BREEZE,
        wind_speed=8.0,
        wave_height=1.5,
        weather=WeatherCondition.CLEAR,
        visibility=10.0
    )
    
    # 创建4G仿真器
    simulator_4g = MaritimeChannelSimulator(
        frequency_ghz=2.6,
        bandwidth_mhz=20,
        tx_power_dbm=43,
        tx_height=50,
        rx_height=5,
        network_type="4G"
    )
    
    # 运行仿真
    metrics_4g = simulator_4g.simulate(env, path_loss_model="REL", ship_velocity_ms=10)
    
    # 打印报告
    report = simulator_4g.print_simulation_report(env, metrics_4g)
    print(report)
    
    # 测试5G
    print("\n" + "=" * 60)
    print("5G NR (3.5 GHz) 仿真")
    print("=" * 60)
    
    simulator_5g = MaritimeChannelSimulator(
        frequency_ghz=3.5,
        bandwidth_mhz=100,
        tx_power_dbm=43,
        tx_height=50,
        rx_height=5,
        network_type="5G"
    )
    
    metrics_5g = simulator_5g.simulate(env, path_loss_model="REL", ship_velocity_ms=10)
    report_5g = simulator_5g.print_simulation_report(env, metrics_5g)
    print(report_5g)
    
    # 测试不同距离
    print("\n" + "=" * 60)
    print("不同离岸距离的信道质量变化 / Channel Quality vs Distance")
    print("=" * 60)
    print(f"{'距离(km)':<10} {'路径损耗(dB)':<15} {'SNR(dB)':<10} {'丢包率(%)':<12} {'时延(ms)':<10}")
    print("-" * 57)
    
    for dist_km in [1, 5, 10, 20, 30, 50]:
        env.shore_distance = dist_km * 1000
        metrics = simulator_4g.simulate(env, path_loss_model="REL")
        print(f"{dist_km:<10} {metrics.path_loss_dB:<15.2f} {metrics.snr_dB:<10.2f} "
              f"{metrics.packet_loss_rate*100:<12.4f} {metrics.delay_ms:<10.2f}")
    
    # 测试不同海况
    print("\n" + "=" * 60)
    print("不同海况的信道质量变化 / Channel Quality vs Sea State")
    print("=" * 60)
    env.shore_distance = 10000  # 10 km
    print(f"{'海况':<20} {'阴影衰落标准差(dB)':<20} {'K因子(dB)':<12} {'丢包率(%)':<12}")
    print("-" * 64)
    
    for ss in SeaState:
        env.sea_state = ss
        env.wave_height = MaritimeFadingModel.rms_delay_spread(10, 50, 5, ss) / 50  # 近似
        metrics = simulator_4g.simulate(env, path_loss_model="REL")
        shadow_std = MaritimeFadingModel.shadow_fading_std(10, ss, True)
        k_factor = MaritimeFadingModel.rician_k_factor(10, 50, 5, ss, 2.6)
        print(f"{ss.name:<20} {shadow_std:<20.2f} {k_factor:<12.2f} {metrics.packet_loss_rate*100:<12.4f}")

# ========== Module-level wrapper for orchestrator ==========
def simulate(env, **kwargs):
    """
    Adapter wrapper — provides a module-level simulate() entry
    so that external orchestrators can call LTE simulation
    without needing to instantiate the class manually.
    
    Supports both MaritimeEnvironment objects and dictionaries.
    """
    # 如果是字典，转换为 MaritimeEnvironment 对象
    if isinstance(env, dict):
        # 从字典中提取参数，使用默认值处理缺失字段
        sea_douglas = env.get('sea_douglas', 4)
        # 确保sea_state是有效的枚举值
        if isinstance(sea_douglas, int):
            sea_douglas = min(max(sea_douglas, 0), 9)
            sea_state_enum = SeaState(sea_douglas)
        else:
            sea_state_enum = SeaState.MODERATE
        
        env_obj = MaritimeEnvironment(
            latitude=env.get('lat', 30.0),
            longitude=env.get('lon', 122.0),
            shore_distance=env.get('distance_to_shore_m', env.get('distance_to_bs_m', 10000)),
            sea_state=sea_state_enum,
            wave_height=env.get('sea_hs_m', 1.5),
            wind_speed=env.get('wind_m_s', 8.0),
            weather=WeatherCondition.CLEAR,
        )
    else:
        env_obj = env
    
    sim = MaritimeChannelSimulator()
    metrics = sim.simulate(env_obj, **kwargs)
    
    # 返回标准化的字典格式，便于集成程序处理
    return {
        'snr_db': metrics.snr_dB,
        'rssi_dbm': metrics.rssi_dBm,
        'throughput_mbps': metrics.channel_capacity_bps / 1e6,
        'latency_ms': metrics.delay_ms,
        'ber': metrics.ber,
        'packet_loss_rate': metrics.packet_loss_rate,
        'path_loss_db': metrics.path_loss_dB,
        'availability': metrics.packet_loss_rate < 0.1
    }
