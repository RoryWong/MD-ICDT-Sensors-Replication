"""
海上卫星通信信道仿真模型 - 衰落模型
Maritime Satellite Communication Channel Simulation Model - Fading Models

本模块实现了海事卫星通信的衰落模型，包括:
- Loo模型 (阴影莱斯衰落)
- Lutz两态马尔可夫模型
- 海面反射多径模型
- NTN-TDL信道模型

参考文献:
---------
[1] C. Loo, "A statistical model for a land mobile satellite link," 
    IEEE Trans. Veh. Technol., vol. 34, pp. 122-127, 1985
[2] E. Lutz et al., "The land mobile satellite communication channel," 
    IEEE Trans. Veh. Technol., vol. 40, no. 2, pp. 375-386, 1991
[3] F.P. Fontán et al., "Statistical modeling of the LMS channel," 
    IEEE Trans. Veh. Technol., vol. 50, no. 6, pp. 1549-1567, 2001
[4] Y. Karasawa & T. Shiokawa, "Characteristics of L-band multipath 
    fading due to sea surface reflection," IEEE Trans. AP, vol. 32, 
    no. 6, pp. 618-623, 1984
[5] 3GPP TR 38.811 V15.4.0, Section 6.9 "Fast fading model"
[6] NASA Reference Publication 1274, "Propagation Effects for Land 
    Mobile Satellite Systems," Goldhirsh & Vogel, 1992

作者: Maritime Satellite Channel Simulator
版本: 1.0.0
"""

import numpy as np
from typing import Tuple, Optional, List
from dataclasses import dataclass
from enum import Enum
from scipy.special import i0  # 修正贝塞尔函数
from scipy.stats import rice, rayleigh, lognorm

from ..constants import (
    PhysicalConstants, 
    SEA_STATE_PARAMS,
    SEAWATER_PERMITTIVITY_L_BAND,
    NTN_TDL_MODELS
)


# =============================================================================
# 数据类和枚举定义 (Data Classes and Enums)
# =============================================================================

class FadingModel(Enum):
    """衰落模型类型"""
    LOO = "loo"
    LUTZ = "lutz"
    RICE = "rice"
    RAYLEIGH = "rayleigh"
    NTN_TDL = "ntn_tdl"


@dataclass
class LooParameters:
    """
    Loo模型参数
    
    Reference: C. Loo (1985), Table I
    
    Attributes:
        mu: 阴影分量均值 (线性)
        sigma: 阴影分量标准差 (线性)
        b0: 平均散射功率 (多径分量)
        description: 描述
    """
    mu: float
    sigma: float
    b0: float
    description: str = ""


@dataclass
class LutzParameters:
    """
    Lutz两态模型参数
    
    Reference: E. Lutz et al. (1991), Table III
    
    Attributes:
        A: 好状态时间占比 (0-1)
        K_good_dB: 好状态莱斯K因子 [dB]
        mu_bad: 坏状态对数正态均值
        sigma_bad: 坏状态对数正态标准差 [dB]
        D_good: 好状态平均持续时间 [秒]
        D_bad: 坏状态平均持续时间 [秒]
    """
    A: float
    K_good_dB: float
    mu_bad: float
    sigma_bad: float
    D_good: float = 10.0
    D_bad: float = 2.0


@dataclass
class FadingSample:
    """
    衰落采样结果
    
    Attributes:
        amplitude: 信号幅度 (线性)
        amplitude_dB: 信号幅度 [dB]
        phase_rad: 相位 [rad]
        state: 状态 (用于Lutz模型)
    """
    amplitude: float
    amplitude_dB: float
    phase_rad: float
    state: str = "good"


# =============================================================================
# 预定义参数 (Predefined Parameters)
# =============================================================================

# Loo模型参数 - 海事环境
# Reference: NASA Ref. Publication 1274, Table 5.1
LOO_MARITIME_PARAMS = {
    "light_shadowing": LooParameters(
        mu=0.977,       # -0.1 dB
        sigma=0.115,    # 0.5 dB  
        b0=0.1,         # -10 dB多径功率
        description="轻度阴影 (开阔海域)"
    ),
    "moderate_shadowing": LooParameters(
        mu=0.891,       # -1.0 dB
        sigma=0.347,    # 1.5 dB
        b0=0.158,       # -8 dB多径功率
        description="中度阴影 (有上层建筑遮挡)"
    ),
    "heavy_shadowing": LooParameters(
        mu=0.708,       # -3.0 dB
        sigma=0.708,    # 3.0 dB
        b0=0.316,       # -5 dB多径功率
        description="重度阴影 (严重遮挡)"
    ),
}

# Lutz模型参数 - 海事环境
# Reference: E. Lutz et al. (1991), adapted for maritime
LUTZ_MARITIME_PARAMS = {
    "open_sea": LutzParameters(
        A=0.95,         # 95%时间为好状态
        K_good_dB=15.0, # 强LOS
        mu_bad=-2.0,
        sigma_bad=3.0,
        D_good=30.0,
        D_bad=2.0
    ),
    "coastal": LutzParameters(
        A=0.85,
        K_good_dB=10.0,
        mu_bad=-3.0,
        sigma_bad=4.0,
        D_good=15.0,
        D_bad=3.0
    ),
    "port": LutzParameters(
        A=0.70,
        K_good_dB=6.0,
        mu_bad=-4.0,
        sigma_bad=5.0,
        D_good=8.0,
        D_bad=5.0
    ),
}


# =============================================================================
# Loo衰落模型 (Loo Fading Model)
# =============================================================================

class LooFadingModel:
    """
    Loo衰落模型
    
    Loo模型将卫星信道建模为阴影莱斯衰落:
    - 直射分量受对数正态阴影影响
    - 多径分量服从瑞利分布
    
    Reference:
        C. Loo, "A statistical model for a land mobile satellite link,"
        IEEE Trans. Veh. Technol., vol. 34, pp. 122-127, 1985
    
    信号模型:
        r(t) = A(t)·exp(jφ_0) + ∑ aᵢ·exp(jφᵢ)
        
        其中 A(t) 服从对数正态分布 (阴影)
             ∑部分服从复高斯分布 (多径)
    
    PDF公式:
        p(r) = ∫₀^∞ (r/b₀)·exp(-(r²+z²)/(2b₀))·I₀(rz/b₀)·
               (1/(z·σ·√(2π)))·exp(-(ln(z)-μ)²/(2σ²)) dz
    """
    
    def __init__(self, params: LooParameters, seed: Optional[int] = None):
        """
        初始化Loo模型
        
        Args:
            params: Loo模型参数
            seed: 随机数种子
        """
        self.params = params
        self.rng = np.random.default_rng(seed)
        
        # 转换参数为对数域
        self.mu_ln = np.log(params.mu)
        self.sigma_ln = params.sigma
        
    def generate_sample(self) -> FadingSample:
        """
        生成单个衰落样本
        
        Returns:
            FadingSample 衰落样本
        """
        # 1. 生成阴影分量 (对数正态)
        # z = exp(N(μ_ln, σ_ln²))
        z = self.rng.lognormal(self.mu_ln, self.sigma_ln)
        
        # 2. 生成多径分量 (复高斯)
        # 实部和虚部独立高斯
        mp_i = self.rng.normal(0, np.sqrt(self.params.b0 / 2))
        mp_q = self.rng.normal(0, np.sqrt(self.params.b0 / 2))
        
        # 3. 合成信号
        # r = |z·exp(jφ₀) + (mp_i + j·mp_q)|
        # 假设直射分量相位为0
        total_i = z + mp_i
        total_q = mp_q
        
        amplitude = np.sqrt(total_i**2 + total_q**2)
        phase = np.arctan2(total_q, total_i)
        
        amplitude_dB = 20 * np.log10(amplitude) if amplitude > 0 else -100
        
        return FadingSample(
            amplitude=amplitude,
            amplitude_dB=amplitude_dB,
            phase_rad=phase
        )
    
    def generate_time_series(
        self, 
        duration_s: float, 
        sample_rate_hz: float,
        doppler_hz: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        生成衰落时间序列
        
        使用Jake's模型生成时间相关的衰落。
        
        Reference:
            W.C. Jakes (1974), Microwave Mobile Communications
        
        Args:
            duration_s: 持续时间 [秒]
            sample_rate_hz: 采样率 [Hz]
            doppler_hz: 最大多普勒频率 [Hz]
            
        Returns:
            (时间, 幅度dB, 相位rad)
        """
        n_samples = int(duration_s * sample_rate_hz)
        t = np.arange(n_samples) / sample_rate_hz
        
        # 生成时间相关的阴影分量
        # 使用低通滤波的高斯过程
        shadow_bandwidth = 0.1  # Hz, 阴影相关带宽
        shadow_noise = self.rng.normal(0, 1, n_samples)
        
        # 简单低通滤波
        from scipy.ndimage import gaussian_filter1d
        shadow_filter_width = int(sample_rate_hz / shadow_bandwidth / 4)
        shadow_filtered = gaussian_filter1d(shadow_noise, shadow_filter_width)
        shadow_filtered = shadow_filtered / np.std(shadow_filtered)  # 归一化
        
        # 转换为对数正态
        z = np.exp(self.mu_ln + self.sigma_ln * shadow_filtered)
        
        # 生成多径分量 (Jake's model)
        N_paths = 16  # 散射路径数
        phases = self.rng.uniform(0, 2*np.pi, N_paths)
        mp_i = np.zeros(n_samples)
        mp_q = np.zeros(n_samples)
        
        for n in range(N_paths):
            alpha_n = 2 * np.pi * n / N_paths
            f_n = doppler_hz * np.cos(alpha_n)
            mp_i += np.cos(2 * np.pi * f_n * t + phases[n])
            mp_q += np.sin(2 * np.pi * f_n * t + phases[n])
        
        mp_i = mp_i / np.sqrt(N_paths) * np.sqrt(self.params.b0)
        mp_q = mp_q / np.sqrt(N_paths) * np.sqrt(self.params.b0)
        
        # 合成
        total_i = z + mp_i
        total_q = mp_q
        
        amplitude = np.sqrt(total_i**2 + total_q**2)
        amplitude_dB = 20 * np.log10(np.maximum(amplitude, 1e-10))
        phase = np.arctan2(total_q, total_i)
        
        return t, amplitude_dB, phase


# =============================================================================
# Lutz两态马尔可夫模型 (Lutz Two-State Model)
# =============================================================================

class LutzFadingModel:
    """
    Lutz两态马尔可夫衰落模型
    
    将信道建模为两种状态:
    - 好状态 (Good/LOS): 莱斯衰落
    - 坏状态 (Bad/Shadow): Suzuki衰落 (瑞利×对数正态)
    
    状态切换服从马尔可夫过程。
    
    Reference:
        E. Lutz et al., "The land mobile satellite communication channel,"
        IEEE Trans. Veh. Technol., vol. 40, no. 2, pp. 375-386, 1991
    
    模型:
        p(r) = A·p_Rice(r) + (1-A)·p_Suzuki(r)
    """
    
    def __init__(self, params: LutzParameters, seed: Optional[int] = None):
        """
        初始化Lutz模型
        
        Args:
            params: Lutz模型参数
            seed: 随机数种子
        """
        self.params = params
        self.rng = np.random.default_rng(seed)
        self.current_state = "good"  # 初始状态
        self.time_in_state = 0.0
        
        # 转换K因子
        self.K_good = 10 ** (params.K_good_dB / 10)
        
        # 状态转移概率
        # P(good->bad) = 1/D_good, P(bad->good) = 1/D_bad
        self.p_good_to_bad = 1.0 / params.D_good
        self.p_bad_to_good = 1.0 / params.D_bad
        
    def _update_state(self, time_step: float):
        """更新马尔可夫状态"""
        if self.current_state == "good":
            if self.rng.random() < self.p_good_to_bad * time_step:
                self.current_state = "bad"
                self.time_in_state = 0.0
        else:
            if self.rng.random() < self.p_bad_to_good * time_step:
                self.current_state = "good"
                self.time_in_state = 0.0
        
        self.time_in_state += time_step
    
    def _generate_rice_sample(self) -> float:
        """生成莱斯分布样本"""
        # 莱斯分布: r = |√(2K/(K+1)) + √(1/(K+1))·CN(0,1)|
        K = self.K_good
        s = np.sqrt(K / (K + 1))  # LOS分量
        sigma = np.sqrt(1 / (2 * (K + 1)))  # 散射分量
        
        x = s + self.rng.normal(0, sigma)
        y = self.rng.normal(0, sigma)
        
        return np.sqrt(x**2 + y**2)
    
    def _generate_suzuki_sample(self) -> float:
        """生成Suzuki分布样本 (瑞利×对数正态)"""
        # 对数正态阴影
        shadow = self.rng.lognormal(self.params.mu_bad, self.params.sigma_bad)
        
        # 瑞利衰落
        rayleigh_sample = self.rng.rayleigh(1.0)
        
        return shadow * rayleigh_sample
    
    def generate_sample(self, time_step: float = 0.01) -> FadingSample:
        """
        生成单个衰落样本
        
        Args:
            time_step: 时间步长 [秒]
            
        Returns:
            FadingSample 衰落样本
        """
        # 更新状态
        self._update_state(time_step)
        
        # 根据状态生成样本
        if self.current_state == "good":
            amplitude = self._generate_rice_sample()
        else:
            amplitude = self._generate_suzuki_sample()
        
        amplitude_dB = 20 * np.log10(amplitude) if amplitude > 0 else -100
        phase = self.rng.uniform(0, 2 * np.pi)
        
        return FadingSample(
            amplitude=amplitude,
            amplitude_dB=amplitude_dB,
            phase_rad=phase,
            state=self.current_state
        )
    
    def generate_time_series(
        self, 
        duration_s: float, 
        sample_rate_hz: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        生成衰落时间序列
        
        Args:
            duration_s: 持续时间 [秒]
            sample_rate_hz: 采样率 [Hz]
            
        Returns:
            (时间, 幅度dB, 状态数组)
        """
        n_samples = int(duration_s * sample_rate_hz)
        time_step = 1.0 / sample_rate_hz
        
        t = np.arange(n_samples) / sample_rate_hz
        amplitude_dB = np.zeros(n_samples)
        states = np.zeros(n_samples)  # 0=good, 1=bad
        
        # 重置状态
        self.current_state = "good" if self.rng.random() < self.params.A else "bad"
        
        for i in range(n_samples):
            sample = self.generate_sample(time_step)
            amplitude_dB[i] = sample.amplitude_dB
            states[i] = 0 if sample.state == "good" else 1
        
        return t, amplitude_dB, states


# =============================================================================
# 海面反射模型 (Sea Surface Reflection)
# =============================================================================

def calculate_fresnel_reflection(
    grazing_angle_deg: float,
    epsilon_r: complex,
    polarization: str = "H"
) -> complex:
    """
    计算菲涅尔反射系数
    
    Reference:
        Y. Karasawa & T. Shiokawa (1984)
        "Characteristics of L-band multipath fading due to sea surface reflection"
        IEEE Trans. AP, vol. 32, no. 6, pp. 618-623
    
    公式:
        水平极化: Γ_H = (sin(ψ) - √(ε_r - cos²(ψ))) / (sin(ψ) + √(ε_r - cos²(ψ)))
        垂直极化: Γ_V = (ε_r·sin(ψ) - √(ε_r - cos²(ψ))) / (ε_r·sin(ψ) + √(ε_r - cos²(ψ)))
        
    其中 ψ = 掠射角 (与海面的夹角)
    
    Args:
        grazing_angle_deg: 掠射角 [度] (与海面的夹角,等于仰角)
        epsilon_r: 海水相对介电常数 (复数)
        polarization: 极化方式 ("H"=水平, "V"=垂直)
        
    Returns:
        复反射系数 Γ
    """
    psi = np.radians(grazing_angle_deg)
    
    sin_psi = np.sin(psi)
    cos_psi = np.cos(psi)
    
    sqrt_term = np.sqrt(epsilon_r - cos_psi**2)
    
    if polarization.upper() == "H":
        gamma = (sin_psi - sqrt_term) / (sin_psi + sqrt_term)
    else:  # "V"
        gamma = (epsilon_r * sin_psi - sqrt_term) / (epsilon_r * sin_psi + sqrt_term)
    
    return gamma


def calculate_roughness_factor(
    sigma_h: float,
    grazing_angle_deg: float,
    wavelength: float
) -> float:
    """
    计算海面粗糙度因子
    
    使用Ament模型修正反射系数。
    
    Reference:
        Ament, W.S. (1953), "Toward a theory of reflection by a rough surface"
        Karasawa & Shiokawa (1984), Equation (6)
    
    公式:
        ρ_s = exp(-2·(2π·σ_h·sin(ψ)/λ)²)
        
    Rayleigh粗糙度判据:
        σ_h·sin(ψ) < λ/8 → 镜面反射主导
        σ_h·sin(ψ) > λ/8 → 漫反射主导
    
    Args:
        sigma_h: RMS波高 [m] (σ_h ≈ H_s/4)
        grazing_angle_deg: 掠射角 [度]
        wavelength: 波长 [m]
        
    Returns:
        粗糙度因子 ρ_s (0-1)
    """
    psi = np.radians(grazing_angle_deg)
    
    # Rayleigh参数
    g = 2 * np.pi * sigma_h * np.sin(psi) / wavelength
    
    # 粗糙度因子
    rho_s = np.exp(-2 * g**2)
    
    return rho_s


def calculate_sea_reflection_multipath(
    elevation_deg: float,
    frequency_hz: float,
    sea_state: int,
    antenna_height_m: float = 10.0,
    polarization: str = "RHCP"
) -> Tuple[float, float]:
    """
    计算海面反射引起的多径
    
    Reference:
        Karasawa & Shiokawa (1984)
        NASA Ref. Publication 1274, Chapter 5
    
    多径功率比:
        D/M = |Γ·ρ_s|² 
        
    对于圆极化,需要考虑极化旋转效应。
    
    Args:
        elevation_deg: 仰角 [度]
        frequency_hz: 频率 [Hz]
        sea_state: 道格拉斯海况等级 (0-9)
        antenna_height_m: 天线高度 [m]
        polarization: 极化方式 ("RHCP", "LHCP", "H", "V")
        
    Returns:
        (多径功率比_dB, 多径时延_ns)
    """
    wavelength = PhysicalConstants.C / frequency_hz
    
    # 获取海况参数
    if sea_state in SEA_STATE_PARAMS:
        sea_params = SEA_STATE_PARAMS[sea_state]
        sigma_h = sea_params.sigma_h
    else:
        sigma_h = 0.1  # 默认平静海面
    
    # 海水介电常数
    # 使用预定义值或计算
    if frequency_hz < 3e9:  # L/S波段
        epsilon_r = SEAWATER_PERMITTIVITY_L_BAND
    else:
        # Ku/Ka波段 (简化)
        epsilon_r = complex(50, -40)
    
    # 菲涅尔反射系数
    if polarization in ["RHCP", "LHCP"]:
        # 圆极化: 平均水平和垂直
        gamma_h = calculate_fresnel_reflection(elevation_deg, epsilon_r, "H")
        gamma_v = calculate_fresnel_reflection(elevation_deg, epsilon_r, "V")
        gamma = (gamma_h + gamma_v) / 2
    else:
        gamma = calculate_fresnel_reflection(elevation_deg, epsilon_r, polarization)
    
    # 粗糙度因子
    rho_s = calculate_roughness_factor(sigma_h, elevation_deg, wavelength)
    
    # 有效反射系数
    gamma_eff = gamma * rho_s
    
    # 多径功率比 (相对于直射)
    mp_power_ratio = abs(gamma_eff)**2
    mp_power_ratio_dB = 10 * np.log10(mp_power_ratio) if mp_power_ratio > 0 else -100
    
    # 多径时延
    # Δτ ≈ 2·h·sin(El) / c
    el_rad = np.radians(elevation_deg)
    mp_delay_s = 2 * antenna_height_m * np.sin(el_rad) / PhysicalConstants.C
    mp_delay_ns = mp_delay_s * 1e9
    
    return mp_power_ratio_dB, mp_delay_ns


# =============================================================================
# 莱斯和瑞利衰落 (Rice and Rayleigh Fading)
# =============================================================================

def generate_rice_fading(
    K_dB: float,
    n_samples: int,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    生成莱斯衰落样本
    
    Reference:
        Standard Rice distribution
        3GPP TR 38.811 Section 6.9
    
    Args:
        K_dB: 莱斯K因子 [dB]
        n_samples: 样本数
        seed: 随机数种子
        
    Returns:
        衰落幅度数组 [dB]
    """
    rng = np.random.default_rng(seed)
    K = 10 ** (K_dB / 10)
    
    # 莱斯分布参数
    nu = np.sqrt(K / (K + 1))  # 非中心参数
    sigma = np.sqrt(1 / (2 * (K + 1)))  # 标准差
    
    # 生成复高斯
    x = nu + rng.normal(0, sigma, n_samples)
    y = rng.normal(0, sigma, n_samples)
    
    amplitude = np.sqrt(x**2 + y**2)
    amplitude_dB = 20 * np.log10(amplitude)
    
    return amplitude_dB


def generate_rayleigh_fading(
    n_samples: int,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    生成瑞利衰落样本
    
    Args:
        n_samples: 样本数
        seed: 随机数种子
        
    Returns:
        衰落幅度数组 [dB]
    """
    rng = np.random.default_rng(seed)
    
    amplitude = rng.rayleigh(1.0, n_samples)
    amplitude_dB = 20 * np.log10(amplitude)
    
    return amplitude_dB


# =============================================================================
# NTN-TDL信道模型 (NTN Tapped Delay Line)
# =============================================================================

@dataclass
class TDLTap:
    """TDL抽头"""
    delay_s: float
    power_linear: float
    is_los: bool = False
    K_factor_dB: float = 0.0


def generate_ntn_tdl_channel(
    model_name: str,
    delay_spread_s: float,
    duration_s: float,
    sample_rate_hz: float,
    doppler_hz: float = 10.0,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    生成NTN-TDL信道响应
    
    Reference:
        3GPP TR 38.811 V15.4.0, Section 6.9.2
        
    NTN-TDL模型是针对非地面网络的时延线模型,
    包含LOS径和多个散射径。
    
    Args:
        model_name: 模型名称 ("NTN-TDL-A", "NTN-TDL-C", etc.)
        delay_spread_s: 时延扩展 [秒]
        duration_s: 持续时间 [秒]
        sample_rate_hz: 采样率 [Hz]
        doppler_hz: 最大多普勒频率 [Hz]
        seed: 随机数种子
        
    Returns:
        (时间数组, 信道增益dB数组)
    """
    rng = np.random.default_rng(seed)
    
    # 获取模型参数
    if model_name not in NTN_TDL_MODELS:
        model_name = "NTN-TDL-C"  # 默认
    
    model = NTN_TDL_MODELS[model_name]
    
    n_samples = int(duration_s * sample_rate_hz)
    t = np.arange(n_samples) / sample_rate_hz
    
    # 生成各抽头的衰落
    n_taps = len(model.delays_normalized)
    channel_response = np.zeros(n_samples, dtype=complex)
    
    for i in range(n_taps):
        delay = model.delays_normalized[i] * delay_spread_s
        power_dB = model.powers_dB[i]
        power_linear = 10 ** (power_dB / 10)
        
        # 第一径是否为LOS
        if i == 0 and model.K_factor_dB != float('inf'):
            # LOS径: 莱斯衰落
            K = 10 ** (model.K_factor_dB / 10)
            nu = np.sqrt(K / (K + 1) * power_linear)
            sigma = np.sqrt(power_linear / (2 * (K + 1)))
        else:
            # NLOS径: 瑞利衰落
            nu = 0
            sigma = np.sqrt(power_linear / 2)
        
        # Jake's模型生成时变衰落
        N_paths = 8
        phases = rng.uniform(0, 2*np.pi, N_paths)
        tap_i = np.ones(n_samples) * nu
        tap_q = np.zeros(n_samples)
        
        for n in range(N_paths):
            alpha_n = 2 * np.pi * n / N_paths
            f_n = doppler_hz * np.cos(alpha_n)
            tap_i += sigma * np.cos(2 * np.pi * f_n * t + phases[n])
            tap_q += sigma * np.sin(2 * np.pi * f_n * t + phases[n])
        
        tap_i /= np.sqrt(N_paths / 2)
        tap_q /= np.sqrt(N_paths / 2)
        
        channel_response += (tap_i + 1j * tap_q)
    
    channel_gain_dB = 20 * np.log10(np.abs(channel_response))
    
    return t, channel_gain_dB


# =============================================================================
# 综合衰落模型选择 (Fading Model Factory)
# =============================================================================

def create_fading_model(
    model_type: FadingModel,
    environment: str = "open_sea",
    seed: Optional[int] = None
):
    """
    创建衰落模型实例
    
    Args:
        model_type: 模型类型
        environment: 环境类型
        seed: 随机数种子
        
    Returns:
        衰落模型实例
    """
    if model_type == FadingModel.LOO:
        if environment in LOO_MARITIME_PARAMS:
            params = LOO_MARITIME_PARAMS[environment]
        else:
            params = LOO_MARITIME_PARAMS["light_shadowing"]
        return LooFadingModel(params, seed)
    
    elif model_type == FadingModel.LUTZ:
        if environment in LUTZ_MARITIME_PARAMS:
            params = LUTZ_MARITIME_PARAMS[environment]
        else:
            params = LUTZ_MARITIME_PARAMS["open_sea"]
        return LutzFadingModel(params, seed)
    
    else:
        raise ValueError(f"Unsupported fading model: {model_type}")
