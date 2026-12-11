"""
海上卫星通信信道仿真模型 - 天线模型
Maritime Satellite Communication Channel Simulation Model - Antenna Models

本模块实现了海事卫星通信的天线模型，包括:
- 抛物面天线 (VSAT)
- 相控阵天线
- 全向天线
- 指向误差损耗

参考文献:
---------
[1] ITU-R S.580-6 (2004): Radiation diagrams for use as design objectives 
    for antennas of earth stations operating with geostationary satellites
[2] ITU-R S.465-6 (2010): Reference radiation pattern for earth station 
    antennas in the fixed-satellite service
[3] Balanis, C.A. (2016). Antenna Theory: Analysis and Design, 4th Ed.
[4] 3GPP TR 38.811, Section 6.8 "Antenna modelling"

作者: Maritime Satellite Channel Simulator
版本: 1.0.0
"""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass
from enum import Enum

from ..constants import PhysicalConstants


# =============================================================================
# 天线类型定义 (Antenna Types)
# =============================================================================

class AntennaType(Enum):
    """天线类型"""
    PARABOLIC = "parabolic"      # 抛物面天线
    PHASED_ARRAY = "phased_array"  # 相控阵天线
    OMNIDIRECTIONAL = "omni"     # 全向天线
    HELIX = "helix"              # 螺旋天线


@dataclass
class AntennaParameters:
    """
    天线参数
    
    Attributes:
        antenna_type: 天线类型
        diameter: 口径 [m] (抛物面)
        efficiency: 效率 (0-1)
        frequency_hz: 工作频率 [Hz]
        gain_dbi: 增益 [dBi]
        beamwidth_deg: 3dB波束宽度 [度]
        polarization: 极化方式
    """
    antenna_type: AntennaType
    diameter: float = 0.0
    efficiency: float = 0.55
    frequency_hz: float = 1.5e9
    gain_dbi: float = 0.0
    beamwidth_deg: float = 0.0
    polarization: str = "RHCP"
    
    def __post_init__(self):
        """初始化后计算派生参数"""
        if self.antenna_type == AntennaType.PARABOLIC and self.diameter > 0:
            if self.gain_dbi == 0:
                self.gain_dbi = calculate_parabolic_gain(
                    self.diameter, self.frequency_hz, self.efficiency
                )
            if self.beamwidth_deg == 0:
                self.beamwidth_deg = calculate_beamwidth(
                    self.diameter, self.frequency_hz
                )


# =============================================================================
# 抛物面天线 (Parabolic Antenna)
# =============================================================================

def calculate_parabolic_gain(
    diameter: float,
    frequency_hz: float,
    efficiency: float = 0.55
) -> float:
    """
    计算抛物面天线增益
    
    Reference:
        Balanis (2016), Chapter 15
        ITU-R S.580-6 (2004)
    
    公式:
        G = η · (π·D/λ)²
        G_dBi = 10·log10(η) + 20·log10(π·D/λ)
    
    典型效率:
        - 标准抛物面: 0.55-0.65
        - 高效馈源: 0.70-0.75
        - 偏馈天线: 0.60-0.70
    
    Args:
        diameter: 天线口径 [m]
        frequency_hz: 工作频率 [Hz]
        efficiency: 天线效率 (典型0.55)
        
    Returns:
        增益 [dBi]
    """
    wavelength = PhysicalConstants.C / frequency_hz
    
    # 线性增益
    gain_linear = efficiency * (np.pi * diameter / wavelength) ** 2
    
    # dBi
    gain_dBi = 10 * np.log10(gain_linear)
    
    return gain_dBi


def calculate_beamwidth(
    diameter: float,
    frequency_hz: float,
    k: float = 70.0
) -> float:
    """
    计算3dB波束宽度
    
    Reference:
        Balanis (2016), Chapter 15
        
    公式:
        θ_3dB ≈ k · λ/D [度]
        
    k值:
        - 均匀分布: 58°
        - 典型抛物面: 70°
        - 锥削分布: 75-80°
    
    Args:
        diameter: 天线口径 [m]
        frequency_hz: 工作频率 [Hz]
        k: 波束宽度系数 (典型70)
        
    Returns:
        3dB波束宽度 [度]
    """
    wavelength = PhysicalConstants.C / frequency_hz
    beamwidth = k * wavelength / diameter
    
    return beamwidth


def parabolic_antenna_pattern(
    theta_deg: float,
    diameter: float,
    frequency_hz: float,
    efficiency: float = 0.55
) -> float:
    """
    抛物面天线方向图
    
    Reference:
        ITU-R S.465-6 (2010), Reference pattern
        
    使用ITU-R S.465-6参考方向图:
        G(θ) = G_max - 2.5×10⁻³(D/λ·θ)² [dBi], θ < θ_m
        G(θ) = G_1 [dBi], θ_m ≤ θ < θ_r
        G(θ) = 29 - 25·log10(θ) [dBi], θ_r ≤ θ < 48°
        G(θ) = -13 [dBi], 48° ≤ θ < 180°
    
    Args:
        theta_deg: 偏轴角 [度]
        diameter: 天线口径 [m]
        frequency_hz: 工作频率 [Hz]
        efficiency: 效率
        
    Returns:
        方向性增益 [dBi]
    """
    wavelength = PhysicalConstants.C / frequency_hz
    D_lambda = diameter / wavelength
    
    G_max = calculate_parabolic_gain(diameter, frequency_hz, efficiency)
    
    theta = abs(theta_deg)
    
    # ITU-R S.465-6参考方向图
    G_1 = 2 + 15 * np.log10(D_lambda)
    theta_m = 20 * wavelength / diameter  # 主瓣边界
    theta_r = 15.85 * (D_lambda) ** (-0.6)
    
    if theta < theta_m:
        # 主瓣区域
        G = G_max - 2.5e-3 * (D_lambda * theta) ** 2
    elif theta < theta_r:
        G = G_1
    elif theta < 48:
        G = 29 - 25 * np.log10(theta)
    else:
        G = -13
    
    return G


# =============================================================================
# 相控阵天线 (Phased Array Antenna)
# =============================================================================

def calculate_phased_array_gain(
    n_elements: int,
    element_gain_dbi: float = 5.0,
    scan_angle_deg: float = 0.0
) -> float:
    """
    计算相控阵天线增益
    
    Reference:
        Balanis (2016), Chapter 6
        3GPP TR 38.811, Section 6.8.2
    
    公式:
        G_array = G_element + 10·log10(N) - L_scan
        
        L_scan ≈ 10·log10(cos^1.3(θ_scan))  扫描损耗
    
    Args:
        n_elements: 阵元数量
        element_gain_dbi: 单元增益 [dBi]
        scan_angle_deg: 扫描角 [度]
        
    Returns:
        阵列增益 [dBi]
    """
    # 阵列增益
    array_factor_dB = 10 * np.log10(n_elements)
    
    # 扫描损耗 (典型cos^1.3模型)
    scan_loss_dB = 10 * np.log10(
        np.cos(np.radians(scan_angle_deg)) ** 1.3
    ) if abs(scan_angle_deg) < 90 else -30
    
    total_gain = element_gain_dbi + array_factor_dB + scan_loss_dB
    
    return total_gain


def phased_array_pattern(
    theta_deg: float,
    n_elements: int,
    element_spacing_wavelengths: float = 0.5,
    scan_angle_deg: float = 0.0
) -> float:
    """
    相控阵天线方向图 (线阵)
    
    Reference:
        Balanis (2016), Chapter 6, Equation (6-18)
    
    阵因子公式:
        AF = sin(N·ψ/2) / (N·sin(ψ/2))
        ψ = k·d·(sin(θ) - sin(θ_0))
    
    Args:
        theta_deg: 观察角 [度]
        n_elements: 阵元数量
        element_spacing_wavelengths: 阵元间距 (波长倍数)
        scan_angle_deg: 扫描角 [度]
        
    Returns:
        归一化方向图 [dB]
    """
    d = element_spacing_wavelengths  # 波长单位
    k = 2 * np.pi  # 波长归一化后k=2π
    
    theta_rad = np.radians(theta_deg)
    theta_0_rad = np.radians(scan_angle_deg)
    
    psi = k * d * (np.sin(theta_rad) - np.sin(theta_0_rad))
    
    # 阵因子
    if abs(psi) < 1e-10:
        AF = 1.0
    else:
        AF = abs(np.sin(n_elements * psi / 2) / 
                 (n_elements * np.sin(psi / 2)))
    
    # dB
    AF_dB = 20 * np.log10(AF) if AF > 0 else -60
    
    return AF_dB


def calculate_phased_array_beamwidth(
    n_elements: int,
    element_spacing_wavelengths: float = 0.5,
    scan_angle_deg: float = 0.0
) -> float:
    """
    计算相控阵波束宽度
    
    Reference:
        Balanis (2016), Chapter 6
    
    公式 (近似):
        θ_3dB ≈ 0.886·λ/(N·d·cos(θ_scan))
        
    Args:
        n_elements: 阵元数量
        element_spacing_wavelengths: 阵元间距 (波长倍数)
        scan_angle_deg: 扫描角 [度]
        
    Returns:
        3dB波束宽度 [度]
    """
    d = element_spacing_wavelengths
    
    # 波束展宽因子
    broadening = 1 / np.cos(np.radians(scan_angle_deg)) if abs(scan_angle_deg) < 85 else 10
    
    # 3dB波束宽度 (弧度)
    beamwidth_rad = 0.886 / (n_elements * d) * broadening
    
    return np.degrees(beamwidth_rad)


# =============================================================================
# 全向天线 (Omnidirectional Antenna)
# =============================================================================

def omnidirectional_antenna_gain() -> float:
    """
    全向天线增益
    
    Reference:
        标准定义
    
    理想各向同性天线增益为0 dBi。
    实际全向天线 (如手持终端) 增益约 -3 到 3 dBi。
    
    Returns:
        增益 [dBi]
    """
    return 0.0


def omnidirectional_pattern(
    theta_deg: float,
    gain_dbi: float = 2.0
) -> float:
    """
    全向天线方向图
    
    Reference:
        短偶极子模型
    
    Args:
        theta_deg: 仰角 [度] (0°为水平)
        gain_dbi: 峰值增益 [dBi]
        
    Returns:
        方向性增益 [dBi]
    """
    # 简化模型: cos(仰角)的方向图
    theta_rad = np.radians(theta_deg)
    
    # 仰角0-90°: 增益随仰角略有变化
    pattern = np.cos(theta_rad) ** 0.5
    pattern_dB = 20 * np.log10(pattern) if pattern > 0 else -30
    
    return gain_dbi + pattern_dB


# =============================================================================
# 指向误差损耗 (Pointing Loss)
# =============================================================================

def calculate_pointing_loss(
    pointing_error_deg: float,
    beamwidth_3dB_deg: float
) -> float:
    """
    计算指向误差引起的增益损耗
    
    Reference:
        ITU-R S.580-6 (2004)
        
    公式 (高斯近似):
        L_point = 12 · (θ_error / θ_3dB)² [dB]
    
    这是主瓣内的近似,适用于 θ_error < θ_3dB
    
    Args:
        pointing_error_deg: 指向误差 [度]
        beamwidth_3dB_deg: 3dB波束宽度 [度]
        
    Returns:
        指向损耗 [dB] (正值)
    """
    if beamwidth_3dB_deg <= 0:
        return 0.0
    
    loss = 12 * (pointing_error_deg / beamwidth_3dB_deg) ** 2
    
    return loss


def calculate_rms_pointing_error(
    roll_error_deg: float,
    pitch_error_deg: float,
    yaw_error_deg: float = 0.0
) -> float:
    """
    计算合成RMS指向误差
    
    Reference:
        几何学
    
    公式:
        θ_rms = √(θ_roll² + θ_pitch² + θ_yaw²)
        
    对于卫星通信,主要考虑横摇和纵摇。
    
    Args:
        roll_error_deg: 横摇误差 [度]
        pitch_error_deg: 纵摇误差 [度]
        yaw_error_deg: 艏摇误差 [度]
        
    Returns:
        RMS指向误差 [度]
    """
    return np.sqrt(roll_error_deg**2 + pitch_error_deg**2 + yaw_error_deg**2)


# =============================================================================
# 极化损耗 (Polarization Loss)
# =============================================================================

def calculate_polarization_loss(
    faraday_rotation_deg: float,
    antenna_polarization: str = "RHCP",
    signal_polarization: str = "RHCP"
) -> float:
    """
    计算极化失配损耗
    
    Reference:
        ITU-R P.531-14 (法拉第旋转)
        Balanis (2016), Chapter 2
    
    对于圆极化:
        - 同旋向: 损耗最小
        - 反旋向: 损耗很大 (理论无穷大)
        
    对于线极化:
        L_pol = 20·log10(cos(Δθ)) [dB]
        其中 Δθ 包括法拉第旋转
    
    Args:
        faraday_rotation_deg: 法拉第旋转角 [度]
        antenna_polarization: 天线极化
        signal_polarization: 信号极化
        
    Returns:
        极化损耗 [dB]
    """
    # 圆极化对法拉第旋转不敏感
    if antenna_polarization in ["RHCP", "LHCP"] and \
       signal_polarization in ["RHCP", "LHCP"]:
        if antenna_polarization == signal_polarization:
            return 0.0  # 同旋向
        else:
            return 30.0  # 反旋向 (实际约25-30 dB)
    
    # 线极化
    rotation_rad = np.radians(faraday_rotation_deg)
    loss = -20 * np.log10(abs(np.cos(rotation_rad)))
    
    return loss


# =============================================================================
# 海事天线综合模型 (Maritime Antenna Model)
# =============================================================================

@dataclass
class MaritimeAntennaConfig:
    """
    海事天线配置
    
    Attributes:
        antenna_type: 天线类型
        parameters: 天线参数
        stabilization: 是否有稳定平台
        tracking_accuracy_deg: 跟踪精度 [度]
    """
    antenna_type: AntennaType
    parameters: AntennaParameters
    stabilization: bool = True
    tracking_accuracy_deg: float = 0.1


# 预定义海事天线配置
MARITIME_ANTENNA_CONFIGS = {
    # FleetBroadband终端 (Inmarsat)
    "inmarsat_fb500": MaritimeAntennaConfig(
        antenna_type=AntennaType.PARABOLIC,
        parameters=AntennaParameters(
            antenna_type=AntennaType.PARABOLIC,
            diameter=0.25,
            efficiency=0.55,
            frequency_hz=1.545e9,
            polarization="RHCP"
        ),
        stabilization=True,
        tracking_accuracy_deg=0.5
    ),
    
    # 天通一号终端
    "tiantong_maritime": MaritimeAntennaConfig(
        antenna_type=AntennaType.HELIX,
        parameters=AntennaParameters(
            antenna_type=AntennaType.HELIX,
            frequency_hz=2.185e9,
            gain_dbi=12.0,
            beamwidth_deg=30.0,
            polarization="RHCP"
        ),
        stabilization=False,
        tracking_accuracy_deg=5.0
    ),
    
    # Starlink海事终端
    "starlink_maritime": MaritimeAntennaConfig(
        antenna_type=AntennaType.PHASED_ARRAY,
        parameters=AntennaParameters(
            antenna_type=AntennaType.PHASED_ARRAY,
            frequency_hz=11.7e9,
            gain_dbi=35.0,
            beamwidth_deg=2.5,
            polarization="RHCP"
        ),
        stabilization=True,  # 电子波束稳定
        tracking_accuracy_deg=0.2
    ),
    
    # 铱星手持终端
    "iridium_handheld": MaritimeAntennaConfig(
        antenna_type=AntennaType.OMNIDIRECTIONAL,
        parameters=AntennaParameters(
            antenna_type=AntennaType.OMNIDIRECTIONAL,
            frequency_hz=1.621e9,
            gain_dbi=2.0,
            beamwidth_deg=180.0,
            polarization="RHCP"
        ),
        stabilization=False,
        tracking_accuracy_deg=90.0  # 全向
    ),
    
    # 海事VSAT (Ku波段)
    "vsat_1m": MaritimeAntennaConfig(
        antenna_type=AntennaType.PARABOLIC,
        parameters=AntennaParameters(
            antenna_type=AntennaType.PARABOLIC,
            diameter=1.0,
            efficiency=0.60,
            frequency_hz=12e9,
            polarization="Linear"
        ),
        stabilization=True,
        tracking_accuracy_deg=0.1
    ),
}


def get_maritime_antenna(antenna_name: str) -> MaritimeAntennaConfig:
    """获取海事天线配置"""
    if antenna_name in MARITIME_ANTENNA_CONFIGS:
        return MARITIME_ANTENNA_CONFIGS[antenna_name]
    else:
        raise ValueError(f"Unknown antenna: {antenna_name}")


def calculate_effective_antenna_gain(
    antenna_config: MaritimeAntennaConfig,
    pointing_error_deg: float,
    scan_angle_deg: float = 0.0
) -> float:
    """
    计算考虑指向误差的有效天线增益
    
    Args:
        antenna_config: 天线配置
        pointing_error_deg: 指向误差 [度]
        scan_angle_deg: 扫描角 [度] (相控阵)
        
    Returns:
        有效增益 [dBi]
    """
    params = antenna_config.parameters
    
    # 基础增益
    if antenna_config.antenna_type == AntennaType.PARABOLIC:
        base_gain = params.gain_dbi
        beamwidth = params.beamwidth_deg
    elif antenna_config.antenna_type == AntennaType.PHASED_ARRAY:
        # 假设1024阵元
        base_gain = calculate_phased_array_gain(1024, 5.0, scan_angle_deg)
        beamwidth = calculate_phased_array_beamwidth(32, 0.5, scan_angle_deg)
    else:
        base_gain = params.gain_dbi
        beamwidth = params.beamwidth_deg
    
    # 指向损耗
    if beamwidth > 0:
        pointing_loss = calculate_pointing_loss(pointing_error_deg, beamwidth)
    else:
        pointing_loss = 0.0
    
    effective_gain = base_gain - pointing_loss
    
    return effective_gain
