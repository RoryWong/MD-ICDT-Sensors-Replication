"""
VHF物理层模型
Maritime VHF Physical Layer Model

基于以下标准:
[1] IEC 61097-7 - Shipborne VHF radiotelephone transmitter and receiver
[2] ITU-R M.489 - Technical characteristics of VHF radiotelephone equipment
[3] ITU-R M.1084-5 - VHF maritime mobile band channelization
[4] ETS 300 162 - Radiotelephone transmitters and receivers for maritime mobile service

包含:
- FM调制解调特性
- SINAD (信纳比) 计算
- 语音质量评估
- 静噪门限控制
- 接收灵敏度判定

作者: Claude (Anthropic)
版本: 1.0.0
日期: 2025-12-25
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

from .interfaces import (
    VHFRadioClass, VHF_RADIO_SPECS,
    BOLTZMANN, SPEED_OF_LIGHT
)


# ============================================================================
# VHF FM调制参数 (ITU-R M.489, IEC 61097-7)
# ============================================================================

# 信道参数
VHF_CHANNEL_SPECS = {
    'channel_spacing_khz': 25.0,        # 信道间隔 (可选12.5kHz窄带)
    'channel_bandwidth_khz': 16.0,      # 占用带宽 (-26dB)
    'max_deviation_khz': 5.0,           # 最大频偏 (±5kHz)
    'audio_bandwidth_hz': 3000.0,       # 音频带宽 (300-3000Hz)
    'preemphasis_us': 750.0,            # 预加重时间常数
    'modulation_type': 'F3E',           # 调制方式 (FM电话)
}

# SINAD阈值与语音质量对应关系
SINAD_QUALITY_TABLE = {
    20.0: "优秀 (Excellent)",
    17.0: "良好 (Good)",
    14.0: "可接受 (Acceptable)",
    12.0: "边界 (Threshold - 标准灵敏度)",
    10.0: "差 (Poor)",
    6.0:  "很差 (Very Poor)",
    0.0:  "不可用 (Unusable)"
}

# 不同设备等级的典型参数
VHF_PHYSICAL_SPECS = {
    VHFRadioClass.CLASS_A: {
        'sinad_threshold_db': 12.0,       # 12dB SINAD灵敏度标准
        'squelch_threshold_dbm': -110.0,  # 静噪开启门限
        'audio_output_w': 2.0,            # 音频输出功率
        'adjacent_channel_rejection_db': 70.0,
        'spurious_response_rejection_db': 70.0,
        'intermodulation_rejection_db': 65.0,
    },
    VHFRadioClass.CLASS_D: {
        'sinad_threshold_db': 12.0,
        'squelch_threshold_dbm': -107.0,
        'audio_output_w': 0.5,
        'adjacent_channel_rejection_db': 60.0,
        'spurious_response_rejection_db': 60.0,
        'intermodulation_rejection_db': 55.0,
    },
    VHFRadioClass.HANDHELD: {
        'sinad_threshold_db': 12.0,
        'squelch_threshold_dbm': -105.0,
        'audio_output_w': 0.3,
        'adjacent_channel_rejection_db': 55.0,
        'spurious_response_rejection_db': 55.0,
        'intermodulation_rejection_db': 50.0,
    },
}


# ============================================================================
# VHF配置类
# ============================================================================

@dataclass
class VHFRadioConfig:
    """
    VHF无线电配置
    
    Attributes:
        radio_class: 设备等级 (A/D/H)
        tx_power_high_w: 高功率发射功率 (W)
        tx_power_low_w: 低功率发射功率 (W)
        sensitivity_dbm: 接收灵敏度 (dBm @ 12dB SINAD)
        antenna_gain_dbi: 天线增益 (dBi)
        channel_bandwidth_khz: 信道带宽 (kHz)
    """
    radio_class: VHFRadioClass = VHFRadioClass.CLASS_A
    tx_power_high_w: float = 25.0
    tx_power_low_w: float = 1.0
    sensitivity_dbm: float = -107.0
    antenna_gain_dbi: float = 3.0
    noise_figure_db: float = 6.0
    channel_bandwidth_khz: float = 25.0
    
    def __post_init__(self):
        """从设备等级自动填充参数"""
        if self.radio_class in VHF_RADIO_SPECS:
            specs = VHF_RADIO_SPECS[self.radio_class]
            self.tx_power_high_w = specs['tx_power_high_w']
            self.tx_power_low_w = specs['tx_power_low_w']
            self.sensitivity_dbm = specs['sensitivity_dbm']
            self.antenna_gain_dbi = specs['antenna_gain_dbi']
            self.noise_figure_db = specs['noise_figure_db']
    
    @property
    def tx_power_high_dbm(self) -> float:
        """高功率 (dBm)"""
        return 10 * np.log10(self.tx_power_high_w * 1000)
    
    @property
    def tx_power_low_dbm(self) -> float:
        """低功率 (dBm)"""
        return 10 * np.log10(self.tx_power_low_w * 1000)
    
    def to_dict(self) -> dict:
        return {
            'radio_class': self.radio_class.value,
            'tx_power_high_w': self.tx_power_high_w,
            'tx_power_low_w': self.tx_power_low_w,
            'tx_power_high_dbm': self.tx_power_high_dbm,
            'tx_power_low_dbm': self.tx_power_low_dbm,
            'sensitivity_dbm': self.sensitivity_dbm,
            'antenna_gain_dbi': self.antenna_gain_dbi,
            'noise_figure_db': self.noise_figure_db,
        }


# ============================================================================
# VHF物理层处理
# ============================================================================

class VHFPhysicalLayer:
    """
    VHF物理层处理器
    
    提供:
    - 噪声功率计算
    - SNR/SINAD计算
    - 语音质量评估
    - 接收判决
    - 链路预算
    
    Example:
        >>> phy = VHFPhysicalLayer(VHFRadioConfig(radio_class=VHFRadioClass.CLASS_A))
        >>> sinad = phy.calculate_sinad(-100)
        >>> quality = phy.voice_quality(sinad)
        >>> print(f"SINAD: {sinad:.1f} dB, 质量: {quality}")
    """
    
    def __init__(self, config: Optional[VHFRadioConfig] = None):
        """
        初始化物理层
        
        Args:
            config: VHF无线电配置
        """
        self.config = config or VHFRadioConfig()
        self._update_noise_floor()
    
    def _update_noise_floor(self):
        """
        更新噪声底 (含外部噪声)
        
        VHF 频段 (156-174 MHz) 的噪底不仅有热噪声，还必须包含外部噪声:
        - 银河噪声: ITU-R P.372 Fig.10, 在 156 MHz 约 Fa ≈ 17-18 dB above kT0
        - 人为噪声: 海上环境接近 quiet rural, 在 156 MHz Fa 很低
        - 大气噪声: VHF 以上可忽略
        
        总系统噪声温度: T_sys = T_ext + T_rx
        其中 T_ext = T0 * 10^(Fa_ext/10), T_rx = T0 * (10^(NF/10) - 1)
        
        Reference: ITU-R P.372-17 (2024), Section 6 & Figure 10
        """
        bandwidth_hz = self.config.channel_bandwidth_khz * 1000
        
        # 热噪声 (接收机内部)
        thermal_noise_dbm = (
            -174.0 +
            10 * np.log10(bandwidth_hz) +
            self.config.noise_figure_db
        )
        
        # ITU-R P.372 外部噪声因子 Fa (dB above kT0)
        # 在 156-174 MHz (海上VHF频段):
        #   银河噪声 Fa_gal ≈ 17.5 dB (从 P.372 Figure 10 读取)
        #   人为噪声 Fa_man ≈ -9 ~ 0 dB (quiet rural/open sea, 可忽略)
        # 总外部 Fa ≈ 17.5 dB, 对应 T_ext ≈ 16300 K
        Fa_external_dB = 17.5  # ITU-R P.372, galactic noise at ~156 MHz
        
        # 外部噪声功率
        external_noise_dbm = -174.0 + 10 * np.log10(bandwidth_hz) + Fa_external_dB
        
        # 总噪底 = 热噪声 + 外部噪声 (功率相加)
        thermal_linear = 10 ** (thermal_noise_dbm / 10)
        external_linear = 10 ** (external_noise_dbm / 10)
        self.noise_floor_dbm = 10 * np.log10(thermal_linear + external_linear)
    
    def configure(self, radio_class: VHFRadioClass):
        """更新设备配置"""
        self.config = VHFRadioConfig(radio_class=radio_class)
        self._update_noise_floor()
    
    def calculate_snr(self, rssi_dbm: float) -> float:
        """
        计算信噪比
        
        Args:
            rssi_dbm: 接收信号强度 (dBm)
        
        Returns:
            SNR (dB)
        """
        return rssi_dbm - self.noise_floor_dbm
    
    def calculate_sinad(self, rssi_dbm: float, interference_dbm: float = -150) -> float:
        """
        计算SINAD (Signal-to-Noise And Distortion)
        
        SINAD是FM接收机性能的关键指标
        12dB SINAD是标准灵敏度测量条件
        
        Args:
            rssi_dbm: 接收信号强度 (dBm)
            interference_dbm: 干扰功率 (dBm)
        
        Returns:
            SINAD (dB)
        """
        # 信号功率 (线性)
        signal_w = 10 ** (rssi_dbm / 10) / 1000
        
        # 噪声功率 (线性)
        noise_w = 10 ** (self.noise_floor_dbm / 10) / 1000
        
        # 干扰功率 (线性)
        interference_w = 10 ** (interference_dbm / 10) / 1000
        
        # FM解调增益 (FM改善因子)
        # FM improvement = 3 * (Δf / fm)^2 * (S/N)_carrier
        # 对于VHF: Δf = 5kHz, fm = 3kHz
        fm_improvement_factor = 3 * (5.0 / 3.0) ** 2  # ≈ 8.33
        fm_improvement_db = 10 * np.log10(fm_improvement_factor)
        
        # 载波SNR
        carrier_snr = signal_w / (noise_w + interference_w)
        carrier_snr_db = 10 * np.log10(max(carrier_snr, 1e-10))
        
        # FM门限效应
        # 当载波SNR低于约10dB时, FM改善急剧下降
        fm_threshold_db = 10.0
        
        if carrier_snr_db >= fm_threshold_db:
            # 正常FM解调
            sinad_db = carrier_snr_db + fm_improvement_db
        else:
            # 门限以下, FM改善减弱
            reduction = (fm_threshold_db - carrier_snr_db) * 2
            sinad_db = carrier_snr_db + fm_improvement_db - reduction
        
        # 考虑失真 (典型FM失真约3-5%)
        distortion_factor = 0.97  # 3%失真
        sinad_db -= 10 * np.log10(1 / distortion_factor)
        
        return max(sinad_db, 0)
    
    def voice_quality(self, sinad_db: float) -> str:
        """
        评估语音质量
        
        基于SINAD值判断语音可懂度
        
        Args:
            sinad_db: SINAD值 (dB)
        
        Returns:
            质量等级描述
        """
        for threshold, quality in sorted(SINAD_QUALITY_TABLE.items(), reverse=True):
            if sinad_db >= threshold:
                return quality
        return "不可用 (Unusable)"
    
    def is_signal_usable(self, rssi_dbm: float, sinad_db: Optional[float] = None) -> bool:
        """
        判断信号是否可用
        
        条件:
        1. RSSI高于灵敏度
        2. SINAD高于12dB (或指定阈值)
        
        Args:
            rssi_dbm: RSSI (dBm)
            sinad_db: SINAD (dB), None则自动计算
        
        Returns:
            信号是否可用
        """
        # 条件1: RSSI高于灵敏度
        if rssi_dbm < self.config.sensitivity_dbm:
            return False
        
        # 条件2: SINAD高于阈值
        if sinad_db is None:
            sinad_db = self.calculate_sinad(rssi_dbm)
        
        phy_specs = VHF_PHYSICAL_SPECS.get(self.config.radio_class, {})
        sinad_threshold = phy_specs.get('sinad_threshold_db', 12.0)
        
        if sinad_db < sinad_threshold:
            return False
        
        return True
    
    def squelch_open(self, rssi_dbm: float) -> bool:
        """
        判断静噪是否开启
        
        静噪门限通常设置在灵敏度附近
        
        Args:
            rssi_dbm: RSSI (dBm)
        
        Returns:
            静噪是否开启 (True=有声音输出)
        """
        phy_specs = VHF_PHYSICAL_SPECS.get(self.config.radio_class, {})
        squelch_threshold = phy_specs.get('squelch_threshold_dbm', -110.0)
        
        return rssi_dbm >= squelch_threshold
    
    def link_budget(
        self,
        tx_power_dbm: float = None,
        tx_gain_dbi: float = None,
        rx_gain_dbi: float = None,
        margin_db: float = 10.0
    ) -> Dict[str, float]:
        """
        计算链路预算
        
        Args:
            tx_power_dbm: 发射功率 (dBm), None使用高功率
            tx_gain_dbi: 发射天线增益, None使用配置值
            rx_gain_dbi: 接收天线增益, None使用配置值
            margin_db: 链路余量 (dB)
        
        Returns:
            链路预算字典
        """
        if tx_power_dbm is None:
            tx_power_dbm = self.config.tx_power_high_dbm
        if tx_gain_dbi is None:
            tx_gain_dbi = self.config.antenna_gain_dbi
        if rx_gain_dbi is None:
            rx_gain_dbi = self.config.antenna_gain_dbi
        
        eirp_dbm = tx_power_dbm + tx_gain_dbi
        sensitivity = self.config.sensitivity_dbm
        
        # 最大允许路径损耗
        max_path_loss = eirp_dbm + rx_gain_dbi - sensitivity - margin_db
        
        return {
            'tx_power_dbm': tx_power_dbm,
            'tx_gain_dbi': tx_gain_dbi,
            'rx_gain_dbi': rx_gain_dbi,
            'eirp_dbm': eirp_dbm,
            'sensitivity_dbm': sensitivity,
            'noise_floor_dbm': self.noise_floor_dbm,
            'margin_db': margin_db,
            'max_path_loss_db': max_path_loss,
        }
    
    def get_info(self) -> dict:
        """获取物理层信息"""
        return {
            **self.config.to_dict(),
            'noise_floor_dbm': self.noise_floor_dbm,
            'channel_specs': VHF_CHANNEL_SPECS,
        }


# ============================================================================
# 便捷函数
# ============================================================================

def get_sensitivity(radio_class: str = "A") -> float:
    """
    获取灵敏度
    
    Args:
        radio_class: 设备等级 ("A", "D", "H")
    
    Returns:
        灵敏度 (dBm)
    """
    rc = VHFRadioClass(radio_class)
    return VHF_RADIO_SPECS[rc]['sensitivity_dbm']


def get_tx_power(radio_class: str = "A", mode: str = "high") -> float:
    """
    获取发射功率
    
    Args:
        radio_class: 设备等级
        mode: "high" 或 "low"
    
    Returns:
        发射功率 (W)
    """
    rc = VHFRadioClass(radio_class)
    specs = VHF_RADIO_SPECS[rc]
    
    if mode == "high":
        return specs['tx_power_high_w']
    else:
        return specs['tx_power_low_w']


def calculate_range_nm(
    tx_height_m: float = 15.0,
    rx_height_m: float = 10.0
) -> float:
    """
    计算VHF视距通信范围 (海里)
    
    经典公式: d(nm) = 2.23 * (sqrt(h1_m) + sqrt(h2_m))
    
    Args:
        tx_height_m: 发射天线高度 (m)
        rx_height_m: 接收天线高度 (m)
    
    Returns:
        通信范围 (海里)
    """
    return 2.23 * (np.sqrt(tx_height_m) + np.sqrt(rx_height_m))


def create_vhf_phy(radio_class: str = "A") -> VHFPhysicalLayer:
    """
    便捷函数: 创建VHF物理层实例
    
    Args:
        radio_class: 设备等级 ("A", "D", "H")
    
    Returns:
        VHFPhysicalLayer实例
    """
    rc = VHFRadioClass(radio_class)
    config = VHFRadioConfig(radio_class=rc)
    return VHFPhysicalLayer(config)
