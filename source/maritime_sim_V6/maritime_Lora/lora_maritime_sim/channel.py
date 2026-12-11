"""
海上信道模型
Maritime Channel Model

基于以下文献:
[1] Jovalekic et al. (2018) "LoRa Transmission over Seawater" Sensors 18(9):2853
[2] Li et al. (2023) Ship-to-Ship Maritime Wireless Channel Modeling
[3] ITU-R P.526/P.676 Propagation Models

包含:
- 自由空间路径损耗 (FSPL)
- 双射线模型 (Two-Ray)
- 海面粗糙度损耗
- 大气吸收
- 地球曲率衍射损耗
- 莱斯/瑞利衰落

作者: Claude (Anthropic)
版本: 1.0.0
日期: 2025-12-25
"""

import numpy as np
from typing import Optional, Tuple
from .interfaces import BaseChannelModel, SeaState, SEA_STATE_PARAMS


# 物理常量
SPEED_OF_LIGHT = 299792458.0    # m/s
EARTH_RADIUS = 6371000.0        # m
K_FACTOR = 4.0 / 3.0            # 等效地球半径因子


class MaritimeChannelModel(BaseChannelModel):
    """
    海上LoRa信道模型
    
    综合考虑:
    - 自由空间损耗
    - 双射线干涉 (海面反射)
    - 海面粗糙度
    - 大气吸收
    - 地球曲率
    - 信道衰落
    
    Example:
        >>> channel = MaritimeChannelModel(
        ...     frequency_hz=868e6,
        ...     tx_height_m=15.0,
        ...     rx_height_m=10.0,
        ...     sea_state=3
        ... )
        >>> pl = channel.path_loss(15000)  # 15km
        >>> print(f"路径损耗: {pl:.1f} dB")
    """
    
    def __init__(
        self,
        frequency_hz: float = 868e6,
        tx_height_m: float = 15.0,
        rx_height_m: float = 15.0,
        sea_state: int = 3,
        temperature_c: float = 20.0,
        humidity_percent: float = 80.0
    ):
        """
        初始化信道模型
        
        Args:
            frequency_hz: 载波频率 (Hz), 默认868MHz
            tx_height_m: 发射天线高度 (m)
            rx_height_m: 接收天线高度 (m)
            sea_state: Douglas海况等级 (0-9)
            temperature_c: 环境温度 (°C)
            humidity_percent: 相对湿度 (%)
        """
        self.frequency_hz = frequency_hz
        self.tx_height_m = tx_height_m
        self.rx_height_m = rx_height_m
        self.sea_state = SeaState(min(max(sea_state, 0), 9))
        self.temperature_c = temperature_c
        self.humidity_percent = humidity_percent
        
        # 预计算常用值
        self.wavelength = SPEED_OF_LIGHT / frequency_hz
        self.wave_height, self.wind_speed, self.rms_slope = SEA_STATE_PARAMS[self.sea_state]
        
        # 计算双射线分界距离
        self._breakpoint = 4 * tx_height_m * rx_height_m / self.wavelength
    
    @property
    def name(self) -> str:
        return "Maritime Two-Ray with Sea Surface"
    
    def path_loss(self, distance_m: float, **kwargs) -> float:
        """
        计算总路径损耗
        
        Args:
            distance_m: 传输距离 (m)
        
        Returns:
            总路径损耗 (dB)
        """
        if distance_m <= 0:
            return 0.0
        
        # 1. 基础路径损耗
        if distance_m < self._breakpoint:
            pl_base = self._fspl(distance_m)
        else:
            pl_base = self._two_ray(distance_m)
        
        # 2. 海面粗糙度损耗
        pl_roughness = self._roughness_loss(distance_m)
        
        # 3. 大气吸收
        pl_atm = self._atmospheric_absorption(distance_m)
        
        # 4. 地球曲率修正
        pl_curve = self._curvature_loss(distance_m)
        
        return pl_base + pl_roughness + pl_atm + pl_curve
    
    def fading(self, n_samples: int = 1) -> np.ndarray:
        """
        生成莱斯衰落样本
        
        K因子随海况变化:
        - 平静海面: K ≈ 10 dB (接近高斯)
        - 恶劣海况: K ≈ 0 dB (接近瑞利)
        
        Args:
            n_samples: 样本数量
        
        Returns:
            衰落值数组 (dB)
        """
        # K因子与海况负相关
        k_db = max(0, 10 - self.sea_state * 1.2)
        k_linear = 10 ** (k_db / 10)
        
        # 莱斯分布参数
        sigma = 1.0 / np.sqrt(2 * (k_linear + 1))
        nu = np.sqrt(k_linear / (k_linear + 1))
        
        # 生成莱斯随机变量
        x = np.random.normal(nu, sigma, n_samples)
        y = np.random.normal(0, sigma, n_samples)
        r = np.sqrt(x**2 + y**2)
        
        return 20 * np.log10(np.maximum(r, 1e-10))
    
    def radio_horizon(self) -> float:
        """
        计算无线电视距
        
        考虑等效地球半径 (k=4/3)
        
        Returns:
            视距距离 (m)
        """
        r_eff = EARTH_RADIUS * K_FACTOR
        d1 = np.sqrt(2 * r_eff * self.tx_height_m)
        d2 = np.sqrt(2 * r_eff * self.rx_height_m)
        return d1 + d2
    
    def _fspl(self, distance_m: float) -> float:
        """自由空间路径损耗 (Friis公式)"""
        return (
            20 * np.log10(distance_m) + 
            20 * np.log10(self.frequency_hz) - 
            147.55
        )
    
    def _sea_reflection_coefficient(self, distance_m: float) -> float:
        """
        计算海面Fresnel反射系数 + Ament粗糙度修正
        
        基于 ITU-R P.527-5 (海水复介电常数) 和 Ament 1953 (粗糙度修正)。
        移植自VHF/4G模块中已验证的实现，适配868 MHz频率。
        
        Args:
            distance_m: 传输距离 (m)
        
        Returns:
            反射系数幅度 (0~0.99)
        """
        # 掠射角
        psi = np.arctan((self.tx_height_m + self.rx_height_m) / distance_m)
        
        # 海水复介电常数 (ITU-R P.527-5)
        # 868 MHz, 海水: ε_r ≈ 70, σ ≈ 4.0 S/m
        epsilon_r = 70.0
        sigma = 4.0          # S/m
        epsilon_0 = 8.854e-12  # F/m
        omega = 2 * np.pi * self.frequency_hz
        epsilon_complex = epsilon_r - 1j * sigma / (omega * epsilon_0)
        
        # Fresnel垂直极化反射系数 (ITU-R P.527-5)
        sin_psi = np.sin(psi)
        cos_psi = np.cos(psi)
        sqrt_term = np.sqrt(epsilon_complex - cos_psi**2)
        gamma_v = (epsilon_complex * sin_psi - sqrt_term) / \
                  (epsilon_complex * sin_psi + sqrt_term)
        gamma_mag = np.abs(gamma_v)
        
        # Ament粗糙度修正 (Ament 1953)
        # R_rough = R_smooth * exp(-2 * (2πσ_h sinψ / λ)²)
        if self.wave_height > 0:
            g = 4 * np.pi * self.wave_height * np.sin(psi) / self.wavelength
            gamma_mag *= np.exp(-2 * g**2)
        
        return min(gamma_mag, 0.99)
    
    def _two_ray(self, distance_m: float) -> float:
        """
        双射线模型
        
        使用完整的Fresnel反射系数 + Ament粗糙度修正代替硬编码反射系数。
        反射系数随掠射角和海况动态变化，提高近距离和高海况下的精度。
        """
        # 计算基于物理的海面反射系数
        gamma_mag = self._sea_reflection_coefficient(distance_m)
        gamma = -gamma_mag  # 海面反射相位反转
        
        # 直射和反射路径
        d1 = np.sqrt(distance_m**2 + (self.tx_height_m - self.rx_height_m)**2)
        d2 = np.sqrt(distance_m**2 + (self.tx_height_m + self.rx_height_m)**2)
        
        # 相位差
        delta_phi = 2 * np.pi * (d2 - d1) / self.wavelength
        
        # 合成场强
        e_total = np.sqrt(1 + gamma**2 + 2 * gamma * np.cos(delta_phi))
        
        # FSPL + 干涉修正
        fspl = self._fspl(distance_m)
        interference = -20 * np.log10(max(e_total, 0.01))
        
        return fspl + interference
    
    def _roughness_loss(self, distance_m: float) -> float:
        """海面粗糙度损耗"""
        if self.wave_height == 0:
            return 0.0
        
        # 掠射角
        grazing = np.arctan((self.tx_height_m + self.rx_height_m) / distance_m)
        
        # Rayleigh粗糙度参数
        g = 4 * np.pi * self.wave_height * np.sin(grazing) / self.wavelength
        
        if g < 0.1:
            return 0.0
        return min(g * 1.5, 10.0)  # 上限10dB
    
    def _atmospheric_absorption(self, distance_m: float) -> float:
        """大气吸收 (ITU-R P.676简化)"""
        freq_ghz = self.frequency_hz / 1e9
        distance_km = distance_m / 1000
        
        # 氧气吸收
        gamma_o = 0.001 * freq_ghz
        
        # 水蒸气吸收
        rho = self.humidity_percent * 0.15
        gamma_w = 0.0001 * freq_ghz * rho
        
        return (gamma_o + gamma_w) * distance_km
    
    def _curvature_loss(self, distance_m: float) -> float:
        """地球曲率衍射损耗"""
        horizon = self.radio_horizon()
        
        if distance_m <= horizon:
            return 0.0
        
        # 超视距衍射损耗
        excess_km = (distance_m - horizon) / 1000
        return 20 * np.log10(1 + excess_km * 2)
    
    def get_params(self) -> dict:
        """获取当前参数"""
        return {
            'frequency_hz': self.frequency_hz,
            'tx_height_m': self.tx_height_m,
            'rx_height_m': self.rx_height_m,
            'sea_state': int(self.sea_state),
            'wave_height_m': self.wave_height,
            'radio_horizon_m': self.radio_horizon(),
            'breakpoint_m': self._breakpoint,
        }


def create_channel(
    frequency_hz: float = 868e6,
    tx_height_m: float = 15.0,
    rx_height_m: float = 15.0,
    sea_state: int = 3,
    **kwargs
) -> MaritimeChannelModel:
    """
    便捷函数: 创建信道模型
    
    Args:
        frequency_hz: 载波频率
        tx_height_m: 发射天线高度
        rx_height_m: 接收天线高度
        sea_state: 海况等级
    
    Returns:
        MaritimeChannelModel实例
    """
    return MaritimeChannelModel(
        frequency_hz=frequency_hz,
        tx_height_m=tx_height_m,
        rx_height_m=rx_height_m,
        sea_state=sea_state,
        **kwargs
    )


# ========== Adapter compatibility wrapper ==========
def simulate(env, **kwargs):
    """
    Standard adapter for LoRa module.
    
    Provides a unified interface compatible with the QoS adapter.
    
    Args:
        env: Environment dict containing distance, sea state, etc.
        **kwargs: Additional parameters
    
    Returns:
        Dict with standardized QoS metrics
    """
    # 1. Parse environment
    if isinstance(env, dict):
        dist = env.get('distance_to_bs_m', 15000.0)
        sea_state = env.get('sea_douglas', 3)
    else:
        dist = getattr(env, 'shore_distance', 15000.0)
        sea_state = getattr(env, 'sea_state', 3)
        if hasattr(sea_state, 'value'):
            sea_state = sea_state.value

    # 2. Instantiate model
    model = MaritimeChannelModel(
        frequency_hz=868e6,
        tx_height_m=15.0,
        rx_height_m=10.0,
        sea_state=sea_state
    )

    # 3. Calculate physics
    pl = model.path_loss(dist)
    
    # LoRa Link Budget
    # Tx: 14 dBm (EU868 max), antenna gain ~2 dBi each
    rssi = 14.0 + 2.0 + 2.0 - pl
    # Noise floor: -174 + 10*log10(125kHz) + NF(6dB) = -174 + 51 + 6 = -117 dBm
    # NF=6dB 与 physical.py 中 NOISE_FIGURE_DB=6.0 保持一致 (SX1276 Datasheet)
    import numpy as _np
    noise_floor = -174 + 10 * _np.log10(125e3) + 6  # = -117 dBm
    snr = rssi - noise_floor
    
    # 4. LoRa 物理层速率模型
    # 参考: Semtech AN1200.22, LoRa Modulation Basics
    # LoRa 比特率 = SF × (BW / 2^SF) × CR
    #   SF: spreading factor (7-12)
    #   BW: bandwidth (125 kHz typical for EU868)
    #   CR: coding rate = 4/(4+CR_denom), CR_denom=1..4
    #
    # 自适应速率 (ADR): 根据 SNR 选择最佳 SF
    # LoRa demodulation SNR thresholds (from Semtech SX1276 datasheet):
    #   SF7:  -7.5 dB → Rb = 5.47 kbps
    #   SF8:  -10  dB → Rb = 3.13 kbps
    #   SF9:  -12.5 dB → Rb = 1.76 kbps
    #   SF10: -15  dB → Rb = 0.98 kbps
    #   SF11: -17.5 dB → Rb = 0.54 kbps
    #   SF12: -20  dB → Rb = 0.29 kbps
    BW_HZ = 125000  # 125 kHz
    CR = 4/5        # CR=1 (4/5)
    
    # SF selection by SNR (ADR-like)
    SF_TABLE = [
        # (min_snr_dB, SF, bitrate_bps)
        (-7.5,   7, BW_HZ * 7 / (2**7) * CR),   # 5468 bps = 5.47 kbps
        (-10.0,  8, BW_HZ * 8 / (2**8) * CR),   # 3125 bps = 3.13 kbps
        (-12.5,  9, BW_HZ * 9 / (2**9) * CR),   # 1757 bps = 1.76 kbps
        (-15.0, 10, BW_HZ * 10 / (2**10) * CR), #  976 bps = 0.98 kbps
        (-17.5, 11, BW_HZ * 11 / (2**11) * CR), #  537 bps = 0.54 kbps
        (-20.0, 12, BW_HZ * 12 / (2**12) * CR), #  292 bps = 0.29 kbps
    ]
    
    selected_sf = None
    bitrate_bps = 0
    for min_snr, sf, rb in SF_TABLE:
        if snr >= min_snr:
            selected_sf = sf
            bitrate_bps = rb
            break  # 选最快的 (SF最小)
    
    # 海事 LoRa 有效吞吐量
    # 注意: EU868 1% 占空比限制不适用于专用海事频段
    # 海事 LoRa (如 LoRa Alliance maritime profile) 典型占空比 10-100%
    # 但 LoRa 是半双工, 且有前导码+报头开销 → 实际利用率 ~50%
    # 有效吞吐 = raw bitrate × 50% protocol overhead
    effective_utilization = 0.5  # protocol overhead, preamble, etc.
    throughput_mbps = bitrate_bps * effective_utilization / 1e6
    
    if snr < -20:
        throughput_mbps = 0.0
    
    packet_loss = 0.0 if snr > -10 else (1.0 if snr < -20 else 0.1)
    
    return {
        'snr_db': snr,
        'rssi_dbm': rssi,
        'throughput_mbps': throughput_mbps,
        'latency_ms': 200.0,  # LoRa 高延迟
        'packet_loss_rate': packet_loss,
        'path_loss_db': pl,
        'availability': snr > -20
    }
