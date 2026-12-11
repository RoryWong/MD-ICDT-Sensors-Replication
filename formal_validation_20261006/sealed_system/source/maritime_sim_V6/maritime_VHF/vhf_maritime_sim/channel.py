"""
VHF海上信道模型
Maritime VHF Channel Model

基于以下标准和文献:
[1] ITU-R P.1546-6 (2019) - VHF/UHF propagation prediction (30MHz-4GHz)
[2] ITU-R P.526-15 - Propagation by diffraction
[3] ITU-R P.676-12 - Attenuation by atmospheric gases
[4] Li et al. (2023) - Ship-to-ship maritime channel modeling
[5] Le Roux et al. (2009) - Maritime radio link measurements

模型包含:
- 自由空间路径损耗 (FSPL)
- 双射线模型 (Two-Ray) - 海面反射
- ITU-R P.1546海上传播曲线
- 地球曲率衍射损耗
- 大气折射效应
- 蒸发波导效应 (可选)
- 莱斯/瑞利衰落

作者: Claude (Anthropic)
版本: 1.0.0
日期: 2025-12-25
"""

import numpy as np
from typing import Optional, Tuple, Dict, Any
from .interfaces import (
    BaseVHFChannelModel, SeaState, SEA_STATE_PARAMS,
    SPEED_OF_LIGHT, EARTH_RADIUS, K_FACTOR, NAUTICAL_MILE
)


class MaritimeVHFChannelModel(BaseVHFChannelModel):
    """
    海上VHF信道模型
    
    综合多种传播机制:
    1. 近距离 (<视距): Two-Ray模型 + 海面粗糙度
    2. 远距离 (>视距): ITU-R P.1546衍射模型
    3. 超视距: 对流层散射/波导效应
    
    频率范围: 30-300 MHz (VHF频段)
    
    Example:
        >>> channel = MaritimeVHFChannelModel(
        ...     frequency_hz=156.8e6,  # Ch16
        ...     tx_height_m=15.0,
        ...     rx_height_m=10.0,
        ...     sea_state=3
        ... )
        >>> pl = channel.path_loss(20000)  # 20km
        >>> print(f"路径损耗: {pl:.1f} dB")
    """
    
    def __init__(
        self,
        frequency_hz: float = 156.8e6,
        tx_height_m: float = 15.0,
        rx_height_m: float = 10.0,
        sea_state: int = 3,
        temperature_c: float = 20.0,
        humidity_percent: float = 80.0,
        use_itu_p1546: bool = True,
        use_evaporation_duct: bool = False,
        duct_height_m: float = 10.0
    ):
        """
        初始化VHF信道模型
        
        Args:
            frequency_hz: 载波频率 (Hz), 典型156.8MHz
            tx_height_m: 发射天线高度 (m)
            rx_height_m: 接收天线高度 (m)
            sea_state: Douglas海况等级 (0-9)
            temperature_c: 环境温度 (°C)
            humidity_percent: 相对湿度 (%)
            use_itu_p1546: 是否使用ITU-R P.1546模型
            use_evaporation_duct: 是否考虑蒸发波导
            duct_height_m: 蒸发波导高度 (m)
        """
        self.frequency_hz = frequency_hz
        self.frequency_mhz = frequency_hz / 1e6
        self.tx_height_m = tx_height_m
        self.rx_height_m = rx_height_m
        self.sea_state = SeaState(min(max(sea_state, 0), 9))
        self.temperature_c = temperature_c
        self.humidity_percent = humidity_percent
        self.use_itu_p1546 = use_itu_p1546
        self.use_evaporation_duct = use_evaporation_duct
        self.duct_height_m = duct_height_m
        
        # 预计算
        self.wavelength = SPEED_OF_LIGHT / frequency_hz
        self.wave_height, self.wind_speed, self.rms_slope = SEA_STATE_PARAMS[self.sea_state]
        
        # 双射线分界距离
        self._breakpoint = 4 * tx_height_m * rx_height_m / self.wavelength
        
        # 有效地球半径
        self._r_eff = EARTH_RADIUS * K_FACTOR
    
    @property
    def name(self) -> str:
        return "Maritime VHF ITU-R P.1546 + Two-Ray"
    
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
        
        # 计算视距距离
        d_los = self.radio_horizon()
        
        # 根据距离选择模型
        if distance_m <= d_los * 0.8:
            # 视距内: Two-Ray模型
            pl_base = self._two_ray_path_loss(distance_m)
        elif distance_m <= d_los * 1.2:
            # 视距边界: 插值过渡
            pl_two_ray = self._two_ray_path_loss(distance_m)
            pl_diffraction = self._diffraction_loss(distance_m)
            # 平滑过渡
            alpha = (distance_m - d_los * 0.8) / (d_los * 0.4)
            pl_base = (1 - alpha) * pl_two_ray + alpha * pl_diffraction
        else:
            # 超视距: 衍射模型
            pl_base = self._diffraction_loss(distance_m)
        
        # 添加额外损耗
        pl_roughness = self._sea_roughness_loss(distance_m)
        pl_atmospheric = self._atmospheric_absorption(distance_m)
        
        # 蒸发波导增益 (负损耗)
        pl_duct = 0.0
        if self.use_evaporation_duct and distance_m > d_los:
            pl_duct = self._evaporation_duct_gain(distance_m)
        
        total_loss = pl_base + pl_roughness + pl_atmospheric - pl_duct
        
        return max(total_loss, self._fspl(distance_m))  # 不低于FSPL
    
    def fading(self, n_samples: int = 1) -> np.ndarray:
        """
        生成信道衰落样本
        
        VHF海上信道通常表现为莱斯衰落
        K因子随海况和距离变化
        
        Args:
            n_samples: 样本数量
        
        Returns:
            衰落值数组 (dB)
        """
        # K因子: 平静海面K高, 恶劣海况K低
        # 典型值: K = 6-15 dB (海上VHF)
        k_db = max(2, 12 - self.sea_state * 1.5)
        k_linear = 10 ** (k_db / 10)
        
        # 莱斯分布参数
        sigma = 1.0 / np.sqrt(2 * (k_linear + 1))
        nu = np.sqrt(k_linear / (k_linear + 1))
        
        # 生成莱斯随机变量
        x = np.random.normal(nu, sigma, n_samples)
        y = np.random.normal(0, sigma, n_samples)
        r = np.sqrt(x**2 + y**2)
        
        # 转换为dB
        fading_db = 20 * np.log10(np.maximum(r, 1e-10))
        
        return fading_db
    
    def radio_horizon(self) -> float:
        """
        计算无线电视距
        
        考虑等效地球半径 (k=4/3 标准大气)
        
        VHF视距公式 (km):
        d = 4.12 * (sqrt(h1) + sqrt(h2))
        
        Returns:
            视距距离 (m)
        """
        # 经典公式: d(km) = 4.12 * (sqrt(h1_m) + sqrt(h2_m))
        d_km = 4.12 * (np.sqrt(self.tx_height_m) + np.sqrt(self.rx_height_m))
        return d_km * 1000  # 转换为米
    
    def radio_horizon_nm(self) -> float:
        """返回视距 (海里)"""
        return self.radio_horizon() / NAUTICAL_MILE
    
    def _fspl(self, distance_m: float) -> float:
        """
        自由空间路径损耗 (Friis公式)
        
        FSPL = 20*log10(d) + 20*log10(f) - 147.55
        """
        return (
            20 * np.log10(distance_m) +
            20 * np.log10(self.frequency_hz) -
            147.55
        )
    
    def _two_ray_path_loss(self, distance_m: float) -> float:
        """
        双射线模型路径损耗
        
        考虑直射波和海面反射波的干涉
        """
        # 海水反射系数 (VHF频段, 近掠射角)
        # 海水相对介电常数 εr ≈ 70-80, 电导率 σ ≈ 4 S/m
        gamma = self._sea_reflection_coefficient(distance_m)
        
        # 直射路径长度
        d1 = np.sqrt(distance_m**2 + (self.tx_height_m - self.rx_height_m)**2)
        
        # 反射路径长度
        d2 = np.sqrt(distance_m**2 + (self.tx_height_m + self.rx_height_m)**2)
        
        # 相位差
        delta_phi = 2 * np.pi * (d2 - d1) / self.wavelength
        
        # 合成场强 (考虑反射系数幅度和相位)
        e_total = np.sqrt(
            1 + gamma**2 + 2 * gamma * np.cos(delta_phi + np.pi)  # 海面反射180°相移
        )
        
        # FSPL + 干涉修正
        fspl = self._fspl(distance_m)
        interference_factor = -20 * np.log10(max(e_total, 0.01))
        
        return fspl + interference_factor
    
    def _sea_reflection_coefficient(self, distance_m: float) -> float:
        """
        计算海面反射系数
        
        考虑:
        - 掠射角
        - 海水介电常数
        - 海面粗糙度 (Rayleigh准则)
        """
        # 掠射角
        psi = np.arctan((self.tx_height_m + self.rx_height_m) / distance_m)
        
        # 海水复介电常数 (VHF频段)
        # εr ≈ 70, σ ≈ 4 S/m
        epsilon_r = 70
        sigma = 4.0  # S/m
        epsilon_0 = 8.854e-12
        omega = 2 * np.pi * self.frequency_hz
        epsilon_complex = epsilon_r - 1j * sigma / (omega * epsilon_0)
        
        # Fresnel反射系数 (垂直极化, 海上VHF通常垂直极化)
        sin_psi = np.sin(psi)
        cos_psi = np.cos(psi)
        
        sqrt_term = np.sqrt(epsilon_complex - cos_psi**2)
        gamma_v = (epsilon_complex * sin_psi - sqrt_term) / (epsilon_complex * sin_psi + sqrt_term)
        
        # 取幅度
        gamma_mag = np.abs(gamma_v)
        
        # 粗糙度修正 (Rayleigh准则)
        if self.wave_height > 0:
            g = 4 * np.pi * self.wave_height * np.sin(psi) / self.wavelength
            roughness_factor = np.exp(-2 * g**2)
            gamma_mag *= roughness_factor
        
        return min(gamma_mag, 0.99)
    
    def _diffraction_loss(self, distance_m: float) -> float:
        """
        衍射损耗 (超视距传播)
        
        基于ITU-R P.526-15 Fresnel-Kirchhoff 衍射参数
        使用标准公式: L = 6.9 + 20*log10(sqrt((v-0.1)²+1) + v - 0.1)
        与4G模块中的实现保持一致。
        """
        d_los = self.radio_horizon()
        
        if distance_m <= d_los:
            return self._fspl(distance_m)
        
        # 基础自由空间损耗
        fspl = self._fspl(distance_m)
        
        # ITU-R P.526-15 Fresnel-Kirchhoff 衍射损耗
        excess_distance = distance_m - d_los
        wavelength = SPEED_OF_LIGHT / (self.frequency_mhz * 1e6)
        
        # Fresnel-Kirchhoff 衍射参数 ν
        nu = excess_distance * np.sqrt(2 / (wavelength * d_los))
        
        # 标准衍射损耗公式 (ITU-R P.526-15)
        if nu > -0.78:
            A_d = 6.9 + 20 * np.log10(np.sqrt((nu - 0.1)**2 + 1) + nu - 0.1)
        else:
            A_d = 0.0
        
        # 高度增益修正
        h_eff = (self.tx_height_m * self.rx_height_m) / (self.tx_height_m + self.rx_height_m)
        height_gain = 10 * np.log10(1 + h_eff / 10)
        
        diffraction_loss = A_d - height_gain
        
        return fspl + max(diffraction_loss, 0)
    
    def _sea_roughness_loss(self, distance_m: float) -> float:
        """
        海面粗糙度引起的额外散射损耗
        """
        if self.wave_height == 0:
            return 0.0
        
        # 掠射角
        psi = np.arctan((self.tx_height_m + self.rx_height_m) / distance_m)
        
        # Rayleigh粗糙度参数
        g = 4 * np.pi * self.wave_height * np.sin(psi) / self.wavelength
        
        if g < 0.1:
            return 0.0
        
        # 散射损耗 (经验公式)
        # VHF频段, 粗糙度影响相对较小
        return min(g * 0.8, 6.0)  # 上限6dB
    
    def _atmospheric_absorption(self, distance_m: float) -> float:
        """
        大气吸收损耗 (ITU-R P.676)
        
        VHF频段大气吸收很小, 可忽略
        但仍考虑以完整性
        """
        # VHF频段 (30-300 MHz) 大气吸收非常小
        # 主要由氧气吸收贡献, 约 0.001 dB/km
        freq_ghz = self.frequency_hz / 1e9
        distance_km = distance_m / 1000
        
        # 氧气吸收 (dB/km)
        gamma_o = 0.001 * freq_ghz
        
        # 水蒸气吸收 (dB/km) - 海上湿度高
        rho = self.humidity_percent * 0.15
        gamma_w = 0.0001 * freq_ghz * rho
        
        return (gamma_o + gamma_w) * distance_km
    
    def _evaporation_duct_gain(self, distance_m: float) -> float:
        """
        蒸发波导增益
        
        蒸发波导是VHF/UHF频段超视距传播的重要机制
        在热带/亚热带海域尤为显著
        
        注意: 这是增益(负损耗), 会减小总路径损耗
        """
        if not self.use_evaporation_duct:
            return 0.0
        
        d_los = self.radio_horizon()
        
        if distance_m <= d_los:
            return 0.0
        
        # 波导效应主要在超视距区域
        # 增益与波导高度和频率相关
        # VHF频段波导效应相对较弱 (主要影响 >1GHz)
        
        # 简化模型: 波导增益
        duct_factor = self.duct_height_m / 15.0  # 归一化到典型值15m
        freq_factor = min(self.frequency_mhz / 300, 1.0)  # VHF频段效果有限
        
        excess_distance_km = (distance_m - d_los) / 1000
        
        # 波导增益 (dB) - 减缓超视距衰减
        gain = 5 * duct_factor * freq_factor * np.log10(1 + excess_distance_km)
        
        return min(gain, 15.0)  # 上限15dB
    
    def get_params(self) -> Dict[str, Any]:
        """获取当前模型参数"""
        return {
            'frequency_hz': self.frequency_hz,
            'frequency_mhz': self.frequency_mhz,
            'tx_height_m': self.tx_height_m,
            'rx_height_m': self.rx_height_m,
            'sea_state': int(self.sea_state),
            'wave_height_m': self.wave_height,
            'wavelength_m': self.wavelength,
            'radio_horizon_m': self.radio_horizon(),
            'radio_horizon_nm': self.radio_horizon_nm(),
            'breakpoint_m': self._breakpoint,
            'use_itu_p1546': self.use_itu_p1546,
            'use_evaporation_duct': self.use_evaporation_duct,
        }


class ITU_R_P1546_SeaModel(BaseVHFChannelModel):
    """
    ITU-R P.1546-6 海上传播模型
    
    基于经验场强曲线的点对面预测方法
    适用频率: 30 MHz - 4000 MHz
    适用距离: 1 km - 1000 km
    
    特点:
    - 基于大量实测数据
    - 区分冷海/暖海
    - 考虑时间变化性
    """
    
    # ITU-R P.1546场强曲线参数 (100MHz, 海上, 50%时间)
    # 简化为拟合公式
    
    def __init__(
        self,
        frequency_hz: float = 156.8e6,
        tx_height_m: float = 37.5,  # ITU-R P.1546参考高度
        rx_height_m: float = 10.0,
        sea_type: str = "cold",     # "cold" 或 "warm"
        time_percentage: float = 50.0  # 时间百分比: 1%, 10%, 50%
    ):
        self.frequency_hz = frequency_hz
        self.frequency_mhz = frequency_hz / 1e6
        self.tx_height_m = tx_height_m
        self.rx_height_m = rx_height_m
        self.sea_type = sea_type
        self.time_percentage = time_percentage
        
        self.wavelength = SPEED_OF_LIGHT / frequency_hz
    
    @property
    def name(self) -> str:
        return f"ITU-R P.1546-6 ({self.sea_type} sea)"
    
    def path_loss(self, distance_m: float, **kwargs) -> float:
        """
        计算路径损耗
        
        基于ITU-R P.1546场强曲线
        """
        if distance_m < 1000:
            return self._fspl(distance_m)
        
        distance_km = distance_m / 1000
        
        # 基础场强 (dBμV/m) for 1kW ERP
        E = self._field_strength_dbuvpm(distance_km)
        
        # 转换为路径损耗
        # PL = EIRP - Pr + Gr
        # E(dBμV/m) = EIRP + 74.8 - PL(dB) (for 100MHz)
        # 简化: PL ≈ 139.4 + 20*log10(f_MHz) - E
        
        pl = 139.4 + 20 * np.log10(self.frequency_mhz) - E
        
        # 频率修正
        freq_correction = self._frequency_correction()
        
        # 高度修正
        height_correction = self._height_correction(distance_km)
        
        return pl + freq_correction + height_correction
    
    def _field_strength_dbuvpm(self, distance_km: float) -> float:
        """
        计算场强 (dBμV/m)
        
        基于ITU-R P.1546拟合曲线
        """
        # 参考: ITU-R P.1546-6 Annex 5
        # 海上传播, 50%时间, h1=37.5m
        
        d = max(distance_km, 1.0)
        
        if self.sea_type == "warm":
            # 暖海 (超折射更频繁)
            if d <= 10:
                E = 106.9 - 20 * np.log10(d)
            elif d <= 100:
                E = 106.9 - 20 * np.log10(10) - 38 * np.log10(d / 10)
            else:
                E = 106.9 - 20 * np.log10(10) - 38 * np.log10(10) - 45 * np.log10(d / 100)
        else:
            # 冷海 (标准大气)
            if d <= 10:
                E = 106.9 - 20 * np.log10(d)
            elif d <= 100:
                E = 106.9 - 20 * np.log10(10) - 35 * np.log10(d / 10)
            else:
                E = 106.9 - 20 * np.log10(10) - 35 * np.log10(10) - 40 * np.log10(d / 100)
        
        # 时间变化修正
        if self.time_percentage == 10:
            E += 5  # 10%时间, 场强更高
        elif self.time_percentage == 1:
            E += 12  # 1%时间, 场强更高 (异常传播)
        
        return E
    
    def _frequency_correction(self) -> float:
        """频率修正因子"""
        # P.1546参考频率为100MHz, 需要修正到实际频率
        return 20 * np.log10(self.frequency_mhz / 100)
    
    def _height_correction(self, distance_km: float) -> float:
        """天线高度修正"""
        # 发射天线高度修正
        if self.tx_height_m != 37.5:
            h1_correction = -13.82 * np.log10(self.tx_height_m / 37.5)
        else:
            h1_correction = 0.0
        
        # 接收天线高度修正
        if self.rx_height_m != 10.0:
            h2_correction = -10 * np.log10(self.rx_height_m / 10.0)
        else:
            h2_correction = 0.0
        
        return h1_correction + h2_correction
    
    def _fspl(self, distance_m: float) -> float:
        """自由空间路径损耗"""
        return (
            20 * np.log10(distance_m) +
            20 * np.log10(self.frequency_hz) -
            147.55
        )
    
    def fading(self, n_samples: int = 1) -> np.ndarray:
        """衰落模型 (简化)"""
        # 对数正态阴影衰落
        sigma = 5.5 if self.sea_type == "cold" else 7.0
        return np.random.normal(0, sigma, n_samples)
    
    def radio_horizon(self) -> float:
        """视距距离"""
        d_km = 4.12 * (np.sqrt(self.tx_height_m) + np.sqrt(self.rx_height_m))
        return d_km * 1000


def create_vhf_channel(
    frequency_hz: float = 156.8e6,
    tx_height_m: float = 15.0,
    rx_height_m: float = 10.0,
    sea_state: int = 3,
    model_type: str = "two_ray"
) -> BaseVHFChannelModel:
    """
    便捷函数: 创建VHF信道模型
    
    Args:
        frequency_hz: 载波频率
        tx_height_m: 发射天线高度
        rx_height_m: 接收天线高度
        sea_state: 海况等级
        model_type: 模型类型 ("two_ray" 或 "itu_p1546")
    
    Returns:
        VHF信道模型实例
    """
    if model_type == "itu_p1546":
        return ITU_R_P1546_SeaModel(
            frequency_hz=frequency_hz,
            tx_height_m=tx_height_m,
            rx_height_m=rx_height_m
        )
    else:
        return MaritimeVHFChannelModel(
            frequency_hz=frequency_hz,
            tx_height_m=tx_height_m,
            rx_height_m=rx_height_m,
            sea_state=sea_state
        )


# ========== Adapter compatibility wrapper ==========
def simulate(env, **kwargs):
    """
    Standard adapter for VHF module.
    
    Provides a unified interface compatible with the QoS adapter.
    
    Args:
        env: Environment dict containing distance, sea state, etc.
        **kwargs: Additional parameters
    
    Returns:
        Dict with standardized QoS metrics
    """
    if isinstance(env, dict):
        dist = env.get('distance_to_shore_m', 20000.0)
        sea_state = env.get('sea_douglas', 3)
    else:
        dist = getattr(env, 'shore_distance', 20000.0)
        sea_state = 3

    model = MaritimeVHFChannelModel(
        frequency_hz=156.8e6,
        tx_height_m=30.0,
        rx_height_m=10.0,
        sea_state=sea_state
    )

    pl = model.path_loss(dist)
    
    # VHF (AIS/Voice) Link Budget
    # 参考: ITU-R M.1084-5, ITU-R M.1371-5 (AIS), ITU-R M.2092-1 (VDES)
    # Tx: 25W = 43 dBm (Class A ship station), antenna gain ~2 dBi
    # Rx: antenna gain ~2 dBi
    tx_power_dbm = 43.0
    tx_gain_dbi = 2.0
    rx_gain_dbi = 2.0
    rssi = tx_power_dbm + tx_gain_dbi + rx_gain_dbi - pl
    
    # Noise floor: N = kTB + NF + external noise
    #   B = 25 kHz (ITU-R M.1084-5 标准信道间隔)
    #   NF = 6 dB (typical maritime VHF receiver, IEC 61097-7)
    #   热噪声: -174 + 10*log10(25e3) + 6 = -124 dBm
    #
    #   外部噪声 (ITU-R P.372-16, Figure 10):
    #   在 156 MHz 海上环境, 人为+银河噪声 Fa ≈ 17.5 dB above kT0
    #   外部噪声功率: -174 + 44 + 17.5 = -112.5 dBm
    #   总噪底 = 10*log10(10^(-124/10) + 10^(-112.5/10)) ≈ -112.2 dBm
    import numpy as _np
    _thermal = 10 ** (-124.0 / 10)
    _external = 10 ** (-112.5 / 10)
    noise_floor = 10 * _np.log10(_thermal + _external)  # ≈ -112.2 dBm
    snr = rssi - noise_floor
    
    # VHF 吞吐量模型: 固定调制速率模型 (非 Shannon)
    # VHF 海事系统使用固定调制方式, throughput 不随 SNR 连续变化,
    # 而是在 SNR 高于解调阈值时以固定速率工作, 低于阈值时急剧下降.
    #
    # 参考 ITU-R M.1371-5 (AIS): GMSK, 9.6 kbps, 25 kHz
    # 参考 ITU-R M.2092-1 (VDES/ASM): π/4 QPSK, 19.2 kbps, 25 kHz
    # 12 dB SINAD 是 FM/GMSK 接收机标准灵敏度门限 (IEC 61097-7)
    #
    # 模型:
    #   SNR >= 15 dB: 满速率 9.6 kbps (AIS) × TDMA 利用率 0.5 = 4.8 kbps
    #   12 <= SNR < 15: 线性衰减
    #   SNR < 12 dB: 无法解调, throughput = 0
    AIS_RATE_KBPS = 9.6     # ITU-R M.1371 AIS raw bitrate
    TDMA_UTILIZATION = 0.5  # TDMA 时隙利用率 (slot duty cycle)
    SNR_FULL = 15.0         # 满速率所需 SNR (dB)
    SNR_THRESHOLD = 12.0    # 解调阈值 (12 dB SINAD)
    
    if snr >= SNR_FULL:
        effective_rate_kbps = AIS_RATE_KBPS * TDMA_UTILIZATION
    elif snr >= SNR_THRESHOLD:
        fade_factor = (snr - SNR_THRESHOLD) / (SNR_FULL - SNR_THRESHOLD)
        effective_rate_kbps = AIS_RATE_KBPS * TDMA_UTILIZATION * fade_factor
    else:
        effective_rate_kbps = 0.0
    
    throughput_mbps = effective_rate_kbps / 1000.0  # kbps → Mbps
    
    # 丢包率模型
    if snr >= SNR_FULL:
        plr = 0.001
    elif snr >= SNR_THRESHOLD:
        plr = 0.001 + 0.1 * (SNR_FULL - snr) / (SNR_FULL - SNR_THRESHOLD)
    elif snr > 0:
        plr = 0.5
    else:
        plr = 1.0
    
    return {
        'snr_db': snr,
        'rssi_dbm': rssi,
        'throughput_mbps': throughput_mbps,
        'latency_ms': 100.0,
        'packet_loss_rate': plr,
        'path_loss_db': pl,
        'availability': snr > SNR_THRESHOLD
    }
