"""
LoRa物理层模型
LoRa Physical Layer Model

基于Semtech官方文档:
[1] SX1276/77/78/79 Datasheet, Rev. 7
[2] AN1200.22 "LoRa Modulation Basics"
[3] AN1200.13 "LoRa Modem Design Guide"

包含:
- 扩频因子 (SF7-SF12)
- 带宽配置 (125/250/500 kHz)
- 编码率 (4/5, 4/6, 4/7, 4/8)
- 灵敏度计算
- 空中时间 (ToA) 计算
- 误码率/包错误率模型

作者: Claude (Anthropic)
版本: 1.0.0
日期: 2025-12-25
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple, Optional


# ============================================================================
# LoRa参数表 (Semtech SX1276)
# ============================================================================

# 灵敏度表: SF -> BW (kHz) -> 灵敏度 (dBm)
SENSITIVITY_TABLE: Dict[int, Dict[int, float]] = {
    7:  {125: -123.0, 250: -120.0, 500: -117.0},
    8:  {125: -126.0, 250: -123.0, 500: -120.0},
    9:  {125: -129.0, 250: -126.0, 500: -123.0},
    10: {125: -132.0, 250: -129.0, 500: -126.0},
    11: {125: -134.5, 250: -131.5, 500: -128.5},
    12: {125: -137.0, 250: -134.0, 500: -131.0},
}

# SNR解调阈值: SF -> 最小SNR (dB)
SNR_THRESHOLD: Dict[int, float] = {
    7:  -7.5,
    8:  -10.0,
    9:  -12.5,
    10: -15.0,
    11: -17.5,
    12: -20.0,
}

# 编码率映射
CODING_RATE_MAP: Dict[str, int] = {
    "4/5": 1,
    "4/6": 2,
    "4/7": 3,
    "4/8": 4,
}

# 默认噪声系数
NOISE_FIGURE_DB = 6.0


# ============================================================================
# LoRa配置类
# ============================================================================

@dataclass
class LoRaConfig:
    """
    LoRa调制参数配置
    
    Attributes:
        spreading_factor: 扩频因子 (7-12)
        bandwidth_khz: 带宽 (125, 250, 500 kHz)
        coding_rate: 编码率 ("4/5", "4/6", "4/7", "4/8")
        preamble_symbols: 前导码符号数 (默认8)
        payload_bytes: 载荷字节数
        crc_enabled: 是否启用CRC
        explicit_header: 是否使用显式头
        low_data_rate_optimize: 低数据率优化 (自动设置)
    """
    spreading_factor: int = 10
    bandwidth_khz: int = 125
    coding_rate: str = "4/5"
    preamble_symbols: int = 8
    payload_bytes: int = 20
    crc_enabled: bool = True
    explicit_header: bool = True
    low_data_rate_optimize: bool = False
    
    def __post_init__(self):
        # 验证参数
        if self.spreading_factor not in range(7, 13):
            raise ValueError(f"SF必须为7-12, 当前: {self.spreading_factor}")
        if self.bandwidth_khz not in [125, 250, 500]:
            raise ValueError(f"BW必须为125/250/500, 当前: {self.bandwidth_khz}")
        if self.coding_rate not in CODING_RATE_MAP:
            raise ValueError(f"CR必须为4/5,4/6,4/7,4/8, 当前: {self.coding_rate}")
        
        # 自动启用低数据率优化 (符号时间>16ms时)
        symbol_time_ms = (2 ** self.spreading_factor) / (self.bandwidth_khz * 1000) * 1000
        if symbol_time_ms > 16:
            self.low_data_rate_optimize = True
    
    @property
    def sensitivity_dbm(self) -> float:
        """接收灵敏度 (dBm)"""
        return SENSITIVITY_TABLE[self.spreading_factor][self.bandwidth_khz]
    
    @property
    def snr_threshold_db(self) -> float:
        """SNR解调阈值 (dB)"""
        return SNR_THRESHOLD[self.spreading_factor]
    
    @property
    def symbol_time_ms(self) -> float:
        """符号时间 (ms)"""
        return (2 ** self.spreading_factor) / (self.bandwidth_khz * 1000) * 1000
    
    @property
    def data_rate_bps(self) -> float:
        """数据速率 (bps)"""
        cr = CODING_RATE_MAP[self.coding_rate]
        return (
            self.spreading_factor * 
            (4 / (4 + cr)) * 
            self.bandwidth_khz * 1000 / 
            (2 ** self.spreading_factor)
        )
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            'spreading_factor': self.spreading_factor,
            'bandwidth_khz': self.bandwidth_khz,
            'coding_rate': self.coding_rate,
            'sensitivity_dbm': self.sensitivity_dbm,
            'snr_threshold_db': self.snr_threshold_db,
            'data_rate_bps': self.data_rate_bps,
        }


# ============================================================================
# LoRa物理层处理
# ============================================================================

class LoRaPhysicalLayer:
    """
    LoRa物理层处理器
    
    提供:
    - 空中时间计算
    - 链路预算计算
    - 接收判决
    - 误码率计算
    
    Example:
        >>> phy = LoRaPhysicalLayer(LoRaConfig(spreading_factor=10))
        >>> toa = phy.time_on_air()
        >>> print(f"空中时间: {toa:.1f} ms")
    """
    
    def __init__(self, config: Optional[LoRaConfig] = None):
        """
        初始化物理层
        
        Args:
            config: LoRa配置, None则使用默认值
        """
        self.config = config or LoRaConfig()
        self._update_noise_floor()
    
    def _update_noise_floor(self):
        """更新噪声底"""
        # 热噪声 + 带宽 + 噪声系数
        self.noise_floor_dbm = (
            -174 + 
            10 * np.log10(self.config.bandwidth_khz * 1000) + 
            NOISE_FIGURE_DB
        )
    
    def configure(
        self,
        spreading_factor: Optional[int] = None,
        bandwidth_khz: Optional[int] = None,
        coding_rate: Optional[str] = None,
        payload_bytes: Optional[int] = None
    ):
        """更新配置"""
        if spreading_factor is not None:
            self.config.spreading_factor = spreading_factor
        if bandwidth_khz is not None:
            self.config.bandwidth_khz = bandwidth_khz
        if coding_rate is not None:
            self.config.coding_rate = coding_rate
        if payload_bytes is not None:
            self.config.payload_bytes = payload_bytes
        
        self.config.__post_init__()
        self._update_noise_floor()
    
    def time_on_air(self, payload_bytes: Optional[int] = None) -> float:
        """
        计算空中传输时间 (Semtech AN1200.13)
        
        Args:
            payload_bytes: 载荷字节数, None使用配置值
        
        Returns:
            空中时间 (ms)
        """
        sf = self.config.spreading_factor
        bw = self.config.bandwidth_khz * 1000
        cr = CODING_RATE_MAP[self.config.coding_rate]
        pl = payload_bytes if payload_bytes is not None else self.config.payload_bytes
        
        # 符号时间
        t_sym = (2 ** sf) / bw * 1000  # ms
        
        # 前导码时间
        t_preamble = (self.config.preamble_symbols + 4.25) * t_sym
        
        # 载荷符号数计算
        de = 1 if self.config.low_data_rate_optimize else 0
        h = 0 if self.config.explicit_header else 1
        crc = 1 if self.config.crc_enabled else 0
        
        numerator = 8 * pl - 4 * sf + 28 + 16 * crc - 20 * h
        denominator = 4 * (sf - 2 * de)
        
        n_payload = 8 + max(0, np.ceil(numerator / denominator) * (cr + 4))
        
        # 总时间
        t_payload = n_payload * t_sym
        
        return t_preamble + t_payload
    
    def calculate_snr(self, rssi_dbm: float) -> float:
        """
        计算信噪比
        
        Args:
            rssi_dbm: 接收信号强度 (dBm)
        
        Returns:
            SNR (dB)
        """
        return rssi_dbm - self.noise_floor_dbm
    
    def is_received(self, rssi_dbm: float, snr_db: Optional[float] = None) -> bool:
        """
        判断数据包是否成功接收
        
        Args:
            rssi_dbm: RSSI (dBm)
            snr_db: SNR (dB), None则自动计算
        
        Returns:
            是否成功接收
        """
        # 条件1: RSSI高于灵敏度
        if rssi_dbm < self.config.sensitivity_dbm:
            return False
        
        # 条件2: SNR高于阈值
        if snr_db is None:
            snr_db = self.calculate_snr(rssi_dbm)
        
        if snr_db < self.config.snr_threshold_db:
            return False
        
        return True
    
    def calculate_ber(self, snr_db: float) -> float:
        """
        计算误码率 (经验模型)
        
        Args:
            snr_db: 信噪比 (dB)
        
        Returns:
            BER (0-0.5)
        """
        margin = snr_db - self.config.snr_threshold_db
        
        if margin < -10:
            return 0.5
        elif margin > 15:
            return 1e-7
        else:
            return 0.5 * np.exp(-0.5 * margin)
    
    def calculate_per(self, snr_db: float, payload_bytes: Optional[int] = None) -> float:
        """
        计算包错误率
        
        Args:
            snr_db: 信噪比 (dB)
            payload_bytes: 载荷字节数
        
        Returns:
            PER (0-1)
        """
        ber = self.calculate_ber(snr_db)
        pl = payload_bytes if payload_bytes is not None else self.config.payload_bytes
        n_bits = pl * 8
        
        # FEC编码增益
        cr = CODING_RATE_MAP[self.config.coding_rate]
        effective_ber = ber ** ((4 + cr) / 4)
        
        per = 1 - (1 - effective_ber) ** n_bits
        return min(per, 1.0)
    
    def link_budget(
        self,
        tx_power_dbm: float = 14.0,
        tx_gain_dbi: float = 2.15,
        rx_gain_dbi: float = 2.15,
        margin_db: float = 10.0
    ) -> Dict[str, float]:
        """
        计算链路预算
        
        Args:
            tx_power_dbm: 发射功率
            tx_gain_dbi: 发射天线增益
            rx_gain_dbi: 接收天线增益
            margin_db: 链路余量
        
        Returns:
            链路预算字典
        """
        eirp = tx_power_dbm + tx_gain_dbi
        sensitivity = self.config.sensitivity_dbm
        max_path_loss = eirp + rx_gain_dbi - sensitivity - margin_db
        
        return {
            'tx_power_dbm': tx_power_dbm,
            'tx_gain_dbi': tx_gain_dbi,
            'rx_gain_dbi': rx_gain_dbi,
            'eirp_dbm': eirp,
            'sensitivity_dbm': sensitivity,
            'margin_db': margin_db,
            'max_path_loss_db': max_path_loss,
            'noise_floor_dbm': self.noise_floor_dbm,
        }
    
    def get_info(self) -> dict:
        """获取物理层信息"""
        return {
            **self.config.to_dict(),
            'time_on_air_ms': self.time_on_air(),
            'noise_floor_dbm': self.noise_floor_dbm,
        }


# ============================================================================
# 便捷函数
# ============================================================================

def get_sensitivity(sf: int, bw_khz: int = 125) -> float:
    """获取灵敏度"""
    return SENSITIVITY_TABLE[sf][bw_khz]


def get_snr_threshold(sf: int) -> float:
    """获取SNR阈值"""
    return SNR_THRESHOLD[sf]


def calculate_toa(
    sf: int = 10,
    bw_khz: int = 125,
    payload_bytes: int = 20,
    cr: str = "4/5"
) -> float:
    """
    快速计算空中时间
    
    Args:
        sf: 扩频因子
        bw_khz: 带宽
        payload_bytes: 载荷字节数
        cr: 编码率
    
    Returns:
        空中时间 (ms)
    """
    config = LoRaConfig(
        spreading_factor=sf,
        bandwidth_khz=bw_khz,
        coding_rate=cr,
        payload_bytes=payload_bytes
    )
    phy = LoRaPhysicalLayer(config)
    return phy.time_on_air()


def create_phy(
    sf: int = 10,
    bw_khz: int = 125,
    cr: str = "4/5",
    payload_bytes: int = 20
) -> LoRaPhysicalLayer:
    """
    便捷函数: 创建物理层实例
    """
    config = LoRaConfig(
        spreading_factor=sf,
        bandwidth_khz=bw_khz,
        coding_rate=cr,
        payload_bytes=payload_bytes
    )
    return LoRaPhysicalLayer(config)
