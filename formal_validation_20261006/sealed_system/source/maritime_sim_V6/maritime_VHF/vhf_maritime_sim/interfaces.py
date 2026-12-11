"""
VHF海上通信仿真接口定义
Maritime VHF Communication Simulation Interfaces

定义了VHF仿真的枚举类型、数据结构和抽象基类。

技术标准参考:
[1] ITU-R M.1084-5 - Maritime VHF channels (156-174 MHz)
[2] ITU-R M.493 - Digital Selective Calling (DSC)
[3] ITU-R P.1546-6 - VHF propagation prediction
[4] IEC 61097-7 - Shipborne VHF radiotelephone

作者: Claude (Anthropic)
版本: 1.0.0
日期: 2025-12-25
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any, Optional, Union
from enum import Enum, IntEnum
from datetime import datetime
import numpy as np
import json


# ============================================================================
# VHF信道定义 (ITU-R M.1084-5, Radio Regulations Appendix 18)
# ============================================================================

class VHFChannel(Enum):
    """
    国际VHF海事信道
    
    基于ITU Radio Regulations Appendix 18
    频率范围: 156.025-162.025 MHz
    """
    # 遇险与安全信道
    CH16 = (16, 156.800, 156.800, "国际遇险/呼叫/安全")
    CH70 = (70, 156.525, 156.525, "DSC遇险/安全/呼叫")
    CH06 = (6, 156.300, 156.300, "船间安全通信")
    CH13 = (13, 156.650, 156.650, "船间航行安全")
    
    # 港口作业信道
    CH12 = (12, 156.600, 156.600, "港口作业")
    CH14 = (14, 156.700, 156.700, "港口作业")
    CH20 = (20, 157.000, 161.600, "港口作业")
    CH22 = (22, 157.100, 161.700, "海岸警卫队")
    
    # 船间通信信道
    CH08 = (8, 156.400, 156.400, "商业船间")
    CH09 = (9, 156.450, 156.450, "商业船间")
    CH10 = (10, 156.500, 156.500, "商业船间")
    CH67 = (67, 156.375, 156.375, "英国小船安全")
    CH72 = (72, 156.625, 156.625, "船间")
    CH77 = (77, 156.875, 156.875, "船间")
    
    # AIS信道
    AIS1 = (87, 161.975, 161.975, "AIS 1")
    AIS2 = (88, 162.025, 162.025, "AIS 2")
    
    def __init__(self, number: int, tx_freq: float, rx_freq: float, description: str):
        self.number = number
        self.tx_freq_mhz = tx_freq
        self.rx_freq_mhz = rx_freq
        self.description = description
    
    @property
    def frequency_hz(self) -> float:
        """返回发射频率 (Hz)"""
        return self.tx_freq_mhz * 1e6
    
    @property
    def is_simplex(self) -> bool:
        """是否为单工信道"""
        return self.tx_freq_mhz == self.rx_freq_mhz
    
    @classmethod
    def from_number(cls, number: int) -> 'VHFChannel':
        """根据信道号获取信道"""
        for ch in cls:
            if ch.number == number:
                return ch
        raise ValueError(f"未知信道号: {number}")


class VHFRadioClass(Enum):
    """
    VHF无线电设备等级 (GMDSS)
    
    基于IMO SOLAS要求
    """
    CLASS_A = "A"   # 25W 船载固定台
    CLASS_D = "D"   # 25W/1W 手持便携台
    HANDHELD = "H"  # 5W/1W 手持台 (非GMDSS)


class SeaState(IntEnum):
    """Douglas海况等级 (0-9)"""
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


# 海况参数表: (波高m, 风速m/s, RMS坡度)
SEA_STATE_PARAMS = {
    SeaState.CALM_GLASSY:   (0.0,   0.0,  0.001),
    SeaState.CALM_RIPPLED:  (0.05,  1.5,  0.005),
    SeaState.SMOOTH:        (0.25,  3.4,  0.015),
    SeaState.SLIGHT:        (0.75,  5.5,  0.025),
    SeaState.MODERATE:      (1.5,   8.0,  0.040),
    SeaState.ROUGH:         (2.75, 10.8,  0.055),
    SeaState.VERY_ROUGH:    (4.5,  13.9,  0.070),
    SeaState.HIGH:          (7.0,  17.2,  0.085),
    SeaState.VERY_HIGH:    (10.0,  20.8,  0.100),
    SeaState.PHENOMENAL:   (14.0,  24.5,  0.120),
}


# ============================================================================
# VHF设备参数 (IEC 61097-7, ITU-R M.489)
# ============================================================================

# VHF无线电设备典型参数
VHF_RADIO_SPECS = {
    VHFRadioClass.CLASS_A: {
        'tx_power_high_w': 25.0,      # 高功率 (W)
        'tx_power_low_w': 1.0,        # 低功率 (W)
        'sensitivity_dbm': -107.0,    # 12dB SINAD灵敏度
        'antenna_gain_dbi': 3.0,      # 典型船载天线增益
        'noise_figure_db': 6.0,       # 接收机噪声系数
        'channel_bandwidth_khz': 25.0,
        'description': 'GMDSS Class A 船载固定台'
    },
    VHFRadioClass.CLASS_D: {
        'tx_power_high_w': 25.0,
        'tx_power_low_w': 1.0,
        'sensitivity_dbm': -107.0,
        'antenna_gain_dbi': 0.0,      # 手持橡胶天线
        'noise_figure_db': 8.0,
        'channel_bandwidth_khz': 25.0,
        'description': 'GMDSS Class D 便携台'
    },
    VHFRadioClass.HANDHELD: {
        'tx_power_high_w': 5.0,
        'tx_power_low_w': 1.0,
        'sensitivity_dbm': -109.0,
        'antenna_gain_dbi': -2.0,     # 短天线
        'noise_figure_db': 10.0,
        'channel_bandwidth_khz': 25.0,
        'description': '非GMDSS手持台'
    },
}

# 物理常量
SPEED_OF_LIGHT = 299792458.0    # m/s
BOLTZMANN = 1.38e-23            # J/K
EARTH_RADIUS = 6371000.0        # m
K_FACTOR = 4.0 / 3.0            # 等效地球半径因子
NAUTICAL_MILE = 1852.0          # 1海里 = 1852米


# ============================================================================
# 数据类
# ============================================================================

@dataclass
class VHFConfig:
    """
    VHF仿真配置参数
    """
    # 距离参数
    distance_m: float = 20000.0           # 传输距离 (m)
    distance_nm: float = None             # 传输距离 (海里), 自动计算
    
    # 仿真参数
    num_transmissions: int = 1000         # 传输次数
    transmission_interval_s: float = 1.0  # 传输间隔 (s)
    
    # 信道参数
    channel: int = 16                     # VHF信道号
    frequency_hz: float = None            # 载波频率, 自动从信道获取
    
    # 发射参数
    tx_radio_class: str = "A"             # 发射端设备等级
    tx_power_mode: str = "high"           # 功率模式 (high/low)
    tx_power_dbm: float = None            # 发射功率, 自动计算
    tx_antenna_height_m: float = 15.0     # 发射天线高度
    tx_antenna_gain_dbi: float = None     # 发射天线增益, 自动获取
    
    # 接收参数
    rx_radio_class: str = "A"             # 接收端设备等级
    rx_antenna_height_m: float = 10.0     # 接收天线高度
    rx_antenna_gain_dbi: float = None     # 接收天线增益, 自动获取
    rx_sensitivity_dbm: float = None      # 接收灵敏度, 自动获取
    
    # 环境参数
    sea_state: int = 3                    # 海况等级 (0-9)
    temperature_c: float = 20.0           # 环境温度
    humidity_percent: float = 80.0        # 相对湿度
    atmospheric_pressure_hpa: float = 1013.25  # 大气压
    
    # 随机种子
    random_seed: Optional[int] = None
    
    def __post_init__(self):
        """自动填充参数"""
        # 距离转换
        if self.distance_nm is None:
            self.distance_nm = self.distance_m / NAUTICAL_MILE
        else:
            self.distance_m = self.distance_nm * NAUTICAL_MILE
        
        # 获取信道频率
        if self.frequency_hz is None:
            try:
                ch = VHFChannel.from_number(self.channel)
                self.frequency_hz = ch.frequency_hz
            except ValueError:
                self.frequency_hz = 156.8e6  # 默认Ch16
        
        # 获取发射参数
        tx_class = VHFRadioClass(self.tx_radio_class)
        tx_specs = VHF_RADIO_SPECS[tx_class]
        
        if self.tx_power_dbm is None:
            power_w = tx_specs['tx_power_high_w'] if self.tx_power_mode == 'high' else tx_specs['tx_power_low_w']
            self.tx_power_dbm = 10 * np.log10(power_w * 1000)  # W -> dBm
        
        if self.tx_antenna_gain_dbi is None:
            self.tx_antenna_gain_dbi = tx_specs['antenna_gain_dbi']
        
        # 获取接收参数
        rx_class = VHFRadioClass(self.rx_radio_class)
        rx_specs = VHF_RADIO_SPECS[rx_class]
        
        if self.rx_antenna_gain_dbi is None:
            self.rx_antenna_gain_dbi = rx_specs['antenna_gain_dbi']
        
        if self.rx_sensitivity_dbm is None:
            self.rx_sensitivity_dbm = rx_specs['sensitivity_dbm']
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'VHFConfig':
        """从字典创建"""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)
    
    def to_json(self) -> str:
        """转换为JSON"""
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'VHFConfig':
        """从JSON创建"""
        return cls.from_dict(json.loads(json_str))


@dataclass
class TransmissionResult:
    """单次传输结果"""
    transmission_id: int
    timestamp_s: float
    is_successful: bool
    rssi_dbm: float
    snr_db: float
    path_loss_db: float
    fading_db: float
    distance_m: float
    sinad_db: float = 0.0  # 信纳比 (FM特有)


@dataclass 
class VHFSimulationResult:
    """
    VHF仿真输出结果
    """
    # 元信息
    protocol: str = "VHF"
    environment: str = "maritime"
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    # 配置摘要
    channel: int = 16
    frequency_mhz: float = 156.8
    distance_m: float = 0.0
    distance_nm: float = 0.0
    tx_power_dbm: float = 0.0
    sea_state: int = 3
    
    # 统计结果
    total_transmissions: int = 0
    successful_transmissions: int = 0
    failed_transmissions: int = 0
    
    # 核心指标
    success_rate: float = 0.0           # 通信成功率 (0-1)
    avg_rssi_dbm: float = 0.0           # 平均RSSI
    avg_snr_db: float = 0.0             # 平均SNR
    avg_sinad_db: float = 0.0           # 平均SINAD (FM)
    avg_path_loss_db: float = 0.0       # 平均路径损耗
    
    # 统计分布
    rssi_std_db: float = 0.0
    rssi_min_dbm: float = 0.0
    rssi_max_dbm: float = 0.0
    snr_std_db: float = 0.0
    
    # 链路预算
    link_margin_db: float = 0.0
    sensitivity_dbm: float = -107.0
    radio_horizon_m: float = 0.0
    radio_horizon_nm: float = 0.0
    
    # 详细数据
    transmission_results: List[TransmissionResult] = field(default_factory=list)
    
    # 扩展信息
    extra: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self, include_transmissions: bool = False) -> Dict[str, Any]:
        """转换为字典"""
        result = {
            'protocol': self.protocol,
            'environment': self.environment,
            'timestamp': self.timestamp,
            'channel': self.channel,
            'frequency_mhz': self.frequency_mhz,
            'distance_m': self.distance_m,
            'distance_nm': self.distance_nm,
            'tx_power_dbm': self.tx_power_dbm,
            'sea_state': self.sea_state,
            'total_transmissions': self.total_transmissions,
            'successful_transmissions': self.successful_transmissions,
            'failed_transmissions': self.failed_transmissions,
            'success_rate': self.success_rate,
            'avg_rssi_dbm': self.avg_rssi_dbm,
            'avg_snr_db': self.avg_snr_db,
            'avg_sinad_db': self.avg_sinad_db,
            'avg_path_loss_db': self.avg_path_loss_db,
            'rssi_std_db': self.rssi_std_db,
            'rssi_min_dbm': self.rssi_min_dbm,
            'rssi_max_dbm': self.rssi_max_dbm,
            'snr_std_db': self.snr_std_db,
            'link_margin_db': self.link_margin_db,
            'sensitivity_dbm': self.sensitivity_dbm,
            'radio_horizon_m': self.radio_horizon_m,
            'radio_horizon_nm': self.radio_horizon_nm,
            'extra': self.extra,
        }
        if include_transmissions:
            result['transmission_results'] = [asdict(t) for t in self.transmission_results]
        return result
    
    def to_json(self, include_transmissions: bool = False) -> str:
        """转换为JSON"""
        return json.dumps(self.to_dict(include_transmissions), indent=2)
    
    def summary(self) -> str:
        """返回简短摘要"""
        return (
            f"[VHF Ch{self.channel}@{self.distance_nm:.1f}nm] "
            f"Success={self.success_rate*100:.1f}%, "
            f"RSSI={self.avg_rssi_dbm:.1f}dBm, "
            f"SNR={self.avg_snr_db:.1f}dB, "
            f"Margin={self.link_margin_db:.1f}dB"
        )


# ============================================================================
# 抽象基类
# ============================================================================

class BaseVHFChannelModel(ABC):
    """VHF信道模型抽象基类"""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """模型名称"""
        pass
    
    @abstractmethod
    def path_loss(self, distance_m: float, **kwargs) -> float:
        """计算路径损耗 (dB)"""
        pass
    
    @abstractmethod
    def fading(self, n_samples: int = 1) -> np.ndarray:
        """生成衰落样本 (dB)"""
        pass


class BaseVHFSimulator(ABC):
    """VHF仿真器抽象基类"""
    
    @property
    @abstractmethod
    def protocol(self) -> str:
        """协议名称"""
        pass
    
    @abstractmethod
    def run(self, config: VHFConfig) -> VHFSimulationResult:
        """运行仿真"""
        pass


# ============================================================================
# 仿真器注册表
# ============================================================================

class VHFSimulatorRegistry:
    """VHF仿真器注册表"""
    
    _registry: Dict[str, type] = {}
    
    @classmethod
    def register(cls, name: str):
        """装饰器: 注册仿真器"""
        def decorator(simulator_class: type):
            cls._registry[name.lower()] = simulator_class
            return simulator_class
        return decorator
    
    @classmethod
    def create(cls, name: str = "vhf", **kwargs) -> BaseVHFSimulator:
        """创建仿真器实例"""
        key = name.lower()
        if key not in cls._registry:
            available = list(cls._registry.keys())
            raise ValueError(f"未知仿真器 '{name}'. 可用: {available}")
        return cls._registry[key](**kwargs)
    
    @classmethod
    def list_available(cls) -> List[str]:
        """列出所有已注册的仿真器"""
        return list(cls._registry.keys())
