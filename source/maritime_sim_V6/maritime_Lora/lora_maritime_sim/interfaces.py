"""
通信仿真接口定义
Communication Simulation Interfaces

定义了统一的抽象基类、枚举类型和数据结构，
便于后续扩展其他通信协议。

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
# 枚举类型
# ============================================================================

class ProtocolType(Enum):
    """通信协议类型"""
    LORA = "LoRa"
    LORAWAN = "LoRaWAN"
    NBIOT = "NB-IoT"
    LTE_M = "LTE-M"
    SIGFOX = "SigFox"
    WIFI = "WiFi"
    ZIGBEE = "ZigBee"
    AIS = "AIS"
    VHF = "VHF"
    SATELLITE = "Satellite"
    CUSTOM = "Custom"


class EnvironmentType(Enum):
    """环境类型"""
    MARITIME = "maritime"
    URBAN = "urban"
    SUBURBAN = "suburban"
    RURAL = "rural"
    INDOOR = "indoor"
    UNDERWATER = "underwater"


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
# 数据类
# ============================================================================

@dataclass
class Position:
    """三维位置坐标"""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    
    def distance_to(self, other: 'Position') -> float:
        """计算到另一点的3D欧氏距离"""
        return np.sqrt(
            (self.x - other.x)**2 + 
            (self.y - other.y)**2 + 
            (self.z - other.z)**2
        )
    
    def distance_2d(self, other: 'Position') -> float:
        """计算2D水平距离"""
        return np.sqrt(
            (self.x - other.x)**2 + 
            (self.y - other.y)**2
        )


@dataclass
class SimulationConfig:
    """
    仿真配置参数
    
    这是外部程序调用仿真器时传入的标准化输入格式。
    """
    # 基本参数
    distance_m: float = 10000.0
    num_packets: int = 1000
    packet_interval_s: float = 0.2
    
    # 发射参数
    tx_power_dbm: float = 14.0
    tx_antenna_gain_dbi: float = 2.15
    rx_antenna_gain_dbi: float = 2.15
    
    # LoRa参数
    spreading_factor: int = 10
    bandwidth_khz: int = 125
    coding_rate: str = "4/5"
    payload_bytes: int = 20
    
    # 环境参数
    frequency_hz: float = 868e6
    tx_height_m: float = 15.0
    rx_height_m: float = 15.0
    sea_state: int = 3
    temperature_c: float = 20.0
    humidity_percent: float = 80.0
    
    # 随机种子
    random_seed: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SimulationConfig':
        """从字典创建"""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)
    
    def to_json(self) -> str:
        """转换为JSON"""
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> 'SimulationConfig':
        """从JSON创建"""
        return cls.from_dict(json.loads(json_str))


@dataclass
class PacketResult:
    """单个数据包传输结果"""
    packet_id: int
    timestamp_s: float
    is_received: bool
    rssi_dbm: float
    snr_db: float
    path_loss_db: float
    fading_db: float
    distance_m: float
    latency_ms: float


@dataclass
class SimulationResult:
    """
    仿真输出结果
    
    这是仿真器返回的标准化输出格式。
    """
    # 元信息
    protocol: str = "LoRa"
    environment: str = "maritime"
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    # 配置摘要
    distance_m: float = 0.0
    tx_power_dbm: float = 0.0
    spreading_factor: int = 10
    bandwidth_khz: int = 125
    sea_state: int = 3
    
    # 统计结果
    total_packets: int = 0
    received_packets: int = 0
    lost_packets: int = 0
    
    # 核心指标
    pdr: float = 0.0                    # Packet Delivery Ratio (0-1)
    plr: float = 0.0                    # Packet Loss Ratio (0-1)
    avg_rssi_dbm: float = 0.0
    avg_snr_db: float = 0.0
    avg_path_loss_db: float = 0.0
    avg_latency_ms: float = 0.0
    
    # 统计分布
    rssi_std_db: float = 0.0
    rssi_min_dbm: float = 0.0
    rssi_max_dbm: float = 0.0
    snr_std_db: float = 0.0
    
    # 链路预算
    link_margin_db: float = 0.0
    sensitivity_dbm: float = -132.0
    
    # 详细数据 (可选)
    packet_results: List[PacketResult] = field(default_factory=list)
    
    # 扩展信息
    extra: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self, include_packets: bool = False) -> Dict[str, Any]:
        """转换为字典"""
        result = {
            'protocol': self.protocol,
            'environment': self.environment,
            'timestamp': self.timestamp,
            'distance_m': self.distance_m,
            'tx_power_dbm': self.tx_power_dbm,
            'spreading_factor': self.spreading_factor,
            'bandwidth_khz': self.bandwidth_khz,
            'sea_state': self.sea_state,
            'total_packets': self.total_packets,
            'received_packets': self.received_packets,
            'lost_packets': self.lost_packets,
            'pdr': self.pdr,
            'plr': self.plr,
            'avg_rssi_dbm': self.avg_rssi_dbm,
            'avg_snr_db': self.avg_snr_db,
            'avg_path_loss_db': self.avg_path_loss_db,
            'avg_latency_ms': self.avg_latency_ms,
            'rssi_std_db': self.rssi_std_db,
            'rssi_min_dbm': self.rssi_min_dbm,
            'rssi_max_dbm': self.rssi_max_dbm,
            'snr_std_db': self.snr_std_db,
            'link_margin_db': self.link_margin_db,
            'sensitivity_dbm': self.sensitivity_dbm,
            'extra': self.extra,
        }
        if include_packets:
            result['packet_results'] = [asdict(p) for p in self.packet_results]
        return result
    
    def to_json(self, include_packets: bool = False) -> str:
        """转换为JSON"""
        return json.dumps(self.to_dict(include_packets), indent=2)
    
    def summary(self) -> str:
        """返回简短摘要"""
        return (
            f"[{self.protocol}@{self.distance_m/1000:.1f}km] "
            f"PDR={self.pdr*100:.2f}%, "
            f"RSSI={self.avg_rssi_dbm:.1f}dBm, "
            f"SNR={self.avg_snr_db:.1f}dB, "
            f"Margin={self.link_margin_db:.1f}dB"
        )


# ============================================================================
# 抽象基类
# ============================================================================

class BaseChannelModel(ABC):
    """
    信道模型抽象基类
    
    所有信道模型（海上、城市、室内等）都应继承此类。
    """
    
    @property
    @abstractmethod
    def name(self) -> str:
        """模型名称"""
        pass
    
    @abstractmethod
    def path_loss(self, distance_m: float, **kwargs) -> float:
        """
        计算路径损耗
        
        Args:
            distance_m: 距离 (m)
        
        Returns:
            路径损耗 (dB)
        """
        pass
    
    @abstractmethod
    def fading(self, n_samples: int = 1) -> np.ndarray:
        """
        生成信道衰落样本
        
        Args:
            n_samples: 样本数量
        
        Returns:
            衰落值数组 (dB)
        """
        pass
    
    def received_power(
        self,
        tx_power_dbm: float,
        tx_gain_dbi: float,
        rx_gain_dbi: float,
        distance_m: float,
        include_fading: bool = True
    ) -> float:
        """计算接收功率"""
        pl = self.path_loss(distance_m)
        rx_power = tx_power_dbm + tx_gain_dbi + rx_gain_dbi - pl
        if include_fading:
            rx_power += self.fading(1)[0]
        return rx_power


class BaseSimulator(ABC):
    """
    通信仿真器抽象基类
    
    所有协议仿真器都应继承此类并实现run方法。
    """
    
    @property
    @abstractmethod
    def protocol(self) -> str:
        """协议名称"""
        pass
    
    @abstractmethod
    def run(self, config: SimulationConfig) -> SimulationResult:
        """
        运行仿真
        
        Args:
            config: 仿真配置
        
        Returns:
            仿真结果
        """
        pass
    
    def info(self) -> Dict[str, Any]:
        """获取仿真器信息"""
        return {'protocol': self.protocol}


# ============================================================================
# 仿真器注册表 (工厂模式)
# ============================================================================

class SimulatorRegistry:
    """
    仿真器注册表
    
    用于注册和创建不同协议的仿真器。
    """
    
    _registry: Dict[str, type] = {}
    
    @classmethod
    def register(cls, name: str):
        """装饰器: 注册仿真器"""
        def decorator(simulator_class: type):
            cls._registry[name.lower()] = simulator_class
            return simulator_class
        return decorator
    
    @classmethod
    def create(cls, name: str, **kwargs) -> BaseSimulator:
        """创建仿真器实例"""
        key = name.lower()
        if key not in cls._registry:
            available = list(cls._registry.keys())
            raise ValueError(f"未知协议 '{name}'. 可用: {available}")
        return cls._registry[key](**kwargs)
    
    @classmethod
    def list_available(cls) -> List[str]:
        """列出所有已注册的协议"""
        return list(cls._registry.keys())
    
    @classmethod
    def is_registered(cls, name: str) -> bool:
        """检查协议是否已注册"""
        return name.lower() in cls._registry
