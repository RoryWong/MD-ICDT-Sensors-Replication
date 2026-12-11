"""
海上LoRa通信仿真包
Maritime LoRa Communication Simulation Package

一个模块化、可扩展的海上LoRa通信仿真框架。

快速开始:
    >>> from lora_maritime_sim import simulate
    >>> result = simulate(distance_m=15000, sf=10, sea_state=3)
    >>> print(f"PDR: {result['pdr']*100:.2f}%")

主要接口:
    - simulate(): 便捷仿真函数
    - batch_simulate(): 批量距离仿真
    - sweep_sf(): 扫描扩频因子
    - sweep_sea_state(): 扫描海况
    - MaritimeLoRaSimulator: 仿真器类
    - SimulationConfig: 配置类
    - SimulationResult: 结果类

扩展接口:
    - SimulatorRegistry: 仿真器注册表
    - BaseSimulator: 仿真器基类
    - BaseChannelModel: 信道模型基类

版本: 1.0.0
作者: Claude (Anthropic)
日期: 2025-12-25

参考文献:
    [1] Jovalekic et al. (2018) "LoRa Transmission over Seawater"
    [2] Semtech SX1276/77/78/79 Datasheet
"""

__version__ = "1.0.0"
__author__ = "Claude (Anthropic)"

# 核心接口
from .interfaces import (
    # 配置和结果
    SimulationConfig,
    SimulationResult,
    PacketResult,
    
    # 枚举类型
    ProtocolType,
    EnvironmentType,
    SeaState,
    SEA_STATE_PARAMS,
    
    # 抽象基类 (扩展用)
    BaseSimulator,
    BaseChannelModel,
    
    # 注册表 (扩展用)
    SimulatorRegistry,
    
    # 辅助类
    Position,
)

# 信道模型
from .channel import (
    MaritimeChannelModel,
    create_channel,
)

# LoRa物理层
from .physical import (
    LoRaPhysicalLayer,
    LoRaConfig,
    SENSITIVITY_TABLE,
    SNR_THRESHOLD,
    get_sensitivity,
    get_snr_threshold,
    calculate_toa,
    create_phy,
)

# 仿真器
from .simulator import (
    MaritimeLoRaSimulator,
    simulate,
    batch_simulate,
    sweep_sf,
    sweep_sea_state,
    find_max_range,
)

# 可视化 (可选)
try:
    from .visualization import (
        plot_distance_analysis,
        plot_sf_comparison,
        plot_sea_state_impact,
        plot_packet_histogram,
        plot_link_budget,
        summary_table,
    )
    _has_visualization = True
except ImportError:
    _has_visualization = False


# ============================================================================
# 模块级便捷函数 (最常用)
# ============================================================================

def create_simulator(protocol: str = "lora") -> BaseSimulator:
    """
    创建仿真器
    
    Args:
        protocol: 协议名称 ("lora", "maritime_lora")
    
    Returns:
        仿真器实例
    """
    return SimulatorRegistry.create(protocol)


def list_protocols() -> list:
    """列出所有可用协议"""
    return SimulatorRegistry.list_available()


def version() -> str:
    """返回版本号"""
    return __version__


def info() -> dict:
    """返回包信息"""
    return {
        'name': 'lora_maritime_sim',
        'version': __version__,
        'author': __author__,
        'protocols': list_protocols(),
        'description': 'Maritime LoRa Communication Simulation Framework',
    }


# ============================================================================
# 公开的API列表
# ============================================================================

__all__ = [
    # 版本
    '__version__',
    '__author__',
    
    # 核心仿真函数 (推荐使用)
    'simulate',
    'batch_simulate',
    'sweep_sf',
    'sweep_sea_state',
    'find_max_range',
    
    # 仿真器类
    'MaritimeLoRaSimulator',
    'create_simulator',
    
    # 配置和结果
    'SimulationConfig',
    'SimulationResult',
    'PacketResult',
    
    # 信道模型
    'MaritimeChannelModel',
    'create_channel',
    
    # 物理层
    'LoRaPhysicalLayer',
    'LoRaConfig',
    'get_sensitivity',
    'get_snr_threshold',
    'calculate_toa',
    
    # 枚举类型
    'ProtocolType',
    'EnvironmentType',
    'SeaState',
    'SEA_STATE_PARAMS',
    'SENSITIVITY_TABLE',
    'SNR_THRESHOLD',
    
    # 扩展接口
    'BaseSimulator',
    'BaseChannelModel',
    'SimulatorRegistry',
    
    # 工具函数
    'list_protocols',
    'version',
    'info',
]
