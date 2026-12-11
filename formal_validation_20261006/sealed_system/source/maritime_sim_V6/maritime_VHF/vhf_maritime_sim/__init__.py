"""
海上VHF通信仿真包
Maritime VHF Communication Simulation Package

一个模块化、可扩展的海上VHF通信仿真框架。

技术标准:
    [1] ITU-R M.1084-5 - Maritime VHF channels (156-174 MHz)
    [2] ITU-R P.1546-6 - VHF propagation prediction
    [3] IEC 61097-7 - Shipborne VHF radiotelephone
    [4] ITU-R M.489 - VHF technical characteristics

快速开始:
    >>> from vhf_maritime_sim import simulate
    >>> result = simulate(distance_nm=15, channel=16, sea_state=3)
    >>> print(f"成功率: {result['success_rate']*100:.1f}%")

主要接口:
    - simulate(): 便捷仿真函数
    - batch_simulate(): 批量距离仿真
    - sweep_sea_states(): 扫描海况
    - compare_radio_classes(): 设备等级比较
    - MaritimeVHFSimulator: 仿真器类
    - VHFConfig: 配置类
    - VHFSimulationResult: 结果类

版本: 1.0.0
作者: Claude (Anthropic)
日期: 2025-12-25
"""

__version__ = "1.0.0"
__author__ = "Claude (Anthropic)"

# 核心接口
from .interfaces import (
    # 配置和结果
    VHFConfig,
    VHFSimulationResult,
    TransmissionResult,
    
    # VHF信道和设备
    VHFChannel,
    VHFRadioClass,
    VHF_RADIO_SPECS,
    
    # 枚举类型
    SeaState,
    SEA_STATE_PARAMS,
    
    # 常量
    NAUTICAL_MILE,
    SPEED_OF_LIGHT,
    EARTH_RADIUS,
    
    # 抽象基类 (扩展用)
    BaseVHFSimulator,
    BaseVHFChannelModel,
    
    # 注册表
    VHFSimulatorRegistry,
)

# 信道模型
from .channel import (
    MaritimeVHFChannelModel,
    ITU_R_P1546_SeaModel,
    create_vhf_channel,
)

# VHF物理层
from .physical import (
    VHFPhysicalLayer,
    VHFRadioConfig,
    VHF_CHANNEL_SPECS,
    VHF_PHYSICAL_SPECS,
    SINAD_QUALITY_TABLE,
    get_sensitivity,
    get_tx_power,
    calculate_range_nm,
    create_vhf_phy,
)

# 仿真器
from .simulator import (
    MaritimeVHFSimulator,
    simulate,
    batch_simulate,
    sweep_sea_states,
    sweep_channels,
    compare_radio_classes,
    find_max_range,
    calculate_coverage_radius,
)


# ============================================================================
# 模块级便捷函数
# ============================================================================

def create_simulator(name: str = "vhf") -> BaseVHFSimulator:
    """
    创建仿真器
    
    Args:
        name: 仿真器名称 ("vhf", "maritime_vhf")
    
    Returns:
        仿真器实例
    """
    return VHFSimulatorRegistry.create(name)


def list_simulators() -> list:
    """列出所有可用仿真器"""
    return VHFSimulatorRegistry.list_available()


def list_channels() -> dict:
    """
    列出所有VHF信道
    
    Returns:
        {信道号: 信道信息} 字典
    """
    return {
        ch.number: {
            'tx_freq_mhz': ch.tx_freq_mhz,
            'rx_freq_mhz': ch.rx_freq_mhz,
            'description': ch.description,
            'is_simplex': ch.is_simplex,
        }
        for ch in VHFChannel
    }


def get_channel_info(channel_number: int) -> dict:
    """
    获取信道详细信息
    
    Args:
        channel_number: 信道号
    
    Returns:
        信道信息字典
    """
    ch = VHFChannel.from_number(channel_number)
    return {
        'number': ch.number,
        'tx_freq_mhz': ch.tx_freq_mhz,
        'rx_freq_mhz': ch.rx_freq_mhz,
        'frequency_hz': ch.frequency_hz,
        'description': ch.description,
        'is_simplex': ch.is_simplex,
    }


def version() -> str:
    """返回版本号"""
    return __version__


def info() -> dict:
    """返回包信息"""
    return {
        'name': 'vhf_maritime_sim',
        'version': __version__,
        'author': __author__,
        'description': 'Maritime VHF Communication Simulation Framework',
        'frequency_range': '156-174 MHz',
        'standards': [
            'ITU-R M.1084-5',
            'ITU-R P.1546-6',
            'IEC 61097-7',
            'ITU-R M.489'
        ],
        'simulators': list_simulators(),
        'channels': len(list(VHFChannel)),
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
    'sweep_sea_states',
    'sweep_channels',
    'compare_radio_classes',
    'find_max_range',
    'calculate_coverage_radius',
    
    # 仿真器类
    'MaritimeVHFSimulator',
    'create_simulator',
    
    # 配置和结果
    'VHFConfig',
    'VHFSimulationResult',
    'TransmissionResult',
    
    # VHF信道和设备
    'VHFChannel',
    'VHFRadioClass',
    'VHF_RADIO_SPECS',
    'VHF_CHANNEL_SPECS',
    
    # 信道模型
    'MaritimeVHFChannelModel',
    'ITU_R_P1546_SeaModel',
    'create_vhf_channel',
    
    # 物理层
    'VHFPhysicalLayer',
    'VHFRadioConfig',
    'get_sensitivity',
    'get_tx_power',
    'calculate_range_nm',
    
    # 枚举和常量
    'SeaState',
    'SEA_STATE_PARAMS',
    'SINAD_QUALITY_TABLE',
    'NAUTICAL_MILE',
    
    # 扩展接口
    'BaseVHFSimulator',
    'BaseVHFChannelModel',
    'VHFSimulatorRegistry',
    
    # 工具函数
    'list_simulators',
    'list_channels',
    'get_channel_info',
    'version',
    'info',
]
