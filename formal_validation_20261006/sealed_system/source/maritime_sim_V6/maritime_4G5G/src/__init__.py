"""
海上4G/5G无线信道仿真模型
Maritime 4G/5G Wireless Channel Simulation Model

基于权威学术论文的近海海运通信信道仿真工具
"""

from .maritime_channel import (
    MaritimeChannelSimulator,
    MaritimeEnvironment,
    ChannelQualityMetrics,
    SeaState,
    WeatherCondition,
    BeaufortScale,
    MaritimePathLossModel,
    AtmosphericEffects,
    MaritimeFadingModel,
    MaritimeQoSModel,
    quick_simulate
)

from .maritime_scenarios import (
    ScenarioMaritime,
    ScenarioMaritimeL2S,
    ScenarioMaritimeS2S
)

__version__ = "1.0.0"
__author__ = "Claude AI (Anthropic)"
__all__ = [
    'MaritimeChannelSimulator',
    'MaritimeEnvironment',
    'ChannelQualityMetrics',
    'SeaState',
    'WeatherCondition',
    'BeaufortScale',
    'MaritimePathLossModel',
    'AtmosphericEffects',
    'MaritimeFadingModel',
    'MaritimeQoSModel',
    'quick_simulate',
    'ScenarioMaritime',
    'ScenarioMaritimeL2S',
    'ScenarioMaritimeS2S'
]
