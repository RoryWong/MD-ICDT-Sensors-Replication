"""
海上VHF仿真器
Maritime VHF Simulator

核心仿真引擎，整合信道模型和物理层。

功能:
- 点对点通信仿真
- 距离-性能分析
- 链路预算计算
- 语音质量评估
- 蒙特卡洛仿真

参考标准:
[1] ITU-R M.1084-5 - Maritime VHF
[2] ITU-R P.1546-6 - VHF Propagation
[3] IEC 61097-7 - VHF Equipment

作者: Claude (Anthropic)
版本: 1.0.0
日期: 2025-12-25
"""

import numpy as np
from typing import List, Optional, Dict, Any

from .interfaces import (
    BaseVHFSimulator, VHFSimulatorRegistry,
    VHFConfig, VHFSimulationResult, TransmissionResult,
    VHFChannel, VHFRadioClass, VHF_RADIO_SPECS,
    SeaState, NAUTICAL_MILE
)
from .channel import MaritimeVHFChannelModel
from .physical import VHFPhysicalLayer, VHFRadioConfig


@VHFSimulatorRegistry.register("vhf")
@VHFSimulatorRegistry.register("maritime_vhf")
class MaritimeVHFSimulator(BaseVHFSimulator):
    """
    海上VHF通信仿真器
    
    实现BaseVHFSimulator接口。
    
    Example:
        >>> from vhf_maritime_sim import MaritimeVHFSimulator, VHFConfig
        >>> 
        >>> sim = MaritimeVHFSimulator()
        >>> config = VHFConfig(
        ...     distance_m=20000,
        ...     channel=16,
        ...     sea_state=3
        ... )
        >>> result = sim.run(config)
        >>> print(result.summary())
    """
    
    def __init__(self):
        self.channel: Optional[MaritimeVHFChannelModel] = None
        self.tx_phy: Optional[VHFPhysicalLayer] = None
        self.rx_phy: Optional[VHFPhysicalLayer] = None
    
    @property
    def protocol(self) -> str:
        return "VHF"
    
    def run(self, config: VHFConfig) -> VHFSimulationResult:
        """
        运行仿真
        
        Args:
            config: VHF仿真配置
        
        Returns:
            仿真结果
        """
        # 设置随机种子
        if config.random_seed is not None:
            np.random.seed(config.random_seed)
        
        # 初始化信道模型
        self.channel = MaritimeVHFChannelModel(
            frequency_hz=config.frequency_hz,
            tx_height_m=config.tx_antenna_height_m,
            rx_height_m=config.rx_antenna_height_m,
            sea_state=config.sea_state,
            temperature_c=config.temperature_c,
            humidity_percent=config.humidity_percent
        )
        
        # 初始化物理层
        tx_class = VHFRadioClass(config.tx_radio_class)
        rx_class = VHFRadioClass(config.rx_radio_class)
        
        self.tx_phy = VHFPhysicalLayer(VHFRadioConfig(radio_class=tx_class))
        self.rx_phy = VHFPhysicalLayer(VHFRadioConfig(radio_class=rx_class))
        
        # 获取发射功率
        tx_power_dbm = config.tx_power_dbm
        tx_gain = config.tx_antenna_gain_dbi
        rx_gain = config.rx_antenna_gain_dbi
        distance = config.distance_m
        
        # 仿真循环
        transmission_results = []
        rssi_list = []
        snr_list = []
        sinad_list = []
        path_loss_list = []
        successful_count = 0
        
        for i in range(config.num_transmissions):
            timestamp = i * config.transmission_interval_s
            
            # 计算路径损耗
            path_loss = self.channel.path_loss(distance)
            
            # 计算衰落
            fading = self.channel.fading(1)[0]
            
            # 计算RSSI
            rssi = tx_power_dbm + tx_gain + rx_gain - path_loss + fading
            
            # 计算SNR
            snr = self.rx_phy.calculate_snr(rssi)
            
            # 计算SINAD
            sinad = self.rx_phy.calculate_sinad(rssi)
            
            # 判断通信是否成功
            is_successful = self.rx_phy.is_signal_usable(rssi, sinad)
            
            if is_successful:
                successful_count += 1
            
            # 记录结果
            result = TransmissionResult(
                transmission_id=i,
                timestamp_s=timestamp,
                is_successful=is_successful,
                rssi_dbm=rssi,
                snr_db=snr,
                path_loss_db=path_loss,
                fading_db=fading,
                distance_m=distance,
                sinad_db=sinad
            )
            transmission_results.append(result)
            rssi_list.append(rssi)
            snr_list.append(snr)
            sinad_list.append(sinad)
            path_loss_list.append(path_loss)
        
        # 统计
        rssi_arr = np.array(rssi_list)
        snr_arr = np.array(snr_list)
        sinad_arr = np.array(sinad_list)
        
        # 获取信道信息
        try:
            ch = VHFChannel.from_number(config.channel)
            freq_mhz = ch.tx_freq_mhz
        except:
            freq_mhz = config.frequency_hz / 1e6
        
        # 视距
        radio_horizon_m = self.channel.radio_horizon()
        
        # 构建结果
        result = VHFSimulationResult(
            protocol="VHF",
            environment="maritime",
            channel=config.channel,
            frequency_mhz=freq_mhz,
            distance_m=distance,
            distance_nm=distance / NAUTICAL_MILE,
            tx_power_dbm=tx_power_dbm,
            sea_state=config.sea_state,
            total_transmissions=config.num_transmissions,
            successful_transmissions=successful_count,
            failed_transmissions=config.num_transmissions - successful_count,
            success_rate=successful_count / config.num_transmissions,
            avg_rssi_dbm=float(np.mean(rssi_arr)),
            avg_snr_db=float(np.mean(snr_arr)),
            avg_sinad_db=float(np.mean(sinad_arr)),
            avg_path_loss_db=float(np.mean(path_loss_list)),
            rssi_std_db=float(np.std(rssi_arr)),
            rssi_min_dbm=float(np.min(rssi_arr)),
            rssi_max_dbm=float(np.max(rssi_arr)),
            snr_std_db=float(np.std(snr_arr)),
            link_margin_db=float(np.mean(rssi_arr) - config.rx_sensitivity_dbm),
            sensitivity_dbm=config.rx_sensitivity_dbm,
            radio_horizon_m=radio_horizon_m,
            radio_horizon_nm=radio_horizon_m / NAUTICAL_MILE,
            transmission_results=transmission_results,
            extra={
                'tx_radio_class': config.tx_radio_class,
                'rx_radio_class': config.rx_radio_class,
                'tx_antenna_height_m': config.tx_antenna_height_m,
                'rx_antenna_height_m': config.rx_antenna_height_m,
                'noise_floor_dbm': self.rx_phy.noise_floor_dbm,
                'voice_quality': self.rx_phy.voice_quality(float(np.mean(sinad_arr))),
            }
        )
        
        return result
    
    def info(self) -> Dict[str, Any]:
        """获取仿真器信息"""
        return {
            'protocol': self.protocol,
            'description': 'Maritime VHF simulator based on ITU-R M.1084 and P.1546',
            'frequency_range_mhz': '156-174',
            'supported_channels': [ch.number for ch in VHFChannel],
            'supported_radio_classes': ['A', 'D', 'H'],
        }


# ============================================================================
# 便捷仿真函数
# ============================================================================

def simulate(
    distance_m: float = None,
    distance_nm: float = None,
    channel: int = 16,
    tx_radio_class: str = "A",
    rx_radio_class: str = "A",
    tx_power_mode: str = "high",
    tx_height_m: float = 15.0,
    rx_height_m: float = 10.0,
    sea_state: int = 3,
    num_transmissions: int = 1000,
    random_seed: Optional[int] = None,
    return_transmissions: bool = False,
    env: Dict[str, Any] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    海上VHF仿真便捷函数 (推荐使用)
    
    支持两种调用方式：
    1. 传统方式: simulate(distance_nm=10, channel=16, sea_state=3)
    2. 字典方式: simulate(env={'distance_to_bs_m': 20000, 'sea_douglas': 3})
    
    Args:
        distance_m: 传输距离 (m), 与distance_nm二选一
        distance_nm: 传输距离 (海里)
        channel: VHF信道号 (默认16)
        tx_radio_class: 发射端设备等级 ("A", "D", "H")
        rx_radio_class: 接收端设备等级
        tx_power_mode: 功率模式 ("high" 或 "low")
        tx_height_m: 发射天线高度 (m)
        rx_height_m: 接收天线高度 (m)
        sea_state: 海况等级 (0-9)
        num_transmissions: 仿真传输次数
        random_seed: 随机种子
        return_transmissions: 是否返回详细传输结果
        env: 环境字典 (用于适配器调用)
    
    Returns:
        仿真结果字典
    
    Example:
        >>> result = simulate(distance_nm=10, channel=16, sea_state=3)
        >>> print(f"成功率: {result['success_rate']*100:.1f}%")
        >>> print(f"RSSI: {result['avg_rssi_dbm']:.1f} dBm")
    """
    # 处理字典输入 (适配器调用方式)
    if env is not None and isinstance(env, dict):
        distance_m = env.get('distance_to_bs_m', 20000)
        sea_state = env.get('sea_douglas', 3)
        num_transmissions = min(num_transmissions, 100)  # 减少传输次数以提高速度
    elif distance_m is not None and isinstance(distance_m, dict):
        # 第一个位置参数是字典的情况
        env_dict = distance_m
        distance_m = env_dict.get('distance_to_bs_m', 20000)
        sea_state = env_dict.get('sea_douglas', 3)
        num_transmissions = min(num_transmissions, 100)
    
    # 距离处理
    if distance_m is None and distance_nm is None:
        distance_m = 20000.0  # 默认20km
    elif distance_nm is not None:
        distance_m = distance_nm * NAUTICAL_MILE
    
    config = VHFConfig(
        distance_m=distance_m,
        channel=channel,
        tx_radio_class=tx_radio_class,
        rx_radio_class=rx_radio_class,
        tx_power_mode=tx_power_mode,
        tx_antenna_height_m=tx_height_m,
        rx_antenna_height_m=rx_height_m,
        sea_state=sea_state,
        num_transmissions=num_transmissions,
        random_seed=random_seed,
    )
    
    simulator = MaritimeVHFSimulator()
    output = simulator.run(config)
    
    result = output.to_dict(include_transmissions=return_transmissions)
    
    # 添加标准化字段便于集成程序处理
    result['snr_db'] = result.get('avg_snr_db')
    result['rssi_dbm'] = result.get('avg_rssi_dbm')
    result['throughput_mbps'] = 0.1 if result.get('success_rate', 0) > 0.5 else 0.0
    result['latency_ms'] = 80
    result['availability'] = result.get('success_rate', 0) > 0.5
    
    return result


def batch_simulate(
    distances_nm: List[float],
    **kwargs
) -> List[Dict[str, Any]]:
    """
    批量距离仿真
    
    Args:
        distances_nm: 距离列表 (海里)
        **kwargs: 其他参数传递给simulate()
    
    Returns:
        各距离的仿真结果列表
    
    Example:
        >>> results = batch_simulate([5, 10, 15, 20, 25])
        >>> for r in results:
        ...     print(f"{r['distance_nm']:.0f}nm: 成功率={r['success_rate']*100:.1f}%")
    """
    results = []
    for d_nm in distances_nm:
        result = simulate(distance_nm=d_nm, **kwargs)
        results.append(result)
    return results


def sweep_sea_states(
    distance_nm: float,
    sea_states: List[int] = None,
    **kwargs
) -> Dict[int, Dict[str, Any]]:
    """
    扫描不同海况
    
    Args:
        distance_nm: 距离 (海里)
        sea_states: 海况列表, 默认[0,2,4,6,8]
        **kwargs: 其他参数
    
    Returns:
        {海况: 结果} 字典
    """
    if sea_states is None:
        sea_states = [0, 2, 4, 6, 8]
    
    results = {}
    for ss in sea_states:
        results[ss] = simulate(distance_nm=distance_nm, sea_state=ss, **kwargs)
    return results


def sweep_channels(
    distance_nm: float,
    channels: List[int] = None,
    **kwargs
) -> Dict[int, Dict[str, Any]]:
    """
    扫描不同信道
    
    Args:
        distance_nm: 距离 (海里)
        channels: 信道号列表
        **kwargs: 其他参数
    
    Returns:
        {信道号: 结果} 字典
    """
    if channels is None:
        channels = [16, 6, 13, 67, 72]
    
    results = {}
    for ch in channels:
        results[ch] = simulate(distance_nm=distance_nm, channel=ch, **kwargs)
    return results


def compare_radio_classes(
    distance_nm: float,
    **kwargs
) -> Dict[str, Dict[str, Any]]:
    """
    比较不同设备等级
    
    Args:
        distance_nm: 距离 (海里)
        **kwargs: 其他参数
    
    Returns:
        {设备组合: 结果} 字典
    """
    combinations = [
        ("A-A", "A", "A"),   # 船载对船载
        ("A-D", "A", "D"),   # 船载对便携
        ("A-H", "A", "H"),   # 船载对手持
        ("D-D", "D", "D"),   # 便携对便携
        ("H-H", "H", "H"),   # 手持对手持
    ]
    
    results = {}
    for name, tx_class, rx_class in combinations:
        results[name] = simulate(
            distance_nm=distance_nm,
            tx_radio_class=tx_class,
            rx_radio_class=rx_class,
            **kwargs
        )
    return results


def find_max_range(
    target_success_rate: float = 0.9,
    search_range_nm: tuple = (1, 50),
    step_nm: float = 1,
    num_transmissions: int = 200,
    **kwargs
) -> Dict[str, Any]:
    """
    查找满足目标成功率的最大通信距离
    
    Args:
        target_success_rate: 目标成功率 (0-1)
        search_range_nm: 搜索范围 (min_nm, max_nm)
        step_nm: 搜索步长 (海里)
        num_transmissions: 每个距离的仿真次数
        **kwargs: 其他参数
    
    Returns:
        包含最大距离和对应结果的字典
    """
    max_distance_nm = 0
    last_result = None
    
    # 移除可能冲突的参数
    kwargs.pop('num_transmissions', None)
    
    d = search_range_nm[0]
    while d <= search_range_nm[1]:
        result = simulate(distance_nm=d, num_transmissions=num_transmissions, **kwargs)
        if result['success_rate'] >= target_success_rate:
            max_distance_nm = d
            last_result = result
            d += step_nm
        else:
            break
    
    return {
        'max_distance_nm': max_distance_nm,
        'max_distance_m': max_distance_nm * NAUTICAL_MILE,
        'achieved_success_rate': last_result['success_rate'] if last_result else 0,
        'result': last_result
    }


def calculate_coverage_radius(
    tx_height_m: float = 15.0,
    rx_height_m: float = 10.0
) -> Dict[str, float]:
    """
    计算VHF覆盖半径
    
    基于视距公式: d(nm) = 2.23 * (sqrt(h1) + sqrt(h2))
    
    Args:
        tx_height_m: 发射天线高度 (m)
        rx_height_m: 接收天线高度 (m)
    
    Returns:
        覆盖半径字典
    """
    from .physical import calculate_range_nm
    
    range_nm = calculate_range_nm(tx_height_m, rx_height_m)
    
    return {
        'radio_horizon_nm': range_nm,
        'radio_horizon_km': range_nm * NAUTICAL_MILE / 1000,
        'radio_horizon_m': range_nm * NAUTICAL_MILE,
        'tx_height_m': tx_height_m,
        'rx_height_m': rx_height_m,
        'note': '实际通信距离可能超过视距(大气折射/波导效应)'
    }
