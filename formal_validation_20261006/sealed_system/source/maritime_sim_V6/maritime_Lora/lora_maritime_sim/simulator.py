"""
海上LoRa仿真器
Maritime LoRa Simulator

核心仿真引擎，整合信道模型和物理层。

功能:
- 静态距离仿真
- 参数扫描仿真
- 蒙特卡洛仿真
- 结果统计分析

参考文献:
[1] Jovalekic et al. (2018) "LoRa Transmission over Seawater" Sensors 18(9):2853

作者: Claude (Anthropic)
版本: 1.0.0
日期: 2025-12-25
"""

import numpy as np
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

from .interfaces import (
    BaseSimulator, SimulatorRegistry,
    SimulationConfig, SimulationResult, PacketResult
)
from .channel import MaritimeChannelModel
from .physical import LoRaPhysicalLayer, LoRaConfig


@SimulatorRegistry.register("lora")
@SimulatorRegistry.register("maritime_lora")
class MaritimeLoRaSimulator(BaseSimulator):
    """
    海上LoRa通信仿真器
    
    实现BaseSimulator接口，可被多协议仿真系统调用。
    
    Example:
        >>> from lora_maritime_sim import MaritimeLoRaSimulator, SimulationConfig
        >>> 
        >>> sim = MaritimeLoRaSimulator()
        >>> config = SimulationConfig(
        ...     distance_m=15000,
        ...     spreading_factor=10,
        ...     sea_state=3
        ... )
        >>> result = sim.run(config)
        >>> print(result.summary())
    """
    
    def __init__(self):
        self.channel: Optional[MaritimeChannelModel] = None
        self.phy: Optional[LoRaPhysicalLayer] = None
    
    @property
    def protocol(self) -> str:
        return "LoRa"
    
    def run(self, config: SimulationConfig) -> SimulationResult:
        """
        运行仿真
        
        Args:
            config: 仿真配置
        
        Returns:
            仿真结果
        """
        # 设置随机种子
        if config.random_seed is not None:
            np.random.seed(config.random_seed)
        
        # 初始化信道模型
        self.channel = MaritimeChannelModel(
            frequency_hz=config.frequency_hz,
            tx_height_m=config.tx_height_m,
            rx_height_m=config.rx_height_m,
            sea_state=config.sea_state,
            temperature_c=config.temperature_c,
            humidity_percent=config.humidity_percent
        )
        
        # 初始化物理层
        lora_config = LoRaConfig(
            spreading_factor=config.spreading_factor,
            bandwidth_khz=config.bandwidth_khz,
            coding_rate=config.coding_rate,
            payload_bytes=config.payload_bytes
        )
        self.phy = LoRaPhysicalLayer(lora_config)
        
        # 计算空中时间
        toa_ms = self.phy.time_on_air()
        
        # 发射参数
        tx_power = config.tx_power_dbm
        tx_gain = config.tx_antenna_gain_dbi
        rx_gain = config.rx_antenna_gain_dbi
        distance = config.distance_m
        
        # 仿真循环
        packet_results = []
        rssi_list = []
        snr_list = []
        path_loss_list = []
        received_count = 0
        
        for i in range(config.num_packets):
            timestamp = i * config.packet_interval_s
            
            # 计算路径损耗
            path_loss = self.channel.path_loss(distance)
            
            # 计算衰落
            fading = self.channel.fading(1)[0]
            
            # 计算RSSI
            rssi = tx_power + tx_gain + rx_gain - path_loss + fading
            
            # 计算SNR
            snr = self.phy.calculate_snr(rssi)
            
            # 判断接收
            is_received = self.phy.is_received(rssi, snr)
            
            if is_received:
                received_count += 1
            
            # 记录结果
            pkt = PacketResult(
                packet_id=i,
                timestamp_s=timestamp,
                is_received=is_received,
                rssi_dbm=rssi,
                snr_db=snr,
                path_loss_db=path_loss,
                fading_db=fading,
                distance_m=distance,
                latency_ms=toa_ms
            )
            packet_results.append(pkt)
            rssi_list.append(rssi)
            snr_list.append(snr)
            path_loss_list.append(path_loss)
        
        # 统计
        rssi_arr = np.array(rssi_list)
        snr_arr = np.array(snr_list)
        
        # 构建结果
        result = SimulationResult(
            protocol="LoRa",
            environment="maritime",
            distance_m=distance,
            tx_power_dbm=tx_power,
            spreading_factor=config.spreading_factor,
            bandwidth_khz=config.bandwidth_khz,
            sea_state=config.sea_state,
            total_packets=config.num_packets,
            received_packets=received_count,
            lost_packets=config.num_packets - received_count,
            pdr=received_count / config.num_packets,
            plr=1 - received_count / config.num_packets,
            avg_rssi_dbm=float(np.mean(rssi_arr)),
            avg_snr_db=float(np.mean(snr_arr)),
            avg_path_loss_db=float(np.mean(path_loss_list)),
            avg_latency_ms=toa_ms,
            rssi_std_db=float(np.std(rssi_arr)),
            rssi_min_dbm=float(np.min(rssi_arr)),
            rssi_max_dbm=float(np.max(rssi_arr)),
            snr_std_db=float(np.std(snr_arr)),
            link_margin_db=float(np.mean(rssi_arr) - self.phy.config.sensitivity_dbm),
            sensitivity_dbm=self.phy.config.sensitivity_dbm,
            packet_results=packet_results,
            extra={
                'frequency_hz': config.frequency_hz,
                'snr_threshold_db': self.phy.config.snr_threshold_db,
                'noise_floor_dbm': self.phy.noise_floor_dbm,
                'radio_horizon_m': self.channel.radio_horizon(),
                'coding_rate': config.coding_rate,
                'data_rate_bps': self.phy.config.data_rate_bps,
            }
        )
        
        return result
    
    def info(self) -> Dict[str, Any]:
        """获取仿真器信息"""
        return {
            'protocol': self.protocol,
            'description': 'Maritime LoRa simulator based on Jovalekic et al. (2018)',
            'supported_sf': list(range(7, 13)),
            'supported_bw_khz': [125, 250, 500],
            'default_frequency_hz': 868e6,
        }


# ============================================================================
# 便捷仿真函数
# ============================================================================

def simulate(
    distance_m_or_env = None,
    sf: int = 10,
    bw_khz: int = 125,
    tx_power_dbm: float = 14.0,
    sea_state: int = 3,
    frequency_hz: float = 868e6,
    tx_height_m: float = 15.0,
    rx_height_m: float = 15.0,
    num_packets: int = 1000,
    packet_interval_s: float = 0.2,
    random_seed: Optional[int] = None,
    return_packets: bool = False,
    env: Dict[str, Any] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    海上LoRa仿真便捷函数 (推荐使用)
    
    这是最简单的调用方式，直接传入参数获取结果。
    支持两种调用方式：
    1. 传统方式: simulate(distance_m=15000, sf=10, sea_state=3)
    2. 字典方式: simulate(env={'distance_to_bs_m': 15000, 'sea_douglas': 3})
    
    Args:
        distance_m_or_env: 传输距离 (m) 或环境字典
        sf: 扩频因子 (7-12)
        bw_khz: 带宽 (125/250/500 kHz)
        tx_power_dbm: 发射功率 (dBm)
        sea_state: 海况等级 (0-9)
        frequency_hz: 载波频率 (Hz)
        tx_height_m: 发射天线高度 (m)
        rx_height_m: 接收天线高度 (m)
        num_packets: 仿真数据包数量
        packet_interval_s: 发包间隔 (s)
        random_seed: 随机种子 (可复现结果)
        return_packets: 是否返回详细数据包结果
        env: 环境字典 (用于适配器调用)
    
    Returns:
        仿真结果字典
    
    Example:
        >>> result = simulate(distance_m=15000, sf=10, sea_state=3)
        >>> print(f"PDR: {result['pdr']*100:.2f}%")
        >>> print(f"RSSI: {result['avg_rssi_dbm']:.1f} dBm")
    """
    # 处理字典输入 (适配器调用方式)
    if env is not None and isinstance(env, dict):
        distance_m = env.get('distance_to_bs_m', 15000)
        sea_state = env.get('sea_douglas', 3)
        num_packets = min(num_packets, 100)  # 减少数据包以提高速度
    elif distance_m_or_env is not None and isinstance(distance_m_or_env, dict):
        # 第一个位置参数是字典的情况
        env_dict = distance_m_or_env
        distance_m = env_dict.get('distance_to_bs_m', 15000)
        sea_state = env_dict.get('sea_douglas', 3)
        num_packets = min(num_packets, 100)
    elif distance_m_or_env is not None:
        distance_m = float(distance_m_or_env)
    else:
        distance_m = 15000  # 默认距离
    
    config = SimulationConfig(
        distance_m=distance_m,
        spreading_factor=sf,
        bandwidth_khz=bw_khz,
        tx_power_dbm=tx_power_dbm,
        sea_state=sea_state,
        frequency_hz=frequency_hz,
        tx_height_m=tx_height_m,
        rx_height_m=rx_height_m,
        num_packets=num_packets,
        packet_interval_s=packet_interval_s,
        random_seed=random_seed,
    )
    
    simulator = MaritimeLoRaSimulator()
    output = simulator.run(config)
    
    result = output.to_dict(include_packets=return_packets)
    
    # 添加标准化字段便于集成程序处理
    result['snr_db'] = result.get('avg_snr_db')
    result['rssi_dbm'] = result.get('avg_rssi_dbm')
    result['throughput_mbps'] = 0.1 if result.get('pdr', 0) > 0.5 else 0.02
    result['latency_ms'] = result.get('avg_latency_ms', 200)
    result['availability'] = result.get('pdr', 0) > 0.5
    
    return result


def batch_simulate(
    distances_m: List[float],
    **kwargs
) -> List[Dict[str, Any]]:
    """
    批量距离仿真
    
    Args:
        distances_m: 距离列表 (m)
        **kwargs: 其他参数传递给simulate()
    
    Returns:
        各距离的仿真结果列表
    
    Example:
        >>> results = batch_simulate([5000, 10000, 15000, 20000])
        >>> for r in results:
        ...     print(f"{r['distance_m']/1000}km: PDR={r['pdr']*100:.1f}%")
    """
    results = []
    for d in distances_m:
        result = simulate(distance_m=d, **kwargs)
        results.append(result)
    return results


def sweep_sf(
    distance_m: float,
    sfs: List[int] = None,
    **kwargs
) -> Dict[int, Dict[str, Any]]:
    """
    扫描不同扩频因子
    
    Args:
        distance_m: 距离 (m)
        sfs: SF列表, 默认[7,8,9,10,11,12]
        **kwargs: 其他参数
    
    Returns:
        {SF: 结果} 字典
    """
    if sfs is None:
        sfs = [7, 8, 9, 10, 11, 12]
    
    results = {}
    for sf in sfs:
        results[sf] = simulate(distance_m=distance_m, sf=sf, **kwargs)
    return results


def sweep_sea_state(
    distance_m: float,
    sea_states: List[int] = None,
    **kwargs
) -> Dict[int, Dict[str, Any]]:
    """
    扫描不同海况
    
    Args:
        distance_m: 距离 (m)
        sea_states: 海况列表, 默认[0,2,4,6]
        **kwargs: 其他参数
    
    Returns:
        {海况: 结果} 字典
    """
    if sea_states is None:
        sea_states = [0, 2, 4, 6]
    
    results = {}
    for ss in sea_states:
        results[ss] = simulate(distance_m=distance_m, sea_state=ss, **kwargs)
    return results


def find_max_range(
    target_pdr: float = 0.9,
    sf: int = 10,
    search_range: tuple = (1000, 50000),
    step: int = 1000,
    **kwargs
) -> Dict[str, Any]:
    """
    查找满足目标PDR的最大通信距离
    
    Args:
        target_pdr: 目标PDR (0-1)
        sf: 扩频因子
        search_range: 搜索范围 (min_m, max_m)
        step: 搜索步长 (m)
        **kwargs: 其他参数
    
    Returns:
        包含最大距离和对应结果的字典
    """
    max_distance = 0
    last_result = None
    
    for d in range(search_range[0], search_range[1] + 1, step):
        result = simulate(distance_m=d, sf=sf, num_packets=200, **kwargs)
        if result['pdr'] >= target_pdr:
            max_distance = d
            last_result = result
        else:
            break
    
    return {
        'max_distance_m': max_distance,
        'max_distance_km': max_distance / 1000,
        'achieved_pdr': last_result['pdr'] if last_result else 0,
        'result': last_result
    }
