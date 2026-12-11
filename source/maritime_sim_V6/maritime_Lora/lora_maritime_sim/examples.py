#!/usr/bin/env python3
"""
使用示例 - 展示lora_maritime_sim的各种调用方式

运行: python examples.py
"""

import sys
import os

# 添加父目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)


def example_simple():
    """示例1: 最简单的调用"""
    print("\n" + "=" * 60)
    print("示例1: 最简单的调用")
    print("=" * 60)
    
    from lora_maritime_sim import simulate
    
    # 一行代码完成仿真
    result = simulate(distance_m=15000, sf=10, sea_state=3)
    
    print(f"""
配置:
  - 距离: 15 km
  - 扩频因子: SF10
  - 海况: 3级 (Slight)

结果:
  - PDR: {result['pdr']*100:.2f}%
  - RSSI: {result['avg_rssi_dbm']:.1f} dBm
  - SNR: {result['avg_snr_db']:.1f} dB
  - 链路余量: {result['link_margin_db']:.1f} dB
  - 空中时间: {result['avg_latency_ms']:.1f} ms
""")


def example_batch():
    """示例2: 批量距离仿真"""
    print("\n" + "=" * 60)
    print("示例2: 批量距离仿真")
    print("=" * 60)
    
    from lora_maritime_sim import batch_simulate
    
    distances = [5000, 10000, 15000, 20000, 25000, 30000]
    results = batch_simulate(distances, sf=10, num_packets=200)
    
    print("\n距离(km) | PDR(%)  | RSSI(dBm) | 链路余量(dB)")
    print("-" * 50)
    for r in results:
        print(f"{r['distance_m']/1000:8.1f} | {r['pdr']*100:7.2f} | {r['avg_rssi_dbm']:9.1f} | {r['link_margin_db']:12.1f}")


def example_sf_comparison():
    """示例3: 扩频因子对比"""
    print("\n" + "=" * 60)
    print("示例3: 扩频因子对比 (25km)")
    print("=" * 60)
    
    from lora_maritime_sim import sweep_sf
    
    results = sweep_sf(distance_m=25000, num_packets=200)
    
    print("\n  SF | PDR(%)  | 灵敏度(dBm) | 空中时间(ms) | 数据率(bps)")
    print("-" * 60)
    for sf, r in results.items():
        print(f"  {sf:2d} | {r['pdr']*100:7.2f} | {r['sensitivity_dbm']:11.1f} | {r['avg_latency_ms']:12.1f} | {r['extra']['data_rate_bps']:11.1f}")


def example_oop():
    """示例4: 面向对象方式"""
    print("\n" + "=" * 60)
    print("示例4: 面向对象方式")
    print("=" * 60)
    
    from lora_maritime_sim import MaritimeLoRaSimulator, SimulationConfig
    
    # 创建仿真器
    sim = MaritimeLoRaSimulator()
    
    # 详细配置
    config = SimulationConfig(
        distance_m=20000,
        num_packets=500,
        spreading_factor=12,
        bandwidth_khz=125,
        tx_power_dbm=14.0,
        tx_antenna_gain_dbi=4.5,
        rx_antenna_gain_dbi=4.5,
        sea_state=4,
        frequency_hz=868e6,
        tx_height_m=20.0,
        rx_height_m=15.0,
        random_seed=42,
    )
    
    # 运行仿真
    result = sim.run(config)
    
    print(f"\n{result.summary()}")
    print(f"\n详细信息:")
    print(f"  - 频率: {result.extra['frequency_hz']/1e6:.0f} MHz")
    print(f"  - 视距: {result.extra['radio_horizon_m']/1000:.1f} km")
    print(f"  - 噪声底: {result.extra['noise_floor_dbm']:.1f} dBm")
    print(f"  - 数据率: {result.extra['data_rate_bps']:.1f} bps")


def example_find_range():
    """示例5: 查找最大通信距离"""
    print("\n" + "=" * 60)
    print("示例5: 查找满足90% PDR的最大距离")
    print("=" * 60)
    
    from lora_maritime_sim import find_max_range
    
    for sf in [10, 11, 12]:
        result = find_max_range(target_pdr=0.9, sf=sf, sea_state=3)
        print(f"  SF{sf}: 最大距离 = {result['max_distance_km']:.1f} km (PDR={result['achieved_pdr']*100:.1f}%)")


def example_json_export():
    """示例6: JSON导入导出"""
    print("\n" + "=" * 60)
    print("示例6: JSON导入导出")
    print("=" * 60)
    
    from lora_maritime_sim import SimulationConfig, simulate
    import json
    
    # 从JSON配置
    config_json = '''
    {
        "distance_m": 18000,
        "spreading_factor": 11,
        "sea_state": 3,
        "num_packets": 100
    }
    '''
    
    config = SimulationConfig.from_json(config_json)
    print(f"\n从JSON加载配置:")
    print(f"  - 距离: {config.distance_m} m")
    print(f"  - SF: {config.spreading_factor}")
    
    # 运行仿真
    result = simulate(
        distance_m=config.distance_m,
        sf=config.spreading_factor,
        sea_state=config.sea_state,
        num_packets=config.num_packets
    )
    
    # 导出结果
    result_json = json.dumps(result, indent=2)
    print(f"\n结果JSON (前500字符):")
    print(result_json[:500] + "...")


def example_external_integration():
    """示例7: 外部程序集成模式"""
    print("\n" + "=" * 60)
    print("示例7: 外部程序集成模式")
    print("=" * 60)
    
    # 这是外部程序调用本包的典型模式
    
    from lora_maritime_sim import (
        simulate,
        create_simulator,
        SimulationConfig,
        list_protocols
    )
    
    print(f"\n可用协议: {list_protocols()}")
    
    # 模式A: 简单函数调用
    print("\n[模式A] 便捷函数:")
    result_a = simulate(distance_m=15000, sf=10)
    print(f"  PDR: {result_a['pdr']*100:.1f}%")
    
    # 模式B: 从字典配置
    print("\n[模式B] 从字典配置:")
    params = {
        'distance_m': 20000,
        'spreading_factor': 12,
        'sea_state': 4,
        'num_packets': 100
    }
    config = SimulationConfig.from_dict(params)
    sim = create_simulator("lora")
    result_b = sim.run(config)
    print(f"  PDR: {result_b.pdr*100:.1f}%")
    
    # 模式C: 完全自定义
    print("\n[模式C] 完全自定义:")
    config = SimulationConfig(
        distance_m=25000,
        spreading_factor=12,
        bandwidth_khz=125,
        tx_power_dbm=20.0,
        tx_antenna_gain_dbi=6.0,
        rx_antenna_gain_dbi=6.0,
        sea_state=5,
        num_packets=100
    )
    result_c = sim.run(config)
    print(f"  PDR: {result_c.pdr*100:.1f}%, Margin: {result_c.link_margin_db:.1f}dB")


def main():
    print("=" * 60)
    print("lora_maritime_sim 使用示例")
    print("=" * 60)
    
    example_simple()
    example_batch()
    example_sf_comparison()
    example_oop()
    example_find_range()
    example_json_export()
    example_external_integration()
    
    print("\n" + "=" * 60)
    print("示例完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
