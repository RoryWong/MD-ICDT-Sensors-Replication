#!/usr/bin/env python3
"""
海上通信协议对比示例
Maritime Communication Protocol Comparison

展示LoRa和VHF两种协议的仿真和比较。

运行: python compare_protocols.py
"""

import sys
import os

# 添加当前目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)


def compare_at_distance():
    """在相同距离比较LoRa和VHF"""
    print("\n" + "=" * 60)
    print("示例1: 相同距离性能比较 (15km ≈ 8.1nm)")
    print("=" * 60)
    
    from lora_maritime_sim import simulate as lora_sim
    from vhf_maritime_sim import simulate as vhf_sim
    
    # 15km 距离
    distance_m = 15000
    distance_nm = distance_m / 1852
    
    # LoRa仿真 (SF10)
    lora_result = lora_sim(
        distance_m=distance_m,
        sf=10,
        sea_state=3,
        num_packets=500,
        random_seed=42
    )
    
    # VHF仿真 (Ch16)
    vhf_result = vhf_sim(
        distance_nm=distance_nm,
        channel=16,
        sea_state=3,
        num_transmissions=500,
        random_seed=42
    )
    
    print(f"\n距离: {distance_m/1000:.1f} km ({distance_nm:.1f} nm)")
    print(f"海况: 3级")
    print("\n" + "-" * 40)
    print(f"{'指标':<20} | {'LoRa':>12} | {'VHF':>12}")
    print("-" * 40)
    print(f"{'成功率':<20} | {lora_result['pdr']*100:>11.1f}% | {vhf_result['success_rate']*100:>11.1f}%")
    print(f"{'RSSI (dBm)':<20} | {lora_result['avg_rssi_dbm']:>12.1f} | {vhf_result['avg_rssi_dbm']:>12.1f}")
    print(f"{'SNR (dB)':<20} | {lora_result['avg_snr_db']:>12.1f} | {vhf_result['avg_snr_db']:>12.1f}")
    print(f"{'链路余量 (dB)':<20} | {lora_result['link_margin_db']:>12.1f} | {vhf_result['link_margin_db']:>12.1f}")
    print(f"{'灵敏度 (dBm)':<20} | {lora_result['sensitivity_dbm']:>12.1f} | {vhf_result['sensitivity_dbm']:>12.1f}")


def compare_vs_distance():
    """距离-性能曲线比较"""
    print("\n" + "=" * 60)
    print("示例2: 距离-成功率曲线比较")
    print("=" * 60)
    
    from lora_maritime_sim import batch_simulate as lora_batch
    from vhf_maritime_sim import batch_simulate as vhf_batch
    
    # 距离范围 (km)
    distances_km = [5, 10, 15, 20, 25, 30, 35, 40]
    
    # LoRa批量仿真
    lora_results = lora_batch(
        [d * 1000 for d in distances_km],
        sf=10,
        sea_state=3,
        num_packets=200,
        random_seed=42
    )
    
    # VHF批量仿真
    vhf_results = vhf_batch(
        [d / 1.852 for d in distances_km],  # 转换为海里
        channel=16,
        sea_state=3,
        num_transmissions=200,
        random_seed=42
    )
    
    print(f"\n{'距离(km)':<10} | {'LoRa PDR':>12} | {'VHF成功率':>12} | {'对比':>10}")
    print("-" * 50)
    for i, d_km in enumerate(distances_km):
        lora_pdr = lora_results[i]['pdr'] * 100
        vhf_sr = vhf_results[i]['success_rate'] * 100
        diff = lora_pdr - vhf_sr
        winner = "LoRa" if diff > 1 else ("VHF" if diff < -1 else "相近")
        print(f"{d_km:<10} | {lora_pdr:>11.1f}% | {vhf_sr:>11.1f}% | {winner:>10}")


def compare_sea_state_impact():
    """海况影响对比"""
    print("\n" + "=" * 60)
    print("示例3: 海况对性能的影响")
    print("=" * 60)
    
    from lora_maritime_sim import sweep_sea_state as lora_sweep
    from vhf_maritime_sim import sweep_sea_states as vhf_sweep
    
    distance_km = 20
    distance_nm = distance_km / 1.852
    
    sea_states = [0, 2, 4, 6]
    
    # LoRa海况扫描
    lora_results = lora_sweep(
        distance_m=distance_km * 1000,
        sea_states=sea_states,
        sf=10,
        num_packets=200,
        random_seed=42
    )
    
    # VHF海况扫描
    vhf_results = vhf_sweep(
        distance_nm=distance_nm,
        sea_states=sea_states,
        channel=16,
        num_transmissions=200,
        random_seed=42
    )
    
    print(f"\n距离: {distance_km} km ({distance_nm:.1f} nm)")
    print(f"\n{'海况':<8} | {'LoRa PDR':>12} | {'VHF成功率':>12}")
    print("-" * 40)
    for ss in sea_states:
        lora_pdr = lora_results[ss]['pdr'] * 100
        vhf_sr = vhf_results[ss]['success_rate'] * 100
        print(f"{ss:<8} | {lora_pdr:>11.1f}% | {vhf_sr:>11.1f}%")


def compare_use_cases():
    """使用场景分析"""
    print("\n" + "=" * 60)
    print("示例4: 使用场景推荐")
    print("=" * 60)
    
    from lora_maritime_sim import find_max_range as lora_max_range
    from vhf_maritime_sim import find_max_range as vhf_max_range
    
    print("\n查找90%成功率的最大距离...")
    
    # LoRa最大距离
    lora_range = lora_max_range(
        target_pdr=0.9,
        sf=12,
        sea_state=3,
        search_range=(1000, 50000),
        step=2000
    )
    
    # VHF最大距离
    vhf_range = vhf_max_range(
        target_success_rate=0.9,
        search_range_nm=(1, 50),
        step_nm=2,
        sea_state=3
    )
    
    print(f"\nLoRa (SF12): 最大 {lora_range['max_distance_km']:.0f} km")
    print(f"VHF (Ch16):  最大 {vhf_range['max_distance_nm']:.0f} nm ({vhf_range['max_distance_nm']*1.852:.0f} km)")
    
    print("\n" + "-" * 40)
    print("使用场景推荐:")
    print("-" * 40)
    print("""
    LoRa适用场景:
    - 物联网传感器数据采集
    - 浮标/气象站遥测
    - 低功耗长续航应用
    - 小数据量传输 (< 255 bytes)
    
    VHF适用场景:
    - 语音通信
    - 遇险/安全呼叫
    - 船舶交通管理 (VTS)
    - 需要即时语音响应的场景
    - 法规要求 (GMDSS)
    """)


def protocol_info():
    """显示协议信息"""
    print("\n" + "=" * 60)
    print("协议技术信息")
    print("=" * 60)
    
    from lora_maritime_sim import info as lora_info
    from vhf_maritime_sim import info as vhf_info
    
    print("\n[LoRa]")
    lora = lora_info()
    print(f"  版本: {lora['version']}")
    print(f"  协议: {lora['protocols']}")
    
    print("\n[VHF]")
    vhf = vhf_info()
    print(f"  版本: {vhf['version']}")
    print(f"  频率范围: {vhf['frequency_range']}")
    print(f"  信道数: {vhf['channels']}")
    print(f"  标准: {', '.join(vhf['standards'][:2])}...")


def main():
    print("=" * 60)
    print("海上通信协议对比仿真")
    print("Maritime Communication Protocol Comparison")
    print("=" * 60)
    
    try:
        protocol_info()
        compare_at_distance()
        compare_vs_distance()
        compare_sea_state_impact()
        compare_use_cases()
        
        print("\n" + "=" * 60)
        print("对比仿真完成!")
        print("=" * 60)
        
    except ImportError as e:
        print(f"\n导入错误: {e}")
        print("\n请确保目录结构正确:")
        print("project/")
        print("├── compare_protocols.py")
        print("├── lora_maritime_sim/")
        print("└── vhf_maritime_sim/")


if __name__ == "__main__":
    main()
