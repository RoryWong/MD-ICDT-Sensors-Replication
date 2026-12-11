#!/usr/bin/env python3
"""
VHF仿真包测试脚本

运行: python run_vhf_tests.py
"""

import sys
import os

# 添加当前目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)


def test_basic_import():
    """测试基本导入"""
    print("\n[1] 测试基本导入...")
    
    from vhf_maritime_sim import (
        simulate, batch_simulate, sweep_sea_states,
        MaritimeVHFSimulator, VHFConfig,
        VHFChannel, VHFRadioClass,
        list_simulators, list_channels, info, version
    )
    
    print(f"    版本: {version()}")
    print(f"    可用仿真器: {list_simulators()}")
    print(f"    信道数量: {len(list_channels())}")
    print("    ✓ 导入成功")


def test_simple_simulate():
    """测试简单仿真"""
    print("\n[2] 测试简单仿真...")
    
    from vhf_maritime_sim import simulate
    
    result = simulate(
        distance_nm=15,
        channel=16,
        sea_state=3,
        num_transmissions=200,
        random_seed=42
    )
    
    print(f"    距离: 15海里, Ch16, 海况3级")
    print(f"    成功率: {result['success_rate']*100:.2f}%")
    print(f"    RSSI: {result['avg_rssi_dbm']:.1f} dBm")
    print(f"    SNR: {result['avg_snr_db']:.1f} dB")
    print(f"    SINAD: {result['avg_sinad_db']:.1f} dB")
    print(f"    链路余量: {result['link_margin_db']:.1f} dB")
    print(f"    语音质量: {result['extra']['voice_quality']}")
    print("    ✓ 仿真成功")


def test_batch_simulate():
    """测试批量仿真"""
    print("\n[3] 测试批量仿真...")
    
    from vhf_maritime_sim import batch_simulate
    
    distances = [5, 10, 15, 20, 25, 30]
    results = batch_simulate(distances, channel=16, num_transmissions=100, random_seed=42)
    
    print("    距离(nm) | 成功率(%) | RSSI(dBm) | SINAD(dB)")
    print("    " + "-" * 50)
    for r in results:
        print(f"    {r['distance_nm']:8.1f} | {r['success_rate']*100:9.1f} | {r['avg_rssi_dbm']:9.1f} | {r['avg_sinad_db']:8.1f}")
    print("    ✓ 批量仿真成功")


def test_sweep_sea_states():
    """测试海况扫描"""
    print("\n[4] 测试海况扫描...")
    
    from vhf_maritime_sim import sweep_sea_states
    
    results = sweep_sea_states(distance_nm=20, num_transmissions=100, random_seed=42)
    
    print("    海况扫描 (20nm):")
    for ss, r in results.items():
        print(f"      Sea State {ss}: 成功率={r['success_rate']*100:.1f}%, RSSI={r['avg_rssi_dbm']:.1f}dBm")
    print("    ✓ 海况扫描成功")


def test_radio_class_comparison():
    """测试设备等级比较"""
    print("\n[5] 测试设备等级比较...")
    
    from vhf_maritime_sim import compare_radio_classes
    
    results = compare_radio_classes(distance_nm=15, num_transmissions=100, random_seed=42)
    
    print("    设备组合比较 (15nm):")
    for combo, r in results.items():
        print(f"      {combo}: 成功率={r['success_rate']*100:.1f}%, Margin={r['link_margin_db']:.1f}dB")
    print("    ✓ 设备比较成功")


def test_oop_style():
    """测试面向对象方式"""
    print("\n[6] 测试面向对象方式...")
    
    from vhf_maritime_sim import MaritimeVHFSimulator, VHFConfig
    
    sim = MaritimeVHFSimulator()
    config = VHFConfig(
        distance_nm=18,
        channel=16,
        tx_radio_class="A",
        rx_radio_class="D",
        sea_state=4,
        num_transmissions=200,
        random_seed=42
    )
    
    result = sim.run(config)
    
    print(f"    {result.summary()}")
    print(f"    视距: {result.radio_horizon_nm:.1f} nm")
    print("    ✓ OOP方式成功")


def test_channel_model():
    """测试信道模型"""
    print("\n[7] 测试信道模型...")
    
    from vhf_maritime_sim import MaritimeVHFChannelModel
    
    channel = MaritimeVHFChannelModel(
        frequency_hz=156.8e6,
        tx_height_m=15.0,
        rx_height_m=10.0,
        sea_state=3
    )
    
    distances_km = [5, 10, 15, 20, 25, 30]
    print(f"    频率: 156.8 MHz, 海况: 3级")
    print(f"    视距: {channel.radio_horizon_nm():.1f} nm")
    print("    距离(km) | 路径损耗(dB)")
    print("    " + "-" * 25)
    for d_km in distances_km:
        pl = channel.path_loss(d_km * 1000)
        print(f"    {d_km:8.1f} | {pl:12.1f}")
    print("    ✓ 信道模型成功")


def test_physical_layer():
    """测试物理层"""
    print("\n[8] 测试物理层...")
    
    from vhf_maritime_sim import VHFPhysicalLayer, VHFRadioConfig, VHFRadioClass
    
    for rc in ["A", "D", "H"]:
        config = VHFRadioConfig(radio_class=VHFRadioClass(rc))
        phy = VHFPhysicalLayer(config)
        
        rssi_test = -100
        sinad = phy.calculate_sinad(rssi_test)
        quality = phy.voice_quality(sinad)
        usable = phy.is_signal_usable(rssi_test)
        
        print(f"    Class {rc}: 灵敏度={config.sensitivity_dbm}dBm, "
              f"SINAD@-100dBm={sinad:.1f}dB ({quality[:4]}), 可用={usable}")
    
    print("    ✓ 物理层成功")


def test_channel_info():
    """测试信道信息"""
    print("\n[9] 测试信道信息...")
    
    from vhf_maritime_sim import list_channels, get_channel_info, VHFChannel
    
    channels = list_channels()
    print(f"    共 {len(channels)} 个预定义信道")
    
    # 显示几个主要信道
    for ch_num in [16, 70, 6, 13]:
        info = get_channel_info(ch_num)
        print(f"    Ch{ch_num}: {info['tx_freq_mhz']}MHz - {info['description']}")
    
    print("    ✓ 信道信息成功")


def test_coverage_calculation():
    """测试覆盖计算"""
    print("\n[10] 测试覆盖计算...")
    
    from vhf_maritime_sim import calculate_coverage_radius, find_max_range
    
    # 视距计算
    coverage = calculate_coverage_radius(tx_height_m=20, rx_height_m=15)
    print(f"    天线高度: Tx=20m, Rx=15m")
    print(f"    视距: {coverage['radio_horizon_nm']:.1f} nm ({coverage['radio_horizon_km']:.1f} km)")
    
    # 最大距离搜索
    max_range = find_max_range(
        target_success_rate=0.9,
        search_range_nm=(1, 40),
        step_nm=2,
        num_transmissions=100,
        random_seed=42
    )
    print(f"    90%成功率最大距离: {max_range['max_distance_nm']:.0f} nm")
    
    print("    ✓ 覆盖计算成功")


def main():
    print("=" * 60)
    print("vhf_maritime_sim 包功能测试")
    print("=" * 60)
    
    tests = [
        test_basic_import,
        test_simple_simulate,
        test_batch_simulate,
        test_sweep_sea_states,
        test_radio_class_comparison,
        test_oop_style,
        test_channel_model,
        test_physical_layer,
        test_channel_info,
        test_coverage_calculation,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"    ✗ 失败: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"测试完成: {passed} 通过, {failed} 失败")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
