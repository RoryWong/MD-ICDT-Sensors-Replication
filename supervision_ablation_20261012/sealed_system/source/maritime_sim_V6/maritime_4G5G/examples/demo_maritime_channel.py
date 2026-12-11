#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
海上4G/5G信道仿真演示脚本 / Maritime 4G/5G Channel Simulation Demo

本脚本演示如何使用海上信道仿真模型进行:
1. 单点信道仿真
2. 不同距离的信道质量分析
3. 不同海况的影响分析
4. 4G与5G的对比
5. 路径仿真

使用方法:
    python demo_maritime_channel.py

输出:
    - 控制台详细报告
    - results/目录下的CSV数据文件
    - 可视化图表 (如果matplotlib可用)

作者: Maritime Channel Extension
日期: 2025
"""

import numpy as np
import os
import sys

# 确保能导入模块 - 添加src目录到路径
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)  # 上级目录 (maritime_project)
src_dir = os.path.join(project_dir, 'src')
sys.path.insert(0, src_dir)

from maritime_channel import (
    MaritimeChannelSimulator, MaritimeEnvironment,
    SeaState, BeaufortScale, WeatherCondition,
    quick_simulate
)
from maritime_scenarios import ScenarioMaritimeL2S, ScenarioMaritimeS2S


def demo_basic_simulation():
    """
    基本仿真演示
    展示如何创建仿真器和运行单次仿真
    """
    print("\n" + "=" * 70)
    print("演示1: 基本信道仿真 / Demo 1: Basic Channel Simulation")
    print("=" * 70)
    
    # 1. 创建海上环境配置
    env = MaritimeEnvironment(
        latitude=30.5,       # 纬度 (中国东海)
        longitude=122.5,     # 经度
        shore_distance=10000, # 离岸10公里
        sea_state=SeaState.MODERATE,  # 中等海况
        beaufort_scale=BeaufortScale.MODERATE_BREEZE,  # 4级风
        wave_height=1.5,     # 有效波高1.5米
        weather=WeatherCondition.CLEAR,  # 晴朗天气
        temperature=20.0,    # 气温20°C
        humidity=75.0,       # 相对湿度75%
        visibility=10.0      # 能见度10公里
    )
    
    # 2. 创建4G LTE仿真器
    simulator_4g = MaritimeChannelSimulator(
        frequency_ghz=2.6,    # LTE Band 7 (2.6 GHz)
        bandwidth_mhz=20,     # 20 MHz带宽
        tx_power_dbm=43,      # 发射功率 43 dBm (20W)
        tx_height=50,         # 岸基站天线高度50米
        rx_height=5,          # 船载天线高度5米
        tx_antenna_gain_dBi=18,  # 发射天线增益18 dBi
        rx_antenna_gain_dBi=3,   # 接收天线增益3 dBi
        noise_figure_dB=7,    # 接收机噪声系数7 dB
        network_type="4G"
    )
    
    # 3. 运行仿真
    metrics = simulator_4g.simulate(
        env,
        path_loss_model="REL",     # 使用Round Earth Loss模型
        ship_velocity_ms=10,       # 船速10 m/s (约20节)
        include_fading=True        # 包含衰落效应
    )
    
    # 4. 打印详细报告
    report = simulator_4g.print_simulation_report(env, metrics)
    print(report)
    
    return metrics


def demo_distance_analysis():
    """
    不同距离的信道质量分析
    """
    print("\n" + "=" * 70)
    print("演示2: 距离对信道质量的影响 / Demo 2: Distance vs Channel Quality")
    print("=" * 70)
    
    simulator = MaritimeChannelSimulator(
        frequency_ghz=2.6,
        bandwidth_mhz=20,
        tx_power_dbm=43,
        tx_height=50,
        rx_height=5,
        network_type="4G"
    )
    
    env = MaritimeEnvironment(
        sea_state=SeaState.MODERATE,
        weather=WeatherCondition.CLEAR
    )
    
    distances = [1, 2, 5, 10, 15, 20, 30, 40, 50, 60, 70]  # km
    
    print(f"\n{'距离(km)':<10} {'路径损耗(dB)':<14} {'SNR(dB)':<10} {'RSSI(dBm)':<12} "
          f"{'丢包率(%)':<12} {'时延(ms)':<10} {'容量(Mbps)':<12}")
    print("-" * 90)
    
    results = []
    for dist_km in distances:
        env.shore_distance = dist_km * 1000
        
        # 多次仿真取平均 (因为包含随机衰落)
        n_samples = 1000
        metrics_list = [simulator.simulate(env, include_fading=True) for _ in range(n_samples)]
        
        avg_pl = np.mean([m.path_loss_dB for m in metrics_list])
        avg_snr = np.mean([m.snr_dB for m in metrics_list])
        avg_rssi = np.mean([m.rssi_dBm for m in metrics_list])
        avg_plr = np.mean([m.packet_loss_rate for m in metrics_list])
        avg_delay = np.mean([m.delay_ms for m in metrics_list])
        avg_capacity = np.mean([m.channel_capacity_bps for m in metrics_list]) / 1e6
        
        print(f"{dist_km:<10} {avg_pl:<14.2f} {avg_snr:<10.2f} {avg_rssi:<12.2f} "
              f"{avg_plr*100:<12.4f} {avg_delay:<10.2f} {avg_capacity:<12.2f}")
        
        results.append({
            'distance_km': dist_km,
            'path_loss_dB': avg_pl,
            'snr_dB': avg_snr,
            'rssi_dBm': avg_rssi,
            'packet_loss_rate': avg_plr,
            'delay_ms': avg_delay,
            'capacity_mbps': avg_capacity
        })
    
    # 分析覆盖范围
    print("\n【覆盖范围分析】")
    
    # SNR > 10 dB 通常可以保证良好的通信质量
    good_coverage = [r for r in results if r['snr_dB'] > 10]
    if good_coverage:
        max_good_dist = max(r['distance_km'] for r in good_coverage)
        print(f"良好信号覆盖距离 (SNR > 10 dB): {max_good_dist} km")
    
    # SNR > 3 dB 为最小可用信号
    usable_coverage = [r for r in results if r['snr_dB'] > 3]
    if usable_coverage:
        max_usable_dist = max(r['distance_km'] for r in usable_coverage)
        print(f"可用信号覆盖距离 (SNR > 3 dB): {max_usable_dist} km")
    
    # 丢包率 < 1% 为视频通话质量
    video_quality = [r for r in results if r['packet_loss_rate'] < 0.01]
    if video_quality:
        max_video_dist = max(r['distance_km'] for r in video_quality)
        print(f"视频通话质量距离 (丢包率 < 1%): {max_video_dist} km")
    
    return results


def demo_sea_state_analysis():
    """
    不同海况对信道的影响分析
    """
    print("\n" + "=" * 70)
    print("演示3: 海况对信道质量的影响 / Demo 3: Sea State vs Channel Quality")
    print("=" * 70)
    
    simulator = MaritimeChannelSimulator(
        frequency_ghz=2.6,
        bandwidth_mhz=20,
        tx_power_dbm=43,
        tx_height=50,
        rx_height=5,
        network_type="4G"
    )
    
    env = MaritimeEnvironment(
        shore_distance=20000,  # 固定20公里
        weather=WeatherCondition.CLEAR
    )
    
    # 波高与海况对应关系
    wave_heights = {
        SeaState.CALM_GLASSY: 0.0,
        SeaState.CALM_RIPPLED: 0.05,
        SeaState.SMOOTH: 0.3,
        SeaState.SLIGHT: 0.9,
        SeaState.MODERATE: 1.8,
        SeaState.ROUGH: 3.2,
        SeaState.VERY_ROUGH: 5.0,
        SeaState.HIGH: 7.5,
        SeaState.VERY_HIGH: 11.0,
        SeaState.PHENOMENAL: 16.0
    }
    
    print(f"\n{'海况':<20} {'波高(m)':<10} {'阴影衰落(dB)':<14} {'K因子(dB)':<12} "
          f"{'时延扩展(ns)':<14} {'丢包率(%)':<12}")
    print("-" * 82)
    
    for sea_state in [SeaState.CALM_GLASSY, SeaState.SMOOTH, SeaState.SLIGHT,
                      SeaState.MODERATE, SeaState.ROUGH, SeaState.VERY_ROUGH, SeaState.HIGH]:
        env.sea_state = sea_state
        env.wave_height = wave_heights[sea_state]
        
        # 多次仿真
        metrics_list = [simulator.simulate(env) for _ in range(10)]
        
        avg_shadow = np.mean([abs(m.shadow_fading_dB) for m in metrics_list])
        avg_k = np.mean([m.rician_k_factor_dB for m in metrics_list])
        avg_delay = np.mean([m.rms_delay_spread_ns for m in metrics_list])
        avg_plr = np.mean([m.packet_loss_rate for m in metrics_list])
        
        print(f"{sea_state.name:<20} {env.wave_height:<10.1f} {avg_shadow:<14.2f} "
              f"{avg_k:<12.2f} {avg_delay:<14.2f} {avg_plr*100:<12.4f}")
    
    print("\n【海况影响分析说明】")
    print("- 阴影衰落: 海况越差，阴影衰落标准差越大，信号波动越剧烈")
    print("- K因子: 海况越差，K因子越小，意味着散射分量增强，LOS分量相对减弱")
    print("- 时延扩展: 海况越差，海面反射更加复杂，时延扩展增大")
    print("- 丢包率: 综合影响下，恶劣海况会显著增加丢包率")


def demo_weather_analysis():
    """
    不同天气对信道的影响分析
    """
    print("\n" + "=" * 70)
    print("演示4: 天气对信道质量的影响 / Demo 4: Weather vs Channel Quality")
    print("=" * 70)
    
    simulator = MaritimeChannelSimulator(
        frequency_ghz=2.6,
        bandwidth_mhz=20,
        tx_power_dbm=43,
        tx_height=50,
        rx_height=5,
        network_type="4G"
    )
    
    env = MaritimeEnvironment(
        shore_distance=20000,
        sea_state=SeaState.MODERATE,
        wave_height=1.8
    )
    
    print(f"\n{'天气条件':<20} {'附加损耗(dB)':<15} {'SNR(dB)':<12} {'丢包率(%)':<12}")
    print("-" * 59)
    
    weather_conditions = [
        (WeatherCondition.CLEAR, 10.0),      # 晴朗，能见度10km
        (WeatherCondition.CLOUDY, 8.0),      # 多云
        (WeatherCondition.FOG, 0.5),         # 大雾，能见度0.5km
        (WeatherCondition.LIGHT_RAIN, 5.0),  # 小雨
        (WeatherCondition.MODERATE_RAIN, 3.0),  # 中雨
        (WeatherCondition.HEAVY_RAIN, 2.0),  # 大雨
        (WeatherCondition.STORM, 1.0),       # 暴风雨
    ]
    
    baseline_snr = None
    
    for weather, visibility in weather_conditions:
        env.weather = weather
        env.visibility = visibility
        
        metrics = simulator.simulate(env)
        
        if baseline_snr is None:
            baseline_snr = metrics.snr_dB
            additional_loss = 0
        else:
            additional_loss = baseline_snr - metrics.snr_dB
        
        print(f"{weather.name:<20} {additional_loss:<15.2f} {metrics.snr_dB:<12.2f} "
              f"{metrics.packet_loss_rate*100:<12.4f}")
    
    print("\n【天气影响说明】")
    print("- 雾: 主要影响毫米波频段，对sub-6GHz频段影响较小")
    print("- 雨: 频率越高，雨衰越严重；暴雨对5G毫米波影响显著")
    print("- 附加损耗: 相对于晴朗天气的额外路径损耗")


def demo_4g_vs_5g():
    """
    4G与5G对比分析
    """
    print("\n" + "=" * 70)
    print("演示5: 4G与5G对比 / Demo 5: 4G vs 5G Comparison")
    print("=" * 70)
    
    env = MaritimeEnvironment(
        shore_distance=10000,
        sea_state=SeaState.MODERATE,
        weather=WeatherCondition.CLEAR
    )
    
    # 4G LTE配置
    sim_4g = MaritimeChannelSimulator(
        frequency_ghz=2.6,    # LTE Band 7
        bandwidth_mhz=20,
        tx_power_dbm=43,
        tx_height=50,
        rx_height=5,
        network_type="4G"
    )
    
    # 5G NR Sub-6 配置
    sim_5g_sub6 = MaritimeChannelSimulator(
        frequency_ghz=3.5,    # n78 band
        bandwidth_mhz=100,
        tx_power_dbm=43,
        tx_height=50,
        rx_height=5,
        network_type="5G"
    )
    
    # 5G NR mmWave 配置 (仅供参考，海上实际使用较少)
    sim_5g_mmw = MaritimeChannelSimulator(
        frequency_ghz=28,     # n257 band
        bandwidth_mhz=400,
        tx_power_dbm=40,
        tx_height=50,
        rx_height=5,
        network_type="5G"
    )
    
    print("\n固定距离10 km对比:")
    print(f"{'指标':<25} {'4G LTE':<15} {'5G Sub-6':<15} {'5G mmWave':<15}")
    print(f"{'频率 (GHz)':<25} {'2.6':<15} {'3.5':<15} {'28':<15}")
    print(f"{'带宽 (MHz)':<25} {'20':<15} {'100':<15} {'400':<15}")
    print("-" * 70)
    
    m_4g = sim_4g.simulate(env)
    m_5g_sub6 = sim_5g_sub6.simulate(env)
    m_5g_mmw = sim_5g_mmw.simulate(env)
    
    print(f"{'路径损耗 (dB)':<25} {m_4g.path_loss_dB:<15.2f} {m_5g_sub6.path_loss_dB:<15.2f} "
          f"{m_5g_mmw.path_loss_dB:<15.2f}")
    print(f"{'SNR (dB)':<25} {m_4g.snr_dB:<15.2f} {m_5g_sub6.snr_dB:<15.2f} "
          f"{m_5g_mmw.snr_dB:<15.2f}")
    print(f"{'时延 (ms)':<25} {m_4g.delay_ms:<15.2f} {m_5g_sub6.delay_ms:<15.2f} "
          f"{m_5g_mmw.delay_ms:<15.2f}")
    print(f"{'容量 (Mbps)':<25} {m_4g.channel_capacity_bps/1e6:<15.2f} "
          f"{m_5g_sub6.channel_capacity_bps/1e6:<15.2f} "
          f"{m_5g_mmw.channel_capacity_bps/1e6:<15.2f}")
    print(f"{'丢包率 (%)':<25} {m_4g.packet_loss_rate*100:<15.4f} "
          f"{m_5g_sub6.packet_loss_rate*100:<15.4f} "
          f"{m_5g_mmw.packet_loss_rate*100:<15.4f}")
    
    print("\n【4G vs 5G分析】")
    print("- 5G Sub-6 GHz: 路径损耗略高于4G，但带宽更大，总吞吐量更高")
    print("- 5G mmWave: 路径损耗显著增加，不适合远距离海上通信")
    print("- 近海通信建议: 优先使用Sub-6 GHz频段的4G/5G")
    print("- 时延: 5G处理时延更低，但传播时延取决于距离")


def demo_scenario_class():
    """
    使用ScenarioMaritime类的演示
    """
    print("\n" + "=" * 70)
    print("演示6: ScenarioMaritime类使用 / Demo 6: Using ScenarioMaritime Class")
    print("=" * 70)
    
    # 创建Land-to-Ship场景
    scenario = ScenarioMaritimeL2S(
        fcGHz=2.6,
        posx_min=0, posx_max=50000,
        posy_min=-25000, posy_max=25000,
        grid_number=100,
        bspos=[0, 0, 50],  # 岸基站位置
        Ptx_db=43,
        network_type="4G"
    )
    
    # 设置海上环境
    scenario.set_maritime_environment(
        sea_state=4,
        weather="CLEAR",
        visibility=10
    )
    
    print(f"\n场景名称: {scenario.name}")
    print(f"基站位置: {scenario.BS_pos}")
    print(f"海况: {scenario.maritime_env.sea_state.name}")
    
    # 测试单点
    MS_pos = [15000, 0, 5]  # 15 km处，船高5m
    metrics = scenario.get_channel_metrics(MS_pos, velocity_ms=10)
    
    print(f"\n移动站位置: {MS_pos}")
    print(f"路径损耗: {metrics.path_loss_dB:.2f} dB")
    print(f"SNR: {metrics.snr_dB:.2f} dB")
    print(f"丢包率: {metrics.packet_loss_rate*100:.4f}%")
    print(f"时延: {metrics.delay_ms:.2f} ms")
    
    # 模拟航行路径
    print("\n【航行路径仿真】")
    print("模拟船舶从岸边1km处航行到30km处...")
    
    positions = [[x * 1000, 0, 5] for x in range(1, 31, 2)]
    times = list(range(len(positions)))
    
    results = scenario.simulate_path(positions, times, velocity_ms=10)
    
    print(f"\n{'距离(km)':<10} {'SNR(dB)':<12} {'丢包率(%)':<12} {'容量(Mbps)':<12}")
    print("-" * 46)
    
    for i in range(len(results['distance'])):
        print(f"{results['distance'][i]:<10.1f} {results['snr_dB'][i]:<12.2f} "
              f"{results['packet_loss_rate'][i]*100:<12.4f} "
              f"{results['channel_capacity_mbps'][i]:<12.2f}")


def demo_quick_simulate():
    """
    快速仿真接口演示
    """
    print("\n" + "=" * 70)
    print("演示7: 快速仿真接口 / Demo 7: Quick Simulation Interface")
    print("=" * 70)
    
    print("\n使用quick_simulate()函数进行快速仿真:")
    print("-" * 50)
    
    # 场景1: 近海良好条件
    result1 = quick_simulate(
        shore_distance_km=5,
        sea_state=2,  # Smooth
        weather="CLEAR",
        frequency_ghz=2.6,
        network_type="4G"
    )
    print(f"\n场景1: 5km, 轻浪, 晴朗 (4G 2.6GHz)")
    print(f"  路径损耗: {result1['path_loss_dB']:.2f} dB")
    print(f"  SNR: {result1['snr_dB']:.2f} dB")
    print(f"  丢包率: {result1['packet_loss_rate']*100:.4f}%")
    print(f"  吞吐量: {result1['channel_capacity_mbps']:.2f} Mbps")
    
    # 场景2: 远海中等条件
    result2 = quick_simulate(
        shore_distance_km=30,
        sea_state=4,  # Moderate
        weather="CLOUDY",
        frequency_ghz=2.6,
        network_type="4G"
    )
    print(f"\n场景2: 30km, 中浪, 多云 (4G 2.6GHz)")
    print(f"  路径损耗: {result2['path_loss_dB']:.2f} dB")
    print(f"  SNR: {result2['snr_dB']:.2f} dB")
    print(f"  丢包率: {result2['packet_loss_rate']*100:.4f}%")
    print(f"  吞吐量: {result2['channel_capacity_mbps']:.2f} Mbps")
    
    # 场景3: 5G测试
    result3 = quick_simulate(
        shore_distance_km=10,
        sea_state=3,
        weather="CLEAR",
        frequency_ghz=3.5,
        network_type="5G"
    )
    print(f"\n场景3: 10km, 轻浪, 晴朗 (5G 3.5GHz)")
    print(f"  路径损耗: {result3['path_loss_dB']:.2f} dB")
    print(f"  SNR: {result3['snr_dB']:.2f} dB")
    print(f"  丢包率: {result3['packet_loss_rate']*100:.4f}%")
    print(f"  吞吐量: {result3['channel_capacity_mbps']:.2f} Mbps")


def main():
    """主函数"""
    print("=" * 70)
    print("   海上4G/5G信道仿真演示程序")
    print("   Maritime 4G/5G Channel Simulation Demo")
    print("=" * 70)
    print("\n本程序演示海上近海通信信道的仿真分析")
    print("参考文献:")
    print("- 3GPP TR 38.901 V14.0.0")
    print("- ITU-R P.1546-6")  
    print("- Yang et al., IEEE TAP 2019 (REL Model)")
    print("- Li et al., JMSE 2021 (Maritime Measurement)")
    print("- Wang et al., Front. Mar. Sci. 2023 (Sea State Model)")
    
    # 运行各项演示
    demo_basic_simulation()
    demo_distance_analysis()
    demo_sea_state_analysis()
    demo_weather_analysis()
    demo_4g_vs_5g()
    demo_scenario_class()
    demo_quick_simulate()
    
    print("\n" + "=" * 70)
    print("演示完成 / Demo Completed")
    print("=" * 70)


if __name__ == "__main__":
    main()
