#!/usr/bin/env python3
"""
海上卫星通信信道仿真模型 - 使用示例
Maritime Satellite Communication Channel Simulation - Usage Examples

本文件展示了如何使用信道仿真模型进行各种仿真场景。

运行方法:
    python examples.py

作者: Maritime Satellite Channel Simulator
版本: 1.0.0
"""

import numpy as np
import sys
import os

# 添加模块路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from maritime_satellite_channel import (
    MaritimeSatelliteChannelSimulator,
    MaritimeEnvironment,
    SatelliteSystem,
    IonosphericActivityLevel,
    calculate_fspl,
    calculate_rain_attenuation_p618,
    calculate_ionospheric_effects,
    create_fading_model,
    FadingModel,
    create_vessel_motion_model,
    VesselSize,
    PhysicalConstants
)


def example_1_basic_simulation():
    """
    示例1: 基本仿真
    
    展示如何创建仿真器并对所有卫星系统进行仿真
    """
    print("\n" + "="*70)
    print("示例1: 基本信道仿真")
    print("="*70)
    
    # 创建仿真器
    simulator = MaritimeSatelliteChannelSimulator(
        update_interval_s=10.0,
        include_fading=True,
        ionospheric_activity=IonosphericActivityLevel.MEDIUM,
        random_seed=42
    )
    
    # 设置海上环境参数
    # 场景: 南海航行的货船
    environment = MaritimeEnvironment(
        latitude=18.0,              # 南海纬度
        longitude=115.0,            # 南海经度
        sea_state=4,                # 中等海况
        rain_rate_mmph=5.0,         # 小雨
        wind_speed_mps=12.0,        # 风速 12 m/s
        temperature_c=28.0,         # 热带温度
        pressure_hpa=1010.0,        # 气压
        hour_local=14.0,            # 下午2点
        vessel_type="cargo_feeder", # 集装箱支线船
        vessel_speed_knots=15.0,    # 航速 15节
        vessel_heading_deg=45.0     # 航向 东北
    )
    
    print(f"\n环境参数:")
    print(f"  位置: ({environment.latitude}°N, {environment.longitude}°E)")
    print(f"  海况等级: {environment.sea_state}")
    print(f"  雨强: {environment.rain_rate_mmph} mm/h")
    print(f"  船型: {environment.vessel_type}")
    
    # 仿真所有卫星系统
    results = simulator.simulate_all_systems(environment)
    
    # 打印结果摘要
    simulator.print_summary(results)
    
    return results


def example_2_single_system_detailed():
    """
    示例2: 单系统详细分析
    
    对单个卫星系统进行详细的信道分析
    """
    print("\n" + "="*70)
    print("示例2: Starlink系统详细分析")
    print("="*70)
    
    simulator = MaritimeSatelliteChannelSimulator(random_seed=123)
    
    environment = MaritimeEnvironment(
        latitude=35.0,
        longitude=140.0,  # 日本东海岸
        sea_state=3,
        rain_rate_mmph=0.0,  # 晴天
        vessel_type="tanker_vlcc"
    )
    
    # 仿真Starlink
    result = simulator.simulate_single_system(environment, SatelliteSystem.STARLINK)
    
    if result.is_visible and result.metrics:
        m = result.metrics
        print(f"\nStarlink信道分析:")
        print(f"  视角信息:")
        print(f"    仰角: {m.elevation_deg:.1f}°")
        print(f"    斜距: {m.slant_range_km:.0f} km")
        print(f"\n  路径损耗分析:")
        print(f"    自由空间损耗: {m.fspl_dB:.1f} dB")
        print(f"    大气衰减: {m.atmospheric_loss_dB:.2f} dB")
        print(f"    雨衰: {m.rain_attenuation_dB:.2f} dB")
        print(f"    总路径损耗: {m.total_path_loss_dB:.1f} dB")
        print(f"\n  时延与多普勒:")
        print(f"    传播时延: {m.propagation_delay_ms:.2f} ms")
        print(f"    多普勒频移: {m.doppler_shift_hz:.0f} Hz")
        print(f"\n  链路性能:")
        print(f"    估计SNR: {m.snr_dB:.1f} dB")
        print(f"    链路余量: {m.link_margin_dB:.1f} dB")
        print(f"    估计带宽: {m.available_bandwidth_mbps:.1f} Mbps")
        print(f"    丢包率: {m.packet_loss_rate:.2%}")
        
        if result.doppler:
            print(f"\n  多普勒详细:")
            print(f"    频移率: {result.doppler.frequency_rate_hz_s:.1f} Hz/s")
            print(f"    归一化: {result.doppler.normalized_shift_ppm:.2f} ppm")
    else:
        print("  Starlink不可见")


def example_3_time_series_simulation():
    """
    示例3: 时变信道仿真
    
    生成信道的时间序列数据
    """
    print("\n" + "="*70)
    print("示例3: 时变信道仿真 (60秒)")
    print("="*70)
    
    simulator = MaritimeSatelliteChannelSimulator(
        include_fading=True,
        random_seed=456
    )
    
    environment = MaritimeEnvironment(
        latitude=20.0,
        longitude=110.0,
        sea_state=5,  # 大浪
        rain_rate_mmph=10.0,
        vessel_type="cargo_feeder"
    )
    
    # 生成60秒的时间序列，采样率10Hz
    time_series = simulator.simulate_time_series(
        environment,
        SatelliteSystem.INMARSAT,
        duration_s=60.0,
        sample_rate_hz=10.0
    )
    
    # 分析结果
    t = time_series["time_s"]
    total_loss = time_series["total_path_loss_dB"]
    pointing_loss = time_series["pointing_loss_dB"]
    fading = time_series["fading_dB"]
    
    print(f"\n时间序列统计:")
    print(f"  持续时间: {t[-1]:.1f} 秒")
    print(f"  采样点数: {len(t)}")
    print(f"\n  总路径损耗:")
    print(f"    均值: {np.mean(total_loss):.1f} dB")
    print(f"    标准差: {np.std(total_loss):.2f} dB")
    print(f"    最大值: {np.max(total_loss):.1f} dB")
    print(f"    最小值: {np.min(total_loss):.1f} dB")
    print(f"\n  指向损耗:")
    print(f"    均值: {np.mean(pointing_loss):.2f} dB")
    print(f"    最大值: {np.max(pointing_loss):.2f} dB")
    print(f"\n  衰落:")
    print(f"    均值: {np.mean(fading):.2f} dB")
    print(f"    标准差: {np.std(fading):.2f} dB")


def example_4_compare_systems():
    """
    示例4: 多系统对比
    
    对比不同卫星系统在相同环境下的性能
    """
    print("\n" + "="*70)
    print("示例4: GEO vs LEO 系统对比")
    print("="*70)
    
    simulator = MaritimeSatelliteChannelSimulator()
    
    environment = MaritimeEnvironment(
        latitude=30.0,
        longitude=125.0,
        sea_state=3,
        rain_rate_mmph=2.0
    )
    
    # 对比的系统
    systems = [
        (SatelliteSystem.INMARSAT, "Inmarsat (GEO, L波段)"),
        (SatelliteSystem.TIANTONG, "天通一号 (GEO, S波段)"),
        (SatelliteSystem.STARLINK, "Starlink (LEO, Ku波段)"),
        (SatelliteSystem.IRIDIUM, "铱星 (LEO, L波段)"),
    ]
    
    print(f"\n{'系统':<25} {'时延(ms)':<12} {'多普勒(Hz)':<15} {'SNR(dB)':<10} {'带宽(Mbps)':<12}")
    print("-" * 75)
    
    for system, name in systems:
        result = simulator.simulate_single_system(environment, system)
        
        if result.is_visible and result.metrics:
            m = result.metrics
            print(f"{name:<25} {m.propagation_delay_ms:<12.1f} "
                  f"{m.doppler_shift_hz:<15.0f} {m.snr_dB:<10.1f} "
                  f"{m.available_bandwidth_mbps:<12.1f}")
        else:
            print(f"{name:<25} {'N/A':<12} {'N/A':<15} {'N/A':<10} {'N/A':<12}")


def example_5_rain_attenuation_analysis():
    """
    示例5: 雨衰分析
    
    分析不同频段在不同雨强下的衰减
    """
    print("\n" + "="*70)
    print("示例5: 雨衰分析 (ITU-R P.618)")
    print("="*70)
    
    # 不同频率 [GHz]
    frequencies = [1.5, 2.0, 12.0, 20.0, 30.0]
    
    # 不同雨强 [mm/h]
    rain_rates = [1, 5, 10, 25, 50]
    
    elevation = 30.0  # 仰角
    
    print(f"\n仰角: {elevation}°")
    print(f"\n{'频率(GHz)':<12}", end="")
    for R in rain_rates:
        print(f"R={R}mm/h".ljust(12), end="")
    print()
    print("-" * 70)
    
    for freq in frequencies:
        print(f"{freq:<12.1f}", end="")
        for R in rain_rates:
            attenuation = calculate_rain_attenuation_p618(
                R, freq, elevation, 0.0, latitude=25.0
            )
            print(f"{attenuation:<12.2f}", end="")
        print(" dB")
    
    print("\n注: 雨衰与频率和雨强高度相关，Ku/Ka波段影响显著")


def example_6_ionospheric_effects():
    """
    示例6: 电离层效应分析
    
    分析电离层对不同频率的影响
    """
    print("\n" + "="*70)
    print("示例6: 电离层效应分析 (ITU-R P.531)")
    print("="*70)
    
    frequencies_ghz = [1.5, 2.0, 4.0, 12.0]
    elevation = 45.0
    latitude = 20.0  # 赤道附近
    longitude = 110.0
    
    print(f"\n仰角: {elevation}°, 位置: ({latitude}°N, {longitude}°E)")
    print(f"电离层活动: 中等")
    
    print(f"\n{'频率(GHz)':<12} {'群时延(μs)':<15} {'法拉第旋转(°)':<18} {'S4闪烁指数':<15}")
    print("-" * 60)
    
    for freq_ghz in frequencies_ghz:
        freq_hz = freq_ghz * 1e9
        effects = calculate_ionospheric_effects(
            freq_hz, elevation, latitude, longitude, 
            hour_local=14.0,
            activity_level=IonosphericActivityLevel.MEDIUM
        )
        
        delay_us = effects.group_delay_s * 1e6
        faraday = effects.faraday_rotation_deg
        s4 = effects.scintillation.S4_index
        
        print(f"{freq_ghz:<12.1f} {delay_us:<15.3f} {faraday:<18.1f} {s4:<15.3f}")
    
    print("\n注: 电离层效应与f²成反比，L/S波段影响显著，Ku波段可忽略")


def example_7_fading_models():
    """
    示例7: 衰落模型对比
    
    对比Loo和Lutz衰落模型
    """
    print("\n" + "="*70)
    print("示例7: 衰落模型对比")
    print("="*70)
    
    n_samples = 1000
    
    # Loo模型
    loo_model = create_fading_model(
        FadingModel.LOO, 
        environment="light_shadowing",
        seed=789
    )
    
    loo_samples = []
    for _ in range(n_samples):
        sample = loo_model.generate_sample()
        loo_samples.append(sample.amplitude_dB)
    loo_samples = np.array(loo_samples)
    
    # Lutz模型
    lutz_model = create_fading_model(
        FadingModel.LUTZ,
        environment="open_sea",
        seed=789
    )
    
    lutz_samples = []
    for _ in range(n_samples):
        sample = lutz_model.generate_sample(time_step=0.1)
        lutz_samples.append(sample.amplitude_dB)
    lutz_samples = np.array(lutz_samples)
    
    print(f"\n样本数: {n_samples}")
    print(f"\n{'模型':<15} {'均值(dB)':<12} {'标准差(dB)':<12} {'1%分位(dB)':<12}")
    print("-" * 50)
    print(f"{'Loo':<15} {np.mean(loo_samples):<12.2f} "
          f"{np.std(loo_samples):<12.2f} {np.percentile(loo_samples, 1):<12.2f}")
    print(f"{'Lutz':<15} {np.mean(lutz_samples):<12.2f} "
          f"{np.std(lutz_samples):<12.2f} {np.percentile(lutz_samples, 1):<12.2f}")


def example_8_vessel_motion():
    """
    示例8: 船舶运动影响
    
    分析不同海况下的船舶运动
    """
    print("\n" + "="*70)
    print("示例8: 船舶运动与天线指向误差")
    print("="*70)
    
    vessel_types = ["fishing_boat", "cargo_feeder", "tanker_vlcc"]
    sea_states = [3, 5, 7]
    
    print(f"\n{'船型':<20} {'海况':<8} {'横摇RMS(°)':<15} {'纵摇RMS(°)':<15}")
    print("-" * 60)
    
    for vessel in vessel_types:
        for sea_state in sea_states:
            motion_model = create_vessel_motion_model(
                vessel, sea_state, "sinusoidal", seed=100
            )
            
            # 生成60秒数据
            t, roll, pitch, yaw = motion_model.generate_time_series(60.0, 10.0)
            
            roll_rms = np.sqrt(np.mean(roll**2))
            pitch_rms = np.sqrt(np.mean(pitch**2))
            
            print(f"{vessel:<20} {sea_state:<8} {roll_rms:<15.2f} {pitch_rms:<15.2f}")


def example_9_export_results():
    """
    示例9: 导出仿真结果
    
    将仿真结果导出为JSON格式
    """
    print("\n" + "="*70)
    print("示例9: 导出仿真结果")
    print("="*70)
    
    simulator = MaritimeSatelliteChannelSimulator()
    
    environment = MaritimeEnvironment(
        latitude=22.0,
        longitude=114.0,  # 香港附近
        sea_state=3
    )
    
    results = simulator.simulate_all_systems(environment)
    
    # 导出到文件
    output_file = "simulation_results.json"
    simulator.export_results(results, output_file)
    
    print(f"\n结果已导出到: {output_file}")
    
    # 显示部分内容
    import json
    with open(output_file, 'r') as f:
        data = json.load(f)
    
    print(f"\n导出数据预览 (前2个系统):")
    for i, (system, result) in enumerate(data.items()):
        if i >= 2:
            break
        print(f"\n{system}:")
        if result.get("metrics"):
            print(f"  SNR: {result['metrics']['snr_dB']} dB")
            print(f"  带宽: {result['metrics']['available_bandwidth_mbps']} Mbps")


def main():
    """运行所有示例"""
    print("\n" + "#"*70)
    print("# 海上卫星通信信道仿真模型 - 示例程序")
    print("# Maritime Satellite Communication Channel Simulator - Examples")
    print("#"*70)
    
    # 运行各示例
    example_1_basic_simulation()
    example_2_single_system_detailed()
    example_3_time_series_simulation()
    example_4_compare_systems()
    example_5_rain_attenuation_analysis()
    example_6_ionospheric_effects()
    example_7_fading_models()
    example_8_vessel_motion()
    example_9_export_results()
    
    print("\n" + "#"*70)
    print("# 所有示例运行完成!")
    print("#"*70 + "\n")


if __name__ == "__main__":
    main()
