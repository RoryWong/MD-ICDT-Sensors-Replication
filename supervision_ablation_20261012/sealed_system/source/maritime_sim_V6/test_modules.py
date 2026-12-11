#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试脚本 - 验证所有模块是否正常工作
Test Script - Verify All Modules

作者: Maritime Communication Research
版本: 1.0.0
日期: 2025-01-12
"""

import sys
from pathlib import Path

print("=" * 70)
print("海上通信仿真系统 - 模块测试")
print("=" * 70)

# 测试1: 导入测试
print("\n【测试1: 模块导入】")
print("-" * 70)

modules_status = {}

# 测试maritime_continuous_simulator
try:
    from maritime_continuous_simulator import ContinuousSimulator
    modules_status['ContinuousSimulator'] = '✓'
    print("✓ maritime_continuous_simulator 导入成功")
except Exception as e:
    modules_status['ContinuousSimulator'] = '✗'
    print(f"✗ maritime_continuous_simulator 导入失败: {e}")

# 测试qos_adapter
try:
    from qos_adapter import QoSAdapter
    modules_status['QoSAdapter'] = '✓'
    print("✓ qos_adapter 导入成功")
except Exception as e:
    modules_status['QoSAdapter'] = '✗'
    print(f"✗ qos_adapter 导入失败: {e}")

# 测试reward_function
try:
    from reward_function import RewardCalculator, ServiceType
    modules_status['RewardCalculator'] = '✓'
    print("✓ reward_function 导入成功")
except Exception as e:
    modules_status['RewardCalculator'] = '✗'
    print(f"✗ reward_function 导入失败: {e}")

# 测试generate_training_data
try:
    from generate_training_data import TrainingDataGenerator
    modules_status['TrainingDataGenerator'] = '✓'
    print("✓ generate_training_data 导入成功")
except Exception as e:
    modules_status['TrainingDataGenerator'] = '✗'
    print(f"✗ generate_training_data 导入失败: {e}")

# 测试2: 卫星模块LEO/GEO分离
print("\n【测试2: 卫星模块LEO/GEO分离】")
print("-" * 70)

try:
    from maritime_satellite_channel.channel_simulator import simulate as simulate_sat
    
    test_env = {
        'lat': 30.0,
        'lon': 122.0,
        'sea_douglas': 4,
        'speed_kn': 12.0
    }
    
    result = simulate_sat(test_env)
    
    if 'LEO' in result and 'GEO' in result:
        print("✓ 卫星模块返回LEO和GEO两个key")
        print(f"  LEO延迟: {result['LEO']['latency_ms']:.1f} ms")
        print(f"  GEO延迟: {result['GEO']['latency_ms']:.1f} ms")
        modules_status['Satellite_Split'] = '✓'
    else:
        print("✗ 卫星模块未正确分离LEO和GEO")
        modules_status['Satellite_Split'] = '✗'
        
except Exception as e:
    print(f"✗ 卫星模块测试失败: {e}")
    modules_status['Satellite_Split'] = '✗'

# 测试3: QoS适配器功能
print("\n【测试3: QoS适配器功能】")
print("-" * 70)

if modules_status.get('QoSAdapter') == '✓':
    try:
        adapter = QoSAdapter(observation_noise_enabled=False)
        
        test_env = {
            'lat': 30.0,
            'lon': 122.0,
            'distance_to_bs_m': 10000,
            'distance_to_shore_m': 10000,
            'sea_douglas': 4,
            'speed_kn': 12.0,
            'heading_deg': 90.0
        }
        
        qos_all = adapter.get_all_channels_qos(test_env)
        
        expected_networks = ['LTE', 'SAT_LEO', 'SAT_GEO', 'LoRa', 'VHF']
        if all(net in qos_all for net in expected_networks):
            print(f"✓ QoS适配器返回所有5种网络的数据")
            for net in expected_networks:
                qos = qos_all[net]
                print(f"  {net:10s}: SNR={qos['snr_db']:6.2f}dB, "
                      f"吞吐={qos['throughput_mbps']:6.3f}Mbps, "
                      f"延迟={qos['latency_ms']:6.1f}ms")
            modules_status['QoS_Adapter'] = '✓'
        else:
            print(f"✗ QoS适配器未返回所有网络")
            modules_status['QoS_Adapter'] = '✗'
            
    except Exception as e:
        print(f"✗ QoS适配器测试失败: {e}")
        modules_status['QoS_Adapter'] = '✗'
else:
    print("⊗ 跳过（QoSAdapter未导入）")
    modules_status['QoS_Adapter'] = '⊗'

# 测试4: 奖励函数
print("\n【测试4: 奖励函数】")
print("-" * 70)

if modules_status.get('RewardCalculator') == '✓':
    try:
        calculator = RewardCalculator(service_type=ServiceType.VIDEO)
        
        test_qos = {
            'snr_db': 15.0,
            'throughput_mbps': 10.0,
            'latency_ms': 50.0,
            'packet_loss_rate': 0.01,
            'availability': True
        }
        
        reward = calculator.calculate_reward(test_qos)
        
        if -1 <= reward <= 1:
            print(f"✓ 奖励函数计算成功: {reward:.3f}")
            modules_status['Reward_Function'] = '✓'
        else:
            print(f"✗ 奖励值超出范围 [-1, 1]: {reward}")
            modules_status['Reward_Function'] = '✗'
            
    except Exception as e:
        print(f"✗ 奖励函数测试失败: {e}")
        modules_status['Reward_Function'] = '✗'
else:
    print("⊗ 跳过（RewardCalculator未导入）")
    modules_status['Reward_Function'] = '⊗'

# 测试5: 航行模拟器
print("\n【测试5: 航行模拟器】")
print("-" * 70)

if modules_status.get('ContinuousSimulator') == '✓':
    try:
        simulator = ContinuousSimulator(step_s=1.0, seed=42, max_voyages=1)
        
        # 运行几步
        for i in range(5):
            obs = simulator.step()  # step不需要参数
        
        if 'lat' in obs and 'lon' in obs:
            print(f"✓ 航行模拟器运行正常")
            print(f"  位置: ({obs['lat']:.4f}, {obs['lon']:.4f})")
            print(f"  速度: {obs.get('speed_kn', 0):.1f} 节")
            print(f"  阶段: {obs.get('phase', 'UNKNOWN')}")
            modules_status['Simulator'] = '✓'
        else:
            print(f"✗ 航行模拟器状态不完整")
            modules_status['Simulator'] = '✗'
            
    except Exception as e:
        print(f"✗ 航行模拟器测试失败: {e}")
        import traceback
        traceback.print_exc()
        modules_status['Simulator'] = '✗'
else:
    print("⊗ 跳过（ContinuousSimulator未导入）")
    modules_status['Simulator'] = '⊗'

# 测试6: 数据生成器（简单测试）
print("\n【测试6: 数据生成器】")
print("-" * 70)

if modules_status.get('TrainingDataGenerator') == '✓':
    try:
        generator = TrainingDataGenerator(
            service_type=ServiceType.DATA,
            epsilon=0.2,
            observation_noise=False,
            random_seed=42
        )
        
        print(f"✓ 数据生成器创建成功")
        print(f"  业务类型: {generator.service_type.value}")
        print(f"  Epsilon: {generator.epsilon}")
        modules_status['Data_Generator'] = '✓'
        
    except Exception as e:
        print(f"✗ 数据生成器测试失败: {e}")
        modules_status['Data_Generator'] = '✗'
else:
    print("⊗ 跳过（TrainingDataGenerator未导入）")
    modules_status['Data_Generator'] = '⊗'

# 总结
print("\n" + "=" * 70)
print("测试总结")
print("=" * 70)

success_count = sum(1 for v in modules_status.values() if v == '✓')
fail_count = sum(1 for v in modules_status.values() if v == '✗')
skip_count = sum(1 for v in modules_status.values() if v == '⊗')
total_count = len(modules_status)

print(f"\n测试结果: {success_count}/{total_count} 通过")
print(f"  ✓ 成功: {success_count}")
print(f"  ✗ 失败: {fail_count}")
print(f"  ⊗ 跳过: {skip_count}")

print("\n详细结果:")
for module, status in modules_status.items():
    print(f"  {status} {module}")

if fail_count == 0 and success_count > 0:
    print("\n✓ 所有测试通过！系统可以正常使用。")
    exit_code = 0
elif fail_count > 0:
    print("\n✗ 部分测试失败，请检查错误信息。")
    exit_code = 1
else:
    print("\n⊗ 无法完成测试，请检查环境配置。")
    exit_code = 2

print("=" * 70)

sys.exit(exit_code)
