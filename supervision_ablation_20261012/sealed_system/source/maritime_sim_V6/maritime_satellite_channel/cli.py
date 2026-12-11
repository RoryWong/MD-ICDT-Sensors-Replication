#!/usr/bin/env python3
"""
海上卫星通信信道仿真模型 - 命令行界面
Maritime Satellite Communication Channel Simulator - CLI

使用方法:
    # 交互模式
    python cli.py
    
    # 直接仿真
    python cli.py --lat 25 --lon 120 --sea-state 4 --rain 5

作者: Maritime Satellite Channel Simulator
版本: 1.0.0
"""

import argparse
import sys
import os
import json
from datetime import datetime

# 添加模块路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from maritime_satellite_channel import (
    MaritimeSatelliteChannelSimulator,
    MaritimeEnvironment,
    SatelliteSystem,
    IonosphericActivityLevel
)


def create_parser():
    """创建命令行参数解析器"""
    parser = argparse.ArgumentParser(
        description='海上卫星通信信道仿真模型 Maritime Satellite Channel Simulator',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
示例 Examples:
  # 基本仿真
  python cli.py --lat 25 --lon 120
  
  # 指定环境条件
  python cli.py --lat 35 --lon 140 --sea-state 5 --rain 10
  
  # 仿真特定系统
  python cli.py --lat 25 --lon 120 --system starlink
  
  # 导出JSON结果
  python cli.py --lat 25 --lon 120 --output results.json
  
  # 交互模式
  python cli.py --interactive
        '''
    )
    
    # 位置参数
    parser.add_argument('--lat', type=float, 
                        help='纬度 Latitude [°N] (-90 to 90)')
    parser.add_argument('--lon', type=float,
                        help='经度 Longitude [°E] (-180 to 180)')
    
    # 环境参数
    parser.add_argument('--sea-state', type=int, default=4,
                        choices=range(0, 10),
                        help='道格拉斯海况等级 (0-9, 默认: 4)')
    parser.add_argument('--rain', type=float, default=0.0,
                        help='雨强 Rain rate [mm/h] (默认: 0)')
    parser.add_argument('--wind', type=float, default=10.0,
                        help='风速 Wind speed [m/s] (默认: 10)')
    parser.add_argument('--temp', type=float, default=20.0,
                        help='气温 Temperature [°C] (默认: 20)')
    
    # 船舶参数
    parser.add_argument('--vessel', type=str, default='cargo_feeder',
                        choices=['fishing_boat', 'cargo_feeder', 'tanker_vlcc', 
                                'cruise_ship', 'naval_vessel'],
                        help='船舶类型 (默认: cargo_feeder)')
    parser.add_argument('--speed', type=float, default=12.0,
                        help='船速 Vessel speed [knots] (默认: 12)')
    parser.add_argument('--heading', type=float, default=0.0,
                        help='航向 Heading [°] (默认: 0)')
    
    # 仿真参数
    parser.add_argument('--system', type=str, default='all',
                        choices=['all', 'inmarsat', 'tiantong', 'starlink', 
                                'iridium', 'china_satnet'],
                        help='卫星系统 (默认: all)')
    parser.add_argument('--ionosphere', type=str, default='medium',
                        choices=['low', 'medium', 'high'],
                        help='电离层活动等级 (默认: medium)')
    parser.add_argument('--no-fading', action='store_true',
                        help='禁用衰落仿真')
    
    # 输出参数
    parser.add_argument('--output', '-o', type=str,
                        help='输出JSON文件路径')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='静默模式，只输出JSON')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='详细输出模式')
    
    # 模式参数
    parser.add_argument('--interactive', '-i', action='store_true',
                        help='交互模式')
    parser.add_argument('--version', action='version', 
                        version='Maritime Satellite Channel Simulator v1.0.0')
    
    return parser


def get_satellite_system_enum(name: str) -> SatelliteSystem:
    """将系统名称转换为枚举"""
    mapping = {
        'inmarsat': SatelliteSystem.INMARSAT,
        'tiantong': SatelliteSystem.TIANTONG,
        'starlink': SatelliteSystem.STARLINK,
        'iridium': SatelliteSystem.IRIDIUM,
        'china_satnet': SatelliteSystem.CHINA_SATNET
    }
    return mapping.get(name.lower())


def get_ionosphere_level(name: str) -> IonosphericActivityLevel:
    """将电离层活动名称转换为枚举"""
    mapping = {
        'low': IonosphericActivityLevel.LOW,
        'medium': IonosphericActivityLevel.MEDIUM,
        'high': IonosphericActivityLevel.HIGH
    }
    return mapping.get(name.lower(), IonosphericActivityLevel.MEDIUM)


def interactive_mode():
    """交互模式"""
    print("\n" + "="*60)
    print("海上卫星通信信道仿真模型 - 交互模式")
    print("Maritime Satellite Channel Simulator - Interactive Mode")
    print("="*60)
    
    # 获取位置
    while True:
        try:
            lat = float(input("\n请输入纬度 Latitude [°N] (-90 to 90): "))
            if -90 <= lat <= 90:
                break
            print("错误: 纬度必须在-90到90之间")
        except ValueError:
            print("错误: 请输入有效数字")
    
    while True:
        try:
            lon = float(input("请输入经度 Longitude [°E] (-180 to 180): "))
            if -180 <= lon <= 180:
                break
            print("错误: 经度必须在-180到180之间")
        except ValueError:
            print("错误: 请输入有效数字")
    
    # 海况
    while True:
        try:
            sea_state = int(input("请输入海况等级 Sea State (0-9, 回车默认4): ") or "4")
            if 0 <= sea_state <= 9:
                break
            print("错误: 海况必须在0到9之间")
        except ValueError:
            print("错误: 请输入有效整数")
    
    # 雨强
    try:
        rain = float(input("请输入雨强 Rain Rate [mm/h] (回车默认0): ") or "0")
    except ValueError:
        rain = 0.0
    
    # 船型
    print("\n船舶类型选项 Vessel Types:")
    print("  1. fishing_boat (渔船)")
    print("  2. cargo_feeder (集装箱支线船)")
    print("  3. tanker_vlcc (超大型油轮)")
    print("  4. cruise_ship (游轮)")
    print("  5. naval_vessel (军舰)")
    vessel_choice = input("请选择船型 (1-5, 回车默认2): ") or "2"
    vessel_map = {
        "1": "fishing_boat", "2": "cargo_feeder", "3": "tanker_vlcc",
        "4": "cruise_ship", "5": "naval_vessel"
    }
    vessel = vessel_map.get(vessel_choice, "cargo_feeder")
    
    # 卫星系统
    print("\n卫星系统选项 Satellite Systems:")
    print("  0. all (全部系统)")
    print("  1. inmarsat (Inmarsat)")
    print("  2. tiantong (天通一号)")
    print("  3. starlink (Starlink)")
    print("  4. iridium (铱星)")
    print("  5. china_satnet (中国星网)")
    system_choice = input("请选择系统 (0-5, 回车默认0): ") or "0"
    system_map = {
        "0": "all", "1": "inmarsat", "2": "tiantong", "3": "starlink",
        "4": "iridium", "5": "china_satnet"
    }
    system = system_map.get(system_choice, "all")
    
    # 运行仿真
    run_simulation(lat, lon, sea_state, rain, 10.0, 20.0, vessel, 12.0, 0.0,
                   system, 'medium', False, None, False, True)


def run_simulation(lat, lon, sea_state, rain, wind, temp, vessel, speed, heading,
                   system, ionosphere, no_fading, output, quiet, verbose):
    """运行仿真"""
    
    if not quiet:
        print(f"\n{'='*60}")
        print("仿真参数 Simulation Parameters:")
        print(f"{'='*60}")
        print(f"  位置: ({lat}°N, {lon}°E)")
        print(f"  海况等级: {sea_state}")
        print(f"  雨强: {rain} mm/h")
        print(f"  风速: {wind} m/s")
        print(f"  船型: {vessel}")
        print(f"  卫星系统: {system}")
    
    # 创建环境
    environment = MaritimeEnvironment(
        latitude=lat,
        longitude=lon,
        sea_state=sea_state,
        rain_rate_mmph=rain,
        wind_speed_mps=wind,
        temperature_c=temp,
        vessel_type=vessel,
        vessel_speed_knots=speed,
        vessel_heading_deg=heading,
        hour_local=12.0
    )
    
    # 创建仿真器
    simulator = MaritimeSatelliteChannelSimulator(
        include_fading=not no_fading,
        ionospheric_activity=get_ionosphere_level(ionosphere),
        random_seed=42
    )
    
    # 运行仿真
    if system == 'all':
        results = simulator.simulate_all_systems(environment)
    else:
        sat_system = get_satellite_system_enum(system)
        result = simulator.simulate_single_system(environment, sat_system)
        results = {system: result}
    
    # 输出结果
    if not quiet:
        simulator.print_summary(results)
    
    # 详细输出
    if verbose and not quiet:
        print(f"\n{'='*60}")
        print("详细结果 Detailed Results:")
        print(f"{'='*60}")
        for sys_name, result in results.items():
            if result.is_visible and result.metrics:
                print(f"\n【{sys_name}】")
                print(f"  传播时延: {result.metrics.propagation_delay_ms:.2f} ms")
                print(f"  电离层时延: {result.metrics.ionospheric_delay_us:.3f} μs")
                if result.doppler:
                    print(f"  多普勒变化率: {result.doppler.frequency_rate_hz_s:.1f} Hz/s")
    
    # 导出JSON
    if output:
        export_data = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "version": "1.0.0",
                "parameters": {
                    "latitude": lat,
                    "longitude": lon,
                    "sea_state": sea_state,
                    "rain_rate_mmph": rain,
                    "vessel_type": vessel
                }
            },
            "results": {}
        }
        
        for sys_name, result in results.items():
            export_data["results"][sys_name] = result.to_dict()
        
        with open(output, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        if not quiet:
            print(f"\n结果已导出到: {output}")
    
    # 静默模式输出JSON
    if quiet:
        output_data = {sys_name: result.to_dict() for sys_name, result in results.items()}
        print(json.dumps(output_data, indent=2, ensure_ascii=False))
    
    return results


def main():
    """主函数"""
    parser = create_parser()
    args = parser.parse_args()
    
    # 交互模式
    if args.interactive:
        interactive_mode()
        return
    
    # 检查必需参数
    if args.lat is None or args.lon is None:
        print("错误: 请提供纬度和经度，或使用 --interactive 进入交互模式")
        print("示例: python cli.py --lat 25 --lon 120")
        parser.print_help()
        sys.exit(1)
    
    # 验证参数
    if not (-90 <= args.lat <= 90):
        print(f"错误: 纬度 {args.lat} 超出范围 (-90 to 90)")
        sys.exit(1)
    
    if not (-180 <= args.lon <= 180):
        print(f"错误: 经度 {args.lon} 超出范围 (-180 to 180)")
        sys.exit(1)
    
    # 运行仿真
    run_simulation(
        lat=args.lat,
        lon=args.lon,
        sea_state=args.sea_state,
        rain=args.rain,
        wind=args.wind,
        temp=args.temp,
        vessel=args.vessel,
        speed=args.speed,
        heading=args.heading,
        system=args.system,
        ionosphere=args.ionosphere,
        no_fading=args.no_fading,
        output=args.output,
        quiet=args.quiet,
        verbose=args.verbose
    )


if __name__ == "__main__":
    main()
