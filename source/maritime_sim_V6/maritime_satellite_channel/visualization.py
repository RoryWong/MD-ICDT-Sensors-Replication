"""
海上卫星通信信道仿真模型 - 可视化模块
Maritime Satellite Communication Channel Simulation - Visualization Module

本模块提供信道仿真结果的可视化功能，包括：
- 路径损耗对比图
- 信道质量时间序列
- 多系统性能雷达图
- 雨衰/电离层效应曲线

依赖: matplotlib, numpy

作者: Maritime Satellite Channel Simulator
版本: 1.0.0
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
import os

# 尝试导入matplotlib
try:
    import matplotlib
    matplotlib.use('Agg')  # 使用非交互式后端
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from matplotlib.collections import PatchCollection
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not installed. Visualization functions will not work.")


def check_matplotlib():
    """检查matplotlib是否可用"""
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib is required for visualization. Install with: pip install matplotlib")


def plot_system_comparison(
    results: Dict,
    metrics: List[str] = None,
    output_file: str = None,
    figsize: Tuple[int, int] = (12, 8)
) -> Optional[str]:
    """
    绘制多卫星系统性能对比柱状图
    
    Args:
        results: simulate_all_systems()返回的结果字典
        metrics: 要对比的指标列表
        output_file: 输出文件路径 (可选)
        figsize: 图像尺寸
        
    Returns:
        输出文件路径 (如果指定)
    """
    check_matplotlib()
    
    if metrics is None:
        metrics = ['propagation_delay_ms', 'snr_dB', 'available_bandwidth_mbps']
    
    # 提取数据
    systems = []
    data = {m: [] for m in metrics}
    
    for system_name, result in results.items():
        if hasattr(result, 'is_visible') and result.is_visible and result.metrics:
            systems.append(system_name)
            for m in metrics:
                val = getattr(result.metrics, m, 0)
                data[m].append(val if val is not None else 0)
    
    if not systems:
        print("No visible systems to plot")
        return None
    
    # 创建图表
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    if n_metrics == 1:
        axes = [axes]
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(systems)))
    
    metric_labels = {
        'propagation_delay_ms': 'Propagation Delay (ms)',
        'snr_dB': 'SNR (dB)',
        'available_bandwidth_mbps': 'Bandwidth (Mbps)',
        'total_path_loss_dB': 'Total Path Loss (dB)',
        'doppler_shift_hz': 'Doppler Shift (Hz)',
        'packet_loss_rate': 'Packet Loss Rate',
        'atmospheric_loss_dB': 'Atmospheric Loss (dB)',
        'rain_attenuation_dB': 'Rain Attenuation (dB)'
    }
    
    for ax, metric in zip(axes, metrics):
        values = data[metric]
        x = np.arange(len(systems))
        bars = ax.bar(x, values, color=colors, edgecolor='black', linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(systems, rotation=45, ha='right', fontsize=9)
        ax.set_ylabel(metric_labels.get(metric, metric))
        ax.set_title(metric_labels.get(metric, metric))
        ax.grid(axis='y', alpha=0.3)
        
        # 添加数值标签
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{val:.1f}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)
    
    plt.suptitle('Maritime Satellite System Performance Comparison', fontsize=14, y=1.02)
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        return output_file
    else:
        plt.close()
        return None


def plot_time_series(
    time_data: Dict[str, np.ndarray],
    output_file: str = None,
    figsize: Tuple[int, int] = (14, 10)
) -> Optional[str]:
    """
    绘制信道时间序列
    
    Args:
        time_data: simulate_time_series()返回的时间序列数据
        output_file: 输出文件路径
        figsize: 图像尺寸
        
    Returns:
        输出文件路径 (如果指定)
    """
    check_matplotlib()
    
    t = time_data.get('time_s', np.array([]))
    if len(t) == 0:
        print("No time series data to plot")
        return None
    
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    
    # 总路径损耗
    if 'total_path_loss_dB' in time_data:
        ax = axes[0]
        ax.plot(t, time_data['total_path_loss_dB'], 'b-', linewidth=0.8, label='Total')
        if 'base_path_loss_dB' in time_data:
            ax.plot(t, time_data['base_path_loss_dB'], 'r--', linewidth=1, label='Base')
        ax.set_ylabel('Path Loss (dB)')
        ax.set_title('Total Path Loss vs Time')
        ax.legend(loc='upper right')
        ax.grid(alpha=0.3)
    
    # 指向损耗
    if 'pointing_loss_dB' in time_data:
        ax = axes[1]
        ax.plot(t, time_data['pointing_loss_dB'], 'g-', linewidth=0.8)
        ax.set_ylabel('Pointing Loss (dB)')
        ax.set_title('Antenna Pointing Loss')
        ax.grid(alpha=0.3)
    
    # 衰落
    if 'fading_dB' in time_data:
        ax = axes[2]
        ax.plot(t, time_data['fading_dB'], 'purple', linewidth=0.8)
        ax.set_ylabel('Fading (dB)')
        ax.set_title('Channel Fading')
        ax.set_xlabel('Time (s)')
        ax.grid(alpha=0.3)
    
    plt.suptitle('Maritime Satellite Channel Time Series', fontsize=14, y=1.01)
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        return output_file
    else:
        plt.close()
        return None


def plot_rain_attenuation_curves(
    frequencies_ghz: List[float] = None,
    rain_rates: List[float] = None,
    elevation_deg: float = 30.0,
    latitude: float = 25.0,
    output_file: str = None,
    figsize: Tuple[int, int] = (10, 6)
) -> Optional[str]:
    """
    绘制不同频率的雨衰曲线
    
    Args:
        frequencies_ghz: 频率列表 [GHz]
        rain_rates: 雨强列表 [mm/h]
        elevation_deg: 仰角 [度]
        latitude: 纬度 [度]
        output_file: 输出文件路径
        figsize: 图像尺寸
        
    Returns:
        输出文件路径 (如果指定)
    """
    check_matplotlib()
    
    from .propagation.atmospheric import calculate_rain_attenuation_p618
    
    if frequencies_ghz is None:
        frequencies_ghz = [1.5, 2.0, 4.0, 12.0, 20.0, 30.0]
    
    if rain_rates is None:
        rain_rates = np.linspace(0, 50, 100)
    
    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.rainbow(np.linspace(0, 1, len(frequencies_ghz)))
    
    for freq, color in zip(frequencies_ghz, colors):
        attenuations = []
        for R in rain_rates:
            atten = calculate_rain_attenuation_p618(R, freq, elevation_deg, 0.0, latitude)
            attenuations.append(atten)
        
        ax.plot(rain_rates, attenuations, color=color, linewidth=2, label=f'{freq} GHz')
    
    ax.set_xlabel('Rain Rate (mm/h)', fontsize=12)
    ax.set_ylabel('Rain Attenuation (dB)', fontsize=12)
    ax.set_title(f'Rain Attenuation vs Rain Rate (Elevation={elevation_deg}°, ITU-R P.618)', fontsize=13)
    ax.legend(title='Frequency', loc='upper left')
    ax.grid(alpha=0.3)
    ax.set_xlim(0, max(rain_rates))
    ax.set_ylim(0, None)
    
    # 添加注释
    ax.annotate('L/S Band\n(Maritime)', xy=(40, 0.5), fontsize=9, color='green')
    ax.annotate('Ku/Ka Band\n(Broadband)', xy=(30, 25), fontsize=9, color='red')
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        return output_file
    else:
        plt.close()
        return None


def plot_ionospheric_effects(
    frequencies_ghz: List[float] = None,
    elevation_deg: float = 45.0,
    latitude: float = 20.0,
    longitude: float = 110.0,
    output_file: str = None,
    figsize: Tuple[int, int] = (12, 5)
) -> Optional[str]:
    """
    绘制电离层效应随频率变化曲线
    
    Args:
        frequencies_ghz: 频率列表 [GHz]
        elevation_deg: 仰角 [度]
        latitude: 纬度 [度]
        longitude: 经度 [度]
        output_file: 输出文件路径
        figsize: 图像尺寸
        
    Returns:
        输出文件路径 (如果指定)
    """
    check_matplotlib()
    
    from .propagation.ionospheric import calculate_ionospheric_effects, IonosphericActivityLevel
    
    if frequencies_ghz is None:
        frequencies_ghz = np.linspace(0.5, 15.0, 100)
    
    delays = []
    faraday = []
    
    for freq_ghz in frequencies_ghz:
        freq_hz = freq_ghz * 1e9
        effects = calculate_ionospheric_effects(
            freq_hz, elevation_deg, latitude, longitude,
            hour_local=14.0, activity_level=IonosphericActivityLevel.MEDIUM
        )
        delays.append(effects.group_delay_s * 1e6)  # μs
        faraday.append(effects.faraday_rotation_deg)
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # 群时延
    ax = axes[0]
    ax.plot(frequencies_ghz, delays, 'b-', linewidth=2)
    ax.set_xlabel('Frequency (GHz)', fontsize=11)
    ax.set_ylabel('Group Delay (μs)', fontsize=11)
    ax.set_title('Ionospheric Group Delay', fontsize=12)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, max(frequencies_ghz))
    
    # 添加频段标注
    ax.axvline(x=1.5, color='orange', linestyle='--', alpha=0.7, label='L-band')
    ax.axvline(x=2.0, color='green', linestyle='--', alpha=0.7, label='S-band')
    ax.axvline(x=12.0, color='red', linestyle='--', alpha=0.7, label='Ku-band')
    ax.legend(fontsize=8)
    
    # 法拉第旋转
    ax = axes[1]
    ax.plot(frequencies_ghz, faraday, 'r-', linewidth=2)
    ax.set_xlabel('Frequency (GHz)', fontsize=11)
    ax.set_ylabel('Faraday Rotation (°)', fontsize=11)
    ax.set_title('Faraday Rotation', fontsize=12)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, max(frequencies_ghz))
    
    ax.axvline(x=1.5, color='orange', linestyle='--', alpha=0.7)
    ax.axvline(x=2.0, color='green', linestyle='--', alpha=0.7)
    ax.axvline(x=12.0, color='red', linestyle='--', alpha=0.7)
    
    plt.suptitle('Ionospheric Effects vs Frequency (ITU-R P.531)', fontsize=13, y=1.02)
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        return output_file
    else:
        plt.close()
        return None


def plot_coverage_map(
    satellite_system: str,
    sat_longitude: float = None,
    output_file: str = None,
    figsize: Tuple[int, int] = (12, 8)
) -> Optional[str]:
    """
    绘制卫星覆盖示意图 (GEO)
    
    Args:
        satellite_system: 卫星系统名称
        sat_longitude: 卫星经度 (仅GEO)
        output_file: 输出文件路径
        figsize: 图像尺寸
        
    Returns:
        输出文件路径 (如果指定)
    """
    check_matplotlib()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # 绘制简化的地图轮廓
    # 绘制经纬度网格
    for lon in range(-180, 181, 30):
        ax.axvline(x=lon, color='lightgray', linewidth=0.5, alpha=0.5)
    for lat in range(-90, 91, 30):
        ax.axhline(y=lat, color='lightgray', linewidth=0.5, alpha=0.5)
    
    # 绘制卫星位置和覆盖区域
    if sat_longitude is not None:
        # GEO卫星覆盖区域 (约±82°)
        coverage_lats = np.linspace(-82, 82, 100)
        coverage_east = np.clip(sat_longitude + 82, -180, 180)
        coverage_west = np.clip(sat_longitude - 82, -180, 180)
        
        ax.axvline(x=sat_longitude, color='red', linewidth=2, label=f'Satellite ({sat_longitude}°E)')
        ax.fill_betweenx(coverage_lats, coverage_west, coverage_east, 
                         alpha=0.2, color='blue', label='Coverage')
    
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xlabel('Longitude (°)', fontsize=11)
    ax.set_ylabel('Latitude (°)', fontsize=11)
    ax.set_title(f'{satellite_system} GEO Coverage', fontsize=13)
    ax.legend(loc='upper right')
    ax.set_aspect('equal')
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        return output_file
    else:
        plt.close()
        return None


def plot_link_budget_breakdown(
    result,
    output_file: str = None,
    figsize: Tuple[int, int] = (10, 6)
) -> Optional[str]:
    """
    绘制链路预算分解瀑布图
    
    Args:
        result: SatelliteChannelResult对象
        output_file: 输出文件路径
        figsize: 图像尺寸
        
    Returns:
        输出文件路径 (如果指定)
    """
    check_matplotlib()
    
    if not hasattr(result, 'metrics') or result.metrics is None:
        print("No metrics available")
        return None
    
    m = result.metrics
    
    # 链路预算组成部分
    labels = ['FSPL', 'Atmospheric', 'Rain', 'Total Loss']
    values = [m.fspl_dB, m.atmospheric_loss_dB - m.rain_attenuation_dB, 
              m.rain_attenuation_dB, m.total_path_loss_dB]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = ['steelblue', 'orange', 'red', 'darkblue']
    x = np.arange(len(labels))
    
    bars = ax.bar(x, values, color=colors, edgecolor='black', linewidth=0.8)
    
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel('Loss (dB)', fontsize=11)
    ax.set_title(f'Path Loss Breakdown - {result.satellite_system}', fontsize=13)
    ax.grid(axis='y', alpha=0.3)
    
    # 添加数值标签
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.annotate(f'{val:.1f} dB',
                   xy=(bar.get_x() + bar.get_width()/2, height),
                   xytext=(0, 3), textcoords="offset points",
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        return output_file
    else:
        plt.close()
        return None


def plot_fading_histogram(
    samples: np.ndarray,
    model_name: str = "Fading",
    output_file: str = None,
    figsize: Tuple[int, int] = (8, 5)
) -> Optional[str]:
    """
    绘制衰落样本直方图
    
    Args:
        samples: 衰落样本数组 [dB]
        model_name: 模型名称
        output_file: 输出文件路径
        figsize: 图像尺寸
        
    Returns:
        输出文件路径 (如果指定)
    """
    check_matplotlib()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # 绘制直方图
    n, bins, patches = ax.hist(samples, bins=50, density=True, 
                                alpha=0.7, color='steelblue', edgecolor='black')
    
    # 添加统计信息
    mean = np.mean(samples)
    std = np.std(samples)
    p1 = np.percentile(samples, 1)
    
    ax.axvline(x=mean, color='red', linestyle='--', linewidth=2, 
               label=f'Mean: {mean:.2f} dB')
    ax.axvline(x=p1, color='orange', linestyle='--', linewidth=2,
               label=f'1% percentile: {p1:.2f} dB')
    
    ax.set_xlabel('Fading (dB)', fontsize=11)
    ax.set_ylabel('Probability Density', fontsize=11)
    ax.set_title(f'{model_name} Fading Distribution (σ={std:.2f} dB)', fontsize=12)
    ax.legend(loc='upper right')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        plt.close()
        return output_file
    else:
        plt.close()
        return None


def generate_report_figures(
    results: Dict,
    time_series: Dict = None,
    output_dir: str = "figures"
) -> Dict[str, str]:
    """
    生成完整的仿真报告图表集
    
    Args:
        results: simulate_all_systems()返回的结果
        time_series: simulate_time_series()返回的时间序列 (可选)
        output_dir: 输出目录
        
    Returns:
        生成的图表文件路径字典
    """
    check_matplotlib()
    
    os.makedirs(output_dir, exist_ok=True)
    
    generated_files = {}
    
    # 1. 系统对比图
    try:
        path = os.path.join(output_dir, "system_comparison.png")
        plot_system_comparison(results, output_file=path)
        generated_files['system_comparison'] = path
    except Exception as e:
        print(f"Error generating system comparison: {e}")
    
    # 2. 时间序列图
    if time_series is not None:
        try:
            path = os.path.join(output_dir, "time_series.png")
            plot_time_series(time_series, output_file=path)
            generated_files['time_series'] = path
        except Exception as e:
            print(f"Error generating time series: {e}")
    
    # 3. 雨衰曲线
    try:
        path = os.path.join(output_dir, "rain_attenuation.png")
        plot_rain_attenuation_curves(output_file=path)
        generated_files['rain_attenuation'] = path
    except Exception as e:
        print(f"Error generating rain attenuation: {e}")
    
    # 4. 电离层效应
    try:
        path = os.path.join(output_dir, "ionospheric_effects.png")
        plot_ionospheric_effects(output_file=path)
        generated_files['ionospheric_effects'] = path
    except Exception as e:
        print(f"Error generating ionospheric effects: {e}")
    
    # 5. 每个系统的链路预算分解
    for system_name, result in results.items():
        if hasattr(result, 'is_visible') and result.is_visible:
            try:
                path = os.path.join(output_dir, f"link_budget_{system_name.lower().replace(' ', '_')}.png")
                plot_link_budget_breakdown(result, output_file=path)
                generated_files[f'link_budget_{system_name}'] = path
            except Exception as e:
                print(f"Error generating link budget for {system_name}: {e}")
    
    print(f"\nGenerated {len(generated_files)} figures in '{output_dir}/'")
    return generated_files
