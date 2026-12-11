#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
卫星信道建模可视化脚本（GEO + LEO）
=====================================
展示内容:
  1. 卫星链路自由空间路径损耗（LEO vs GEO 对比）
  2. LEO卫星多普勒频移（过境轨迹模拟）
  3. Loo模型衰落分布（GEO，轻/中/重阴影）
  4. Lutz两态马尔可夫模型时序
  5. 各卫星系统仰角 vs 路径损耗
  6. 多卫星系统综合性能雷达图

运行方法:
  将此脚本放置于 maritime_sim/ 目录下，然后运行:
  $ python viz_03_satellite_channel.py

依赖: numpy, matplotlib
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 11

C = 299792458.0
R_EARTH = 6371e3  # m

# ── 卫星系统参数（与代码中保持一致） ─────────────────────────
SAT_SYSTEMS = {
    'Inmarsat\n(GEO/L波段)': {
        'orbit': 'GEO', 'alt_km': 35786, 'freq_ghz': 1.542,
        'eirp_dbw': 32, 'g_t_dbk': -7, 'bw_mhz': 34,
        'color': '#E91E63', 'latency_ms': 520, 'max_tp': 0.5,
    },
    '天通一号\n(GEO/S波段)': {
        'orbit': 'GEO', 'alt_km': 35786, 'freq_ghz': 2.185,
        'eirp_dbw': 30, 'g_t_dbk': -10, 'bw_mhz': 30,
        'color': '#FF5722', 'latency_ms': 500, 'max_tp': 0.2,
    },
    'Starlink\n(LEO/Ku波段)': {
        'orbit': 'LEO', 'alt_km': 550, 'freq_ghz': 11.7,
        'eirp_dbw': 34, 'g_t_dbk': 10, 'bw_mhz': 2000,
        'color': '#2196F3', 'latency_ms': 40, 'max_tp': 200,
    },
    'Iridium\n(LEO/L波段)': {
        'orbit': 'LEO', 'alt_km': 780, 'freq_ghz': 1.616,
        'eirp_dbw': 27, 'g_t_dbk': -12, 'bw_mhz': 10.5,
        'color': '#4CAF50', 'latency_ms': 80, 'max_tp': 0.14,
    },
}


def fspl_db(dist_km, freq_ghz):
    """自由空间路径损耗"""
    return 32.45 + 20*np.log10(freq_ghz*1000) + 20*np.log10(dist_km)

def slant_range(alt_km, elev_deg):
    """卫星斜距 (km)"""
    elev = np.radians(elev_deg)
    re = R_EARTH/1000
    return np.sqrt((re+alt_km)**2 - (re*np.cos(elev))**2) - re*np.sin(elev)


# ════════════════════════════════════════════════════════════════
# 图1 ── 自由空间路径损耗 vs 仰角（多系统）
# ════════════════════════════════════════════════════════════════
def plot_fspl_vs_elevation():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('卫星通信自由空间路径损耗分析', fontsize=14, fontweight='bold')

    elev_arr = np.linspace(5, 90, 200)

    # 左图：路径损耗 vs 仰角
    ax = axes[0]
    for name, cfg in SAT_SYSTEMS.items():
        pls = [fspl_db(slant_range(cfg['alt_km'], e), cfg['freq_ghz'])
               for e in elev_arr]
        ls = '-' if cfg['orbit']=='LEO' else '--'
        ax.plot(elev_arr, pls, color=cfg['color'], lw=2.5, ls=ls, label=name)

    ax.set_xlabel('卫星仰角 (度)')
    ax.set_ylabel('自由空间路径损耗 FSPL (dB)')
    ax.set_title('各卫星系统路径损耗随仰角变化\n（实线=LEO，虚线=GEO）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axvline(10, color='gray', ls=':', lw=1.5, alpha=0.8)
    ax.text(10.5, 170, '低仰角\n遮蔽区', fontsize=9, color='gray')

    # 右图：斜距随仰角变化
    ax = axes[1]
    for name, cfg in SAT_SYSTEMS.items():
        sranges = [slant_range(cfg['alt_km'], e) for e in elev_arr]
        ls = '-' if cfg['orbit']=='LEO' else '--'
        ax.semilogy(elev_arr, sranges, color=cfg['color'], lw=2.5, ls=ls, label=name)

    ax.set_xlabel('卫星仰角 (度)')
    ax.set_ylabel('斜距 (km，对数轴)')
    ax.set_title('卫星斜距随仰角变化\n（仰角越低，路径越长）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 标注 GEO/LEO 高度
    ax.axhline(35786, color='#E91E63', ls=':', lw=1, alpha=0.5)
    ax.text(50, 30000, 'GEO轨道高度\n35786 km', color='#E91E63', fontsize=8.5)
    ax.axhline(550, color='#2196F3', ls=':', lw=1, alpha=0.5)
    ax.text(50, 600, 'Starlink 550 km', color='#2196F3', fontsize=8.5)

    plt.tight_layout()
    fname = 'SAT_01_路径损耗分析.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# 图2 ── LEO卫星多普勒频移（过境仿真）
# ════════════════════════════════════════════════════════════════
def plot_doppler():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('LEO卫星多普勒效应仿真（过境轨迹）', fontsize=14, fontweight='bold')

    # LEO系统参数
    leo_configs = [
        ('Starlink (550km)', 550, 11.7e9, '#2196F3'),
        ('Iridium (780km)', 780, 1.616e9, '#4CAF50'),
    ]

    t = np.linspace(-600, 600, 1000)  # 秒，过境时间约20分钟

    # 左图：仰角随时间
    ax = axes[0]
    for name, alt, freq, col in leo_configs:
        r = R_EARTH + alt*1000
        v_orb = np.sqrt(3.986e14/r)  # 轨道速度 m/s
        period = 2*np.pi*r/v_orb     # 轨道周期 s

        # 简化的过境几何：卫星在天顶过境，仰角随时间变化
        # theta = 角位移
        theta = v_orb * t / r  # 弧度
        elev = np.degrees(np.arcsin(np.cos(theta)) )
        elev = np.clip(elev - (90-80), 0, 90)  # 最大仰角80°
        ax.plot(t/60, elev, color=col, lw=2.5, label=name)

    ax.set_xlabel('时间 (分钟)')
    ax.set_ylabel('卫星仰角 (度)')
    ax.set_title('LEO卫星过境仰角变化\n（以舰船正上方过境为中心）')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(10, color='red', ls=':', lw=1.5, alpha=0.7, label='低仰角遮蔽门限')

    # 右图：多普勒频移随时间
    ax = axes[1]
    for name, alt, freq, col in leo_configs:
        r = R_EARTH + alt*1000
        v_orb = np.sqrt(3.986e14/r)
        theta = v_orb * t / r
        # 径向速度 = v_orb * sin(theta)（接近时为正，远离时为负）
        v_r = v_orb * np.sin(theta)
        doppler = freq * v_r / C / 1000  # kHz
        ax.plot(t/60, doppler, color=col, lw=2.5, label=name)

    ax.axhline(0, color='gray', ls='-', lw=1, alpha=0.5)
    ax.set_xlabel('时间 (分钟)')
    ax.set_ylabel('多普勒频移 (kHz)')
    ax.set_title('多普勒频移随过境时间变化\n（过境中点时频移归零）')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 标注最大多普勒
    ax.annotate('最大正向频移\n（卫星接近）',
                xy=(-8, 45), xytext=(-5, 35),
                arrowprops=dict(arrowstyle='->', color='gray'), fontsize=9)

    plt.tight_layout()
    fname = 'SAT_02_多普勒频移仿真.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# 图3 ── Loo模型衰落（GEO卫星，阴影衰落）
# ════════════════════════════════════════════════════════════════
def plot_loo_fading():
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Loo模型海事卫星信道衰落仿真（GEO，L波段）', fontsize=14, fontweight='bold')

    np.random.seed(42)
    N = 5000
    t = np.arange(N) / 100  # 秒

    # Loo模型参数（来自代码中的LOO_MARITIME_PARAMS）
    loo_params = {
        '轻度阴影\n（开阔海域）':    (0.977, 0.115, 0.1,  '#4CAF50'),
        '中度阴影\n（上层建筑遮挡）': (0.891, 0.347, 0.158, '#FF9800'),
        '重度阴影\n（严重遮挡）':     (0.708, 0.708, 0.316, '#F44336'),
    }

    ax_ts = [axes[0,0], axes[0,1], axes[1,0]]
    ax_pdf = axes[1,1]

    all_samples = {}
    for (name, (mu, sigma, b0, col)), ax in zip(loo_params.items(), ax_ts):
        # Loo模型：直射分量 = 对数正态，散射分量 = 瑞利
        # 直射分量幅度（对数正态）
        z = np.random.lognormal(np.log(mu), sigma, N)
        # 散射分量（复高斯）
        scatter = np.sqrt(b0/2) * (np.random.randn(N) + 1j*np.random.randn(N))
        # 合成信号
        signal = z + scatter.real + 1j*scatter.imag
        amplitude_db = 20*np.log10(np.abs(signal) + 1e-10)

        ax.plot(t[:500], amplitude_db[:500], color=col, lw=0.8, alpha=0.9)
        ax.axhline(np.mean(amplitude_db), color='black', ls='--', lw=1.5,
                   label=f'均值:{np.mean(amplitude_db):.1f}dB')
        ax.axhline(np.percentile(amplitude_db, 10), color='red', ls=':', lw=1.2,
                   label=f'10%分位:{np.percentile(amplitude_db,10):.1f}dB')
        ax.set_title(f'Loo模型时序：{name}')
        ax.set_xlabel('时间 (秒，前5s)')
        ax.set_ylabel('信号幅度 (dB)')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        all_samples[name] = amplitude_db

    # PDF对比
    ax = ax_pdf
    for (name, (mu, sigma, b0, col)), samp in zip(loo_params.items(), all_samples.values()):
        ax.hist(samp, bins=80, density=True, alpha=0.6, color=col, label=name)
    ax.set_xlabel('信号幅度 (dB)')
    ax.set_ylabel('概率密度')
    ax.set_title('三种阴影条件下的幅度PDF对比\n（Loo模型，GEO卫星）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = 'SAT_03_Loo模型衰落.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# 图4 ── Lutz两态马尔可夫模型（好态/坏态切换）
# ════════════════════════════════════════════════════════════════
def plot_lutz_model():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Lutz两态马尔可夫模型——海事卫星信道（GEO，开阔海域）', fontsize=14, fontweight='bold')

    np.random.seed(123)
    N = 3000
    dt = 0.1  # 秒

    # 开阔海域参数：95%时间为好状态
    A = 0.95          # 好状态比例
    K_good_db = 15.0  # 好状态莱斯K因子
    mu_bad = -2.0     # 坏状态对数正态均值
    sigma_bad = 4.0   # 坏状态标准差

    D_good = 10.0  # 好状态平均持续 s
    D_bad = 2.0    # 坏状态平均持续 s

    # 生成马尔可夫链
    p_good_to_bad = dt / D_good
    p_bad_to_good = dt / D_bad
    states = np.zeros(N, dtype=int)  # 0=好, 1=坏
    states[0] = 0
    for i in range(1, N):
        if states[i-1] == 0:
            states[i] = 1 if np.random.rand() < p_good_to_bad else 0
        else:
            states[i] = 0 if np.random.rand() < p_bad_to_good else 1

    # 生成信号
    amplitude = np.zeros(N)
    K_good = 10**(K_good_db/10)
    sigma = 1/np.sqrt(2*(K_good+1))
    nu = np.sqrt(K_good/(K_good+1))

    for i in range(N):
        if states[i] == 0:  # 好状态 莱斯
            x = np.random.normal(nu, sigma)
            y = np.random.normal(0, sigma)
            amplitude[i] = 20*np.log10(max(np.sqrt(x**2+y**2), 1e-10))
        else:               # 坏状态 对数正态
            amplitude[i] = np.random.normal(mu_bad, sigma_bad)

    t = np.arange(N)*dt

    # 左图：时序
    ax = axes[0]
    seg_len = 1500
    ax.plot(t[:seg_len], amplitude[:seg_len], '#2196F3', lw=0.8, alpha=0.9, label='信号幅度')
    # 状态背景
    for i in range(seg_len-1):
        if states[i] == 1:
            ax.axvspan(t[i], t[i+1], alpha=0.15, color='red')

    from matplotlib.patches import Patch
    ax.legend(handles=[
        plt.Line2D([0],[0], color='#2196F3', label='信号幅度'),
        Patch(color='red', alpha=0.3, label='坏状态（阴影遮蔽）'),
    ], fontsize=9)
    ax.set_xlabel('时间 (秒，前150s)')
    ax.set_ylabel('信号幅度 (dB)')
    ax.set_title('Lutz两态模型时序\n（红色背景=坏状态，A=95%好状态占比）')
    ax.grid(True, alpha=0.3)

    # 右图：状态转移与统计
    ax = axes[1]
    # 好坏状态的分布
    good_samp = amplitude[states==0]
    bad_samp  = amplitude[states==1]
    ax.hist(good_samp, bins=60, density=True, alpha=0.7, color='#4CAF50', label=f'好状态 (莱斯 K={K_good_db}dB)')
    ax.hist(bad_samp,  bins=60, density=True, alpha=0.7, color='#F44336', label=f'坏状态 (对数正态 μ={mu_bad}dB)')

    # 统计信息
    actual_a = np.mean(states==0)
    ax.text(0.05, 0.95, f'实际好状态占比: {actual_a:.1%}\n目标: {A:.0%}',
            transform=ax.transAxes, va='top', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    ax.set_xlabel('信号幅度 (dB)')
    ax.set_ylabel('概率密度')
    ax.set_title('好态与坏态的幅度分布\n（两态马尔可夫模型统计验证）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = 'SAT_04_Lutz两态模型.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# 图5 ── 多卫星系统综合性能对比
# ════════════════════════════════════════════════════════════════
def plot_system_comparison():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('多卫星系统综合性能对比', fontsize=14, fontweight='bold')

    names = list(SAT_SYSTEMS.keys())
    colors = [SAT_SYSTEMS[n]['color'] for n in names]

    # 左图：链路预算（接收SNR at 10°仰角）
    ax = axes[0]
    snrs = []
    for name, cfg in SAT_SYSTEMS.items():
        d_km = slant_range(cfg['alt_km'], 10)
        pl = fspl_db(d_km, cfg['freq_ghz'])
        # C/N0 = EIRP + G/T - PL - k(dB)
        k_db = -228.6  # dBW/Hz/K
        c_n0 = cfg['eirp_dbw'] + cfg['g_t_dbk'] - pl - k_db
        snr = c_n0 - 10*np.log10(cfg['bw_mhz']*1e6)
        snrs.append(snr)

    bars = ax.bar(range(len(names)), snrs, color=colors, alpha=0.85, edgecolor='white', lw=1.5)
    for i, (bar, s) in enumerate(zip(bars, snrs)):
        ax.text(bar.get_x()+bar.get_width()/2, max(s, min(snrs))+0.5,
                f'{s:.1f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.axhline(0, color='red', ls='--', lw=1.5, alpha=0.7, label='SNR=0dB')
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace('\n','\n') for n in names], fontsize=9.5)
    ax.set_ylabel('接收SNR (dB)')
    ax.set_title('各卫星系统接收SNR（仰角10°）\n（C/N₀ - 带宽）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    # 右图：延迟 vs 吞吐量柱状图（避免scatter在某些matplotlib版本崩溃）
    ax = axes[1]
    lat_vals = [cfg['latency_ms'] for cfg in SAT_SYSTEMS.values()]
    tp_vals  = [cfg['max_tp'] for cfg in SAT_SYSTEMS.values()]
    cols     = [cfg['color'] for cfg in SAT_SYSTEMS.values()]
    nms      = list(SAT_SYSTEMS.keys())
    x_idx    = np.arange(len(nms))
    ax2b     = ax.twinx()
    bars1 = ax.bar(x_idx-0.2, lat_vals, 0.35, color=cols, alpha=0.7, label='延迟(ms)')
    bars2 = ax2b.bar(x_idx+0.2, tp_vals, 0.35, color=cols, alpha=0.4, hatch='//', label='吞吐量(Mbps)')
    ax.set_ylabel('单向延迟 (ms)', color='#333')
    ax2b.set_ylabel('最大吞吐量 (Mbps)', color='#555')
    ax.set_xticks(x_idx)
    ax.set_xticklabels([n.replace(chr(10), chr(10)) for n in nms], fontsize=9)
    for bar, v in zip(bars1, lat_vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5, f'{v:.0f}ms', ha='center', fontsize=8)
    for bar, v in zip(bars2, tp_vals):
        ax2b.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, f'{v:.0f}Mbps', ha='center', fontsize=8)

    ax.set_xlabel('单向延迟 (ms)')
    ax.set_ylabel('最大吞吐量 (Mbps)')
    ax.set_title('延迟-吞吐量权衡\n理想系统：左上角（低延迟+高带宽）')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 600)
    ax.set_ylim(-10, 220)
    ax.axvline(100, color='orange', ls=':', lw=1.5, alpha=0.7, label='100ms延迟门限')
    ax.legend(fontsize=9)
    ax.text(25, 180, 'LEO高带宽区', fontsize=10, color='#2196F3', alpha=0.7)
    ax.text(350, 20, 'GEO保底区', fontsize=10, color='#E91E63', alpha=0.7)

    plt.tight_layout()
    fname = 'SAT_05_多系统性能对比.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print('\n══════════════════════════════════════')
    print('  卫星信道可视化')
    print('══════════════════════════════════════')
    plot_fspl_vs_elevation()
    plot_doppler()
    plot_loo_fading()
    plot_lutz_model()
    plot_system_comparison()
    print('\n✓ 全部图片已保存至当前目录。')
    for f in ['SAT_01_路径损耗分析.png',
              'SAT_02_多普勒频移仿真.png',
              'SAT_03_Loo模型衰落.png',
              'SAT_04_Lutz两态模型.png',
              'SAT_05_多系统性能对比.png']:
        print(f'    {f}')
