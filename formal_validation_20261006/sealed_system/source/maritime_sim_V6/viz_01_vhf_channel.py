#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VHF 海上信道建模可视化脚本
=====================================
展示内容:
  1. 路径损耗 vs 距离（多海况对比）
  2. 双射线模型干涉图样（近距离）
  3. 视距 vs 天线高度
  4. 衰落幅度分布（莱斯 K 因子随海况变化）
  5. 蒸发波导增益效果
  6. 不同传播机制的路径损耗分解

运行方法:
  将此脚本放置于 maritime_sim/ 目录下，然后运行:
  $ python viz_01_vhf_channel.py

依赖: numpy, matplotlib, scipy
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch
import warnings
warnings.filterwarnings('ignore')

# ── 中文字体配置 ──────────────────────────────────────────────
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 11

# ── 导入仿真模块 ──────────────────────────────────────────────
try:
    from maritime_VHF.vhf_maritime_sim.channel import (
        MaritimeVHFChannelModel, ITU_R_P1546_SeaModel
    )
    from maritime_VHF.vhf_maritime_sim.interfaces import SEA_STATE_PARAMS, SeaState
    HAVE_MODULE = True
    print("✓ VHF 模块加载成功")
except ImportError as e:
    HAVE_MODULE = False
    print(f"⚠ 模块导入失败，使用内置计算: {e}")

# ── 独立计算函数（模块不可用时的备用） ────────────────────────
SPEED_OF_LIGHT = 299792458.0
EARTH_RADIUS   = 6371000.0
K_FACTOR       = 4.0 / 3.0

SEA_STATE_WAVE = {0:0.0, 1:0.05, 2:0.3, 3:0.875, 4:1.875, 5:3.25}

def fspl(d, f):
    return 20*np.log10(d) + 20*np.log10(f) - 147.55

def radio_horizon(h_tx, h_rx):
    return 4120 * (np.sqrt(h_tx) + np.sqrt(h_rx))  # m

def vhf_path_loss(d, f=156.8e6, h_tx=15, h_rx=10, sea=3):
    if HAVE_MODULE:
        ch = MaritimeVHFChannelModel(f, h_tx, h_rx, sea)
        return ch.path_loss(d)
    wave_h = SEA_STATE_WAVE.get(sea, 0.875)
    wl = SPEED_OF_LIGHT / f
    d_los = radio_horizon(h_tx, h_rx)
    if d <= d_los:
        # 双射线
        psi = np.arctan((h_tx + h_rx) / max(d, 1))
        g = 4*np.pi*wave_h*np.sin(psi)/wl
        roughness = np.exp(-2*g**2) if wave_h > 0 else 1.0
        gamma = 0.9 * roughness
        d1 = np.sqrt(d**2 + (h_tx-h_rx)**2)
        d2 = np.sqrt(d**2 + (h_tx+h_rx)**2)
        dphi = 2*np.pi*(d2-d1)/wl
        e = np.sqrt(1 + gamma**2 + 2*gamma*np.cos(dphi+np.pi))
        pl = fspl(d, f) - 20*np.log10(max(e, 0.01))
    else:
        nu = (d - d_los) * np.sqrt(2 / (wl * d_los))
        Ad = 6.9 + 20*np.log10(np.sqrt((nu-0.1)**2+1)+nu-0.1) if nu > -0.78 else 0
        pl = fspl(d, f) + max(Ad, 0)
    return pl

# ── 颜色方案 ──────────────────────────────────────────────────
SEA_COLORS = {0:'#2196F3', 1:'#4CAF50', 2:'#8BC34A', 3:'#FF9800', 4:'#F44336', 5:'#9C27B0'}
SEA_LABELS = {0:'海况0（平静）', 1:'海况1（涟漪）', 2:'海况2（光滑）',
              3:'海况3（轻浪）', 4:'海况4（中浪）', 5:'海况5（大浪）'}


# ════════════════════════════════════════════════════════════════
# 图1 ── 路径损耗 vs 距离（多海况）
# ════════════════════════════════════════════════════════════════
def plot_path_loss_vs_distance():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('VHF海上信道路径损耗（156.8 MHz）', fontsize=14, fontweight='bold', y=1.01)

    dist = np.logspace(2, 5, 300)  # 100 m → 100 km

    # ── 左图：不同海况 ──
    ax = axes[0]
    for ss in [0, 2, 3, 5]:
        pl = np.array([vhf_path_loss(d, sea=ss) for d in dist])
        ax.semilogx(dist/1000, pl, color=SEA_COLORS[ss], lw=2, label=SEA_LABELS[ss])

    # FSPL 参考线
    pl_fspl = np.array([fspl(d, 156.8e6) for d in dist])
    ax.semilogx(dist/1000, pl_fspl, 'k--', lw=1.5, alpha=0.7, label='自由空间路径损耗')

    # 视距线
    d_los = radio_horizon(15, 10) / 1000
    ax.axvline(d_los, color='red', ls=':', lw=1.5, alpha=0.7)
    ax.text(d_los*1.05, 60, f'视距边界\n{d_los:.1f} km', color='red', fontsize=9)

    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('路径损耗 (dB)')
    ax.set_title('不同海况对比\n（天线高度：发射15m / 接收10m）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(50, 180)

    # ── 右图：不同天线高度 ──
    ax = axes[1]
    configs = [(5, 5, '低矮天线（5m/5m）'),
               (15, 10, '典型船舶（15m/10m）'),
               (30, 10, '高桅杆（30m/10m）'),
               (50, 15, '灯塔/岸站（50m/15m）')]
    colors2 = ['#E91E63', '#FF9800', '#2196F3', '#4CAF50']

    for (ht, hr, lbl), col in zip(configs, colors2):
        pl = np.array([vhf_path_loss(d, h_tx=ht, h_rx=hr, sea=3) for d in dist])
        d_los_i = radio_horizon(ht, hr) / 1000
        ax.semilogx(dist/1000, pl, color=col, lw=2, label=f'{lbl}')
        ax.axvline(d_los_i, color=col, ls=':', lw=1, alpha=0.5)

    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('路径损耗 (dB)')
    ax.set_title('不同天线高度配置对比\n（海况3，中浪）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(50, 190)

    plt.tight_layout()
    fname = 'VHF_01_路径损耗vs距离.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# 图2 ── 双射线干涉图样（近场）
# ════════════════════════════════════════════════════════════════
def plot_two_ray_interference():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('VHF双射线模型——海面反射干涉效应', fontsize=14, fontweight='bold')

    freq = 156.8e6
    wl = SPEED_OF_LIGHT / freq
    h_tx, h_rx = 15.0, 10.0
    dist = np.linspace(500, 8000, 1000)

    # ── 左图：反射系数随距离变化 ──
    ax = axes[0]
    for ss, wave_h in [(0, 0.0), (2, 0.3), (3, 0.875), (5, 3.25)]:
        refl = []
        for d in dist:
            psi = np.arctan((h_tx+h_rx)/d)
            gamma = 0.95  # Fresnel近似（掠射）
            if wave_h > 0:
                g = 4*np.pi*wave_h*np.sin(psi)/wl
                gamma *= np.exp(-2*g**2)
            refl.append(gamma)
        ax.plot(dist/1000, refl, color=SEA_COLORS[ss], lw=2, label=SEA_LABELS[ss])

    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('海面有效反射系数')
    ax.set_title('海面有效反射系数随距离变化\n（Fresnel + Ament粗糙度修正）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    # ── 右图：干涉引起的路径损耗起伏 ──
    ax = axes[1]
    dist_fine = np.linspace(300, 6000, 2000)
    for ss in [0, 3]:
        pl_arr = []
        fspl_arr = []
        for d in dist_fine:
            psi = np.arctan((h_tx+h_rx)/d)
            wave_h = SEA_STATE_WAVE.get(ss, 0)
            gamma = 0.95
            if wave_h > 0:
                g = 4*np.pi*wave_h*np.sin(psi)/wl
                gamma *= np.exp(-2*g**2)
            d1 = np.sqrt(d**2 + (h_tx-h_rx)**2)
            d2 = np.sqrt(d**2 + (h_tx+h_rx)**2)
            dphi = 2*np.pi*(d2-d1)/wl
            e = np.sqrt(1 + gamma**2 + 2*gamma*np.cos(dphi+np.pi))
            interference = -20*np.log10(max(e, 0.01))
            pl_arr.append(fspl(d, freq) + interference)
            fspl_arr.append(fspl(d, freq))

        lbl = f'{SEA_LABELS[ss]}（干涉）'
        ax.plot(dist_fine/1000, pl_arr, color=SEA_COLORS[ss], lw=1.5, alpha=0.9, label=lbl)

    ax.plot(dist_fine/1000, fspl_arr, 'k--', lw=1.5, alpha=0.6, label='自由空间（无干涉）')
    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('路径损耗 (dB)')
    ax.set_title('近场干涉图样\n（双射线叠加造成的信号起伏）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = 'VHF_02_双射线干涉图样.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# 图3 ── 莱斯衰落分布（不同海况）
# ════════════════════════════════════════════════════════════════
def plot_fading_distribution():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('VHF信道莱斯衰落特性', fontsize=14, fontweight='bold')

    # ── 左图：衰落幅度PDF ──
    ax = axes[0]
    np.random.seed(42)
    for ss in [0, 2, 3, 5]:
        k_db = max(2, 12 - ss*1.5)
        k_lin = 10**(k_db/10)
        sigma = 1.0/np.sqrt(2*(k_lin+1))
        nu = np.sqrt(k_lin/(k_lin+1))
        samples = []
        for _ in range(10000):
            x = np.random.normal(nu, sigma)
            y = np.random.normal(0, sigma)
            samples.append(np.sqrt(x**2+y**2))
        samples_db = 20*np.log10(np.array(samples))
        ax.hist(samples_db, bins=60, density=True, alpha=0.6,
                color=SEA_COLORS[ss], label=f'{SEA_LABELS[ss]}（K={k_db:.1f}dB）')

    ax.set_xlabel('衰落幅度 (dB)')
    ax.set_ylabel('概率密度')
    ax.set_title('不同海况下的衰落幅度分布\n（莱斯/瑞利衰落PDF）')
    ax.legend(fontsize=8.5)
    ax.grid(True, alpha=0.3)

    # ── 右图：K因子 vs 海况 ──
    ax = axes[1]
    sea_states = np.arange(0, 9)
    k_factors = np.array([max(2, 12 - ss*1.5) for ss in sea_states])
    bars = ax.bar(sea_states, k_factors,
                  color=[SEA_COLORS.get(ss, '#607D8B') for ss in sea_states],
                  alpha=0.85, edgecolor='white', linewidth=1.5)
    for bar, kv in zip(bars, k_factors):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
                f'{kv:.1f}', ha='center', va='bottom', fontsize=9)
    ax.set_xlabel('Douglas 海况等级')
    ax.set_ylabel('莱斯 K 因子 (dB)')
    ax.set_title('莱斯K因子随海况变化\n（K↑=LOS分量强，K↓≈瑞利衰落）')
    ax.grid(True, alpha=0.3, axis='y')

    sea_names = ['平静', '涟漪', '光滑', '轻浪', '中浪', '大浪', '巨浪', '狂浪', '狂涛']
    ax.set_xticks(sea_states)
    ax.set_xticklabels(sea_names, fontsize=8.5)

    plt.tight_layout()
    fname = 'VHF_03_莱斯衰落分布.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# 图4 ── 传播机制对比（双射线 vs 衍射 vs ITU-R P.1546）
# ════════════════════════════════════════════════════════════════
def plot_propagation_mechanisms():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('VHF海上传播机制对比与区域划分', fontsize=14, fontweight='bold')

    dist = np.logspace(2.5, 5.3, 400)
    freq = 156.8e6
    wl   = SPEED_OF_LIGHT / freq
    h_tx, h_rx = 15.0, 10.0
    d_los = radio_horizon(h_tx, h_rx)

    # ── 左图：各模型路径损耗 ──
    ax = axes[0]

    # FSPL
    pl_fspl = np.array([fspl(d, freq) for d in dist])
    ax.semilogx(dist/1000, pl_fspl, 'k--', lw=1.8, label='自由空间FSPL（参考）')

    # 双射线（视距内）
    pl_2ray = []
    for d in dist:
        psi = np.arctan((h_tx+h_rx)/d)
        gamma = 0.88*np.exp(-2*(4*np.pi*0.875*np.sin(psi)/wl)**2)
        d1 = np.sqrt(d**2+(h_tx-h_rx)**2)
        d2 = np.sqrt(d**2+(h_tx+h_rx)**2)
        dphi = 2*np.pi*(d2-d1)/wl
        e = np.sqrt(1+gamma**2+2*gamma*np.cos(dphi+np.pi))
        pl_2ray.append(fspl(d, freq) - 20*np.log10(max(e, 0.01)))
    ax.semilogx(dist/1000, pl_2ray, '#2196F3', lw=2, label='双射线模型（视距区）')

    # ITU-R P.1546 (冷海)
    pl_itu = []
    for d in dist:
        dk = d/1000
        if dk <= 10:
            E = 106.9 - 20*np.log10(max(dk,0.1))
        elif dk <= 100:
            E = 106.9 - 20*np.log10(10) - 35*np.log10(dk/10)
        else:
            E = 106.9 - 20*np.log10(10) - 35*np.log10(10) - 40*np.log10(dk/100)
        pl_itu.append(139.4 + 20*np.log10(freq/1e6) - E)
    ax.semilogx(dist/1000, pl_itu, '#F44336', lw=2, label='ITU-R P.1546（冷海）')

    # 蒸发波导（超视距）
    pl_duct = []
    for d in dist:
        if d <= d_los:
            pl_duct.append(np.nan)
        else:
            nu = (d-d_los)*np.sqrt(2/(wl*d_los))
            Ad = 6.9+20*np.log10(np.sqrt((nu-0.1)**2+1)+nu-0.1) if nu > -0.78 else 0
            duct_gain = 5*min((d-d_los)/1000*0.1, 15)
            pl_duct.append(fspl(d, freq) + max(Ad,0) - duct_gain)
    ax.semilogx(dist/1000, pl_duct, '#4CAF50', lw=2, ls='-.', label='衍射+蒸发波导（超视距）')

    # 视距边界
    ax.axvline(d_los/1000, color='orange', ls=':', lw=2, alpha=0.9)
    ax.text(d_los/1000*1.05, 80, f'无线电\n视距\n{d_los/1000:.1f}km', color='orange', fontsize=9)

    # 区域标注
    ax.axvspan(0.1, d_los/1000, alpha=0.04, color='blue')
    ax.axvspan(d_los/1000, 200, alpha=0.04, color='red')
    ax.text(2, 170, '视距区\n(双射线主导)', color='blue', fontsize=9, alpha=0.8)
    ax.text(d_los/1000*1.5, 170, '超视距区\n(衍射主导)', color='red', fontsize=9, alpha=0.8)

    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('路径损耗 (dB)')
    ax.set_title('不同传播机制路径损耗对比\n（频率156.8 MHz，海况3）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(60, 190)
    ax.set_xlim(0.3, 200)

    # ── 右图：视距 vs 天线高度 2D图 ──
    ax = axes[1]
    h_tx_arr = np.linspace(5, 60, 100)
    h_rx_arr = np.linspace(5, 30, 80)
    HT, HR = np.meshgrid(h_tx_arr, h_rx_arr)
    D_LOS = 4.12*(np.sqrt(HT)+np.sqrt(HR))  # km

    c = ax.contourf(HT, HR, D_LOS, levels=20, cmap='YlOrRd')
    cb = fig.colorbar(c, ax=ax)
    cb.set_label('无线电视距 (km)', fontsize=10)

    # 标注典型场景
    scenarios = [
        (15, 10, '典型船舶'),
        (30, 10, '高桅/小型船'),
        (50, 15, '岸基/灯塔'),
        (10, 5,  '小艇')
    ]
    for ht, hr, lbl in scenarios:
        d = 4.12*(np.sqrt(ht)+np.sqrt(hr))
        ax.plot(ht, hr, 'w*', ms=12)
        ax.text(ht+0.5, hr+0.5, f'{lbl}\n{d:.0f}km', color='white',
                fontsize=8.5, fontweight='bold')

    ax.set_xlabel('发射天线高度 (m)')
    ax.set_ylabel('接收天线高度 (m)')
    ax.set_title('无线电视距随天线高度的变化\n（等效地球半径系数 k=4/3）')

    plt.tight_layout()
    fname = 'VHF_04_传播机制对比.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# 图5 ── SNR / 吞吐量 / 丢包率综合链路质量
# ════════════════════════════════════════════════════════════════
def plot_link_quality():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('VHF通信链路质量指标（AIS/VDES, 156.8 MHz）', fontsize=14, fontweight='bold')

    dist = np.linspace(1000, 80000, 500)

    def link_metrics(d, sea=3):
        pl = vhf_path_loss(d, sea=sea)
        # 链路预算：25W发射，2dBi天线
        tx_dbm = 43.0
        rssi = tx_dbm + 2 + 2 - pl
        # 噪底：热噪声 + 外部噪声
        noise = 10*np.log10(10**(-124/10) + 10**(-112.5/10))
        snr = rssi - noise
        # 吞吐量（AIS GMSK 9.6kbps × TDMA 0.5）
        if snr >= 15:
            tp = 9.6*0.5/1000  # Mbps
        elif snr >= 12:
            tp = 9.6*0.5*(snr-12)/3/1000
        else:
            tp = 0.0
        # 丢包率
        if snr >= 15:    plr = 0.001
        elif snr >= 12:  plr = 0.001 + 0.1*(15-snr)/3
        elif snr > 0:    plr = 0.5
        else:            plr = 1.0
        return snr, tp, plr

    # SNR
    ax = axes[0]
    for ss in [0, 3, 5]:
        snrs = [link_metrics(d, ss)[0] for d in dist]
        ax.plot(dist/1000, snrs, color=SEA_COLORS[ss], lw=2, label=SEA_LABELS[ss])
    ax.axhline(15, color='g', ls='--', lw=1.5, label='满速解调门限(15dB)')
    ax.axhline(12, color='orange', ls='--', lw=1.5, label='最低解调门限(12dB)')
    ax.axhline(0, color='r', ls=':', lw=1, alpha=0.7)
    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('信噪比 SNR (dB)')
    ax.set_title('SNR随距离变化\n（AIS链路预算，25W发射）')
    ax.legend(fontsize=8.5)
    ax.grid(True, alpha=0.3)

    # 吞吐量
    ax = axes[1]
    for ss in [0, 3, 5]:
        tps = [link_metrics(d, ss)[1]*1000 for d in dist]  # kbps
        ax.plot(dist/1000, tps, color=SEA_COLORS[ss], lw=2, label=SEA_LABELS[ss])
    ax.axhline(4.8, color='g', ls='--', lw=1.5, alpha=0.7, label='最大吞吐量4.8kbps')
    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('有效吞吐量 (kbps)')
    ax.set_title('AIS有效吞吐量随距离变化\n（GMSK 9.6kbps × TDMA 50%）')
    ax.legend(fontsize=8.5)
    ax.grid(True, alpha=0.3)

    # 丢包率
    ax = axes[2]
    for ss in [0, 3, 5]:
        plrs = [link_metrics(d, ss)[2]*100 for d in dist]
        ax.plot(dist/1000, plrs, color=SEA_COLORS[ss], lw=2, label=SEA_LABELS[ss])
    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('丢包率 (%)')
    ax.set_title('丢包率随距离变化\n（SNR门限模型）')
    ax.legend(fontsize=8.5)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-5, 105)

    plt.tight_layout()
    fname = 'VHF_05_链路质量指标.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print('\n══════════════════════════════════════')
    print('  VHF 海上信道可视化')
    print('══════════════════════════════════════')
    plot_path_loss_vs_distance()
    plot_two_ray_interference()
    plot_fading_distribution()
    plot_propagation_mechanisms()
    plot_link_quality()
    print('\n✓ 全部图片已保存至当前目录。')
    print('  生成文件:')
    for f in ['VHF_01_路径损耗vs距离.png',
              'VHF_02_双射线干涉图样.png',
              'VHF_03_莱斯衰落分布.png',
              'VHF_04_传播机制对比.png',
              'VHF_05_链路质量指标.png']:
        print(f'    {f}')
