#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LoRa 海上信道建模可视化脚本
=====================================
展示内容:
  1. LoRa路径损耗 vs 距离（双射线模型 + 地球曲率修正）
  2. 海面反射系数（Fresnel + Ament粗糙度修正）
  3. ADR自适应扩频因子 SF选择策略
  4. 不同SF的链路预算与覆盖范围
  5. LoRa吞吐量-距离综合图
  6. 海况对LoRa通信影响分析

运行方法:
  将此脚本放置于 maritime_sim/ 目录下，然后运行:
  $ python viz_02_lora_channel.py

依赖: numpy, matplotlib, scipy
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 11

# ── 导入仿真模块 ──────────────────────────────────────────────
try:
    from maritime_Lora.lora_maritime_sim.channel import MaritimeChannelModel
    HAVE_MODULE = True
    print("✓ LoRa 模块加载成功")
except ImportError as e:
    HAVE_MODULE = False
    print(f"⚠ 模块导入失败，使用内置计算: {e}")

# ── 内置计算 ──────────────────────────────────────────────────
C = 299792458.0
EARTH_R = 6371000.0
K = 4.0/3.0

SEA_WAVE = {0:0.0, 1:0.05, 2:0.3, 3:0.875, 4:1.875, 5:3.25}
SEA_COLORS = {0:'#2196F3', 1:'#4CAF50', 2:'#8BC34A', 3:'#FF9800', 4:'#F44336', 5:'#9C27B0'}
SEA_LABELS = {0:'海况0（平静）', 1:'海况1（涟漪）', 2:'海况2（光滑）',
              3:'海况3（轻浪）', 4:'海况4（中浪）', 5:'海况5（大浪）'}

def fspl(d, f=868e6):
    return 20*np.log10(d) + 20*np.log10(f) - 147.55

def radio_horizon(h_tx, h_rx):
    r_eff = EARTH_R * K
    return np.sqrt(2*r_eff*h_tx) + np.sqrt(2*r_eff*h_rx)

def lora_path_loss(d, h_tx=15, h_rx=10, sea=3, f=868e6):
    if HAVE_MODULE:
        try:
            ch = MaritimeChannelModel(f, h_tx, h_rx, sea)
            return ch.path_loss(d)
        except:
            pass
    wl = C/f
    wave_h = SEA_WAVE.get(sea, 0.875)
    bp = 4*h_tx*h_rx/wl  # 双射线分界
    d_los = radio_horizon(h_tx, h_rx)

    if d < bp:
        pl_base = fspl(d, f)
    else:
        psi = np.arctan((h_tx+h_rx)/d)
        epsilon = 70 - 1j*4/(2*np.pi*f*8.854e-12)
        sin_p = np.sin(psi)
        sqrt_e = np.sqrt(epsilon - np.cos(psi)**2)
        gamma_v = (epsilon*sin_p - sqrt_e)/(epsilon*sin_p + sqrt_e)
        gamma = np.abs(gamma_v)
        if wave_h > 0:
            g = 4*np.pi*wave_h*np.sin(psi)/wl
            gamma *= np.exp(-2*g**2)
        d1 = np.sqrt(d**2+(h_tx-h_rx)**2)
        d2 = np.sqrt(d**2+(h_tx+h_rx)**2)
        dphi = 2*np.pi*(d2-d1)/wl
        e = np.sqrt(1+gamma**2+2*gamma*np.cos(dphi))
        pl_base = fspl(d, f) - 20*np.log10(max(e, 0.01))

    # 粗糙度额外损耗
    psi2 = np.arctan((h_tx+h_rx)/d)
    g2 = 4*np.pi*wave_h*np.sin(psi2)/wl if wave_h > 0 else 0
    pl_rough = min(g2*1.5, 10.0) if g2 > 0.1 else 0

    # 地球曲率
    pl_curve = 20*np.log10(1+(max(d-d_los,0)/1000)*2) if d > d_los else 0

    return pl_base + pl_rough + pl_curve


# LoRa SF 参数（Semtech SX1276 datasheet）
SF_TABLE = [
    (7,  -7.5,  5468),
    (8,  -10.0, 3125),
    (9,  -12.5, 1758),
    (10, -15.0,  977),
    (11, -17.5,  537),
    (12, -20.0,  293),
]
SF_COLORS = ['#E91E63','#FF5722','#FF9800','#4CAF50','#2196F3','#9C27B0']


# ════════════════════════════════════════════════════════════════
# 图1 ── 路径损耗 vs 距离
# ════════════════════════════════════════════════════════════════
def plot_path_loss():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('LoRa海上信道路径损耗（868 MHz）', fontsize=14, fontweight='bold')

    dist = np.logspace(2, 4.8, 300)
    h_tx, h_rx = 15, 10
    d_los = radio_horizon(h_tx, h_rx)

    # 左图：不同海况
    ax = axes[0]
    for ss in [0, 2, 3, 4, 5]:
        pl = np.array([lora_path_loss(d, sea=ss) for d in dist])
        ax.semilogx(dist/1000, pl, color=SEA_COLORS[ss], lw=2, label=SEA_LABELS[ss])

    pl_fspl = np.array([fspl(d) for d in dist])
    ax.semilogx(dist/1000, pl_fspl, 'k--', lw=1.5, alpha=0.7, label='自由空间FSPL')
    ax.axvline(d_los/1000, color='red', ls=':', lw=1.5)
    ax.text(d_los/1000*1.05, 60, f'视距\n{d_los/1000:.1f}km', color='red', fontsize=9)
    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('路径损耗 (dB)')
    ax.set_title('不同海况路径损耗对比\n（天线：15m/10m）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(60, 170)

    # 右图：双射线 vs 自由空间（分界距离演示）
    ax = axes[1]
    dist_lin = np.linspace(100, 8000, 1000)
    wl = C/868e6
    bp = 4*h_tx*h_rx/wl
    pl_2ray = np.array([lora_path_loss(d, sea=3) for d in dist_lin])
    pl_free = np.array([fspl(d) for d in dist_lin])

    ax.plot(dist_lin/1000, pl_2ray, '#2196F3', lw=2, label='双射线模型（海面反射）')
    ax.plot(dist_lin/1000, pl_free, 'k--', lw=1.5, alpha=0.7, label='自由空间FSPL')
    ax.axvline(bp/1000, color='orange', ls='--', lw=1.5)
    ax.text(bp/1000+0.05, 80, f'分界距离\n{bp/1000:.1f}km', color='orange', fontsize=9)

    # 斜率标注
    ax.annotate('斜率≈-20dB/decade\n（单程衰减区）',
                xy=(0.5, 80), xytext=(0.2, 68),
                arrowprops=dict(arrowstyle='->', color='gray'),
                fontsize=9, color='gray')
    ax.annotate('斜率≈-40dB/decade\n（双射线区）',
                xy=(3.0, 120), xytext=(4.0, 100),
                arrowprops=dict(arrowstyle='->', color='gray'),
                fontsize=9, color='gray')

    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('路径损耗 (dB)')
    ax.set_title('双射线模型分析\n（868 MHz，海况3，天线高15m/10m）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fname = 'LoRa_01_路径损耗分析.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# 图2 ── Fresnel海面反射系数（物理推导）
# ════════════════════════════════════════════════════════════════
def plot_reflection_coefficient():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('LoRa海面Fresnel反射系数（Ament粗糙度修正）', fontsize=14, fontweight='bold')

    freq = 868e6
    wl = C/freq
    h_tx, h_rx = 15, 10

    # 左图：掠射角 vs 反射系数
    ax = axes[0]
    angles = np.linspace(0.1, 30, 500)  # degrees
    for wave_h, lbl, col in [(0, '海面光滑（海况0）', SEA_COLORS[0]),
                              (0.3, '轻微起伏（海况2）', SEA_COLORS[2]),
                              (0.875, '中等波浪（海况3）', SEA_COLORS[3]),
                              (3.25, '大浪（海况5）', SEA_COLORS[5])]:
        gammas = []
        for ang_deg in angles:
            psi = np.radians(ang_deg)
            epsilon = complex(70, -4/(2*np.pi*freq*8.854e-12))
            sin_p = np.sin(psi)
            sqrt_e = np.sqrt(epsilon - np.cos(psi)**2)
            gv = (epsilon*sin_p - sqrt_e)/(epsilon*sin_p + sqrt_e)
            g_mag = np.abs(gv)
            if wave_h > 0:
                g = 4*np.pi*wave_h*np.sin(psi)/wl
                g_mag *= np.exp(-2*g**2)
            gammas.append(g_mag)
        ax.plot(angles, gammas, color=col, lw=2, label=lbl)

    ax.set_xlabel('掠射角 (度)')
    ax.set_ylabel('有效反射系数 |Γ|')
    ax.set_title('海面有效反射系数 vs 掠射角\n（垂直极化，Fresnel+Ament修正）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 右图：Ament粗糙度因子随波高变化
    ax = axes[1]
    wave_heights = np.linspace(0, 5, 200)
    for ang_deg, col_r in [(1, '#E91E63'), (3, '#FF9800'), (5, '#4CAF50'), (10, '#2196F3')]:
        psi = np.radians(ang_deg)
        ament = np.exp(-2*(4*np.pi*wave_heights*np.sin(psi)/wl)**2)
        ax.plot(wave_heights, ament, color=col_r, lw=2, label=f'掠射角={ang_deg}°')

    ax.set_xlabel('有效波高 H₁/₃ (m)')
    ax.set_ylabel('Ament粗糙度因子')
    ax.set_title('Ament粗糙度修正因子\n（反映海面粗糙度对反射的削弱作用）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 海况参照
    sea_wave = [0, 0.05, 0.3, 0.875, 1.875, 3.25]
    for i, wh in enumerate(sea_wave[:6]):
        ax.axvline(wh, color=SEA_COLORS[i], ls=':', lw=1, alpha=0.5)
        ax.text(wh+0.03, 0.05, f'SS{i}', fontsize=7.5, color=SEA_COLORS[i])

    plt.tight_layout()
    fname = 'LoRa_02_海面反射系数.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# 图3 ── ADR扩频因子选择与覆盖范围
# ════════════════════════════════════════════════════════════════
def plot_sf_adr():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('LoRa自适应扩频因子（ADR）与覆盖分析', fontsize=14, fontweight='bold')

    dist = np.linspace(500, 50000, 500)
    h_tx, h_rx = 15, 10

    # SNR 计算
    def snr(d, sea=3):
        pl = lora_path_loss(d, sea=sea)
        rssi = 14+2+2-pl  # 14dBm tx, 2dBi 天线
        nf = -174 + 10*np.log10(125e3) + 6  # -117 dBm
        return rssi - nf

    # 左图：SNR随距离 + SF选择区域
    ax = axes[0]
    snrs = np.array([snr(d) for d in dist])
    ax.plot(dist/1000, snrs, '#2196F3', lw=2.5, label='SNR（海况3）')

    # SF 区域填充
    thresholds = [-7.5, -10.0, -12.5, -15.0, -17.5, -20.0, -np.inf]
    sf_labels = ['SF7', 'SF8', 'SF9', 'SF10', 'SF11', 'SF12']
    for i in range(len(sf_labels)):
        y_hi = thresholds[i]
        y_lo = thresholds[i+1]
        ax.axhspan(y_lo, y_hi, alpha=0.15, color=SF_COLORS[i], label=f'{sf_labels[i]} 区间')

    # 阈值线
    for sf, thr, _, col in zip(['SF7','SF8','SF9','SF10','SF11','SF12'],
                                thresholds[:-1], range(6), SF_COLORS):
        ax.axhline(thr, color=col, ls='--', lw=1.2, alpha=0.8)

    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('SNR (dB)')
    ax.set_title('SNR随距离变化及ADR扩频因子选择区间\n（868MHz，14dBm，海况3）')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-30, 20)

    # 右图：各SF的覆盖距离（不同海况）
    ax = axes[1]
    sea_states_plot = [0, 2, 3, 5]
    x = np.arange(6)
    width = 0.2
    offsets = np.linspace(-0.3, 0.3, len(sea_states_plot))

    for idx, ss in enumerate(sea_states_plot):
        coverages = []
        for sf, thr, _ in SF_TABLE:
            cover = 0
            for d in np.linspace(500, 60000, 2000):
                s = snr(d, sea=ss)
                if s >= thr:
                    cover = d
            coverages.append(cover/1000)  # km
        ax.bar(x+offsets[idx], coverages, width, color=SEA_COLORS[ss],
               alpha=0.85, label=SEA_LABELS[ss], edgecolor='white')

    ax.set_xlabel('扩频因子 SF')
    ax.set_ylabel('最大覆盖距离 (km)')
    ax.set_title('各SF扩频因子最大覆盖距离\n（不同海况对比）')
    ax.set_xticks(x)
    ax.set_xticklabels([f'SF{sf}' for sf, _, _ in SF_TABLE])
    ax.legend(fontsize=8.5)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    fname = 'LoRa_03_ADR扩频因子分析.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# 图4 ── 吞吐量-延迟-丢包率综合指标
# ════════════════════════════════════════════════════════════════
def plot_lora_qos():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('LoRa通信链路QoS综合指标', fontsize=14, fontweight='bold')

    dist = np.linspace(500, 50000, 400)

    def lora_metrics(d, sea=3):
        pl = lora_path_loss(d, sea=sea)
        rssi = 14+2+2-pl
        noise_floor = -117.0
        s = rssi - noise_floor
        # SF选择
        sf_sel, rb = 12, 293
        for sf, thr, r in SF_TABLE:
            if s >= thr:
                sf_sel, rb = sf, r
                break
        tp = rb*0.5/1e6 if s >= -20 else 0.0  # Mbps
        plr = 0.0 if s > -10 else (1.0 if s < -20 else 0.1)
        return s, tp*1000, plr*100, sf_sel  # SNR, kbps, %, SF

    # SNR
    ax = axes[0]
    for ss in [0, 3, 5]:
        snrs = [lora_metrics(d, ss)[0] for d in dist]
        ax.plot(dist/1000, snrs, color=SEA_COLORS[ss], lw=2, label=SEA_LABELS[ss])
    for sf, thr, _, col in zip(['SF12','SF11','SF10','SF9','SF8','SF7'],
                                [-20,-17.5,-15,-12.5,-10,-7.5], range(6),
                                SF_COLORS[::-1]):
        ax.axhline(thr, color=col, ls=':', lw=1, alpha=0.7, label=f'{sf}门限')
    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('SNR (dB)')
    ax.set_title('SNR及SF解调门限')
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(True, alpha=0.3)

    # 吞吐量
    ax = axes[1]
    for ss in [0, 3, 5]:
        tps = [lora_metrics(d, ss)[1] for d in dist]
        ax.plot(dist/1000, tps, color=SEA_COLORS[ss], lw=2, label=SEA_LABELS[ss])
    # SF阶梯标注
    ax.annotate('SF7 5.47kbps', xy=(2, 2.73), xytext=(5, 2.5),
                arrowprops=dict(arrowstyle='->', color='gray'), fontsize=8.5)
    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('有效吞吐量 (kbps)')
    ax.set_title('有效吞吐量（ADR自适应SF）\n阶梯式降低=SF升高')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 丢包率
    ax = axes[2]
    for ss in [0, 3, 5]:
        plrs = [lora_metrics(d, ss)[2] for d in dist]
        ax.plot(dist/1000, plrs, color=SEA_COLORS[ss], lw=2, label=SEA_LABELS[ss])
    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('丢包率 (%)')
    ax.set_title('丢包率随距离变化')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-5, 105)

    plt.tight_layout()
    fname = 'LoRa_04_QoS综合指标.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print('\n══════════════════════════════════════')
    print('  LoRa 海上信道可视化')
    print('══════════════════════════════════════')
    plot_path_loss()
    plot_reflection_coefficient()
    plot_sf_adr()
    plot_lora_qos()
    print('\n✓ 全部图片已保存至当前目录。')
    for f in ['LoRa_01_路径损耗分析.png',
              'LoRa_02_海面反射系数.png',
              'LoRa_03_ADR扩频因子分析.png',
              'LoRa_04_QoS综合指标.png']:
        print(f'    {f}')
