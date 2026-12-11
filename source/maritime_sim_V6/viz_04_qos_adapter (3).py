#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QoS适配器层可视化脚本
=====================================
展示内容:
  1. 各信道类型QoS指标雷达图（综合对比）
  2. 香农容量模型（自适应调制系统）
  3. 观测噪声影响分析
  4. SNR上限钳位机制（SNR Cap 效果）
  5. 各信道吞吐量-延迟-丢包率综合对比（距离维度）
  6. 多模通信选择策略可视化（热力图）

运行方法:
  将此脚本放置于 maritime_sim/ 目录下，然后运行:
  $ python viz_04_qos_adapter.py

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
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 11

# ── QoS适配器中的物理参数（与代码保持一致） ─────────────────
PHY_PARAMS = {
    'LTE':  {'bw_mhz': 20.0,  'base_lat_ms': 30.0,  'eff': 0.8, 'se_cap': 7.5,  'snr_cap': 30.0, 'max_tp': 120.0},
    'LEO':  {'bw_mhz': 50.0,  'base_lat_ms': 30.0,  'eff': 0.6, 'se_cap': 7.5,  'snr_cap': 25.0, 'max_tp': 200.0},
    'GEO':  {'bw_mhz': 1.0,   'base_lat_ms': 500.0, 'eff': 0.4, 'se_cap': 4.0,  'snr_cap': 15.0, 'max_tp': 0.5},
    'LoRa': {'bw_mhz': 0.125, 'base_lat_ms': 200.0, 'eff': 0.1, 'se_cap': 1.0,  'snr_cap': None, 'max_tp': 0.005},
    'VHF':  {'bw_mhz': 0.025, 'base_lat_ms': 100.0, 'eff': 0.1, 'se_cap': 2.0,  'snr_cap': None, 'max_tp': 0.005},
}

CHANNEL_COLORS = {
    'LTE':  '#2196F3',
    'LEO':  '#4CAF50',
    'GEO':  '#FF9800',
    'LoRa': '#9C27B0',
    'VHF':  '#F44336',
}


def shannon_capacity(snr_db, bw_mhz, eff, se_cap=7.5):
    if snr_db < -15:
        return 0.0
    snr_lin = 10**(snr_db/10)
    se = min(np.log2(1+snr_lin), se_cap)
    return bw_mhz * se * eff


# ════════════════════════════════════════════════════════════════
# 图1 ── 香农容量模型：SNR Cap机制可视化
# ════════════════════════════════════════════════════════════════
def plot_shannon_snr_cap():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('QoS适配器：香农容量模型与SNR钳位机制', fontsize=14, fontweight='bold')

    snr_arr = np.linspace(-15, 40, 300)

    # 左图：吞吐量 vs SNR（含钳位效果）
    ax = axes[0]
    for ch in ['LTE', 'LEO', 'GEO']:
        p = PHY_PARAMS[ch]
        # 未钳位（理论香农）
        tps_raw = [shannon_capacity(s, p['bw_mhz'], p['eff'], p['se_cap']) for s in snr_arr]
        # 钳位后
        tps_cap = [shannon_capacity(min(s, p['snr_cap']), p['bw_mhz'], p['eff'], p['se_cap'])
                   for s in snr_arr]
        ax.plot(snr_arr, tps_raw, '--', color=CHANNEL_COLORS[ch], lw=1.5, alpha=0.5)
        ax.plot(snr_arr, tps_cap, '-', color=CHANNEL_COLORS[ch], lw=2.5,
                label=f"{ch}（BW={p['bw_mhz']}MHz，eff={p['eff']}）")
        ax.axvline(p['snr_cap'], color=CHANNEL_COLORS[ch], ls=':', lw=1.2, alpha=0.7)

    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('有效吞吐量 (Mbps)')
    ax.set_title('香农容量 + SNR钳位\n（实线=钳位后，虚线=理论值，竖线=钳位点）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    ax.set_ylim(0.01, 500)
    ax.text(32, 300, 'SNR钳位：\n防止过估\n吞吐量', fontsize=9, color='gray',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

    # 右图：频谱效率 vs SNR
    ax = axes[1]
    for ch in ['LTE', 'LEO', 'GEO']:
        p = PHY_PARAMS[ch]
        ses = [min(np.log2(1+10**(min(s, p['snr_cap'])/10)), p['se_cap'])
               if s > -15 else 0 for s in snr_arr]
        ax.plot(snr_arr, ses, color=CHANNEL_COLORS[ch], lw=2.5,
                label=f"{ch}（SE上限={p['se_cap']} bps/Hz）")
        # 理论香农限
    se_theory = [np.log2(1+10**(s/10)) if s > -15 else 0 for s in snr_arr]
    ax.plot(snr_arr, se_theory, 'k--', lw=1.5, alpha=0.5, label='香农理论极限')
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('频谱效率 (bps/Hz)')
    ax.set_title('频谱效率（含MCS上限约束）\n对比香农理论极限')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 12)

    plt.tight_layout()
    fname = 'QoS_01_香农容量模型.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# 图2 ── 观测噪声模型可视化
# ════════════════════════════════════════════════════════════════
def plot_observation_noise():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('QoS适配器：观测噪声注入机制', fontsize=14, fontweight='bold')

    np.random.seed(42)
    N = 500
    t = np.arange(N)

    # 模拟真实SNR（随距离变化）
    snr_true = 20 - t * 0.04 + 3*np.sin(t*0.05)  # 随时间缓慢变化

    # 各信道类型的噪声标准差（来自代码中的NOISE_FLOOR_STD）
    noise_stds = {'LTE': 1.5, 'LEO': 0.8, 'GEO': 0.5, 'LoRa': 2.0, 'VHF': 2.5}

    # 左图：加噪后的SNR时序
    ax = axes[0]
    ax.plot(t, snr_true, 'k-', lw=2.5, label='真实SNR（仿真器输出）', zorder=5)
    for ch, std in list(noise_stds.items())[:3]:
        snr_noisy = snr_true + np.random.normal(0, std, N)
        ax.plot(t, snr_noisy, color=CHANNEL_COLORS[ch], lw=0.9, alpha=0.7,
                label=f'{ch}（噪声σ={std}dB）')

    ax.set_xlabel('仿真时间步')
    ax.set_ylabel('SNR (dB)')
    ax.set_title('观测噪声对SNR测量的影响\n（模拟真实测量抖动）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 右图：噪声分布与各信道对比
    ax = axes[1]
    x = np.linspace(-8, 8, 300)
    for ch, std in noise_stds.items():
        pdf = np.exp(-x**2/(2*std**2)) / (std*np.sqrt(2*np.pi))
        ax.plot(x, pdf, color=CHANNEL_COLORS[ch], lw=2.5,
                label=f'{ch}（σ={std}dB）')
        ax.fill_between(x, 0, pdf, color=CHANNEL_COLORS[ch], alpha=0.1)

    ax.set_xlabel('噪声扰动量 (dB)')
    ax.set_ylabel('概率密度')
    ax.set_title('各信道类型的噪声标准差分布\n（反映不同信道的测量不确定性）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 物理依据说明
    ax.text(0.02, 0.98,
            '物理依据（ITU-R P.372）:\n'
            '• VHF：船舶电气干扰+共信道干扰\n'
            '• LoRa：ISM频段强干扰\n'
            '• LTE：蜂窝网络干扰\n'
            '• LEO：大气闪烁\n'
            '• GEO：最稳定，干扰最小',
            transform=ax.transAxes, va='top', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    fname = 'QoS_02_观测噪声模型.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# 图3 ── 五信道综合QoS指标对比（距离维度）
# ════════════════════════════════════════════════════════════════
def plot_multimodal_qos():
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('多模通信系统QoS综合指标（全距离范围）', fontsize=14, fontweight='bold')

    # ── 调用真实仿真模块 ──────────────────────────────────────────
    # 优先使用你的物理仿真程序，失败时才回退到备用计算
    try:
        from maritime_VHF.vhf_maritime_sim.channel import simulate as sim_vhf
        HAS_VHF = True
    except ImportError:
        HAS_VHF = False

    try:
        from maritime_Lora.lora_maritime_sim.channel import simulate as sim_lora
        HAS_LORA = True
    except ImportError:
        HAS_LORA = False

    try:
        from maritime_4G5G.src.maritime_channel import simulate as sim_4g
        HAS_4G = True
    except ImportError:
        HAS_4G = False

    try:
        from maritime_satellite_channel.channel_simulator import simulate as sim_sat
        HAS_SAT = True
    except ImportError:
        HAS_SAT = False

    def get_metrics(ch, dist_km, sea=3):
        """
        调用真实仿真模块获取SNR/吞吐量/延迟/丢包率。
        env字段与各channel.py中simulate()的期望输入保持一致。
        """
        env = {
            'distance_to_shore_m': dist_km * 1000,
            'distance_to_bs_m':    dist_km * 1000,
            'sea_douglas': sea,
        }

        if ch == 'VHF':
            if HAS_VHF:
                r = sim_vhf(env)
            else:
                # 备用：直接用VHF路径损耗公式（与channel.py一致）
                d = dist_km * 1000
                # 视距
                d_los = 4120 * (np.sqrt(15) + np.sqrt(10))
                wl = 299792458.0 / 156.8e6
                if d <= d_los:
                    pl = 20*np.log10(max(d,1)) + 20*np.log10(156.8e6) - 147.55
                else:
                    nu = (d - d_los) * np.sqrt(2 / (wl * d_los))
                    Ad = 6.9 + 20*np.log10(np.sqrt((nu-0.1)**2+1)+nu-0.1) if nu > -0.78 else 0
                    pl = 20*np.log10(d) + 20*np.log10(156.8e6) - 147.55 + max(Ad, 0)
                rssi = 43.0 + 2 + 2 - pl
                noise = 10*np.log10(10**(-124/10) + 10**(-112.5/10))
                snr = rssi - noise
                tp = (9.6*0.5/1000) if snr >= 15 else (9.6*0.5*(snr-12)/3/1000 if snr >= 12 else 0.0)
                plr = 0.001 if snr >= 15 else (0.001+0.1*(15-snr)/3 if snr >= 12 else 0.5)
                r = {'snr_db': snr, 'throughput_mbps': tp, 'latency_ms': 100.0,
                     'packet_loss_rate': plr, 'availability': snr > 12}

        elif ch == 'LoRa':
            if HAS_LORA:
                r = sim_lora(env)
            else:
                d = dist_km * 1000
                wl = 299792458.0 / 868e6
                bp = 4*15*10/wl
                if d < bp:
                    pl = 20*np.log10(max(d,1)) + 20*np.log10(868e6) - 147.55
                else:
                    psi = np.arctan(25/d)
                    g = 4*np.pi*0.875*np.sin(psi)/wl
                    gamma = 0.9*np.exp(-2*g**2)
                    d1 = np.sqrt(d**2+25)
                    d2 = np.sqrt(d**2+625)
                    dphi = 2*np.pi*(d2-d1)/wl
                    e = np.sqrt(1+gamma**2+2*gamma*np.cos(dphi))
                    pl = 20*np.log10(d) + 20*np.log10(868e6) - 147.55 - 20*np.log10(max(e,0.01))
                    # 地球曲率
                    d_los = np.sqrt(2*6371e3*4/3*15) + np.sqrt(2*6371e3*4/3*10)
                    if d > d_los:
                        pl += 20*np.log10(1+(d-d_los)/1000*2)
                rssi = 14+2+2-pl
                snr = rssi - (-117.0)
                SF_TABLE = [(-7.5,5468),(-10,3125),(-12.5,1758),(-15,977),(-17.5,537),(-20,293)]
                tp = 0.0
                for thr, rb in SF_TABLE:
                    if snr >= thr:
                        tp = rb*0.5/1e6; break
                plr = 0.0 if snr > -10 else (1.0 if snr < -20 else 0.1)
                r = {'snr_db': snr, 'throughput_mbps': tp, 'latency_ms': 200.0,
                     'packet_loss_rate': plr, 'availability': snr > -20}

        elif ch == 'LTE':
            if HAS_4G:
                r = sim_4g(env)
            else:
                d = dist_km * 1000
                # REL路径损耗（3GPP TR38.901简化）
                pl = 32.44 + 35*np.log10(max(d,1)) + 20*np.log10(2600)
                rssi = 43 + 15 - pl
                snr = rssi - (-95)
                snr = min(snr, 30.0)
                tp = min(shannon_capacity(snr, 20.0, 0.8, 7.5), 120.0) if snr > -10 else 0.0
                plr = 0.001 if snr > 15 else (0.05 if snr > 0 else 0.5)
                r = {'snr_db': snr, 'throughput_mbps': tp, 'latency_ms': 30.0,
                     'packet_loss_rate': plr, 'availability': snr > 0}

        elif ch == 'LEO':
            if HAS_SAT:
                try:
                    raw = sim_sat(env)
                    # satellite simulate() 返回 {'LEO': {...}, 'GEO': {...}}
                    sub = raw.get('LEO', {})
                    r = {
                        'snr_db':           float(sub.get('snr_db', -30)),
                        'throughput_mbps':  float(sub.get('throughput_mbps', 0)),
                        'latency_ms':       float(sub.get('latency_ms', 30)),
                        'packet_loss_rate': float(sub.get('packet_loss_rate', 1)),
                        'availability':     str(sub.get('availability','False')) == 'True',
                    }
                except Exception:
                    r = None
            else:
                r = None
            if r is None:
                import math
                alt = 550; re = 6371
                elev = math.radians(40)
                sr = math.sqrt((re+alt)**2-(re*math.cos(elev))**2)-re*math.sin(elev)
                pl = 32.45 + 20*math.log10(11700) + 20*math.log10(sr)
                snr = 34 + 10 - pl - (-228.6) - 10*math.log10(50e6)
                snr = min(snr, 25.0)
                tp = min(shannon_capacity(snr, 50.0, 0.6, 7.5), 200.0) if snr > -10 else 0.0
                plr = 0.001 if snr > 10 else 0.05
                r = {'snr_db': snr, 'throughput_mbps': tp, 'latency_ms': 30.0,
                     'packet_loss_rate': plr, 'availability': snr > -5}

        elif ch == 'GEO':
            if HAS_SAT:
                try:
                    raw = sim_sat(env)
                    # satellite simulate() 返回 {'LEO': {...}, 'GEO': {...}}
                    sub = raw.get('GEO', {})
                    r = {
                        'snr_db':           float(sub.get('snr_db', -30)),
                        'throughput_mbps':  float(sub.get('throughput_mbps', 0)),
                        'latency_ms':       float(sub.get('latency_ms', 500)),
                        'packet_loss_rate': float(sub.get('packet_loss_rate', 1)),
                        'availability':     str(sub.get('availability','False')) == 'True',
                    }
                except Exception:
                    r = None
            else:
                r = None
            if r is None:
                import math
                alt = 35786; re = 6371
                elev = math.radians(40)
                sr = math.sqrt((re+alt)**2-(re*math.cos(elev))**2)-re*math.sin(elev)
                pl = 32.45 + 20*math.log10(1542) + 20*math.log10(sr)
                snr = 32 + (-7) - pl - (-228.6) - 10*math.log10(34e6)
                snr = min(snr, 15.0)
                tp = min(shannon_capacity(snr, 1.0, 0.4, 4.0), 0.5) if snr > -10 else 0.0
                plr = 0.001 if snr > 5 else 0.05
                r = {'snr_db': snr, 'throughput_mbps': tp, 'latency_ms': 500.0,
                     'packet_loss_rate': plr, 'availability': snr > -5}

        return r

    dist_arr = np.linspace(1, 200, 300)  # km

    # 预计算所有信道数据（距离维度，海况3）
    # 固定随机种子：确保每次生成的图片一致（消除观测噪声的随机抖动）
    np.random.seed(42)
    print("    正在调用仿真模块计算各信道指标...")
    all_data = {}
    for ch in PHY_PARAMS:
        rows = [get_metrics(ch, d, sea=3) for d in dist_arr]
        # 对SNR/吞吐量做滑动平均，消除观测噪声抖动，保留物理趋势
        window = 10
        def smooth(arr, w=window):
            return np.convolve(arr, np.ones(w)/w, mode='same')
        snr_raw  = np.array([r['snr_db'] for r in rows])
        tp_raw   = np.array([r['throughput_mbps']*1000 for r in rows])
        lat_raw  = np.array([r['latency_ms'] for r in rows])
        plr_raw  = np.array([r['packet_loss_rate']*100 for r in rows])
        avail_raw= np.array([float(r['availability'])*100 for r in rows])
        all_data[ch] = {
            'snr':   smooth(snr_raw),
            'tp':    smooth(tp_raw),
            'lat':   smooth(lat_raw),
            'plr':   smooth(plr_raw),
            'avail': avail_raw,   # 可用性不平滑，后续单独处理
        }

    # ── 吞吐量 ──
    ax = axes[0, 0]
    for ch in PHY_PARAMS:
        tp = np.maximum(all_data[ch]['tp'], 1e-4)
        ax.semilogy(dist_arr, tp, color=CHANNEL_COLORS[ch], lw=2.5, label=ch)
    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('吞吐量 (kbps，对数轴)')
    ax.set_title('有效吞吐量随距离变化')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ── 延迟 ──
    ax = axes[0, 1]
    for ch in PHY_PARAMS:
        ax.semilogy(dist_arr, all_data[ch]['lat'], color=CHANNEL_COLORS[ch], lw=2.5, label=ch)
    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('延迟 (ms，对数轴)')
    ax.set_title('通信延迟随距离变化')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # ── 丢包率 ──
    ax = axes[0, 2]
    for ch in PHY_PARAMS:
        ax.plot(dist_arr, all_data[ch]['plr'], color=CHANNEL_COLORS[ch], lw=2.5, label=ch)
    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('丢包率 (%)')
    ax.set_title('丢包率随距离变化')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-5, 105)

    # ── SNR ──
    ax = axes[1, 0]
    for ch in PHY_PARAMS:
        ax.plot(dist_arr, all_data[ch]['snr'], color=CHANNEL_COLORS[ch], lw=2.5, label=ch)
        cap = PHY_PARAMS[ch]['snr_cap']
        if cap is not None:
            ax.axhline(cap, color=CHANNEL_COLORS[ch], ls=':', lw=1, alpha=0.5)
    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('SNR (dB)')
    ax.set_title('接收SNR随距离变化\n（虚线=钳位上限）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-30, 40)

    # ── 可用性 ──
    ax = axes[1, 1]
    for ch in PHY_PARAMS:
        avail = all_data[ch]['avail']
        # 平滑（窗口15）
        window = 15
        avail_smooth = np.convolve(avail, np.ones(window)/window, mode='same')
        ax.plot(dist_arr, avail_smooth, color=CHANNEL_COLORS[ch], lw=2.5, label=ch)
    ax.set_xlabel('距离 (km)')
    ax.set_ylabel('链路可用性 (%)')
    ax.set_title('链路可用性随距离变化\n（SNR > 解调门限时可用）')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-5, 110)

    # ── 雷达图（20km处） ──
    ax = axes[1, 2]
    ax.remove()
    ax = fig.add_subplot(2, 3, 6, projection='polar')

    categories = ['吞吐量', '低延迟', '低丢包', '覆盖范围', '链路稳定性']
    N_cat = len(categories)
    angles = np.linspace(0, 2*np.pi, N_cat, endpoint=False).tolist()
    angles += angles[:1]

    idx_20km = np.argmin(np.abs(dist_arr - 20))
    for ch in PHY_PARAMS:
        d = all_data[ch]
        snr_v = d['snr'][idx_20km]
        tp_v  = d['tp'][idx_20km]   # kbps
        plr_v = d['plr'][idx_20km] / 100
        # 覆盖范围：该信道可用距离 / 200km
        avail_smooth2 = np.convolve(d['avail'], np.ones(15)/15, mode='same')
        cover_km = dist_arr[avail_smooth2 > 50]
        cover_score = (cover_km[-1] / 200.0) if len(cover_km) > 0 else 0.0

        scores = [
            min(np.log10(max(tp_v, 0.001)) / 6, 1.0),   # 吞吐量（对数归一）
            max(1 - d['lat'][idx_20km] / 600, 0),         # 低延迟
            1 - min(plr_v, 1),                            # 低丢包
            min(cover_score, 1.0),                        # 覆盖范围
            max(min((snr_v + 20) / 50, 1.0), 0),          # 链路稳定性
        ]
        scores += scores[:1]
        ax.plot(angles, scores, color=CHANNEL_COLORS[ch], lw=2, label=ch)
        ax.fill(angles, scores, color=CHANNEL_COLORS[ch], alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title('各信道综合能力\n雷达图（20km处）', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=8.5)

    plt.tight_layout()
    fname = 'QoS_03_多模通信综合对比.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)
# ════════════════════════════════════════════════════════════════
# 图4 ── 多模通信最优信道选择热力图
# ════════════════════════════════════════════════════════════════
def plot_channel_selection():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('多模通信最优信道选择策略', fontsize=14, fontweight='bold')

    dist_arr = np.linspace(1, 200, 200)
    sea_arr  = np.arange(0, 7)

    def best_channel_by_throughput(dist_km, sea):
        """按吞吐量选最优信道"""
        scores = {}
        for ch in ['LTE', 'LEO', 'GEO', 'LoRa', 'VHF']:
            snr = channel_snr_ss(ch, dist_km, sea)
            tp  = PHY_PARAMS[ch]
            if ch == 'LoRa':
                if snr >= -7.5:   t = 5.468*0.5/1000
                elif snr >= -20:  t = 0.5*0.5/1000
                else:             t = 0.0
            elif ch == 'VHF':
                t = 9.6*0.5/1000 if snr >= 12 else 0.0
            else:
                snr_e = min(snr, PHY_PARAMS[ch]['snr_cap'])
                t = min(shannon_capacity(snr_e, tp['bw_mhz'], tp['eff'], tp['se_cap']), tp['max_tp'])
            scores[ch] = t
        best = max(scores, key=scores.get)
        mapping = {'LTE':0, 'LEO':1, 'GEO':2, 'LoRa':3, 'VHF':4}
        return mapping[best] if scores[best] > 0 else -1

    def channel_snr_ss(ch, dist_km, sea):
        """带海况的SNR估算"""
        snr_base = channel_snr_simple(ch, dist_km)
        sea_penalty = sea * 0.3 if ch in ('LoRa', 'VHF') else sea * 0.1
        return snr_base - sea_penalty

    def channel_snr_simple(ch, dist_km):
        if ch == 'LTE':   return 25 - 20*np.log10(max(dist_km, 1)/1)
        elif ch == 'LEO': return min(18, 18 - dist_km/300)
        elif ch == 'GEO': return min(10, 10 - dist_km/1000)
        elif ch == 'LoRa':
            d = dist_km*1000
            pl = 20*np.log10(d) + 20*np.log10(868e6) - 147.55 + (10 if d > 1000 else 0)
            return 14+2+2-pl-(-117)
        else:
            d = dist_km*1000
            pl = 20*np.log10(d) + 20*np.log10(156.8e6) - 147.55
            return 43+2+2-pl-(-112.2)

    # 左图：距离 vs 海况 选择热力图
    ax = axes[0]
    grid = np.zeros((len(sea_arr), len(dist_arr)))
    for i, ss in enumerate(sea_arr):
        for j, d in enumerate(dist_arr):
            grid[i, j] = best_channel_by_throughput(d, ss)

    cmap = matplotlib.colors.ListedColormap([
        CHANNEL_COLORS['LTE'], CHANNEL_COLORS['LEO'], CHANNEL_COLORS['GEO'],
        CHANNEL_COLORS['LoRa'], CHANNEL_COLORS['VHF'], '#CCCCCC'])
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    norm = matplotlib.colors.BoundaryNorm(bounds, cmap.N)

    im = ax.pcolormesh(dist_arr, sea_arr, grid, cmap=cmap, norm=norm, shading='auto')
    cbar = plt.colorbar(im, ax=ax, ticks=[0,1,2,3,4,5])
    cbar.set_ticklabels(['LTE', 'LEO(Starlink)', 'GEO', 'LoRa', 'VHF', '无覆盖'])

    ax.set_xlabel('通信距离 (km)')
    ax.set_ylabel('海况等级 (Douglas)')
    ax.set_title('最优吞吐量信道选择热力图\n（颜色=最高吞吐量信道）')
    ax.set_yticks(sea_arr)
    ax.set_yticklabels(['SS0平静', 'SS1涟漪', 'SS2光滑', 'SS3轻浪', 'SS4中浪', 'SS5大浪', 'SS6巨浪'])

    # 右图：系统架构示意——QoS适配器流程图
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    ax.set_title('QoS适配器数据流图', fontsize=12)

    # 绘制流程框
    boxes = [
        (5, 9.0, '海上环境输入\n（距离/海况/天气）', '#E3F2FD', 1.5),
        (5, 7.2, '物理层仿真器\n4G/LEO/GEO/LoRa/VHF', '#E8F5E9', 2.0),
        (5, 5.2, 'QoS适配器\n（SNR Cap + Shannon容量）', '#FFF3E0', 2.0),
        (5, 3.2, '观测噪声注入\n（模拟传感器误差）', '#FCE4EC', 1.5),
        (5, 1.4, '标准化QoS输出\n吞吐量/延迟/丢包率/SNR/可用性', '#F3E5F5', 2.0),
    ]
    for x, y, txt, color, h in boxes:
        fancy = FancyBboxPatch((x-2.5, y-h/2), 5, h,
                               boxstyle='round,pad=0.1', linewidth=1.5,
                               edgecolor='gray', facecolor=color)
        ax.add_patch(fancy)
        ax.text(x, y, txt, ha='center', va='center', fontsize=9.5, fontweight='bold')

    # 箭头
    arrow_props = dict(arrowstyle='->', color='gray', lw=1.5)
    for i in range(len(boxes)-1):
        y1 = boxes[i][1] - boxes[i][4]/2
        y2 = boxes[i+1][1] + boxes[i+1][4]/2
        ax.annotate('', xy=(5, y2+0.05), xytext=(5, y1-0.05),
                    arrowprops=arrow_props)

    # 侧边信道标注
    channels = [('4G LTE', '#2196F3'), ('LEO卫星', '#4CAF50'),
                ('GEO卫星', '#FF9800'), ('LoRa', '#9C27B0'), ('VHF', '#F44336')]
    for i, (name, col) in enumerate(channels):
        y = 7.5 - i*0.6
        ax.plot([2.5, 3.0], [y, y], color=col, lw=2)
        ax.text(2.3, y, name, ha='right', va='center', fontsize=8.5, color=col)

    plt.tight_layout()
    fname = 'QoS_04_信道选择策略.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    print(f'  已保存: {fname}')
    plt.close(fig)


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    print('\n══════════════════════════════════════')
    print('  QoS适配器层可视化')
    print('══════════════════════════════════════')
    plot_shannon_snr_cap()
    plot_observation_noise()
    plot_multimodal_qos()
    plot_channel_selection()
    print('\n✓ 全部图片已保存至当前目录。')
    for f in ['QoS_01_香农容量模型.png',
              'QoS_02_观测噪声模型.png',
              'QoS_03_多模通信综合对比.png',
              'QoS_04_信道选择策略.png']:
        print(f'    {f}')
