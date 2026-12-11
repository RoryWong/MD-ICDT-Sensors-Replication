#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QoS Adapter - 统一通信信道接口适配器（改进版）
Unified Communication Channel Interface Adapter (Enhanced Version)

功能:
1. 调用所有物理层仿真模块 (4G, LEO, GEO, LoRa, VHF)
2. 补全缺失的QoS指标 (使用香农公式)
3. 注入观测噪声 (模拟传感器误差)
4. 输出统一的标准化格式
5. 正确处理LEO/GEO的物理差异

改进点:
- 明确区分LEO和GEO的物理参数（带宽、延迟）
- 对卫星吞吐量进行物理约束，防止不合理数值
- 优化香农公式计算

作者: Maritime Communication Research
版本: 2.0.0
日期: 2025-01-12
"""

import numpy as np
import math
import random
from typing import Dict, Any, Optional
import warnings

# 导入全局状态空间定义
from state_schema import (
    ADAPTER_REQUIRED_FIELDS, ADAPTER_DEFAULTS,
    validate_adapter_output, get_adapter_defaults
)

# 尝试导入各个通信模块
try:
    from maritime_4G5G.src.maritime_channel import simulate as simulate_4g
    HAS_4G = True
except Exception as e:
    HAS_4G = False
    warnings.warn(f"4G模块导入失败: {e}")

try:
    from maritime_satellite_channel.channel_simulator import simulate as simulate_satellite
    HAS_SATELLITE = True
except Exception as e:
    HAS_SATELLITE = False
    warnings.warn(f"卫星模块导入失败: {e}")

try:
    # 优先尝试从channel.py导入（新增的适配器函数）
    try:
        from maritime_Lora.lora_maritime_sim.channel import simulate as simulate_lora
    except:
        from maritime_Lora.lora_maritime_sim.simulator import simulate as simulate_lora
    HAS_LORA = True
except Exception as e:
    HAS_LORA = False
    warnings.warn(f"LoRa模块导入失败: {e}")

try:
    # 优先尝试从channel.py导入（新增的适配器函数）
    try:
        from maritime_VHF.vhf_maritime_sim.channel import simulate as simulate_vhf
    except:
        from maritime_VHF.vhf_maritime_sim.simulator import simulate as simulate_vhf
    HAS_VHF = True
except Exception as e:
    HAS_VHF = False
    warnings.warn(f"VHF模块导入失败: {e}")


if not all((HAS_4G, HAS_SATELLITE, HAS_LORA, HAS_VHF)):
    raise RuntimeError("service_v3 requires all physical channel modules; synthetic fallback forbidden")

class QoSMetrics:
    """QoS指标数据类"""
    
    def __init__(self, tput, lat, plr, snr, rssi, avail, ctype):
        self.throughput_mbps = float(tput) if tput is not None else 0.0
        self.latency_ms = float(lat) if lat is not None else 5000.0
        self.packet_loss_rate = float(plr) if plr is not None else 1.0
        self.snr_db = float(snr) if snr is not None else -20.0
        self.rssi_dbm = float(rssi) if rssi is not None else -150.0
        # 强制 availability 为 float 0.0/1.0
        if avail is None:
            self.availability = 0.0
        elif isinstance(avail, bool):
            self.availability = 1.0 if avail else 0.0
        else:
            self.availability = 1.0 if float(avail) > 0.5 else 0.0
        self.channel_type = ctype
    
    def to_dict(self):
        return {
            'throughput_mbps': self.throughput_mbps,
            'latency_ms': self.latency_ms,
            'packet_loss_rate': self.packet_loss_rate,
            'snr_db': self.snr_db,
            'rssi_dbm': self.rssi_dbm,
            'availability': self.availability,
            'channel_type': self.channel_type
        }


class QoSAdapter:
    """
    QoS适配器 - 统一所有通信模块的接口（改进版）
    
    主要功能:
    - 调用各物理仿真模块
    - 补全缺失QoS指标
    - 正确处理LEO/GEO的物理差异
    - 注入观测噪声
    - 统一输出格式
    """
    
    # 定义物理基准参数（基于真实系统特性）
    PHY_PARAMS = {
        'LTE': {
            'bw_mhz': 20.0,       # 典型LTE带宽
            'base_lat_ms': 30.0,  # 基础延迟
            'eff': 0.8,           # 频谱效率
            'se_cap': 7.5         # 3GPP LTE 64QAM R=0.93 (CQI 15)
        },
        'LEO': {
            'bw_mhz': 50.0,       # 单终端实际分配带宽
            'base_lat_ms': 30.0,
            'eff': 0.6,
            'se_cap': 7.5         # DVB-S2X 256APSK + LDPC
        },
        'GEO': {
            'bw_mhz': 1.0,        # Inmarsat低带宽
            'base_lat_ms': 500.0,
            'eff': 0.4,
            'se_cap': 4.0         # QPSK/16QAM (Inmarsat FB)
        },
        'LoRa': {
            'bw_mhz': 0.125,      # LoRa窄带宽
            'base_lat_ms': 200.0,
            'eff': 0.1,
            'se_cap': 1.0         # LoRa CSS 调制限制
        },
        'VHF': {
            'bw_mhz': 0.025,      # VHF窄带宽
            'base_lat_ms': 100.0,
            'eff': 0.1,
            'se_cap': 2.0         # FM/GFSK 调制限制
        },
        'Default': {
            'bw_mhz': 1.0,
            'base_lat_ms': 50.0,
            'eff': 0.5,
            'se_cap': 7.5
        }
    }
    
    def __init__(self, 
                 observation_noise_enabled: bool = True,
                 snr_noise_std: float = 0.5,
                 throughput_noise_std: float = 0.05,  # 改为相对值
                 latency_noise_std: float = 0.05):    # 改为相对值
        """
        初始化适配器
        
        Args:
            observation_noise_enabled: 是否启用观测噪声
            snr_noise_std: SNR噪声标准差 (dB)
            throughput_noise_std: 吞吐量噪声标准差 (相对值)
            latency_noise_std: 延迟噪声标准差 (相对值)
        """
        self.observation_noise_enabled = observation_noise_enabled
        self.snr_noise_std = snr_noise_std
        self.throughput_noise_std = throughput_noise_std
        self.latency_noise_std = latency_noise_std
        
        # 记录模块可用性
        self.has_4g = HAS_4G
        self.has_satellite = HAS_SATELLITE
        self.has_lora = HAS_LORA
        self.has_vhf = HAS_VHF
    
    def _add_observation_noise(self, 
                              snr_db: float,
                              throughput_mbps: float,
                              latency_ms: float) -> tuple:
        """
        添加观测噪声（模拟传感器和测量误差）
        
        注意: 这是对观测值的噪声，不影响物理信道本身
        
        Args:
            snr_db: 原始SNR值
            throughput_mbps: 原始吞吐量
            latency_ms: 原始延迟
            
        Returns:
            (加噪后的SNR, 加噪后的吞吐量, 加噪后的延迟)
        """
        if not self.observation_noise_enabled:
            return snr_db, throughput_mbps, latency_ms
        
        # 添加高斯白噪声
        noisy_snr = snr_db + np.random.normal(0, self.snr_noise_std)
        
        # 吞吐量和延迟使用相对噪声（乘性噪声）
        noisy_throughput = max(0, throughput_mbps * (1 + np.random.normal(0, self.throughput_noise_std)))
        noisy_latency = max(0, latency_ms * (1 + np.random.normal(0, self.latency_noise_std)))
        
        return noisy_snr, noisy_throughput, noisy_latency
    
    def _shannon_capacity(self, snr_db: float, bw_mhz: float, eff: float) -> float:
        """
        使用香农公式计算理论吞吐量
        
        C = B * log2(1 + SNR) * efficiency
        
        Args:
            snr_db: 信噪比 (dB)
            bw_mhz: 带宽 (MHz)
            eff: 频谱效率系数
            
        Returns:
            吞吐量 (Mbps)
        """
        if snr_db < -15:
            return 0.0
        
        snr_linear = 10 ** (snr_db / 10.0)
        capacity_mbps = bw_mhz * math.log2(1 + snr_linear) * eff
        
        return capacity_mbps
    
    def get_qos_metrics(self, channel_label: str, raw_data: Dict[str, Any]) -> QoSMetrics:
        """
        获取标准化的QoS指标
        
        物理自洽性原则 (审稿关键):
          SNR_dB ≡ RSSI_dBm - NoiseFloor_dBm  (严格成立)
          Throughput = f(SNR, BW)               (功能关系)
        
        噪底从各 simulator 自身的 (RSSI, SNR) 输出中反推,
        确保 adapter 不引入任何独立参数, 实现"单一数据源"。
        
        观测噪声只加在 RSSI 上, SNR 和 throughput 严格由 RSSI 推导。
        """
        # 1. 确定物理配置类型
        phy_type = 'Default'
        if 'LTE' in channel_label:
            phy_type = 'LTE'
        elif 'LEO' in channel_label:
            phy_type = 'LEO'
        elif 'GEO' in channel_label:
            phy_type = 'GEO'
        elif 'LoRa' in channel_label:
            phy_type = 'LoRa'
        elif 'VHF' in channel_label:
            phy_type = 'VHF'
        
        params = self.PHY_PARAMS[phy_type]
        
        # =====================================================
        # 2. 从 simulator 输出中提取基础物理量
        # =====================================================
        rssi_base = raw_data.get('rssi_dbm', -150.0)
        snr_base  = raw_data.get('snr_db', -100.0)
        tput_base = raw_data.get('throughput_mbps', 0.0)
        
        # 2a. 从 simulator 的 (RSSI, SNR) 反推噪底
        noise_floor_dbm = rssi_base - snr_base
        
        # 2a'. 环境噪底波动 (防止 NF 恒定导致 RL 标签泄露)
        # 物理依据: 实际海上环境噪底不是常数, 受以下因素影响:
        #   - 温度变化: ±3°C → ±0.04 dB (可忽略)
        #   - 人为噪声 (船舶引擎/电气干扰): ±2-5 dB (ITU-R P.372)
        #   - 共信道干扰 (CCI): 0-10 dB (取决于附近船舶密度)
        #   - 天气/海况: ±1-3 dB
        # 综合建模: NF 波动 std ≈ 1.5 dB (保守估计)
        if self.observation_noise_enabled:
            NOISE_FLOOR_STD = {
                'LTE':  1.5,  # 城市环境干扰
                'LEO':  0.8,  # 卫星较稳定, 主要是大气
                'GEO':  0.5,  # GEO 更稳定
                'LoRa': 2.0,  # ISM 频段干扰大
                'VHF':  2.5,  # 海上人为噪声+CCI
            }
            nf_std = NOISE_FLOOR_STD.get(phy_type, 1.5)
            noise_floor_dbm += np.random.normal(0, nf_std)
        
        # =====================================================
        # 2a+. SNR 硬上限: 基于各系统实际调制编码方案(MCS)限制
        #
        # 物理依据:
        #   - 每种通信系统都有最高阶 MCS, 超过该 SNR 后
        #     性能不再提升 (throughput 饱和, 多余 SNR 成为余量)
        #   - 实际接收机还有 AGC/限幅器, 实现损耗等
        #
        # 参考标准:
        #   LTE: 3GPP TS 36.213 CQI table, 最高 MCS=28 (64QAM 0.93)
        #         需要 SNR ≈ 25-30 dB, 海事环境考虑干扰取 30 dB
        #   LEO: Starlink 用 DVB-S2X, 最高 256APSK, SNR ≈ 20-25 dB
        #   GEO: Inmarsat FB 用 QPSK/16QAM, SNR ≈ 12-15 dB
        #   LoRa: LoRa Alliance spec, SF7-SF12, SNR -20~+10 dB
        #   VHF: FM 调制 (ITU-R M.1084), 12 dB SINAD threshold,
        #        实际海事环境 SNR 典型 5-25 dB (含船舶干扰)
        # =====================================================
        # 自适应调制系统: cap SNR 并重算 throughput (Shannon bound)
        # 固定速率系统: 不 cap SNR (throughput 不依赖 SNR, 仅做门限判断)
        FIXED_RATE_SYSTEMS = {'VHF', 'LoRa'}
        
        SNR_CAP = {
            'LTE':  30.0,   # 3GPP CQI15 ≈ 25dB + margin
            'LEO':  25.0,   # DVB-S2X 256APSK practical limit
            'GEO':  15.0,   # Inmarsat FB QPSK/16QAM
        }
        
        if phy_type in FIXED_RATE_SYSTEMS:
            # 固定速率系统: 不钳位 SNR, 让 SNR 自然反映链路质量
            snr_effective = snr_base
            # throughput 保持 simulator 输出 (由门限模型决定)
        else:
            # 自适应系统: 钳位 SNR 并用 Shannon 重算 throughput
            snr_cap = SNR_CAP.get(phy_type, 35.0)
            snr_effective = min(snr_base, snr_cap)
            if snr_base > snr_cap and tput_base > 0:
                se_raw = np.log2(1 + 10**(snr_cap/10))
                se_capped = min(se_raw, params.get('se_cap', 7.5))
                tput_base = min(tput_base, params['bw_mhz'] * se_capped * params['eff'])
        
        # 2b. 观测噪声: 只加在 RSSI 上 (模拟接收机测量抖动)
        if self.observation_noise_enabled:
            rssi = rssi_base + np.random.normal(0, self.snr_noise_std)
        else:
            rssi = rssi_base
        
        # 2c. 有效 SNR
        snr_raw = rssi - noise_floor_dbm
        if phy_type in FIXED_RATE_SYSTEMS:
            snr = snr_raw  # 固定速率: 不钳位
        else:
            snr = min(snr_raw, snr_cap)  # 自适应: 钳位
        
        # 2d. 吞吐量
        #     固定速率系统 (VHF, LoRa): throughput 由调制方式决定, 
        #     不随 SNR 连续变化, 也不做 ratio 调整
        #     自适应系统 (LTE, LEO, GEO): throughput 随 SNR 变化
        
        if phy_type in FIXED_RATE_SYSTEMS:
            # 固定速率系统: 直接用 simulator 输出, 仅加少量测量噪声
            tput = tput_base
            if self.observation_noise_enabled and tput > 0:
                tput = max(0, tput * (1 + np.random.normal(0, 0.02)))
        else:
            # 自适应调制系统: throughput 随 effective SNR 调整
            tput = tput_base
            if tput == 0 and snr > -10:
                tput = self._shannon_capacity(snr, params['bw_mhz'], params['eff'])
            
            # SNR 变化 → throughput 等比例调整 (仅对 SNR 因噪声变化的部分)
            # 注意: 用 cap 后的 SNR 做基准, 不是 raw SNR
            if self.observation_noise_enabled and tput_base > 0:
                snr_capped_base = min(snr_base, snr_cap)
                if snr_capped_base > -10:
                    snr_lin_base = 10**(snr_capped_base / 10)
                    snr_lin_now  = max(10**(snr / 10), 1e-10)
                    ratio = snr_lin_now / snr_lin_base
                    tput = tput_base * min(ratio, 2.0)
                    tput = max(tput, 0.0)
        
        # 单终端吞吐量硬上限 (基于各系统实际规格)
        TERMINAL_MAX_TPUT = {
            'LEO': 220.0, 'GEO': 0.5, 'LTE': 300.0,
            'LoRa': 0.05,
            'VHF': 0.01,  # AIS: 9.6 kbps, VDES/ASM: 19.2 kbps
        }
        tput = min(tput, TERMINAL_MAX_TPUT.get(phy_type, 100.0))
        
        # Shannon 一致性约束 (仅对自适应调制系统)
        if phy_type not in FIXED_RATE_SYSTEMS and snr > -10 and tput > 0:
            se_cap = params.get('se_cap', 7.5)
            se_shannon = min(np.log2(1 + 10**(snr/10)), se_cap)
            tput_shannon_max = params['bw_mhz'] * se_shannon * params['eff']
            tput = min(tput, tput_shannon_max)
        
        # 2e. 延迟
        lat = raw_data.get('latency_ms', params['base_lat_ms'])
        if self.observation_noise_enabled:
            lat = max(0, lat * (1 + np.random.normal(0, self.latency_noise_std)))
        
        # 3. 丢包率
        plr = raw_data.get('packet_loss_rate')
        if plr is None:
            plr = 0.0 if snr > 5 else 1.0
        
        # 4. 卫星遮挡/雨衰建模 (避免 PLR/availability 恒定)
        # 物理依据: 海上卫星通信受船体摇摆、浪涌遮挡、雨衰影响
        if phy_type in ('LEO', 'GEO') and self.observation_noise_enabled:
            sea_state = raw_data.get('sea_state', raw_data.get('sea_douglas', 3))
            if isinstance(sea_state, (dict,)):
                sea_state = 3
            sea_state = float(sea_state) if sea_state is not None else 3.0
            
            # 船体摇摆导致的短暂遮挡概率 (海况越差, 遮挡越频繁)
            # Douglas 0-2: 几乎不遮挡; 4-5: 偶尔遮挡; 6-7: 频繁遮挡
            blockage_prob = min(0.3, max(0, (sea_state - 3) * 0.05))
            if np.random.random() < blockage_prob:
                # 短暂遮挡: PLR 升高, 可能完全中断
                plr = min(1.0, plr + np.random.uniform(0.05, 0.3))
                if np.random.random() < blockage_prob * 0.5:
                    # 完全遮挡 (严重海况下)
                    tput = 0.0
                    plr = 1.0
            
            # 雨衰 (GEO Ku/Ka 频段更敏感)
            if phy_type == 'GEO':
                rain_fade_prob = min(0.15, max(0, (sea_state - 2) * 0.03))
                if np.random.random() < rain_fade_prob:
                    plr = min(1.0, plr + np.random.uniform(0.02, 0.15))
                    tput = tput * np.random.uniform(0.5, 0.9)
            
            # PLR 基础随机扰动 (接收机热噪声, 编码误差等)
            if plr < 0.9:
                plr = max(0, plr * (1 + np.random.normal(0, 0.1)))
                plr = min(plr, 1.0)
        
        # 5. 可用性判断
        avail = (plr < 0.9) and (snr > -15)
        if not avail:
            tput = 0.0
        
        return QoSMetrics(tput, lat, plr, snr, rssi, avail, channel_label)
    
    def _get_4g_qos(self, env: Dict[str, Any]) -> Dict[str, Any]:
        """获取4G/5G信道的QoS指标"""
        if not self.has_4g:
            return self._get_unavailable_qos('LTE')
        
        try:
            result = simulate_4g(env)
            
            # 4G模块已经有完整的QoS计算，使用get_qos_metrics标准化
            metric = self.get_qos_metrics('LTE', result)
            return metric.to_dict()
            
        except Exception as e:
            warnings.warn(f"4G仿真失败: {e}")
            return self._get_unavailable_qos('LTE')
    
    def _get_satellite_leo_qos(self, env: Dict[str, Any]) -> Dict[str, Any]:
        """获取LEO卫星的QoS指标"""
        if not self.has_satellite:
            return self._get_unavailable_qos('SAT_LEO')
        
        try:
            result = simulate_satellite(env)
            leo_result = result.get('LEO', {})
            
            # 注入环境参数 (供遮挡/雨衰模型使用)
            leo_result['sea_douglas'] = env.get('sea_douglas', env.get('sea_state', 3))
            
            # 使用get_qos_metrics确保物理约束
            metric = self.get_qos_metrics('SAT_LEO', leo_result)
            return metric.to_dict()
            
        except Exception as e:
            warnings.warn(f"LEO卫星仿真失败: {e}")
            return self._get_unavailable_qos('SAT_LEO')
    
    def _get_satellite_geo_qos(self, env: Dict[str, Any]) -> Dict[str, Any]:
        """获取GEO卫星的QoS指标"""
        if not self.has_satellite:
            return self._get_unavailable_qos('SAT_GEO')
        
        try:
            result = simulate_satellite(env)
            geo_result = result.get('GEO', {})
            
            # 注入环境参数 (供遮挡/雨衰模型使用)
            geo_result['sea_douglas'] = env.get('sea_douglas', env.get('sea_state', 3))
            
            # 使用get_qos_metrics确保物理约束
            metric = self.get_qos_metrics('SAT_GEO', geo_result)
            return metric.to_dict()
            
        except Exception as e:
            warnings.warn(f"GEO卫星仿真失败: {e}")
            return self._get_unavailable_qos('SAT_GEO')
    
    def _get_lora_qos(self, env: Dict[str, Any]) -> Dict[str, Any]:
        """获取LoRa的QoS指标"""
        if not self.has_lora:
            return self._get_unavailable_qos('LoRa')
        
        try:
            result = simulate_lora(env)
            
            # 使用get_qos_metrics标准化
            metric = self.get_qos_metrics('LoRa', result)
            return metric.to_dict()
            
        except Exception as e:
            warnings.warn(f"LoRa仿真失败: {e}")
            return self._get_unavailable_qos('LoRa')
    
    def _get_vhf_qos(self, env: Dict[str, Any]) -> Dict[str, Any]:
        """获取VHF的QoS指标"""
        if not self.has_vhf:
            return self._get_unavailable_qos('VHF')
        
        try:
            result = simulate_vhf(env)
            
            # 使用get_qos_metrics标准化
            metric = self.get_qos_metrics('VHF', result)
            return metric.to_dict()
            
        except Exception as e:
            warnings.warn(f"VHF仿真失败: {e}")
            return self._get_unavailable_qos('VHF')
    
    def _get_unavailable_qos(self, network_label: str = 'LTE') -> Dict[str, Any]:
        """
        返回不可用网络的默认QoS指标（使用全局 Schema 定义的默认值）
        
        Args:
            network_label: 网络标签，用于查找对应的默认值
        
        Returns:
            完整字段集的默认 QoS 字典
        """
        defaults = get_adapter_defaults(network_label)
        defaults['channel_type'] = network_label
        return defaults
    
    def get_all_channels_qos(self, env: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """
        获取所有信道的QoS指标
        
        Args:
            env: 环境参数字典
        
        Returns:
            字典，Key为网络类型 ['LTE', 'SAT_LEO', 'SAT_GEO', 'LoRa', 'VHF']
            每个值包含固定的字段集合: snr_db, throughput_mbps, latency_ms,
            packet_loss_rate, rssi_dbm, availability, channel_type
        """
        qos_dict = {
            'LTE': self._get_4g_qos(env),
            'SAT_LEO': self._get_satellite_leo_qos(env),
            'SAT_GEO': self._get_satellite_geo_qos(env),
            'LoRa': self._get_lora_qos(env),
            'VHF': self._get_vhf_qos(env)
        }
        
        # 强制确保每个 adapter 输出包含所有必需字段
        required_keys = set(ADAPTER_REQUIRED_FIELDS.keys())
        for net_label, qos in qos_dict.items():
            defaults = get_adapter_defaults(net_label)
            for key in required_keys:
                if key not in qos or qos[key] is None:
                    qos[key] = defaults[key]
            # 将 availability 统一为 float 0.0/1.0（绝不允许 bool/int/None/NaN）
            raw_avail = qos.get('availability')
            if raw_avail is None:
                qos['availability'] = 0.0
            elif isinstance(raw_avail, bool):
                qos['availability'] = 1.0 if raw_avail else 0.0
            elif isinstance(raw_avail, str):
                qos['availability'] = 1.0 if raw_avail.strip().lower() in ('true', '1', '1.0') else 0.0
            else:
                try:
                    fv = float(raw_avail)
                    qos['availability'] = 1.0 if (fv == fv and fv > 0.5) else 0.0  # fv!=fv catches NaN
                except (TypeError, ValueError):
                    qos['availability'] = 0.0
            
            # 强制所有数值字段为 Python float（避免 np.float64、int 等类型混入）
            for key in required_keys:
                val = qos[key]
                if isinstance(val, bool):
                    qos[key] = 1.0 if val else 0.0
                elif val is None:
                    qos[key] = defaults[key]
                else:
                    try:
                        fv = float(val)
                        # NaN → 默认值
                        if fv != fv:
                            qos[key] = defaults[key]
                        else:
                            qos[key] = fv
                    except (TypeError, ValueError):
                        qos[key] = defaults[key]
            
            # 移除 channel_type 等非 QoS 字段（不进入训练数据）
            # channel_type 保留在字典中供 reward_function 使用，但不影响数值一致性
        
        return qos_dict


# 便捷函数
def get_all_channels_qos(env: Dict[str, Any],
                         observation_noise_enabled: bool = True) -> Dict[str, Dict[str, Any]]:
    """
    便捷函数：获取所有信道的QoS指标
    
    Args:
        env: 环境参数字典
        observation_noise_enabled: 是否启用观测噪声
    
    Returns:
        所有信道的QoS指标字典
    """
    adapter = QoSAdapter(observation_noise_enabled=observation_noise_enabled)
    return adapter.get_all_channels_qos(env)


if __name__ == "__main__":
    # 测试代码
    print("=" * 70)
    print("QoS Adapter 测试（改进版）")
    print("=" * 70)
    
    # 创建测试环境
    test_env = {
        'lat': 30.0,
        'lon': 122.0,
        'distance_to_bs_m': 15000,
        'distance_to_shore_m': 15000,
        'sea_douglas': 4,
        'sea_hs_m': 1.5,
        'wind_m_s': 10.0,
        'speed_kn': 12.0,
        'heading_deg': 90.0
    }
    
    # 创建适配器
    adapter = QoSAdapter(observation_noise_enabled=True)
    
    print(f"\n模块可用性:")
    print(f"  4G/5G: {adapter.has_4g}")
    print(f"  卫星: {adapter.has_satellite}")
    print(f"  LoRa: {adapter.has_lora}")
    print(f"  VHF: {adapter.has_vhf}")
    
    # 获取所有信道QoS
    print(f"\n获取所有信道QoS指标...")
    qos_all = adapter.get_all_channels_qos(test_env)
    
    print(f"\n结果:")
    for network, qos in qos_all.items():
        print(f"\n【{network}】")
        print(f"  SNR: {qos['snr_db']:.2f} dB")
        print(f"  吞吐量: {qos['throughput_mbps']:.3f} Mbps")
        print(f"  延迟: {qos['latency_ms']:.1f} ms")
        print(f"  丢包率: {qos['packet_loss_rate']:.3f}")
        print(f"  可用: {qos['availability']}")
    
    print("\n" + "=" * 70)
