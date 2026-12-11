#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Maritime Scenario Classes for PyWiCh

This module extends the PyWiCh scenarios module with maritime-specific scenarios.
It integrates with the existing Scenario class structure while incorporating
maritime channel models.

Reference Papers:
-----------------
[1] 3GPP TR 38.901 V14.0.0 - "Study on channel model for frequencies from 0.5 to 100 GHz"
[2] ITU-R P.1546-6 - "Method for point-to-area predictions for terrestrial services"
[3] Yang et al., "A Round Earth Loss Model for Open-Sea Radio Propagation," IEEE TAP, 2019
[4] Li et al., "Maritime Broadband Communication," J. Mar. Sci. Eng., 2021
[5] Wang et al., "Ship-to-ship maritime wireless channel modeling," Front. Mar. Sci., 2023

Author: Maritime Extension for PyWiCh
"""

import numpy as np
from scipy.linalg import cholesky
import scipy.spatial
import scipy.stats
import sys
import os

# 添加src目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from scenarios import Scenario, Scenario3GPP
except ImportError:
    # 如果无法导入，定义基类
    class Scenario:
        pass
    class Scenario3GPP(Scenario):
        pass

from maritime_channel import (
    MaritimeChannelSimulator, MaritimeEnvironment, MaritimePathLossModel,
    MaritimeFadingModel, SeaState, BeaufortScale, WeatherCondition,
    ChannelQualityMetrics, AtmosphericEffects, MaritimeQoSModel,
    SPEED_OF_LIGHT, EARTH_EFFECTIVE_RADIUS
)


class ScenarioMaritime(Scenario3GPP):
    """
    海上场景类 (Maritime Scenario)
    
    继承自Scenario3GPP，实现特定于海上环境的信道模型
    
    主要特点:
    1. 支持Land-to-Ship (岸到船) 和 Ship-to-Ship (船到船) 两种模式
    2. 集成REL (Round Earth Loss) 模型
    3. 考虑海况、天气等环境因素
    4. 支持4G LTE和5G NR频段
    
    参考文献:
    - Yang et al., "A Round Earth Loss Model," IEEE TAP, 2019
    - Li et al., "Maritime Broadband Communication," JMSE, 2021
    - 3GPP TR 38.901 V14.0.0
    
    使用示例:
    >>> scenario = ScenarioMaritime(
    ...     fcGHz=2.6,
    ...     posx_min=0, posx_max=50000,
    ...     posy_min=0, posy_max=50000,
    ...     grid_number=100,
    ...     bspos=[0, 0, 50],  # 岸基站
    ...     Ptx_db=43,
    ...     scenario_type="L2S"
    ... )
    >>> scenario.set_maritime_environment(sea_state=4, weather="CLEAR")
    >>> path_loss = scenario.get_loss_los(distance3D=10000, h_MS=5)
    """
    
    def __init__(self, fcGHz, posx_min, posx_max, posy_min, posy_max,
                 grid_number, bspos, Ptx_db,
                 shadowing_enabled=True, force_los=2,
                 scenario_type="L2S",
                 network_type="4G"):
        """
        海上场景构造函数
        
        Args:
            fcGHz (float): 载波频率 (GHz)
            posx_min (float): 场景x坐标最小值 (m)
            posx_max (float): 场景x坐标最大值 (m)
            posy_min (float): 场景y坐标最小值 (m)
            posy_max (float): 场景y坐标最大值 (m)
            grid_number (int): 网格划分数量
            bspos (list): 基站位置 [x, y, z] (m)
            Ptx_db (float): 发射功率 (dBm)
            shadowing_enabled (bool): 是否启用阴影衰落
            force_los (int): LOS强制模式 (0=NLOS, 1=LOS, 2=概率模型)
            scenario_type (str): 场景类型
                - "L2S": Land-to-Ship (岸到船)
                - "S2S": Ship-to-Ship (船到船)
            network_type (str): 网络类型 ("4G" or "5G")
        """
        # 调用父类构造函数
        # 注意: 这里简化处理，不调用完整的父类初始化
        self.fcGHz = fcGHz
        self.posx_min = posx_min
        self.posx_max = posx_max
        self.posy_min = posy_min
        self.posy_max = posy_max
        self.grid_number = int(grid_number)
        self.BS_pos = bspos
        self.Ptx_db = Ptx_db
        self.shadow_enabled = shadowing_enabled
        self.force_los = force_los
        
        # 海上场景特有参数
        self.scenario_type = scenario_type
        self.network_type = network_type
        self.name = f"Maritime {scenario_type} ({network_type})"
        
        # 海上环境参数
        self.maritime_env = MaritimeEnvironment()
        
        # 路径损耗模型选择
        self.path_loss_model = "REL"  # 默认使用Round Earth Loss模型
        
        # === LSP参数设置 (Large Scale Parameters) ===
        # 基于3GPP TR 38.901 RMa场景修改，适配海上环境
        # Reference: 3GPP TR 38.901, Table 7.5-6, modified for maritime
        
        # 相关距离参数 (m)
        # Reference: 测量数据显示海上相关距离较陆地更大
        self._corr_LOS = 100  # LOS相关距离 (陆地RMa为50m)
        self._corr_NLOS = 60  # NLOS相关距离
        self._corr_ssp_LOS = 20  # SSP相关距离 (LOS)
        self._corr_ssp_NLOS = 30  # SSP相关距离 (NLOS)
        
        # 时延扩展参数 (Delay Spread)
        # Reference: Li et al., 2021 - 海上时延扩展较小 (20-100 ns)
        # μ_DS = log10(DS_median), σ_DS = std of log10(DS)
        self._muDSLg_LOS = -7.5  # LOS: DS ≈ 30 ns
        self._sigmaDSLg_LOS = 0.3
        self._muDSLg_NLOS = -7.2  # NLOS: DS ≈ 60 ns
        self._sigmaDSLg_NLOS = 0.4
        
        # 角度扩展参数 (Angle Spread)
        # Reference: 3GPP TR 38.901, Table 7.5-6 (RMa) - 海上角度扩展更小
        # AOD - Azimuth angle of Departure
        self._muASDLg_LOS = 0.8  # ASD ≈ 6 degrees
        self._sigmaASDLg_LOS = 0.3
        self._muASDLg_NLOS = 1.0  # ASD ≈ 10 degrees
        self._sigmaASDLg_NLOS = 0.4
        
        # AOA - Azimuth angle of Arrival
        self._muASALg_LOS = 1.2  # ASA ≈ 16 degrees
        self._sigmaASALg_LOS = 0.3
        self._muASALg_NLOS = 1.4  # ASA ≈ 25 degrees
        self._sigmaASALg_NLOS = 0.4
        
        # ZOD - Zenith angle of Departure
        self._muZSDLg_LOS = 0.5  # ZSD ≈ 3 degrees
        self._sigmaZSDLg_LOS = 0.25
        self._muZSDLg_NLOS = 0.7
        self._sigmaZSDLg_NLOS = 0.3
        
        # ZOA - Zenith angle of Arrival
        self._muZSALg_LOS = 0.6
        self._sigmaZSALg_LOS = 0.25
        self._muZSALg_NLOS = 0.8
        self._sigmaZSALg_NLOS = 0.3
        
        # 阴影衰落标准差 (dB)
        # Reference: Yang et al., 2019 - 海上阴影衰落约2-4 dB (LOS)
        self._sigmaShadow_LOS = 3.0
        self._sigmaShadow_NLOS = 6.0
        
        # Rician K因子 (dB)
        # Reference: Lee et al., 2017 - 海上K因子约8-12 dB
        self._muKLg_LOS = 10.0
        self._sigmaKLg_LOS = 4.0
        
        # 交叉极化比 (XPR) (dB)
        # Reference: 3GPP TR 38.901, Table 7.5-6
        self._muXpr_LOS = 12
        self._sigmaXpr_LOS = 4
        self._muXpr_NLOS = 7
        self._sigmaXpr_NLOS = 3
        
        # 簇内时延扩展参数
        self._rTau_LOS = 2.5
        self._rTau_NLOS = 2.0
        
        # 簇数和射线数
        # Reference: 3GPP TR 38.901, Table 7.5-6
        self.n_scatters_LOS = 11  # LOS簇数
        self.n_scatters_NLOS = 15  # NLOS簇数
        self._raysPerCluster = 20  # 每簇射线数
        
        # 簇内角度扩展 (degrees)
        self._cDS_LOS = 3.0e-9  # s
        self._cASD_LOS = 2  # degrees
        self._cASA_LOS = 15  # degrees
        self._cZSA_LOS = 3  # degrees
        self._cDS_NLOS = 6.0e-9
        self._cASD_NLOS = 5
        self._cASA_NLOS = 20
        self._cZSA_NLOS = 5
        
        # 簇阴影标准差 (dB)
        self._perClusterShadowingStd_LOS = 3
        self._perClusterShadowingStd_NLOS = 4
        
        # LSP参数相关矩阵 (LOS)
        # Order: [SF, K, DS, ASD, ASA, ZSD, ZOA]
        # Reference: 3GPP TR 38.901, Table 7.5-6 (modified for maritime)
        self._corrLSPparams_LOS = [
            [1.0, 0.0, -0.5, -0.4, -0.3, 0.0, 0.0],   # SF
            [0.0, 1.0, -0.4, -0.2, -0.3, 0.0, 0.0],   # K
            [-0.5, -0.4, 1.0, 0.4, 0.7, 0.2, 0.2],    # DS
            [-0.4, -0.2, 0.4, 1.0, 0.3, 0.5, 0.0],    # ASD
            [-0.3, -0.3, 0.7, 0.3, 1.0, 0.0, 0.4],    # ASA
            [0.0, 0.0, 0.2, 0.5, 0.0, 1.0, 0.0],      # ZSD
            [0.0, 0.0, 0.2, 0.0, 0.4, 0.0, 1.0]       # ZOA
        ]
        
        # LSP参数相关矩阵 (NLOS)
        # Order: [SF, DS, ASD, ASA, ZSD, ZOA]
        self._corrLSPparams_NLOS = [
            [1.0, -0.5, 0.0, -0.4, 0.0, 0.0],   # SF
            [-0.5, 1.0, 0.4, 0.6, -0.2, 0.0],   # DS
            [0.0, 0.4, 1.0, 0.4, 0.5, 0.0],     # ASD
            [-0.4, 0.6, 0.4, 1.0, 0.0, 0.4],    # ASA
            [0.0, -0.2, 0.5, 0.0, 1.0, 0.0],    # ZSD
            [0.0, 0.0, 0.0, 0.4, 0.0, 1.0]      # ZOA
        ]
        
        # 初始化网格
        self._init_grid()
        
        # 初始化阴影衰落网格
        self.shadow_corr_distance = 100  # m (海上相关距离较大)
        self._init_shadow_grid()
    
    def _init_grid(self):
        """初始化场景网格"""
        stepx = (self.posx_max - self.posx_min) / self.grid_number
        stepy = (self.posy_max - self.posy_min) / self.grid_number
        
        x = np.linspace(self.posx_min, self.posx_max + stepx, self.grid_number + 1)
        y = np.linspace(self.posy_min, self.posy_max + stepy, self.grid_number + 1)
        self.X, self.Y = np.meshgrid(x, y)
        self.XY = np.array([self.X, self.Y])
    
    def _init_shadow_grid(self):
        """初始化阴影衰落网格"""
        XY = np.column_stack((np.ndarray.flatten(self.X), np.ndarray.flatten(self.Y)))
        dist = scipy.spatial.distance.pdist(XY)
        dist = scipy.spatial.distance.squareform(dist)
        
        # 指数相关模型
        cov = np.exp(-dist / self.shadow_corr_distance)
        
        try:
            noise = scipy.stats.multivariate_normal.rvs(
                mean=np.zeros((self.grid_number + 1)**2),
                cov=cov
            )
            self.shadow_grid = noise.reshape((self.grid_number + 1, self.grid_number + 1))
        except:
            self.shadow_grid = np.random.randn(self.grid_number + 1, self.grid_number + 1)
    
    def set_maritime_environment(self, 
                                 latitude: float = None,
                                 longitude: float = None,
                                 sea_state: int = None,
                                 beaufort_scale: int = None,
                                 wave_height: float = None,
                                 weather: str = None,
                                 temperature: float = None,
                                 humidity: float = None,
                                 visibility: float = None):
        """
        设置海上环境参数
        
        Args:
            latitude (float): 纬度 (度)
            longitude (float): 经度 (度)
            sea_state (int): 海况等级 (0-9, Douglas Scale)
            beaufort_scale (int): 蒲福风级 (0-12)
            wave_height (float): 有效波高 (m)
            weather (str): 天气条件 ("CLEAR", "CLOUDY", "FOG", etc.)
            temperature (float): 气温 (°C)
            humidity (float): 相对湿度 (%)
            visibility (float): 能见度 (km)
        """
        if latitude is not None:
            self.maritime_env.latitude = latitude
        if longitude is not None:
            self.maritime_env.longitude = longitude
        if sea_state is not None:
            self.maritime_env.sea_state = SeaState(sea_state)
        if beaufort_scale is not None:
            self.maritime_env.beaufort_scale = BeaufortScale(beaufort_scale)
        if wave_height is not None:
            self.maritime_env.wave_height = wave_height
        else:
            # 根据海况或风级估算波高
            self.maritime_env.wave_height = self.maritime_env.estimate_wave_height_from_beaufort()
        if weather is not None:
            self.maritime_env.weather = WeatherCondition[weather.upper()]
        if temperature is not None:
            self.maritime_env.temperature = temperature
        if humidity is not None:
            self.maritime_env.humidity = humidity
        if visibility is not None:
            self.maritime_env.visibility = visibility
        
        # 更新阴影衰落参数
        self._update_fading_params()
    
    def _update_fading_params(self):
        """根据海况更新衰落参数"""
        # 阴影衰落标准差随海况变化
        # Reference: Wang et al., 2023
        sea_state_factor = 1.0 + 0.1 * self.maritime_env.sea_state.value
        self._sigmaShadow_LOS = 2.5 * sea_state_factor
        self._sigmaShadow_NLOS = 5.5 * sea_state_factor
        
        # K因子随海况变化
        k_reduction = self.maritime_env.sea_state.value * 0.8
        self._muKLg_LOS = 10.0 - k_reduction
    
    def get_loss_los(self, distance3D, h_MS):
        """
        计算LOS条件下的路径损耗
        
        使用REL (Round Earth Loss) 模型
        
        Reference: Yang et al., "A Round Earth Loss Model," IEEE TAP, 2019
        
        Args:
            distance3D (float): 3D距离 (m)
            h_MS (float): 移动站天线高度 (m)
            
        Returns:
            float: 路径损耗 (dB)
        """
        # 更新环境参数
        self.maritime_env.shore_distance = distance3D
        
        # 使用REL模型计算
        pl, details = MaritimePathLossModel.round_earth_loss_model(
            distance_m=distance3D,
            frequency_hz=self.fcGHz * 1e9,
            h_tx=self.BS_pos[2],
            h_rx=h_MS,
            wave_height=self.maritime_env.wave_height,
            sea_state=self.maritime_env.sea_state
        )
        
        # 添加大气损耗
        distance_km = distance3D / 1000
        atm_loss = AtmosphericEffects.oxygen_absorption(
            self.fcGHz, distance_km, self.maritime_env.temperature
        )
        atm_loss += AtmosphericEffects.water_vapor_absorption(
            self.fcGHz, distance_km, 
            7.5 * self.maritime_env.humidity / 100
        )
        
        # 雨衰
        rain_rates = {
            WeatherCondition.CLEAR: 0, WeatherCondition.CLOUDY: 0,
            WeatherCondition.FOG: 0, WeatherCondition.LIGHT_RAIN: 2,
            WeatherCondition.MODERATE_RAIN: 8, WeatherCondition.HEAVY_RAIN: 30,
            WeatherCondition.STORM: 80
        }
        rain_rate = rain_rates.get(self.maritime_env.weather, 0)
        rain_loss = AtmosphericEffects.rain_attenuation(
            self.fcGHz, distance_km, rain_rate
        )
        
        total_loss = pl + atm_loss + rain_loss
        
        return total_loss
    
    def get_loss_nlos(self, distance3D, h_MS):
        """
        计算NLOS条件下的路径损耗
        
        海上环境NLOS情况相对罕见，主要发生在:
        - 船舶遮挡
        - 岛屿遮挡
        - 港口结构物遮挡
        
        Args:
            distance3D (float): 3D距离 (m)
            h_MS (float): 移动站天线高度 (m)
            
        Returns:
            float: 路径损耗 (dB)
        """
        # 基于LOS路径损耗增加额外损耗
        pl_los = self.get_loss_los(distance3D, h_MS)
        
        # NLOS附加损耗
        # Reference: 3GPP TR 38.901, Table 7.4.1-1
        # 海上NLOS情况下，附加损耗较陆地场景小
        nlos_addition = 10 + 5 * np.log10(self.fcGHz)  # dB
        
        return pl_los + nlos_addition
    
    def is_los_cond(self, MS_pos):
        """
        判断是否为LOS条件
        
        海上环境通常以LOS为主
        
        Args:
            MS_pos (list): 移动站位置 [x, y, z]
            
        Returns:
            bool: True为LOS, False为NLOS
        """
        if self.force_los == 1:
            return True
        elif self.force_los == 0:
            return False
        else:
            # 使用概率模型
            d2d = np.sqrt((MS_pos[0] - self.BS_pos[0])**2 + 
                         (MS_pos[1] - self.BS_pos[1])**2)
            prob_los = self._prob_los(d2d, MS_pos[2])
            return np.random.random() < prob_los
    
    def _prob_los(self, d2d, h_MS):
        """
        计算LOS概率
        
        海上环境LOS概率模型
        基于3GPP TR 38.901 RMa模型修改
        
        Reference: Modified from 3GPP TR 38.901, Table 7.4.2-1
        
        Args:
            d2d (float): 2D距离 (m)
            h_MS (float): 移动站天线高度 (m)
            
        Returns:
            float: LOS概率 (0-1)
        """
        # 视距计算
        h_BS = self.BS_pos[2]
        d_horizon = np.sqrt(2 * EARTH_EFFECTIVE_RADIUS * h_BS) + \
                   np.sqrt(2 * EARTH_EFFECTIVE_RADIUS * h_MS)
        
        # 海上LOS概率模型
        # 在视距内，LOS概率接近1
        # 超出视距后逐渐降低
        if d2d < d_horizon * 0.8:
            prob_los = 1.0
        elif d2d < d_horizon:
            # 过渡区域
            prob_los = 1.0 - 0.3 * ((d2d - d_horizon * 0.8) / (d_horizon * 0.2))**2
        else:
            # 超出视距
            prob_los = max(0.1, 0.7 * np.exp(-(d2d - d_horizon) / 20000))
        
        return prob_los
    
    def get_shadowing_db(self, MS_pos, param_index=0):
        """
        获取阴影衰落值
        
        Args:
            MS_pos (list): 移动站位置
            param_index (int): 参数索引 (0为阴影衰落)
            
        Returns:
            float: 阴影衰落值 (dB)
        """
        if not self.shadow_enabled:
            return 0.0
        
        # 从网格插值获取阴影衰落
        x_idx = int((MS_pos[0] - self.posx_min) / 
                   (self.posx_max - self.posx_min) * self.grid_number)
        y_idx = int((MS_pos[1] - self.posy_min) / 
                   (self.posy_max - self.posy_min) * self.grid_number)
        
        x_idx = max(0, min(x_idx, self.grid_number))
        y_idx = max(0, min(y_idx, self.grid_number))
        
        # 判断LOS/NLOS
        if self.is_los_cond(MS_pos):
            sigma = self._sigmaShadow_LOS
        else:
            sigma = self._sigmaShadow_NLOS
        
        shadow_val = self.shadow_grid[y_idx, x_idx] * sigma
        
        return shadow_val
    
    def get_channel_metrics(self, MS_pos, velocity_ms=10.0) -> ChannelQualityMetrics:
        """
        获取完整的信道质量指标
        
        Args:
            MS_pos (list): 移动站位置 [x, y, z]
            velocity_ms (float): 移动站速度 (m/s)
            
        Returns:
            ChannelQualityMetrics: 信道质量指标数据
        """
        metrics = ChannelQualityMetrics()
        
        # 计算距离
        d3d = np.sqrt((MS_pos[0] - self.BS_pos[0])**2 + 
                     (MS_pos[1] - self.BS_pos[1])**2 +
                     (MS_pos[2] - self.BS_pos[2])**2)
        d2d = np.sqrt((MS_pos[0] - self.BS_pos[0])**2 + 
                     (MS_pos[1] - self.BS_pos[1])**2)
        
        # 更新环境距离
        self.maritime_env.shore_distance = d3d
        
        # LOS判断
        is_los = self.is_los_cond(MS_pos)
        metrics.los_probability = self._prob_los(d2d, MS_pos[2])
        
        # 路径损耗
        if is_los:
            metrics.path_loss_dB = self.get_loss_los(d3d, MS_pos[2])
        else:
            metrics.path_loss_dB = self.get_loss_nlos(d3d, MS_pos[2])
        
        # 阴影衰落
        metrics.shadow_fading_dB = self.get_shadowing_db(MS_pos)
        
        # Rician K因子
        metrics.rician_k_factor_dB = MaritimeFadingModel.rician_k_factor(
            d3d / 1000, self.BS_pos[2], MS_pos[2],
            self.maritime_env.sea_state, self.fcGHz
        )
        
        # 时延参数
        metrics.rms_delay_spread_ns = MaritimeFadingModel.rms_delay_spread(
            d3d / 1000, self.BS_pos[2], MS_pos[2],
            self.maritime_env.sea_state
        )
        metrics.coherence_bandwidth_kHz = MaritimeFadingModel.coherence_bandwidth(
            metrics.rms_delay_spread_ns
        )
        
        # 多普勒参数
        metrics.doppler_spread_Hz = MaritimeFadingModel.doppler_spread(
            velocity_ms, self.fcGHz
        )
        metrics.coherence_time_ms = MaritimeFadingModel.coherence_time(
            metrics.doppler_spread_Hz
        )
        
        # 传播时延
        metrics.delay_ms = MaritimeQoSModel.propagation_delay(d3d)
        
        # 接收功率
        tx_gain = 18.0  # dBi
        rx_gain = 0.0  # dBi
        total_loss = metrics.path_loss_dB + np.abs(metrics.shadow_fading_dB)
        metrics.rssi_dBm = self.Ptx_db + tx_gain + rx_gain - total_loss
        
        # SNR
        bandwidth_hz = 20e6  # 假设20 MHz带宽
        noise_power_dbm = -174 + 10 * np.log10(bandwidth_hz) + 7  # NF = 7 dB
        metrics.snr_dB = metrics.rssi_dBm - noise_power_dbm
        
        # 误码率和丢包率
        metrics.ber = MaritimeQoSModel.snr_to_ber_qpsk(metrics.snr_dB)
        metrics.packet_loss_rate = MaritimeQoSModel.ber_to_packet_loss(metrics.ber)
        
        # 信道容量
        metrics.channel_capacity_bps = MaritimeQoSModel.snr_to_throughput(
            metrics.snr_dB, bandwidth_hz
        )
        
        return metrics
    
    def simulate_path(self, positions, times, velocity_ms=10.0):
        """
        仿真移动路径上的信道变化
        
        Args:
            positions (list): 位置列表 [[x1,y1,z1], [x2,y2,z2], ...]
            times (list): 时间列表 [t1, t2, ...] (秒)
            velocity_ms (float): 移动速度 (m/s)
            
        Returns:
            dict: 包含各种指标时间序列的字典
        """
        n_points = len(positions)
        
        results = {
            'time': times,
            'distance': [],
            'path_loss_dB': [],
            'shadow_fading_dB': [],
            'snr_dB': [],
            'rssi_dBm': [],
            'packet_loss_rate': [],
            'delay_ms': [],
            'rms_delay_spread_ns': [],
            'doppler_spread_Hz': [],
            'los_probability': [],
            'channel_capacity_mbps': []
        }
        
        for i, pos in enumerate(positions):
            metrics = self.get_channel_metrics(pos, velocity_ms)
            
            d3d = np.sqrt((pos[0] - self.BS_pos[0])**2 + 
                         (pos[1] - self.BS_pos[1])**2 +
                         (pos[2] - self.BS_pos[2])**2)
            
            results['distance'].append(d3d / 1000)  # km
            results['path_loss_dB'].append(metrics.path_loss_dB)
            results['shadow_fading_dB'].append(metrics.shadow_fading_dB)
            results['snr_dB'].append(metrics.snr_dB)
            results['rssi_dBm'].append(metrics.rssi_dBm)
            results['packet_loss_rate'].append(metrics.packet_loss_rate)
            results['delay_ms'].append(metrics.delay_ms)
            results['rms_delay_spread_ns'].append(metrics.rms_delay_spread_ns)
            results['doppler_spread_Hz'].append(metrics.doppler_spread_Hz)
            results['los_probability'].append(metrics.los_probability)
            results['channel_capacity_mbps'].append(metrics.channel_capacity_bps / 1e6)
        
        return results
    
    def save(self, path):
        """
        保存场景配置到文件
        
        Args:
            path (str): 保存目录路径
        """
        import os
        os.makedirs(path, exist_ok=True)
        
        np.savetxt(path + '/BS_position.csv', self.BS_pos, delimiter=',')
        
        params = np.array([
            self.fcGHz, self.posx_min, self.posx_max,
            self.posy_min, self.posy_max, self.grid_number, self.Ptx_db
        ])
        np.savetxt(path + '/scenario.csv', params, delimiter=',')
        
        # 保存海上环境参数
        maritime_params = np.array([
            self.maritime_env.latitude,
            self.maritime_env.longitude,
            self.maritime_env.sea_state.value,
            self.maritime_env.wave_height,
            self.maritime_env.visibility
        ])
        np.savetxt(path + '/maritime_env.csv', maritime_params, delimiter=',')


class ScenarioMaritimeL2S(ScenarioMaritime):
    """
    岸到船 (Land-to-Ship) 场景
    
    特点:
    - 基站位于岸上 (高度30-100m)
    - 移动站位于船上 (高度3-20m)
    - 典型覆盖距离: 10-70 km (取决于天线高度和功率)
    
    Reference: 
    - Li et al., "Maritime Broadband Communication," JMSE, 2021
    - TMS Maritime Solutions - 4G覆盖可达50 km
    """
    
    def __init__(self, fcGHz, posx_min, posx_max, posy_min, posy_max,
                 grid_number, bspos, Ptx_db, shadowing_enabled=True,
                 force_los=2, network_type="4G"):
        """
        构造函数
        
        默认配置适合岸基站到船舶的通信
        """
        super().__init__(
            fcGHz, posx_min, posx_max, posy_min, posy_max,
            grid_number, bspos, Ptx_db,
            shadowing_enabled, force_los,
            scenario_type="L2S", network_type=network_type
        )
        
        self.name = f"Maritime Land-to-Ship ({network_type})"
        
        # L2S特定参数
        # 岸基站通常使用高增益天线
        self.tx_antenna_gain = 18.0  # dBi
        self.rx_antenna_gain = 3.0  # dBi (船载天线)


class ScenarioMaritimeS2S(ScenarioMaritime):
    """
    船到船 (Ship-to-Ship) 场景
    
    特点:
    - 双方都在海上，天线高度相近
    - 典型覆盖距离: 5-15 km
    - 两端都可能移动
    
    Reference:
    - Wang et al., "Ship-to-ship maritime wireless channel modeling," 
      Front. Mar. Sci., 2023
    """
    
    def __init__(self, fcGHz, posx_min, posx_max, posy_min, posy_max,
                 grid_number, bspos, Ptx_db, shadowing_enabled=True,
                 force_los=2, network_type="4G"):
        """
        构造函数
        
        默认配置适合船到船通信
        """
        super().__init__(
            fcGHz, posx_min, posx_max, posy_min, posy_max,
            grid_number, bspos, Ptx_db,
            shadowing_enabled, force_los,
            scenario_type="S2S", network_type=network_type
        )
        
        self.name = f"Maritime Ship-to-Ship ({network_type})"
        
        # S2S特定参数
        # 船载天线通常增益较低
        self.tx_antenna_gain = 6.0  # dBi
        self.rx_antenna_gain = 6.0  # dBi
        
        # 调整阴影衰落参数 (S2S通常更大)
        self._sigmaShadow_LOS = 3.5
        self._sigmaShadow_NLOS = 7.0


# =============================================================================
# 测试代码
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("海上场景仿真测试 / Maritime Scenario Simulation Test")
    print("=" * 70)
    
    # 创建Land-to-Ship场景
    scenario = ScenarioMaritimeL2S(
        fcGHz=2.6,
        posx_min=0, posx_max=50000,
        posy_min=0, posy_max=50000,
        grid_number=100,
        bspos=[0, 0, 50],  # 岸基站位置
        Ptx_db=43,
        network_type="4G"
    )
    
    # 设置海上环境
    scenario.set_maritime_environment(
        sea_state=4,  # 中浪
        weather="CLEAR",
        visibility=10
    )
    
    print(f"\n场景: {scenario.name}")
    print(f"频率: {scenario.fcGHz} GHz")
    print(f"发射功率: {scenario.Ptx_db} dBm")
    print(f"基站高度: {scenario.BS_pos[2]} m")
    print(f"海况: {scenario.maritime_env.sea_state.name}")
    
    # 测试不同距离的信道质量
    print("\n【不同距离的信道质量】")
    print(f"{'距离(km)':<10} {'路径损耗(dB)':<15} {'SNR(dB)':<10} {'丢包率(%)':<12}")
    print("-" * 47)
    
    for dist_km in [1, 5, 10, 20, 30, 50]:
        MS_pos = [dist_km * 1000, 0, 5]  # 船高5m
        metrics = scenario.get_channel_metrics(MS_pos, velocity_ms=10)
        print(f"{dist_km:<10} {metrics.path_loss_dB:<15.2f} {metrics.snr_dB:<10.2f} "
              f"{metrics.packet_loss_rate*100:<12.4f}")
    
    # 测试路径仿真
    print("\n【路径仿真测试】")
    positions = [[x * 1000, 0, 5] for x in range(1, 31)]  # 1-30 km
    times = list(range(len(positions)))
    
    results = scenario.simulate_path(positions, times, velocity_ms=10)
    
    print(f"仿真点数: {len(results['distance'])}")
    print(f"距离范围: {min(results['distance']):.1f} - {max(results['distance']):.1f} km")
    print(f"SNR范围: {min(results['snr_dB']):.1f} - {max(results['snr_dB']):.1f} dB")
    print(f"丢包率范围: {min(results['packet_loss_rate'])*100:.4f}% - "
          f"{max(results['packet_loss_rate'])*100:.4f}%")
