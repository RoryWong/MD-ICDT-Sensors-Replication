"""
海上卫星通信信道仿真模型 - 主信道仿真类
Maritime Satellite Communication Channel Simulation Model - Main Channel Simulator

本模块是整个仿真系统的核心，整合所有子模块实现完整的信道仿真。

主要功能:
- 综合信道质量计算
- 多卫星系统同时仿真
- 时变信道响应生成
- 性能指标输出

参考文献:
---------
[1] 3GPP TR 38.811 V15.4.0 (2020-09)
[2] 3GPP TR 38.821 V16.0.0 (2021-03)
[3] ITU-R P.618-14 (2023)
[4] ITU-R P.676-13 (2022)
[5] ITU-R P.531-14 (2019)

作者: Maritime Satellite Channel Simulator
版本: 1.0.0
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
import json

# 导入子模块
from .constants import PhysicalConstants, SEA_STATE_PARAMS
from .satellite_systems import (
    SatelliteSystem, SatelliteSystemConfig, SatelliteOrbitType,
    SATELLITE_SYSTEMS, get_satellite_system,
    get_visible_geo_satellites, INMARSAT_POSITIONS, TIANTONG_POSITIONS
)
from .geometry.satellite_geometry import (
    GeodeticPosition, SatelliteViewAngles,
    calculate_geo_elevation_azimuth, calculate_leo_slant_range,
    calculate_propagation_delay, elevation_to_slant_range
)
from .propagation.path_loss import (
    calculate_fspl, calculate_ntn_path_loss, PathLossComponents
)
from .propagation.atmospheric import (
    calculate_total_atmospheric_attenuation, AtmosphericAttenuation
)
from .propagation.ionospheric import (
    calculate_ionospheric_effects, IonosphericEffects,
    IonosphericActivityLevel, is_ionospheric_effect_significant
)
from .doppler.doppler_model import (
    calculate_doppler_parameters, DopplerParameters,
    calculate_total_doppler, calculate_doppler_compensation
)
from .fading.fading_models import (
    FadingModel, create_fading_model, FadingSample,
    calculate_sea_reflection_multipath
)
from .antenna.antenna_models import (
    MaritimeAntennaConfig, MARITIME_ANTENNA_CONFIGS,
    calculate_effective_antenna_gain, calculate_pointing_loss
)
from .vessel.vessel_motion import (
    create_vessel_motion_model, VesselMotionState,
    calculate_antenna_pointing_error, VESSEL_TYPES
)


# =============================================================================
# 仿真输入/输出数据结构 (Input/Output Data Structures)
# =============================================================================

@dataclass
class MaritimeEnvironment:
    """
    海上环境输入参数
    
    Attributes:
        latitude: 纬度 [度] (-90 to 90)
        longitude: 经度 [度] (-180 to 180)
        sea_state: 道格拉斯海况等级 (0-9)
        rain_rate_mmph: 雨强 [mm/h]
        wind_speed_mps: 风速 [m/s]
        wave_height_m: 有效波高 [m] (可选,否则从海况推断)
        temperature_c: 气温 [°C]
        pressure_hpa: 气压 [hPa]
        hour_local: 当地时间 [小时] (0-24)
        vessel_type: 船舶类型
        vessel_speed_knots: 船速 [节]
        vessel_heading_deg: 船舶航向 [度]
    """
    latitude: float
    longitude: float
    sea_state: int = 4
    rain_rate_mmph: float = 0.0
    wind_speed_mps: float = 10.0
    wave_height_m: Optional[float] = None
    temperature_c: float = 20.0
    pressure_hpa: float = 1013.25
    hour_local: float = 12.0
    vessel_type: str = "cargo_feeder"
    vessel_speed_knots: float = 12.0
    vessel_heading_deg: float = 0.0
    
    def __post_init__(self):
        """验证和补充参数"""
        if self.wave_height_m is None:
            if self.sea_state in SEA_STATE_PARAMS:
                self.wave_height_m = SEA_STATE_PARAMS[self.sea_state].Hs_typical


@dataclass
class ChannelQualityMetrics:
    """
    信道质量指标
    
    Attributes:
        total_path_loss_dB: 总路径损耗 [dB]
        fspl_dB: 自由空间路径损耗 [dB]
        atmospheric_loss_dB: 大气衰减 [dB]
        rain_attenuation_dB: 雨衰减 [dB]
        ionospheric_delay_us: 电离层时延 [μs]
        doppler_shift_hz: 多普勒频移 [Hz]
        propagation_delay_ms: 传播时延 [ms]
        snr_dB: 信噪比估计 [dB]
        available_bandwidth_mbps: 可用带宽估计 [Mbps]
        packet_loss_rate: 丢包率估计 (0-1)
        elevation_deg: 仰角 [度]
        slant_range_km: 斜距 [km]
        link_margin_dB: 链路余量 [dB]
        fading_margin_dB: 衰落余量 [dB]
    """
    total_path_loss_dB: float
    fspl_dB: float
    atmospheric_loss_dB: float
    rain_attenuation_dB: float
    ionospheric_delay_us: float
    doppler_shift_hz: float
    propagation_delay_ms: float
    snr_dB: float
    available_bandwidth_mbps: float
    packet_loss_rate: float
    elevation_deg: float
    slant_range_km: float
    link_margin_dB: float
    fading_margin_dB: float


@dataclass
class SatelliteChannelResult:
    """
    单个卫星系统的信道仿真结果
    
    Attributes:
        satellite_system: 卫星系统名称
        is_visible: 是否可见
        metrics: 信道质量指标
        view_angles: 视角信息
        doppler: 多普勒参数
        atmospheric: 大气衰减分量
        ionospheric: 电离层效应
        timestamp: 时间戳
    """
    satellite_system: str
    is_visible: bool
    metrics: Optional[ChannelQualityMetrics] = None
    view_angles: Optional[SatelliteViewAngles] = None
    doppler: Optional[DopplerParameters] = None
    atmospheric: Optional[AtmosphericAttenuation] = None
    ionospheric: Optional[IonosphericEffects] = None
    timestamp: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        result = {
            "satellite_system": self.satellite_system,
            "is_visible": self.is_visible,
            "timestamp": self.timestamp
        }
        
        if self.metrics:
            result["metrics"] = {
                "total_path_loss_dB": round(self.metrics.total_path_loss_dB, 2),
                "fspl_dB": round(self.metrics.fspl_dB, 2),
                "atmospheric_loss_dB": round(self.metrics.atmospheric_loss_dB, 2),
                "rain_attenuation_dB": round(self.metrics.rain_attenuation_dB, 2),
                "ionospheric_delay_us": round(self.metrics.ionospheric_delay_us, 3),
                "doppler_shift_hz": round(self.metrics.doppler_shift_hz, 1),
                "propagation_delay_ms": round(self.metrics.propagation_delay_ms, 2),
                "snr_dB": round(self.metrics.snr_dB, 1),
                "available_bandwidth_mbps": round(self.metrics.available_bandwidth_mbps, 2),
                "packet_loss_rate": round(self.metrics.packet_loss_rate, 4),
                "elevation_deg": round(self.metrics.elevation_deg, 1),
                "slant_range_km": round(self.metrics.slant_range_km, 1),
                "link_margin_dB": round(self.metrics.link_margin_dB, 1),
            }
        
        if self.view_angles:
            result["view_angles"] = {
                "elevation_deg": round(self.view_angles.elevation, 1),
                "azimuth_deg": round(self.view_angles.azimuth, 1),
                "slant_range_km": round(self.view_angles.slant_range, 1)
            }
        
        return result


# =============================================================================
# 主信道仿真器类 (Main Channel Simulator)
# =============================================================================

class MaritimeSatelliteChannelSimulator:
    """
    海事卫星通信信道仿真器
    
    整合所有子模块，提供完整的信道仿真功能。
    
    使用示例:
    ```python
    # 创建仿真器
    simulator = MaritimeSatelliteChannelSimulator()
    
    # 设置环境
    env = MaritimeEnvironment(
        latitude=25.0,
        longitude=120.0,
        sea_state=4,
        rain_rate_mmph=5.0
    )
    
    # 运行仿真
    results = simulator.simulate_all_systems(env)
    
    # 获取特定系统结果
    starlink_result = simulator.simulate_single_system(
        env, SatelliteSystem.STARLINK
    )
    ```
    
    参考文献:
        - 3GPP TR 38.811 V15.4.0 (2020-09)
        - 3GPP TR 38.821 V16.0.0 (2021-03)
        - ITU-R P.618-14, P.676-13, P.531-14
    """
    
    def __init__(
        self,
        update_interval_s: float = 10.0,
        include_fading: bool = True,
        ionospheric_activity: IonosphericActivityLevel = IonosphericActivityLevel.MEDIUM,
        random_seed: Optional[int] = None
    ):
        """
        初始化仿真器
        
        Args:
            update_interval_s: 更新间隔 [秒]
            include_fading: 是否包含快衰落
            ionospheric_activity: 电离层活动等级
            random_seed: 随机数种子
        """
        self.update_interval = update_interval_s
        self.include_fading = include_fading
        self.ionospheric_activity = ionospheric_activity
        self.rng = np.random.default_rng(random_seed)
        
        # 缓存
        self._vessel_motion_models: Dict[str, Any] = {}
        self._fading_models: Dict[str, Any] = {}
        
    def simulate_single_system(
        self,
        environment: MaritimeEnvironment,
        satellite_system: SatelliteSystem
    ) -> SatelliteChannelResult:
        """
        仿真单个卫星系统
        
        Args:
            environment: 海上环境参数
            satellite_system: 卫星系统
            
        Returns:
            SatelliteChannelResult 仿真结果
        """
        # 获取卫星系统配置
        sat_config = get_satellite_system(satellite_system)
        
        # 观测者位置
        observer = GeodeticPosition(
            latitude=environment.latitude,
            longitude=environment.longitude
        )
        
        # 获取卫星位置和视角
        if sat_config.orbit_type == SatelliteOrbitType.GEO:
            # GEO卫星 - 使用最近的卫星
            view_angles = self._get_best_geo_view(observer, satellite_system)
        else:
            # LEO卫星 - 假设最佳仰角
            view_angles = self._estimate_leo_view(observer, sat_config)
        
        # 检查可见性
        if not view_angles.is_visible or view_angles.elevation < 5.0:
            return SatelliteChannelResult(
                satellite_system=sat_config.name,
                is_visible=False,
                timestamp=datetime.now().isoformat()
            )
        
        # 计算信道质量
        metrics = self._calculate_channel_metrics(
            environment, sat_config, view_angles
        )
        
        # 多普勒参数
        doppler = calculate_doppler_parameters(
            sat_config.downlink.freq_center * 1e6,
            sat_config,
            view_angles.elevation
        )
        
        # 大气衰减
        atmospheric = calculate_total_atmospheric_attenuation(
            sat_config.downlink.freq_center / 1000,  # GHz
            view_angles.elevation,
            environment.rain_rate_mmph,
            environment.latitude
        )
        
        # 电离层效应
        if is_ionospheric_effect_significant(sat_config.downlink.freq_center / 1000):
            ionospheric = calculate_ionospheric_effects(
                sat_config.downlink.freq_center * 1e6,
                view_angles.elevation,
                environment.latitude,
                environment.longitude,
                environment.hour_local,
                self.ionospheric_activity
            )
        else:
            ionospheric = None
        
        return SatelliteChannelResult(
            satellite_system=sat_config.name,
            is_visible=True,
            metrics=metrics,
            view_angles=view_angles,
            doppler=doppler,
            atmospheric=atmospheric,
            ionospheric=ionospheric,
            timestamp=datetime.now().isoformat()
        )
    
    def simulate_all_systems(
        self,
        environment: MaritimeEnvironment
    ) -> Dict[str, SatelliteChannelResult]:
        """
        仿真所有卫星系统
        
        Args:
            environment: 海上环境参数
            
        Returns:
            字典，键为系统名称，值为仿真结果
        """
        results = {}
        
        for system in SatelliteSystem:
            result = self.simulate_single_system(environment, system)
            results[system.value] = result
        
        return results
    
    def simulate_time_series(
        self,
        environment: MaritimeEnvironment,
        satellite_system: SatelliteSystem,
        duration_s: float,
        sample_rate_hz: float = 10.0
    ) -> Dict[str, np.ndarray]:
        """
        生成时变信道仿真
        
        Args:
            environment: 环境参数
            satellite_system: 卫星系统
            duration_s: 持续时间 [秒]
            sample_rate_hz: 采样率 [Hz]
            
        Returns:
            时间序列数据字典
        """
        sat_config = get_satellite_system(satellite_system)
        n_samples = int(duration_s * sample_rate_hz)
        time_step = 1.0 / sample_rate_hz
        
        # 初始化数组
        t = np.arange(n_samples) / sample_rate_hz
        total_loss = np.zeros(n_samples)
        fading = np.zeros(n_samples)
        pointing_loss = np.zeros(n_samples)
        
        # 创建运动模型
        motion_model = create_vessel_motion_model(
            environment.vessel_type,
            environment.sea_state,
            "irregular",
            seed=self.rng.integers(0, 1000000)
        )
        
        # 创建衰落模型
        fading_model = create_fading_model(
            FadingModel.LOO,
            "light_shadowing",
            seed=self.rng.integers(0, 1000000)
        )
        
        # 获取基础信道参数
        observer = GeodeticPosition(environment.latitude, environment.longitude)
        if sat_config.orbit_type == SatelliteOrbitType.GEO:
            view_angles = self._get_best_geo_view(observer, satellite_system)
        else:
            view_angles = self._estimate_leo_view(observer, sat_config)
        
        # 基础路径损耗
        base_metrics = self._calculate_channel_metrics(
            environment, sat_config, view_angles
        )
        base_loss = base_metrics.total_path_loss_dB
        
        # 获取天线配置
        antenna_config = self._get_antenna_config(satellite_system)
        beamwidth = antenna_config.parameters.beamwidth_deg if antenna_config else 10.0
        
        # 时变仿真
        for i in range(n_samples):
            # 船舶运动状态
            motion_state = motion_model.get_state(t[i])
            
            # 指向误差
            az_err, el_err = calculate_antenna_pointing_error(
                motion_state.roll_deg,
                motion_state.pitch_deg,
                view_angles.azimuth,
                view_angles.elevation,
                stabilization=(antenna_config.stabilization if antenna_config else True)
            )
            total_pointing_error = np.sqrt(az_err**2 + el_err**2)
            pointing_loss[i] = calculate_pointing_loss(total_pointing_error, beamwidth)
            
            # 衰落
            if self.include_fading:
                fade_sample = fading_model.generate_sample()
                fading[i] = -fade_sample.amplitude_dB  # 转换为损耗
            
            # 总损耗
            total_loss[i] = base_loss + pointing_loss[i] + fading[i]
        
        return {
            "time_s": t,
            "total_path_loss_dB": total_loss,
            "pointing_loss_dB": pointing_loss,
            "fading_dB": fading,
            "base_path_loss_dB": np.full(n_samples, base_loss)
        }
    
    def _get_best_geo_view(
        self,
        observer: GeodeticPosition,
        system: SatelliteSystem
    ) -> SatelliteViewAngles:
        """获取最佳GEO卫星视角"""
        if system == SatelliteSystem.INMARSAT:
            positions = INMARSAT_POSITIONS
        elif system == SatelliteSystem.TIANTONG:
            positions = TIANTONG_POSITIONS
        else:
            # 默认使用经度100°E的GEO位置
            return calculate_geo_elevation_azimuth(observer, 100.0)
        
        best_view = None
        best_elevation = -90
        
        for pos in positions:
            view = calculate_geo_elevation_azimuth(observer, pos.longitude)
            if view.is_visible and view.elevation > best_elevation:
                best_elevation = view.elevation
                best_view = view
        
        if best_view is None:
            # 返回默认值
            return SatelliteViewAngles(
                elevation=-10, azimuth=180, slant_range=40000, is_visible=False
            )
        
        return best_view
    
    def _estimate_leo_view(
        self,
        observer: GeodeticPosition,
        sat_config: SatelliteSystemConfig
    ) -> SatelliteViewAngles:
        """估算LEO卫星视角 (假设最佳可见)"""
        # 假设卫星在头顶附近
        typical_elevation = 45.0  # 典型仰角
        
        slant_range = elevation_to_slant_range(
            typical_elevation,
            sat_config.orbital_elements.altitude
        )
        
        return SatelliteViewAngles(
            elevation=typical_elevation,
            azimuth=180.0,
            slant_range=slant_range,
            is_visible=True
        )
    
    def _calculate_channel_metrics(
        self,
        environment: MaritimeEnvironment,
        sat_config: SatelliteSystemConfig,
        view_angles: SatelliteViewAngles
    ) -> ChannelQualityMetrics:
        """计算完整的信道质量指标"""
        freq_hz = sat_config.downlink.freq_center * 1e6
        freq_ghz = freq_hz / 1e9
        
        # 路径损耗 (含阴影衰落)
        path_loss = calculate_ntn_path_loss(
            view_angles.slant_range,
            freq_hz,
            view_angles.elevation,
            scenario="maritime_los",
            include_shadow_fading=True
        )
        
        # 大气衰减
        atm = calculate_total_atmospheric_attenuation(
            freq_ghz,
            view_angles.elevation,
            environment.rain_rate_mmph,
            environment.latitude
        )
        
        # 电离层时延
        if is_ionospheric_effect_significant(freq_ghz):
            iono = calculate_ionospheric_effects(
                freq_hz, view_angles.elevation,
                environment.latitude, environment.longitude,
                environment.hour_local, self.ionospheric_activity
            )
            iono_delay_us = iono.group_delay_s * 1e6
        else:
            iono_delay_us = 0.0
        
        # 多普勒
        doppler = calculate_doppler_parameters(
            freq_hz, sat_config, view_angles.elevation
        )
        
        # 传播时延
        prop_delay_ms = calculate_propagation_delay(view_angles.slant_range)
        
        # 总路径损耗 (FSPL + 阴影衰落 + 大气)
        total_loss = path_loss.total + atm.total
        
        # 附加实现损耗 (Implementation Losses)
        # 参考: ITU-R S.1432, DVB-S2 implementation guidelines
        #   - 天线指向误差: 1-3 dB (海上船体摇摆导致跟踪误差)
        #   - 极化损耗: 0.3-0.5 dB
        #   - 馈线/接头损耗: 0.5-1.0 dB
        #   - 调制解调器实现损耗: 0.5-1.0 dB
        # 海况越差, 天线指向误差越大
        pointing_loss = 1.0 + environment.sea_state * 0.3  # 1-3.7 dB
        polarization_loss = 0.3
        feeder_loss = 0.5
        modem_loss = 0.8
        implementation_loss = pointing_loss + polarization_loss + feeder_loss + modem_loss
        total_loss += implementation_loss
        
        # ================================================================
        # 链路预算 — 全链路统一参数，确保 SNR = RSSI - Noise 严格成立
        # ================================================================
        
        # 1. 接收功率 (这就是 RSSI 的物理量)
        rx_power_dbw = sat_config.downlink.satellite_eirp - total_loss + \
                       sat_config.terminal.antenna_gain
        
        # 2. 单用户信道带宽 (所有后续计算都基于此同一值)
        #    这个值同时决定: 噪声功率 → SNR → 频谱效率 → 吞吐量
        #    不同系统的单用户带宽差异极大:
        #      GEO L-band (Inmarsat FB): ~200 kHz/channel
        #      GEO S-band (Tiantong):    ~30 kHz/channel
        #      LEO Ku/Ka (Starlink):     ~50 MHz/terminal (时频复用后分配)
        #      LEO L-band (Iridium):     ~41.67 kHz/channel
        if sat_config.orbit_type == SatelliteOrbitType.GEO:
            if sat_config.downlink.bandwidth <= 50:
                single_user_bw_mhz = 0.2
            else:
                single_user_bw_mhz = 1.0
        else:
            if sat_config.downlink.bandwidth >= 500:
                single_user_bw_mhz = 50.0  # Starlink 单终端实际分配
            else:
                single_user_bw_mhz = min(sat_config.downlink.bandwidth, 0.05)
        
        # 3. 噪声功率 (统一单位: dBW)
        #    kT₀ = -228.6 dBW/K/Hz, at T₀=290K: kT₀B = -204 dBW/Hz
        #    注意: -174 dBm/Hz = -204 dBW/Hz, 因为 rx_power 是 dBW,
        #    噪声也必须用 dBW 才能直接相减得到正确 SNR
        noise_bw_hz = single_user_bw_mhz * 1e6
        noise_power_dbw = -204 + 10 * np.log10(noise_bw_hz) + sat_config.terminal.noise_figure
        
        # 4. SNR = Rx(dBW) - Noise(dBW), 单位自洽
        snr_db = rx_power_dbw - noise_power_dbw
        
        # 验证: RSSI(dBm) - Noise(dBm) = SNR(dB) 恒等式
        # rx_power_dbw + 30 - (noise_power_dbw + 30) = snr_db ✓
        
        # 5. 链路余量
        required_snr = 10.0
        link_margin = snr_db - required_snr
        
        # 6. 吞吐量 = BW × min(SE, SE_cap) × efficiency
        #    使用同一个 single_user_bw_mhz，确保与 SNR 自洽
        if snr_db > 0:
            raw_se = np.log2(1 + 10**(snr_db/10))
            spectral_efficiency = min(raw_se, 7.5)
            available_bw_mbps = single_user_bw_mhz * spectral_efficiency * 0.7
        else:
            available_bw_mbps = 0.0
        
        # 单终端吞吐量硬上限 (基于各系统实际规格)
        TERMINAL_MAX_TPUT = {
            SatelliteOrbitType.LEO: 220.0,
            SatelliteOrbitType.GEO: 0.5,
        }
        max_tput = TERMINAL_MAX_TPUT.get(sat_config.orbit_type, 100.0)
        if sat_config.downlink.bandwidth < 1.0:
            max_tput = min(max_tput, 0.7)
        available_bw_mbps = min(available_bw_mbps, max_tput)
        
        # 丢包率估算 (简化模型)
        if link_margin > 5:
            packet_loss = 0.001
        elif link_margin > 0:
            packet_loss = 0.01 * (5 - link_margin) / 5
        else:
            packet_loss = 0.1 + 0.1 * abs(link_margin)
        packet_loss = min(packet_loss, 1.0)
        
        # 衰落余量
        fading_margin = 3.0 + environment.sea_state * 0.5  # 海况越差余量越大
        
        return ChannelQualityMetrics(
            total_path_loss_dB=total_loss,
            fspl_dB=path_loss.fspl,
            atmospheric_loss_dB=atm.total,
            rain_attenuation_dB=atm.rain,
            ionospheric_delay_us=iono_delay_us,
            doppler_shift_hz=doppler.frequency_shift_hz,
            propagation_delay_ms=prop_delay_ms,
            snr_dB=snr_db,
            available_bandwidth_mbps=available_bw_mbps,
            packet_loss_rate=packet_loss,
            elevation_deg=view_angles.elevation,
            slant_range_km=view_angles.slant_range,
            link_margin_dB=link_margin,
            fading_margin_dB=fading_margin
        )
    
    def _get_antenna_config(
        self,
        satellite_system: SatelliteSystem
    ) -> Optional[MaritimeAntennaConfig]:
        """获取对应的天线配置"""
        antenna_mapping = {
            SatelliteSystem.INMARSAT: "inmarsat_fb500",
            SatelliteSystem.TIANTONG: "tiantong_maritime",
            SatelliteSystem.STARLINK: "starlink_maritime",
            SatelliteSystem.IRIDIUM: "iridium_handheld",
            SatelliteSystem.CHINA_SATNET: "starlink_maritime",  # 假设相似配置
        }
        
        antenna_name = antenna_mapping.get(satellite_system)
        if antenna_name and antenna_name in MARITIME_ANTENNA_CONFIGS:
            return MARITIME_ANTENNA_CONFIGS[antenna_name]
        return None
    
    def export_results(
        self,
        results: Dict[str, SatelliteChannelResult],
        filename: str
    ):
        """导出结果到JSON文件"""
        export_data = {
            system_name: result.to_dict()
            for system_name, result in results.items()
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
    
    def print_summary(
        self,
        results: Dict[str, SatelliteChannelResult]
    ):
        """打印仿真结果摘要"""
        print("\n" + "="*70)
        print("海事卫星通信信道仿真结果摘要")
        print("Maritime Satellite Channel Simulation Summary")
        print("="*70)
        
        for system_name, result in results.items():
            print(f"\n【{result.satellite_system}】")
            print("-" * 40)
            
            if not result.is_visible:
                print("  状态: 不可见 (仰角过低或无覆盖)")
                continue
            
            if result.metrics:
                m = result.metrics
                print(f"  仰角: {m.elevation_deg:.1f}°")
                print(f"  斜距: {m.slant_range_km:.0f} km")
                print(f"  总路径损耗: {m.total_path_loss_dB:.1f} dB")
                print(f"  大气衰减: {m.atmospheric_loss_dB:.2f} dB")
                print(f"  雨衰: {m.rain_attenuation_dB:.2f} dB")
                print(f"  传播时延: {m.propagation_delay_ms:.1f} ms")
                print(f"  多普勒频移: {m.doppler_shift_hz:.0f} Hz")
                print(f"  估计SNR: {m.snr_dB:.1f} dB")
                print(f"  估计带宽: {m.available_bandwidth_mbps:.1f} Mbps")
                print(f"  链路余量: {m.link_margin_dB:.1f} dB")
        
        print("\n" + "="*70)

# ========== Adapter compatibility wrapper ==========
def simulate(env, **kwargs):
    """
    Adapter wrapper to unify SAT channel call signature.
    Supports both MaritimeEnvironment objects and dictionaries.
    
    仿真所有卫星系统（GEO和LEO），分别返回LEO和GEO的最佳结果。
    
    支持的卫星系统:
    - GEO: Inmarsat, Tiantong (天通一号)
    - LEO: Starlink, Iridium (铱星), ChinaSatNet (中国星网)
    
    Returns:
        字典包含 'LEO' 和 'GEO' 两个key，每个都包含该类型的最佳系统结果
    """
    from .satellite_systems import SatelliteSystem
    
    # 如果是字典，转换为 MaritimeEnvironment 对象
    if isinstance(env, dict):
        env_obj = MaritimeEnvironment(
            latitude=env.get('lat', 25.0),
            longitude=env.get('lon', 120.0),
            sea_state=env.get('sea_douglas', 4),
            wave_height_m=env.get('sea_hs_m'),
            wind_speed_mps=env.get('wind_m_s', 10.0),
            vessel_speed_knots=env.get('speed_kn', 12.0),
            vessel_heading_deg=env.get('heading_deg', 0.0),
        )
    else:
        env_obj = env
    
    # 创建仿真器
    simulator = MaritimeSatelliteChannelSimulator()
    
    try:
        # 仿真所有卫星系统
        all_results = simulator.simulate_all_systems(env_obj)
        
        # 定义LEO和GEO系统列表
        LEO_SYSTEMS = ['Starlink', 'Iridium', 'ChinaSatNet']
        GEO_SYSTEMS = ['Inmarsat', 'Tiantong']
        
        # 分别找出LEO和GEO的最佳系统
        best_leo = None
        best_leo_tput = -float('inf')  # 选吞吐量最高的 (对 RL 更有意义)
        best_geo = None
        best_geo_tput = -float('inf')
        
        for system_name, result in all_results.items():
            if result.is_visible and result.metrics:
                snr = result.metrics.snr_dB
                
                # 检查是LEO还是GEO
                if system_name in LEO_SYSTEMS and result.metrics and \
                   result.metrics.available_bandwidth_mbps > best_leo_tput:
                    best_leo_tput = result.metrics.available_bandwidth_mbps
                    best_leo = result
                elif system_name in GEO_SYSTEMS and result.metrics and \
                   result.metrics.available_bandwidth_mbps > best_geo_tput:
                    best_geo_tput = result.metrics.available_bandwidth_mbps
                    best_geo = result
        
        # 构建返回结果
        result_dict = {}
        
        # LEO结果
        if best_leo and best_leo.metrics:
            m = best_leo.metrics
            # RSSI: 使用实际选中的 LEO 系统参数 (不是硬编码 Starlink)
            _leo_cfg = None
            for _ls in [SatelliteSystem.STARLINK, SatelliteSystem.IRIDIUM, 
                        SatelliteSystem.CHINA_SATNET]:
                _lc = get_satellite_system(_ls)
                if _lc.name == best_leo.satellite_system:
                    _leo_cfg = _lc
                    break
            if _leo_cfg is None:
                _leo_cfg = get_satellite_system(SatelliteSystem.STARLINK)
            _leo_rssi = (_leo_cfg.downlink.satellite_eirp - m.total_path_loss_dB
                         + _leo_cfg.terminal.antenna_gain + 30)
            result_dict['LEO'] = {
                'snr_db': m.snr_dB,
                'rssi_dbm': _leo_rssi,
                'throughput_mbps': m.available_bandwidth_mbps,
                # LEO 端到端延迟 = 4×传播延迟 + 地面处理/路由(~15ms)
                # 完整路径: ship→sat(1跳) + sat→ground_station(1跳) 
                #          + ground_station→sat(1跳) + sat→ship(1跳) = 4×单程传播
                # 地面段: 路由+处理+排队 ≈ 15ms
                # 参考: Starlink 实测 RTT 25-60ms (SIGCOMM 2022, median ~45ms)
                # @45°仰角: 2.5ms×4 + 15ms = 25ms (合理)
                'latency_ms': m.propagation_delay_ms * 4 + 15,
                'doppler_hz': m.doppler_shift_hz,
                'path_loss_db': m.total_path_loss_dB,
                'elevation_deg': m.elevation_deg,
                'packet_loss_rate': m.packet_loss_rate,
                'availability': True,
                'system_name': best_leo.satellite_system
            }
        else:
            # 无可用LEO系统
            result_dict['LEO'] = {
                'snr_db': -10,
                'rssi_dbm': -120,
                'throughput_mbps': 0,
                'latency_ms': 3,  # LEO典型延迟
                'doppler_hz': 0,
                'path_loss_db': 200,
                'elevation_deg': 0,
                'packet_loss_rate': 1.0,
                'availability': False,
                'system_name': 'NONE'
            }
        
        # GEO结果
        if best_geo and best_geo.metrics:
            m = best_geo.metrics
            # RSSI = 接收功率 (找到实际使用的 GEO 系统)
            _geo_system = SatelliteSystem.INMARSAT
            for _gs in [SatelliteSystem.INMARSAT, SatelliteSystem.TIANTONG]:
                _gc = get_satellite_system(_gs)
                if _gc.name == best_geo.satellite_system:
                    _geo_system = _gs
                    break
            _geo_cfg = get_satellite_system(_geo_system)
            _geo_rssi = (_geo_cfg.downlink.satellite_eirp - m.total_path_loss_dB
                         + _geo_cfg.terminal.antenna_gain + 30)
            result_dict['GEO'] = {
                'snr_db': m.snr_dB,
                'rssi_dbm': _geo_rssi,
                'throughput_mbps': m.available_bandwidth_mbps,
                # GEO 端到端延迟 = 2×传播延迟 + 地面处理(~40ms) + 协议开销(~20ms)
                # 参考: Via Satellite, GEO 往返 ~540ms; satsig.net ~480-560ms
                'latency_ms': m.propagation_delay_ms * 2 + 60,
                'doppler_hz': m.doppler_shift_hz,
                'path_loss_db': m.total_path_loss_dB,
                'elevation_deg': m.elevation_deg,
                'packet_loss_rate': m.packet_loss_rate,
                'availability': True,
                'system_name': best_geo.satellite_system
            }
        else:
            # 无可用GEO系统
            result_dict['GEO'] = {
                'snr_db': -10,
                'rssi_dbm': -120,
                'throughput_mbps': 0,
                'latency_ms': 260,  # GEO典型延迟
                'doppler_hz': 0,
                'path_loss_db': 200,
                'elevation_deg': 0,
                'packet_loss_rate': 1.0,
                'availability': False,
                'system_name': 'NONE'
            }
        
        return result_dict
            
    except Exception as e:
        # 如果仿真失败，返回默认值
        return {
            'LEO': {
                'snr_db': -10,
                'rssi_dbm': -120,
                'throughput_mbps': 0,
                'latency_ms': 3,
                'availability': False,
                'error': str(e)
            },
            'GEO': {
                'snr_db': -10,
                'rssi_dbm': -120,
                'throughput_mbps': 0,
                'latency_ms': 260,
                'availability': False,
                'error': str(e)
            }
        }

