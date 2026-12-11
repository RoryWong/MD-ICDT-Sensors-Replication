"""
海上卫星通信信道仿真模型
Maritime Satellite Communication Channel Simulation Model

用于模拟海上船舶高轨(GEO)和低轨(LEO)卫星通信的信道质量。

支持的卫星系统:
- Inmarsat (GEO, L波段)
- 天通一号 Tiantong-1 (GEO, S波段)
- Starlink (LEO, Ku/Ka波段)
- 铱星 Iridium (LEO, L波段)
- 中国星网 China SatNet (LEO, Ku/Ka波段)

主要功能:
- 路径损耗计算 (FSPL, 阴影衰落)
- 大气衰减 (雨衰, 气体衰减, 云雾衰减)
- 电离层效应 (时延, 法拉第旋转, 闪烁)
- 多普勒效应
- 衰落模型 (Loo, Lutz, 海面反射)
- 天线模型 (VSAT, 相控阵, 全向)
- 船舶运动影响

参考文献:
---------
[1] 3GPP TR 38.811 V15.4.0: Study on NR to support NTN
[2] 3GPP TR 38.821 V16.0.0: Solutions for NR NTN
[3] ITU-R P.618-14: Earth-space propagation data
[4] ITU-R P.676-13: Atmospheric gas attenuation
[5] ITU-R P.838-3: Specific rain attenuation
[6] ITU-R P.531-14: Ionospheric propagation
[7] C. Loo, IEEE Trans. Veh. Technol., 1985
[8] E. Lutz et al., IEEE Trans. Veh. Technol., 1991

使用示例:
---------
```python
from maritime_satellite_channel import (
    MaritimeSatelliteChannelSimulator,
    MaritimeEnvironment,
    SatelliteSystem
)

# 创建仿真器
simulator = MaritimeSatelliteChannelSimulator()

# 设置环境参数
env = MaritimeEnvironment(
    latitude=25.0,      # 纬度
    longitude=120.0,    # 经度
    sea_state=4,        # 海况等级
    rain_rate_mmph=5.0, # 雨强
    vessel_type="cargo_feeder"
)

# 仿真所有卫星系统
results = simulator.simulate_all_systems(env)

# 打印结果
simulator.print_summary(results)

# 仿真单个系统
starlink_result = simulator.simulate_single_system(env, SatelliteSystem.STARLINK)
```

作者: Maritime Satellite Channel Simulator
版本: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "Maritime Satellite Channel Simulator"

# 主要类和函数导出
from .channel_simulator import (
    MaritimeSatelliteChannelSimulator,
    MaritimeEnvironment,
    ChannelQualityMetrics,
    SatelliteChannelResult
)

from .satellite_systems import (
    SatelliteSystem,
    SatelliteSystemConfig,
    SatelliteOrbitType,
    get_satellite_system,
    get_all_geo_systems,
    get_all_leo_systems
)

from .constants import (
    PhysicalConstants,
    FrequencyBand,
    SEA_STATE_PARAMS,
    VESSEL_MOTION_PARAMS
)

from .geometry.satellite_geometry import (
    GeodeticPosition,
    SatelliteViewAngles,
    calculate_geo_elevation_azimuth,
    calculate_propagation_delay
)

from .propagation.path_loss import (
    calculate_fspl,
    calculate_ntn_path_loss,
    PathLossComponents
)

from .propagation.atmospheric import (
    calculate_total_atmospheric_attenuation,
    calculate_rain_attenuation_p618,
    AtmosphericAttenuation
)

from .propagation.ionospheric import (
    calculate_ionospheric_effects,
    IonosphericEffects,
    IonosphericActivityLevel
)

from .doppler.doppler_model import (
    calculate_doppler_parameters,
    calculate_leo_doppler_shift,
    DopplerParameters
)

from .fading.fading_models import (
    FadingModel,
    LooFadingModel,
    LutzFadingModel,
    create_fading_model
)

from .antenna.antenna_models import (
    AntennaType,
    AntennaParameters,
    calculate_parabolic_gain,
    calculate_pointing_loss,
    MARITIME_ANTENNA_CONFIGS
)

from .vessel.vessel_motion import (
    create_vessel_motion_model,
    VesselMotionState,
    VesselSize,
    VESSEL_TYPES
)

__all__ = [
    # 主仿真器
    "MaritimeSatelliteChannelSimulator",
    "MaritimeEnvironment",
    "ChannelQualityMetrics",
    "SatelliteChannelResult",
    
    # 卫星系统
    "SatelliteSystem",
    "SatelliteSystemConfig",
    "SatelliteOrbitType",
    "get_satellite_system",
    "get_all_geo_systems",
    "get_all_leo_systems",
    
    # 常数
    "PhysicalConstants",
    "FrequencyBand",
    "SEA_STATE_PARAMS",
    "VESSEL_MOTION_PARAMS",
    
    # 几何计算
    "GeodeticPosition",
    "SatelliteViewAngles",
    "calculate_geo_elevation_azimuth",
    "calculate_propagation_delay",
    
    # 路径损耗
    "calculate_fspl",
    "calculate_ntn_path_loss",
    "PathLossComponents",
    
    # 大气衰减
    "calculate_total_atmospheric_attenuation",
    "calculate_rain_attenuation_p618",
    "AtmosphericAttenuation",
    
    # 电离层
    "calculate_ionospheric_effects",
    "IonosphericEffects",
    "IonosphericActivityLevel",
    
    # 多普勒
    "calculate_doppler_parameters",
    "calculate_leo_doppler_shift",
    "DopplerParameters",
    
    # 衰落模型
    "FadingModel",
    "LooFadingModel",
    "LutzFadingModel",
    "create_fading_model",
    
    # 天线
    "AntennaType",
    "AntennaParameters",
    "calculate_parabolic_gain",
    "calculate_pointing_loss",
    "MARITIME_ANTENNA_CONFIGS",
    
    # 船舶运动
    "create_vessel_motion_model",
    "VesselMotionState",
    "VesselSize",
    "VESSEL_TYPES",
]
