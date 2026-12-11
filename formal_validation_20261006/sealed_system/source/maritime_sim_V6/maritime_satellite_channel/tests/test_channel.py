# -*- coding: utf-8 -*-
"""
Maritime Satellite Channel Simulation Model - Unit Tests
海事卫星通信信道仿真模型 - 单元测试

运行测试: pytest tests/test_channel.py -v
"""

import pytest
import numpy as np
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from maritime_satellite_channel import (
    MaritimeSatelliteChannelSimulator,
    MaritimeEnvironment,
    SatelliteSystem,
    SATELLITE_SYSTEMS,
)

from maritime_satellite_channel.geometry.satellite_geometry import (
    calculate_slant_range_geo,
    calculate_elevation_angle_geo,
    calculate_leo_geometry,
)

from maritime_satellite_channel.propagation.path_loss import (
    calculate_fspl,
    calculate_fspl_frequency_distance,
)

from maritime_satellite_channel.propagation.atmospheric import (
    calculate_rain_attenuation_p618,
    calculate_gaseous_attenuation,
)

from maritime_satellite_channel.propagation.ionospheric import (
    calculate_ionospheric_delay,
    calculate_faraday_rotation,
)

from maritime_satellite_channel.doppler.doppler_model import (
    calculate_orbital_velocity,
    calculate_leo_doppler_shift,
    calculate_max_doppler_shift,
)

from maritime_satellite_channel.fading.fading_models import (
    generate_rice_fading,
    generate_rayleigh_fading,
    LooFadingModel,
    LutzFadingModel,
)

from maritime_satellite_channel.antenna.antenna_models import (
    calculate_parabolic_gain,
    calculate_beamwidth,
    calculate_pointing_loss,
)

from maritime_satellite_channel.vessel.vessel_motion import (
    SinusoidalMotionModel,
    IrregularWaveMotionModel,
    calculate_antenna_pointing_error,
)


class TestSatelliteSystems:
    """卫星系统定义测试"""
    
    def test_all_systems_defined(self):
        """测试所有卫星系统都已定义"""
        expected_systems = ['INMARSAT', 'TIANTONG', 'STARLINK', 'IRIDIUM', 'CHINA_SATNET']
        for sys in expected_systems:
            assert sys in [s.name for s in SatelliteSystem]
    
    def test_satellite_parameters(self):
        """测试卫星系统参数合理性"""
        for sys_name, config in SATELLITE_SYSTEMS.items():
            # GEO卫星高度应约为35786km
            if config.orbit_type == 'GEO':
                assert 35000 < config.altitude_km < 36500
            # LEO卫星高度应在300-2000km
            elif config.orbit_type == 'LEO':
                assert 300 < config.altitude_km < 2000
            
            # 频率应为正值
            assert config.frequency_ghz > 0
            
            # 带宽应为正值
            assert config.bandwidth_mhz > 0


class TestGeometry:
    """几何计算测试"""
    
    def test_geo_slant_range(self):
        """测试GEO斜距计算"""
        # 天底点直视距离应约为35786km
        range_km = calculate_slant_range_geo(
            sub_lon_deg=0.0,
            user_lat_deg=0.0,
            user_lon_deg=0.0,
            altitude_km=35786.0
        )
        assert 35000 < range_km < 37000
        
        # 远离天底点时，斜距应增加
        range_far = calculate_slant_range_geo(
            sub_lon_deg=0.0,
            user_lat_deg=60.0,
            user_lon_deg=60.0,
            altitude_km=35786.0
        )
        assert range_far > range_km
    
    def test_geo_elevation(self):
        """测试GEO仰角计算"""
        # 天底点仰角应为90度
        el = calculate_elevation_angle_geo(
            sub_lon_deg=0.0,
            user_lat_deg=0.0,
            user_lon_deg=0.0,
            altitude_km=35786.0
        )
        assert 85 < el <= 90
        
        # 高纬度地区仰角应较低
        el_high_lat = calculate_elevation_angle_geo(
            sub_lon_deg=0.0,
            user_lat_deg=70.0,
            user_lon_deg=0.0,
            altitude_km=35786.0
        )
        assert el_high_lat < el
    
    def test_leo_geometry(self):
        """测试LEO几何计算"""
        result = calculate_leo_geometry(
            user_lat_deg=25.0,
            user_lon_deg=120.0,
            altitude_km=550.0,
            elevation_deg=45.0
        )
        assert 'slant_range_km' in result
        assert 'elevation_deg' in result
        assert result['slant_range_km'] > 0


class TestPathLoss:
    """路径损耗测试"""
    
    def test_fspl_basic(self):
        """测试基本FSPL计算"""
        # FSPL应为正值
        fspl = calculate_fspl(frequency_hz=2e9, distance_m=1000e3)
        assert fspl > 0
        
        # 距离增加，FSPL应增加
        fspl_far = calculate_fspl(frequency_hz=2e9, distance_m=2000e3)
        assert fspl_far > fspl
        
        # 频率增加，FSPL应增加
        fspl_high_freq = calculate_fspl(frequency_hz=4e9, distance_m=1000e3)
        assert fspl_high_freq > fspl
    
    def test_fspl_alternate_formula(self):
        """测试备用FSPL公式"""
        fspl1 = calculate_fspl(frequency_hz=12e9, distance_m=550e3)
        fspl2 = calculate_fspl_frequency_distance(frequency_mhz=12000, distance_km=550)
        # 两种计算方法应该给出接近的结果
        assert abs(fspl1 - fspl2) < 0.1
    
    def test_geo_path_loss(self):
        """测试GEO路径损耗范围"""
        # L波段GEO路径损耗典型值180-190dB
        fspl_geo = calculate_fspl(frequency_hz=1.5e9, distance_m=36000e3)
        assert 180 < fspl_geo < 200


class TestAtmospheric:
    """大气效应测试"""
    
    def test_rain_attenuation(self):
        """测试雨衰计算"""
        # Ku波段雨衰应显著
        rain_att = calculate_rain_attenuation_p618(
            rain_rate=10.0,
            frequency_ghz=12.0,
            elevation_deg=45.0,
            station_height_km=0.0,
            latitude=25.0
        )
        assert rain_att > 0
        
        # L波段雨衰应很小
        rain_att_l = calculate_rain_attenuation_p618(
            rain_rate=10.0,
            frequency_ghz=1.5,
            elevation_deg=45.0,
            station_height_km=0.0,
            latitude=25.0
        )
        assert rain_att_l < rain_att
    
    def test_gaseous_attenuation(self):
        """测试气体衰减"""
        gas_att = calculate_gaseous_attenuation(
            frequency_ghz=12.0,
            elevation_deg=45.0,
            temperature_c=20.0,
            pressure_hpa=1013.25,
            humidity=50.0
        )
        assert gas_att > 0


class TestIonospheric:
    """电离层效应测试"""
    
    def test_ionospheric_delay(self):
        """测试电离层时延"""
        # L波段电离层时延应显著
        delay = calculate_ionospheric_delay(
            frequency_hz=1.5e9,
            tec=20.0,
            elevation_deg=45.0
        )
        assert delay > 0
        
        # Ku波段时延应很小
        delay_ku = calculate_ionospheric_delay(
            frequency_hz=12e9,
            tec=20.0,
            elevation_deg=45.0
        )
        assert delay_ku < delay
    
    def test_faraday_rotation(self):
        """测试法拉第旋转"""
        rotation = calculate_faraday_rotation(
            frequency_hz=1.5e9,
            tec=20.0,
            magnetic_field=50e-6
        )
        # 应返回弧度值
        assert rotation > 0


class TestDoppler:
    """多普勒效应测试"""
    
    def test_orbital_velocity(self):
        """测试轨道速度计算"""
        # LEO 550km轨道速度约7.6 km/s
        v = calculate_orbital_velocity(altitude_km=550.0)
        assert 7000 < v < 8000  # m/s
        
        # 更高轨道速度应更低
        v_high = calculate_orbital_velocity(altitude_km=1000.0)
        assert v_high < v
    
    def test_leo_doppler_shift(self):
        """测试LEO多普勒频移"""
        doppler = calculate_leo_doppler_shift(
            frequency_hz=2e9,
            altitude_km=550.0,
            elevation_deg=45.0
        )
        # LEO多普勒频移典型值几十kHz
        assert abs(doppler) < 100e3  # < 100 kHz
    
    def test_max_doppler_shift(self):
        """测试最大多普勒频移"""
        max_doppler = calculate_max_doppler_shift(
            frequency_hz=2e9,
            altitude_km=550.0
        )
        # 最大多普勒发生在地平线（仰角=0）
        assert max_doppler > 0
        assert max_doppler < 60e3  # < 60 kHz for L/S band


class TestFading:
    """衰落模型测试"""
    
    def test_rice_fading(self):
        """测试莱斯衰落"""
        samples = generate_rice_fading(k_factor_dB=10.0, num_samples=1000)
        assert len(samples) == 1000
        assert np.all(samples >= 0)  # 幅度应为正
        
        # 高K因子时，样本方差应较小
        samples_high_k = generate_rice_fading(k_factor_dB=20.0, num_samples=1000)
        assert np.var(samples_high_k) < np.var(samples)
    
    def test_rayleigh_fading(self):
        """测试瑞利衰落"""
        samples = generate_rayleigh_fading(num_samples=1000)
        assert len(samples) == 1000
        assert np.all(samples >= 0)
    
    def test_loo_model(self):
        """测试Loo衰落模型"""
        model = LooFadingModel()
        samples = model.generate_time_series(duration_s=1.0, sample_rate=100)
        assert len(samples) > 0
    
    def test_lutz_model(self):
        """测试Lutz两态模型"""
        model = LutzFadingModel()
        samples, states = model.generate_time_series(duration_s=1.0, sample_rate=100)
        assert len(samples) > 0
        assert len(states) == len(samples)


class TestAntenna:
    """天线模型测试"""
    
    def test_parabolic_gain(self):
        """测试抛物面天线增益"""
        gain = calculate_parabolic_gain(diameter_m=1.0, frequency_hz=12e9)
        # 1m Ku波段天线增益约39dBi
        assert 35 < gain < 45
        
        # 更大口径增益更高
        gain_large = calculate_parabolic_gain(diameter_m=2.0, frequency_hz=12e9)
        assert gain_large > gain
    
    def test_beamwidth(self):
        """测试波束宽度"""
        bw = calculate_beamwidth(diameter_m=1.0, frequency_hz=12e9)
        # 1m Ku波段天线波束宽度约2度
        assert 1.5 < bw < 3.0
    
    def test_pointing_loss(self):
        """测试指向损耗"""
        # 无误差时损耗为0
        loss = calculate_pointing_loss(pointing_error_deg=0.0, beamwidth_deg=2.0)
        assert loss == 0.0
        
        # 误差为半功率点时损耗约3dB
        loss_3db = calculate_pointing_loss(pointing_error_deg=1.0, beamwidth_deg=2.0)
        assert 2.5 < loss_3db < 3.5


class TestVesselMotion:
    """船舶运动模型测试"""
    
    def test_sinusoidal_motion(self):
        """测试正弦运动模型"""
        model = SinusoidalMotionModel(
            roll_amplitude_deg=10.0,
            pitch_amplitude_deg=5.0,
            roll_period_s=10.0,
            pitch_period_s=8.0
        )
        state = model.get_motion_state(t=0.0)
        assert 'roll_deg' in state
        assert 'pitch_deg' in state
        assert 'yaw_deg' in state
    
    def test_irregular_wave_motion(self):
        """测试不规则波浪运动模型"""
        model = IrregularWaveMotionModel(sea_state=4)
        state = model.get_motion_state(t=0.0)
        assert 'roll_deg' in state
        assert 'pitch_deg' in state
    
    def test_pointing_error(self):
        """测试指向误差计算"""
        error = calculate_antenna_pointing_error(
            roll_deg=5.0,
            pitch_deg=3.0,
            satellite_azimuth_deg=90.0,
            satellite_elevation_deg=45.0
        )
        assert error > 0


class TestChannelSimulator:
    """信道仿真器集成测试"""
    
    def test_simulator_creation(self):
        """测试仿真器创建"""
        simulator = MaritimeSatelliteChannelSimulator()
        assert simulator is not None
    
    def test_environment_creation(self):
        """测试环境创建"""
        env = MaritimeEnvironment(
            latitude=25.0,
            longitude=120.0,
            sea_state=4
        )
        assert env.latitude == 25.0
        assert env.longitude == 120.0
        assert env.sea_state == 4
    
    def test_simulate_single_system(self):
        """测试单系统仿真"""
        simulator = MaritimeSatelliteChannelSimulator()
        env = MaritimeEnvironment(latitude=25.0, longitude=120.0, sea_state=4)
        
        result = simulator.simulate_single_system(SatelliteSystem.STARLINK, env)
        assert result is not None
        assert result.metrics is not None
        assert result.metrics.total_path_loss_dB > 0
    
    def test_simulate_all_systems(self):
        """测试全系统仿真"""
        simulator = MaritimeSatelliteChannelSimulator()
        env = MaritimeEnvironment(latitude=25.0, longitude=120.0, sea_state=4)
        
        results = simulator.simulate_all_systems(env)
        assert len(results) == 5  # 5个卫星系统
        
        for sys_name, result in results.items():
            assert result.metrics.total_path_loss_dB > 0
            assert result.metrics.propagation_delay_ms > 0
    
    def test_time_series_simulation(self):
        """测试时间序列仿真"""
        simulator = MaritimeSatelliteChannelSimulator()
        env = MaritimeEnvironment(latitude=25.0, longitude=120.0, sea_state=4)
        
        time_series = simulator.simulate_time_series(
            satellite_system=SatelliteSystem.STARLINK,
            environment=env,
            duration_s=1.0,
            sample_rate_hz=10
        )
        assert len(time_series) > 0


class TestEdgeCases:
    """边界条件测试"""
    
    def test_high_latitude(self):
        """测试高纬度地区"""
        simulator = MaritimeSatelliteChannelSimulator()
        env = MaritimeEnvironment(latitude=70.0, longitude=0.0, sea_state=4)
        
        results = simulator.simulate_all_systems(env)
        # GEO卫星在高纬度可能不可见或仰角很低
        # 但仿真应该能完成而不崩溃
        assert results is not None
    
    def test_extreme_sea_state(self):
        """测试极端海况"""
        simulator = MaritimeSatelliteChannelSimulator()
        env = MaritimeEnvironment(latitude=25.0, longitude=120.0, sea_state=9)
        
        result = simulator.simulate_single_system(SatelliteSystem.STARLINK, env)
        assert result is not None
    
    def test_heavy_rain(self):
        """测试强降雨"""
        simulator = MaritimeSatelliteChannelSimulator()
        env = MaritimeEnvironment(
            latitude=25.0, 
            longitude=120.0, 
            sea_state=4,
            rain_rate_mmph=100.0  # 暴雨
        )
        
        result = simulator.simulate_single_system(SatelliteSystem.STARLINK, env)
        # Ku波段在暴雨中应有显著衰减
        assert result.metrics.rain_attenuation_dB > 5


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
