#!/usr/bin/env python3
"""
Maritime Continuous Simulator + Multi-Channel Orchestrator (Single-Ship)
海上连续仿真器 + 多信道编排器（单船版）

功能:
 - 生成连续船舶轨迹（近海偏向，随机性）
 - 生成海况状态
 - 计算海岸/基站距离（平滑处理）
 - 调用信道适配器（用户模块）或回退到代理模型
 - 输出统一CSV行，适合DRL训练

修复内容 (v2.0):
 - ✅ 完整航程逻辑：DEPARTING → OUTBOUND → CRUISING → INBOUND → ARRIVING
 - ✅ 自动返航：到达目的地后自动转向返航
 - ✅ 多航次循环：支持连续多个往返航程
 - ✅ 距离由近及远再由远到近的完整模拟
 - ✅ 靠港停留时间模拟

Usage:
    python maritime_continuous_simulator.py --duration 3600 --step 2 --csv trace.csv --seed 42
    python maritime_continuous_simulator.py --duration 7200 --voyages 3 --csv multi_voyage.csv

Notes:
 - The script will try to import your local modules:
     maritime_4G5G.src.maritime_channel
     maritime_Lora.lora_maritime_sim.simulator
     maritime_VHF.vhf_maritime_sim.simulator
     maritime_satellite_channel.channel_simulator
   If those modules exist and expose a `simulate(env, **kwargs)` function (module-level),
   they will be used. Otherwise the script uses proxy channel models so data is always produced.

Author: Maritime Communication Research
Version: 2.0.0
Date: 2025-01-09
"""
from __future__ import annotations
import math
import time
import csv
import random
import importlib
from pathlib import Path
from typing import Any, Dict, Optional, List, Tuple
from dataclasses import dataclass, field
import argparse

# Optional dependency for numerical helpers
try:
    import numpy as np
except Exception:
    np = None


# =============================================================================
# 工具函数 / Utilities
# =============================================================================

def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Haversine公式计算两点间球面距离
    
    Args:
        lat1, lon1: 第一点经纬度（度）
        lat2, lon2: 第二点经纬度（度）
    
    Returns:
        距离（米）
    """
    R = 6371000.0  # 地球半径（米）
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2.0)**2
    return 2 * R * math.asin(math.sqrt(a))


def dest_point(lat: float, lon: float, bearing_deg: float, distance_m: float) -> Tuple[float, float]:
    """
    根据起点、方位角和距离计算目标点坐标
    
    Args:
        lat, lon: 起点经纬度（度）
        bearing_deg: 方位角（度，正北为0）
        distance_m: 距离（米）
    
    Returns:
        (目标点纬度, 目标点经度)
    """
    R = 6371000.0
    br = math.radians(bearing_deg)
    phi1 = math.radians(lat)
    lambda1 = math.radians(lon)
    dr = distance_m / R
    
    phi2 = math.asin(math.sin(phi1)*math.cos(dr) + math.cos(phi1)*math.sin(dr)*math.cos(br))
    lambda2 = lambda1 + math.atan2(math.sin(br)*math.sin(dr)*math.cos(phi1), 
                                    math.cos(dr) - math.sin(phi1)*math.sin(phi2))
    return math.degrees(phi2), math.degrees(lambda2)


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    计算从点1到点2的方位角
    
    Args:
        lat1, lon1: 起点经纬度
        lat2, lon2: 终点经纬度
    
    Returns:
        方位角（度，0-360）
    """
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    lam1 = math.radians(lon1)
    lam2 = math.radians(lon2)
    y = math.sin(lam2 - lam1) * math.cos(phi2)
    x = math.cos(phi1)*math.sin(phi2) - math.sin(phi1)*math.cos(phi2)*math.cos(lam2 - lam1)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def knots_to_ms(knots: float) -> float:
    """节转米/秒"""
    return knots * 0.514444


def ms_to_knots(ms: float) -> float:
    """米/秒转节"""
    return ms / 0.514444


# =============================================================================
# 海况模型 / Sea State Model
# =============================================================================

@dataclass
class SeaStateModel:
    """
    海况状态模型
    
    模拟海况的缓慢随机变化，包括波高、风速和Douglas等级
    """
    seed: Optional[int] = None
    h_s: float = 1.5        # 有效波高（米）
    douglas: int = 3        # Douglas海况等级
    wind_speed: float = 8.0 # 风速（m/s）
    
    # 变化率参数
    wave_change_rate: float = 0.02    # 波高变化率
    wind_change_rate: float = 0.2     # 风速变化率
    
    def __post_init__(self):
        if self.seed is not None:
            random.seed(self.seed)
    
    def step(self, dt_s: float):
        """
        推进一个时间步
        
        海况参数缓慢随机游走，符合真实海洋环境特征
        """
        # 波高缓慢变化（随机游走）
        self.h_s += random.uniform(-self.wave_change_rate, self.wave_change_rate) * (dt_s / 2.0)
        self.h_s = max(0.1, min(8.0, self.h_s))  # 限制范围0.1-8米
        
        # 风速与波高相关变化
        self.wind_speed += random.uniform(-self.wind_change_rate, self.wind_change_rate) * (dt_s / 2.0)
        self.wind_speed = max(0.0, min(35.0, self.wind_speed))  # 限制范围0-35 m/s
        
        # 根据波高计算Douglas等级 (WMO标准)
        self._update_douglas()
    
    def _update_douglas(self):
        """根据有效波高更新Douglas海况等级"""
        if self.h_s < 0.1:
            self.douglas = 0    # 平静如镜
        elif self.h_s < 0.5:
            self.douglas = 2    # 光滑
        elif self.h_s < 1.25:
            self.douglas = 3    # 轻浪
        elif self.h_s < 2.5:
            self.douglas = 4    # 中浪
        elif self.h_s < 4.0:
            self.douglas = 5    # 大浪
        elif self.h_s < 6.0:
            self.douglas = 6    # 巨浪
        elif self.h_s < 9.0:
            self.douglas = 7    # 狂浪
        else:
            self.douglas = 8    # 狂涛
    
    def set_conditions(self, h_s: float = None, wind_speed: float = None):
        """手动设置海况条件"""
        if h_s is not None:
            self.h_s = h_s
            self._update_douglas()
        if wind_speed is not None:
            self.wind_speed = wind_speed


# =============================================================================
# 船舶状态和动力学 / Vessel State and Dynamics
# =============================================================================

@dataclass
class VesselState:
    """
    船舶状态数据类
    """
    time_s: float = 0.0              # 仿真时间（秒）
    lat: float = 31.2304             # 纬度
    lon: float = 121.4737            # 经度
    speed_kn: float = 0.0            # 航速（节）
    heading_deg: float = 180.0       # 航向（度）
    phase: str = "DEPARTING"         # 航行阶段
    voyage_number: int = 1           # 当前航次编号
    distance_to_dest: float = 0.0    # 到目的地距离（米）
    
    # 距离信息（由外部计算填充）
    distance_to_bs_m: Optional[float] = None
    distance_to_shore_m: Optional[float] = None
    bs_dynamic_active: Optional[bool] = None
    
    # 港口停留状态
    port_dwell_remaining_s: float = 0.0  # 港口剩余停留时间


class VesselDynamics:
    """
    船舶动力学模型
    
    实现完整的航程循环：
    DEPARTING（离港加速）→ OUTBOUND（驶向外海）→ CRUISING（巡航）
    → INBOUND（返航接近）→ ARRIVING（减速靠港）→ PORT_DWELL（港口停留）
    → DEPARTING（新航次）
    
    特点：
    - 距离连续变化（基于速度积分）
    - 航速物理合理（加速/减速过程）
    - 支持多航次循环
    - 近海走廊控制
    """
    
    # 航行阶段定义
    PHASES = ["DEPARTING", "OUTBOUND", "CRUISING", "INBOUND", "ARRIVING", "PORT_DWELL"]
    
    def __init__(
        self, 
        start_port: Optional[Tuple[float, float]] = None, 
        dest_port: Optional[Tuple[float, float]] = None,
        seed: Optional[int] = None,
        cruise_speed_kn: float = 14.0,
        max_voyages: int = 0  # 0表示无限循环
    ):
        """
        初始化船舶动力学
        
        Args:
            start_port: 起始港口坐标 (lat, lon)，默认上海
            dest_port: 目的港口坐标 (lat, lon)，默认宁波
            seed: 随机种子
            cruise_speed_kn: 巡航速度（节）
            max_voyages: 最大航次数，0表示无限
        """
        self.seed = seed
        if seed is not None:
            random.seed(seed)
        
        # 港口坐标
        if start_port is None:
            start_port = (31.2304, 121.4737)  # 上海港
        if dest_port is None:
            dest_port = (29.8667, 121.5440)   # 宁波港
        
        self.home_port = start_port
        self.dest_port = dest_port
        self.current_origin = start_port
        self.current_destination = dest_port
        
        # 初始化船舶状态
        self.state = VesselState(
            lat=start_port[0],
            lon=start_port[1],
            speed_kn=0.0,
            heading_deg=bearing_deg(start_port[0], start_port[1], dest_port[0], dest_port[1]),
            phase="DEPARTING",
            voyage_number=1
        )
        
        # 动力学参数
        self.cruise_speed_kn = cruise_speed_kn
        self.acceleration_kn_per_s = 0.8      # 加速率（节/秒）
        self.deceleration_kn_per_s = 1.0      # 减速率（节/秒）
        self.min_speed_kn = 2.0               # 最低航行速度
        self.port_dwell_time_s = 300.0        # 港口停留时间（秒）
        
        # 阶段切换距离阈值（适合近海短途航行）
        self.outbound_threshold_m = 8000      # 离港8km后进入外海
        self.cruising_threshold_m = 15000     # 离岸15km后进入巡航
        self.inbound_threshold_m = 20000      # 距目的地20km开始准备
        self.arrival_threshold_m = 5000       # 距目的地5km开始靠港
        self.dock_threshold_m = 500           # 距目的地500m视为靠港
        
        # 航次控制
        self.max_voyages = max_voyages
        self.completed_voyages = 0
        self.voyage_complete = False
    
    def _distance_to_destination(self) -> float:
        """计算到当前目的地的距离"""
        return haversine_m(
            self.state.lat, self.state.lon,
            self.current_destination[0], self.current_destination[1]
        )
    
    def _distance_from_origin(self) -> float:
        """计算离开当前起点的距离"""
        return haversine_m(
            self.state.lat, self.state.lon,
            self.current_origin[0], self.current_origin[1]
        )
    
    def _update_heading_to_destination(self):
        """更新航向指向目的地"""
        self.state.heading_deg = bearing_deg(
            self.state.lat, self.state.lon,
            self.current_destination[0], self.current_destination[1]
        )
    
    def _swap_ports(self):
        """交换起点和终点（返航）"""
        self.current_origin, self.current_destination = self.current_destination, self.current_origin
    
    def step(self, dt_s: float) -> VesselState:
        """
        推进一个时间步
        
        Args:
            dt_s: 时间步长（秒）
        
        Returns:
            更新后的船舶状态
        """
        s = self.state
        
        # 检查是否已完成所有航次
        if self.voyage_complete:
            return s
        
        # 根据当前阶段处理
        if s.phase == "PORT_DWELL":
            self._handle_port_dwell(dt_s)
        elif s.phase == "DEPARTING":
            self._handle_departing(dt_s)
        elif s.phase == "OUTBOUND":
            self._handle_outbound(dt_s)
        elif s.phase == "CRUISING":
            self._handle_cruising(dt_s)
        elif s.phase == "INBOUND":
            self._handle_inbound(dt_s)
        elif s.phase == "ARRIVING":
            self._handle_arriving(dt_s)
        
        # 更新位置（除非在港口停留）
        if s.phase != "PORT_DWELL":
            self._update_position(dt_s)
        
        # 更新时间和到目的地距离
        s.time_s += dt_s
        s.distance_to_dest = self._distance_to_destination()
        
        return s
    
    def _handle_port_dwell(self, dt_s: float):
        """处理港口停留阶段"""
        s = self.state
        s.speed_kn = 0.0
        s.port_dwell_remaining_s -= dt_s
        
        if s.port_dwell_remaining_s <= 0:
            # 停留结束，准备出发
            self._swap_ports()
            self._update_heading_to_destination()
            s.phase = "DEPARTING"
            s.voyage_number += 1
            
            # 检查是否达到最大航次
            if self.max_voyages > 0 and s.voyage_number > self.max_voyages:
                self.voyage_complete = True
                print(f"[INFO] 已完成 {self.completed_voyages} 个完整航次，仿真结束")
    
    def _handle_departing(self, dt_s: float):
        """处理离港加速阶段"""
        s = self.state
        
        # 加速
        s.speed_kn = min(
            self.cruise_speed_kn * 0.6,  # 离港最高60%巡航速度
            s.speed_kn + self.acceleration_kn_per_s * dt_s
        )
        
        # 微调航向（模拟离港机动）
        s.heading_deg = (s.heading_deg + random.uniform(-0.3, 0.3)) % 360.0
        
        # 离港足够远后转入OUTBOUND
        if self._distance_from_origin() > self.outbound_threshold_m:
            s.phase = "OUTBOUND"
            print(f"[航次{s.voyage_number}] 离港完成，进入外海航行阶段")
    
    def _handle_outbound(self, dt_s: float):
        """处理外海航行阶段（加速至巡航）"""
        s = self.state
        
        # 继续加速到巡航速度
        s.speed_kn = min(
            self.cruise_speed_kn,
            s.speed_kn + self.acceleration_kn_per_s * 0.5 * dt_s
        )
        
        # 航向微调
        target_heading = bearing_deg(s.lat, s.lon, 
                                     self.current_destination[0], self.current_destination[1])
        heading_diff = (target_heading - s.heading_deg + 180) % 360 - 180
        s.heading_deg = (s.heading_deg + heading_diff * 0.1 + random.uniform(-0.5, 0.5)) % 360.0
        
        # 离岸足够远后转入CRUISING
        dist_to_dest = self._distance_to_destination()
        if self._distance_from_origin() > self.cruising_threshold_m and dist_to_dest > self.inbound_threshold_m:
            s.phase = "CRUISING"
            print(f"[航次{s.voyage_number}] 进入巡航阶段，距目的地 {dist_to_dest/1000:.1f} km")
    
    def _handle_cruising(self, dt_s: float):
        """处理巡航阶段"""
        s = self.state
        
        # 维持巡航速度（小幅波动）
        s.speed_kn = self.cruise_speed_kn + random.uniform(-0.5, 0.5)
        
        # 航向微调，保持大致朝向目的地
        target_heading = bearing_deg(s.lat, s.lon,
                                     self.current_destination[0], self.current_destination[1])
        heading_diff = (target_heading - s.heading_deg + 180) % 360 - 180
        s.heading_deg = (s.heading_deg + heading_diff * 0.05 + random.uniform(-0.2, 0.2)) % 360.0
        
        # 接近目的地后转入INBOUND
        dist_to_dest = self._distance_to_destination()
        if dist_to_dest < self.inbound_threshold_m:
            s.phase = "INBOUND"
            print(f"[航次{s.voyage_number}] 接近目的地，进入减速航行阶段，距离 {dist_to_dest/1000:.1f} km")
    
    def _handle_inbound(self, dt_s: float):
        """处理返航接近阶段（逐渐减速）"""
        s = self.state
        dist_to_dest = self._distance_to_destination()
        
        # 根据距离动态调整目标速度
        speed_factor = min(1.0, dist_to_dest / self.inbound_threshold_m)
        target_speed = max(self.min_speed_kn * 2, self.cruise_speed_kn * speed_factor)
        
        # 平滑调整速度
        if s.speed_kn > target_speed:
            s.speed_kn = max(target_speed, s.speed_kn - self.deceleration_kn_per_s * 0.5 * dt_s)
        
        # 精确航向控制
        target_heading = bearing_deg(s.lat, s.lon,
                                     self.current_destination[0], self.current_destination[1])
        heading_diff = (target_heading - s.heading_deg + 180) % 360 - 180
        s.heading_deg = (s.heading_deg + heading_diff * 0.15) % 360.0
        
        # 接近港口后转入ARRIVING
        if dist_to_dest < self.arrival_threshold_m:
            s.phase = "ARRIVING"
            print(f"[航次{s.voyage_number}] 即将抵达，进入靠港阶段")
    
    def _handle_arriving(self, dt_s: float):
        """处理靠港减速阶段"""
        s = self.state
        dist_to_dest = self._distance_to_destination()
        
        # 持续减速
        s.speed_kn = max(self.min_speed_kn, s.speed_kn - self.deceleration_kn_per_s * dt_s)
        
        # 精确航向
        target_heading = bearing_deg(s.lat, s.lon,
                                     self.current_destination[0], self.current_destination[1])
        s.heading_deg = target_heading
        
        # 到达港口
        if dist_to_dest < self.dock_threshold_m or s.speed_kn <= self.min_speed_kn:
            # 停靠到港口位置
            s.lat = self.current_destination[0]
            s.lon = self.current_destination[1]
            s.speed_kn = 0.0
            s.phase = "PORT_DWELL"
            s.port_dwell_remaining_s = self.port_dwell_time_s
            self.completed_voyages += 0.5  # 单程计0.5，往返计1
            
            port_name = "目的港" if self.current_destination == self.dest_port else "起始港"
            print(f"[航次{s.voyage_number}] 已抵达{port_name}，停留 {self.port_dwell_time_s:.0f} 秒")
    
    def _update_position(self, dt_s: float):
        """根据速度和航向更新位置"""
        s = self.state
        if s.speed_kn > 0:
            speed_ms = knots_to_ms(s.speed_kn)
            distance_m = speed_ms * dt_s
            new_lat, new_lon = dest_point(s.lat, s.lon, s.heading_deg, distance_m)
            s.lat = new_lat
            s.lon = new_lon


# =============================================================================
# 距离计算辅助 / Distance Calculation Helpers
# =============================================================================

# 东海海岸线简化多边形（从上海到宁波）
COASTLINE_POLYLINE: List[Tuple[float, float]] = [
    (31.6, 121.0), (31.4, 121.2), (31.3, 121.3), (31.1, 121.4),
    (30.9, 121.6), (30.7, 121.65), (30.5, 121.7), (30.3, 121.65),
    (30.2, 121.6), (30.0, 121.55), (29.9, 121.5), (29.7, 121.4)
]

# 岸基基站坐标
BASE_STATIONS: List[Tuple[float, float]] = [
    (31.35, 121.55),   # 上海外高桥
    (31.10, 121.70),   # 洋山港区域
    (30.60, 121.75),   # 舟山北部
    (30.20, 121.60),   # 舟山本岛
    (29.90, 121.55),   # 宁波北仑
]


def project_point_to_polyline(lat: float, lon: float, polyline: List[Tuple[float, float]]) -> Tuple[float, float, float]:
    """
    计算点到折线的最短距离
    
    Returns:
        (最短距离, 最近点纬度, 最近点经度)
    """
    best = (float("inf"), polyline[0][0], polyline[0][1])
    for (plat, plon) in polyline:
        d = haversine_m(lat, lon, plat, plon)
        if d < best[0]:
            best = (d, plat, plon)
    return best


def nearest_base_station(lat: float, lon: float, bs_list: List[Tuple[float, float]]) -> Tuple[float, float, float]:
    """
    找到最近的基站
    
    Returns:
        (距离, 基站纬度, 基站经度)
    """
    best = (float("inf"), bs_list[0][0], bs_list[0][1])
    for (b_lat, b_lon) in bs_list:
        d = haversine_m(lat, lon, b_lat, b_lon)
        if d < best[0]:
            best = (d, b_lat, b_lon)
    return best


# =============================================================================
# 平滑器和走廊控制 / Smoother and Corridor Control
# =============================================================================

class ExponentialSmoother:
    """指数平滑器，用于距离值的平滑处理"""
    
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
        self.value = None
    
    def update(self, new_v: float) -> float:
        if new_v is None:
            return self.value
        if self.value is None:
            self.value = new_v
        else:
            self.value = (1.0 - self.alpha) * self.value + self.alpha * new_v
        return self.value
    
    def reset(self):
        self.value = None


class CorridorTarget:
    """
    走廊目标控制器
    
    控制船舶在近海走廊内航行，确保多种通信方式可用
    """
    
    def __init__(self, min_offset_m: float = 2000, max_offset_m: float = 80000):
        self.min_offset = min_offset_m
        self.max_offset = max_offset_m
        self.target_offset = None
        self.ttl_s = 0
    
    def sample_new_target(self):
        """采样新的目标离岸距离"""
        self.target_offset = random.uniform(self.min_offset, self.max_offset)
        self.ttl_s = random.randint(180, 600)
    
    def step(self) -> float:
        """获取当前目标离岸距离"""
        if self.target_offset is None or self.ttl_s <= 0:
            self.sample_new_target()
        self.ttl_s -= 1
        return self.target_offset


# =============================================================================
# 连续仿真器 / Continuous Simulator
# =============================================================================

class ContinuousSimulator:
    """
    连续仿真器
    
    整合船舶动力学、海况模型、距离计算，输出统一的观测数据
    """
    
    def __init__(
        self,
        step_s: float = 2.0,
        seed: Optional[int] = None,
        max_voyages: int = 0,
        cruise_speed_kn: float = 14.0,
        initial_sea_hs: Optional[float] = None
    ):
        """
        初始化仿真器
        
        Args:
            step_s: 时间步长（秒）
            seed: 随机种子
            max_voyages: 最大航次数（0=无限）
            cruise_speed_kn: 巡航速度（节）
            initial_sea_hs: 初始有效波高（米），None=默认1.5m
        """
        self.step_s = step_s
        self.seed = seed
        
        if seed is not None:
            random.seed(seed)
        
        # 初始化子模型
        self.vessel = VesselDynamics(
            seed=seed,
            cruise_speed_kn=cruise_speed_kn,
            max_voyages=max_voyages
        )
        self.sea = SeaStateModel(seed=seed)
        
        # 设置初始海况
        if initial_sea_hs is not None:
            self.sea.h_s = initial_sea_hs
            self.sea._update_douglas()
        
        # 距离计算辅助
        self._shore_smoother = ExponentialSmoother(alpha=0.15)
        self._bs_smoother = ExponentialSmoother(alpha=0.15)
        self._corridor = CorridorTarget()
        
        # 动态基站（模拟移动基站或信号变化）
        self._dynamic_bs = {"ttl": 0, "loc": None}
    
    def _ensure_dynamic_bs(self, s: VesselState):
        """管理动态基站的生成和消失"""
        if self._dynamic_bs["ttl"] <= 0:
            if random.random() < 0.3:  # 30%概率生成新的动态基站
                r = random.uniform(8000.0, 30000.0)
                brg = random.uniform(0, 360)
                lat, lon = dest_point(s.lat, s.lon, brg, r)
                self._dynamic_bs = {"ttl": random.randint(120, 600), "loc": (lat, lon)}
            else:
                self._dynamic_bs = {"ttl": random.randint(60, 180), "loc": None}
        else:
            self._dynamic_bs["ttl"] -= 1
    
    def _compute_distances(self, s: VesselState) -> Tuple[float, float, bool]:
        """
        计算到海岸线和基站的距离
        
        Returns:
            (到岸距离, 到基站距离, 动态基站是否活跃)
        """
        # 海岸线距离
        d_shore_raw, nlat, nlon = project_point_to_polyline(s.lat, s.lon, COASTLINE_POLYLINE)
        
        # 走廊引导（仅在非港口阶段）
        if s.phase in ("OUTBOUND", "CRUISING"):
            target_offset = self._corridor.step()
            err = d_shore_raw - target_offset
            brg_to_coast = bearing_deg(s.lat, s.lon, nlat, nlon)
            
            k = 0.03  # 引导系数
            if err > 0:
                desired = brg_to_coast
            else:
                desired = (brg_to_coast + 180.0) % 360.0
            
            # 软混合航向
            s.heading_deg = (1.0 - k) * s.heading_deg + k * desired
            s.heading_deg = (s.heading_deg + random.uniform(-0.8, 0.8)) % 360.0
        
        d_shore = self._shore_smoother.update(d_shore_raw)
        
        # 基站距离（固定+动态）
        bs_candidates = list(BASE_STATIONS)
        if self._dynamic_bs["loc"] is not None:
            bs_candidates.append(self._dynamic_bs["loc"])
        
        d_bs_raw, bslat, bslon = nearest_base_station(s.lat, s.lon, bs_candidates)
        d_bs = self._bs_smoother.update(d_bs_raw)
        
        # 检查是否在动态基站范围内
        bs_dyn_active = (self._dynamic_bs["loc"] is not None and 
                         haversine_m(s.lat, s.lon, *self._dynamic_bs["loc"]) < 25000.0)
        
        return d_shore, d_bs, bs_dyn_active
    
    def _build_obs(self) -> Dict[str, Any]:
        """构建观测数据字典"""
        s = self.vessel.state
        sea = self.sea
        
        # 确保动态基站状态
        self._ensure_dynamic_bs(s)
        
        # 计算距离
        d_shore, d_bs, bs_dyn_active = self._compute_distances(s)
        
        obs = {
            # 时间信息
            "timestamp": time.time(),
            "sim_time_s": s.time_s,
            
            # 船舶状态
            "lat": s.lat,
            "lon": s.lon,
            "speed_kn": s.speed_kn,
            "heading_deg": s.heading_deg,
            "phase": s.phase,
            "voyage_number": s.voyage_number,
            "distance_to_dest_m": s.distance_to_dest,
            
            # 海况
            "sea_hs_m": sea.h_s,
            "sea_douglas": sea.douglas,
            "wind_m_s": sea.wind_speed,
            
            # 距离
            "distance_to_shore_m": d_shore,
            "distance_to_bs_m": d_bs,
            "bs_dynamic_active": bs_dyn_active,
        }
        
        return obs
    
    def step(self) -> Dict[str, Any]:
        """执行一个仿真步"""
        self.vessel.step(self.step_s)
        self.sea.step(self.step_s)
        return self._build_obs()
    
    def run(self, duration_s: Optional[int] = None):
        """
        运行仿真生成器
        
        Args:
            duration_s: 仿真时长（秒），None表示无限
        
        Yields:
            每个时间步的观测数据
        """
        elapsed = 0.0
        
        if duration_s is None:
            while not self.vessel.voyage_complete:
                yield self.step()
                elapsed += self.step_s
        else:
            while elapsed < duration_s and not self.vessel.voyage_complete:
                yield self.step()
                elapsed += self.step_s
    
    @property
    def is_complete(self) -> bool:
        """检查仿真是否完成"""
        return self.vessel.voyage_complete


# =============================================================================
# 信道适配器 / Channel Adapter
# =============================================================================

COMMON_SCHEMA = ["snr_db", "rssi_dbm", "throughput_mbps", "latency_ms", "packet_loss_rate", "availability"]


def _map_generic(result: Any) -> Dict[str, Any]:
    """
    将信道模块输出映射到统一格式
    
    修复:
    - 处理卫星模块的嵌套字典 {'LEO': {...}, 'GEO': {...}}
    - 不再输出 raw 字段（避免字符串化字典进入 CSV）
    - 不再输出 ber 字段（部分信道为 None，非统一字段）
    - 强制 availability 为 float 0.0/1.0
    """
    out = {k: None for k in COMMON_SCHEMA}
    
    if result is None:
        return out
    
    if isinstance(result, dict):
        # 检测卫星模块的嵌套结构: {'LEO': {...}, 'GEO': {...}}
        # 如果顶层 key 都是 dict，说明是嵌套结构，需要展开
        nested_keys = [k for k, v in result.items() if isinstance(v, dict)]
        is_nested_sat = (len(nested_keys) > 0 and 
                         all(isinstance(v, dict) for v in result.values()) and
                         any(k in ('LEO', 'GEO') for k in result.keys()))
        
        if is_nested_sat:
            # 卫星嵌套结构: 分别映射 LEO 和 GEO，返回带子标签的扁平结构
            flat = {}
            for sat_type, sat_data in result.items():
                if isinstance(sat_data, dict):
                    sub = _map_single_dict(sat_data)
                    for field, val in sub.items():
                        flat[f"{sat_type}_{field}"] = val
            return flat
        else:
            # 普通扁平字典: 直接映射
            return _map_single_dict(result)
    
    return out


def _map_single_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    将单个扁平字典映射到 COMMON_SCHEMA 格式
    
    Args:
        data: 信道模块返回的扁平字典
    
    Returns:
        映射后的字典（只含 COMMON_SCHEMA 中的 key）
    """
    out = {k: None for k in COMMON_SCHEMA}
    
    for k, v in data.items():
        lk = k.lower()
        try:
            if isinstance(v, (int, float)):
                val = float(v)
            elif isinstance(v, bool):
                val = 1.0 if v else 0.0
            else:
                # 跳过非数值（字符串、字典等），不放入输出
                continue
        except Exception:
            continue
        
        if "snr" in lk:
            out["snr_db"] = val
        elif "rssi" in lk or "rsrp" in lk or "rsrq" in lk:
            out["rssi_dbm"] = val
        elif "packet_loss" in lk or "plr" in lk:
            out["packet_loss_rate"] = val
        elif "throughput" in lk or "mbps" in lk or "capacity" in lk or ("rate" in lk and "loss" not in lk and "packet" not in lk):
            out["throughput_mbps"] = val
        elif "latency" in lk or "delay" in lk:
            out["latency_ms"] = val
        elif "avail" in lk or "up" in lk:
            out["availability"] = val
        # 其他字段（ber, raw 等）不再收录
    
    # 强制 availability 为 0.0/1.0
    avail = out.get("availability")
    if avail is None:
        out["availability"] = 0.0
    elif isinstance(avail, bool):
        out["availability"] = 1.0 if avail else 0.0
    else:
        out["availability"] = 1.0 if float(avail) > 0.5 else 0.0
    
    return out


class ChannelAdapter:
    """
    信道适配器
    
    尝试导入实际信道模块，失败时使用代理模型
    """
    
    def __init__(self, label: str, import_path: str, callable_names: List[str]):
        self.label = label
        self.import_path = import_path
        self.callable_names = callable_names
        self.module = None
        self.callable = None
        self._load_or_mark_proxy()
    
    def _load_or_mark_proxy(self):
        """尝试加载模块或标记使用代理"""
        try:
            self.module = importlib.import_module(self.import_path)
            
            # 查找可调用函数
            for name in self.callable_names:
                fn = getattr(self.module, name, None)
                if callable(fn):
                    self.callable = fn
                    break
            
            # 备用扫描
            if self.callable is None:
                for attr in dir(self.module):
                    if attr.lower().startswith("simulate") or attr.lower().startswith("run"):
                        candidate = getattr(self.module, attr)
                        if callable(candidate):
                            self.callable = candidate
                            break
            
            if self.callable is None:
                print(f"[WARN] 模块 {self.import_path} 中未找到可调用函数，使用代理模型")
        
        except Exception as e:
            print(f"[WARN] 无法加载 {self.label} 适配器: {e}，使用代理模型")
            self.module = None
            self.callable = None
    
    def compute(self, env_obs: Dict[str, Any]) -> Dict[str, Any]:
        """计算信道输出"""
        if self.callable is not None:
            try:
                try:
                    raw = self.callable(env=env_obs)
                except TypeError:
                    raw = self.callable(env_obs)
            except Exception as e:
                print(f"[WARN] {self.label} 信道计算异常: {e}，回退到代理模型")
                raw = self._proxy(env_obs)
        else:
            raw = self._proxy(env_obs)
        
        return _map_generic(raw)
    
    def _proxy(self, env_obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        代理信道模型
        
        基于简化物理模型提供合理的信道估计
        """
        d_bs = env_obs.get("distance_to_bs_m") or 50000
        d_shore = env_obs.get("distance_to_shore_m") or 30000
        sea_hs = env_obs.get("sea_hs_m") or 1.5
        sea_douglas = env_obs.get("sea_douglas") or 3
        
        def fspl_db(d_m: float, freq_mhz: float = 1800.0) -> float:
            """自由空间路径损耗"""
            if d_m < 1.0:
                d_m = 1.0
            d_km = d_m / 1000.0
            return 20.0 * math.log10(d_km) + 20.0 * math.log10(freq_mhz) + 32.44
        
        label_lower = self.label.lower()
        
        if label_lower.startswith("lte") or label_lower.startswith("4g") or label_lower.startswith("5g"):
            # 4G/5G蜂窝网络
            tx_power_dbm = 43.0
            freq_mhz = 2600.0 if "5g" in label_lower else 1800.0
            
            # 路径损耗 + 海况影响
            pl = fspl_db(d_bs, freq_mhz) + sea_hs * 0.5 + sea_douglas * 0.3
            
            # 超视距额外损耗
            horizon_m = 4120 * (math.sqrt(50) + math.sqrt(5))  # 约50m基站 + 5m船载天线
            if d_bs > horizon_m:
                pl += 20 * math.log10(d_bs / horizon_m)
            
            rssi = tx_power_dbm - pl
            snr = rssi - (-100.0)
            throughput = max(0.0, min(100.0, (snr / 25.0) * 80.0))
            latency = 30 + sea_hs * 5 + (d_bs / 50000) * 20
            available = d_bs < 50000 and snr > 0
            
            return {
                "snr_db": snr, "rssi_dbm": rssi, 
                "throughput_mbps": throughput, "latency_ms": latency,
                "availability": 1.0 if available else 0.0
            }
        
        elif label_lower.startswith("sat"):
            # 卫星通信
            # GEO卫星距离约36000km，LEO约550km
            sat_distance_km = 36000 if "geo" in label_lower else 550
            freq_mhz = 20000  # Ku/Ka波段
            
            pl = fspl_db(sat_distance_km * 1000, freq_mhz)
            # 大气和雨衰
            atm_loss = 2.0 + sea_hs * 0.1
            
            tx_power_dbm = 50.0  # 卫星EIRP
            rssi = tx_power_dbm - pl - atm_loss
            snr = rssi - (-120.0)
            throughput = max(0.1, min(50.0, (snr / 20.0) * 20.0))
            latency = 600 if sat_distance_km > 10000 else 40  # GEO vs LEO
            
            return {
                "snr_db": snr, "rssi_dbm": rssi,
                "throughput_mbps": throughput, "latency_ms": latency,
                "availability": 1.0  # 卫星通常可用
            }
        
        elif label_lower.startswith("lora"):
            # LoRa
            freq_mhz = 868.0
            tx_power_dbm = 20.0
            
            pl = fspl_db(d_bs, freq_mhz) + sea_hs * 0.3
            rssi = tx_power_dbm - pl
            snr = rssi - (-120.0)
            
            # LoRa低吞吐但远距离
            throughput = 0.05 if snr > 6 else 0.01
            latency = 200 + d_bs / 10000
            available = d_bs < 40000 and snr > -5
            
            return {
                "snr_db": snr, "rssi_dbm": rssi,
                "throughput_mbps": throughput, "latency_ms": latency,
                "availability": 1.0 if available else 0.0
            }
        
        elif label_lower.startswith("vhf"):
            # VHF海事无线电
            freq_mhz = 156.8  # 16频道
            tx_power_dbm = 25.0
            
            # VHF视距受限
            horizon_m = 4120 * (math.sqrt(15) + math.sqrt(10))
            
            if d_bs <= horizon_m:
                pl = fspl_db(d_bs, freq_mhz) + sea_hs * 0.2
            else:
                pl = fspl_db(d_bs, freq_mhz) + 30 * math.log10(d_bs / horizon_m) + sea_hs * 0.2
            
            rssi = tx_power_dbm - pl
            snr = rssi - (-110.0)
            throughput = 0.01 if snr > 5 else 0.0  # 语音级别
            latency = 50 + d_bs / 20000
            available = d_bs < 50000 and snr > 0
            
            return {
                "snr_db": snr, "rssi_dbm": rssi,
                "throughput_mbps": throughput, "latency_ms": latency,
                "availability": 1.0 if available else 0.0
            }
        
        else:
            return {k: 0.0 for k in COMMON_SCHEMA}  # 未知信道类型，返回全零


# =============================================================================
# 信道编排器 / Channel Orchestrator
# =============================================================================

# 适配器配置
ADAPTER_CONFIG = {
    "LTE": ("maritime_4G5G.src.maritime_channel", ["simulate"]),
    "LoRa": ("maritime_Lora.lora_maritime_sim.simulator", ["simulate"]),
    "VHF": ("maritime_VHF.vhf_maritime_sim.simulator", ["simulate"]),
    "SAT": ("maritime_satellite_channel.channel_simulator", ["simulate"]),
}


def build_channel_adapters() -> Dict[str, ChannelAdapter]:
    """构建所有信道适配器"""
    adapters = {}
    print("\n" + "="*60)
    print("正在初始化信道适配器...")
    print("="*60)
    
    for label, (module_path, callables) in ADAPTER_CONFIG.items():
        adapters[label] = ChannelAdapter(label, module_path, callables)
        status = "✓ 实际模块" if adapters[label].callable else "○ 代理模型"
        print(f"  [{label:4s}] {status} <- {module_path}")
    
    print("="*60 + "\n")
    return adapters


class ChannelOrchestrator:
    """信道编排器，协调多个信道适配器"""
    
    def __init__(self, adapters: Dict[str, ChannelAdapter]):
        self.adapters = adapters
    
    def step(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行所有信道计算，返回合并结果
        
        修复:
        - 不再输出 *_raw, *_ber 字段
        - 所有 *_availability 强制为 float 0.0/1.0
        - None 值替换为 0.0（避免 CSV 中出现空值/NaN）
        """
        row = dict(obs)
        
        for label, adapter in self.adapters.items():
            try:
                mapped = adapter.compute(obs)
            except Exception as e:
                # 出错时给出全 None 的 COMMON_SCHEMA（后面会被替换为 0.0）
                mapped = {k: None for k in COMMON_SCHEMA}
            
            # 展平结果，添加前缀
            for k, v in mapped.items():
                col_name = f"{label}_{k}"
                
                # 强制 availability 为 float 0.0/1.0
                if k == "availability" or k.endswith("_availability"):
                    if v is None:
                        v = 0.0
                    elif isinstance(v, bool):
                        v = 1.0 if v else 0.0
                    else:
                        try:
                            v = 1.0 if float(v) > 0.5 else 0.0
                        except (TypeError, ValueError):
                            v = 0.0
                
                # None → 合理默认值（避免 CSV 中出现 NaN）
                if v is None:
                    # 根据字段语义给出合理默认值
                    if k == "availability" or k.endswith("_availability"):
                        v = 0.0
                    elif k == "latency_ms":
                        v = 5000.0
                    elif k == "packet_loss_rate":
                        v = 1.0
                    elif k == "snr_db":
                        v = -20.0
                    elif k == "rssi_dbm":
                        v = -150.0
                    else:
                        v = 0.0
                
                # 跳过非数值类型（字典、列表、字符串等）
                if isinstance(v, (dict, list)):
                    continue
                if isinstance(v, str):
                    continue
                
                row[col_name] = v
        
        return row


# =============================================================================
# CSV输出辅助 / CSV Output Helpers
# =============================================================================

def write_header_if_needed(csv_path: Path, fieldnames: List[str]):
    """如果需要，写入CSV头"""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()


def append_row(csv_path: Path, fieldnames: List[str], row: Dict[str, Any]):
    """追加CSV行（确保无 None/NaN 写入）"""
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        safe_row = {}
        for k in fieldnames:
            v = row.get(k, 0.0)
            if v is None:
                v = 0.0
            safe_row[k] = v
        w.writerow(safe_row)


# =============================================================================
# 主运行函数 / Main Runner
# =============================================================================

def run_simulator_with_channels(
    duration_s: int = 3600,
    step_s: float = 2.0,
    csv_out: str = "maritime_channel_trace.csv",
    seed: Optional[int] = None,
    max_voyages: int = 0,
    cruise_speed_kn: float = 14.0,
    verbose: bool = True
):
    """
    运行完整的仿真流程
    
    Args:
        duration_s: 仿真时长（秒）
        step_s: 时间步长（秒）
        csv_out: 输出CSV文件路径
        seed: 随机种子
        max_voyages: 最大航次数（0=按时长运行）
        cruise_speed_kn: 巡航速度（节）
        verbose: 是否打印详细信息
    """
    if seed is not None:
        random.seed(seed)
    
    # 构建适配器和编排器
    adapters = build_channel_adapters()
    orch = ChannelOrchestrator(adapters)
    
    # 创建仿真器
    sim = ContinuousSimulator(
        step_s=step_s,
        seed=seed,
        max_voyages=max_voyages,
        cruise_speed_kn=cruise_speed_kn
    )
    
    csv_path = Path(csv_out)
    
    # 使用固定字段名，不再依赖第一行数据动态推断
    # 从 ChannelOrchestrator 第一次 step 获取完整字段列表
    fieldnames = None
    row_count = 0
    
    print(f"\n{'='*70}")
    print(f"开始海上多模通信仿真")
    print(f"时长: {duration_s}秒 | 步长: {step_s}秒 | 航次: {'无限' if max_voyages==0 else max_voyages}")
    print(f"输出: {csv_out}")
    print(f"{'='*70}\n")
    
    try:
        for obs in sim.run(duration_s=duration_s):
            row = orch.step(obs)
            
            # 清洗行数据：过滤非数值字段，强制类型一致
            clean_row = {}
            # 这些元数据字段保留在CSV中（phase 用于分析，其余为数值）
            SKIP_FIELDS = {'timestamp', 'bs_dynamic_active'}
            for k, v in row.items():
                if k in SKIP_FIELDS:
                    continue
                # 跳过非数值类型的列（字典、列表）
                if isinstance(v, (dict, list)):
                    continue
                # 字符串只保留 phase（用于分析/调试）
                if isinstance(v, str) and k != 'phase':
                    continue
                if isinstance(v, bool):
                    v = 1.0 if v else 0.0
                # None → 0.0
                if v is None:
                    v = 0.0
                clean_row[k] = v
            row = clean_row
            
            # 首行确定字段
            if fieldnames is None:
                fieldnames = list(row.keys())
                write_header_if_needed(csv_path, fieldnames)
            
            append_row(csv_path, fieldnames, row)
            row_count += 1
            
            # 打印进度
            if verbose and row_count % 50 == 0:
                shore_km = obs.get("distance_to_shore_m", 0) / 1000
                bs_km = obs.get("distance_to_bs_m", 0) / 1000
                dest_km = obs.get("distance_to_dest_m", 0) / 1000
                
                lte_snr = row.get("LTE_snr_db", "-")
                sat_snr = row.get("SAT_snr_db", "-")
                
                def _fmt_snr(v):
                    if v is None or isinstance(v, str):
                        return str(v) if v is not None else "-"
                    try:
                        return f"{v:.1f}"
                    except (TypeError, ValueError):
                        return str(v)
                
                print(
                    f"t={obs.get('sim_time_s',0):6.0f}s | "
                    f"航次{obs.get('voyage_number',1)} {obs.get('phase',''):10s} | "
                    f"位置({obs.get('lat',0):.3f}, {obs.get('lon',0):.3f}) | "
                    f"速度{obs.get('speed_kn',0):5.1f}kn | "
                    f"到岸{shore_km:5.1f}km 到站{bs_km:5.1f}km 到港{dest_km:5.1f}km | "
                    f"LTE:{_fmt_snr(lte_snr)}dB "
                    f"SAT:{_fmt_snr(sat_snr)}dB"
                )
    
    except KeyboardInterrupt:
        print("\n[INFO] 用户中断，正在保存数据...")
    
    print(f"\n{'='*70}")
    print(f"仿真完成! 共生成 {row_count} 条记录")
    print(f"数据已保存至: {csv_path.absolute()}")
    print(f"{'='*70}\n")
    
    return csv_path


# =============================================================================
# 命令行接口 / CLI
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="海上多模通信连续仿真器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 运行1小时仿真
  python maritime_continuous_simulator.py --duration 3600

  # 运行3个完整航次
  python maritime_continuous_simulator.py --voyages 3 --duration 99999

  # 指定输出文件和随机种子
  python maritime_continuous_simulator.py --csv data.csv --seed 42

  # 快速测试（10分钟，高速航行）
  python maritime_continuous_simulator.py --duration 600 --speed 18 --step 1
        """
    )
    
    parser.add_argument("--duration", type=int, default=3600,
                       help="仿真时长（秒），默认3600")
    parser.add_argument("--step", type=float, default=2.0,
                       help="时间步长（秒），默认2.0")
    parser.add_argument("--csv", type=str, default="maritime_channel_trace.csv",
                       help="输出CSV文件路径")
    parser.add_argument("--seed", type=int, default=None,
                       help="随机种子（可选）")
    parser.add_argument("--voyages", type=int, default=0,
                       help="最大航次数，0表示按时长运行")
    parser.add_argument("--speed", type=float, default=14.0,
                       help="巡航速度（节），默认14")
    parser.add_argument("--quiet", action="store_true",
                       help="静默模式，减少输出")
    
    args = parser.parse_args()
    
    run_simulator_with_channels(
        duration_s=args.duration,
        step_s=args.step,
        csv_out=args.csv,
        seed=args.seed,
        max_voyages=args.voyages,
        cruise_speed_kn=args.speed,
        verbose=not args.quiet
    )
