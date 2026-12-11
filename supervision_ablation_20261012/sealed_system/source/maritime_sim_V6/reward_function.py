#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reward Function v3.0 - 成本感知选网奖励函数
Cost-Aware Network Selection Reward Function

核心设计哲学：「够用就好，不浪费资源」
  旧设计：带宽越大得分越高 → 所有业务都选最快网络，service_type失去意义。
  新设计：带宽满足需求后得分饱和，竞争转向延迟/可靠性/成本，
          低需求业务（sensor/safety）自然选用廉价轻量链路，
          高需求业务（video/file）才使用高性能昂贵链路。
"""

from runtime import require_active
require_active()

import json
from pathlib import Path
BUSINESS_CONTRACTS = json.loads((Path(__file__).resolve().parents[1]/"TA_PDT/configs/business_contracts.json").read_text(encoding="utf-8"))

import numpy as np
from typing import Dict, Any, Optional, Sequence
from enum import Enum


class ServiceType(Enum):
    """
    业务类型（与 dataset.py SERVICE_TYPE_MAP 严格对齐）

    task_id 映射:
      video_streaming → 0
      voice_call      → 1
      sensor_data     → 2
      file_transfer   → 3
      safety_message  → 4
    """
    VIDEO_STREAMING = "video_streaming"
    VOICE_CALL      = "voice_call"
    SENSOR_DATA     = "sensor_data"
    FILE_TRANSFER   = "file_transfer"
    SAFETY_MESSAGE  = "safety_message"

    # 向后兼容别名
    VIDEO = "video_streaming"
    VOICE = "voice_call"
    DATA  = "file_transfer"


# Continuous intent contract (all fields are dimensionless in [0, 1]):
# [min_throughput, max_latency, max_packet_loss, min_reliability,
#  weight_cost, weight_handover, weight_throughput, weight_latency,
#  weight_packet_loss]
INTENT_DIM = 11
INTENT_FIELDS = (
    'min_throughput', 'max_latency', 'max_packet_loss', 'min_reliability',
    'weight_cost', 'weight_handover', 'weight_throughput',
    'weight_latency', 'weight_packet_loss', 'budget_rate', 'max_gap_s',
)
INTENT_SCALES = {
    'min_throughput_mbps': 10.0,
    'max_latency_ms': 10000.0,
    'max_packet_loss': 0.5,
    'handover_cost': 0.2,
    'budget_rate': 2.0, 'max_gap_s': 120.0,
}


class RewardCalculator:
    """
    成本感知奖励计算器

    五条链路相对成本（仿真假设，未经实际资费标定）：
      VHF     0.05  公共安全频段，近乎免费，专为紧急通信设计
      LoRa    0.10  低功耗广域网，极低成本，适合物联网传感
      LTE     0.40  蜂窝网络，按流量计费，功能全面
      SAT_LEO 0.75  低轨卫星，覆盖广但资费较高
      SAT_GEO 0.90  静止轨道卫星，高延迟但全球覆盖，最贵
    """

    NETWORK_COST = {
        'LTE':     0.40,
        'SAT_LEO': 0.75,
        'SAT_GEO': 0.90,
        'LoRa':    0.10,
        'VHF':     0.05,
    }

    QOS_REQUIREMENTS = {
        ServiceType.VIDEO_STREAMING: {
            'min_throughput_mbps': 2.0,
            'max_latency_ms':      150,
            'max_packet_loss':     0.02,
            'min_snr_db':          12,
            'hard_min_throughput': 0.5,
            'hard_max_latency':    300,
            'hard_max_loss':       0.10,
        },
        ServiceType.VOICE_CALL: {
            'min_throughput_mbps': 0.064,
            'max_latency_ms':      200,
            'max_packet_loss':     0.03,
            'min_snr_db':          5,
            'hard_min_throughput': 0.032,
            'hard_max_latency':    400,
            'hard_max_loss':       0.10,
        },
        ServiceType.SENSOR_DATA: {
            'min_throughput_mbps': 0.001,
            'max_latency_ms':      5000,
            'max_packet_loss':     0.15,
            'min_snr_db':          -5,
            'hard_min_throughput': 0.0001,
            'hard_max_latency':    10000,
            'hard_max_loss':       0.40,
        },
        ServiceType.FILE_TRANSFER: {
            'min_throughput_mbps': 0.5,
            'max_latency_ms':      2000,
            'max_packet_loss':     0.10,
            'min_snr_db':          0,
            'hard_min_throughput': 0.05,
            'hard_max_latency':    5000,
            'hard_max_loss':       0.30,
        },
        ServiceType.SAFETY_MESSAGE: {
            'min_throughput_mbps': 0.001,
            'max_latency_ms':      500,
            'max_packet_loss':     0.05,
            'min_snr_db':          2,
            'hard_min_throughput': 0.0001,
            'hard_max_latency':    1000,
            'hard_max_loss':       0.20,
        },
    }

    # QoS + 成本 权重（各维度之和 = 1.0）
    # 低需求业务成本权重高，高带宽业务带宽权重高
    QOS_WEIGHTS = {
        ServiceType.VIDEO_STREAMING: {
            'throughput':  0.35,
            'latency':     0.25,
            'packet_loss': 0.15,
            'snr':         0.10,
            'cost':        0.15,
        },
        ServiceType.VOICE_CALL: {
            'throughput':  0.10,
            'latency':     0.35,
            'packet_loss': 0.25,
            'snr':         0.08,
            'cost':        0.22,
        },
        ServiceType.SENSOR_DATA: {
            'throughput':  0.05,
            'latency':     0.05,
            'packet_loss': 0.15,
            'snr':         0.35,
            'cost':        0.40,  # 够用即可，成本优先
        },
        ServiceType.FILE_TRANSFER: {
            'throughput':  0.55,
            'latency':     0.03,
            'packet_loss': 0.20,
            'snr':         0.07,
            'cost':        0.15,
        },
        ServiceType.SAFETY_MESSAGE: {
            'throughput':  0.03,
            'latency':     0.15,
            'packet_loss': 0.52,  # 可靠性最重要
            'snr':         0.08,
            'cost':        0.22,  # 公共安全频段优先
        },
    }

    def __init__(self, service_type: ServiceType = ServiceType.FILE_TRANSFER,
                 intent_vector: Optional[Sequence[float]] = None):
        self.service_type = service_type
        self.intent_vector = self.build_intent_vector(service_type) if intent_vector is None else self.validate_intent(intent_vector)
        self.requirements, self.weights = self.decode_intent(self.intent_vector)

    @classmethod
    def validate_intent(cls, intent_vector: Sequence[float]) -> np.ndarray:
        values = np.asarray(intent_vector, dtype=np.float64)
        if values.shape != (INTENT_DIM,):
            raise ValueError(f'intent_vector must have shape ({INTENT_DIM},), got {values.shape}')
        if not np.all(np.isfinite(values)) or np.any(values < 0.0) or np.any(values > 1.0):
            raise ValueError('intent_vector values must be finite and within [0, 1]')
        return values.astype(np.float32)

    @classmethod
    def build_intent_vector(cls, service_type: ServiceType,
                            lambda_handover: Optional[float] = None) -> np.ndarray:
        """Encode the service QoS contract using fixed, published physical scales."""
        profile = BUSINESS_CONTRACTS["profiles"][service_type.value]
        if lambda_handover is None: lambda_handover = profile["switch_charge"]
        requirements = cls.QOS_REQUIREMENTS[service_type]
        weights = cls.QOS_WEIGHTS[service_type]
        return cls.validate_intent([
            requirements['min_throughput_mbps'] / INTENT_SCALES['min_throughput_mbps'],
            requirements['max_latency_ms'] / INTENT_SCALES['max_latency_ms'],
            requirements['max_packet_loss'] / INTENT_SCALES['max_packet_loss'],
            1.0 - requirements['max_packet_loss'],
            profile['cost_weight'],
            lambda_handover / INTENT_SCALES['handover_cost'],
            weights['throughput'],
            weights['latency'],
            weights['packet_loss'],
            profile['budget_rate']*__import__('runtime').ACTIVE.scenario_variant['budget_scale']/INTENT_SCALES['budget_rate'],
            profile['max_gap_s']*__import__('runtime').ACTIVE.scenario_variant['gap_scale']/INTENT_SCALES['max_gap_s'],
        ])

    @classmethod
    def decode_intent(cls, intent_vector: Sequence[float]):
        """Decode a continuous/interpolated intent into one reward contract."""
        values = cls.validate_intent(intent_vector)
        min_throughput = max(1e-6, float(values[0]) * INTENT_SCALES['min_throughput_mbps'])
        max_latency = max(1.0, float(values[1]) * INTENT_SCALES['max_latency_ms'])
        max_loss_from_threshold = float(values[2]) * INTENT_SCALES['max_packet_loss']
        max_loss_from_reliability = 1.0 - float(values[3])
        max_loss = float(np.clip(
            0.5 * (max_loss_from_threshold + max_loss_from_reliability), 1e-5, 0.99
        ))
        requirements = {
            'min_throughput_mbps': min_throughput,
            'max_latency_ms': max_latency,
            'max_packet_loss': max_loss,
            'min_snr_db': 0.0,
            'budget_rate': max(1e-6, float(values[9])*INTENT_SCALES['budget_rate']),
            'max_gap_s': float(values[10])*INTENT_SCALES['max_gap_s'],
            'hard_min_throughput': 0.25 * min_throughput,
            'hard_max_latency': 2.0 * max_latency,
            'hard_max_loss': min(0.99, 4.0 * max_loss),
        }
        weights = {
            'cost': float(values[4]),
            'throughput': float(values[6]),
            'latency': float(values[7]),
            'packet_loss': float(values[8]),
        }
        weights['snr'] = max(0.0, 1.0 - sum(weights.values()))
        total = sum(weights.values())
        if total <= 1e-12:
            raise ValueError('Intent utility weights cannot all be zero')
        weights = {key: value / total for key, value in weights.items()}
        return requirements, weights

    def _normalize_throughput_score(self, throughput_mbps: float) -> float:
        return float(np.clip(throughput_mbps / self.requirements['min_throughput_mbps'], 0, 1))

    def _normalize_latency_score(self, latency_ms: float) -> float:
        r = max(0., latency_ms) / self.requirements['max_latency_ms']
        return float(max(0., 1.-.3*r) if r <= 1 else max(0., .7*(2-r)))

    def _normalize_packet_loss_score(self, packet_loss_rate: float) -> float:
        r = max(0., packet_loss_rate) / self.requirements['max_packet_loss']
        return float(max(0., 1.-.5*r) if r <= 1 else max(0., .5*(2-r)))

    def _normalize_snr_score(self, snr_db: float) -> float:
        """SNR评分（0 ~ 1）"""
        min_req = self.requirements['min_snr_db']
        if snr_db < min_req - 5:
            return 0.0
        elif snr_db < min_req:
            return max(0.0, 0.5 + 0.1 * (snr_db - min_req))
        else:
            return min(1.0, 1.0 / (1.0 + np.exp(-(snr_db - min_req) / 5.0)))

    def _cost_score(self, network_name: str) -> float:
        """
        成本评分（0 ~ 1，成本越低分越高）
        cost_score = 1.0 - relative_cost
        """
        cost = self.NETWORK_COST.get(network_name, 0.5)
        return 1.0 - cost

    def calculate_reward(self, qos: Dict[str, Any],
                         network_name: str = None) -> float:
        """
        计算选网奖励值 ∈ [-1, 1]

        Args:
            qos:          QoS 指标字典（throughput_mbps, latency_ms,
                          packet_loss_rate, snr_db, availability）
            network_name: 所选网络名称，用于查成本（'LTE'/'SAT_LEO'/...）
                          若为 None，成本分取中性值 0.5

        Returns:
            reward ∈ [-1, 1]
        """
        return float(self.calculate_reward_breakdown(qos, network_name)['total'])

    def calculate_reward_breakdown(self, qos: Dict[str, Any],
                                   network_name: str = None) -> Dict[str, Any]:
        """Service-first surrogate; physical outcomes remain separate evaluation endpoints."""
        available = bool(qos.get('availability', False))
        t = float(qos.get('throughput_mbps', 0.))
        l = float(qos.get('latency_ms', 99999.))
        p = float(qos.get('packet_loss_rate', 1.))
        if not np.all(np.isfinite([t,l,p])) or t < 0 or l < 0 or not 0 <= p <= 1:
            raise ValueError('Invalid realized QoS; refusing to silently score corrupt simulation output')
        req = self.requirements
        tv = t < req['hard_min_throughput']
        lv = l > req['hard_max_latency']
        pv = p > req['hard_max_loss']
        hard = (not available) or tv or lv or pv
        passed = available and t >= req['min_throughput_mbps'] and l <= req['max_latency_ms'] and p <= req['max_packet_loss']
        physical = (not available) or t <= 0 or p >= 1
        cost = float(self.NETWORK_COST.get(network_name, .5))
        scores = [self._normalize_throughput_score(t), self._normalize_latency_score(l), self._normalize_packet_loss_score(p)]
        weights = np.array([self.weights[k] for k in ('throughput','latency','packet_loss')])
        weights = weights / weights.sum() if weights.sum() > 1e-12 else np.ones(3)/3
        components = weights * scores
        quality = float(components.sum())
        budget = req['budget_rate']
        cost_term = .25*self.weights['cost']*(1-min(cost/budget, 1.)) if passed else 0.
        budget_penalty = .05*self.weights['cost']*max(0., cost-budget) if passed else 0.
        cost_term -= budget_penalty
        total = (-1. if not available else -.75+.20*quality if hard else .25+.50*quality+cost_term if passed else -.50+.40*quality)
        return {
            'total': float(total), 'qos_utility': quality,
            'throughput_component': float(components[0]), 'latency_component': float(components[1]),
            'packet_loss_component': float(components[2]), 'snr_component': 0., 'cost_component': cost_term,
            'relative_network_cost': cost, 'hard_penalty_factor': 1.,
            'budget_rate': budget, 'max_gap_s': req['max_gap_s'],
            'budget_rate_exceeded': bool(cost > budget), 'budget_penalty': budget_penalty,
            'hard_violation': bool(hard), 'qos_satisfied': bool(passed),
            'service_failure': bool(not passed), 'physical_outage': bool(physical),
            'availability_violation': not available, 'throughput_violation': bool(tv),
            'latency_violation': bool(lv), 'packet_loss_violation': bool(pv),
            'protocol_id': 'maritime_service_v3_20260930', 'reward_id': 'service_budget_continuity_v3',
        }

    def calculate_all_rewards(self, qos_all: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
        """计算所有网络的奖励（自动传入 network_name）"""
        return {
            network: self.calculate_reward(qos, network_name=network)
            for network, qos in qos_all.items()
        }

    def select_best_network(self, qos_all: Dict[str, Dict[str, Any]]) -> tuple:
        """返回 (最佳网络名称, 最佳奖励值)"""
        rewards = self.calculate_all_rewards(qos_all)
        best    = max(rewards, key=rewards.get)
        return best, rewards[best]


# ── 便捷函数 ───────────────────────────────────────────────────────────────

def calculate_reward(qos: Dict[str, Any],
                     service_type: ServiceType = ServiceType.FILE_TRANSFER,
                     network_name: str = None) -> float:
    return RewardCalculator(service_type).calculate_reward(qos, network_name)


def select_best_network(qos_all: Dict[str, Dict[str, Any]],
                        service_type: ServiceType = ServiceType.FILE_TRANSFER) -> tuple:
    return RewardCalculator(service_type).select_best_network(qos_all)


# ── 自测 ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    networks_near = {
        'LTE':     {'snr_db': 20.0, 'throughput_mbps': 120.0, 'latency_ms': 25.0,  'packet_loss_rate': 0.003, 'availability': True},
        'SAT_LEO': {'snr_db': 15.0, 'throughput_mbps': 150.0, 'latency_ms': 20.0,  'packet_loss_rate': 0.005, 'availability': True},
        'SAT_GEO': {'snr_db': 12.0, 'throughput_mbps': 50.0,  'latency_ms': 600.0, 'packet_loss_rate': 0.015, 'availability': True},
        'LoRa':    {'snr_db':  8.0, 'throughput_mbps': 0.05,  'latency_ms': 200.0, 'packet_loss_rate': 0.030, 'availability': True},
        'VHF':     {'snr_db':  5.0, 'throughput_mbps': 0.01,  'latency_ms': 80.0,  'packet_loss_rate': 0.025, 'availability': True},
    }
    networks_off = {
        'LTE':     {'snr_db':-10.0, 'throughput_mbps':   0.0, 'latency_ms': 9999,  'packet_loss_rate': 1.000, 'availability': False},
        'SAT_LEO': {'snr_db': 14.0, 'throughput_mbps': 100.0, 'latency_ms': 22.0,  'packet_loss_rate': 0.007, 'availability': True},
        'SAT_GEO': {'snr_db': 11.0, 'throughput_mbps': 40.0,  'latency_ms': 580.0, 'packet_loss_rate': 0.012, 'availability': True},
        'LoRa':    {'snr_db':  7.0, 'throughput_mbps': 0.04,  'latency_ms': 190.0, 'packet_loss_rate': 0.035, 'availability': True},
        'VHF':     {'snr_db':  4.0, 'throughput_mbps': 0.008, 'latency_ms': 75.0,  'packet_loss_rate': 0.028, 'availability': True},
    }

    print("=" * 72)
    print("成本感知选网验证  (预期: 低需求业务选廉价链路，高需求选高性能链路)")
    print("=" * 72)
    for label, nets in [("近岸（LTE可用）", networks_near), ("远海（LTE不可用）", networks_off)]:
        print(f"\n【{label}】")
        for svc in [ServiceType.VIDEO_STREAMING, ServiceType.VOICE_CALL,
                    ServiceType.SENSOR_DATA, ServiceType.FILE_TRANSFER,
                    ServiceType.SAFETY_MESSAGE]:
            calc = RewardCalculator(svc)
            rewards = calc.calculate_all_rewards(nets)
            best = max(rewards, key=rewards.get)
            rank = " > ".join(f"{n}({r:+.3f})" for n, r in
                              sorted(rewards.items(), key=lambda x: -x[1]))
            print(f"  {svc.value:20s} -> {best:10s} | {rank}")

    print("\n预期结果:")
    print("  video_streaming  -> LTE/SAT_LEO（高带宽刚需）")
    print("  voice_call       -> LTE（低延迟+成本合理）")
    print("  sensor_data      -> LoRa/VHF（够用+成本最低）")
    print("  file_transfer    -> LTE/SAT_LEO（带宽优先）")
    print("  safety_message   -> VHF/LTE（低丢包+低成本）")
