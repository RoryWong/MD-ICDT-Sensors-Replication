#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Behavior Policies for Offline Data Generation
==============================================

Unified interface for all behavior policies used to generate offline
training data in the closed-loop MaritimeHandoverEnv.

Each policy implements:
    act(observation, env) -> (action, prob, info)

Available policies:
    - RandomPolicy: uniform random
    - RoundRobinPolicy: cycles through networks
    - MyopicGreedyPolicy: per-step best QoS (epsilon-greedy variant)
    - QoSGreedyPolicy: always picks best QoS network
    - HysteresisPolicy: switches only when gain exceeds threshold
    - TOPSISPolicy: multi-criteria decision making
    - TOPSISHysteresisPolicy: TOPSIS + hysteresis threshold
    - DynamicOraclePolicy: DP optimal (expert demonstrations)
    - EpsilonGreedyPolicy: wrapper adding exploration to any base policy

Usage:
    from behavior_policies import HysteresisPolicy, PolicyMixer
    policy = HysteresisPolicy(service_type=ServiceType.VIDEO_STREAMING)
    action, prob, info = policy.act(obs, env)
"""

from __future__ import annotations
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple
from abc import ABC, abstractmethod

import numpy as np

from handover_env import (
    MaritimeHandoverEnv, HandoverEnvConfig,
    NETWORK_LABELS, NETWORK_TO_ACTION, ACTION_TO_NETWORK, NUM_ACTIONS, NO_LINK,
    QOS_FIELDS,
)
from reward_function import RewardCalculator, ServiceType, calculate_reward


# ══════════════════════════════════════════════════════════════════════
# Base class
# ══════════════════════════════════════════════════════════════════════

class BehaviorPolicy(ABC):
    """Abstract base for all behavior policies."""

    def __init__(self, name: str = "BasePolicy", seed: Optional[int] = None):
        self.name = name
        self._rng = np.random.RandomState(seed)
        self._total_acts = 0
        self._total_switches = 0
        self._prev_action: Optional[int] = None

    @abstractmethod
    def act(self, obs: Dict[str, np.ndarray],
            env: MaritimeHandoverEnv) -> Tuple[int, float, Dict[str, Any]]:
        """Return (action, action_probability, policy_info)."""
        ...

    def reset(self):
        """Reset per-episode state."""
        self._prev_action = None
        self._total_acts = 0
        self._total_switches = 0

    @property
    def switch_rate(self) -> float:
        if self._total_acts <= 1:
            return 0.0
        return self._total_switches / max(self._total_acts - 1, 1)


def _visible_qos(obs: Dict[str, np.ndarray], env: MaritimeHandoverEnv,
                 source: str) -> Dict[str, Dict[str, float]]:
    """Return policy information under an explicit observation contract."""
    if source == "true":
        return env.true_qos
    if source != "observed":
        raise ValueError("qos_source must be 'observed' or 'true'")
    matrix = np.asarray(obs["observed_qos"], dtype=np.float64)
    mask = np.asarray(obs.get("measurement_mask", np.ones(NUM_ACTIONS)), dtype=np.float64)
    result: Dict[str, Dict[str, float]] = {}
    for index, network in enumerate(NETWORK_LABELS):
        result[network] = {
            field: float(matrix[index, field_index])
            for field_index, field in enumerate(QOS_FIELDS)
        }
        if mask[index] < 0.5:
            result[network]["availability"] = 0.0
    return result


def _refresh_intent(policy: Any, env: MaritimeHandoverEnv) -> None:
    """Keep deployable rules aligned with a within-episode intent change."""
    if not np.allclose(policy.reward_calc.intent_vector, env.current_intent):
        policy.reward_calc = RewardCalculator(
            env.config.service_type, intent_vector=env.current_intent,
        )


# ══════════════════════════════════════════════════════════════════════
# Simple policies
# ══════════════════════════════════════════════════════════════════════

class RandomPolicy(BehaviorPolicy):
    """Uniform random action selection."""

    def __init__(self, seed: Optional[int] = None):
        super().__init__("Random", seed)

    def act(self, obs, env):
        a = self._rng.randint(0, NUM_ACTIONS)
        self._update_stats(a)
        return a, 1.0 / NUM_ACTIONS, {'policy': 'random'}

    def _update_stats(self, a):
        if self._prev_action is not None and a != self._prev_action:
            self._total_switches += 1
        self._total_acts += 1
        self._prev_action = a


class RoundRobinPolicy(BehaviorPolicy):
    """Cycle through networks in fixed order."""

    def __init__(self, seed: Optional[int] = None):
        super().__init__("RoundRobin", seed)
        self._next = 0

    def act(self, obs, env):
        a = self._next
        self._next = (self._next + 1) % NUM_ACTIONS
        self._update_stats(a)
        return a, 1.0, {'policy': 'round_robin'}

    def reset(self):
        super().reset()
        self._next = 0

    def _update_stats(self, a):
        if self._prev_action is not None and a != self._prev_action:
            self._total_switches += 1
        self._total_acts += 1
        self._prev_action = a


class QoSGreedyPolicy(BehaviorPolicy):
    """Always select the network with highest immediate reward."""

    def __init__(self, service_type: ServiceType = ServiceType.VIDEO_STREAMING,
                 seed: Optional[int] = None,
                 intent_vector: Optional[Sequence[float]] = None,
                 qos_source: str = "observed"):
        super().__init__("QoSGreedy", seed)
        self.reward_calc = RewardCalculator(service_type, intent_vector)
        self.qos_source = qos_source

    def act(self, obs, env):
        _refresh_intent(self, env)
        qos = _visible_qos(obs, env, self.qos_source)
        best_net, _ = self.reward_calc.select_best_network(qos)
        a = NETWORK_TO_ACTION[best_net]
        self._update_stats(a)
        return a, 1.0, {'policy': 'qos_greedy', 'best_net': best_net}

    def _update_stats(self, a):
        if self._prev_action is not None and a != self._prev_action:
            self._total_switches += 1
        self._total_acts += 1
        self._prev_action = a


class MyopicGreedyPolicy(BehaviorPolicy):
    """Epsilon-greedy over myopic QoS-best action."""

    def __init__(self, service_type: ServiceType = ServiceType.VIDEO_STREAMING,
                 epsilon: float = 0.1, seed: Optional[int] = None,
                 intent_vector: Optional[Sequence[float]] = None,
                 qos_source: str = "observed"):
        super().__init__(f"MyopicGreedy(eps={epsilon})", seed)
        self.reward_calc = RewardCalculator(service_type, intent_vector)
        self.epsilon = epsilon
        self.qos_source = qos_source

    def act(self, obs, env):
        _refresh_intent(self, env)
        qos = _visible_qos(obs, env, self.qos_source)
        best_net, _ = self.reward_calc.select_best_network(qos)
        greedy_action = NETWORK_TO_ACTION[best_net]
        if self._rng.random() < self.epsilon:
            a = self._rng.randint(0, NUM_ACTIONS)
            info = {'policy': 'myopic_explore'}
        else:
            a = greedy_action
            info = {'policy': 'myopic_greedy', 'best_net': best_net}

        prob = ((1.0 - self.epsilon) + self.epsilon / NUM_ACTIONS
                if a == greedy_action else self.epsilon / NUM_ACTIONS)
        self._update_stats(a)
        return a, prob, info

    def _update_stats(self, a):
        if self._prev_action is not None and a != self._prev_action:
            self._total_switches += 1
        self._total_acts += 1
        self._prev_action = a


# ══════════════════════════════════════════════════════════════════════
# Hysteresis policy
# ══════════════════════════════════════════════════════════════════════

class HysteresisPolicy(BehaviorPolicy):
    """
    Hysteresis-based network selection.

    Only switches to a new network if:
      1. Minimum dwell constraint is satisfied (env managed)
      2. The new network's reward exceeds current by `hysteresis_threshold`
    """

    def __init__(self, service_type: ServiceType = ServiceType.VIDEO_STREAMING,
                 hysteresis_threshold: float = 0.1,
                 seed: Optional[int] = None,
                 intent_vector: Optional[Sequence[float]] = None,
                 qos_source: str = "observed"):
        super().__init__(f"Hysteresis(thresh={hysteresis_threshold})", seed)
        self.reward_calc = RewardCalculator(service_type, intent_vector)
        self.threshold = hysteresis_threshold
        self.qos_source = qos_source

    def act(self, obs, env):
        _refresh_intent(self, env)
        qos = _visible_qos(obs, env, self.qos_source)
        current_net = env.current_network

        # Compute reward for current network
        if current_net is not None:
            cur_qos = qos.get(current_net, {})
            cur_reward = self.reward_calc.calculate_reward(cur_qos, network_name=current_net)
        else:
            cur_reward = -1.0

        # Find best alternative
        best_net, best_reward = self.reward_calc.select_best_network(qos)

        if current_net is None or best_reward > cur_reward + self.threshold:
            a = NETWORK_TO_ACTION[best_net]
            info = {'policy': 'hysteresis_switch', 'from': current_net, 'to': best_net}
        else:
            a = NETWORK_TO_ACTION.get(current_net, NETWORK_TO_ACTION[best_net])
            info = {'policy': 'hysteresis_stay', 'current': current_net}

        self._update_stats(a)
        return a, 1.0, info

    def _update_stats(self, a):
        if self._prev_action is not None and a != self._prev_action:
            self._total_switches += 1
        self._total_acts += 1
        self._prev_action = a


# ══════════════════════════════════════════════════════════════════════
# TOPSIS policies
# ══════════════════════════════════════════════════════════════════════

class TOPSISPolicy(BehaviorPolicy):
    """
    Technique for Order Preference by Similarity to Ideal Solution.

    Multi-criteria decision making over throughput, latency, PLR, SNR, cost.
    """

    def __init__(self, service_type: ServiceType = ServiceType.VIDEO_STREAMING,
                 seed: Optional[int] = None,
                 intent_vector: Optional[Sequence[float]] = None,
                 qos_source: str = "observed"):
        super().__init__("TOPSIS", seed)
        self.reward_calc = RewardCalculator(service_type, intent_vector)
        self.qos_source = qos_source

    def act(self, obs, env):
        _refresh_intent(self, env)
        qos_all = _visible_qos(obs, env, self.qos_source)

        # Build decision matrix: 5 networks x 5 criteria
        criteria = np.zeros((NUM_ACTIONS, 5), dtype=np.float64)
        for i, net in enumerate(NETWORK_LABELS):
            qos = qos_all.get(net, {})
            criteria[i, 0] = qos.get('throughput_mbps', 0)     # benefit
            criteria[i, 1] = 1.0 / max(qos.get('latency_ms', 1), 0.1)  # benefit (inverse)
            criteria[i, 2] = 1.0 - qos.get('packet_loss_rate', 1)  # benefit
            criteria[i, 3] = qos.get('snr_db', -20)            # benefit
            criteria[i, 4] = 1.0 - RewardCalculator.NETWORK_COST.get(net, 0.5)  # benefit

        # Use the service weights for criteria weighting
        w = self.reward_calc.weights
        weights = np.array([
            w.get('throughput', 0.2),
            w.get('latency', 0.2),
            w.get('packet_loss', 0.2),
            w.get('snr', 0.2),
            w.get('cost', 0.2),
        ])

        # Normalize and weight
        norm = criteria / np.sqrt((criteria ** 2).sum(axis=0) + 1e-12)
        weighted = norm * weights

        # Ideal best and worst
        ideal_best = weighted.max(axis=0)
        ideal_worst = weighted.min(axis=0)

        # Distance to ideal
        d_best = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
        d_worst = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))

        # Closeness coefficient
        scores = d_worst / (d_best + d_worst + 1e-12)
        a = int(np.argmax(scores))

        self._update_stats(a)
        return a, 1.0, {'policy': 'topsis', 'scores': scores.tolist()}

    def _update_stats(self, a):
        if self._prev_action is not None and a != self._prev_action:
            self._total_switches += 1
        self._total_acts += 1
        self._prev_action = a


class TOPSISHysteresisPolicy(BehaviorPolicy):
    """TOPSIS + hysteresis: only switch if best TOPSIS score exceeds current + threshold."""

    def __init__(self, service_type: ServiceType = ServiceType.VIDEO_STREAMING,
                 hysteresis_threshold: float = 0.05,
                 seed: Optional[int] = None,
                 intent_vector: Optional[Sequence[float]] = None,
                 qos_source: str = "observed"):
        super().__init__(f"TOPSIS+Hysteresis(thresh={hysteresis_threshold})", seed)
        self._topsis = TOPSISPolicy(service_type, seed, intent_vector, qos_source=qos_source)
        self.threshold = hysteresis_threshold

    def act(self, obs, env):
        # Get TOPSIS scores for all networks
        _, _, topsis_info = self._topsis.act(obs, env)
        scores = np.array(topsis_info['scores'])
        best_idx = int(np.argmax(scores))
        best_score = scores[best_idx]

        current_net = env.current_network
        if current_net is not None:
            cur_idx = NETWORK_TO_ACTION.get(current_net, best_idx)
            cur_score = scores[cur_idx]
        else:
            cur_score = -1.0

        if best_score > cur_score + self.threshold:
            a = best_idx
            info = {'policy': 'topsis_hyst_switch', 'best_score': float(best_score)}
        else:
            a = NETWORK_TO_ACTION.get(current_net, best_idx)
            info = {'policy': 'topsis_hyst_stay', 'current_score': float(cur_score)}

        self._update_stats(a)
        return a, 1.0, info

    def _update_stats(self, a):
        if self._prev_action is not None and a != self._prev_action:
            self._total_switches += 1
        self._total_acts += 1
        self._prev_action = a


# ══════════════════════════════════════════════════════════════════════
# Oracle expert policy
# ══════════════════════════════════════════════════════════════════════

class DynamicOraclePolicy(BehaviorPolicy):
    """
    DP-optimal policy for expert demonstrations.

    NOTE: This requires the full future trajectory, so it can only be used
    in offline data generation (where the full trajectory is known).
    Uses a pre-computed optimal action sequence.
    """

    def __init__(self, optimal_actions: List[int], seed: Optional[int] = None):
        super().__init__("DynamicOracle", seed)
        self._actions = list(optimal_actions)
        self._step = 0

    def act(self, obs, env):
        if self._step >= len(self._actions):
            a = self._actions[-1] if self._actions else 0
        else:
            a = self._actions[self._step]
        self._step += 1
        self._update_stats(a)
        return a, 1.0, {'policy': 'dp_oracle', 'step': self._step - 1}

    def reset(self):
        super().reset()
        self._step = 0

    def _update_stats(self, a):
        if self._prev_action is not None and a != self._prev_action:
            self._total_switches += 1
        self._total_acts += 1
        self._prev_action = a


class SNRGreedyPolicy(BehaviorPolicy):
    """Always select the network with highest SNR (RSSI-based baseline)."""

    def __init__(self, seed: Optional[int] = None, qos_source: str = "observed"):
        super().__init__("SNRGreedy", seed)
        self.qos_source = qos_source

    def act(self, obs, env):
        qos_all = _visible_qos(obs, env, self.qos_source)
        best_snr = -np.inf
        best_net = NETWORK_LABELS[0]
        for net in NETWORK_LABELS:
            snr = qos_all.get(net, {}).get('snr_db', -20.0)
            if snr > best_snr:
                best_snr = snr
                best_net = net
        a = NETWORK_TO_ACTION[best_net]
        self._update_stats(a)
        return a, 1.0, {'policy': 'snr_max', 'snr_db': best_snr}

    def _update_stats(self, a):
        if self._prev_action is not None and a != self._prev_action:
            self._total_switches += 1
        self._total_acts += 1
        self._prev_action = a


# ══════════════════════════════════════════════════════════════════════
# Policy Mixer (for mixed behavior data generation)
# ══════════════════════════════════════════════════════════════════════

class PolicyMixer(BehaviorPolicy):
    """
    Mixes multiple behavior policies according to configurable weights.

    Usage:
        mixer = PolicyMixer([
            (QoSGreedyPolicy(), 0.3),
            (HysteresisPolicy(), 0.3),
            (RandomPolicy(), 0.2),
            (TOPSISPolicy(), 0.2),
        ])
        action, prob, info = mixer.act(obs, env)
    """

    def __init__(self, policies: List[Tuple[BehaviorPolicy, float]],
                 seed: Optional[int] = None):
        super().__init__("PolicyMixer", seed)
        self._policies = [p for p, _ in policies]
        weights = np.array([w for _, w in policies], dtype=np.float64)
        self._weights = weights / weights.sum()  # normalize
        self._current_policy_idx = 0

    def act(self, obs, env):
        # Sample which policy to use
        idx = self._rng.choice(len(self._policies), p=self._weights)
        self._current_policy_idx = idx
        a, prob, info = self._policies[idx].act(obs, env)
        info['mixer_policy'] = self._policies[idx].name
        info['mixer_policy_idx'] = idx
        self._update_stats(a)
        return a, prob, info

    def reset(self):
        super().reset()
        for p in self._policies:
            p.reset()

    def _update_stats(self, a):
        if self._prev_action is not None and a != self._prev_action:
            self._total_switches += 1
        self._total_acts += 1
        self._prev_action = a

    @property
    def policies(self) -> List[BehaviorPolicy]:
        return self._policies

    @property
    def weights(self) -> np.ndarray:
        return self._weights.copy()


# ══════════════════════════════════════════════════════════════════════
# Factory
# ══════════════════════════════════════════════════════════════════════

def create_policy_mix(service_type: ServiceType = ServiceType.VIDEO_STREAMING,
                      mix_weights: Optional[Dict[str, float]] = None,
                      seed: Optional[int] = None,
                      intent_vector: Optional[Sequence[float]] = None,
                      qos_source: str = "observed") -> PolicyMixer:
    """
    Create a default mixed behavior policy.

    Default mix (balanced coverage):
      - QoSGreedy: 25%
      - Hysteresis: 25%
      - TOPSIS: 15%
      - TOPSIS+Hysteresis: 15%
      - Random: 10%
      - SNRGreedy: 10%
    """
    if mix_weights is None:
        mix_weights = {
            'qos_greedy': 0.25,
            'hysteresis': 0.25,
            'topsis': 0.15,
            'topsis_hysteresis': 0.15,
            'random': 0.10,
            'snr_greedy': 0.10,
        }

    policies: List[Tuple[BehaviorPolicy, float]] = []
    for name, weight in mix_weights.items():
        if weight <= 0:
            continue
        if name == 'qos_greedy':
            policies.append((QoSGreedyPolicy(service_type, seed, intent_vector, qos_source), weight))
        elif name == 'hysteresis':
            policies.append((HysteresisPolicy(service_type, seed=seed, intent_vector=intent_vector, qos_source=qos_source), weight))
        elif name == 'topsis':
            policies.append((TOPSISPolicy(service_type, seed, intent_vector, qos_source), weight))
        elif name == 'topsis_hysteresis':
            policies.append((TOPSISHysteresisPolicy(
                service_type, seed=seed, intent_vector=intent_vector,
                qos_source=qos_source,
            ), weight))
        elif name == 'random':
            policies.append((RandomPolicy(seed), weight))
        elif name == 'snr_greedy':
            policies.append((SNRGreedyPolicy(seed, qos_source=qos_source), weight))
        elif name == 'round_robin':
            policies.append((RoundRobinPolicy(seed), weight))
        else:
            raise ValueError(f"Unknown policy: {name}")

    return PolicyMixer(policies, seed)


# ══════════════════════════════════════════════════════════════════════
# Self-test
# ══════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')

    print("=" * 70)
    print("  Behavior Policies Self-Test")
    print("=" * 70)

    # Create a short env instance
    from handover_env import HandoverEnvConfig
    cfg = HandoverEnvConfig(
        step_s=2.0, episode_duration_s=60.0,
        service_type=ServiceType.VIDEO_STREAMING,
        env_seed=42, traj_seed=123,
        min_dwell_steps=0,
    )

    def _test_policy(policy, env, n_steps=20):
        obs, info = env.reset()
        policy.reset()
        actions = []
        for _ in range(n_steps):
            a, prob, pinfo = policy.act(obs, env)
            obs, reward, term, trunc, info = env.step(a)
            actions.append(a)
            if term or trunc:
                break
        switches = sum(1 for i in range(1, len(actions))
                       if actions[i] != actions[i-1])
        return actions, switches

    # Test each policy
    policies_to_test = [
        RandomPolicy(seed=1),
        RoundRobinPolicy(seed=1),
        QoSGreedyPolicy(ServiceType.VIDEO_STREAMING, seed=1),
        MyopicGreedyPolicy(ServiceType.VIDEO_STREAMING, epsilon=0.2, seed=1),
        HysteresisPolicy(ServiceType.VIDEO_STREAMING, hysteresis_threshold=0.1, seed=1),
        TOPSISPolicy(ServiceType.VIDEO_STREAMING, seed=1),
        TOPSISHysteresisPolicy(ServiceType.VIDEO_STREAMING, seed=1),
        SNRGreedyPolicy(seed=1),
    ]

    for policy in policies_to_test:
        env = MaritimeHandoverEnv(cfg)
        actions, switches = _test_policy(policy, env, n_steps=20)
        nets = [ACTION_TO_NETWORK[a] for a in actions]
        unique = len(set(nets))
        print(f"  {policy.name:30s}: {len(actions)} steps, "
              f"{switches} switches, {unique} unique nets, "
              f"nets={nets[:6]}...")

    # Test mixer
    print("\n  Policy Mixer test:")
    mixer = create_policy_mix(ServiceType.VIDEO_STREAMING, seed=1)
    env = MaritimeHandoverEnv(cfg)
    actions, switches = _test_policy(mixer, env, n_steps=30)
    nets = [ACTION_TO_NETWORK[a] for a in actions]
    print(f"  {mixer.name:30s}: {len(actions)} steps, "
          f"{switches} switches, nets={nets[:8]}...")

    print(f"\n  All behavior policies functional!")
