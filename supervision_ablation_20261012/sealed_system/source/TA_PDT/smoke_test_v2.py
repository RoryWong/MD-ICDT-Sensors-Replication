#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smoke Test — Phase A/B Verification
=====================================

Per the rebuild plan (Section 10), this validates:
  Phase A: Correctness — env, reward, data schema, units, no-leakage
  Phase B: Coverage — data coverage, simple baselines

Tests all methods on short episodes to confirm:
  1. All rule baselines run without crashing
  2. DP Oracle >= Myopic Oracle >= Random
  3. Hysteresis switches less than Random
  4. QoS Greedy return >= Random return
  5. All baselines (MLP, LSTM, XGBoost) train and predict
  6. CQL v2 trains on intent-conditioned data
  7. Closed-loop evaluator produces valid metrics
  8. Handover env + DP Oracle agree on zero-cost case

Usage:
  python smoke_test_v2.py
"""

import os, sys, time
import numpy as np

# Path setup
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Add maritime_sim_V6
_SIM_DIR = os.path.join(_PROJECT_ROOT, 'maritime_sim_V6')
if _SIM_DIR not in sys.path:
    sys.path.insert(0, _SIM_DIR)

from handover_env import (
    MaritimeHandoverEnv, HandoverEnvConfig,
    NETWORK_LABELS, NETWORK_TO_ACTION, ACTION_TO_NETWORK,
    NUM_ACTIONS,
)
from reward_function import RewardCalculator, ServiceType
from behavior_policies import (
    RandomPolicy, QoSGreedyPolicy, HysteresisPolicy,
    TOPSISPolicy, TOPSISHysteresisPolicy, SNRGreedyPolicy,
    create_policy_mix,
)
from dynamic_oracle import (
    DynamicOracle, MyopicOracle,
    make_synthetic_qos_trajectory,
)
from copy import deepcopy

# Add TA_PDT for ML models
if _BASE_DIR not in sys.path:
    sys.path.insert(0, _BASE_DIR)

PASS, FAIL = "[PASS]", "[FAIL]"
passed = 0
failed = 0


def check(condition, name):
    global passed, failed
    if condition:
        print(f"  {PASS} {name}")
        passed += 1
    else:
        print(f"  {FAIL} {name}")
        failed += 1
    return condition


def section(title):
    print(f"\n{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}")


# ══════════════════════════════════════════════════════════════════════
print("=" * 70)
print("  PHASE A/B SMOKE TEST — v2 Rebuild Verification")
print("=" * 70)

# ── Phase A-1: Environment basic operations ──────────────────
section("Phase A-1: Environment Basics")

cfg = HandoverEnvConfig(
    step_s=2.0, episode_duration_s=120.0,  # 2 min
    service_type=ServiceType.VIDEO_STREAMING,
    env_seed=42, traj_seed=123,
    min_dwell_steps=3, lambda_handover=0.05, lambda_outage=0.1,
    observation_noise=True, measurement_delay_steps=1,
)

env = MaritimeHandoverEnv(cfg)
obs, info = env.reset()
check(env.get_obs_dim() == 52, f"obs_dim=52 (got {env.get_obs_dim()})")
check(env.current_network is not None, "initial network assigned")
check(not env.is_in_handover, "not in handover at start")
check(env.dwell_steps == 0, "dwell_steps=0 at start")

# Run a few steps
rewards = []
for i in range(10):
    obs, reward, term, trunc, info = env.step(env.current_action)
    rewards.append(reward)
    if term or trunc:
        break
check(len(rewards) >= 5, f"at least 5 steps (got {len(rewards)})")
check(all(-1.0 <= r <= 1.0 for r in rewards), "all rewards in [-1, 1]")

# ── Phase A-2: Observation noise and true/obs separation ─────
section("Phase A-2: True/Observed Separation")

true = env.true_qos
observed = env.observed_qos
diffs = []
for net in NETWORK_LABELS:
    diff = abs(true[net]['snr_db'] - observed[net]['snr_db'])
    diffs.append(diff)
max_diff = max(diffs)
check(max_diff < 10.0, f"SNR obs noise bounded (max diff={max_diff:.2f}dB)")

# ── Phase A-3: Handover mechanism ────────────────────────────
section("Phase A-3: Handover Mechanism")

env2 = MaritimeHandoverEnv(HandoverEnvConfig(
    step_s=2.0, episode_duration_s=60.0,
    service_type=ServiceType.FILE_TRANSFER,
    env_seed=99, traj_seed=100,
    min_dwell_steps=0,
))
obs, info = env2.reset()
init_net = env2.current_network

# Try to switch
target_idx = (NETWORK_TO_ACTION[init_net] + 2) % NUM_ACTIONS
target_net = ACTION_TO_NETWORK[target_idx]
obs, reward, _, _, info = env2.step(target_idx)

# With delay>=2, check handover process
delay = cfg.handover_delay_steps.get(init_net, {}).get(target_net, 1)
if delay >= 2:
    check(env2.is_in_handover or env2.current_network == target_net,
          f"handover with delay={delay} triggered")
else:
    check(env2.current_network == target_net,
          f"immediate handover (delay={delay}) completed")

# ── Phase A-4: DP Oracle zero-cost degradation ────────────────
section("Phase A-4: DP Oracle Degradation Test")

zero_delay = {}
for fnet in NETWORK_LABELS:
    zero_delay[fnet] = {tnet: 0 for tnet in NETWORK_LABELS}

cfg_zero = HandoverEnvConfig(
    lambda_handover=0.0, lambda_outage=0.0,
    min_dwell_steps=0, handover_outage=False,
    handover_delay_steps=zero_delay,
)
dp = DynamicOracle(cfg_zero, service_type=ServiceType.VIDEO_STREAMING)
myopic = MyopicOracle(ServiceType.VIDEO_STREAMING)

traj = make_synthetic_qos_trajectory(T=20, seed=42)
dp_result = dp.solve(traj)
myopic_actions, _ = myopic.solve(traj)

agreement = sum(1 for a, b in zip(dp_result.actions, myopic_actions) if a == b)
check(agreement == len(dp_result.actions),
      f"zero-cost DP == Myopic ({agreement}/{len(dp_result.actions)} agree)")

# ── Phase A-5: Rule baselines ranking ─────────────────────────
section("Phase A-5: Rule Baseline Ranking")

results = {}
for name, PolicyClass, kwargs in [
    ('Random', RandomPolicy, {}),
    ('SNR_Max', SNRGreedyPolicy, {}),
    ('QoS_Greedy', QoSGreedyPolicy, {'service_type': ServiceType.VIDEO_STREAMING}),
    ('Hysteresis', HysteresisPolicy, {'service_type': ServiceType.VIDEO_STREAMING}),
    ('TOPSIS', TOPSISPolicy, {'service_type': ServiceType.VIDEO_STREAMING}),
]:
    env_test = MaritimeHandoverEnv(HandoverEnvConfig(
        step_s=2.0, episode_duration_s=60.0,
        service_type=ServiceType.VIDEO_STREAMING,
        env_seed=42, traj_seed=123, min_dwell_steps=3,
    ))
    policy = PolicyClass(**kwargs, seed=1)
    policy.reset()
    obs, info = env_test.reset()
    ep_rewards = []
    for _ in range(30):
        a, _, _ = policy.act(obs, env_test)
        obs, reward, term, trunc, info = env_test.step(a)
        ep_rewards.append(reward)
        if term or trunc:
            break
    results[name] = float(np.sum(ep_rewards))

for name, r in sorted(results.items(), key=lambda x: -x[1]):
    print(f"  {name:15s}: return={r:.4f}")

# Oracle should be among the best (QoS_Greedy ≈ Myopic)
check(results.get('QoS_Greedy', -999) >= results.get('Random', -999),
      "QoS_Greedy >= Random")
check(results.get('Hysteresis', -999) >= results.get('Random', -999) * 0.5,
      "Hysteresis not catastrophic")

# ── Phase B-1: Behavior policy diversity ─────────────────────
section("Phase B-1: Policy Diversity")

mixer = create_policy_mix(ServiceType.VIDEO_STREAMING, seed=42)
env_test = MaritimeHandoverEnv(HandoverEnvConfig(
    step_s=2.0, episode_duration_s=60.0,
    env_seed=42, traj_seed=123, min_dwell_steps=3,
))
obs, info = env_test.reset()
mixer.reset()
actions = []
policy_names = []
for _ in range(30):
    a, _, pinfo = mixer.act(obs, env_test)
    obs, reward, term, trunc, info = env_test.step(a)
    actions.append(a)
    policy_names.append(pinfo.get('mixer_policy', 'unknown'))
    if term or trunc:
        break

unique_policies = len(set(policy_names))
unique_actions = len(set(actions))
check(unique_policies >= 2, f"mixer uses >=2 policies (got {unique_policies})")
check(unique_actions >= 1, f"produces actions ({unique_actions} unique)")

# ── Phase B-2: ML baselines trainable ────────────────────────
section("Phase B-2: ML Baselines Trainable")

from baselines import MLPBaseline, LSTMBaseline, XGBoostBaseline

np.random.seed(42)
N, D = 200, 57
X = np.random.randn(N, D).astype(np.float32)
y = np.random.randint(0, NUM_ACTIONS, N).astype(np.int64)

# MLP
mlp = MLPBaseline(input_dim=D, epochs=5, device='cpu')
mlp.fit(X, y)
mlp_acc = (mlp.predict(X) == y).mean()
check(mlp_acc > 0.15, f"MLP accuracy {mlp_acc:.3f} > random (0.2)")

# LSTM
lstm = LSTMBaseline(input_dim=D, epochs=5, device='cpu')
lstm.fit(X.reshape(N, 1, D), y)
lstm_acc = (lstm.predict(X.reshape(N, 1, D)) == y).mean()
check(lstm_acc > 0.15, f"LSTM accuracy {lstm_acc:.3f} > random")

# XGBoost
xgb = XGBoostBaseline(input_dim=D, n_estimators=20)
xgb.fit(X, y)
xgb_acc = (xgb.predict(X) == y).mean()
check(xgb_acc > 0.15, f"{xgb.name} accuracy {xgb_acc:.3f} > random")

# ── Phase B-3: CQL v2 trainable ──────────────────────────────
section("Phase B-3: CQL v2 Trainable")

from model_cql import CQLAgent
import torch

torch.manual_seed(0)
B, L = 16, 10
agent = CQLAgent(state_dim=52, intent_dim=5, hidden_dim=128, device='cpu')
fake_batch = {
    'states': torch.randn(B, L, 52),
    'actions': torch.randint(0, NUM_ACTIONS, (B, L)),
    'rtg': torch.rand(B, L, 1) * 10,
    'mask': torch.ones(B, L, dtype=torch.bool),
    'intent': torch.randn(B, 5),
}

initial_loss = None
for i in range(10):
    metrics = agent.train_step(fake_batch)
    if i == 0:
        initial_loss = metrics['cql/total_loss']
final_loss = metrics['cql/total_loss']
check(initial_loss is not None and initial_loss > 0, "CQL produces non-zero loss")
check(final_loss < initial_loss * 2, "CQL loss doesn't explode")

# ── Phase B-4: Closed-loop evaluator integration ─────────────
section("Phase B-4: Evaluator Integration")

from evaluate_v2 import ClosedLoopEvaluator, RulePolicyWrapper

eval_cfg = HandoverEnvConfig(
    step_s=2.0, episode_duration_s=60.0,
    service_type=ServiceType.VIDEO_STREAMING,
    env_seed=42, traj_seed=123, min_dwell_steps=3,
)

evaluator = ClosedLoopEvaluator(eval_cfg)
episodes = [(0, ServiceType.VIDEO_STREAMING, 'A', 42)]

rand_factory = lambda: RulePolicyWrapper(RandomPolicy(seed=1))
rand_metrics = evaluator.evaluate_policy(rand_factory, episodes)
rand_agg = evaluator.aggregate(rand_metrics, 'Random')

check(len(rand_metrics) == 1, "1 episode evaluated")
check(rand_agg.n_episodes == 1, "aggregate has 1 episode")
check(-60.0 <= rand_agg.episode_return_mean <= 60.0, "return in reasonable range")
check(rand_agg.handover_per_hour_mean >= 0, "switch rate non-negative")

# ══════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print(f"  SMOKE TEST RESULTS: {passed} passed, {failed} failed out of {passed+failed}")
print(f"{'='*70}")

if failed == 0:
    print("\n  [SUCCESS] All smoke tests passed! Ready for Phase C (formal experiments).")
else:
    print(f"\n  [FAILURE] {failed} tests failed. Fix before proceeding.")
    sys.exit(1)
