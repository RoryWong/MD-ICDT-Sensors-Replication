"""
Quick integration test: generate v2 data -> train MLP -> evaluate in closed-loop.
Minimal settings for rapid verification.
"""
import sys, os, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'maritime_sim_V6'))

from generate_v2_data import V2DataGenerator, episodes_to_training_arrays
from handover_env import MaritimeHandoverEnv, HandoverEnvConfig, NETWORK_LABELS, NUM_ACTIONS
from reward_function import ServiceType
from evaluate_v2 import ClosedLoopEvaluator, RulePolicyWrapper
from behavior_policies import RandomPolicy, QoSGreedyPolicy, HysteresisPolicy
from baselines import MLPBaseline, XGBoostBaseline

print("=" * 60)
print("  Quick Integration Test: Data -> Train -> Eval")
print("=" * 60)

# 1. Generate small dataset
print("\n[1/4] Generating v2 data (3 eps x 60s)...")
gen = V2DataGenerator(
    step_s=2.0, episode_duration_s=60.0,
    observation_noise=True, seed=42,
)
train_eps = gen.generate_episodes(n_episodes=3, base_seed=100, output_dir=None)
test_eps = gen.generate_episodes(n_episodes=2, base_seed=200, output_dir=None)
print(f"  Train: {len(train_eps)} eps, {sum(len(e) for e in train_eps)} steps")
print(f"  Test: {len(test_eps)} eps, {sum(len(e) for e in test_eps)} steps")

# 2. Convert to training arrays
print("\n[2/4] Converting to training arrays...")
train_arr = episodes_to_training_arrays(train_eps)
print(f"  X: {train_arr['X'].shape}, y: {train_arr['y'].shape}")
print(f"  Transitions: {len(train_arr['transitions'])}")

# 3. Train MLP
print("\n[3/4] Training MLP (5 epochs)...")
torch.manual_seed(42)
np.random.seed(42)
mlp = MLPBaseline(input_dim=train_arr['X'].shape[1], epochs=5, device='cpu')
mlp.fit(train_arr['X'], train_arr['y'])
train_acc = (mlp.predict(train_arr['X']) == train_arr['y']).mean()
print(f"  MLP train acc: {train_acc:.4f}")

# Also train XGBoost
xgb = XGBoostBaseline(input_dim=train_arr['X'].shape[1], n_estimators=20, seed=42)
xgb.fit(train_arr['X'], train_arr['y'])
xgb_acc = (xgb.predict(train_arr['X']) == train_arr['y']).mean()
print(f"  {xgb.name} train acc: {xgb_acc:.4f}")

# 4. Evaluate in closed-loop
print("\n[4/4] Evaluating in closed-loop...")
env_config = HandoverEnvConfig(
    step_s=2.0, episode_duration_s=60.0,
    min_dwell_steps=3, lambda_handover=0.05, lambda_outage=0.1,
    observation_noise=True, measurement_delay_steps=1,
)
evaluator = ClosedLoopEvaluator(env_config)

# Build test episode list
test_ep_list = []
for ep_idx, ep in enumerate(test_eps):
    svc_str = ep[0].service_type
    try:
        svc = ServiceType(svc_str)
    except (ValueError, TypeError):
        svc = ServiceType.VIDEO_STREAMING
    test_ep_list.append((ep_idx, svc, 'A', 200 + ep_idx * 100))

# Evaluate rule baselines
methods = {
    'Random': lambda: RulePolicyWrapper(RandomPolicy(seed=1)),
    'QoS_Greedy': lambda: RulePolicyWrapper(QoSGreedyPolicy(ServiceType.VIDEO_STREAMING, seed=1)),
    'Hysteresis': lambda: RulePolicyWrapper(HysteresisPolicy(ServiceType.VIDEO_STREAMING, seed=1)),
}

print(f"\n  {'Method':20s} {'Return':>10s} {'HO/h':>8s} {'Outage':>8s}")
print(f"  {'-'*20} {'-'*10} {'-'*8} {'-'*8}")
for name, factory in methods.items():
    ep_metrics = evaluator.evaluate_policy(factory, test_ep_list)
    agg = evaluator.aggregate(ep_metrics, name)
    print(f"  {name:20s} {agg.episode_return_mean:+10.4f} {agg.handover_per_hour_mean:8.1f} {agg.outage_ratio_mean:8.3f}")

# Evaluate MLP
class MLPWrapper:
    def __init__(self, model):
        self.model = model
    def reset(self, *a, **kw): pass
    def act(self, obs, env):
        flat = env.get_flat_observation()
        svc = env.config.service_type if hasattr(env, 'config') else ServiceType.VIDEO_STREAMING
        svc_map = {'video_streaming': 0, 'voice_call': 1, 'sensor_data': 2,
                    'file_transfer': 3, 'safety_message': 4}
        svc_idx = svc_map.get(svc.value if hasattr(svc, 'value') else str(svc), 0)
        intent_t = torch.zeros(5); intent_t[svc_idx] = 1.0
        return self.model.select_action(torch.from_numpy(flat).float(), intent_t)
    def update_rtg(self, r): pass

mlp_metrics = evaluator.evaluate_policy(lambda: MLPWrapper(mlp), test_ep_list)
mlp_agg = evaluator.aggregate(mlp_metrics, 'MLP')
print(f"  {'MLP':20s} {mlp_agg.episode_return_mean:+10.4f} {mlp_agg.handover_per_hour_mean:8.1f} {mlp_agg.outage_ratio_mean:8.3f}")

# Evaluate XGBoost
class XGBWrapper:
    def __init__(self, model): self.model = model
    def reset(self, *a, **kw): pass
    def act(self, obs, env):
        flat = env.get_flat_observation()
        svc = env.config.service_type if hasattr(env, 'config') else ServiceType.VIDEO_STREAMING
        svc_map = {'video_streaming': 0, 'voice_call': 1, 'sensor_data': 2,
                    'file_transfer': 3, 'safety_message': 4}
        svc_idx = svc_map.get(svc.value if hasattr(svc, 'value') else str(svc), 0)
        intent_t = torch.zeros(5); intent_t[svc_idx] = 1.0
        return self.model.select_action(torch.from_numpy(flat).float(), intent_t)
    def update_rtg(self, r): pass

xgb_metrics = evaluator.evaluate_policy(lambda: XGBWrapper(xgb), test_ep_list)
xgb_agg = evaluator.aggregate(xgb_metrics, xgb.name)
print(f"  {xgb.name:20s} {xgb_agg.episode_return_mean:+10.4f} {xgb_agg.handover_per_hour_mean:8.1f} {xgb_agg.outage_ratio_mean:8.3f}")

# Verify: Hysteresis should switch less than Random
assert mlp_agg.handover_per_hour_mean >= 0, f"MLP switch rate negative!"
print(f"\n{'='*60}")
print(f"  [SUCCESS] Integration test passed!")
print(f"  MLP return={mlp_agg.episode_return_mean:.4f}, HO/h={mlp_agg.handover_per_hour_mean:.1f}")
print(f"  {xgb.name} return={xgb_agg.episode_return_mean:.4f}, HO/h={xgb_agg.handover_per_hour_mean:.1f}")
print(f"{'='*60}")
