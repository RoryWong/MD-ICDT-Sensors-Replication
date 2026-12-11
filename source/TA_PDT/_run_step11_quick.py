"""
Step 11 Quick Run: 2 seeds, 10 train eps, 3 test eps, 300s duration.
Tests the full pipeline: data gen -> train (MLP, LSTM, RF, CQL) -> eval.
"""
import sys, os, json, time
import numpy as np
import torch
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'maritime_sim_V6'))

from generate_v2_data import V2DataGenerator, episodes_to_training_arrays
from handover_env import MaritimeHandoverEnv, HandoverEnvConfig, NETWORK_LABELS, NUM_ACTIONS
from reward_function import ServiceType
from evaluate_v2 import ClosedLoopEvaluator, RulePolicyWrapper
from behavior_policies import (
    RandomPolicy, QoSGreedyPolicy, HysteresisPolicy,
    TOPSISPolicy, TOPSISHysteresisPolicy, SNRGreedyPolicy,
)
from baselines import MLPBaseline, LSTMBaseline, XGBoostBaseline
from model_cql import CQLAgent

SEEDS = [0, 42]
N_TRAIN = 10
N_TEST = 3
DURATION = 300.0  # 5 min episodes
STEP_S = 2.0
INTENT_DIM = 5
STATE_DIM = 52
OUTPUT_DIR = 'experiments_v2/quick_run'

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("  STEP 11 QUICK RUN — 2 seeds, 10 train eps, 300s duration")
print("=" * 70)

# ══════════════════════════════════════════════════════════════════
# Phase 1: Generate data
# ══════════════════════════════════════════════════════════════════
print("\n[Phase 1] Generating v2 data...")
gen = V2DataGenerator(
    step_s=STEP_S, episode_duration_s=DURATION,
    observation_noise=True, measurement_delay_steps=1,
    min_dwell_steps=3, lambda_handover=0.05, lambda_outage=0.1,
    seed=42,
)

t0 = time.time()
train_eps = gen.generate_episodes(n_episodes=N_TRAIN, base_seed=42,
                                   output_dir=os.path.join(OUTPUT_DIR, 'train'))
test_eps = gen.generate_episodes(n_episodes=N_TEST, base_seed=2000,
                                  output_dir=os.path.join(OUTPUT_DIR, 'test'))
print(f"  Data generation: {time.time()-t0:.1f}s")
print(f"  Train: {len(train_eps)} eps, {sum(len(e) for e in train_eps)} steps")
print(f"  Test: {len(test_eps)} eps, {sum(len(e) for e in test_eps)} steps")

# Convert to training arrays
train_arr = episodes_to_training_arrays(train_eps)
print(f"  X shape: {train_arr['X'].shape}, transitions: {len(train_arr['transitions'])}")

# ══════════════════════════════════════════════════════════════════
# Phase 2: Train models
# ══════════════════════════════════════════════════════════════════
print("\n[Phase 2] Training models...")
trained = defaultdict(dict)

for seed in SEEDS:
    torch.manual_seed(seed)
    np.random.seed(seed)
    print(f"\n  Seed {seed}:")

    # MLP
    t0 = time.time()
    mlp = MLPBaseline(input_dim=train_arr['X'].shape[1], epochs=20, device='cpu')
    mlp.fit(train_arr['X'], train_arr['y'])
    acc = (mlp.predict(train_arr['X']) == train_arr['y']).mean()
    print(f"    MLP: acc={acc:.4f} ({time.time()-t0:.1f}s)")
    trained['MLP'][seed] = mlp

    # LSTM
    t0 = time.time()
    X_seq = np.concatenate([np.expand_dims(x, 1) for x in train_arr['X_seq']], axis=0)
    y_all = np.concatenate(train_arr['y_seq'], axis=0)
    lstm = LSTMBaseline(
        input_dim=train_arr['X'].shape[1],
        epochs=20, batch_size=32, device='cpu',
    )
    lstm.fit(X_seq, y_all)
    acc = (lstm.predict(X_seq) == y_all).mean()
    print(f"    LSTM: acc={acc:.4f} ({time.time()-t0:.1f}s)")
    trained['LSTM'][seed] = lstm

    # XGBoost/RandomForest
    t0 = time.time()
    xgb = XGBoostBaseline(input_dim=train_arr['X'].shape[1], n_estimators=100, seed=seed)
    xgb.fit(train_arr['X'], train_arr['y'])
    acc = (xgb.predict(train_arr['X']) == train_arr['y']).mean()
    print(f"    {xgb.name}: acc={acc:.4f} ({time.time()-t0:.1f}s)")
    trained['XGBoost'][seed] = xgb

    # CQL v2
    t0 = time.time()
    transitions = train_arr['transitions']
    cql = CQLAgent(state_dim=STATE_DIM, intent_dim=INTENT_DIM,
                   hidden_dim=128, device='cpu')

    n_trans = len(transitions)
    n_steps = 5000
    for step in range(n_steps):
        indices = np.random.choice(n_trans, size=min(64, n_trans), replace=False)
        B = len(indices)
        batch_states = torch.from_numpy(
            np.stack([transitions[i]['state'][:STATE_DIM] for i in indices])).float()
        batch_actions = torch.from_numpy(
            np.array([transitions[i]['action'] for i in indices])).long()
        batch_next = torch.from_numpy(
            np.stack([transitions[i]['next_state'][:STATE_DIM] for i in indices])).float()
        batch_rewards = torch.from_numpy(
            np.array([transitions[i]['reward'] for i in indices])).float()
        batch_intents = torch.from_numpy(
            np.stack([transitions[i]['intent'] for i in indices])).float()

        batch = {
            'states': torch.stack([batch_states, batch_next], dim=1),
            'actions': torch.stack([batch_actions, torch.zeros(B, dtype=torch.long)], dim=1),
            'rtg': torch.stack([
                batch_rewards.unsqueeze(1),
                torch.zeros(B, 1)
            ], dim=1),
            'mask': torch.ones(B, 2, dtype=torch.bool),
            'intent': batch_intents,
        }
        cql.train_step(batch)

        if (step + 1) % 1000 == 0:
            # Quick eval
            test_state = torch.randn(STATE_DIM)
            test_intent = torch.randn(INTENT_DIM)
            a = cql.select_action(test_state, test_intent)

    print(f"    CQL: {n_steps} steps ({time.time()-t0:.1f}s)")
    trained['CQL'][seed] = cql

# ══════════════════════════════════════════════════════════════════
# Phase 3: Evaluate in closed-loop
# ══════════════════════════════════════════════════════════════════
print("\n[Phase 3] Closed-loop evaluation...")
env_config = HandoverEnvConfig(
    step_s=STEP_S, episode_duration_s=DURATION,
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
    test_ep_list.append((ep_idx, svc, 'A', 2000 + ep_idx * 100))

all_results = {}

# Rule baselines
rule_methods = {
    'Random': lambda: RulePolicyWrapper(RandomPolicy(seed=1)),
    'SNR_Max': lambda: RulePolicyWrapper(SNRGreedyPolicy(seed=1)),
    'QoS_Greedy': lambda: RulePolicyWrapper(QoSGreedyPolicy(ServiceType.VIDEO_STREAMING, seed=1)),
    'Hysteresis': lambda: RulePolicyWrapper(HysteresisPolicy(ServiceType.VIDEO_STREAMING, seed=1)),
    'TOPSIS': lambda: RulePolicyWrapper(TOPSISPolicy(ServiceType.VIDEO_STREAMING, seed=1)),
    'TOPSIS_Hyst': lambda: RulePolicyWrapper(TOPSISHysteresisPolicy(ServiceType.VIDEO_STREAMING, seed=1)),
}

for name, factory in rule_methods.items():
    ep_metrics = evaluator.evaluate_policy(factory, test_ep_list)
    agg = evaluator.aggregate(ep_metrics, name)
    all_results[name] = {
        'return_mean': agg.episode_return_mean,
        'return_std': agg.episode_return_std,
        'ho_per_hour': agg.handover_per_hour_mean,
        'outage': agg.outage_ratio_mean,
        'tput': agg.avg_throughput_mean,
    }

# ML models (per-seed)
ml_methods = ['MLP', 'LSTM', 'XGBoost', 'CQL']
svc_map = {'video_streaming': 0, 'voice_call': 1, 'sensor_data': 2,
           'file_transfer': 3, 'safety_message': 4}

for method in ml_methods:
    all_returns = []
    for seed in SEEDS:
        model = trained[method][seed]

        class ModelWrapper:
            def __init__(self, m, meth):
                self.model = m
                self.method = meth
            def reset(self, *a, **kw): pass
            def act(self, obs, env):
                flat = env.get_flat_observation()
                svc = env.config.service_type if hasattr(env, 'config') else ServiceType.VIDEO_STREAMING
                svc_str = svc.value if hasattr(svc, 'value') else str(svc)
                svc_idx = svc_map.get(svc_str, 0)
                intent_t = torch.zeros(INTENT_DIM)
                if self.method == 'CQL':
                    intent_t[svc_idx] = 1.0
                return self.model.select_action(torch.from_numpy(flat).float(), intent_t)
            def update_rtg(self, r): pass

        wrapper = ModelWrapper(model, method)
        ep_metrics = evaluator.evaluate_policy(lambda: wrapper, test_ep_list)
        all_returns.extend([m.episode_return for m in ep_metrics])

    agg = evaluator.aggregate(ep_metrics, method)
    all_results[method] = {
        'return_mean': float(np.mean(all_returns)),
        'return_std': float(np.std(all_returns)),
        'ho_per_hour': agg.handover_per_hour_mean,
        'outage': agg.outage_ratio_mean,
        'tput': agg.avg_throughput_mean,
        'n_seeds': len(SEEDS),
    }

# ══════════════════════════════════════════════════════════════════
# Print results
# ══════════════════════════════════════════════════════════════════
print(f"\n{'='*90}")
print(f"  STEP 11 RESULTS — {len(SEEDS)} seeds, {N_TRAIN} train / {N_TEST} test eps, {DURATION}s")
print(f"{'='*90}")
print(f"  {'Method':20s} {'Return':>10s} {'Std':>8s} {'HO/h':>8s} {'Outage':>8s} {'Tput(Mbps)':>10s}")
print(f"  {'-'*20} {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*10}")

sorted_methods = sorted(all_results.items(), key=lambda x: -x[1]['return_mean'])
for name, r in sorted_methods:
    print(f"  {name:20s} {r['return_mean']:+10.4f} {r['return_std']:8.4f} "
          f"{r['ho_per_hour']:8.1f} {r['outage']:8.3f} {r['tput']:10.2f}")
print(f"{'='*90}")

# Save
with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w') as f:
    json.dump(all_results, f, indent=2)
print(f"\n  Results saved to {OUTPUT_DIR}/results.json")
print("  [DONE] Step 11 quick run complete!")
