"""
Step 11 Production Experiment: 30 train / 10 test eps @ 1800s, 3 seeds.
Optimized for CPU runtime (~30-40 min total).
"""
import sys, os, json, time
import numpy as np
import torch
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'maritime_sim_V6'))

from generate_v2_data import V2DataGenerator, episodes_to_training_arrays
from handover_env import HandoverEnvConfig, NETWORK_LABELS
from reward_function import ServiceType
from evaluate_v2 import ClosedLoopEvaluator, RulePolicyWrapper
from behavior_policies import (
    RandomPolicy, QoSGreedyPolicy, HysteresisPolicy,
    TOPSISPolicy, TOPSISHysteresisPolicy, SNRGreedyPolicy,
)
from baselines import MLPBaseline, LSTMBaseline, XGBoostBaseline
from model_cql import CQLAgent

# Config
SEEDS = [0, 42, 123]
N_TRAIN = 30
N_TEST = 10
DURATION = 1800.0
STEP_S = 2.0
STATE_DIM = 52
INTENT_DIM = 5
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'experiments_v2', 'production')
os.makedirs(OUTPUT_DIR, exist_ok=True)

t_total = time.time()
print("=" * 70)
print(f"  STEP 11 PRODUCTION RUN — {len(SEEDS)} seeds, {N_TRAIN} train / {N_TEST} test @ {DURATION}s")
print("=" * 70)

# ════════════════════════════════════════════════════════════
# Phase 1: Generate data
# ════════════════════════════════════════════════════════════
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
print(f"  Data gen: {time.time()-t0:.1f}s, Train: {len(train_eps)} eps, Test: {len(test_eps)} eps")

train_arr = episodes_to_training_arrays(train_eps)
print(f"  X: {train_arr['X'].shape}, transitions: {len(train_arr['transitions'])}")

# Save norm stats
stats = {
    'state_mean': train_arr['X'].mean(axis=0).tolist(),
    'state_std': np.maximum(train_arr['X'].std(axis=0), 1e-8).tolist(),
    'rtg_mean': float(train_arr['rtg'].mean()),
    'rtg_std': float(max(train_arr['rtg'].std(), 1e-8)),
}
with open(os.path.join(OUTPUT_DIR, 'norm_stats.json'), 'w') as f:
    json.dump(stats, f)

# ════════════════════════════════════════════════════════════
# Phase 2: Train models
# ════════════════════════════════════════════════════════════
print("\n[Phase 2] Training models...")
trained = defaultdict(dict)

for seed in SEEDS:
    torch.manual_seed(seed); np.random.seed(seed)
    ts = time.time()
    print(f"\n  Seed {seed}:")

    # MLP
    t0 = time.time()
    mlp = MLPBaseline(input_dim=train_arr['X'].shape[1], epochs=30, device='cpu')
    mlp.fit(train_arr['X'], train_arr['y'])
    print(f"    MLP: {(time.time()-t0):.0f}s")
    trained['MLP'][seed] = mlp

    # LSTM
    t0 = time.time()
    X_seq = np.concatenate([np.expand_dims(x,1) for x in train_arr['X_seq']], axis=0)
    y_seq = np.concatenate(train_arr['y_seq'], axis=0)
    lstm = LSTMBaseline(input_dim=train_arr['X'].shape[1], epochs=30, batch_size=32, device='cpu')
    lstm.fit(X_seq, y_seq)
    print(f"    LSTM: {(time.time()-t0):.0f}s")
    trained['LSTM'][seed] = lstm

    # RF
    t0 = time.time()
    rf = XGBoostBaseline(input_dim=train_arr['X'].shape[1], n_estimators=200, seed=seed)
    rf.fit(train_arr['X'], train_arr['y'])
    print(f"    {rf.name}: {(time.time()-t0):.0f}s")
    trained['RF'][seed] = rf

    # CQL
    t0 = time.time()
    trans = train_arr['transitions']; n = len(trans)
    cql = CQLAgent(state_dim=STATE_DIM, intent_dim=INTENT_DIM, hidden_dim=256, device='cpu')
    n_steps = 15000; bs = min(128, n)
    for step in range(n_steps):
        idx = np.random.choice(n, size=bs, replace=False)
        B = len(idx)
        s = torch.from_numpy(np.stack([trans[i]['state'][:STATE_DIM] for i in idx])).float()
        a = torch.from_numpy(np.array([trans[i]['action'] for i in idx])).long()
        sn = torch.from_numpy(np.stack([trans[i]['next_state'][:STATE_DIM] for i in idx])).float()
        r = torch.from_numpy(np.array([trans[i]['reward'] for i in idx])).float()
        intent = torch.from_numpy(np.stack([trans[i]['intent'] for i in idx])).float()
        batch = {
            'states': torch.stack([s, sn], dim=1),
            'actions': torch.stack([a, torch.zeros(B,dtype=torch.long)], dim=1),
            'rtg': torch.cat([r.unsqueeze(1), torch.zeros(B,1)], dim=1).unsqueeze(-1),
            'mask': torch.ones(B,2,dtype=torch.bool),
            'intent': intent,
        }
        metrics = cql.train_step(batch)
        if (step+1) % 3000 == 0:
            print(f"    CQL {step+1}/{n_steps}: loss={metrics.get('cql/total_loss',0):.4f}")
    print(f"    CQL: {(time.time()-t0):.0f}s")
    trained['CQL'][seed] = cql

    print(f"  Seed {seed} total: {(time.time()-ts):.0f}s")

# Save models
mdir = os.path.join(OUTPUT_DIR, 'models')
os.makedirs(mdir, exist_ok=True)
for method in trained:
    for seed in trained[method]:
        p = os.path.join(mdir, f'{method}_seed{seed}.pth')
        torch.save(trained[method][seed], p)
print(f"\n  Models saved to {mdir}")

# ════════════════════════════════════════════════════════════
# Phase 3: Closed-loop evaluation
# ════════════════════════════════════════════════════════════
print("\n[Phase 3] Closed-loop evaluation...")
env_cfg = HandoverEnvConfig(
    step_s=STEP_S, episode_duration_s=DURATION,
    min_dwell_steps=3, lambda_handover=0.05, lambda_outage=0.1,
    observation_noise=True, measurement_delay_steps=1,
)
evaluator = ClosedLoopEvaluator(env_cfg)

test_ep_list = []
svc_map = {'video_streaming':0,'voice_call':1,'sensor_data':2,'file_transfer':3,'safety_message':4}
for ep_idx, ep in enumerate(test_eps):
    svc_str = ep[0].service_type
    try: svc = ServiceType(svc_str)
    except: svc = ServiceType.VIDEO_STREAMING
    test_ep_list.append((ep_idx, svc, 'A', 2000+ep_idx*100))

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
    t0 = time.time()
    metrics = evaluator.evaluate_policy(factory, test_ep_list)
    agg = evaluator.aggregate(metrics, name)
    all_results[name] = {
        'return_mean': agg.episode_return_mean, 'return_std': agg.episode_return_std,
        'ho_per_hour': agg.handover_per_hour_mean, 'outage': agg.outage_ratio_mean,
        'tput': agg.avg_throughput_mean, 'n_seeds': 1,
    }
    print(f"  {name:20s}: {(time.time()-t0):.0f}s  Ret={agg.episode_return_mean:+.2f}  HO/h={agg.handover_per_hour_mean:.1f}")

# ML models
for method in ['MLP', 'LSTM', 'RF', 'CQL']:
    if method not in trained: continue
    all_metrics = []
    t0 = time.time()
    for seed in SEEDS:
        if seed not in trained[method]: continue
        model = trained[method][seed]
        class W:
            def __init__(s, m): s.m = m
            def reset(s,*a,**k): pass
            def act(s, obs, env):
                flat = env.get_flat_observation()
                svc = env.config.service_type if hasattr(env,'config') else ServiceType.VIDEO_STREAMING
                svc_str = svc.value if hasattr(svc,'value') else str(svc)
                svc_idx = svc_map.get(svc_str,0)
                it = torch.zeros(INTENT_DIM); it[svc_idx] = 1.0
                return s.m.select_action(torch.from_numpy(flat).float(), it)
            def update_rtg(s,r): pass
        eps = evaluator.evaluate_policy(lambda: W(model), test_ep_list)
        all_metrics.extend(eps)
    rets = [m.episode_return for m in all_metrics]
    hos = [m.handover_per_hour for m in all_metrics]
    outs = [m.outage_ratio for m in all_metrics]
    tputs = [m.avg_throughput_mbps for m in all_metrics]
    all_results[method] = {
        'return_mean': float(np.mean(rets)), 'return_std': float(np.std(rets)),
        'ho_per_hour': float(np.mean(hos)), 'outage': float(np.mean(outs)),
        'tput': float(np.mean(tputs)), 'n_seeds': len(SEEDS),
    }
    print(f"  {method:20s}: {(time.time()-t0):.0f}s  Ret={all_results[method]['return_mean']:+.2f} +-{all_results[method]['return_std']:.2f}  HO/h={all_results[method]['ho_per_hour']:.1f}")

# ════════════════════════════════════════════════════════════
# Results
# ════════════════════════════════════════════════════════════
print(f"\n{'='*90}")
print(f"  STEP 11 RESULTS — {len(SEEDS)} seeds, {N_TRAIN} train/{N_TEST} test @ {DURATION}s")
print(f"{'='*90}")
print(f"  {'Method':20s} {'Return':>10s} {'Std':>8s} {'HO/h':>8s} {'Outage':>8s} {'Tput':>8s}")
print(f"  {'-'*20} {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
for name, r in sorted(all_results.items(), key=lambda x: -x[1]['return_mean']):
    print(f"  {name:20s} {r['return_mean']:+10.2f} {r['return_std']:8.2f} {r['ho_per_hour']:8.1f} {r['outage']:8.3f} {r['tput']:8.1f}")
print(f"{'='*90}")

with open(os.path.join(OUTPUT_DIR, 'step11_results.json'), 'w') as f:
    json.dump(all_results, f, indent=2)

print(f"\n  Total time: {(time.time()-t_total)/60:.1f} min")
print(f"  [DONE] Results saved to {OUTPUT_DIR}/step11_results.json")
