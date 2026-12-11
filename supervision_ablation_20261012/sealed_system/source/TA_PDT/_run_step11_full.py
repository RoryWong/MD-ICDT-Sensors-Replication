"""
Step 11 Full Experiment: 5 seeds, 60 train / 15 test episodes @ 1800s.
Runs all methods (rule baselines + MLP, LSTM, RF, CQL) with full training.

Usage:
  python _run_step11_full.py
  python _run_step11_full.py --quick  (reduced settings for testing)
"""
import sys, os, json, time, argparse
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
from dynamic_oracle import DynamicOracle, MyopicOracle, make_synthetic_qos_trajectory


def build_config(args):
    """Build experiment configuration."""
    if args.quick:
        return {
            'seeds': [0, 42],
            'n_train': 10,
            'n_test': 3,
            'duration': 300.0,
            'mlp_epochs': 10,
            'lstm_epochs': 10,
            'rf_estimators': 50,
            'cql_steps': 3000,
            'output_dir': 'experiments_v2/quick',
        }
    return {
        'seeds': [int(x.strip()) for x in args.seeds.split(',')],
        'n_train': args.train_eps,
        'n_test': args.test_eps,
        'duration': float(args.duration),
        'mlp_epochs': 30,
        'lstm_epochs': 30,
        'rf_estimators': 200,
        'cql_steps': args.cql_steps,
        'output_dir': args.output_dir,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--seeds', type=str, default='0,7,42,123,456')
    parser.add_argument('--train-eps', type=int, default=60)
    parser.add_argument('--test-eps', type=int, default=15)
    parser.add_argument('--duration', type=int, default=1800)
    parser.add_argument('--cql-steps', type=int, default=20000)
    parser.add_argument('--output-dir', type=str, default='experiments_v2/full_run')
    parser.add_argument('--skip-data-gen', action='store_true')
    parser.add_argument('--skip-training', action='store_true')
    parser.add_argument('--eval-only', action='store_true')
    args = parser.parse_args()

    CFG = build_config(args)
    SEEDS = CFG['seeds']
    os.makedirs(CFG['output_dir'], exist_ok=True)

    STATE_DIM = 52
    INTENT_DIM = 5
    STEP_S = 2.0

    print("=" * 70)
    print(f"  STEP 11 FULL EXPERIMENT — {len(SEEDS)} seeds")
    print(f"  Train: {CFG['n_train']} eps x {CFG['duration']}s")
    print(f"  Test: {CFG['n_test']} eps x {CFG['duration']}s")
    print(f"  Output: {CFG['output_dir']}")
    print("=" * 70)

    # ════════════════════════════════════════════════════════════
    # Phase 1: Generate / Load Data
    # ════════════════════════════════════════════════════════════
    if not args.eval_only and not args.skip_data_gen:
        print("\n[Phase 1] Generating v2 data...")
        gen = V2DataGenerator(
            step_s=STEP_S, episode_duration_s=CFG['duration'],
            observation_noise=True, measurement_delay_steps=1,
            min_dwell_steps=3, lambda_handover=0.05, lambda_outage=0.1,
            seed=42,
        )
        t0 = time.time()
        train_eps = gen.generate_episodes(
            n_episodes=CFG['n_train'], base_seed=42,
            output_dir=os.path.join(CFG['output_dir'], 'train'),
        )
        test_eps = gen.generate_episodes(
            n_episodes=CFG['n_test'], base_seed=2000,
            output_dir=os.path.join(CFG['output_dir'], 'test'),
        )
        print(f"  Data generation: {time.time()-t0:.1f}s")
        print(f"  Train: {len(train_eps)} eps, {sum(len(e) for e in train_eps)} steps")
        print(f"  Test: {len(test_eps)} eps, {sum(len(e) for e in test_eps)} steps")
    else:
        print("\n[Phase 1] Loading existing data...")
        from generate_v2_data import V2DataGenerator as VDG
        train_eps = VDG.load_episodes_from_dir(os.path.join(CFG['output_dir'], 'train'))
        test_eps = VDG.load_episodes_from_dir(os.path.join(CFG['output_dir'], 'test'))
        print(f"  Train: {len(train_eps)} eps")
        print(f"  Test: {len(test_eps)} eps")

    # Convert to training arrays
    train_arr = episodes_to_training_arrays(train_eps)
    print(f"  X: {train_arr['X'].shape}, transitions: {len(train_arr['transitions'])}")

    # Save training stats for normalization
    X_mean = train_arr['X'].mean(axis=0).tolist()
    X_std = train_arr['X'].std(axis=0).tolist()
    stats = {'state_mean': X_mean, 'state_std': X_std,
             'rtg_mean': float(train_arr['rtg'].mean()),
             'rtg_std': float(train_arr['rtg'].std())}
    with open(os.path.join(CFG['output_dir'], 'norm_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)

    # ════════════════════════════════════════════════════════════
    # Phase 2: Train Models
    # ════════════════════════════════════════════════════════════
    trained = defaultdict(dict)

    if not args.eval_only and not args.skip_training:
        print("\n[Phase 2] Training models...")
        for seed in SEEDS:
            torch.manual_seed(seed)
            np.random.seed(seed)
            print(f"\n  --- Seed {seed} ---")
            t_seed = time.time()

            # MLP
            t0 = time.time()
            mlp = MLPBaseline(input_dim=train_arr['X'].shape[1],
                              epochs=CFG['mlp_epochs'], device='cpu')
            mlp.fit(train_arr['X'], train_arr['y'])
            print(f"    MLP: {time.time()-t0:.1f}s")
            trained['MLP'][seed] = mlp

            # LSTM
            t0 = time.time()
            X_seq = np.concatenate([np.expand_dims(x, 1) for x in train_arr['X_seq']], axis=0)
            y_all = np.concatenate(train_arr['y_seq'], axis=0)
            lstm = LSTMBaseline(input_dim=train_arr['X'].shape[1],
                                epochs=CFG['lstm_epochs'], batch_size=32, device='cpu')
            lstm.fit(X_seq, y_all)
            print(f"    LSTM: {time.time()-t0:.1f}s")
            trained['LSTM'][seed] = lstm

            # RandomForest
            t0 = time.time()
            rf = XGBoostBaseline(input_dim=train_arr['X'].shape[1],
                                 n_estimators=CFG['rf_estimators'], seed=seed)
            rf.fit(train_arr['X'], train_arr['y'])
            print(f"    {rf.name}: {time.time()-t0:.1f}s")
            trained['RF'][seed] = rf

            # CQL v2
            t0 = time.time()
            transitions = train_arr['transitions']
            cql = CQLAgent(state_dim=STATE_DIM, intent_dim=INTENT_DIM,
                          hidden_dim=256, device='cpu')

            n_trans = len(transitions)
            n_steps = CFG['cql_steps']
            bs = min(128, n_trans)

            for step in range(n_steps):
                indices = np.random.choice(n_trans, size=bs, replace=False)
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
                    'rtg': torch.cat([batch_rewards.unsqueeze(1), torch.zeros(B, 1)], dim=1).unsqueeze(-1),
                    'mask': torch.ones(B, 2, dtype=torch.bool),
                    'intent': batch_intents,
                }
                metrics = cql.train_step(batch)

                if (step + 1) % max(1, n_steps // 5) == 0:
                    print(f"    CQL step {step+1}/{n_steps}: loss={metrics.get('cql/total_loss', 0):.4f}")

            print(f"    CQL: {time.time()-t0:.1f}s")
            trained['CQL'][seed] = cql

            print(f"  Seed {seed} total: {time.time()-t_seed:.1f}s")

        # Save models
        models_dir = os.path.join(CFG['output_dir'], 'models')
        os.makedirs(models_dir, exist_ok=True)
        for method in trained:
            for seed in trained[method]:
                path = os.path.join(models_dir, f'{method}_seed{seed}.pth')
                torch.save(trained[method][seed], path)
        print(f"\n  Models saved to {models_dir}")

    elif args.eval_only:
        # Load trained models
        models_dir = os.path.join(CFG['output_dir'], 'models')
        for method in ['MLP', 'LSTM', 'RF', 'CQL']:
            for seed in SEEDS:
                path = os.path.join(models_dir, f'{method}_seed{seed}.pth')
                if os.path.exists(path):
                    trained[method][seed] = torch.load(path, map_location='cpu',
                                                       weights_only=False)
        print(f"\n  Loaded {sum(len(v) for v in trained.values())} trained models")

    # ════════════════════════════════════════════════════════════
    # Phase 3: Evaluate All Methods
    # ════════════════════════════════════════════════════════════
    print("\n[Phase 3] Closed-loop evaluation...")
    env_config = HandoverEnvConfig(
        step_s=STEP_S, episode_duration_s=CFG['duration'],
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

    # Oracle computation (only for first few episodes to save time)
    print("  Computing Oracle upper bounds...")
    oracle_results = {}
    max_oracle_eps = min(5, len(test_eps))
    for ep_idx, ep in enumerate(test_eps[:max_oracle_eps]):
        try:
            qos_traj = []
            for step_rec in ep[:min(300, len(ep))]:
                qos_dict = {}
                for net in NETWORK_LABELS:
                    qos_dict[net] = step_rec.true_qos.get(net, {})
                qos_traj.append(qos_dict)
            if qos_traj:
                dp = DynamicOracle(env_config, service_type=test_ep_list[ep_idx][1])
                dp_result = dp.solve(qos_traj)
                oracle_results[ep_idx] = float(dp_result.total_reward)
        except Exception as e:
            print(f"    Oracle for ep {ep_idx}: {e}")

    # Rule baselines (evaluated once, not per-seed)
    rule_methods = {
        'Random': lambda: RulePolicyWrapper(RandomPolicy(seed=1)),
        'SNR_Max': lambda: RulePolicyWrapper(SNRGreedyPolicy(seed=1)),
        'QoS_Greedy': lambda: RulePolicyWrapper(QoSGreedyPolicy(ServiceType.VIDEO_STREAMING, seed=1)),
        'Hysteresis': lambda: RulePolicyWrapper(HysteresisPolicy(ServiceType.VIDEO_STREAMING, seed=1)),
        'TOPSIS': lambda: RulePolicyWrapper(TOPSISPolicy(ServiceType.VIDEO_STREAMING, seed=1)),
        'TOPSIS_Hyst': lambda: RulePolicyWrapper(TOPSISHysteresisPolicy(ServiceType.VIDEO_STREAMING, seed=1)),
    }

    svc_map = {'video_streaming': 0, 'voice_call': 1, 'sensor_data': 2,
               'file_transfer': 3, 'safety_message': 4}

    for name, factory in rule_methods.items():
        t0 = time.time()
        ep_metrics = evaluator.evaluate_policy(factory, test_ep_list, oracle_results)
        agg = evaluator.aggregate(ep_metrics, name)
        all_results[name] = {
            'return_mean': agg.episode_return_mean,
            'return_std': agg.episode_return_std,
            'ho_per_hour': agg.handover_per_hour_mean,
            'ho_std': agg.handover_per_hour_std,
            'outage': agg.outage_ratio_mean,
            'regret': agg.regret_mean,
            'tput': agg.avg_throughput_mean,
            'n_seeds': 1,
        }
        print(f"    {name:20s}: {time.time()-t0:5.1f}s  "
              f"Return={agg.episode_return_mean:+.4f}  HO/h={agg.handover_per_hour_mean:.1f}")

    # ML models (per-seed, then aggregate)
    ml_methods = ['MLP', 'LSTM', 'RF', 'CQL']
    for method in ml_methods:
        if method not in trained or not trained[method]:
            continue

        all_eps_metrics = []
        t0 = time.time()
        for seed in SEEDS:
            if seed not in trained[method]:
                continue
            model = trained[method][seed]

            class ModelWrapper:
                def __init__(self, m, meth):
                    self.model = m
                    self.method = meth
                def reset(self, *a, **kw): pass
                def act(self, obs, env):
                    flat = env.get_flat_observation()
                    svc_cfg = env.config.service_type if hasattr(env, 'config') else ServiceType.VIDEO_STREAMING
                    svc_str = svc_cfg.value if hasattr(svc_cfg, 'value') else str(svc_cfg)
                    svc_idx = svc_map.get(svc_str, 0)
                    intent_t = torch.zeros(INTENT_DIM)
                    intent_t[svc_idx] = 1.0
                    return self.model.select_action(torch.from_numpy(flat).float(), intent_t)
                def update_rtg(self, r): pass

            wrapper = ModelWrapper(model, method)
            ep_metrics = evaluator.evaluate_policy(lambda: wrapper, test_ep_list, oracle_results)
            all_eps_metrics.extend(ep_metrics)

        if all_eps_metrics:
            returns = [m.episode_return for m in all_eps_metrics]
            ho_rates = [m.handover_per_hour for m in all_eps_metrics]
            regrets = [m.regret_to_oracle for m in all_eps_metrics]
            outages = [m.outage_ratio for m in all_eps_metrics]
            tputs = [m.avg_throughput_mbps for m in all_eps_metrics]
            all_results[method] = {
                'return_mean': float(np.mean(returns)),
                'return_std': float(np.std(returns)),
                'ho_per_hour': float(np.mean(ho_rates)),
                'ho_std': float(np.std(ho_rates)),
                'outage': float(np.mean(outages)),
                'regret': float(np.mean(regrets)),
                'tput': float(np.mean(tputs)),
                'n_seeds': len(SEEDS),
            }
            print(f"    {method:20s}: {time.time()-t0:5.1f}s  "
                  f"Return={all_results[method]['return_mean']:+.4f} +-{all_results[method]['return_std']:.4f}  "
                  f"HO/h={all_results[method]['ho_per_hour']:.1f}")

    # ════════════════════════════════════════════════════════════
    # Results Summary
    # ════════════════════════════════════════════════════════════
    print(f"\n{'='*90}")
    print(f"  STEP 11 RESULTS — {len(SEEDS)} seeds, "
          f"{CFG['n_train']} train / {CFG['n_test']} test eps, {CFG['duration']}s")
    print(f"{'='*90}")
    print(f"  {'Method':20s} {'Return':>10s} {'Std':>8s} {'HO/h':>8s} "
          f"{'Outage':>8s} {'Regret':>8s} {'Tput':>8s}")
    print(f"  {'-'*20} {'-'*10} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")

    sorted_methods = sorted(all_results.items(), key=lambda x: -x[1]['return_mean'])
    for name, r in sorted_methods:
        print(f"  {name:20s} {r['return_mean']:+10.2f} {r['return_std']:8.2f} "
              f"{r['ho_per_hour']:8.1f} {r['outage']:8.3f} "
              f"{r.get('regret', 0):8.2f} {r['tput']:8.1f}")
    print(f"{'='*90}")

    # Save results
    result_path = os.path.join(CFG['output_dir'], 'step11_results.json')
    with open(result_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # Also save config
    config_path = os.path.join(CFG['output_dir'], 'config.json')
    with open(config_path, 'w') as f:
        json.dump({
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
            'seeds': SEEDS,
            'n_train': CFG['n_train'],
            'n_test': CFG['n_test'],
            'duration': CFG['duration'],
            'cql_steps': CFG['cql_steps'],
            'handover_env_config': {
                'step_s': STEP_S,
                'min_dwell_steps': 3,
                'lambda_handover': 0.05,
                'lambda_outage': 0.1,
                'observation_noise': True,
                'measurement_delay_steps': 1,
            },
        }, f, indent=2)

    print(f"\n  [DONE] Results saved to {result_path}")

    # Quick analysis
    best_method = sorted_methods[0][0]
    worst_method = sorted_methods[-1][0]
    best_return = sorted_methods[0][1]['return_mean']
    worst_return = sorted_methods[-1][1]['return_mean']

    # Compare switching
    qos_ho = all_results.get('QoS_Greedy', {}).get('ho_per_hour', 0)
    hyst_ho = all_results.get('Hysteresis', {}).get('ho_per_hour', 0)
    rand_ho = all_results.get('Random', {}).get('ho_per_hour', 0)

    print(f"\n  Key findings:")
    print(f"    Best method: {best_method} (return={best_return:.2f})")
    print(f"    Switch rate comparison: Random={rand_ho:.0f}/h, "
          f"QoS_Greedy={qos_ho:.0f}/h, Hysteresis={hyst_ho:.0f}/h")
    if rand_ho > 0:
        print(f"    Hysteresis vs Random reduction: {(1-hyst_ho/rand_ho)*100:.1f}%")


if __name__ == '__main__':
    main()
