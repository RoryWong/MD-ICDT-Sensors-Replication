"""
_eval_cql_standalone.py — Standalone CQL evaluation (single model, single scenario)
v2.0: 统一RewardCalculator, 修复switch_rate单位, 直接从row提取QoS
Usage:
  python _eval_cql_standalone.py --scenario standard
  python _eval_cql_standalone.py --all
"""
import os, sys, json, argparse
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# 导入统一RewardCalculator
_SIM_DIR = os.path.join(os.path.dirname(BASE_DIR), 'maritime_sim_V6')
if _SIM_DIR not in sys.path:
    sys.path.insert(0, _SIM_DIR)
from reward_function import RewardCalculator, ServiceType

from dataset import NUM_ACTIONS, load_csv, compute_statistics, ALL_STATE_FEATURES
from dataset import normalize_state, compute_rtg
from model_cql import CQLAgent

NETWORK_NAMES = ['LTE', 'SAT_LEO', 'SAT_GEO', 'LoRa', 'VHF']
DEFAULT_STEP_S = 2.0

_SERVICE_TYPE_MAP = {
    'video_streaming': ServiceType.VIDEO_STREAMING,
    'voice_call': ServiceType.VOICE_CALL,
    'sensor_data': ServiceType.SENSOR_DATA,
    'file_transfer': ServiceType.FILE_TRANSFER,
    'safety_message': ServiceType.SAFETY_MESSAGE,
}

SEEDS = [
    ('default', 'outputs_new/cql/cql_step065000.pth'),
    (123, 'outputs_new/cql/seed_123/cql_step065000.pth'),
    (456, 'outputs_new/cql/seed_456/cql_step100000.pth'),
]

SCENARIOS = {
    'standard': 'test_data_new.csv',
    'extreme_sea': 'test_extreme_sea.csv',
    'new_area': 'test_new_area.csv',
    'combined': 'test_combined.csv',
}


def compute_unified_reward(tput, lat, plr, avail, net_name='LTE', service_type_str='video_streaming'):
    """使用统一RewardCalculator计算奖励."""
    if not avail:
        return -1.0
    svc_enum = _SERVICE_TYPE_MAP.get(service_type_str, ServiceType.FILE_TRANSFER)
    qos = {
        'throughput_mbps': tput, 'latency_ms': lat,
        'packet_loss_rate': plr, 'snr_db': -5.0,
        'availability': avail,
    }
    calc = RewardCalculator(svc_enum)
    return calc.calculate_reward(qos, network_name=net_name)


def evaluate_cql(agent, df_test, test_eps, stats, device, seq_len=20):
    """Evaluate CQL agent on test data.

    v2.0修复: QoS从row直接提取, 统一RewardCalculator, switch_rate=handovers/hours.
    """
    all_preds, all_targets, all_svcs = [], [], []
    tputs, lats, plrs, rewards = [], [], [], []
    n_switches, n_valid = 0, 0
    total_duration_s = 0.0

    for ep_id in test_eps:
        group = df_test[df_test['episode'] == ep_id].sort_values('timestep').reset_index(drop=True)
        T = len(group)
        if T < 2:
            continue

        # 计算时长
        if 'time_s' in group.columns:
            t_vals = group['time_s'].values.astype(float)
            total_duration_s += float(t_vals[-1] - t_vals[0]) + DEFAULT_STEP_S
        else:
            total_duration_s += T * DEFAULT_STEP_S

        raw_states = group[ALL_STATE_FEATURES].values.astype(np.float32)
        normed = np.stack([normalize_state(raw_states[t], stats) for t in range(T)])
        svc = str(group['service_type'].iloc[0]) if 'service_type' in group.columns else 'video_streaming'
        prev_action = -1

        for t in range(T):
            state_t = torch.from_numpy(normed[t]).float().to(device)
            pred = agent.select_action(state_t)
            target = int(group['action'].iloc[t])
            row = group.iloc[t]

            all_preds.append(pred)
            all_targets.append(target)
            all_svcs.append(svc)

            net = NETWORK_NAMES[pred]
            tput = float(row.get(f'{net}_throughput_mbps', 0))
            lat = float(row.get(f'{net}_latency_ms', 9999))
            plr = float(row.get(f'{net}_packet_loss_rate', 1.0))
            avail = float(row.get(f'{net}_availability', 0)) > 0.5

            if not avail:
                tput, lat, plr = 0.0, 9999.0, 1.0

            tputs.append(tput)
            lats.append(lat)
            plrs.append(plr)
            rewards.append(compute_unified_reward(tput, lat, plr, avail,
                                                   net_name=net, service_type_str=svc))

            if prev_action >= 0 and pred != prev_action:
                n_switches += 1
            prev_action = pred
            n_valid += 1

    # Per-service accuracy
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_svcs_arr = np.array(all_svcs)
    per_svc_acc = {}
    for svc in np.unique(all_svcs_arr):
        mask = all_svcs_arr == svc
        per_svc_acc[str(svc)] = float((all_preds[mask] == all_targets[mask]).mean())

    # P0-3修复: switch_rate = handovers / total_duration_hours
    total_hours = total_duration_s / 3600.0
    switch_per_hour = n_switches / max(total_hours, 1e-6)

    return {
        'overall_acc': float((all_preds == all_targets).mean()),
        'per_service_acc': per_svc_acc,
        'avg_tput': float(np.mean(tputs)),
        'avg_lat': float(np.mean(lats)),
        'avg_plr': float(np.mean(plrs)),
        'avg_reward': float(np.mean(rewards)),
        'switch_rate': switch_per_hour,
        'n_switches': n_switches,
        'n_params': sum(p.numel() for p in agent.q_net.parameters()),
        'n_samples': n_valid,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', type=str, default='standard', choices=list(SCENARIOS.keys()) + ['all'])
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    scenarios = list(SCENARIOS.items()) if args.scenario == 'all' else [(args.scenario, SCENARIOS[args.scenario])]

    all_results = {}

    for scenario_name, csv_path in scenarios:
        print(f"\n{'='*60}")
        print(f"  CQL Evaluation: {scenario_name}")
        print(f"{'='*60}")

        df = load_csv(csv_path)
        all_eps = sorted(df['episode'].unique())
        stats = compute_statistics(df)

        scenario_results = []
        for seed_name, ckpt_path in SEEDS:
            print(f"  Loading CQL seed={seed_name} from {ckpt_path}...")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

            # Infer hidden_dim
            hd = 128
            if 'q_net' in ckpt:
                for key in ['q1.0.weight', 'q2.0.weight']:
                    if key in ckpt['q_net']:
                        hd = ckpt['q_net'][key].shape[1]
                        break

            agent = CQLAgent(hidden_dim=hd, device=str(device))
            agent.q_net.load_state_dict(ckpt['q_net'])
            agent.q_target.load_state_dict(ckpt['q_target'])

            result = evaluate_cql(agent, df, all_eps, stats, device)
            result['seed'] = seed_name
            scenario_results.append(result)
            print(f"    Acc: {result['overall_acc']*100:.2f}% | "
                  f"Reward: {result['avg_reward']:.4f} | Switch/h: {result['switch_rate']:.1f}")

        # Aggregate
        accs = [r['overall_acc'] for r in scenario_results]
        agg = {
            'method': 'CQL',
            'scenario': scenario_name,
            'n_seeds': len(scenario_results),
            'overall_acc_mean': float(np.mean(accs)),
            'overall_acc_std': float(np.std(accs)) if len(accs) > 1 else 0.0,
            'avg_reward_mean': float(np.mean([r['avg_reward'] for r in scenario_results])),
            'switch_rate_mean': float(np.mean([r['switch_rate'] for r in scenario_results])),
        }
        all_results[scenario_name] = {'raw': scenario_results, 'aggregated': agg}

        print(f"  CQL {scenario_name}: {agg['overall_acc_mean']*100:.2f}% +-{agg['overall_acc_std']*100:.2f}%")

    # Save
    os.makedirs('analysis_output_v2', exist_ok=True)
    with open('analysis_output_v2/cql_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  CQL EVALUATION SUMMARY")
    print(f"{'='*60}")
    for scenario_name, data in all_results.items():
        agg = data['aggregated']
        print(f"  {scenario_name}: {agg['overall_acc_mean']*100:.2f}% +-{agg['overall_acc_std']*100:.2f}%  "
              f"Reward: {agg['avg_reward_mean']:.4f}  Switch/h: {agg['switch_rate_mean']:.1f}")

    print(f"\n[DONE] Results saved to analysis_output_v2/cql_results.json")


if __name__ == '__main__':
    main()
