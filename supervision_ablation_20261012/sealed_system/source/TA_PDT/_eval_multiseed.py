"""
_eval_multiseed.py — Multi-Seed Evaluation Script
==================================================
Evaluates all models (TA-PDT, CGDT, CQL, Ablation × 4) across multiple seeds
and test scenarios. Computes mean ± std and generates comprehensive plots.

Usage:
  python _eval_multiseed.py                    # All scenarios, all models
  python _eval_multiseed.py --scenario standard  # Single scenario only
"""
import os, sys, json, argparse, time
from collections import defaultdict
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from dataset import load_csv, compute_statistics
from analyze_results import (
    load_offline_model, evaluate_offline_model, EvalMetrics,
)

SEEDS = [42, 123, 456]


def evaluate_model_across_seeds(model_name, model_type, model_paths, df, all_eps, stats, device):
    """Evaluate a model across multiple seeds. Returns list of EvalMetrics."""
    results = []
    for seed, path in model_paths:
        if not os.path.exists(path):
            print(f"  [SKIP] {model_name} seed={seed}: {path} not found")
            continue
        try:
            model = load_offline_model(model_type, path, device)
            result = evaluate_offline_model(model, model_type, df, all_eps, stats, device)
            result.method = model_name.upper().replace('_', ' ')
            result.seed = seed
            results.append(result)
            print(f"  {model_name} seed={seed}: acc={result.overall_acc:.4f}")
        except Exception as e:
            print(f"  [ERR] {model_name} seed={seed}: {e}")
    return results


def aggregate_results(all_results: list, method_name: str):
    """Aggregate results across seeds. Returns dict with mean/std."""
    if not all_results:
        return None
    n = len(all_results)
    agg = {'method': method_name, 'n_seeds': n}

    # Overall accuracy
    accs = [r.overall_acc for r in all_results]
    agg['overall_acc_mean'] = np.mean(accs)
    agg['overall_acc_std'] = np.std(accs) if n > 1 else 0.0

    # Per-service accuracy
    svc_keys = all_results[0].per_service_acc.keys() if all_results[0].per_service_acc else []
    agg['per_service_acc'] = {}
    for svc in svc_keys:
        vals = [r.per_service_acc.get(svc, 0) for r in all_results]
        agg['per_service_acc'][svc] = {'mean': np.mean(vals), 'std': np.std(vals) if n > 1 else 0.0}

    # QoS metrics
    for qos_metric in ['avg_tput', 'avg_lat', 'avg_plr', 'avg_reward', 'switch_rate']:
        vals = [getattr(r, qos_metric, 0) for r in all_results]
        agg[f'{qos_metric}_mean'] = np.mean(vals)
        agg[f'{qos_metric}_std'] = np.std(vals) if n > 1 else 0.0

    # Use the first result's additional fields
    agg['category'] = all_results[0].category
    agg['n_params'] = getattr(all_results[0], 'n_params', 0)
    agg['n_samples'] = all_results[0].n_samples if hasattr(all_results[0], 'n_samples') else 0

    return agg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='analysis_output_v2')
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--scenario', type=str, default='all',
                        choices=['all', 'standard', 'extreme_sea', 'new_area', 'combined'])
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() and args.device == 'auto' else args.device)
    print(f"Device: {device}")
    os.makedirs(args.output_dir, exist_ok=True)

    # Define test scenarios
    test_scenarios = {
        'Standard': 'test_data_new.csv',
        'Extreme_Sea': 'test_extreme_sea.csv',
        'New_Area': 'test_new_area.csv',
        'Combined': 'test_combined.csv',
    }

    if args.scenario != 'all':
        test_scenarios = {k: v for k, v in test_scenarios.items()
                          if k.lower() == args.scenario.lower()}

    # Define main model paths with all available seeds
    main_models = {
        'TAPDT': ('tapdt', [
            ('default', 'outputs_new/tapdt/tapdt_best.pth'),
            (123, 'outputs_new/tapdt/seed_123/tapdt_best.pth'),
            (456, 'outputs_new/tapdt/seed_456/tapdt_best.pth'),
        ]),
        'CGDT': ('cgdt', [
            ('default', 'outputs_new/cgdt/cgdt_loss_fusion_best.pth'),
            (123, 'outputs_new/cgdt/seed_123/cgdt_loss_fusion_best.pth'),
            (456, 'outputs_new/cgdt/seed_456/cgdt_loss_fusion_best.pth'),
        ]),
        'CQL': ('cql', [
            ('default', 'outputs_new/cql/cql_step065000.pth'),
            (123, 'outputs_new/cql/seed_123/cql_step065000.pth'),
            (456, 'outputs_new/cql/seed_456/cql_step100000.pth'),
        ]),
    }

    # Ablation models with multi-seed paths
    ablation_dir = 'outputs_new/ablation'
    ablation_variants = ['vanilla_dt', 'wo_physics_embed', 'wo_task_prompt', 'wo_traj_filter']

    ablation_models = {}
    for variant in ablation_variants:
        paths = []
        for seed in SEEDS:
            p = os.path.join(ablation_dir, variant, f'seed_{seed}', f'{variant}_best.pth')
            if os.path.exists(p):
                paths.append((seed, p))
        if paths:
            ablation_models[variant] = (variant, paths)

    all_models = {**main_models, **ablation_models}

    all_scenario_results = {}

    for scenario_name, csv_path in test_scenarios.items():
        if not os.path.exists(csv_path):
            print(f"\n[SKIP] {scenario_name}: {csv_path} not found")
            continue

        print(f"\n{'='*60}")
        print(f"  Scenario: {scenario_name} ({csv_path})")
        print(f"{'='*60}")

        df = load_csv(csv_path)
        all_eps = sorted(df['episode'].unique())

        # Load norm stats
        stats_path = None
        for name, (mtype, paths) in all_models.items():
            if paths:
                candidate = os.path.join(os.path.dirname(paths[0][1]), 'norm_stats.json')
                if os.path.exists(candidate):
                    stats_path = candidate
                    break
        if stats_path and os.path.exists(stats_path):
            with open(stats_path) as f:
                stats = json.load(f)
            print(f"  Norm stats: {stats_path}")
        else:
            stats = compute_statistics(df)
            print(f"  Computed norm stats from data")

        scenario_results_raw = {}
        scenario_results_agg = []

        for name, (mtype, paths) in all_models.items():
            print(f"\n  [{name}] ({mtype})...")
            results = evaluate_model_across_seeds(name, mtype, paths, df, all_eps, stats, device)
            scenario_results_raw[name] = results
            agg = aggregate_results(results, name)
            if agg:
                scenario_results_agg.append(agg)

        all_scenario_results[scenario_name] = {
            'raw': {name: [vars(r) for r in results] for name, results in scenario_results_raw.items()},
            'aggregated': scenario_results_agg,
        }

        # Save scenario results
        scenario_key = scenario_name.lower().replace(' ', '_')
        with open(os.path.join(args.output_dir, f'results_{scenario_key}.json'), 'w') as f:
            json.dump(all_scenario_results[scenario_name]['aggregated'], f, indent=2, default=str)

    # ═══════════════════════════════════════════════════════════
    # Generate summary table
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'='*80}")
    print(f"  MULTI-SEED EVALUATION SUMMARY")
    print(f"{'='*80}")

    for scenario_name, data in all_scenario_results.items():
        print(f"\n--- {scenario_name} ---")
        print(f"{'Method':<25} {'Accuracy':>12} {'Reward':>10} {'Switch/hr':>10}")
        print(f"{'-'*57}")
        for agg in sorted(data['aggregated'], key=lambda x: x.get('overall_acc_mean', 0), reverse=True):
            acc_str = f"{agg['overall_acc_mean']*100:.2f}%"
            if agg.get('overall_acc_std', 0) > 0:
                acc_str += f" +-{agg['overall_acc_std']*100:.2f}%"
            print(f"{agg['method']:<25} {acc_str:>12} "
                  f"{agg.get('avg_reward_mean', 0):>10.4f} "
                  f"{agg.get('switch_rate_mean', 0):>10.1f}")

    # Save full results
    summary_path = os.path.join(args.output_dir, 'multiseed_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_scenario_results, f, indent=2, default=str)
    print(f"\nSummary saved: {summary_path}")

    # ═══════════════════════════════════════════════════════════
    # Generate ablation table (for paper)
    # ═══════════════════════════════════════════════════════════
    if 'Standard' in all_scenario_results:
        std_data = all_scenario_results['Standard']
        ablation_order = ['vanilla_dt', 'wo_task_prompt', 'wo_physics_embed', 'wo_traj_filter',
                          'TAPDT', 'CGDT', 'CQL']
        agg_map = {a['method'].upper().replace('_', ' '): a for a in std_data['aggregated']}

        print(f"\n{'='*80}")
        print(f"  ABLATION RESULTS (Standard Scenario, Multi-Seed Mean ± Std)")
        print(f"{'='*80}")
        print(f"{'Model':<25} {'Accuracy':>14} {'Delta':>10} {'Reward':>10} {'Switch/h':>10}")
        print(f"{'-'*69}")
        baseline_acc = None
        for key in ablation_order:
            lookup = key.upper().replace('_', ' ')
            if lookup in agg_map:
                a = agg_map[lookup]
                acc = a['overall_acc_mean'] * 100
                acc_std = a['overall_acc_std'] * 100
                acc_str = f"{acc:.2f}%" + (f"±{acc_std:.2f}" if acc_std > 0.005 else "")
                if baseline_acc is None:
                    baseline_acc = acc
                    delta_str = "-"
                else:
                    delta = acc - baseline_acc
                    delta_str = f"+{delta:.2f}" if delta > 0 else f"{delta:.2f}"
                print(f"{a['method']:<25} {acc_str:>14} {delta_str:>10} "
                      f"{a.get('avg_reward_mean', 0):>10.4f} "
                      f"{a.get('switch_rate_mean', 0):>10.1f}")

    print(f"\n[DONE]")


if __name__ == '__main__':
    main()
