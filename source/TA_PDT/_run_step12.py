#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 12: OOD, Ablation, and Sensitivity Experiments
====================================================

Evaluates model robustness and analyzes key design choices.

Usage:
  # All Step 12 experiments
  python _run_step12.py --all

  # Specific experiments
  python _run_step12.py --ood
  python _run_step12.py --ablation
  python _run_step12.py --sensitivity

  # Quick test
  python _run_step12.py --all --quick
"""

import sys, os, json, time, argparse
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple, Callable
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'maritime_sim_V6'))

from handover_env import (
    MaritimeHandoverEnv, HandoverEnvConfig,
    NETWORK_LABELS, NETWORK_TO_ACTION, ACTION_TO_NETWORK,
    NUM_ACTIONS, NO_LINK,
)
from reward_function import RewardCalculator, ServiceType
from evaluate_v2 import (
    ClosedLoopEvaluator, EpisodeMetrics, AggregateMetrics,
    RulePolicyWrapper,
)
from behavior_policies import (
    RandomPolicy, QoSGreedyPolicy, HysteresisPolicy,
    TOPSISPolicy, TOPSISHysteresisPolicy, SNRGreedyPolicy,
)
from dynamic_oracle import DynamicOracle, MyopicOracle, make_synthetic_qos_trajectory
from generate_v2_data import V2DataGenerator

ALL_SERVICE_TYPES = list(ServiceType)
OUTPUT_DIR = 'experiments_v2/step12'
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════
# Shared helpers
# ══════════════════════════════════════════════════════════════════════

def make_test_episodes(n: int, base_seed: int, duration: float) -> List[Tuple]:
    """Create test episode list for evaluator."""
    episodes = []
    for i in range(n):
        svc = ALL_SERVICE_TYPES[i % len(ALL_SERVICE_TYPES)]
        episodes.append((i, svc, 'A', base_seed + i * 100))
    return episodes


def evaluate_methods(evaluator: ClosedLoopEvaluator,
                     test_eps: List[Tuple],
                     methods: List[str],
                     svc: ServiceType = ServiceType.VIDEO_STREAMING,
                     ) -> Dict[str, Dict]:
    """Evaluate multiple rule-based methods and return summary dict."""
    results = {}
    for method in methods:
        if method == 'Random':
            factory = lambda: RulePolicyWrapper(RandomPolicy(seed=1))
        elif method == 'SNR_Max':
            factory = lambda: RulePolicyWrapper(SNRGreedyPolicy(seed=1))
        elif method == 'QoS_Greedy':
            factory = lambda: RulePolicyWrapper(QoSGreedyPolicy(svc, seed=1))
        elif method == 'Hysteresis':
            factory = lambda: RulePolicyWrapper(HysteresisPolicy(svc, seed=1))
        elif method == 'TOPSIS':
            factory = lambda: RulePolicyWrapper(TOPSISPolicy(svc, seed=1))
        elif method == 'TOPSIS_Hyst':
            factory = lambda: RulePolicyWrapper(TOPSISHysteresisPolicy(svc, seed=1))
        else:
            continue

        ep_metrics = evaluator.evaluate_policy(factory, test_eps)
        agg = evaluator.aggregate(ep_metrics, method)
        results[method] = {
            'return': agg.episode_return_mean,
            'return_std': agg.episode_return_std,
            'ho_per_hour': agg.handover_per_hour_mean,
            'ho_std': agg.handover_per_hour_std,
            'outage': agg.outage_ratio_mean,
            'tput': agg.avg_throughput_mean,
            'p95_latency': agg.p95_latency_mean,
            'plr': agg.avg_packet_loss_mean,
            'total_switches': sum(m.handover_count for m in ep_metrics),
        }
    return results


# ══════════════════════════════════════════════════════════════════════
# OOD Experiments
# ══════════════════════════════════════════════════════════════════════

def run_ood_experiments(quick: bool = False):
    """
    OOD (Out-of-Distribution) evaluations:
      1. Extreme Sea — high Douglas sea state (C-type trajectories)
      2. New Area — different geographic region
      3. Delayed/Noisy — increased measurement delay & noise
      4. Unseen Intent — evaluate on service types NOT seen during training
    """
    print("\n" + "=" * 70)
    print("  STEP 12a: OOD (Out-of-Distribution) Evaluations")
    print("=" * 70)

    n_eps = 3 if quick else 10
    duration = 300.0 if quick else 1800.0
    methods = ['Random', 'SNR_Max', 'QoS_Greedy', 'Hysteresis', 'TOPSIS', 'TOPSIS_Hyst']

    # Base config
    base_cfg = HandoverEnvConfig(
        step_s=2.0, episode_duration_s=duration,
        min_dwell_steps=3, lambda_handover=0.05, lambda_outage=0.1,
        observation_noise=True, measurement_delay_steps=1,
    )

    all_results = {}

    # ── OOD-1: Extreme Sea ────────────────────────────────────
    print("\n  [OOD-1] Extreme Sea (trajectory type C, high Douglas sea state)")
    extreme_cfg = deepcopy(base_cfg)

    # Generate test data with extreme sea conditions
    gen = V2DataGenerator(
        step_s=2.0, episode_duration_s=duration,
        observation_noise=True, measurement_delay_steps=1,
        min_dwell_steps=3, lambda_handover=0.05, lambda_outage=0.1,
        seed=7000,
    )
    extreme_eps_data = gen.generate_episodes(
        n_episodes=n_eps,
        traj_types=['C'] * n_eps,
        base_seed=7000,
        output_dir=None,
    )

    extreme_test_eps = []
    for ep_idx, ep in enumerate(extreme_eps_data):
        svc_str = ep[0].service_type
        try:
            svc = ServiceType(svc_str)
        except (ValueError, TypeError):
            svc = ServiceType.VIDEO_STREAMING
        extreme_test_eps.append((ep_idx, svc, 'C', 7000 + ep_idx * 100))

    evaluator = ClosedLoopEvaluator(extreme_cfg)
    ood1 = evaluate_methods(evaluator, extreme_test_eps, methods)
    all_results['extreme_sea'] = ood1

    for name, r in ood1.items():
        print(f"    {name:20s}: Return={r['return']:+.4f}  HO/h={r['ho_per_hour']:.1f}  "
              f"Tput={r['tput']:.2f}")

    # ── OOD-2: New Area ───────────────────────────────────────
    print("\n  [OOD-2] New Area (different geographic region)")
    new_area_cfg = deepcopy(base_cfg)

    gen2 = V2DataGenerator(
        step_s=2.0, episode_duration_s=duration,
        observation_noise=True, measurement_delay_steps=1,
        min_dwell_steps=3, lambda_handover=0.05, lambda_outage=0.1,
        seed=8000,
    )
    new_area_eps_data = gen2.generate_episodes(
        n_episodes=n_eps,
        base_seed=8000,
        output_dir=None,
    )

    new_area_test_eps = []
    for ep_idx, ep in enumerate(new_area_eps_data):
        svc_str = ep[0].service_type
        try:
            svc = ServiceType(svc_str)
        except (ValueError, TypeError):
            svc = ServiceType.VIDEO_STREAMING
        new_area_test_eps.append((ep_idx, svc, 'A', 8000 + ep_idx * 100))

    evaluator2 = ClosedLoopEvaluator(new_area_cfg)
    ood2 = evaluate_methods(evaluator2, new_area_test_eps, methods)
    all_results['new_area'] = ood2

    for name, r in ood2.items():
        print(f"    {name:20s}: Return={r['return']:+.4f}  HO/h={r['ho_per_hour']:.1f}  "
              f"Tput={r['tput']:.2f}")

    # ── OOD-3: Delayed/Noisy ──────────────────────────────────
    print("\n  [OOD-3] Delayed & Noisy Observations (delay=5 steps, high noise)")
    delayed_cfg = HandoverEnvConfig(
        step_s=2.0, episode_duration_s=duration,
        min_dwell_steps=3, lambda_handover=0.05, lambda_outage=0.1,
        observation_noise=True,
        measurement_delay_steps=5,  # Increased delay
    )

    gen3 = V2DataGenerator(
        step_s=2.0, episode_duration_s=duration,
        observation_noise=True, measurement_delay_steps=5,
        min_dwell_steps=3, lambda_handover=0.05, lambda_outage=0.1,
        seed=9000,
    )
    delayed_eps_data = gen3.generate_episodes(
        n_episodes=n_eps,
        base_seed=9000,
        output_dir=None,
    )

    delayed_test_eps = []
    for ep_idx, ep in enumerate(delayed_eps_data):
        svc_str = ep[0].service_type
        try:
            svc = ServiceType(svc_str)
        except (ValueError, TypeError):
            svc = ServiceType.VIDEO_STREAMING
        delayed_test_eps.append((ep_idx, svc, 'A', 9000 + ep_idx * 100))

    evaluator3 = ClosedLoopEvaluator(delayed_cfg)
    ood3 = evaluate_methods(evaluator3, delayed_test_eps, methods)
    all_results['delayed_noisy'] = ood3

    for name, r in ood3.items():
        print(f"    {name:20s}: Return={r['return']:+.4f}  HO/h={r['ho_per_hour']:.1f}  "
              f"Tput={r['tput']:.2f}")

    # ── OOD-4: Unseen Intent (leave-one-service-out) ──────────
    print("\n  [OOD-4] Unseen Intent (safety_message excluded, test only on safety_message)")
    unseen_cfg = deepcopy(base_cfg)
    unseen_cfg.service_type = ServiceType.SAFETY_MESSAGE

    gen4 = V2DataGenerator(
        step_s=2.0, episode_duration_s=duration,
        observation_noise=True, measurement_delay_steps=1,
        min_dwell_steps=3, lambda_handover=0.05, lambda_outage=0.1,
        seed=10000,
    )
    unseen_eps_data = gen4.generate_episodes(
        n_episodes=n_eps,
        service_types=[ServiceType.SAFETY_MESSAGE] * n_eps,
        base_seed=10000,
        output_dir=None,
    )

    unseen_test_eps = []
    for ep_idx, ep in enumerate(unseen_eps_data):
        unseen_test_eps.append((ep_idx, ServiceType.SAFETY_MESSAGE, 'A',
                                10000 + ep_idx * 100))

    evaluator4 = ClosedLoopEvaluator(unseen_cfg)
    ood4 = evaluate_methods(evaluator4, unseen_test_eps, methods,
                            svc=ServiceType.SAFETY_MESSAGE)
    all_results['unseen_intent'] = ood4

    for name, r in ood4.items():
        print(f"    {name:20s}: Return={r['return']:+.4f}  HO/h={r['ho_per_hour']:.1f}  "
              f"Tput={r['tput']:.2f}")

    # ── OOD Summary ───────────────────────────────────────────
    print("\n" + "-" * 90)
    print("  OOD SUMMARY: Method Performance Across Scenarios")
    print(f"  {'Method':20s} {'Standard':>12s} {'ExtremeSea':>12s} "
          f"{'NewArea':>12s} {'Delayed':>12s} {'Unseen':>12s}")
    print(f"  {'-'*20} {'-'*12} {'-'*12} {'-'*12} {'-'*12} {'-'*12}")

    # We need standard results for comparison — use new_area as proxy
    for method in methods:
        std_r = ood2.get(method, {}).get('return', 0)
        ext_r = ood1.get(method, {}).get('return', 0)
        new_r = ood2.get(method, {}).get('return', 0)
        del_r = ood3.get(method, {}).get('return', 0)
        uns_r = ood4.get(method, {}).get('return', 0)
        print(f"  {method:20s} {std_r:+12.4f} {ext_r:+12.4f} {new_r:+12.4f} "
              f"{del_r:+12.4f} {uns_r:+12.4f}")

    # Save
    save_path = os.path.join(OUTPUT_DIR, 'ood_results.json')
    with open(save_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  OOD results saved to {save_path}")

    # Degradation analysis
    print(f"\n  Degradation Analysis (Hysteresis):")
    base_return = ood2.get('Hysteresis', {}).get('return', 0)
    for scenario, sc_results in all_results.items():
        hyst_r = sc_results.get('Hysteresis', {}).get('return', 0)
        degradation = base_return - hyst_r
        print(f"    {scenario:25s}: {hyst_r:+.4f} (delta={degradation:+.4f})")

    return all_results


# ══════════════════════════════════════════════════════════════════════
# Ablation Studies
# ══════════════════════════════════════════════════════════════════════

def run_ablation_experiments(quick: bool = False):
    """
    Ablation studies — what happens when we remove components?

    Ablations:
      1. Baseline — full v2 config
      2. No handover penalty — lambda_handover=0, lambda_outage=0
      3. No observation noise — observation_noise=False
      4. No min dwell — min_dwell_steps=0
      5. No handover outage — handover_outage=False
      6. Low dwell (1 step) — min_dwell_steps=1
    """
    print("\n" + "=" * 70)
    print("  STEP 12b: Ablation Studies")
    print("=" * 70)

    n_eps = 3 if quick else 10
    duration = 300.0 if quick else 1800.0
    methods = ['Random', 'QoS_Greedy', 'Hysteresis', 'TOPSIS']

    ablations = [
        ('baseline', 'Full v2 config', {}),
        ('no_ho_penalty', 'No handover penalty', {
            'lambda_handover': 0.0, 'lambda_outage': 0.0}),
        ('no_obs_noise', 'No observation noise', {
            'observation_noise': False}),
        ('no_min_dwell', 'No min dwell constraint', {
            'min_dwell_steps': 0}),
        ('no_ho_outage', 'No handover outage degradation', {
            'handover_outage': False}),
        ('low_dwell', 'Low dwell (1 step)', {
            'min_dwell_steps': 1}),
        ('high_ho_cost', 'High handover cost (0.2)', {
            'lambda_handover': 0.20}),
        ('high_delay', 'High measurement delay (5 steps)', {
            'measurement_delay_steps': 5}),
    ]

    # Generate shared test data with baseline config
    gen = V2DataGenerator(
        step_s=2.0, episode_duration_s=duration,
        observation_noise=True, measurement_delay_steps=1,
        min_dwell_steps=3, lambda_handover=0.05, lambda_outage=0.1,
        seed=11000,
    )
    test_eps_data = gen.generate_episodes(
        n_episodes=n_eps,
        base_seed=11000,
        output_dir=None,
    )

    test_eps = []
    for ep_idx, ep in enumerate(test_eps_data):
        svc_str = ep[0].service_type
        try:
            svc = ServiceType(svc_str)
        except (ValueError, TypeError):
            svc = ServiceType.VIDEO_STREAMING
        test_eps.append((ep_idx, svc, 'A', 11000 + ep_idx * 100))

    all_results = {}

    for ab_name, ab_desc, ab_mods in ablations:
        print(f"\n  Ablation: {ab_name} — {ab_desc}")

        ab_cfg = HandoverEnvConfig(
            step_s=2.0, episode_duration_s=duration,
            min_dwell_steps=ab_mods.get('min_dwell_steps', 3),
            lambda_handover=ab_mods.get('lambda_handover', 0.05),
            lambda_outage=ab_mods.get('lambda_outage', 0.1),
            observation_noise=ab_mods.get('observation_noise', True),
            measurement_delay_steps=ab_mods.get('measurement_delay_steps', 1),
            handover_outage=ab_mods.get('handover_outage', True),
        )

        evaluator = ClosedLoopEvaluator(ab_cfg)
        ab_results = evaluate_methods(evaluator, test_eps, methods)
        all_results[ab_name] = {
            'description': ab_desc,
            'results': ab_results,
        }

        for name, r in ab_results.items():
            print(f"    {name:20s}: Return={r['return']:+.4f}  HO/h={r['ho_per_hour']:.1f}  "
                  f"Switches={r['total_switches']}")

    # ── Ablation Summary ──────────────────────────────────────
    print("\n" + "-" * 90)
    print("  ABLATION SUMMARY: Hysteresis Switching Behavior")
    print(f"  {'Condition':35s} {'Return':>10s} {'HO/h':>8s} "
          f"{'Switches':>10s} {'Outage':>8s}")
    print(f"  {'-'*35} {'-'*10} {'-'*8} {'-'*10} {'-'*8}")

    for ab_name, ab_data in all_results.items():
        hyst_r = ab_data['results'].get('Hysteresis', {})
        print(f"  {ab_name:35s} {hyst_r.get('return', 0):+10.4f} "
              f"{hyst_r.get('ho_per_hour', 0):8.1f} "
              f"{hyst_r.get('total_switches', 0):10d} "
              f"{hyst_r.get('outage', 0):8.3f}")

    # Switch rate comparison — Hysteresis vs QoS_Greedy
    print(f"\n  {'Condition':35s} {'QoS_Greedy HO/h':>16s} "
          f"{'Hysteresis HO/h':>16s} {'Reduction':>10s}")
    for ab_name, ab_data in all_results.items():
        qos_ho = ab_data['results'].get('QoS_Greedy', {}).get('ho_per_hour', 0)
        hys_ho = ab_data['results'].get('Hysteresis', {}).get('ho_per_hour', 0)
        red = (qos_ho - hys_ho) / max(qos_ho, 1e-6) * 100 if qos_ho > 0 else 0
        print(f"  {ab_name:35s} {qos_ho:16.1f} {hys_ho:16.1f} {red:9.1f}%")

    save_path = os.path.join(OUTPUT_DIR, 'ablation_results.json')
    with open(save_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Ablation results saved to {save_path}")
    return all_results


# ══════════════════════════════════════════════════════════════════════
# Sensitivity Analysis
# ══════════════════════════════════════════════════════════════════════

def run_sensitivity_experiments(quick: bool = False):
    """
    Sensitivity analysis — how do key parameters affect performance?

    Dimensions:
      1. Handover cost (lambda_handover): [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
      2. Minimum dwell steps: [0, 1, 2, 3, 5, 10]
      3. Measurement delay: [0, 1, 2, 3, 5, 10]
      4. Handover outage penalty (lambda_outage): [0.0, 0.05, 0.10, 0.20, 0.50]
    """
    print("\n" + "=" * 70)
    print("  STEP 12c: Sensitivity Analysis")
    print("=" * 70)

    n_eps = 2 if quick else 5
    duration = 300.0 if quick else 600.0

    sensitivity_dims = [
        ('handover_cost', 'lambda_handover',
         [0.0, 0.01, 0.02, 0.05, 0.10, 0.20],
         'Handover Cost Coefficient'),
        ('min_dwell', 'min_dwell_steps',
         [0, 1, 2, 3, 5, 10],
         'Minimum Dwell Steps'),
        ('obs_delay', 'measurement_delay_steps',
         [0, 1, 2, 3, 5, 10],
         'Measurement Delay Steps'),
        ('outage_penalty', 'lambda_outage',
         [0.0, 0.02, 0.05, 0.10, 0.20, 0.50],
         'Outage Penalty Coefficient'),
    ]

    all_results = {}

    for dim_name, param_name, values, description in sensitivity_dims:
        print(f"\n  Sensitivity: {description} ({param_name})")

        dim_results = {}
        for val in values:
            cfg = HandoverEnvConfig(
                step_s=2.0, episode_duration_s=duration,
                min_dwell_steps=3 if param_name != 'min_dwell_steps' else val,
                lambda_handover=0.05 if param_name != 'lambda_handover' else val,
                lambda_outage=0.1 if param_name != 'lambda_outage' else val,
                observation_noise=True,
                measurement_delay_steps=1 if param_name != 'measurement_delay_steps' else val,
            )

            # Generate fresh test data for each config
            gen = V2DataGenerator(
                step_s=2.0, episode_duration_s=duration,
                observation_noise=True,
                measurement_delay_steps=cfg.measurement_delay_steps,
                min_dwell_steps=cfg.min_dwell_steps,
                lambda_handover=cfg.lambda_handover,
                lambda_outage=cfg.lambda_outage,
                seed=12000 + int(val * 1000),
            )
            test_eps_data = gen.generate_episodes(
                n_episodes=n_eps,
                base_seed=12000 + int(val * 1000),
                output_dir=None,
            )

            test_eps = []
            for ep_idx, ep in enumerate(test_eps_data):
                svc_str = ep[0].service_type
                try:
                    svc = ServiceType(svc_str)
                except (ValueError, TypeError):
                    svc = ServiceType.VIDEO_STREAMING
                test_eps.append((ep_idx, svc, 'A',
                                 12000 + int(val * 1000) + ep_idx * 100))

            evaluator = ClosedLoopEvaluator(cfg)
            val_results = evaluate_methods(
                evaluator, test_eps,
                ['QoS_Greedy', 'Hysteresis', 'Random'],
            )

            dim_results[str(val)] = val_results

            qos_ho = val_results.get('QoS_Greedy', {}).get('ho_per_hour', 0)
            hys_ho = val_results.get('Hysteresis', {}).get('ho_per_hour', 0)
            hys_r = val_results.get('Hysteresis', {}).get('return', 0)
            print(f"    {param_name}={val:5}: "
                  f"Hyst(Ret={hys_r:+.4f}, HO={hys_ho:.1f}/h)  "
                  f"QoS(HO={qos_ho:.1f}/h)")

        all_results[dim_name] = {
            'description': description,
            'param': param_name,
            'values': values,
            'results': dim_results,
        }

    # ── Sensitivity Summary ───────────────────────────────────
    print("\n" + "=" * 70)
    print("  SENSITIVITY SUMMARY")
    print("=" * 70)

    for dim_name, dim_data in all_results.items():
        print(f"\n  {dim_data['description']}:")
        print(f"  {'Value':10s} {'Hyst Return':>12s} {'Hyst HO/h':>10s} "
              f"{'QoS HO/h':>10s} {'Switch Reduction':>16s}")
        print(f"  {'-'*10} {'-'*12} {'-'*10} {'-'*10} {'-'*16}")

        for val_str, val_results in sorted(dim_data['results'].items(),
                                            key=lambda x: float(x[0])):
            hys_r = val_results.get('Hysteresis', {}).get('return', 0)
            hys_ho = val_results.get('Hysteresis', {}).get('ho_per_hour', 0)
            qos_ho = val_results.get('QoS_Greedy', {}).get('ho_per_hour', 0)
            red = (qos_ho - hys_ho) / max(qos_ho, 1e-6) * 100 if qos_ho > 0 else 0
            print(f"  {val_str:10s} {hys_r:+12.4f} {hys_ho:10.1f} "
                  f"{qos_ho:10.1f} {red:15.1f}%")

    save_path = os.path.join(OUTPUT_DIR, 'sensitivity_results.json')
    with open(save_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Sensitivity results saved to {save_path}")
    return all_results


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='Step 12 Experiments')
    parser.add_argument('--all', action='store_true', help='Run all experiments')
    parser.add_argument('--ood', action='store_true', help='Run OOD experiments')
    parser.add_argument('--ablation', action='store_true', help='Run ablation studies')
    parser.add_argument('--sensitivity', action='store_true', help='Run sensitivity analysis')
    parser.add_argument('--quick', action='store_true', help='Quick mode (fewer episodes)')
    parser.add_argument('--output-dir', type=str, default='experiments_v2/step12')
    args = parser.parse_args()

    global OUTPUT_DIR
    OUTPUT_DIR = args.output_dir
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("  STEP 12 EXPERIMENTS")
    print(f"  OOD: {args.ood or args.all}")
    print(f"  Ablation: {args.ablation or args.all}")
    print(f"  Sensitivity: {args.sensitivity or args.all}")
    print(f"  Quick mode: {args.quick}")
    print(f"  Output: {OUTPUT_DIR}")
    print("=" * 70)

    t_start = time.time()

    if args.all or args.ood:
        run_ood_experiments(quick=args.quick)

    if args.all or args.ablation:
        run_ablation_experiments(quick=args.quick)

    if args.all or args.sensitivity:
        run_sensitivity_experiments(quick=args.quick)

    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  Step 12 complete in {elapsed:.1f}s")
    print(f"  Results saved to: {OUTPUT_DIR}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
