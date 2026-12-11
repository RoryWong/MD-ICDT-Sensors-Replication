"""
_gen_p1_data.py — P1 Generalization Test Data Generator
=========================================================
Generates test datasets for:
  1. Extreme sea states (Douglas 7-9)
  2. New geographic configuration (different seed/area)
  3. Combined extreme + new area

Usage:
  python _gen_p1_data.py
"""

import os, sys, subprocess, time
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SIM_DIR = os.path.join(os.path.dirname(BASE_DIR), 'maritime_sim_V6')
PYTHON = 'python'
GEN_SCRIPT = os.path.join(SIM_DIR, 'generate_training_data.py')


def run_gen(description, output_name, seed, episodes, traj_ratio):
    """Run data generation and return status."""
    output_path = os.path.join(BASE_DIR, output_name)
    cmd = (
        f'{PYTHON} {GEN_SCRIPT} '
        f'--episodes {episodes} --duration 1800 --seed {seed} '
        f'--output {output_path} '
        f'--traj-ratio "{traj_ratio}"'
    )
    print(f"\n{'='*70}")
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] {description}")
    print(f"  CMD: {cmd}")
    print(f"{'='*70}")
    t0 = time.time()
    result = subprocess.run(cmd, shell=True, cwd=SIM_DIR, capture_output=False)
    elapsed = time.time() - t0
    status = "OK" if result.returncode == 0 else f"FAILED (code={result.returncode})"
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] {description} -> {status} ({elapsed:.1f}s)")
    return result.returncode == 0, output_path


def main():
    results = {}

    # 1. Extreme sea states: 100% C-type trajectories (extreme events, high sea states)
    ok, path = run_gen(
        'Extreme sea state test data',
        'test_extreme_sea.csv',
        seed=777,
        episodes=15,
        traj_ratio='0.0,0.0,1.0'  # 100% extreme
    )
    results['extreme_sea'] = {'ok': ok, 'path': path}

    # 2. New geographic configuration: different seed, mixed trajectories
    ok, path = run_gen(
        'New geographic area test data',
        'test_new_area.csv',
        seed=888,
        episodes=15,
        traj_ratio='0.60,0.30,0.10'
    )
    results['new_area'] = {'ok': ok, 'path': path}

    # 3. Combined: extreme + new area
    ok, path = run_gen(
        'Combined extreme + new area test data',
        'test_combined.csv',
        seed=9999,
        episodes=15,
        traj_ratio='0.20,0.30,0.50'  # 50% extreme
    )
    results['combined'] = {'ok': ok, 'path': path}

    print(f"\n{'='*70}")
    print("  GENERALIZATION DATA GENERATION SUMMARY")
    print(f"{'='*70}")
    for name, info in results.items():
        status = "OK" if info['ok'] else "FAILED"
        print(f"  {name}: {status} -> {info['path']}")


if __name__ == '__main__':
    main()
