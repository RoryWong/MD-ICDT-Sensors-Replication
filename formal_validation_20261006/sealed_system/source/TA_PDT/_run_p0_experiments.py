"""
_run_p0_experiments.py — P0 Experiment Batch Runner
=====================================================
Runs all P0-level experiments sequentially:
  1. Multi-seed retraining of main models (TA-PDT, CGDT, CQL)
  2. Ablation study training (4 variants x 3 seeds)
  3. After all training: unified evaluation

Usage:
  python _run_p0_experiments.py
"""

import os, sys, subprocess, json, time
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONDA_ENV = 'tapdt'
PYTHON = 'python'
TRAIN_CSV = 'train_data_new.csv'
TEST_CSV = 'test_data_new.csv'
OUTPUT_BASE = 'outputs_new'

def run_cmd(cmd, description):
    """Run a command and print progress."""
    print(f"\n{'='*70}")
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] {description}")
    print(f"  CMD: {cmd}")
    print(f"{'='*70}")
    t0 = time.time()
    result = subprocess.run(cmd, shell=True, cwd=BASE_DIR)
    elapsed = time.time() - t0
    status = "OK" if result.returncode == 0 else f"FAILED (code={result.returncode})"
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] {description} -> {status} ({elapsed:.1f}s)")
    return result.returncode == 0


def main():
    all_results = {'started': str(datetime.now()), 'tasks': []}
    failed = []

    # ============================================================
    # Phase 1: Multi-seed Main Model Retraining
    # ============================================================
    extra_seeds = [123, 456]
    models = ['tapdt', 'cgdt', 'cql']

    for model in models:
        for seed in extra_seeds:
            output_dir = os.path.join(OUTPUT_BASE, model, f'seed_{seed}')
            cmd = (
                f'{PYTHON} train.py --model {model} '
                f'--csv {TRAIN_CSV} --output_dir {output_dir} --seed {seed}'
            )
            if model == 'cgdt':
                cmd += ' --cgdt_mode loss_fusion'

            ok = run_cmd(cmd, f'Train {model.upper()} seed={seed}')
            all_results['tasks'].append({'model': model, 'seed': seed, 'ok': ok})
            if not ok:
                failed.append(f'{model}_seed_{seed}')

    # ============================================================
    # Phase 2: Ablation Study Training
    # ============================================================
    ablation_cmd = (
        f'{PYTHON} train_ablation.py --all '
        f'--csv {TRAIN_CSV} --output_dir {os.path.join(OUTPUT_BASE, "ablation")} '
        f'--seeds 42,123,456'
    )
    ok = run_cmd(ablation_cmd, 'Train ALL ablation variants (4 variants x 3 seeds)')
    all_results['tasks'].append({'task': 'ablation_all', 'ok': ok})
    if not ok:
        failed.append('ablation')

    # ============================================================
    # Phase 3: Unified Evaluation
    # ============================================================
    eval_cmd = (
        f'{PYTHON} -m benchmarks.evaluate_all '
        f'--csv {TEST_CSV} --output benchmark_results '
        f'--dqn_model {os.path.join(OUTPUT_BASE, "dqn_final.pth")} '
        f'--ppo_model {os.path.join(OUTPUT_BASE, "ppo_final.pth")} '
        f'--models '
        f'{os.path.join(OUTPUT_BASE, "tapdt", "tapdt_best.pth")} '
        f'{os.path.join(OUTPUT_BASE, "cgdt", "cgdt_loss_fusion_best.pth")} '
        f'{os.path.join(OUTPUT_BASE, "cql", "cql_step065000.pth")} '
    )
    ok = run_cmd(eval_cmd, 'Unified evaluation on test set')
    all_results['tasks'].append({'task': 'evaluation', 'ok': ok})

    # ============================================================
    # Summary
    # ============================================================
    all_results['finished'] = str(datetime.now())
    all_results['failed'] = failed

    summary_path = os.path.join(BASE_DIR, '_p0_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*70}")
    print(f"  P0 EXPERIMENTS COMPLETE")
    print(f"{'='*70}")
    if failed:
        print(f"  FAILED: {', '.join(failed)}")
    else:
        print(f"  All tasks completed successfully!")
    print(f"  Summary: {summary_path}")


if __name__ == '__main__':
    main()
