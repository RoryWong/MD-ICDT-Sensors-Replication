"""
_run_remaining_p0.py — Complete remaining P0 training tasks
============================================================
1. Resume CQL seed_456 from step 85k → 100k
2. Train remaining ablation variants:
   - vanilla_dt: seeds 123, 456 (seed 42 already done)
   - wo_physics_embed: seeds 42, 123, 456
   - wo_task_prompt: seeds 42, 123, 456
   - wo_traj_filter: seeds 42, 123, 456
3. Print final summary
"""
import os, sys, subprocess, json, time
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONDA_ENV = 'tapdt'

def run_step(cmd, description):
    """Run a command and log progress."""
    print(f"\n{'='*70}")
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] {description}")
    print(f"  CMD: {cmd}")
    print(f"{'='*70}")
    t0 = time.time()
    result = subprocess.run(cmd, shell=True, cwd=BASE_DIR)
    elapsed = time.time() - t0
    ok = result.returncode == 0
    status = "[OK]" if ok else f"[FAIL code={result.returncode}]"
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] {description} -> {status} ({elapsed:.0f}s)")
    return ok

def main():
    all_results = {'started': str(datetime.now()), 'tasks': []}
    failed = []

    # ═══════════════════════════════════════════════════════════
    # Step 1: Resume CQL seed_456
    # ═══════════════════════════════════════════════════════════
    cmd = f'python _resume_cql_seed456.py'
    ok = run_step(cmd, 'Resume CQL seed_456 (85k -> 100k)')
    all_results['tasks'].append({'task': 'cql_seed456_resume', 'ok': ok})
    if not ok:
        failed.append('cql_seed456_resume')

    # ═══════════════════════════════════════════════════════════
    # Step 2: Remaining ablation variants
    # ═══════════════════════════════════════════════════════════
    ablation_remaining = [
        # (variant, seed)
        ('vanilla_dt', 123),
        ('vanilla_dt', 456),
        ('wo_physics_embed', 42),
        ('wo_physics_embed', 123),
        ('wo_physics_embed', 456),
        ('wo_task_prompt', 42),
        ('wo_task_prompt', 123),
        ('wo_task_prompt', 456),
        ('wo_traj_filter', 42),
        ('wo_traj_filter', 123),
        ('wo_traj_filter', 456),
    ]

    for variant, seed in ablation_remaining:
        cmd = (
            f'python train_ablation.py '
            f'--variant {variant} --seed {seed} '
            f'--csv train_data_new.csv '
            f'--output_dir outputs_new/ablation'
        )
        ok = run_step(cmd, f'Ablation: {variant} seed={seed}')
        all_results['tasks'].append({'task': f'{variant}_seed_{seed}', 'ok': ok})
        if not ok:
            failed.append(f'{variant}_seed_{seed}')

    # ═══════════════════════════════════════════════════════════
    # Summary
    # ═══════════════════════════════════════════════════════════
    all_results['finished'] = str(datetime.now())
    all_results['failed'] = failed

    summary_path = os.path.join(BASE_DIR, '_p0_remaining_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*70}")
    print(f"  P0 REMAINING TASKS COMPLETE")
    print(f"{'='*70}")
    total = len(all_results['tasks'])
    ok_count = sum(1 for t in all_results['tasks'] if t['ok'])
    print(f"  Passed: {ok_count}/{total}")
    if failed:
        print(f"  Failed: {', '.join(failed)}")
    else:
        print(f"  All tasks passed! Ready for evaluation.")
    print(f"  Summary: {summary_path}")


if __name__ == '__main__':
    main()
