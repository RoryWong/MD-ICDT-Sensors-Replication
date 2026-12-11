"""Check the dual-link executor and run the frozen A–D protocols."""

import argparse
import json
import subprocess
import sys

from suite_common import ROOT, SUITES, locked_scoring, read, sha
from project_paths import RERUN_RESULTS, RERUN_RUNS


def run(script, *args):
    print(f"Running {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, "-X", "utf8", "-B", "-u", str(ROOT / script), *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    lock = ROOT / "scoring/locked.json"
    locked_scoring(lock)
    run("simulator/test_timing.py")
    run("experiments/run_suite.py", "--group", "A", "--phase", "main", "--smoke", "--device", args.device)
    print("Dual-link timing tests and smoke run passed.", flush=True)
    if args.check_only:
        return
    stages = [("A", "main"), ("A", "ablations"), ("B", "all"), ("C", "all"), ("D", "all")]
    for group, phase in stages:
        run("experiments/run_suite.py", "--group", group, "--phase", phase,
            "--batch-size", str(args.batch_size), "--device", args.device)
        folder = f"A_{'main' if phase == 'main' else 'all'}" if group == "A" else group
        output = RERUN_RESULTS / folder
        if not (output / "complete.json").is_file():
            run("experiments/summarize_suite.py", "--group", group, "--phase", "main" if phase == "main" else "all",
                "--output", str(output))
    run("experiments/audit_completed.py", "--run-root", str(RERUN_RUNS), "--results-root", str(RERUN_RESULTS),
        "--output", str(RERUN_RESULTS / "full_audit.json"))
    print(json.dumps({"completed_groups": list(read(SUITES)["groups"]), "lock_sha256": sha(lock)}), flush=True)


if __name__ == "__main__":
    main()
