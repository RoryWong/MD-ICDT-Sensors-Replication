"""Wait for authorized training, then run gates/evaluation/statistics/figures."""
import json
import subprocess
import sys
import time
from pathlib import Path

EXP=Path(__file__).resolve().parent
PYTHON=r"D:\Anaconda\envs\maritime\python.exe"


def execute(script):
    log=EXP/"logs"/(script.replace(".py","")+".log")
    with log.open("w",encoding="utf-8") as handle:
        p=subprocess.run([PYTHON,"-B",str(EXP/script)],cwd=EXP,
                         stdout=handle,stderr=subprocess.STDOUT)
    if p.returncode:raise RuntimeError(f"{script} failed; see {log}")


def main():
    while not (EXP/"training_complete.json").exists():
        ledger=EXP/"command_ledger.jsonl"
        if ledger.exists():
            rows=[json.loads(s) for s in ledger.read_text(encoding="utf-8").splitlines() if s]
            if rows and rows[-1]["exit_code"]!=0:
                raise RuntimeError("Training stopped with error; independent evaluation not started")
        time.sleep(20)
    acceptance=EXP/"sealed_system/runs/verification_acceptance_20261006/d2_acceptance_results.json"
    while not acceptance.exists():time.sleep(20)
    if not json.loads(acceptance.read_text(encoding="utf-8"))["passed"]:
        raise RuntimeError("D2 acceptance gate failed")
    for script in ["evaluate_independent.py","summarize_independent.py","plot_independent.py","write_result_draft.py"]:
        execute(script)
    (EXP/"pipeline_complete.json").write_text(
        json.dumps({"complete":True,"manuscript_update_pending_evidence_review":True}),encoding="utf-8")
    print("Independent pipeline complete; evidence ready for manuscript update.")


if __name__=="__main__":
    main()
