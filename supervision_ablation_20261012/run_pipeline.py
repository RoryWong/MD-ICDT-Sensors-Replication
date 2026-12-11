"""Sequential guarded training, validation selection and reserved-environment evaluation."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parent
SYSTEM = EXP / "sealed_system"
RUN = "supervision_20261012"
RUNROOT = SYSTEM / "runs" / RUN
PYTHON = r"D:\Anaconda\envs\maritime\python.exe"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_freeze():
    assert all(sha(EXP / k) == v for k, v in read(EXP / "freeze_hashes.json").items())
    for rel, info in read(EXP / "parent_asset_sources.json").items():
        assert sha(EXP / rel) == info["sha256"] == sha(info["original"]), rel
    assert read(SYSTEM / "runs/loss_acceptance/supervision_acceptance.json")["passed"]


def run_command(label, argv, guarded=True):
    log = EXP / "logs" / (label + ".log")
    log.parent.mkdir(exist_ok=True)
    cmd = ([PYTHON, "-B", str(SYSTEM / "launch.py"), "--run", RUN, "--information", "full", "--entry"] + argv
           if guarded else [PYTHON, "-B", *argv])
    t = time.perf_counter()
    with log.open("w", encoding="utf-8") as f:
        completed = subprocess.run(cmd, cwd=SYSTEM if guarded else EXP, stdout=f, stderr=subprocess.STDOUT)
    record = {"label": label, "command": cmd, "exit_code": completed.returncode,
              "elapsed_s": time.perf_counter() - t, "log": str(log)}
    with (EXP / "command_ledger.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(record, ensure_ascii=False), flush=True)
    if completed.returncode:
        raise RuntimeError(f"{label} failed; see {log}")


def train_args(seed, folder, mode, horizon):
    source = SYSTEM / "runs" / ("imported_reference" if seed in [0, 7, 42] else "imported_full")
    ref = SYSTEM / "runs/imported_reference"
    args = ["train-d2", "--", "--checkpoint", source / f"actor_s{seed}/best_actor.pt",
            "--actor-train", ref / "common/data/train", "--actor-val", ref / "common/data/val",
            "--critic-train", ref / "bootstrap_train.npz", "--critic-val", ref / "bootstrap_val.npz",
            "--d2-train", source / f"d2_train_s{seed}.npz", "--d2-val", source / f"d2_val_s{seed}.npz",
            "--output", folder, "--seed", seed, "--epochs", 20, "--batch-size", 512,
            "--critic-batch-size", 256, "--learning-rate", 3e-5, "--improvement-weight", .01,
            "--critic-weight", .2, "--d2-weight", .15, "--temperature", .5,
            "--switch-weight", 1.25, "--class-weights", "0.7,0.9,1.5,1.3,0.9",
            "--max-actor-train-samples", 12000, "--max-actor-val-samples", 3000,
            "--preference-target", mode, "--device", "cuda"]
    if horizon is not None:
        args += ["--preference-horizon", horizon]
    return [str(a) for a in args]


def stage_completed(label):
    marker = EXP / "completed_jobs" / (label + ".json")
    if not marker.exists():
        return False
    entry = read(marker)
    assert all(sha(p) == v for p, v in entry["outputs"].items()), label
    return True


def mark(label, outputs):
    folder = EXP / "completed_jobs"
    folder.mkdir(exist_ok=True)
    (folder / (label + ".json")).write_text(json.dumps({"outputs": {str(p): sha(p) for p in outputs}}), encoding="utf-8")


def regression_check():
    import numpy as np
    import torch
    folder = RUNROOT / "regression_multi_soft_s0"
    parent = SYSTEM / "runs/imported_reference/d2C_s0_e20"
    original, repeated = read(parent / "d2_history.json"), read(folder / "d2_history.json")
    assert len(original) == len(repeated) == 20
    delta = max(abs(a[k] - b[k]) for a, b in zip(original, repeated) for k in a)
    # Numerical tolerance is predeclared for the regression guard, not a performance-selection criterion.
    assert delta <= 1e-6, delta
    selected_epoch = int(Path(read(parent / "selection_report.json")["selected_checkpoint"]).stem.split("epoch")[1])
    c = torch.load(parent / "best_d2_selected.pt", map_location="cpu", weights_only=False)
    r = torch.load(folder / f"best_d2_epoch{selected_epoch}.pt", map_location="cpu", weights_only=False)
    assert c["model"].keys() == r["model"].keys()
    maximum = max(float((c["model"][k] - r["model"][k]).abs().max()) for k in c["model"])
    assert maximum <= 1e-6, maximum
    result = {"passed": True, "seed": 0, "epochs": 20, "max_history_absolute_difference": delta,
              "reference_selected_epoch": selected_epoch, "max_parameter_absolute_difference": maximum,
              "tolerance": 1e-6, "scope": "unchanged multi-soft training under explicitly amended source provenance"}
    (EXP / "regression_acceptance.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    verify_freeze()
    jobs = []
    jobs.append(("regression_multi_soft_s0", train_args(0, "regression_multi_soft_s0", "soft", None),
                 [RUNROOT / "regression_multi_soft_s0/d2_history.json"]))
    for seed in [0, 7, 42, 101, 202]:
        for arm, mode, horizon in [("single_soft", "soft", 3), ("multi_hard", "hard", None)]:
            folder = f"{arm}_s{seed}_e20"
            jobs.append((folder + "_train", train_args(seed, folder, mode, horizon), [RUNROOT / folder / "d2_history.json"]))
            candidates = ",".join(str(RUNROOT / folder / f"best_d2_epoch{i}.pt") for i in range(1, 21))
            argv = ["validate-selection", "--", "--checkpoints", candidates,
                    "--val-data", str(SYSTEM / "runs/imported_reference/common/data/val"),
                    "--output", folder + "/selection_report.json", "--selected", folder + "/best_d2_selected.pt",
                    "--duration", "900", "--device", "cuda"]
            jobs.append((folder + "_select", argv, [RUNROOT / folder / "selection_report.json", RUNROOT / folder / "best_d2_selected.pt"]))
    for index, (label, argv, outputs) in enumerate(jobs):
        if index > 0:
            assert read(EXP / "regression_acceptance.json")["passed"]
        if not stage_completed(label):
            status = {"phase": "training_and_selection", "job": index + 1, "jobs": len(jobs), "label": label}
            (EXP / "progress.json").write_text(json.dumps(status), encoding="utf-8")
            print(json.dumps(status), flush=True)
            run_command(label, argv)
            mark(label, outputs)
        if index == 0 and not (EXP / "regression_acceptance.json").exists():
            regression_check()
    (EXP / "training_complete.json").write_text(json.dumps({"complete": True, "seeds": [0, 7, 42, 101, 202], "trained_arms": 2}), encoding="utf-8")
    verify_freeze()
    for script in ["evaluate_confirmation.py", "summarize_results.py"]:
        run_command(script[:-3], [str(EXP / script)], guarded=False)
    (EXP / "pipeline_complete.json").write_text(json.dumps({"complete": True, "evidence_review_pending": True}), encoding="utf-8")
    print("Supervision ablation pipeline completed; final evidence review pending.", flush=True)


if __name__ == "__main__":
    main()
