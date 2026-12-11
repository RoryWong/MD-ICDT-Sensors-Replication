"""Sequential, resumable, guarded training; preserves the old source and runs."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parent
SYSTEM = EXP / "sealed_system"
RUNS = SYSTEM / "runs"
REF = RUNS / "reference_v38"
PYTHON = r"D:\Anaconda\envs\maritime\python.exe"
MANIFEST = SYSTEM / "source/TA_PDT/configs/stage_c_100env_manifest.json"
FULL = "formal_full_20261006"
NOINTENT = "formal_no_intent_20261006"


def command(run, condition, entry, args, output):
    cmd = [PYTHON, "-B", str(SYSTEM/"launch.py"), "--run", run,
           "--information", condition, "--entry", entry, "--"] + [str(a) for a in args]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as log:
        result = subprocess.run(cmd, cwd=SYSTEM, stdout=log, stderr=subprocess.STDOUT)
    ledger = EXP / "command_ledger.jsonl"
    with ledger.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"command": cmd, "exit_code": result.returncode,
                                 "log": str(output)}, ensure_ascii=False)+"\n")
    if result.returncode:
        raise RuntimeError(f"{entry} failed; see {output}")


def steps_for(seed, run, condition):
    root = RUNS/run
    critic = root/f"critic_s{seed}/best_critic.pt"
    actor = root/f"actor_s{seed}/best_actor.pt"
    stages = [
        ("critic", ["--train", REF/"bootstrap_train.npz", "--val", REF/"bootstrap_val.npz",
                    "--output", f"critic_s{seed}", "--seed", seed, "--epochs", 50,
                    "--batch-size", 128, "--hidden-dim", 192, "--num-layers", 4,
                    "--num-heads", 6, "--dropout", .12, "--device", "cuda"],
         root/f"critic_s{seed}/history.json"),
        ("actor", ["--critic-checkpoint", critic, "--train-data", REF/"common/data/train",
                   "--val-data", REF/"common/data/val", "--output", f"actor_s{seed}",
                   "--seed", seed, "--epochs", 30, "--batch-size", 256, "--device", "cuda"],
         root/f"actor_s{seed}/actor_history.json")]
    for split, count, base, filename in [
            ("train_aggregation", 100, 2000000, f"d2_train_s{seed}.npz"),
            ("validation_aggregation", 20, 2500000, f"d2_val_s{seed}.npz")]:
        stages.append(("generate-d2", ["--checkpoint", actor, "--output", filename,
                      "--split", split, "--episodes", count, "--base-seed", base,
                      "--duration", 900, "--anchors", 8, "--manifest", MANIFEST, "--device", "cuda"],
                       root/(filename+".manifest.json")))
    tags = ["B", "C"] if condition == "full" else ["C"]
    for tag in tags:
        folder = f"d2{tag}_s{seed}_e20"
        stages.append(("train-d2", ["--checkpoint", actor,
                      "--actor-train", REF/"common/data/train", "--actor-val", REF/"common/data/val",
                      "--critic-train", REF/"bootstrap_train.npz", "--critic-val", REF/"bootstrap_val.npz",
                      "--d2-train", root/f"d2_train_s{seed}.npz", "--d2-val", root/f"d2_val_s{seed}.npz",
                      "--output", folder, "--seed", seed, "--epochs", 20,
                      "--d2-weight", 0 if tag == "B" else .15, "--device", "cuda"],
                       root/folder/"d2_history.json"))
        checkpoints = ",".join(str(root/folder/f"best_d2_epoch{i}.pt") for i in range(1,21))
        stages.append(("validate-selection", ["--checkpoints", checkpoints,
                       "--val-data", REF/"common/data/val", "--output", folder+"/selection_report.json",
                       "--selected", folder+"/best_d2_selected.pt", "--duration", 900, "--device", "cuda"],
                       root/folder/"selection_report.json"))
    return stages


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only-first", action="store_true")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    jobs = []
    for seed in [101,202]:
        jobs.extend((FULL, "full", seed, *stage) for stage in steps_for(seed,FULL,"full"))
    # New DQN/DT baselines use exact same original generator and flags.
    jobs.append((FULL,"full",None,"experiments",
                 ["--phase","train-baselines","--manifest-split",MANIFEST,
                  "--output","common","--duration",900,"--seeds","101,202",
                  "--dt-epochs",20,"--dt-patience",8,"--dqn-passes",5,"--device","cuda"],
                 RUNS/FULL/"common/seed_202/baseline_manifest.json"))
    for seed in [0,7,42,101,202]:
        jobs.extend((NOINTENT,"no_intent",seed,*stage)
                    for stage in steps_for(seed,NOINTENT,"no_intent"))
    for index,(run,condition,seed,entry,argv,marker) in enumerate(jobs):
        if marker.exists():
            print(json.dumps({"status":"reuse","index":index,"entry":entry,"seed":seed}),flush=True)
            continue
        status = {"phase":"training","job":index+1,"total_jobs":len(jobs),
                  "run":run,"entry":entry,"seed":seed,"condition":condition}
        (EXP/"progress.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
        print(json.dumps(status),flush=True)
        t = time.perf_counter()
        log = EXP/"logs"/f"{run}_{seed}_{index:02d}_{entry}.log"
        command(run,condition,entry,argv,log)
        print(json.dumps({"status":"completed","entry":entry,"seed":seed,
                          "elapsed_s":time.perf_counter()-t}),flush=True)
        if args.only_first:
            return
    (EXP/"training_complete.json").write_text(
        json.dumps({"status":"complete","model_seeds":[0,7,42,101,202]}),encoding="utf-8")


if __name__ == "__main__":
    main()
