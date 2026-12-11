"""Three fixed configurations on the previously unused complement of 100 environments."""
import hashlib
import json
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent
PARENT = ROOT / "formal_validation_20261006"
SYSTEM = EXP / "sealed_system"
sys.path.insert(0, str(PARENT))
import evaluate_independent as ev
import torch

SEEDS = [0, 7, 42, 101, 202]
ARMS = ["RG-MD-ICDT", "RG-single-soft", "RG-multi-hard"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_path(arm, seed):
    if arm == "RG-MD-ICDT":
        run = "imported_reference" if seed in [0, 7, 42] else "imported_full"
        return SYSTEM / "runs" / run / f"d2C_s{seed}_e20/best_d2_selected.pt"
    tag = "single_soft" if arm == "RG-single-soft" else "multi_hard"
    return SYSTEM / "runs/supervision_20261012" / f"{tag}_s{seed}_e20/best_d2_selected.pt"


def gates():
    assert read(EXP / "training_complete.json")["complete"]
    assert read(EXP / "regression_acceptance.json")["passed"]
    assert all(sha(EXP / k) == v for k, v in read(EXP / "freeze_hashes.json").items())
    for rel, info in read(EXP / "parent_asset_sources.json").items():
        assert sha(EXP / rel) == info["sha256"] == sha(info["original"])
    old_signature = read(PARENT / "sealed_system/runs/reference_v38/.artifacts.json")["signature"]
    new_signature = read(SYSTEM / "runs/supervision_20261012/.artifacts.json")["signature"]
    inventory = []
    for seed in SEEDS:
        for arm in ARMS:
            path = model_path(arm, seed)
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            assert checkpoint["seed"] == seed and checkpoint["actor_trained"]
            assert checkpoint["_information_condition"] == "full"
            assert checkpoint["_scoring_protocol"] == (old_signature if arm == "RG-MD-ICDT" else new_signature)
            assert all(torch.isfinite(t).all() for t in checkpoint["model"].values())
            if arm != "RG-MD-ICDT":
                assert checkpoint["d2_weight"] == .15
                assert checkpoint["d2_preference_target"] == ("soft" if arm == "RG-single-soft" else "hard")
                assert checkpoint["d2_preference_horizon"] == (3 if arm == "RG-single-soft" else None)
            inventory.append({"arm": arm, "seed": seed, "path": str(path), "sha256": sha(path)})
    source_manifest = read(PARENT / "sealed_system/source_manifest.json")
    assert all(sha(ROOT / "source" / k) == v for k, v in source_manifest.items())
    items = read(EXP / "confirmation_environments.json")["environments"]
    assert len(items) == 100 and len({i["env_seed"] for i in items}) == 100
    used = {i["env_seed"] for i in read(PARENT / "stage100_environment_manifest.json")["environments"]}
    assert not used.intersection(i["env_seed"] for i in items)
    frozen = {"weight_inventory": inventory, "evaluation_code": sha(Path(__file__)),
              "replay_code": sha(PARENT / "evaluate_independent.py"),
              "external_score_code": sha(ROOT / "scoring_rule_v5.py"),
              "contract": sha(EXP / "experiment_contract.json"), "environment_manifest": sha(EXP / "confirmation_environments.json")}
    target = EXP / "evaluation_manifest.json"
    if target.exists():
        assert read(target) == frozen, "Evaluation inputs changed; refuse mixed resume"
    else:
        target.write_text(json.dumps(frozen, ensure_ascii=False, indent=2), encoding="utf-8")
    (EXP / "pre_evaluation_gates.json").write_text(json.dumps({"passed": True, "unseen_complement_100": True,
        "models": 15, "model_selection_validation_only": True, "reference_regression_passed": True}), encoding="utf-8")
    return items


def main():
    torch.set_num_threads(1)
    items = gates()
    out = EXP / "confirmation_results"
    total, done = 1500, 0
    for seed in SEEDS:
        policies = {arm: ev.RGMDICTPolicy([str(model_path(arm, seed))], device="cuda", value_weight=0,
                    hard_weight=0, outage_weight=0, catastrophic_risk_threshold=1.1,
                    emergency_risk_threshold=1.1, ood_z_threshold=float("inf")) for arm in ARMS}
        for item in items:
            for arm in ARMS:
                path = out / "cells" / arm / f"seed{seed}_ep{item['episode_id']}.json"
                if path.exists():
                    row = read(path)
                    assert row["seed"] == seed and row["method"] == arm and row["env_seed"] == item["env_seed"]
                    done += 1
                    continue
                t = time.perf_counter()
                row = ev.replay(arm, seed, item, policies[arm], out / "traces" / arm / f"seed{seed}_ep{item['episode_id']}.csv")
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
                tmp.replace(path)
                done += 1
                status = {"phase": "confirmation_evaluation", "done": done, "total": total,
                          "seed": seed, "arm": arm, "episode": item["episode_id"], "cell_s": time.perf_counter() - t}
                (EXP / "progress.json").write_text(json.dumps(status), encoding="utf-8")
                if done % 20 == 0:
                    print(json.dumps(status), flush=True)
        del policies
        torch.cuda.empty_cache()
    assert done == total
    (EXP / "evaluation_complete.json").write_text(json.dumps({"complete": True, "cells": done}), encoding="utf-8")


if __name__ == "__main__":
    main()
