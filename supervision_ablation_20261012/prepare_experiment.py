"""Freeze supervised-mechanism ablations, preserving the entire parent experiment."""
import hashlib
import json
import shutil
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent
PARENT = ROOT / "formal_validation_20261006"
SYSTEM = EXP / "sealed_system"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def replace_once(path, before, after):
    s = path.read_text(encoding="utf-8")
    assert before in s, (path, before)
    path.write_text(s.replace(before, after), encoding="utf-8")


def main():
    if (EXP / "prepared.json").exists():
        assert all(sha(EXP / k) == v for k, v in read(EXP / "freeze_hashes.json").items())
        print("Already prepared; freeze verified.")
        return
    EXP.mkdir(exist_ok=True)
    source = PARENT / "sealed_system"
    SYSTEM.mkdir(exist_ok=True)
    shutil.copytree(source / "source", SYSTEM / "source", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ["runtime.py", "launch.py", "protocol.json"]:
        shutil.copy2(source / name, SYSTEM / name)
    lineage = {}
    imports = {}
    for src_name, dst_name in [("reference_v38", "imported_reference"), ("formal_full_20261006", "imported_full")]:
        src = source / "runs" / src_name
        dst = SYSTEM / "runs" / dst_name
        registry = read(src / ".artifacts.json")
        imports[dst_name] = registry["signature"]
        inventory = {}
        for rel, expected in registry["files"].items():
            if src_name == "reference_v38":
                keep = (rel.startswith("common/data/") or rel in ["bootstrap_train.npz", "bootstrap_val.npz"]
                        or (rel.startswith("actor_s") and rel.endswith("/best_actor.pt"))
                        or (rel.startswith("d2_train_s") or rel.startswith("d2_val_s")) and rel.endswith(".npz")
                        or rel.startswith("d2C_s") and Path(rel).name in ["best_d2_selected.pt", "d2_history.json", "selection_report.json"])
            else:
                keep = (rel.startswith("actor_s") and rel.endswith("/best_actor.pt")) or (
                    (rel.startswith("d2_train_s") or rel.startswith("d2_val_s")) and rel.endswith(".npz")) or (
                    rel.startswith("d2C_s") and Path(rel).name in ["best_d2_selected.pt", "d2_history.json", "selection_report.json"])
            if not keep or not (src / rel).is_file():
                continue
            assert sha(src / rel) == expected, rel
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / rel, dst / rel)
            assert sha(dst / rel) == expected
            inventory[rel] = expected
            lineage[str(dst.relative_to(EXP) / rel)] = {"original": str((src / rel).resolve()), "sha256": expected}
        registry["files"] = inventory
        write(dst / ".artifacts.json", registry)
    write(EXP / "parent_asset_sources.json", lineage)

    # Explicitly allow only named imported parent registries. Keep parent checkpoint bytes/signatures unchanged.
    runtime = SYSTEM / "runtime.py"
    replace_once(runtime,
        "if data['signature'] != self.signature: raise ValueError(f'Incompatible scoring/source version: {path}')",
        "if data['signature'] != self.signature and data['signature'] != self.protocol.get('allowed_import_signatures', {}).get(root.name):\n                raise ValueError(f'Incompatible scoring/source version: {path}')")
    replace_once(runtime, "self.reads[str(path)] = expected\n", "self.reads[str(path)] = expected\n        return data['signature']\n")
    replace_once(runtime, "if path in self.created: return\n        self.registry_for(path)",
                 "if path in self.created: return self.signature\n        return self.registry_for(path)")
    replace_once(runtime, "guard.verify_read(path)\n        value = original_load(f, *a, **kw)",
                 "read_signature = guard.verify_read(path)\n        value = original_load(f, *a, **kw)")
    replace_once(runtime, "value.get('_scoring_protocol') != guard.signature", "value.get('_scoring_protocol') != read_signature")

    loss = SYSTEM / "source/TA_PDT/train_mdict_preference.py"
    replace_once(loss, "preference_horizon=None):", "preference_horizon=None, target_mode='soft'):")
    replace_once(loss, "target = torch.softmax(masked_utility / float(temperature), dim=-1)",
        "if target_mode == 'soft':\n        target = torch.softmax(masked_utility / float(temperature), dim=-1)\n    elif target_mode == 'hard':\n        target = F.one_hot(masked_utility.argmax(dim=-1), num_classes=logits_width(prediction)).to(outcomes.dtype)\n    else:\n        raise ValueError(f'Unknown preference target mode: {target_mode}')")
    # Keep hard-label construction independent of network values; helper only reads action dimension.
    replace_once(loss, "def preference_loss(", "def logits_width(prediction):\n    return prediction['actor_logits'].shape[-1]\n\n\ndef preference_loss(")
    train = SYSTEM / "source/TA_PDT/train_mdict_d2.py"
    replace_once(train, "preference_horizon=args.preference_horizon,",
                 "preference_horizon=args.preference_horizon, target_mode=args.preference_target,")
    replace_once(train, '"d2_val_joint": joint,',
                 '"d2_val_joint": joint, "d2_weight": args.d2_weight,\n            "d2_preference_target": args.preference_target, "d2_preference_horizon": args.preference_horizon,')
    replace_once(train, '"d2_temperature": args.temperature,',
                 '"d2_temperature": args.temperature, "d2_preference_target": args.preference_target,')
    replace_once(train, 'p.add_argument("--class-weights",',
                 'p.add_argument("--preference-target", choices=("soft", "hard"), default="soft")\n    p.add_argument("--class-weights",')
    launch = SYSTEM / "launch.py"
    replace_once(launch, "ENTRIES = {", "ENTRIES = {\n 'supervision-acceptance':'test_supervision_ablation.py',")
    shutil.copy2(EXP / "test_supervision_ablation.py", SYSTEM / "source/TA_PDT/test_supervision_ablation.py")
    protocol = read(SYSTEM / "protocol.json")
    protocol.update(protocol_id="maritime_supervision_ablation_20261012_v1",
                    parent_protocol=protocol["protocol_id"], allowed_import_signatures=imports,
                    amendment="Only preference target/horizon and checkpoint metadata changed; scoring, architecture, selection, observation and all other losses unchanged. Parent imports exact-byte, hash-checked, explicit registry lineage.")
    write(SYSTEM / "protocol.json", protocol)
    manifest = {p.relative_to(SYSTEM / "source").as_posix(): sha(p)
                for p in sorted((SYSTEM / "source").rglob("*")) if p.is_file() and p.suffix in [".py", ".json"]}
    old = read(source / "source_manifest.json")
    changes = [k for k in manifest if old.get(k) != manifest[k]]
    assert set(changes) == {"TA_PDT/train_mdict_preference.py", "TA_PDT/train_mdict_d2.py", "TA_PDT/test_supervision_ablation.py"}
    write(SYSTEM / "source_manifest.json", manifest)
    parent_env = read(PARENT / "independent_environment_manifest.json")
    items = [i for i in parent_env["environments"] if i["replica"] >= 5]
    used = {i["env_seed"] for i in read(PARENT / "stage100_environment_manifest.json")["environments"]}
    assert len(items) == 100 and not used.intersection(i["env_seed"] for i in items)
    assert not any(list((PARENT / "independent_results/cells").glob(f"*/seed*_ep{i['episode_id']}.json")) for i in items)
    write(EXP / "confirmation_environments.json", {"role": "reserved_complement_100_before_new_arm_outcomes", "environments": items})
    contract = {"experiment_id": "supervision_ablation_20261012_v1", "authorization": "User requested completion of supervision ablations", "model_seeds": [0, 7, 42, 101, 202],
        "arms": {"RG-MD-ICDT": {"training": "reuse parent selected full model", "target": "soft", "horizon": "multi"},
                 "RG-single-soft": {"target": "soft", "preference_horizon": 3, "horizon_steps": 150, "horizon_seconds": 300},
                 "RG-multi-hard": {"target": "hard", "preference_horizon": None}},
        "regression_control": "seed0 original multi-soft training reproduced before ablations; not another selected/evaluated arm",
        "training": {"start": "same actor warm-start within each seed", "data": "parent actor/bootstrap/D2 exact bytes; no new branch simulation", "epochs": 20,
                     "actor_batch": 512, "critic_batch": 256, "lr": 3e-5, "critic_weight": .2, "preference_weight": .15,
                     "temperature": .5, "class_weights": [.7, .9, 1.5, 1.3, .9], "actor_sample_cap": 12000, "val_sample_cap": 3000,
                     "switch_anchor_weight": "same 1+1.5*(preferred!=current); preference_horizon can change which rows satisfy predicate; not held numerically constant",
                     "hard_ties": "argmax first legal maximizing index, predeclared"},
        "selection": "same original 20 validation envs, gated-v3 mean return, epochs1..20; no tuning using development/confirmation",
        "deployment": "pure; risk/emergency=1.1, OOD=inf; external v4; realized v3 recursion",
        "confirmation": {"environments": 100, "strata": 20, "replicas_per_stratum": 5, "cells": 1500,
                         "source": "unused replica5..9 complement of parent 200-manifest", "parent_stage100_not_pooled": True},
        "primary": {"metric": "v4_return", "contrasts": ["RG-MD-ICDT minus RG-single-soft", "RG-MD-ICDT minus RG-multi-hard"],
                    "intervals": "paired crossed stratified bootstrap,20k,97.5% per contrast for family of two", "rng": 10612001},
        "secondary": "QoS, hard, outage, expense, requested switches and max failure: descriptive95%; subgroup/seed descriptives",
        "scope": "Pipeline-level effects at the specified settings; not full2x2 interaction test or proof vs modern DT algorithms", "retain_all_arms_and_seeds": True,
        "changed_sources": changes, "runtime_lineage_amendment_explicit": True}
    write(EXP / "experiment_contract.json", contract)
    frozen_files = ["experiment_contract.json", "confirmation_environments.json", "parent_asset_sources.json", "sealed_system/protocol.json", "sealed_system/source_manifest.json", "sealed_system/runtime.py", "sealed_system/launch.py"]
    write(EXP / "freeze_hashes.json", {k: sha(EXP / k) for k in frozen_files})
    write(EXP / "prepared.json", {"prepared": True, "parent_weights_modified": False, "source_changes": changes, "imported_files": len(lineage)})
    print("Prepared and froze supervision ablations; parent assets unchanged.")


if __name__ == "__main__":
    main()
