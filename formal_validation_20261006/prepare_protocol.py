"""Freeze independent evaluation and preserve/correct development diagnostics."""
import hashlib
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = Path(__file__).resolve().parent


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise RuntimeError("Frozen configuration differs: " + str(path))
        return
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    diag = ROOT / "verification_diagnostics_20261006"
    archive = diag / "archive_before_formal_corrections_20261006"
    for folder in ["scripts", "configs"]:
        if not (archive / folder).exists():
            shutil.copytree(diag / folder, archive / folder,
                            ignore=shutil.ignore_patterns("__pycache__"))
    oldrun = diag / "outputs/run_20261006_001"
    for folder in ["business_windows", "training_curves", "sensitivity"]:
        for src in (oldrun / folder).glob("*"):
            if src.is_file() and src.suffix in [".csv", ".md", ".json"]:
                target = archive / "outputs" / folder / src.name
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    shutil.copyfile(src, target)
    for src in oldrun.glob("*.md"):
        target = archive / "outputs" / src.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(src, target)

    contract = {
        "protocol_id": "maritime_independent_validation_20261006_v1",
        "status": "frozen_before_new_training_and_independent_evaluation",
        "role": "independent_confirmation_not_existing_locked_test",
        "engine": "byte-identical guarded service_v3_8 clone",
        "training_reward": "service_budget_continuity_v3",
        "evaluation_score": "service_budget_continuity_v4",
        "model_seeds": [0, 7, 42, 101, 202],
        "main_methods": ["TOPSIS", "Vanilla-DQN", "Vanilla-DT", "RG-MD-ICDT"],
        "ablation_methods": ["RG-no-D2", "RG-no-explicit-intent", "RG-gated"],
        "main_deployment": "pure: risk/emergency=1.1, OOD=inf; invalid protection recorded",
        "checkpoint_selection": {
            "split": "original 20-environment validation split only",
            "metric": "mean training v3 closed-loop return",
            "deployment_for_selection": "gated, matches original selected 0/7/42",
            "candidates": "D2 epochs 1..20, identical for all seeds and trained arms",
            "selection_mismatch_disclosure": "main independent evaluation uses pure-v4",
            "test_or_new_confirmation_used_for_selection": False},
        "architecture": {"observation": 59, "intent": 11, "context": 60,
                         "hidden": 192, "layers": 4, "heads": 6, "dropout": .12,
                         "candidate_features": 21, "candidate_history": 16,
                         "horizons": [15, 30, 90, 150]},
        "training": {
            "common_train_environments": 100, "common_unique_log_transitions": 45000,
            "critic_max_epochs": 50, "critic_batch": 128, "critic_lr": .0003,
            "critic_early_stop_patience": 8,
            "actor_max_epochs": 30, "actor_batch": 256, "actor_lr": .0003,
            "actor_guidance": .05, "actor_early_stop_patience": 5,
            "D2_epochs": 20, "D2_actor_batch": 512, "D2_critic_batch": 256,
            "D2_lr": .00003, "D2_actor_guidance": .01,
            "D2_critic_weight": .2, "D2_preference_weight": .15,
            "D2_temperature": .5, "D2_switch_weight": 1.25,
            "D2_class_weights": [.7, .9, 1.5, 1.3, .9],
            "D2_max_actor_train_samples": 12000, "D2_max_actor_val_samples": 3000,
            "D2_anchors_per_environment": 8, "D2_gamma": .99,
            "D2_exploration": .05,
            "no_D2": "reuse original B arms 0/7/42; new B arms differ only D2 weight=0",
            "no_intent": "retrain critic+actor+D2 from same logs; explicit intent zeroed throughout; global RTG retained",
            "DQN_online_executed_transitions_per_seed": 225000,
            "DQN_training_passes": 5, "DT_max_epochs": 20, "DT_patience": 8,
            "branch_simulator_budget": "additional, counted separately"},
        "independent_environments": {
            "count": 200, "step_s": 2, "duration_s": 900,
            "scenarios": ["open_sea_variable", "heavy_weather_partial_obs"],
            "schedules": ["fixed", "dynamic"], "businesses": [
                "video_streaming", "voice_call", "sensor_data", "file_transfer", "safety_message"],
            "replicas_per_cell": 10,
            "env_seed_base": 106100000, "traj_seed_base": 106200000,
            "same_family_paired_across_methods": True,
            "all_predeclared_cells_retained": True,
            "no_retraining_after_evaluation": True},
        "primary_comparisons": [
            {"comparator": "TOPSIS", "metric": "physical_outage_rate", "direction": "lower"},
            {"comparator": "TOPSIS", "metric": "v4_return", "direction": "higher"}],
        "statistical_plan": {
            "unit": "environment family; model seed is crossed repetition axis",
            "point_estimate": "balanced mean across 20 scenario/schedule/initial-business cells",
            "primary_intervals": "97.5% crossed bootstrap intervals, Bonferroni for two primary endpoints",
            "descriptive_intervals": "95% crossed bootstrap",
            "bootstrap_samples": 20000, "bootstrap_rng_seed": 10603001,
            "environment_resampling": "within each 10-environment cell",
            "model_seed_resampling": "five paired seeds for matched ablations; TOPSIS deterministic",
            "confirmatory_claim": "only stated if respective adjusted interval excludes zero",
            "QoS_noninferiority_claim": False, "universal_superiority_claim": False,
            "secondary_and_subgroup_results": "descriptive; no selective exclusion"},
        "pre_evaluation_gates": [
            "all five seeds and requested trained arms completed",
            "training/validation/confirmation environment seeds disjoint",
            "source and weight provenance intact; no future RTG or truth fed to policy",
            "branch prefix/RNG acceptance; actor trained; finite outputs",
            "all frozen methods share actual observations/current-intent contract",
            "nominal candidate delay discrepancy disclosed; no adaptation claim"],
        "failure_handling": "log failed cells and stop aggregate confirmation claim; fix pipeline only, not tune model",
        "paper_claim_allowed_before_gates_and_results": False}
    write(EXP / "protocol.json", contract)

    splits = json.loads((ROOT / "frozen_artifacts/episode_splits.json").read_text(encoding="utf-8"))
    references = {}
    for spec in splits["development"]:
        schedule = "dynamic" if len(spec["intent_schedule"]) > 1 else "fixed"
        references[(spec["scenario"], spec["service_type"], schedule)] = spec
    environments = []
    for scenario in contract["independent_environments"]["scenarios"]:
        for service in contract["independent_environments"]["businesses"]:
            for schedule in ["fixed", "dynamic"]:
                source = references[(scenario, service, schedule)]
                for replica in range(10):
                    i = len(environments)
                    environments.append({
                        "episode_id": i, "env_seed": 106100000+i, "traj_seed": 106200000+i,
                        "scenario": scenario, "service_type": service, "business_schedule": schedule,
                        "replica": replica, "traj_type": source["traj_type"],
                        "initial_network": source.get("initial_network"),
                        "intent": source["intent"], "intent_schedule": source["intent_schedule"],
                        "stratum": f"{scenario}/{service}/{schedule}"})
    oldseeds = {v["env_seed"] for group in splits.values() for v in group}
    assert not oldseeds.intersection(e["env_seed"] for e in environments)
    write(EXP / "independent_environment_manifest.json",
          {"role": "not_observed_before_protocol_freeze", "environments": environments})
    files = ["protocol.json", "independent_environment_manifest.json"]
    freeze = {n: hashlib.sha256((EXP/n).read_bytes()).hexdigest() for n in files}
    write(EXP / "freeze_hashes.json", freeze)
    print("Archived original diagnostics; froze protocol and 200 new environment families.")


if __name__ == "__main__":
    main()
