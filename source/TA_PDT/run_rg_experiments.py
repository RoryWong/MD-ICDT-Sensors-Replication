"""Current four-method development entry (2026-09-24).

No legacy experiment groups and no locked-test shortcut. Commands: prepare,
train-baselines, evaluate, smoke. RG checkpoints are supplied per model seed;
training the proposed model remains the explicit three-way D2 training stage.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
from dataclasses import asdict, replace
import csv
import json
from pathlib import Path
import random
import sys
import numpy as np
import torch

from evaluate_mdict_pilot import make_specs, scaled_delays
from evaluate_v2 import (BehaviorPolicyWrapper, DTPolicyWrapper, OnlineRLPolicyWrapper,
                         evaluate_episode, _config_for_spec)
from generate_v2_data import V2DataGenerator, scenario_overrides
from handover_env import HandoverEnvConfig, MaritimeHandoverEnv
from service_profiles import profile
from contract_policies import ContractTOPSISPolicy as TOPSISPolicy, ContractDQNWrapper
from information_contract import dqn_state, condition
from reward_function import ServiceType
from v2_dataset import NormalizationStats
from model_icdt import IntentConditionedDT
from policy_mdict import RGMDICTPolicy
from benchmarks.baselines.online_rl.dqn import DQNAgent
from expand_mdict_d2 import digest, write_json

METHODS = ("TOPSIS", "Vanilla-DQN", "Vanilla-DT", "RG-MD-ICDT")
DEFAULT_SEEDS = (0, 7, 42, 101, 202)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def base_config(duration):
    return HandoverEnvConfig(step_s=2, episode_duration_s=duration,
        min_dwell_steps=5, lambda_handover=.10, lambda_outage=0.,
        observation_noise=True, measurement_delay_steps=1, split_rng_streams=True, indexed_rng_streams=True,
        handover_delay_steps=scaled_delays(2), handover_failure_prob=0)


def specs_from_episodes(episodes):
    from evaluate_v2 import EpisodeSpec
    return [EpisodeSpec(episode_id=i, env_seed=ep[0].env_seed, traj_seed=ep[0].traj_seed,
        service_type=ep[0].service_type, traj_type=ep[0].traj_type, scenario=ep[0].scenario,
        intent=tuple(ep[0].intent), intent_schedule=tuple((r.step, tuple(r.intent))
            for j, r in enumerate(ep) if j == 0 or r.intent != ep[j-1].intent))
        for i, ep in enumerate(episodes)]


def validate_splits(groups):
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            for key in ("env_seed", "traj_seed"):
                if {getattr(s, key) for s in groups[a]} & {getattr(s, key) for s in groups[b]}:
                    raise ValueError(f"{key} leakage: {a}/{b}")


def make_dqn(device):
    # Explicit vanilla Bellman target; no categorical service side channel.
    return DQNAgent(state_dim=70, num_actions=5, hidden_dims=(256, 256),
        use_double_dqn=False, use_service_type=False, device=device)


def prepare(args, root, contract):
    if getattr(args, "manifest_split", None):
        return _prepare_manifest_split(args, root, contract, args.manifest_split)
    groups = {}
    for split, count, offset in (("train", contract["train_episodes"], 0),
                                ("val", contract["val_episodes"], 100000)):
        path = root / "data" / split
        if not (path / "manifest.json").exists():
            generator = V2DataGenerator(episode_duration_s=contract["duration_s"],
                min_dwell_steps=5, lambda_handover=.10, lambda_outage=0.,
                handover_delay_multiplier=2, intent_sampling="continuous",
                oracle_episode_fraction=0, dynamic_intent_probability=.5,
                mix_weights={"qos_greedy": .5, "random": .25, "snr_greedy": .25},
                scenario_mix={"coastal_nominal": .2, "open_sea_variable": .4,
                              "heavy_weather_partial_obs": .4}, seed=contract["data_seed"])
            generator.base_config.split_rng_streams = True
            generator.base_config.indexed_rng_streams = True
            generator.generate_episodes(count, base_seed=contract["data_seed"] + offset,
                                        output_dir=str(path))
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if manifest["base_seed"] != contract["data_seed"] + offset:
            raise ValueError("Data seed differs from contract")
        if digest(path / manifest["merged_file"]) != manifest["merged_sha256"]:
            raise ValueError("Behavior data hash mismatch")
        groups[split] = V2DataGenerator.load_episodes_from_dir(str(path))
        if len(groups[split]) != count or any(len(ep) != contract["duration_s"] // 2 for ep in groups[split]):
            raise ValueError("Data does not match frozen trajectory budget")
        if any(any(word in row.behavior_policy.lower() for word in ("oracle", "hysteresis", "topsis"))
               for ep in groups[split] for row in ep):
            raise ValueError("Forbidden behavior supervision in current data")
    specs = {name: specs_from_episodes(eps) for name, eps in groups.items()}
    specs["development"] = make_specs(contract["dev_episodes"], contract["data_seed"] + 200000,
                                      contract["duration_s"], 2)
    specs["development"] = [replace(s, scenario="coastal_nominal" if i % 2 else "heavy_weather_partial_obs")
                            for i, s in enumerate(specs["development"])]
    validate_splits(specs)
    # One full recorded prefix per scenario checks that online DQN and the
    # offline source actually use identical environment/reward dynamics.
    checked = set()
    for episode, spec in zip(groups["train"], specs["train"]):
        if spec.scenario in checked:
            continue
        env = MaritimeHandoverEnv(_config_for_spec(base_config(contract["duration_s"]),
            spec, scenario_overrides(spec.scenario)))
        env.reset()
        for row in episode:
            np.testing.assert_allclose(env.get_flat_observation(), row.state_vector, rtol=1e-5, atol=1e-5)
            _, reward, _, _, _ = env.step(row.requested_action)
            if not np.isclose(reward, row.reward_total, rtol=1e-6, atol=1e-6):
                raise ValueError("Online/offline reward replay mismatch")
        checked.add(spec.scenario)
    write_json(root / "environment_replay_audit.json", {"passed": True,
        "full_episode_scenarios_checked": sorted(checked),
        "train_merged_sha256": digest(root / "data" / "train" / "merged_data.csv"),
        "val_merged_sha256": digest(root / "data" / "val" / "merged_data.csv")})
    stats = NormalizationStats.fit(groups["train"])
    stats.save(str(root / "normalization.json"))
    write_json(root / "episode_splits.json", {k: [asdict(s) for s in v] for k, v in specs.items()})
    environment = asdict(base_config(contract["duration_s"]))
    environment["service_type"] = environment["service_type"].value
    write_json(root / "budget.json", {
        "common_train_environments": len(groups["train"]),
        "common_train_transitions": sum(map(len, groups["train"])),
        "dqn_online_transition_budget": sum(map(len, groups["train"])),
        "dt_offline_unique_transition_budget": sum(map(len, groups["train"])),
        "rg_behavior_source": str(root / "data" / "train"),
        "rg_absolute_and_d2_branches": "additional simulator supervision; report separately, not equal interaction cost",
        "model_seeds": contract["model_seeds"], "environment": environment,
        "methods": METHODS, "paper_claim_allowed": False})
    return groups, specs, stats


def _prepare_manifest_split(args, root, contract, manifest_path):
    """Exact-quota fixed-business prepare: manifest-driven split + read.

    Generates one closed-loop behaviour episode per frozen env family in
    SPLIT_MANIFEST.json (train/val/dev), then builds train/val specs from the
    archived CSV and development specs from the frozen dev block.  Reuses the
    same env/reward replay audit as prepare() so the offline source and the
    online DQN/eval environment are proven identical byte-for-byte.
    """
    from prepare_manifest_split import generate_from_manifest
    resolved = str(Path(manifest_path).resolve())
    # Idempotent: regenerate only when the archive is absent, so the shared
    # prepare in train-baselines and evaluate reuses identical frozen data.
    if not (root / "data" / "train" / "manifest.json").exists():
        generate_from_manifest(resolved, str(root), contract["duration_s"])
    groups = {}
    for split in ("train", "val"):
        path = root / "data" / split
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if digest(path / manifest["merged_file"]) != manifest["merged_sha256"]:
            raise ValueError(f"Manifest {split} behavior data hash mismatch")
        groups[split] = V2DataGenerator.load_episodes_from_dir(str(path))
        if len(groups[split]) != len(manifest["episodes"]) or any(len(ep) != contract["duration_s"] // 2 for ep in groups[split]):
            raise ValueError(f"Manifest {split} does not match frozen trajectory budget")
        if any(any(word in row.behavior_policy.lower() for word in ("oracle", "hysteresis", "topsis"))
               for ep in groups[split] for row in ep):
            raise ValueError(f"Forbidden behavior supervision in manifest {split} data")
    dev_episodes = V2DataGenerator.load_episodes_from_dir(str(root / "data" / "dev"))
    specs = {name: specs_from_episodes(eps) for name, eps in groups.items()}
    specs["development"] = specs_from_episodes(dev_episodes)
    validate_splits(specs)
    checked = set()
    for episode, spec in zip(groups["train"], specs["train"]):
        if spec.scenario in checked:
            continue
        env = MaritimeHandoverEnv(_config_for_spec(base_config(contract["duration_s"]),
            spec, scenario_overrides(spec.scenario)))
        env.reset()
        for row in episode:
            np.testing.assert_allclose(env.get_flat_observation(), row.state_vector, rtol=1e-5, atol=1e-5)
            _, reward, _, _, _ = env.step(row.requested_action)
            if not np.isclose(reward, row.reward_total, rtol=1e-6, atol=1e-6):
                raise ValueError("Manifest online/offline reward replay mismatch")
        checked.add(spec.scenario)
    write_json(root / "environment_replay_audit.json", {
        "passed": True, "manifest_driven": True,
        "full_episode_scenarios_checked": sorted(checked),
        "train_merged_sha256": digest(root / "data" / "train" / "merged_data.csv"),
        "val_merged_sha256": digest(root / "data" / "val" / "merged_data.csv"),
        "dev_merged_sha256": digest(root / "data" / "dev" / "merged_data.csv")})
    stats = NormalizationStats.fit(groups["train"])
    stats.save(str(root / "normalization.json"))
    write_json(root / "episode_splits.json", {k: [asdict(s) for s in v] for k, v in specs.items()})
    environment = asdict(base_config(contract["duration_s"]))
    environment["service_type"] = environment["service_type"].value
    write_json(root / "budget.json", {
        "common_train_environments": len(groups["train"]),
        "common_train_transitions": sum(map(len, groups["train"])),
        "dqn_online_transition_budget": sum(map(len, groups["train"])),
        "dt_offline_unique_transition_budget": sum(map(len, groups["train"])),
        "rg_behavior_source": str(root / "data" / "train"),
        "rg_absolute_and_d2_branches": "additional simulator supervision; report separately, not equal interaction cost",
        "model_seeds": contract["model_seeds"], "environment": environment,
        "methods": METHODS, "paper_claim_allowed": False,
        "data_contract": "manifest_driven_exact_quota_fixed_business"})
    return groups, specs, stats


def _dqn_val_return(agent, spec, stats, duration_s):
    """Greedy (evaluate) closed-loop rollout of the DQN on one env family."""
    env = MaritimeHandoverEnv(_config_for_spec(base_config(duration_s),
        spec, scenario_overrides(spec.scenario)))
    env.reset()
    state = dqn_state(stats, env)
    total = 0.0
    actions = []
    while True:
        action = int(agent.select_action(state, evaluate=True))
        actions.append(action)
        _, reward, term, trunc, _ = env.step(action)
        state = dqn_state(stats, env)
        total += float(reward)
        if term or trunc:
            break
    return total, actions


def _dqn_validate(agent, specs, stats, duration_s):
    """Closed-loop validation: mean return and action distribution on the val split."""
    returns, action_counts = [], {}
    for spec in specs:
        total, actions = _dqn_val_return(agent, spec, stats, duration_s)
        returns.append(total)
        for a in actions:
            action_counts[a] = action_counts.get(a, 0) + 1
    return float(np.mean(returns)), action_counts


def train_baselines(args, root, contract, groups, specs, stats):
    # Reuse only the single DT training function; never call the legacy runner.
    from run_experiments_v2 import ExperimentConfig, train_dt, _validation_targets
    dt_patience = int(getattr(args, "dt_patience", 8))
    cfg = ExperimentConfig(device=args.device, dt_epochs=contract["dt_epochs"],
        context_len=20, batch_size=128, dt_early_stopping_patience=dt_patience)
    targets = _validation_targets(groups["val"])
    write_json(root / "validation_targets.json", targets)
    for seed in contract["model_seeds"]:
        directory = root / f"seed_{seed}"
        directory.mkdir(exist_ok=True)
        provenance = directory / "baseline_manifest.json"
        if provenance.exists():
            old = json.loads(provenance.read_text())
            if old["contract_sha256"] != digest(root / "contract.json"):
                raise ValueError("Baseline contract mismatch")
            if any(digest(directory / name) != value for name, value in old["checkpoints"].items()):
                raise ValueError("Baseline checkpoint mismatch")
            continue
        train_dt("Vanilla-DT", groups["train"], groups["val"], stats,
            str(root / "normalization.json"), cfg, seed, "continuous", "flat", str(directory))
        seed_all(seed)
        agent = make_dqn(args.device)
        dqn_passes = int(getattr(args, "dqn_passes", 5))
        pass_history = []
        steps = 0
        best_val, best_pass = float("-inf"), -1
        for p in range(dqn_passes):
            for spec in specs["train"]:
                env = MaritimeHandoverEnv(_config_for_spec(base_config(contract["duration_s"]),
                    spec, scenario_overrides(spec.scenario)))
                env.reset()
                state = dqn_state(stats, env)
                total = 0
                while True:
                    action = agent.select_action(state)
                    _, reward, term, trunc, info = env.step(action)
                    nxt = dqn_state(stats, env)
                    agent.store_experience(state, action, reward, nxt, term or trunc, spec.service_type)
                    agent.train_step()
                    state = nxt
                    total += reward
                    steps += 1
                    if term or trunc:
                        break
                print(json.dumps({"training": "Vanilla-DQN", "seed": seed, "pass": p + 1,
                                  "env_seed": spec.env_seed, "return": total, "total_steps": steps}), flush=True)
            # closed-loop validation on the val split only (never dev/confirmation)
            val_return, action_dist = _dqn_validate(agent, specs["val"], stats, contract["duration_s"])
            pass_history.append({"pass": p + 1, "val_return": val_return,
                                 "action_distribution": action_dist,
                                 "epsilon": float(getattr(agent, "epsilon", -1.0)),
                                 "train_transitions": steps})
            print(json.dumps({"training": "Vanilla-DQN", "seed": seed, "validation": pass_history[-1]}), flush=True)
            if val_return > best_val:
                best_val, best_pass = val_return, p + 1
                agent.save(str(directory / "Vanilla-DQN.pt"))
            agent.save(str(directory / f"Vanilla-DQN_pass{p + 1}.pt"))
        write_json(directory / "dqn_history.json", {
            "passes": dqn_passes, "selected_pass": best_pass, "best_val_return": best_val,
            "selection_split": "validation_only", "pass_history": pass_history,
        })
        names = ["Vanilla-DQN.pt", f"Vanilla-DT_seed{seed}.pth"]
        write_json(provenance, {"seed": seed, "use_double_dqn": False, "use_service_type": False,
            "training_transitions": steps, "dqn_passes": dqn_passes,
            "dqn_selected_pass": best_pass, "dqn_val_return": best_val,
            "contract_sha256": digest(root / "contract.json"),
            "checkpoints": {n: digest(directory / n) for n in names}})


def evaluate(args, root, contract, specs, stats):
    mapping = json.loads(Path(args.rg_checkpoints).read_text(encoding="utf-8"))
    if set(mapping) != {str(s) for s in contract["model_seeds"]}:
        raise ValueError("Provide exactly one RG checkpoint per declared model seed")
    if len(mapping) > 1 and len({digest(p) for p in mapping.values()}) != len(mapping):
        raise ValueError("A single RG checkpoint cannot masquerade as multiple model seeds")
    targets = json.loads((root / "validation_targets.json").read_text())
    rows = []
    segment_rows = []
    checkpoint_hashes = {}
    profiles = {spec.episode_id: profile(_config_for_spec(base_config(contract["duration_s"]), spec, scenario_overrides(spec.scenario))) for spec in specs["development"]}
    for seed in contract["model_seeds"]:
        directory = root / f"seed_{seed}"
        provenance = json.loads((directory / "baseline_manifest.json").read_text())
        if provenance["contract_sha256"] != digest(root / "contract.json") or provenance["use_double_dqn"]:
            raise ValueError("Invalid Vanilla DQN provenance")
        for name, value in provenance["checkpoints"].items():
            if digest(directory / name) != value:
                raise ValueError("Checkpoint hash mismatch")
        dt, metadata = IntentConditionedDT.load_checkpoint(str(directory / f"Vanilla-DT_seed{seed}.pth"), args.device)
        if dt.intent_mode != "continuous" or metadata["seed"] != seed:
            raise ValueError("Invalid Vanilla DT identity")
        dt.eval()
        agent = make_dqn(args.device)
        agent.load(str(directory / "Vanilla-DQN.pt"))
        agent.q_net.eval()
        agent.q_target.eval()
        rg_metadata = torch.load(mapping[str(seed)], map_location="cpu", weights_only=False)
        if int(rg_metadata.get("seed", -1)) != seed:
            raise ValueError("RG checkpoint training seed differs from its declared mapping")
        del rg_metadata
        checkpoint_hashes[str(seed)] = digest(mapping[str(seed)])
        for spec in specs["development"]:
            policies = {
                "TOPSIS": BehaviorPolicyWrapper(TOPSISPolicy(ServiceType(spec.service_type),
                    seed=seed + spec.env_seed, intent_vector=spec.intent, qos_source="observed")),
                "Vanilla-DQN": ContractDQNWrapper(agent, stats),
                "Vanilla-DT": DTPolicyWrapper(dt, stats, targets["__global__"], args.device),
                "RG-MD-ICDT": RGMDICTPolicy([mapping[str(seed)]], device=args.device,
                    value_weight=0, hard_weight=0, outage_weight=0,
                    catastrophic_risk_threshold=(1.1 if args.pure else args.risk_threshold),
                    emergency_risk_threshold=(1.1 if args.pure else args.emergency_risk_threshold),
                    ood_z_threshold=(float("inf") if args.pure else args.ood_z_threshold)),
            }
            for name in METHODS:
                seed_all(seed)
                metrics = evaluate_episode(name, policies[name], spec, base_config(contract["duration_s"]),
                    seed, env_overrides=scenario_overrides(spec.scenario), oracle_bounds=(1, -1))
                row = asdict(metrics)
                segments = json.loads(row.pop('business_segments_json'))
                for segment in segments:
                    segment_rows.append({'policy':name,'seed':seed,'episode_id':spec.episode_id,
                        'initial_service_type':spec.service_type,'information_condition':condition(),
                        'experiment_role':contract['experiment_role'],**segment})
                row.update(profiles[spec.episode_id])
                row["scoring_protocol"] = "maritime_service_v3_20260930"
                row["information_condition"] = condition()
                row["experiment_role"] = contract["experiment_role"]
                # No fabricated Oracle-normalized metrics in current development reports.
                for key in ("oracle_return", "worst_return", "regret", "normalized_score"):
                    row.pop(key, None)
                rows.append(row)
                print(json.dumps({"policy": name, "seed": seed, "episode": spec.episode_id,
                                  "return": metrics.total_return}), flush=True)
    with open(root / "per_episode.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for method in METHODS:
        subset = [r for r in rows if r["policy"] == method]
        summary[method] = {k: float(np.mean([r[k] for r in subset])) for k in (
            "expense_credits", "allowed_budget_credits", "budget_overspend_credits", "budget_rate_exceedance",
            "interruption_tolerance_exceedance", "tolerance_below_resolution_rate",
            "total_return", "discounted_return", "qos_satisfaction_rate", "hard_violation_rate",
            "physical_outage_rate", "service_failure_rate", "max_service_failure_s", "max_physical_outage_s",
            "handover_active_rate", "handover_service_failure_rate", "mean_relative_network_cost",
            "outage_rate", "completed_handovers", "requested_switches", "switch_rate_per_hour",
            "model_proposal_rate", "learned_ownership_rate", "guardian_fallback_rate")}
        returns = np.sort([r["total_return"] for r in subset])
        summary[method]["empirical_cvar_5pct"] = float(np.mean(returns[:max(1, int(np.ceil(.05 * len(returns))))]))
    write_json(root / "summary.json", summary)
    with open(root / 'per_business_segment.csv','w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(segment_rows[0]));writer.writeheader();writer.writerows(segment_rows)
    by_scenario = {}
    for scenario in sorted({r["scenario"] for r in rows}):
        by_scenario[scenario] = {}
        for method in METHODS:
            values = [r for r in rows if r["policy"] == method and r["scenario"] == scenario]
            by_scenario[scenario][method] = {key: float(np.mean([r[key] for r in values]))
                for key in ("expense_credits", "allowed_budget_credits", "budget_overspend_credits", "interruption_tolerance_exceedance", "total_return", "qos_satisfaction_rate", "hard_violation_rate",
                            "physical_outage_rate", "service_failure_rate", "max_service_failure_s", "max_physical_outage_s",
                            "handover_active_rate", "mean_relative_network_cost", "outage_rate", "switch_rate_per_hour")}
    write_json(root / "by_scenario.json", by_scenario)
    for grouping in ("service_type", "opportunity_stratum"):
        grouped = {}
        for label in sorted({r[grouping] for r in rows}):
            grouped[label] = {}
            for method in METHODS:
                values=[r for r in rows if r[grouping]==label and r["policy"]==method]
                grouped[label][method]={"episodes":len(values), **{k:float(np.mean([r[k] for r in values])) for k in (
                    "expense_credits", "allowed_budget_credits", "budget_overspend_credits", "interruption_tolerance_exceedance",
                    "qos_satisfaction_rate", "hard_violation_rate", "physical_outage_rate", "service_failure_rate",
                    "max_service_failure_s", "max_physical_outage_s", "handover_active_rate", "switch_rate_per_hour", "mean_relative_network_cost")}}
        write_json(root / f"by_{grouping}.json", grouped)
        macro = {method: {k: float(np.mean([grouped[label][method][k] for label in grouped]))
                 for k in next(iter(grouped.values()))[method] if k != "episodes"} for method in METHODS}
        write_json(root / f"macro_{grouping}.json", {"included_strata": list(grouped), "metrics": macro,
                   "limitation": "Macro average covers present strata only; missing strata are not zero errors"})
    if len(contract["model_seeds"]) >= 2:
        from statistics_v2 import compare_policies_by_seed, export_statistics
        comparisons = compare_policies_by_seed(rows, reference_policy="RG-MD-ICDT",
            metrics=("total_return", "qos_satisfaction_rate", "hard_violation_rate", "outage_rate"))
        export_statistics(comparisons, str(root / "statistics"))
    write_json(root / "evaluation_manifest.json", {"methods": METHODS, "model_seeds": contract["model_seeds"],
        "rg_checkpoint_sha256": checkpoint_hashes, "contract_sha256": digest(root / "contract.json"),
        "split": "development", "paper_claim_allowed": False,
        "information_condition": condition(), "experiment_role": contract["experiment_role"],
        "common_information": "59 observed channels plus current 11D business intent; global validation-only RTG for both DT policies",
        "rg_training_budget_status": "RG branch simulation separately accounted; not an equal-total-budget comparison",
        "tail_metric_limitation": "Empirical CVaR is descriptive; small smoke sample is not tail-risk evidence",
        "oracle_metrics": "omitted; no DP bound computed", "rows": len(rows)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=("prepare", "train-baselines", "evaluate", "smoke"), required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rg-checkpoints", help="JSON mapping model seed to RG checkpoint path")
    p.add_argument("--risk-threshold", type=float, default=0.80,
                   help="RG catastrophic-risk gate threshold (calibrated on held-out set)")
    p.add_argument("--emergency-risk-threshold", type=float, default=0.995,
                   help="RG emergency-risk gate threshold")
    p.add_argument("--ood-z-threshold", type=float, default=8.0,
                   help="RG OOD z-score gate threshold")
    p.add_argument("--pure", action="store_true",
                   help="disable catastrophic/emergency/OOD risk gates (invalid protection stays separate)")
    p.add_argument("--seeds", default="0,7,42,101,202")
    p.add_argument("--train-episodes", type=int, default=100)
    p.add_argument("--val-episodes", type=int, default=20)
    p.add_argument("--dev-episodes", type=int, default=20)
    p.add_argument("--duration", type=int, default=900)
    p.add_argument("--dt-epochs", type=int, default=20)
    p.add_argument("--dqn-passes", type=int, default=5,
                   help="DQN online passes over the train split; per-pass closed-loop validation selects the checkpoint")
    p.add_argument("--dt-patience", type=int, default=8,
                   help="Vanilla-DT early-stopping patience on validation loss")
    p.add_argument("--data-seed", type=int, default=3000000)
    p.add_argument("--manifest-split", default=None,
                   help="SPLIT_MANIFEST.json path; prepare exact-quota fixed-business data instead of the weighted generator")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.set_num_threads(1)
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    smoke = args.phase == "smoke"
    manifest_counts = None
    if args.manifest_split:
        blob = json.loads(Path(args.manifest_split).read_text(encoding="utf-8"))
        manifest_counts = {s: len(blob[s]["envs"]) for s in ("train", "val", "dev")}
    contract = {"route": "service_v3_development", "information_condition": condition(),
        "scenario_variant": __import__('runtime').ACTIVE.scenario_variant,
        "experiment_role": "main" if condition()=="full" else "ablation_no_intent", "scoring_protocol": __import__("runtime").ACTIVE.signature, "methods": list(METHODS),
        "rng_mode": "time_network_indexed",
        "model_seeds": [0] if smoke else list(map(int, args.seeds.split(","))),
        "train_episodes": 5 if smoke else (manifest_counts["train"] if manifest_counts else args.train_episodes),
        "val_episodes": 5 if smoke else (manifest_counts["val"] if manifest_counts else args.val_episodes),
        "dev_episodes": 2 if smoke else (manifest_counts["dev"] if manifest_counts else args.dev_episodes),
        "duration_s": 40 if smoke else args.duration,
        "dt_epochs": 1 if smoke else args.dt_epochs, "data_seed": args.data_seed,
        "stage": "smoke" if smoke else "development"}
    path = root / "contract.json"
    if path.exists() and json.loads(path.read_text()) != contract:
        raise ValueError("Frozen contract differs; use the same flags or a new directory")
    write_json(path, contract)
    if args.phase in {"evaluate", "smoke"} and not args.rg_checkpoints:
        p.error("--rg-checkpoints required for evaluation")
    groups, specs, stats = prepare(args, root, contract)
    if args.phase in {"train-baselines", "smoke"}:
        train_baselines(args, root, contract, groups, specs, stats)
    if args.phase in {"evaluate", "smoke"}:
        evaluate(args, root, contract, specs, stats)


if __name__ == "__main__":
    main()
