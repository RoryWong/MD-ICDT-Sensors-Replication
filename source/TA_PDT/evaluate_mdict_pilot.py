"""Paired closed-loop development pilot for RG-MD-ICDT in target conditions."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from copy import deepcopy
import json
import os
import sys

import numpy as np
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
SIM = os.path.join(ROOT, "maritime_sim_V6")
if SIM not in sys.path:
    sys.path.insert(0, SIM)

from behavior_policies import TOPSISPolicy
from handover_env import DEFAULT_HANDOVER_DELAY_STEPS, HandoverEnvConfig
from reward_function import ServiceType

from evaluate_v2 import BehaviorPolicyWrapper, DTPolicyWrapper, EpisodeSpec, evaluate_episode
from generate_v2_data import sample_continuous_intent
from model_icdt import IntentConditionedDT
from policy_mdict import RGMDICTPolicy
from v2_dataset import NormalizationStats


TARGET_OVERRIDES = {
    "network_condition_intensity": 1.55,
    "condition_event_rate_multiplier": 2.20,
    "transient_event_rate_multiplier": 1.80,
    "event_duration_multiplier": 1.55,
    "correlated_weather_rate_per_hour": 2.00,
    "persistent_fault_rate_per_hour": 0.60,
    "measurement_delay_steps": 4,
    "scan_interval_steps": {"LTE": 10, "SAT_LEO": 12, "SAT_GEO": 20, "LoRa": 20, "VHF": 12},
    "observation_dropout_prob": 0.06,
    "event_observation_dropout_scale": 0.35,
    "snr_noise_std_db": 3.0,
    "throughput_noise_relative": 0.15,
    "latency_noise_relative": 0.15,
    "plr_noise_absolute": 0.020,
}


def scaled_delays(multiplier: float):
    delays = deepcopy(DEFAULT_HANDOVER_DELAY_STEPS)
    for source, row in delays.items():
        for target, value in row.items():
            if source != target:
                row[target] = max(0, int(value * multiplier))
    return delays


def make_specs(count: int, base_seed: int, duration_s: float, step_s: float):
    services = list(ServiceType)
    specs = []
    for index in range(count):
        service = services[index % len(services)]
        env_seed = base_seed + index * 100 + 1
        intent = sample_continuous_intent(
            service, env_seed + 90_000, 0.10, 0.45, (0.25, 0.75),
        )
        emergency = sample_continuous_intent(
            ServiceType.SAFETY_MESSAGE, env_seed + 95_000, 0.10, 0.45, (0.25, 0.75),
        )
        shift = max(1, int(0.55 * duration_s / step_s))
        specs.append(EpisodeSpec(
            episode_id=index, env_seed=env_seed, traj_seed=env_seed + 50_000,
            service_type=service.value, traj_type="C",
            scenario="heavy_weather_partial_obs", intent=tuple(intent),
            intent_schedule=((0, tuple(intent)), (shift, tuple(emergency))),
        ))
    return specs


def summarize(rows: list[dict]) -> dict:
    metrics = (
        "total_return", "discounted_return", "qos_satisfaction_rate",
        "hard_violation_rate", "outage_rate", "completed_handovers",
        "requested_switches", "safety_fallback_rate", "model_proposal_rate",
        "learned_ownership_rate", "guardian_fallback_rate",
    )
    policies = sorted({row["policy"] for row in rows})
    output = {}
    for policy in policies:
        subset = [row for row in rows if row["policy"] == policy]
        output[policy] = {
            metric: {
                "mean": float(np.mean([row[metric] for row in subset])),
                "std": float(np.std([row[metric] for row in subset], ddof=1)) if len(subset) > 1 else 0.0,
            }
            for metric in metrics
        }
    if "RG-MD-ICDT" in output:
        learned = [row for row in rows if row["policy"] == "RG-MD-ICDT"]
        output["paired_return_delta_vs_baselines"] = {}
        for baseline in ("TOPSIS", "Vanilla-DT", "Pure-MD-ICDT"):
            base = [row for row in rows if row["policy"] == baseline]
            if len(base) == len(learned):
                delta = [a["total_return"] - b["total_return"] for a, b in zip(learned, base)]
                output["paired_return_delta_vs_baselines"][baseline] = {
                    "mean": float(np.mean(delta)),
                    "wins": int(np.sum(np.asarray(delta) > 0)),
                    "ties": int(np.sum(np.asarray(delta) == 0)),
                    "n": len(delta),
                }
    return output


def run(args) -> dict:
    os.makedirs(args.output, exist_ok=True)
    stats = NormalizationStats.load(args.normalization)
    vanilla, _ = IntentConditionedDT.load_checkpoint(args.vanilla_dt, map_location=args.device)
    vanilla = vanilla.to(args.device).eval()
    with open(args.target_returns, "r", encoding="utf-8") as handle:
        targets = json.load(handle)
    specs = make_specs(args.episodes, args.base_seed, args.duration_s, args.step_s)
    base_config = HandoverEnvConfig(
        step_s=args.step_s, episode_duration_s=args.duration_s,
        min_dwell_steps=5, lambda_handover=0.10, lambda_outage=0.15,
        observation_noise=True, measurement_delay_steps=1,
        handover_delay_steps=scaled_delays(2.0), handover_failure_prob=0.0,
    )
    overrides = deepcopy(TARGET_OVERRIDES)
    rows = []
    for spec in specs:
        factories = {
            "RG-MD-ICDT": lambda: RGMDICTPolicy(
                [args.checkpoint], device=args.device,
                value_weight=args.value_weight, hard_weight=args.risk_weight,
                outage_weight=args.risk_weight,
            ),
            "Pure-MD-ICDT": lambda: RGMDICTPolicy(
                [args.checkpoint], device=args.device,
                value_weight=args.value_weight, hard_weight=args.risk_weight,
                outage_weight=args.risk_weight,
                catastrophic_risk_threshold=1.1, emergency_risk_threshold=1.1,
                ood_z_threshold=float("inf"),
            ),
            "TOPSIS": lambda: BehaviorPolicyWrapper(TOPSISPolicy(
                ServiceType(spec.service_type), seed=args.seed + spec.env_seed,
                intent_vector=spec.intent, qos_source="observed",
            )),
            "Vanilla-DT": lambda: DTPolicyWrapper(
                vanilla, stats, targets.get(spec.service_type, targets["__global__"]),
                device=args.device,
            ),
        }
        for name, factory in factories.items():
            metrics = evaluate_episode(
                name, factory(), spec, base_config, args.seed,
                env_overrides=overrides,
                # Development pilot does not use Oracle-normalized score; skip
                # the expensive non-deployable DP bound consistently for all.
                oracle_bounds=(1000.0, -1000.0),
            )
            rows.append(asdict(metrics))
            print(json.dumps({
                "policy": name, "episode": spec.episode_id,
                "return": metrics.total_return,
                "qos": metrics.qos_satisfaction_rate,
                "hard": metrics.hard_violation_rate,
                "ownership": metrics.learned_ownership_rate,
                "fallback": metrics.guardian_fallback_rate,
            }), flush=True)
    csv_path = os.path.join(args.output, "per_episode.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    with open(os.path.join(args.output, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vanilla-dt", required=True)
    parser.add_argument("--normalization", required=True)
    parser.add_argument("--target-returns", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=171_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--step-s", type=float, default=2.0)
    parser.add_argument("--duration-s", type=float, default=1800.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--value-weight", type=float, default=0.0)
    parser.add_argument("--risk-weight", type=float, default=0.0)
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
