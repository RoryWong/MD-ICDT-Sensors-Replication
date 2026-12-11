"""Pre-declared guardian risk-threshold calibration on development episodes."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os

import numpy as np

from evaluate_mdict_pilot import TARGET_OVERRIDES, make_specs, scaled_delays
from evaluate_v2 import evaluate_episode
from handover_env import HandoverEnvConfig
from policy_mdict import RGMDICTPolicy


def run(args):
    os.makedirs(args.output, exist_ok=True)
    specs = make_specs(args.episodes, args.base_seed, args.duration_s, 2.0)
    config = HandoverEnvConfig(
        step_s=2.0, episode_duration_s=args.duration_s, min_dwell_steps=5,
        lambda_handover=0.10, lambda_outage=0.15, observation_noise=True,
        measurement_delay_steps=1, handover_delay_steps=scaled_delays(2.0),
        handover_failure_prob=0.0,
    )
    thresholds = [float(value) for value in args.thresholds.split(",")]
    rows, summary = [], {}
    for threshold in thresholds:
        current = []
        for spec in specs:
            policy = RGMDICTPolicy(
                [args.checkpoint], device=args.device,
                value_weight=args.value_weight, hard_weight=args.risk_weight,
                outage_weight=args.risk_weight,
                catastrophic_risk_threshold=threshold,
            )
            metrics = evaluate_episode(
                f"RG-MD-ICDT-risk{threshold:.2f}", policy, spec, config, seed=0,
                env_overrides=TARGET_OVERRIDES, oracle_bounds=(1000.0, -1000.0),
            )
            row = asdict(metrics); row["risk_threshold"] = threshold
            rows.append(row); current.append(row)
            print(json.dumps({
                "threshold": threshold, "episode": spec.episode_id,
                "return": metrics.total_return,
                "hard": metrics.hard_violation_rate,
                "ownership": metrics.learned_ownership_rate,
                "fallback": metrics.guardian_fallback_rate,
            }), flush=True)
        returns = np.asarray([row["total_return"] for row in current])
        summary[f"{threshold:.2f}"] = {
            "mean_return": float(returns.mean()),
            "min_return": float(returns.min()),
            "return_std": float(returns.std(ddof=1)),
            "mean_qos": float(np.mean([row["qos_satisfaction_rate"] for row in current])),
            "mean_hard": float(np.mean([row["hard_violation_rate"] for row in current])),
            "mean_outage": float(np.mean([row["outage_rate"] for row in current])),
            "mean_ownership": float(np.mean([row["learned_ownership_rate"] for row in current])),
            "mean_fallback": float(np.mean([row["guardian_fallback_rate"] for row in current])),
        }
    eligible = {
        key: value for key, value in summary.items()
        if value["mean_ownership"] >= 0.90 and value["mean_fallback"] <= 0.10
    }
    # Guardian is calibrated for tail safety after control gates.  With this
    # small pilot, min return is a transparent development proxy, not a paper CI.
    selected = max(eligible, key=lambda key: (eligible[key]["min_return"], eligible[key]["mean_return"]))
    payload = {
        "selection_rule": "ownership>=0.90_and_fallback<=0.10_then_maximize_min_return",
        "selected_threshold": float(selected), "summary": summary,
        "paper_claim_allowed": False, "reason": "single_seed_five_episode_development_calibration",
    }
    with open(os.path.join(args.output, "guardian_calibration.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    return payload


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",required=True); parser.add_argument("--output",required=True)
    parser.add_argument("--thresholds",default="0.80,0.90,0.95")
    parser.add_argument("--episodes",type=int,default=5); parser.add_argument("--base-seed",type=int,default=171000)
    parser.add_argument("--duration-s",type=float,default=1800.0); parser.add_argument("--device",default="cuda")
    parser.add_argument("--value-weight",type=float,default=.05); parser.add_argument("--risk-weight",type=float,default=.5)
    args=parser.parse_args(); print(json.dumps(run(args),indent=2))


if __name__ == "__main__": main()
