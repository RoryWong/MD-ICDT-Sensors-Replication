"""Closed-loop validation-based checkpoint selection (validation split only).

Selects the best H-MD-ICDT (RG-MD-ICDT) checkpoint by mean closed-loop return on
the VALIDATION split, and reports action distribution + risk metrics.  Never
uses development/confirmation splits; those remain for the final comparison.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np

from evaluate_v2 import evaluate_episode
from generate_v2_data import V2DataGenerator, scenario_overrides
from policy_mdict import RGMDICTPolicy
from run_rg_experiments import base_config, seed_all, specs_from_episodes


class _CountingPolicy:
    """Wraps an RG policy to record the action distribution of a closed-loop rollout."""

    def __init__(self, policy: RGMDICTPolicy):
        self._p = policy
        self.action_counts: dict[int, int] = {}

    def reset(self, spec, observation, initial_info):
        self.action_counts = {}
        self._p.reset(spec, observation, initial_info)

    def act(self, observation, env):
        action = int(self._p.act(observation, env))
        self.action_counts[action] = self.action_counts.get(action, 0) + 1
        return action

    def observe(self, reward, info):
        self._p.observe(float(reward), info)

    def diagnostics(self):
        return self._p.diagnostics()


def _build_policy(checkpoint: str, device: str, pure: bool) -> RGMDICTPolicy:
    return RGMDICTPolicy(
        [checkpoint], device=device,
        value_weight=0, hard_weight=0, outage_weight=0,
        catastrophic_risk_threshold=(1.1 if pure else 0.80),
        emergency_risk_threshold=(1.1 if pure else 0.995),
        ood_z_threshold=(float("inf") if pure else 8.0),
    )


def validate(
    checkpoints: list[str], val_data: str, output: str, selected: str,
    duration_s: float = 900.0, device: str = "cuda", pure: bool = False,
    eval_seed: int = 0,
) -> dict:
    episodes = V2DataGenerator.load_episodes_from_dir(val_data)
    specs = specs_from_episodes(episodes)
    base = base_config(duration_s)
    results = []
    for ckpt in checkpoints:
        seed_all(eval_seed)
        policy = _build_policy(ckpt, device, pure)
        counting = _CountingPolicy(policy)
        returns, qos, hard, outage = [], [], [], []
        action_total: dict[int, int] = {}
        diag_agg = {}
        for spec in specs:
            metrics = evaluate_episode(
                "RG-MD-ICDT", counting, spec, base, eval_seed,
                env_overrides=scenario_overrides(spec.scenario), oracle_bounds=(1, -1),
            )
            returns.append(metrics.total_return)
            qos.append(metrics.qos_satisfaction_rate)
            hard.append(metrics.hard_violation_rate)
            outage.append(metrics.physical_outage_rate)
            for a, c in counting.action_counts.items():
                action_total[a] = action_total.get(a, 0) + c
            for k, v in counting.diagnostics().items():
                diag_agg.setdefault(k, []).append(v)
        results.append({
            "checkpoint": ckpt,
            "mean_return": float(np.mean(returns)),
            "mean_qos": float(np.mean(qos)),
            "mean_hard": float(np.mean(hard)),
            "mean_outage": float(np.mean(outage)),
            "action_distribution": {int(k): int(v) for k, v in action_total.items()},
            "diagnostics_mean": {k: float(np.mean(v)) for k, v in diag_agg.items()},
        })
        print(json.dumps(results[-1]), flush=True)
    best = max(results, key=lambda r: r["mean_return"])
    if selected and best["checkpoint"] != selected:
        shutil.copyfile(best["checkpoint"], selected)
    report = {
        "selection_split": "validation_only",
        "n_val_envs": len(specs),
        "pure": pure,
        "selected_checkpoint": best["checkpoint"],
        "selected_mean_return": best["mean_return"],
        "results": results,
    }
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", required=True,
                        help="comma-separated checkpoint paths (e.g. per-epoch)")
    parser.add_argument("--val-data", required=True, help="validation CSV directory")
    parser.add_argument("--output", required=True, help="JSON report path")
    parser.add_argument("--selected", default="", help="copy selected checkpoint here")
    parser.add_argument("--duration", type=float, default=900.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pure", action="store_true")
    parser.add_argument("--eval-seed", type=int, default=0)
    args = parser.parse_args()
    checkpoints = [c for c in args.checkpoints.split(",") if c.strip()]
    report = validate(
        checkpoints, args.val_data, args.output, args.selected,
        args.duration, args.device, args.pure, args.eval_seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
