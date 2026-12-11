"""Step-level risk-gate diagnosis with corrected sampling, physical-outage
definition, calibration, same-environment pure/gated comparison and isolation
verification (v3_7).

Corrections over the v3_6 diagnostic:
  * ALL gate interventions are recorded (no per-seed cap); the v3_6 "600" was a
    200-per-seed truncation of the earliest triggers.
  * Counterfactual branches are drawn by PRE-FIXED stratified sampling across
    (scenario, reason, action_changed), evenly spaced within each stratum, so
    every diagnosis family and the whole episode window are covered.
  * Physical outage uses reward_breakdown["physical_outage"] (never outage_cost).
  * selected_risk is reported as a PREDICTION; the branch's actual hard/outage
    outcome is recorded alongside so calibration can be checked (no claim that
    "predicted high == actually high").
  * --pure runs the SAME diagnosis families with gates disabled, so the
    complete pure-vs-gated comparison happens on one environment set.
  * --verify-isolation re-runs a log-only pass and compares step decisions
    against the counterfactual-enabled pass to prove branches do not perturb
    the main trajectory.

Diagnosis-only: never writes training labels, never touches the main run.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np

from diagnose_common import parse_horizons, roll_out_branch
from evaluate_v2 import _config_for_spec
from generate_v2_data import V2DataGenerator, scenario_overrides
from handover_env import MaritimeHandoverEnv
from policy_mdict import RGMDICTPolicy
from run_rg_experiments import base_config, seed_all, specs_from_episodes


def _new_policy(checkpoint: str, device: str, pure: bool) -> RGMDICTPolicy:
    if pure:
        thresholds = dict(catastrophic_risk_threshold=1.1,
                          emergency_risk_threshold=1.1,
                          ood_z_threshold=float("inf"))
    else:
        thresholds = dict(catastrophic_risk_threshold=0.80,
                          emergency_risk_threshold=0.995,
                          ood_z_threshold=8.0)
    return RGMDICTPolicy([checkpoint], device=device, value_weight=0,
                         hard_weight=0, outage_weight=0, **thresholds)


def _roll_episode(spec, base, policy, horizons, sample_keys,
                  reference=None, ref_offset=0):
    """Roll one episode; returns (rows, intervention_indices, counterfactuals,
    first_mismatch). ``sample_keys`` is a set of (episode_id, step) at which to
    run counterfactual branches. When ``reference`` is given, each step's
    (proposal, action, reason) is compared against it to verify that
    counterfactual branches did not perturb the main trajectory."""
    env = MaritimeHandoverEnv(_config_for_spec(base, spec, scenario_overrides(spec.scenario)))
    observation, initial_info = env.reset()
    policy.reset(spec, observation, initial_info)
    rows, interventions, counterfactuals = [], [], []
    first_mismatch = None
    t = 0
    while True:
        action = int(policy.act(observation, env))
        d = policy.last_decision or {}
        proposal = int(d.get("proposal", action))
        reason = d.get("reason")
        row = {
            "episode": spec.episode_id, "seed": spec.env_seed, "step": t,
            "scenario": spec.scenario, "service_type": spec.service_type,
            "intent": [round(float(x), 6) for x in env.current_intent],
            "legal": [int(x) for x in env.immediately_executable_mask()],
            "current_action": int(env.current_action),
            "proposal": proposal, "action": action, "reason": reason,
            "action_changed": bool(reason is not None and action != proposal),
            "selected_risk": d.get("selected_risk"),
            "selected_uncertainty": d.get("selected_uncertainty"),
        }
        if reason is not None:
            interventions.append(len(rows))
        rows.append(row)
        if reference is not None:
            ref = reference[ref_offset + t]
            if first_mismatch is None and (
                ref["proposal"] != row["proposal"]
                or ref["action"] != row["action"]
                or ref["reason"] != row["reason"]
            ):
                first_mismatch = {
                    "episode": spec.episode_id, "step": t,
                    "pass1": {"proposal": ref["proposal"], "action": ref["action"], "reason": ref["reason"]},
                    "pass2": {"proposal": row["proposal"], "action": row["action"], "reason": row["reason"]},
                }
        if (spec.episode_id, t) in sample_keys:
            g = roll_out_branch(env, policy, action, horizons)
            p = roll_out_branch(env, policy, proposal, horizons)
            counterfactuals.append({
                "episode": spec.episode_id, "seed": spec.env_seed, "step": t,
                "scenario": spec.scenario, "reason": reason,
                "proposal_action": proposal, "guardian_action": action,
                "action_changed": bool(action != proposal),
                "selected_risk": d.get("selected_risk"),
                "selected_uncertainty": d.get("selected_uncertainty"),
                "guardian_outcome": g, "proposal_outcome": p,
            })
        observation, reward, terminated, truncated, info = env.step(action)
        policy.observe(float(reward), info)
        b = info["reward_breakdown"]
        row["reward"] = float(reward)
        row["qos_satisfied"] = bool(b.get("qos_satisfied", False))
        row["hard_violation"] = bool(b.get("hard_violation", False))
        row["physical_outage"] = bool(b.get("physical_outage", False))
        row["expense_credits"] = float(b.get("expense_credits", 0.0))
        row["allowed_budget_credits"] = float(b.get("allowed_budget_credits", 0.0))
        row["handover_cost"] = float(b.get("handover_cost", 0.0))
        row["continuity_cost"] = float(b.get("continuity_cost", 0.0))
        row["relative_network_cost"] = float(b.get("relative_network_cost", 0.0))
        row["budget_rate_exceeded"] = bool(b.get("budget_rate_exceeded", False))
        row["switch_requested"] = bool(info.get("switch_requested", False))
        row["switch_blocked"] = bool(info.get("switch_blocked", False))
        row["handover_completed"] = bool(info.get("handover_completed", False))
        row["current_network"] = info.get("current_network_after")
        t += 1
        if terminated or truncated:
            break
    return rows, interventions, counterfactuals, first_mismatch


def _stratify(rows, indices, max_per_stratum):
    strata = defaultdict(list)
    for i in indices:
        r = rows[i]
        strata[(r["scenario"], r["reason"], r["action_changed"])].append(i)
    sampled, plan = [], []
    for key in sorted(strata, key=lambda k: (str(k[0]), str(k[1]), str(k[2]))):
        idxs = strata[key]
        n = len(idxs)
        k = min(n, max_per_stratum)
        if k <= 0:
            continue
        picks = sorted({int(round(x)) for x in np.linspace(0, n - 1, k)})
        sampled.extend(idxs[p] for p in picks)
        plan.append({
            "stratum": {"scenario": key[0], "reason": key[1], "action_changed": bool(key[2])},
            "total": n, "sampled": k, "coverage": round(k / n, 4) if n else None,
        })
    return sampled, plan


def _episode_summaries(rows):
    by_ep = defaultdict(list)
    for r in rows:
        by_ep[r["episode"]].append(r)
    summaries = []
    for ep in sorted(by_ep):
        part = by_ep[ep]
        n = len(part)
        expense = sum(r["expense_credits"] for r in part)
        allowance = sum(r["allowed_budget_credits"] for r in part)
        summaries.append({
            "episode": ep, "seed": part[0]["seed"], "scenario": part[0]["scenario"],
            "service_type": part[0]["service_type"], "n_steps": n,
            "return": sum(r["reward"] for r in part),
            "qos_rate": float(np.mean([r["qos_satisfied"] for r in part])),
            "hard_rate": float(np.mean([r["hard_violation"] for r in part])),
            "physical_outage_rate": float(np.mean([r["physical_outage"] for r in part])),
            "budget_exceeded_rate": float(np.mean([r["budget_rate_exceeded"] for r in part])),
            "expense_credits": expense, "allowed_budget_credits": allowance,
            "budget_overspend_credits": max(0.0, expense - allowance),
            "n_switch_requested": sum(r["switch_requested"] for r in part),
            "n_switch_blocked": sum(r["switch_blocked"] for r in part),
            "n_handover_completed": sum(r["handover_completed"] for r in part),
            "n_interventions": sum(1 for r in part if r["reason"] is not None),
        })
    return summaries


def diagnose(checkpoint, val_data, output, duration_s=900.0, device="cuda",
             horizons=(15, 30, 90, 150), max_per_stratum=50, pure=False,
             verify_isolation=False):
    episodes = V2DataGenerator.load_episodes_from_dir(val_data)
    specs = specs_from_episodes(episodes)
    base = base_config(duration_s)
    seed_all(0)
    policy = _new_policy(checkpoint, device, pure)

    # Pass 1: log-only (authoritative main trajectory, no counterfactuals).
    all_rows, all_interventions = [], []
    for spec in specs:
        rows, idxs, _, _ = _roll_episode(spec, base, policy, horizons, set())
        offset = len(all_rows)
        all_rows.extend(rows)
        all_interventions.extend(offset + i for i in idxs)

    sampled_idx, sampling_plan = _stratify(all_rows, all_interventions, max_per_stratum)
    sample_keys = {(all_rows[i]["episode"], all_rows[i]["step"]) for i in sampled_idx}

    # Pass 2: counterfactuals at sampled points, verifying main trajectory matches pass 1.
    counterfactuals, mismatches = [], []
    cursor = 0
    for spec in specs:
        rows, _, cfs, mismatch = _roll_episode(
            spec, base, policy, horizons, sample_keys,
            reference=all_rows, ref_offset=cursor,
        )
        cursor += len(rows)
        counterfactuals.extend(cfs)
        if mismatch is not None:
            mismatches.append(mismatch)

    changed = [c for c in counterfactuals if c["action_changed"]]
    horizon_key = str(sorted(horizons)[-1])

    def diff_at(c):
        g = c["guardian_outcome"]["per_horizon"]["executed"]["return"]
        p = c["proposal_outcome"]["per_horizon"]["executed"]["return"]
        return p - g

    report = {
        "checkpoint": checkpoint,
        "mode": "pure" if pure else "gated",
        "n_diagnosis_envs": len(specs),
        "n_steps": len(all_rows),
        "n_interventions": len(all_interventions),
        "n_action_changed": sum(1 for i in all_interventions if all_rows[i]["action_changed"]),
        "n_action_unchanged": sum(1 for i in all_interventions if not all_rows[i]["action_changed"]),
        "reason_counts": _reason_counts(all_rows, all_interventions),
        "intervention_by_scenario": _intervention_by_scenario(all_rows, all_interventions),
        "sampling_plan": sampling_plan,
        "n_counterfactuals_sampled": len(counterfactuals),
        "n_counterfactuals_action_changed": len(changed),
        "counterfactual_summary": _counterfactual_summary(changed, diff_at),
        "isolation_verified": (not mismatches) if verify_isolation else None,
        "isolation_mismatches": mismatches if verify_isolation else None,
        "episode_summaries": _episode_summaries(all_rows),
    }
    with open(output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(output + ".steplog.jsonl", "w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    if counterfactuals:
        with open(output + ".counterfactuals.jsonl", "w", encoding="utf-8") as f:
            for c in counterfactuals:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return report


def _reason_counts(rows, indices):
    counts = defaultdict(int)
    for i in indices:
        counts[rows[i]["reason"]] += 1
    return {str(k): v for k, v in sorted(counts.items(), key=lambda kv: str(kv[0]))}


def _intervention_by_scenario(rows, indices):
    out = defaultdict(lambda: {"total": 0, "action_changed": 0})
    for i in indices:
        r = rows[i]
        out[r["scenario"]]["total"] += 1
        out[r["scenario"]]["action_changed"] += int(r["action_changed"])
    return {k: dict(v) for k, v in sorted(out.items())}


def _counterfactual_summary(changed, diff_at):
    if not changed:
        return {"n": 0, "proposal_better": 0, "guardian_better": 0, "tie": 0,
                "mean_diff_return": None, "mean_abs_diff_return": None}
    diffs = [diff_at(c) for c in changed]
    pb = sum(1 for x in diffs if x > 1e-6)
    gb = sum(1 for x in diffs if x < -1e-6)
    tie = sum(1 for x in diffs if abs(x) <= 1e-6)
    return {
        "n": len(changed),
        "proposal_better": pb, "guardian_better": gb, "tie": tie,
        "mean_diff_return": float(np.mean(diffs)),
        "mean_abs_diff_return": float(np.mean([abs(x) for x in diffs])),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--val-data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--duration", type=float, default=900.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--horizons", default="15,30,90,150")
    p.add_argument("--max-per-stratum", type=int, default=50)
    p.add_argument("--pure", action="store_true")
    p.add_argument("--verify-isolation", action="store_true")
    args = p.parse_args()
    report = diagnose(
        args.checkpoint, args.val_data, args.output, args.duration, args.device,
        parse_horizons(args.horizons), args.max_per_stratum, args.pure,
        args.verify_isolation,
    )
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("episode_summaries", "sampling_plan")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
