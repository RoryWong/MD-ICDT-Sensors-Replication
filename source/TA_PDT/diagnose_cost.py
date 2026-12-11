"""Cost-focused network-selection diagnosis with same-prefix A/B/C branches.

Runs the frozen candidate in PURE mode (risk gates disabled) on independent
diagnosis families so the actor's own cost behaviour is isolated (guardian
replacements are reported separately by the gated gate diagnosis). Decision
points are sampled from pre-fixed cost strata covering:

  1. over-budget moments        (current link cost rate > budget rate)
  2. cheap-link recovery        (a cheap link's observed availability returns)
  3. high->low demand switch    (intent shift to a lower-throughput business)
  4. multiple legal links       (>=2 legal links satisfy observed service pass)
  5. low-cost control           (actor already on a low-cost, in-budget link)

From the same prefix it rolls out A = actor proposal, B = stay, and C = each
legal cheaper candidate (deduplicated), then continues with the same pure actor
under isolated common random numbers. Cost accounts for tariff + switch loss +
continuity, never just instantaneous tariff.

Diagnosis-only: never writes training labels, never touches the main run.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from diagnose_common import parse_horizons, roll_out_branch
from evaluate_v2 import _config_for_spec
from generate_v2_data import V2DataGenerator, scenario_overrides
from handover_env import MaritimeHandoverEnv, NUM_ACTIONS, ACTION_TO_NETWORK
from policy_mdict import RGMDICTPolicy
from reward_function import RewardCalculator
from run_rg_experiments import base_config, seed_all, specs_from_episodes

COST_CATEGORIES = ("over_budget", "cheap_recovery", "demand_drop", "multi_legal", "low_cost_control")
CHEAP_NETWORKS = ("VHF", "LoRa")
LOW_COST_CAP = 0.40  # LTE cost; anything at/below this is "low cost" for the control stratum


def _new_pure_policy(checkpoint, device):
    return RGMDICTPolicy([checkpoint], device=device, value_weight=0,
                         hard_weight=0, outage_weight=0,
                         catastrophic_risk_threshold=1.1,
                         emergency_risk_threshold=1.1,
                         ood_z_threshold=float("inf"))


def _categorize(env, policy, observation, prev_obs_avail, prev_intent):
    cats = []
    current_net = env.current_network
    current_cost = RewardCalculator.NETWORK_COST.get(current_net, 0.5) if current_net else 0.5
    budget_rate = float(env._reward_calc.requirements.get("budget_rate", 0.0))
    legal = policy._legal_mask(observation, env)
    observed = env.observed_qos
    threshold = env.config.availability_threshold

    if current_cost > budget_rate + 1e-9:
        cats.append("over_budget")

    for net in CHEAP_NETWORKS:
        prev_avail = float(prev_obs_avail.get(net, 0.0)) >= threshold
        curr_avail = float(observed.get(net, {}).get("availability", 0.0)) >= threshold
        if curr_avail and not prev_avail:
            cats.append("cheap_recovery")
            break

    if bool(env._intent_changed_this_step) and prev_intent is not None:
        if float(env.current_intent[0]) < float(prev_intent[0]) - 1e-9:
            cats.append("demand_drop")

    passing = []
    for a in range(NUM_ACTIONS):
        if not legal[a]:
            continue
        net = ACTION_TO_NETWORK[a]
        b = env._reward_calc.calculate_reward_breakdown(observed.get(net, {}), net)
        if b.get("qos_satisfied", False):
            passing.append(a)
    if len(passing) >= 2:
        cats.append("multi_legal")

    if current_cost <= LOW_COST_CAP + 1e-9 and current_cost <= budget_rate + 1e-9:
        cats.append("low_cost_control")

    return cats


def _candidate_set(env, policy, observation, proposal):
    legal = policy._legal_mask(observation, env)
    current = int(env.current_action)
    current_net = env.current_network
    current_cost = RewardCalculator.NETWORK_COST.get(current_net, 0.5) if 0 <= current < NUM_ACTIONS else 1.0
    cheaper = [a for a in range(NUM_ACTIONS)
               if legal[a] and RewardCalculator.NETWORK_COST[ACTION_TO_NETWORK[a]] < current_cost - 1e-9]
    ordered = [proposal, current] + cheaper
    out = []
    for a in ordered:
        if 0 <= a < NUM_ACTIONS and a not in out:
            out.append(int(a))
    return out


def _roll_episode(spec, base, policy, horizons, sample_keys,
                  reference=None, ref_offset=0):
    env = MaritimeHandoverEnv(_config_for_spec(base, spec, scenario_overrides(spec.scenario)))
    observation, initial_info = env.reset()
    policy.reset(spec, observation, initial_info)
    rows, counterfactuals = [], []
    first_mismatch = None
    prev_obs_avail = {}
    prev_intent = None
    t = 0
    while True:
        action = int(policy.act(observation, env))
        d = policy.last_decision or {}
        proposal = int(d.get("proposal", action))
        curr_obs_avail = {net: q.get("availability", 0.0) for net, q in env.observed_qos.items()}
        curr_intent = env.current_intent.copy()
        cats = _categorize(env, policy, observation, prev_obs_avail, prev_intent)
        row = {
            "episode": spec.episode_id, "seed": spec.env_seed, "step": t,
            "scenario": spec.scenario, "service_type": spec.service_type,
            "schedule": "dynamic" if spec.intent_schedule else "fixed",
            "intent": [round(float(x), 6) for x in env.current_intent],
            "current_network": env.current_network,
            "current_action": int(env.current_action),
            "current_cost": RewardCalculator.NETWORK_COST.get(env.current_network, 0.5) if env.current_network else None,
            "budget_rate": float(env._reward_calc.requirements.get("budget_rate", 0.0)),
            "legal": [int(x) for x in policy._legal_mask(observation, env)],
            "proposal": proposal, "action": action,
            "categories": cats,
        }
        rows.append(row)
        if reference is not None:
            ref = reference[ref_offset + t]
            if first_mismatch is None and (
                ref["proposal"] != row["proposal"] or ref["action"] != row["action"]
            ):
                first_mismatch = {"episode": spec.episode_id, "step": t,
                                  "pass1": ref, "pass2": {"proposal": proposal, "action": action}}
        if (spec.episode_id, t) in sample_keys:
            observed = env.observed_qos
            candidates = _candidate_set(env, policy, observation, proposal)
            branches = {}
            for cand in candidates:
                branches[str(cand)] = roll_out_branch(env, policy, cand, horizons)
            counterfactuals.append({
                "episode": spec.episode_id, "seed": spec.env_seed, "step": t,
                "scenario": spec.scenario, "service_type": spec.service_type,
                "schedule": "dynamic" if spec.intent_schedule else "fixed",
                "intent": [round(float(x), 6) for x in env.current_intent],
                "current_network": env.current_network,
                "current_action": int(env.current_action),
                "current_cost": RewardCalculator.NETWORK_COST.get(env.current_network, 0.5) if env.current_network else None,
                "budget_rate": float(env._reward_calc.requirements.get("budget_rate", 0.0)),
                "legal": [int(x) for x in policy._legal_mask(observation, env)],
                "observed_qos": {net: {k: round(float(v), 6) for k, v in q.items()}
                                 for net, q in observed.items()},
                "proposal": proposal, "action": action,
                "categories": cats,
                "candidate_actions": candidates,
                "predicted": {
                    "actor_scores": d.get("actor_scores"),
                    "predicted_return_lcb": d.get("predicted_return_lcb"),
                    "predicted_hard_risk": d.get("predicted_hard_risk"),
                    "predicted_outage_risk": d.get("predicted_outage_risk"),
                },
                "branches": branches,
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
        row["budget_rate_exceeded"] = bool(b.get("budget_rate_exceeded", False))
        row["relative_network_cost"] = float(b.get("relative_network_cost", 0.0))
        prev_obs_avail = curr_obs_avail
        prev_intent = curr_intent
        t += 1
        if terminated or truncated:
            break
    return rows, counterfactuals, first_mismatch


def _stratify_by_category(rows, max_per_stratum):
    """Evenly-spaced pre-fixed sampling within each cost category."""
    by_cat = defaultdict(list)
    for i, r in enumerate(rows):
        for c in r["categories"]:
            by_cat[c].append(i)
    sampled, plan = [], []
    for cat in COST_CATEGORIES:
        idxs = sorted(by_cat.get(cat, []))
        n = len(idxs)
        k = min(n, max_per_stratum)
        if k <= 0:
            plan.append({"category": cat, "total": 0, "sampled": 0, "coverage": None})
            continue
        picks = sorted({int(round(x)) for x in np.linspace(0, n - 1, k)})
        sampled.extend(idxs[p] for p in picks)
        plan.append({"category": cat, "total": n, "sampled": k,
                     "coverage": round(k / n, 4) if n else None})
    return sampled, plan


def diagnose(checkpoint, val_data, output, duration_s=900.0, device="cuda",
             horizons=(15, 30, 90, 150, 450), max_per_stratum=40,
             verify_isolation=False):
    episodes = V2DataGenerator.load_episodes_from_dir(val_data)
    specs = specs_from_episodes(episodes)
    base = base_config(duration_s)
    seed_all(0)
    policy = _new_pure_policy(checkpoint, device)

    all_rows = []
    for spec in specs:
        rows, _, _ = _roll_episode(spec, base, policy, horizons, set())
        all_rows.extend(rows)

    sampled_idx, sampling_plan = _stratify_by_category(all_rows, max_per_stratum)
    sample_keys = {(all_rows[i]["episode"], all_rows[i]["step"]) for i in sampled_idx}

    counterfactuals, mismatches = [], []
    cursor = 0
    for spec in specs:
        rows, cfs, mismatch = _roll_episode(
            spec, base, policy, horizons, sample_keys,
            reference=all_rows, ref_offset=cursor,
        )
        cursor += len(rows)
        counterfactuals.extend(cfs)
        if mismatch is not None:
            mismatches.append(mismatch)

    category_totals = {cat: sum(1 for r in all_rows if cat in r["categories"])
                       for cat in COST_CATEGORIES}
    report = {
        "checkpoint": checkpoint, "mode": "pure_actor_cost",
        "n_diagnosis_envs": len(specs), "n_steps": len(all_rows),
        "category_totals": category_totals,
        "sampling_plan": sampling_plan,
        "n_counterfactuals_sampled": len(counterfactuals),
        "isolation_verified": (not mismatches) if verify_isolation else None,
        "isolation_mismatches": mismatches if verify_isolation else None,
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--val-data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--duration", type=float, default=900.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--horizons", default="15,30,90,150,450")
    p.add_argument("--max-per-stratum", type=int, default=40)
    p.add_argument("--verify-isolation", action="store_true")
    args = p.parse_args()
    report = diagnose(
        args.checkpoint, args.val_data, args.output, args.duration, args.device,
        parse_horizons(args.horizons), args.max_per_stratum, args.verify_isolation,
    )
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("sampling_plan",)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
