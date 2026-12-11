"""Minimal self-test for the v3_7 diagnosis modules (no checkpoint required).

Exercises the pure helpers (horizon parsing, cumulative aggregation, stratified
sampling, episode summary) and the env-based category/candidate logic so a long
retrain is not wasted on a runtime bug in the diagnostic itself. Uses the
static ``RGMDICTPolicy._legal_mask`` so no trained checkpoint is needed.
"""
from __future__ import annotations

import json

from diagnose_common import _cumulative, parse_horizons
from diagnose_cost import COST_CATEGORIES, _candidate_set, _categorize
from diagnose_gate import _episode_summaries, _stratify
from evaluate_v2 import EpisodeSpec, _config_for_spec
from generate_v2_data import scenario_overrides
from handover_env import MaritimeHandoverEnv, NUM_ACTIONS
from policy_mdict import RGMDICTPolicy
from run_rg_experiments import base_config


def main():
    checks = 0

    # 1. horizon parsing
    assert parse_horizons("15,30,90,150") == (15, 30, 90, 150)
    checks += 1
    for bad in ("", "15,15,90", "90,15", "0", "x,"):
        try:
            parse_horizons(bad)
            raise AssertionError(f"parse_horizons({bad!r}) should raise ValueError")
        except ValueError:
            pass
    checks += 1

    # 2. cumulative aggregation over reward_breakdown rows
    row = {"total": 0.5, "expense_credits": 0.1, "handover_cost": 0.05,
           "continuity_cost": 0.02, "qos_satisfied": True, "hard_violation": False,
           "physical_outage": False, "budget_rate_exceeded": True}
    agg = _cumulative([row, row])
    assert abs(agg["return"] - 1.0) < 1e-9
    assert abs(agg["expense"] - 0.2) < 1e-9
    assert abs(agg["switch_loss"] - 0.1) < 1e-9
    assert abs(agg["total_cost"] - (0.2 + 0.1 + 0.04)) < 1e-9
    assert agg["qos_rate"] == 1.0 and agg["budget_exceeded_rate"] == 1.0
    checks += 1

    # 3. stratified sampling: evenly spaced, no earliest-only truncation
    rows = [{"scenario": "heavy_weather_partial_obs", "reason": "risk",
             "action_changed": (i % 2 == 0)} for i in range(100)]
    sampled, plan = _stratify(rows, list(range(100)), 10)
    assert len(sampled) == 20  # two strata x 10 each
    assert {p["stratum"]["action_changed"] for p in plan} == {True, False}
    assert all(p["sampled"] == 10 and p["total"] == 50 for p in plan)
    checks += 1

    # 4. real env category + candidate logic (no policy instance needed)
    spec = EpisodeSpec(episode_id=0, env_seed=97000000, traj_seed=98000000,
                       service_type="sensor_data", traj_type="C",
                       scenario="open_sea_variable")
    base = base_config(900.0)
    env = MaritimeHandoverEnv(_config_for_spec(base, spec, scenario_overrides(spec.scenario)))
    observation, _ = env.reset()
    cats = _categorize(env, RGMDICTPolicy, observation, {}, None)
    assert isinstance(cats, list) and set(cats) <= set(COST_CATEGORIES)
    cands = _candidate_set(env, RGMDICTPolicy, observation, 0)
    assert all(0 <= a < NUM_ACTIONS for a in cands)
    assert len(cands) == len(set(cands))
    checks += 1

    # 5. episode summary aggregation
    srow = {"episode": 0, "seed": 1, "scenario": "s", "service_type": "t",
            "reward": 0.5, "qos_satisfied": True, "hard_violation": False,
            "physical_outage": False, "budget_rate_exceeded": False,
            "expense_credits": 0.1, "allowed_budget_credits": 0.2,
            "switch_requested": False, "switch_blocked": False,
            "handover_completed": False, "reason": None}
    summ = _episode_summaries([srow])
    assert len(summ) == 1 and abs(summ[0]["return"] - 0.5) < 1e-9
    checks += 1

    print(json.dumps({"diagnose_smoke": "passed", "checks": checks}))


if __name__ == "__main__":
    main()
