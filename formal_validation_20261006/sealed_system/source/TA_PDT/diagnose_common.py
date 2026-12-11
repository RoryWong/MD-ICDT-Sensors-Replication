"""Shared step-level diagnosis helpers (diagnosis-only, v3_7).

These helpers never write training labels and never touch the main run. The
counterfactual branch rollout deep-copies the environment and clones the
continuation policy, so the main trajectory is untouched; indexed RNG streams
plus the captured physics RNG state give isolated common random numbers across
candidate branches.

Physical outage is taken from ``reward_breakdown["physical_outage"]``
(``unavailable OR throughput<=0 OR packet_loss>=1``), matching the frozen
protocol. It is NEVER derived from ``outage_cost`` (which is hardcoded to 0.0
in v2 and is a cost term, not an outage indicator).
"""
from __future__ import annotations

import copy

import numpy as np

from generate_mdict_d2 import _clone_continuation
from handover_env import MaritimeHandoverEnv
from policy_mdict import RGMDICTPolicy

# Pre-declared counterfactual horizons (steps @ 2s), consistent with the D2
# consequence head DEFAULT_HORIZONS. Rollouts record actual executed length and
# truncation so partial horizons are never reported as complete.
DEFAULT_COST_HORIZONS = (15, 30, 90, 150)


def _max_true_run(values) -> int:
    longest = current = 0
    for value in values:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return int(longest)


def _cumulative(rows) -> dict:
    """Aggregate a list of reward_breakdown dicts over the executed window."""
    if not rows:
        empty = {
            "return": 0.0, "expense": 0.0, "switch_loss": 0.0,
            "continuity_cost": 0.0, "total_cost": 0.0,
            "qos_rate": 0.0, "hard_rate": 0.0, "physical_outage_rate": 0.0,
            "budget_exceeded_rate": 0.0, "max_service_failure_steps": 0,
            "max_physical_outage_steps": 0,
        }
        return empty
    n = len(rows)
    expense = sum(float(r.get("expense_credits", 0.0)) for r in rows)
    switch_loss = sum(float(r.get("handover_cost", 0.0)) for r in rows)
    continuity = sum(float(r.get("continuity_cost", 0.0)) for r in rows)
    return {
        "return": float(sum(r.get("total", 0.0) for r in rows)),
        "expense": float(expense),
        "switch_loss": float(switch_loss),
        "continuity_cost": float(continuity),
        "total_cost": float(expense + switch_loss + continuity),
        "qos_rate": float(np.mean([bool(r.get("qos_satisfied", False)) for r in rows])),
        "hard_rate": float(np.mean([bool(r.get("hard_violation", False)) for r in rows])),
        "physical_outage_rate": float(np.mean([bool(r.get("physical_outage", False)) for r in rows])),
        "budget_exceeded_rate": float(np.mean([bool(r.get("budget_rate_exceeded", False)) for r in rows])),
        "max_service_failure_steps": _max_true_run([not bool(r.get("qos_satisfied", False)) for r in rows]),
        "max_physical_outage_steps": _max_true_run([bool(r.get("physical_outage", False)) for r in rows]),
    }


def roll_out_branch(
    env: MaritimeHandoverEnv,
    policy: RGMDICTPolicy,
    first_action: int,
    horizons=DEFAULT_COST_HORIZONS,
) -> dict:
    """Execute ``first_action`` then continue with a cloned policy for up to
    max(horizons) steps, recording per-step breakdown plus per-horizon
    cumulative statistics.

    The passed ``policy`` has already called act() at the decision point, so its
    states list already contains the current observation; the clone therefore
    starts aligned (len(states) == len(actions) + 1) and the first observe()
    pairs with that already-present state. The branch environment and the
    continuation policy are independent copies, so this call does not perturb
    the caller's environment, model history, observation buffer or random
    stream.
    """
    horizon_steps = sorted({int(h) for h in horizons})
    max_h = horizon_steps[-1]
    branch = copy.deepcopy(env)
    cont = _clone_continuation(policy)
    observation = branch._build_observation()
    action = int(first_action)
    rows = []
    terminated = truncated = False
    for _ in range(max_h):
        observation, reward, term, trunc, info = branch.step(action)
        terminated, truncated = bool(term), bool(trunc)
        rows.append(dict(info["reward_breakdown"]))
        cont.observe(float(reward), info)
        if terminated or truncated:
            break
        action = int(cont.act(observation, branch))

    per_horizon = {str(h): _cumulative(rows[:min(h, len(rows))]) for h in horizon_steps}
    per_horizon["executed"] = _cumulative(rows)
    return {
        "steps": len(rows),
        "horizons_requested": horizon_steps,
        "terminated": terminated,
        "truncated": truncated,
        "horizon_complete": len(rows) >= max_h,
        "per_horizon": per_horizon,
    }


def parse_horizons(raw: str) -> tuple:
    """Parse a comma-separated horizon list; must be positive, ascending, unique."""
    parts = [p.strip() for p in raw.split(",")]
    if not any(parts):
        raise ValueError("horizons must be a non-empty comma-separated list")
    out = []
    for part in parts:
        if not part:
            raise ValueError("horizons contains an empty entry")
        value = int(part)
        if value <= 0:
            raise ValueError(f"horizon {value!r} must be positive")
        out.append(value)
    if tuple(sorted(out)) != tuple(out) or len(set(out)) != len(out):
        raise ValueError("horizons must be ascending and unique")
    return tuple(out)
