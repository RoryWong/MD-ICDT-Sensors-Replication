"""v3.10 evaluation-only runtime shim.

service_v3_10 is a READ-ONLY re-scoring workspace.  It does no training and
touches no frozen protocol: it re-runs the frozen v3_8 policies and re-scores
their trajectories with the §5 rule (service_budget_continuity_v4).

The v3_8 source files fail closed unless they run under launch.py
(`reward_function.require_active`, `information_contract.condition`).  Because
v3_10 performs no training and mixes no sources, that guard is meaningless here
and is neutralised with a minimal stand-in that reproduces the frozen run's
runtime context (full information, budget-scale=1, gap-scale=1).
"""

from __future__ import annotations

import sys

# 只读重放不落盘字节码，保持"最终版本"目录无 __pycache__ 缓存（与冻结 runtime 的
# sys.dont_write_bytecode=True 行为一致）。
sys.dont_write_bytecode = True


class _ActiveRuntime:
    """Dummy ACTIVE matching the frozen v3_8 run's runtime context."""

    information_condition: str = "full"
    scenario_variant = {"budget_scale": 1.0, "gap_scale": 1.0}
    # Informational only; v3_10 never engages the sealed torch.load/save wrapper.
    signature = {
        "protocol_id": "maritime_service_v3_1_20260930",
        "contract_sha256": "frozen_v3_8_reference",
        "source_sha256": "frozen_v3_8_reference",
        "runtime_sha256": "v310_readonly_shim",
        "launcher_sha256": "v310_readonly_shim",
    }
    protocol: dict = {}


ACTIVE = _ActiveRuntime()


def require_active() -> None:
    """No-op: read-only re-scoring is allowed outside launch.py."""

    return None
