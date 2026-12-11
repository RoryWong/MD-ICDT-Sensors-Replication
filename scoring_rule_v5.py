#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§5 评分规则 (service_budget_continuity_v4) — 纯函数离线重算。

把 SCORING_RULE_PROPOSAL §5 的口径实现为一个独立、无依赖的纯函数模块：
在冻结 v3_8 环境产出的 reward_breakdown 之上，只替换两处：

  1. service_pass 质量饱和：quality 固定为 1.0 → pass 基 = 0.75
     （v3_8 为 0.25 + 0.50·quality，会奖励"远超需求"的过度供给）
  2. cost_term 线性强化：w_cost·(1 − cost/budget)，clip 到 [−w_cost, +w_cost]
     （v3_8 为 0.25·w_cost·(1−min(cost/budget,1)) − 0.05·w_cost·max(cost−budget,0)）

unavailable / hard / soft 三层**不变**。这是**评测口径**，绝不可回灌训练奖励。

与 v3_9 source/maritime_sim_V6/reward_function.py 的
service_budget_continuity_v4 实现（行 319-322）逐行一致：
    cost_term = w_cost·(1 − cost/budget)        (仅 pass 层)
    cost_term = clip(cost_term, −w_cost, +w_cost)
    total     = 0.75 + cost_term                (仅 pass 层)

说明：SCORING_RULE_PROPOSAL.md §3 表格里 sensor LTE=0.083 是文档笔误
（漏了 clip）；v3_9 代码才是权威实现（LTE 经 clip 后 = 0.35）。
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def cost_term_v5(w_cost: float, cost: float, budget: float) -> float:
    """§5 成本项：w_cost·(1 − cost/budget)，clip 到 [−w_cost, +w_cost]。"""
    budget = max(float(budget), 1e-9)
    raw = float(w_cost) * (1.0 - float(cost) / budget)
    return float(np.clip(raw, -float(w_cost), float(w_cost)))


def score_v5_from_breakdown(breakdown: Dict[str, Any], w_cost: float) -> float:
    """在 v3_8 的 reward_breakdown 之上重算 §5 的**计算器层** total。

    注意：返回的是 RewardCalculator 层的 total（未减切换/连续失服成本），
    与 v3_8 breakdown 里的 ``qos_reward`` 同层级，便于逐项对照。
    """
    if breakdown.get("availability_violation", False):
        return -1.0
    quality = float(breakdown.get("qos_utility", 0.0))
    if breakdown.get("hard_violation", False):
        return -0.75 + 0.20 * quality
    if breakdown.get("qos_satisfied", False):
        cost = float(breakdown.get("relative_network_cost", 0.0))
        budget = float(breakdown.get("budget_rate", 1.0))
        return 0.75 + cost_term_v5(w_cost, cost, budget)
    return -0.50 + 0.40 * quality


def step_reward_v5(breakdown: Dict[str, Any], w_cost: float) -> float:
    """§5 的**环境层**单步奖励：clip(qos_reward_v5 − handover_cost − continuity_cost, −1, 1)。

    与 handover_env._compute_reward 完全同构。切换成本 handover_cost 与连续失服
    成本 continuity_cost 只依赖切换事件与 qos_satisfied 序列，二者在 §5 中均不变，
    因此直接复用 v3_8 breakdown 里已经算好的值（outage_cost 在 v3_8 恒为 0）。
    """
    qos_reward = score_v5_from_breakdown(breakdown, w_cost)
    handover = float(breakdown.get("handover_cost", 0.0))
    continuity = float(breakdown.get("continuity_cost", 0.0))
    return float(np.clip(qos_reward - handover - continuity, -1.0, 1.0))


def _mk_breakdown(
    available: bool = True,
    hard: bool = False,
    passed: bool = True,
    quality: float = 0.8,
    cost: float = 0.10,
    budget: float = 0.15,
    handover_cost: float = 0.0,
    continuity_cost: float = 0.0,
) -> Dict[str, Any]:
    return {
        "availability_violation": not available,
        "hard_violation": hard,
        "qos_satisfied": passed,
        "qos_utility": quality,
        "relative_network_cost": cost,
        "budget_rate": budget,
        "handover_cost": handover_cost,
        "continuity_cost": continuity_cost,
    }


def _self_test() -> None:
    """逐项核对 §5 与 SCORING_RULE_PROPOSAL §3 / v3_9 实现。"""
    tol = 1e-9

    # sensor_data: budget=0.15, w_cost=0.40
    #   VHF  cost=0.05 → cost_term=clip(0.40*(1-0.05/0.15))=0.266666… → 0.75+0.266666=1.016666
    #   LTE  cost=0.40 → cost_term=clip(0.40*(1-0.40/0.15))=clip(-0.66666)=-0.40 → 0.35
    vhf = score_v5_from_breakdown(_mk_breakdown(cost=0.05, budget=0.15, quality=0.64), 0.40)
    lte = score_v5_from_breakdown(_mk_breakdown(cost=0.40, budget=0.15, quality=1.00), 0.40)
    np.testing.assert_allclose(vhf, 0.75 + 0.40 * (1 - 0.05 / 0.15), rtol=tol)
    np.testing.assert_allclose(lte, 0.75 - 0.40, rtol=tol)  # clip 到 −w_cost

    # video_streaming: budget=0.55, w_cost=0.15
    #   LTE     cost=0.40 → 0.75+0.15*(1-0.40/0.55)=0.790909
    #   SAT_LEO cost=0.75 → 0.75+0.15*(1-0.75/0.55)=0.695454
    video_lte = score_v5_from_breakdown(_mk_breakdown(cost=0.40, budget=0.55), 0.15)
    video_leo = score_v5_from_breakdown(_mk_breakdown(cost=0.75, budget=0.55), 0.15)
    np.testing.assert_allclose(video_lte, 0.75 + 0.15 * (1 - 0.40 / 0.55), rtol=tol)
    np.testing.assert_allclose(video_leo, 0.75 + 0.15 * (1 - 0.75 / 0.55), rtol=tol)

    # 三层不变
    np.testing.assert_allclose(
        score_v5_from_breakdown(_mk_breakdown(available=False), 0.40), -1.0, rtol=tol
    )
    np.testing.assert_allclose(
        score_v5_from_breakdown(_mk_breakdown(hard=True, passed=False, quality=0.5), 0.40),
        -0.75 + 0.20 * 0.5, rtol=tol,
    )
    np.testing.assert_allclose(
        score_v5_from_breakdown(_mk_breakdown(hard=False, passed=False, quality=0.7), 0.40),
        -0.50 + 0.40 * 0.7, rtol=tol,
    )

    # 环境层 clip：VHF pass 1.016666 减 handover 0.1 减 continuity 0 → clip(0.916666)=0.916666
    step = step_reward_v5(
        _mk_breakdown(cost=0.05, budget=0.15, quality=0.64, handover_cost=0.1), 0.40
    )
    np.testing.assert_allclose(step, float(np.clip(0.75 + 0.40 * (1 - 0.05 / 0.15) - 0.1, -1.0, 1.0)), rtol=tol)

    # 成本项封顶：极端超支不可跌破 −w_cost（cost_term 本身），也不可让 pass 层跌破 −w_cost
    huge = cost_term_v5(0.40, cost=10.0, budget=0.15)
    np.testing.assert_allclose(huge, -0.40, rtol=tol)
    # pass 层最坏 total = 0.75 + (−0.40) = 0.35，仍远高于 soft/hard 惩罚 → 结构上"省钱"无法选坏链路
    worst_pass = score_v5_from_breakdown(_mk_breakdown(cost=10.0, budget=0.15), 0.40)
    np.testing.assert_allclose(worst_pass, 0.35, rtol=tol)

    print("[PASS] scoring_rule_v5 self-test: §5 与 v3_9 实现 / 提案数值一致")


if __name__ == "__main__":
    _self_test()
