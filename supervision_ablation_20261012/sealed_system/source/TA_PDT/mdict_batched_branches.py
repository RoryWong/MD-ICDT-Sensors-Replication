"""Batch five direct actor continuations without changing branch environments.

Only for the frozen actor-only, fallback-disabled D2 generator. Physics remains
separate per branch; the shared model evaluates five independent histories.
"""
from copy import deepcopy
import numpy as np
import torch
from generate_mdict_d2 import _clone_continuation, _summarize
from handover_env import NUM_ACTIONS


@torch.no_grad()
def direct_actions(policies, observations, environments):
    inputs = []
    masks = []
    for policy, observation, env in zip(policies, observations, environments):
        if len(policy.models) != 1 or any((policy.value_weight, policy.hard_weight, policy.outage_weight)):
            raise ValueError("Batched D2 requires a single actor-only model")
        policy.states.append(env.get_flat_observation().copy())
        inputs.append(policy._inputs(env))
        masks.append(policy._legal_mask(observation, env))
        policy.action_count += 1
        policy.proposal_count += 1
        policy.model_execution_count += 1
    tensors = [torch.cat([row[i] for row in inputs], dim=0) for i in range(len(inputs[0]))]
    predictions = policies[0].models[0](*tensors)
    if any(not bool(torch.isfinite(value).all()) for value in predictions.values()):
        raise RuntimeError("Nonfinite batch continuation prediction")
    legal = torch.as_tensor(np.stack(masks), device=tensors[0].device, dtype=torch.bool)
    if not bool(legal.any(dim=1).all()):
        raise RuntimeError("No legal direct continuation action")
    return predictions["actor_logits"].masked_fill(~legal, -torch.inf).argmax(dim=1).cpu().tolist()


def all_branches(anchor_env, policy, horizons, gamma):
    environments = [deepcopy(anchor_env) for _ in range(NUM_ACTIONS)]
    policies = [_clone_continuation(policy) for _ in range(NUM_ACTIONS)]
    observations = [env._build_observation() for env in environments]
    rows = [[] for _ in environments]
    actions = list(range(NUM_ACTIONS))
    active = list(range(NUM_ACTIONS))
    for offset in range(max(horizons)):
        remaining = []
        for i in active:
            env, continuation = environments[i], policies[i]
            observations[i], reward, terminated, truncated, info = env.step(actions[i])
            rows[i].append({"reward": float(reward), "qos": dict(info["realized_qos"]),
                "breakdown": dict(info["reward_breakdown"]), "info": info})
            if offset == 0:
                continuation.states.append(anchor_env.get_flat_observation().copy())
                continuation.actions.append(actions[i])
                continuation.rewards.append(float(reward))
                continuation.desired_return -= float(reward)
            else:
                continuation.observe(float(reward), info)
            if not (terminated or truncated):
                remaining.append(i)
        active = remaining
        if not active or offset == max(horizons)-1:
            break
        proposed = direct_actions([policies[i] for i in active], [observations[i] for i in active],
                                  [environments[i] for i in active])
        for i, action in zip(active, proposed):
            actions[i] = action
    return np.stack([_summarize(row, horizons, gamma) for row in rows])


def install():
    import generate_mdict_d2 as generator
    cached = {}
    def branch(anchor_env, policy, candidate, horizons, gamma):
        if candidate == 0:
            cached["outcomes"] = all_branches(anchor_env, policy, horizons, gamma)
        result = cached["outcomes"][candidate].copy()
        if candidate == NUM_ACTIONS-1:
            cached.clear()
        return result
    generator._branch = branch
