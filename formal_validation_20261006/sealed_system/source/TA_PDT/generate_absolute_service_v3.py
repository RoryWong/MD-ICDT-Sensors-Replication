"""Generate v2 bootstrap absolute consequences; this is NOT model-continuation D2."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from copy import deepcopy
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "maritime_sim_V6")
if SIM not in sys.path:
    sys.path.insert(0, SIM)

from behavior_policies import QoSGreedyPolicy
from handover_env import MaritimeHandoverEnv, NUM_ACTIONS
from reward_function import ServiceType
from consequence_schema import DEFAULT_HORIZONS, INTENT_DIM, OBS_DIM, SCHEMA_VERSION
from controlled_scenarios_v6 import (CONTROLLED_SCENARIOS, build_controlled_config,
                                     event_phase)


def _policy(intent) -> QoSGreedyPolicy:
    return QoSGreedyPolicy(ServiceType.SAFETY_MESSAGE,
                            intent_vector=intent, qos_source="observed")


def _summarize(rows: List[dict], horizons: Tuple[int, ...], gamma: float) -> np.ndarray:
    output = np.zeros((len(horizons), 10), dtype=np.float32)
    for hi, horizon in enumerate(horizons):
        subset = rows[:horizon]
        rewards = np.asarray([row["reward"] for row in subset], dtype=np.float64)
        qos = [row["qos"] for row in subset]
        breakdown = [row["breakdown"] for row in subset]
        if not len(rewards):
            continue
        output[hi] = (
            float(np.sum(rewards * np.power(gamma, np.arange(len(rewards))))),
            float(np.mean([bool(x.get("qos_satisfied", False)) for x in breakdown])),
            float(np.mean([bool(x.get("hard_violation", False)) for x in breakdown])),
            float(any(bool(x.get("hard_violation", False)) for x in breakdown)),
            float(np.mean([bool(x.get("physical_outage", False)) for x in breakdown])),
            float(np.percentile([x.get("throughput_mbps", 0.0) for x in qos], 5)),
            float(np.percentile([x.get("latency_ms", 0.0) for x in qos], 95)),
            float(np.percentile([x.get("packet_loss_rate", 1.0) for x in qos], 95)),
            float(any(row["info"].get("handover_completed", False) for row in subset)),
            float(sum(bool(row["info"].get("handover_completed", False)) for row in subset)),
        )
    return output


def _anchor_steps(metadata: dict, total: int, context_len: int, max_horizon: int,
                  count: int) -> List[int]:
    low, high = context_len - 1, total - max_horizon - 1
    start, end = int(metadata["event_start"]), int(metadata["event_end"])
    dense_low, dense_high = max(low, start - 35), min(high, end + 40)
    dense_count = max(4, count - 4)
    dense = np.linspace(dense_low, dense_high, dense_count, dtype=int).tolist()
    steady = [low, max(low, start - 55), min(high, end + 60), high]
    selected = sorted(set(int(np.clip(step, low, high)) for step in dense + steady))
    if len(selected) < count:
        for step in np.linspace(low, high, max(count * 3, 12), dtype=int):
            if int(step) not in selected:
                selected.append(int(step))
            if len(selected) >= count:
                break
        selected.sort()
    if len(selected) > count:
        selected = selected[:count]
    return selected


def _branch(anchor_env: MaritimeHandoverEnv, candidate: int,
            horizons: Tuple[int, ...], gamma: float) -> np.ndarray:
    branch = deepcopy(anchor_env)
    observation = branch._build_observation()
    continuation = _policy(branch.current_intent); continuation.reset()
    rows = []
    action = int(candidate)
    for offset in range(max(horizons)):
        observation, reward, terminated, truncated, info = branch.step(action)
        rows.append({"reward": float(reward), "qos": dict(info["realized_qos"]),
                     "breakdown": dict(info["reward_breakdown"]), "info": info})
        if terminated or truncated:
            break
        action = int(continuation.act(observation, branch)[0])
    return _summarize(rows, horizons, gamma)


def generate(output: str, split: str, n_episodes: int, base_seed: int,
             duration_s: float = 900.0, context_len: int = 60,
             anchors_per_episode: int = 24,
             horizons: Tuple[int, ...] = DEFAULT_HORIZONS,
             gamma: float = 0.99) -> dict:
    data: Dict[str, List] = {key: [] for key in (
        "states", "past_actions", "past_rewards", "attention_mask", "intents",
        "outcomes", "legal_masks", "service_types", "episode_ids", "env_seeds",
        "anchor_steps", "anchor_reasons", "scenario_names", "target_networks",
    )}
    scenario_counts, phase_counts = Counter(), Counter()
    for episode in range(int(n_episodes)):
        seed = int(base_seed) + episode
        scenario = CONTROLLED_SCENARIOS[episode % len(CONTROLLED_SCENARIOS)]
        config, metadata = build_controlled_config(seed, scenario, duration_s)
        service = list(ServiceType)[episode % len(ServiceType)]
        from reward_function import RewardCalculator
        config.service_type = service
        config.intent_vector = RewardCalculator.build_intent_vector(service).tolist()
        config.intent_schedule = None
        env = MaritimeHandoverEnv(config); observation, _ = env.reset()
        behavior = _policy(env.current_intent); behavior.reset()
        anchors = set(_anchor_steps(metadata, config.num_steps, context_len,
                                    max(horizons), anchors_per_episode))
        history_states, history_actions, history_rewards = [], [], []
        for step in range(config.num_steps):
            if step in anchors:
                decision_states = history_states + [env.get_flat_observation().copy()]
                previous_actions = [NUM_ACTIONS] + history_actions
                previous_rewards = [0.0] + history_rewards
                take = min(context_len, len(decision_states))
                states = np.zeros((context_len, OBS_DIM), np.float32)
                actions = np.full(context_len, NUM_ACTIONS, np.int64)
                rewards = np.zeros((context_len, 1), np.float32)
                mask = np.zeros(context_len, np.float32)
                states[-take:] = np.asarray(decision_states[-take:], np.float32)
                actions[-take:] = np.asarray(previous_actions[-take:], np.int64)
                rewards[-take:, 0] = np.asarray(previous_rewards[-take:], np.float32)
                mask[-take:] = 1.0
                outcomes = np.stack([_branch(env, candidate, horizons, gamma)
                                     for candidate in range(NUM_ACTIONS)])
                phase = event_phase(step, metadata)
                data["states"].append(states); data["past_actions"].append(actions)
                data["past_rewards"].append(rewards); data["attention_mask"].append(mask)
                data["intents"].append(env.current_intent.astype(np.float32))
                data["outcomes"].append(outcomes)
                data["legal_masks"].append(env.immediately_executable_mask().astype(np.float32))
                data["service_types"].append(service.value); data["episode_ids"].append(episode)
                data["env_seeds"].append(seed); data["anchor_steps"].append(step)
                data["anchor_reasons"].append(phase); data["scenario_names"].append(scenario)
                data["target_networks"].append(metadata["target_network"])
                phase_counts[phase] += 1
            history_states.append(env.get_flat_observation().copy())
            action = int(behavior.act(observation, env)[0])
            observation, reward, terminated, truncated, _ = env.step(action)
            history_actions.append(action); history_rewards.append(float(reward))
            if terminated or truncated:
                break
        scenario_counts[scenario] += 1
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    payload = {key: np.asarray(value) for key, value in data.items()}
    payload.update(schema_version=SCHEMA_VERSION, horizons=np.asarray(horizons),
                   traj_type=np.asarray("C"), continuation_policy=np.asarray("candidate_then_qos_greedy_bootstrap"))
    np.savez_compressed(output, **payload)
    with open(output, "rb") as data_handle:
        digest = hashlib.sha256(data_handle.read()).hexdigest()
    manifest = {"schema_version": SCHEMA_VERSION, "split": split,
                "n_episodes": int(n_episodes), "n_anchors": len(data["states"]),
                "base_seed": int(base_seed), "duration_s": float(duration_s),
                "context_len": int(context_len), "horizons": list(horizons),
                "scenario_counts": dict(scenario_counts), "phase_counts": dict(phase_counts),
                "traj_type": "C", "continuation_policy": "candidate_then_qos_greedy_bootstrap",
                "sha256": digest}
    with open(output + ".manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True); parser.add_argument("--split", required=True)
    parser.add_argument("--episodes", type=int, required=True); parser.add_argument("--base-seed", type=int, required=True)
    parser.add_argument("--duration", type=float, default=900.0); parser.add_argument("--anchors", type=int, default=24)
    parser.add_argument("--context-len", type=int, default=60,
                       help="history context length (history-length ablation: 1 = current frame only)")
    args = parser.parse_args()
    print(json.dumps(generate(args.output, args.split, args.episodes, args.base_seed,
                              args.duration, context_len=args.context_len,
                              anchors_per_episode=args.anchors), indent=2))


if __name__ == "__main__": main()
