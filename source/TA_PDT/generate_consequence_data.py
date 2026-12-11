"""Generate same-history, five-action consequence branches for ICAM."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter
from dataclasses import asdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "maritime_sim_V6")
if SIM not in sys.path:
    sys.path.insert(0, SIM)

from behavior_policies import HysteresisPolicy
from handover_env import HandoverEnvConfig, MaritimeHandoverEnv, NUM_ACTIONS
from reward_function import RewardCalculator, ServiceType
from consequence_schema import (
    ConsequenceManifest, DEFAULT_HORIZONS, INTENT_DIM, OBS_DIM, SCHEMA_VERSION,
)
from consequence_dataset import fallback_actions_from_states_intents

SERVICES = tuple(x.value for x in ServiceType)
SCENARIOS = ("compound_emergency_ood", "heavy_weather_partial_obs", "open_sea_variable", "coastal_nominal")

_SCENARIO_PATH = os.path.join(SIM, "maritime_scenarios.py")
_SCENARIO_SPEC = importlib.util.spec_from_file_location("consequence_scenario_registry", _SCENARIO_PATH)
if _SCENARIO_SPEC is None or _SCENARIO_SPEC.loader is None:
    raise ImportError(f"Cannot load scenario registry: {_SCENARIO_PATH}")
_SCENARIO_MODULE = importlib.util.module_from_spec(_SCENARIO_SPEC)
_SCENARIO_SPEC.loader.exec_module(_SCENARIO_MODULE)
scenario_overrides = _SCENARIO_MODULE.scenario_overrides


def _policy(service: str, intent: Sequence[float]) -> HysteresisPolicy:
    return HysteresisPolicy(ServiceType(service), hysteresis_threshold=0.1,
                            intent_vector=intent, qos_source="observed")


def _config(seed: int, service: str, scenario: str, duration_s: float) -> HandoverEnvConfig:
    kwargs = scenario_overrides(scenario)
    return HandoverEnvConfig(
        env_seed=seed, traj_seed=seed + 7919, service_type=ServiceType(service),
        intent_vector=RewardCalculator.build_intent_vector(ServiceType(service)).tolist(),
        step_s=2.0, episode_duration_s=duration_s, min_dwell_steps=5,
        lambda_handover=0.10, lambda_outage=0.15,
        split_rng_streams=True,
        **kwargs,
    )


def _roll_prefix(config: HandoverEnvConfig, actions: Sequence[int]):
    env = MaritimeHandoverEnv(config)
    obs, _ = env.reset()
    history_states, history_actions, history_rewards = [], [], []
    for action in actions:
        history_states.append(env.get_flat_observation())
        obs, reward, terminated, truncated, _ = env.step(int(action))
        history_actions.append(int(action))
        history_rewards.append(float(reward))
        if terminated or truncated:
            break
    return env, obs, history_states, history_actions, history_rewards


def _summarize(rows: List[dict], horizons: Tuple[int, ...], gamma: float) -> np.ndarray:
    output = np.zeros((len(horizons), 10), dtype=np.float32)
    for hi, horizon in enumerate(horizons):
        subset = rows[:horizon]
        if not subset:
            continue
        rewards = np.asarray([x["reward"] for x in subset], dtype=np.float64)
        qos = [x["qos"] for x in subset]
        breakdown = [x["breakdown"] for x in subset]
        output[hi] = (
            float(np.sum(rewards * np.power(gamma, np.arange(len(rewards))))),
            float(np.mean([bool(x.get("qos_satisfied", False)) for x in breakdown])),
            float(np.mean([bool(x.get("hard_violation", False)) for x in breakdown])),
            float(any(bool(x.get("hard_violation", False)) for x in breakdown)),
            float(np.mean([float(x.get("outage_cost", 0.0)) > 0 for x in breakdown])),
            float(np.percentile([x.get("throughput_mbps", 0.0) for x in qos], 5)),
            float(np.percentile([x.get("latency_ms", 0.0) for x in qos], 95)),
            float(np.percentile([x.get("packet_loss_rate", 1.0) for x in qos], 95)),
            float(any(x["info"].get("handover_completed", False) for x in subset)),
            float(sum(bool(x["info"].get("handover_completed", False)) for x in subset)),
        )
    return output


def _select_anchors(config: HandoverEnvConfig, service: str, count: int,
                    context_len: int, horizons: Tuple[int, ...],
                    critical_fraction: float = 0.25) -> Dict[int, str]:
    """Select anchors from deployable past/present signals only."""
    env=MaritimeHandoverEnv(config); obs,_=env.reset(); behavior=_policy(service,env.current_intent);behavior.reset()
    scores=[]
    previous_reward=0.0
    for step in range(config.num_steps):
        state=env.get_flat_observation()
        mask=state[40:45]; ages=state[35:40]
        score=max(0.0,-previous_reward)*3.0 + float((mask<0.5).sum()) + 0.02*float(np.clip(ages,0,50).mean())
        score += 1.0 if env.is_in_handover else 0.0
        scores.append((score,step))
        action=int(behavior.act(obs,env)[0]);obs,reward,terminated,truncated,_=env.step(action);previous_reward=float(reward)
        if terminated or truncated: break
    low=min(context_len,max(1,config.num_steps//20));high=max(low+1,len(scores)-max(horizons)-1)
    critical_quota=min(count-1,max(0,int(round(count*critical_fraction))))
    uniform_quota=max(1,count-critical_quota)
    uniform=np.linspace(low,high,uniform_quota,dtype=int).tolist()
    candidates=[x for x in scores if low<=x[1]<=high and all(abs(x[1]-u)>=5 for u in uniform)]
    critical=[]
    for _,step in sorted(candidates,reverse=True):
        if all(abs(step-other)>=5 for other in uniform+critical): critical.append(step)
        if len(critical)>=critical_quota: break
    selected={int(step):"uniform_time" for step in uniform}
    selected.update({int(step):"visible_critical" for step in critical})
    return dict(sorted(selected.items()))


def generate_split(output: str, split: str, n_episodes: int, base_seed: int,
                   duration_s: float = 240.0, context_len: int = 40,
                   anchors_per_episode: int = 8,
                   horizons: Tuple[int, ...] = DEFAULT_HORIZONS,
                   gamma: float = 0.99, scenario_override: str = "",
                   service_override: str = "", critical_fraction: float = 0.25) -> dict:
    states, past_actions, past_rewards, masks, intents = [], [], [], [], []
    outcomes, legal_masks, fallback_actions, episode_ids, anchor_steps, anchor_reasons = [], [], [], [], [], []
    scenario_counts, service_counts, anchor_reason_counts = Counter(), Counter(), Counter()
    for episode in range(n_episodes):
        seed = base_seed + episode
        # Deterministic 40/30/20/10 scenario cycle and 40% safety service.
        scenario_slots = (SCENARIOS[0],) * 4 + (SCENARIOS[1],) * 3 + (SCENARIOS[2],) * 2 + (SCENARIOS[3],)
        scenario = scenario_override or scenario_slots[episode % len(scenario_slots)]
        service_slots = ("safety_message", "safety_message") + SERVICES
        service = service_override or service_slots[episode % len(service_slots)]
        config = _config(seed, service, scenario, duration_s)
        env = MaritimeHandoverEnv(config)
        obs, _ = env.reset()
        behavior = _policy(service, env.current_intent)
        behavior.reset()
        prefix, full_states, full_rewards = [], [], []
        n_steps = config.num_steps
        anchors = _select_anchors(config, service, anchors_per_episode, context_len, horizons,
                                  critical_fraction=critical_fraction)
        anchor_set = set(anchors)
        for step in range(n_steps):
            if step in anchor_set:
                reference_fingerprint = env.replay_fingerprint()
                hist_states = np.zeros((context_len, OBS_DIM), dtype=np.float32)
                hist_actions = np.full(context_len, NUM_ACTIONS, dtype=np.int64)
                hist_rewards = np.zeros((context_len, 1), dtype=np.float32)
                hist_mask = np.zeros(context_len, dtype=np.float32)
                # The last token must be the state at which the candidate is
                # queried.  Actions/rewards on every token describe the most
                # recently realized transition, never the future candidate.
                decision_states = full_states + [env.get_flat_observation()]
                previous_actions = [NUM_ACTIONS] + prefix
                previous_rewards = [0.0] + full_rewards
                take = min(context_len, len(decision_states))
                if take:
                    hist_states[-take:] = np.asarray(decision_states[-take:], dtype=np.float32)
                    hist_actions[-take:] = np.asarray(previous_actions[-take:], dtype=np.int64)
                    hist_rewards[-take:, 0] = np.asarray(previous_rewards[-take:], dtype=np.float32)
                    hist_mask[-take:] = 1.0
                branch_outcomes = np.zeros((NUM_ACTIONS, len(horizons), 10), dtype=np.float32)
                branch_legal = env.immediately_executable_mask().astype(np.float32)
                for candidate in range(NUM_ACTIONS):
                    branch, branch_obs, _, _, _ = _roll_prefix(config, prefix)
                    if branch.replay_fingerprint() != reference_fingerprint:
                        raise RuntimeError(f"Replay mismatch episode={episode} step={step}")
                    continuation = _policy(service, branch.current_intent)
                    continuation.reset()
                    rows = []
                    action = candidate
                    for offset in range(max(horizons)):
                        branch_obs, reward, terminated, truncated, info = branch.step(action)
                        rows.append({"reward": reward, "qos": dict(info["realized_qos"]),
                                     "breakdown": dict(info["reward_breakdown"]), "info": info})
                        if terminated or truncated:
                            break
                        action = int(continuation.act(branch_obs, branch)[0])
                    branch_outcomes[candidate] = _summarize(rows, horizons, gamma)
                states.append(hist_states); past_actions.append(hist_actions)
                past_rewards.append(hist_rewards); masks.append(hist_mask)
                intents.append(env.current_intent.astype(np.float32))
                outcomes.append(branch_outcomes); legal_masks.append(branch_legal)
                fallback_actions.append(int(fallback_actions_from_states_intents(
                    hist_states[-1],env.current_intent)))
                episode_ids.append(episode); anchor_steps.append(step)
                anchor_reasons.append(anchors[step]); anchor_reason_counts[anchors[step]] += 1
            full_states.append(env.get_flat_observation())
            action = int(behavior.act(obs, env)[0])
            obs, reward, terminated, truncated, _ = env.step(action)
            prefix.append(action); full_rewards.append(float(reward))
            if terminated or truncated:
                break
        scenario_counts[scenario] += 1; service_counts[service] += 1
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    np.savez_compressed(output, schema_version=SCHEMA_VERSION,
        states=np.asarray(states), past_actions=np.asarray(past_actions),
        past_rewards=np.asarray(past_rewards), attention_mask=np.asarray(masks),
        intents=np.asarray(intents), outcomes=np.asarray(outcomes),
        legal_masks=np.asarray(legal_masks), fallback_actions=np.asarray(fallback_actions,dtype=np.int64),
        episode_ids=np.asarray(episode_ids),
        env_seeds=np.asarray([base_seed + int(i) for i in episode_ids]),
        anchor_steps=np.asarray(anchor_steps), anchor_reasons=np.asarray(anchor_reasons),
        horizons=np.asarray(horizons))
    with open(output, "rb") as data_handle:
        digest = hashlib.sha256(data_handle.read()).hexdigest()
    manifest = ConsequenceManifest(SCHEMA_VERSION, split, context_len, tuple(horizons),
        gamma, n_episodes, len(states), base_seed, "Hysteresis(threshold=0.1)",
        dict(scenario_counts), dict(service_counts), digest, dict(anchor_reason_counts))
    with open(output + ".manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest.to_dict(), handle, ensure_ascii=False, indent=2)
    return manifest.to_dict()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True); parser.add_argument("--split", required=True)
    parser.add_argument("--episodes", type=int, default=8); parser.add_argument("--base-seed", type=int, default=810000)
    parser.add_argument("--duration", type=float, default=240.0); parser.add_argument("--anchors", type=int, default=8)
    parser.add_argument("--scenario", default=""); parser.add_argument("--service", default="")
    parser.add_argument("--critical-fraction",type=float,default=0.25)
    args = parser.parse_args()
    print(json.dumps(generate_split(args.output, args.split, args.episodes, args.base_seed,
                                    args.duration, anchors_per_episode=args.anchors,
                                    scenario_override=args.scenario,
                                    service_override=args.service,
                                    critical_fraction=args.critical_fraction), indent=2))

if __name__ == "__main__":
    main()
