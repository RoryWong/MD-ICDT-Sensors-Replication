"""Manifest-driven exact-quota data split (service_v3_1).

The frozen v3 `prepare` generator uses a weighted scenario mix plus continuous
intent and cannot honour a fixed business x scenario x replica quota.  This
module generates one closed-loop behaviour episode per frozen env family from
SPLIT_MANIFEST.json: fixed business (fixed 11D intent, no mid-episode shift),
fixed scenario, and the exact env_seed/traj_seed from the manifest.

It reuses the canonical CSV schema and record serialization from
`generate_v2_data.V2DataGenerator` so the archive is byte-compatible with the v3
prepare contract; only the episode selection policy (exact quota + fixed
business schedule) differs.  This is the data-quota capability Stage 2 scale
training depends on; it does not modify the frozen v3 generator.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from copy import deepcopy

import numpy as np

from behavior_policies import create_policy_mix
from generate_v2_data import (
    OBS_DIM, SCHEMA_VERSION, StepRecord, V2DataGenerator,
    scenario_overrides, service_to_intent, service_to_task_id,
)
from handover_env import (
    DEFAULT_HANDOVER_DELAY_STEPS, HandoverEnvConfig, MaritimeHandoverEnv,
    NETWORK_LABELS, NO_LINK,
)
from reward_function import INTENT_DIM, INTENT_FIELDS, INTENT_SCALES, ServiceType

# Behavior supervision for the shared training data must be free of
# oracle/hysteresis/topsis — those are the reference methods under evaluation,
# and the closed-loop data contract rejects any row they produced.  Matches the
# clean mix used by service_v3 run_rg_experiments.prepare().
BEHAVIOR_MIX = {"qos_greedy": 0.5, "random": 0.25, "snr_greedy": 0.25}

# Environment settings identical to service_v3 run_rg_experiments.base_config():
# fixed handover intent coefficient and 2x handover delay, so the manifest-driven
# episodes replay byte-for-byte under the same env/reward dynamics the four-method
# comparison uses (scaled_delays(2) == V2DataGenerator handover_delay_multiplier=2).
LAMBDA_HANDOVER = 0.10
HANDOVER_DELAY_STEPS = {
    source: {
        target: (0 if source == target else max(0, int(value * 2)))
        for target, value in row.items()
    }
    for source, row in DEFAULT_HANDOVER_DELAY_STEPS.items()
}


def _config_for(env_spec: dict, duration_s: float) -> HandoverEnvConfig:
    service = ServiceType(str(env_spec["business"]))
    intent = service_to_intent(service, LAMBDA_HANDOVER)
    # v3.3 dynamic business: pre-frozen schedule from the manifest (business_sequence)
    # drives the env intent_schedule; the deployable behavior mix refreshes its
    # intent per step (_refresh_intent), so it tracks within-episode shifts.
    intent_schedule = None
    if env_spec.get("business_schedule") == "dynamic":
        sequence = env_spec.get("business_sequence") or []
        intent_schedule = [
            (int(seq["start_step"]), service_to_intent(ServiceType(str(seq["business"])), LAMBDA_HANDOVER))
            for seq in sequence
        ]
    config = HandoverEnvConfig(
        step_s=2.0, episode_duration_s=float(duration_s),
        service_type=service, traj_type="C",
        env_seed=int(env_spec["env_seed"]), traj_seed=int(env_spec["traj_seed"]),
        min_dwell_steps=5, lambda_handover=LAMBDA_HANDOVER, lambda_outage=0.0,
        observation_noise=True, measurement_delay_steps=1, handover_outage=True,
        handover_delay_steps=deepcopy(HANDOVER_DELAY_STEPS),
        intent_vector=intent, intent_schedule=intent_schedule,
        split_rng_streams=True, indexed_rng_streams=True,
    )
    for key, value in scenario_overrides(env_spec["scenario"]).items():
        setattr(config, key, value)
    config.__post_init__()
    return config


def _generate_env_episode(env_spec: dict, duration_s: float, mix_weights=BEHAVIOR_MIX):
    service = ServiceType(str(env_spec["business"]))
    config = _config_for(env_spec, duration_s)
    env = MaritimeHandoverEnv(config)
    mixer = create_policy_mix(
        service, mix_weights=mix_weights, seed=config.env_seed,
        intent_vector=config.intent_vector, qos_source="observed",
    )
    mixer.reset()
    obs, reset_info = env.reset()
    del reset_info
    episode = []
    while True:
        pre_state = env.get_flat_observation().copy()
        if pre_state.shape != (OBS_DIM,):
            raise RuntimeError(f"Observation schema drift: {pre_state.shape}")
        pre_true = {n: dict(env.true_qos.get(n, {})) for n in NETWORK_LABELS}
        pre_observed = {n: dict(env.observed_qos.get(n, {})) for n in NETWORK_LABELS}
        pre_intent = env.current_intent.astype(float).tolist()
        pre_age = dict(env._measurement_age_steps)
        pre_mask = dict(env._measurement_valid)
        current_before = env.current_network or ""
        dwell_before = env.dwell_steps
        handover_before = env.is_in_handover
        remaining_before = int(env._handover_remaining_steps)
        previous_request = env.previous_requested_action
        action, action_prob, policy_info = mixer.act(obs, env)
        next_obs, reward, terminated, truncated, info = env.step(int(action))
        next_state = env.get_flat_observation().copy()
        breakdown = dict(info.get("reward_breakdown", {}))
        record = StepRecord(
            episode_id=int(env_spec.get("episode_id", 0)),
            step=len(episode), time_s=float(len(episode) * config.step_s),
            env_seed=int(env_spec["env_seed"]), traj_seed=int(env_spec["traj_seed"]),
            traj_type="C", scenario=env_spec["scenario"],
            state_vector=pre_state.astype(float).tolist(),
            next_state_vector=next_state.astype(float).tolist(),
            true_qos=pre_true, observed_qos=pre_observed,
            measurement_age={n: int(pre_age.get(n, 999)) for n in NETWORK_LABELS},
            measurement_mask={n: bool(pre_mask.get(n, False)) for n in NETWORK_LABELS},
            current_network_before=current_before,
            current_network_after=env.current_network or "",
            dwell_steps_before=int(dwell_before), dwell_steps_after=int(env.dwell_steps),
            in_handover_before=bool(handover_before), in_handover_after=bool(env.is_in_handover),
            handover_remaining_before=remaining_before,
            handover_remaining_after=int(env._handover_remaining_steps),
            behavior_action=int(action), requested_action=int(action),
            executed_action=int(info.get("executed_action", NO_LINK)),
            previous_requested_action=int(previous_request),
            behavior_policy=str(policy_info.get("mixer_policy", "unknown")),
            behavior_action_prob=float(action_prob),
            switch_requested=bool(info.get("switch_requested", False)),
            switch_blocked=bool(info.get("switch_blocked", False)),
            switch_event=bool(info.get("switch_event", False)),
            rejection_reason=str(info.get("rejection_reason", "")),
            handover_triggered=bool(info.get("handover_triggered", False)),
            handover_completed=bool(info.get("handover_completed", False)),
            handover_failed=bool(info.get("handover_failed", False)),
            handover_delay_steps=int(info.get("handover_delay_steps", 0)),
            realized_qos=dict(info.get("realized_qos", {})),
            reward_total=float(reward),
            reward_qos=float(breakdown.get("qos_reward", 0.0)),
            reward_handover=float(breakdown.get("handover_cost", 0.0)),
            reward_outage=float(breakdown.get("outage_cost", 0.0)),
            reward_network_cost=float(breakdown.get("cost_component", 0.0)),
            hard_violation=bool(breakdown.get("hard_violation", False)),
            qos_satisfied=bool(breakdown.get("qos_satisfied", False)),
            service_type=service.value, task_id=service_to_task_id(service),
            intent=list(pre_intent),
            oracle_action=0, oracle_reward=0.0,
            terminated=bool(terminated), truncated=bool(truncated),
        )
        episode.append(record)
        obs = next_obs
        if terminated or truncated:
            break
    return episode


def _write_split(split_dir: str, episodes, entries, base_seed: int):
    # Canonical CSV: single episode file per env family plus a merged archive,
    # serialized exactly like V2DataGenerator so the schema stays byte-compatible.
    for entry in entries:
        V2DataGenerator._save_csv(
            [episodes[entry["_index"]]], os.path.join(split_dir, entry["file"]),
        )
        entry["sha256"] = _sha256(os.path.join(split_dir, entry["file"]))
    merged_path = os.path.join(split_dir, "merged_data.csv")
    V2DataGenerator._save_csv(episodes, merged_path)
    manifest = {
        "schema_version": SCHEMA_VERSION, "state_dim": OBS_DIM, "intent_dim": INTENT_DIM,
        "intent_fields": list(INTENT_FIELDS), "intent_scales": dict(INTENT_SCALES),
        "n_episodes": len(episodes), "base_env": int(base_seed),
        "manifest_driven": True,
        "business_schedule": "mixed" if any(e.get("business_schedule") == "dynamic" for e in entries) else "fixed",
        "behavior_mix_weights": dict(BEHAVIOR_MIX),
        "merged_file": "merged_data.csv", "merged_sha256": _sha256(merged_path),
        "episodes": [
            {k: v for k, v in entry.items() if k != "_index"} for entry in entries
        ],
        "quota": {k: v for k, v in Counter(e["business"] for e in entries).items()},
    }
    with open(os.path.join(split_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return manifest


def _sha256(path: str) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate_from_manifest(manifest_path: str, output_root: str, duration_s: float = 900.0):
    manifest = json.load(open(manifest_path, encoding="utf-8"))
    report = {}
    for split in ("train", "val", "dev"):
        block = manifest[split]
        split_dir = os.path.join(output_root, "data", split)
        os.makedirs(split_dir, exist_ok=True)
        episodes, entries = [], []
        for index, env_spec in enumerate(block["envs"]):
            env_spec = dict(env_spec)
            env_spec["episode_id"] = index
            ep = _generate_env_episode(env_spec, duration_s)
            episodes.append(ep)
            entries.append({
                "episode_id": index, "stable_id": env_spec["stable_id"],
                "business": env_spec["business"], "scenario": env_spec["scenario"],
                "business_schedule": env_spec["business_schedule"],
                "business_sequence": env_spec.get("business_sequence"),
                "replica": env_spec["replica"], "env_seed": env_spec["env_seed"],
                "traj_seed": env_spec["traj_seed"], "n_steps": len(ep),
                "total_reward": float(sum(x.reward_total for x in ep)),
                "intent": ep[0].intent if ep else [],
                "file": f"episode_{env_spec['stable_id']}.csv",
                "_index": index,
            })
        _write_split(split_dir, episodes, entries, block["base_env"])
        report[split] = {
            "n_envs": len(episodes),
            "business_coverage": {k: v for k, v in Counter(e["business"] for e in entries).items()},
            "scenario_coverage": {k: v for k, v in Counter(e["scenario"] for e in entries).items()},
            "transitions": sum(len(ep) for ep in episodes),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--duration", type=float, default=900.0)
    args = parser.parse_args()
    report = generate_from_manifest(args.manifest, args.output, args.duration)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
