"""Generate train-only D2 branches under direct MD-ICDT continuation (v3.1 repair).

D2 repair contract (service_v3_1):
  - global initial RTG (policy already uses __global__ validation target), with
    each anchor storing its ACTUAL recursively-decayed desired_return, its
    normalized value, return_scale, accumulated reward, timestep, full intent
    and the source checkpoint sha256.
  - branch rollout recurses on actually-realized branch reward; the future
    rollout return is stored as SUPERVISION (outcomes), never fed back as the
    policy RTG input.
  - fixed teacher per round: the checkpoint is loaded once and never updated
    mid-generation; the fallback is disabled so no behavior label is injected.
  - full/no_intent enforced through the model (visible_tensor) and fallback
    (rule_intent) automatically via the active information condition.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from copy import copy, deepcopy
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "maritime_sim_V6")
if SIM not in sys.path:
    sys.path.insert(0, SIM)

from handover_env import MaritimeHandoverEnv, NUM_ACTIONS, NETWORK_LABELS
from reward_function import RewardCalculator, ServiceType

from consequence_schema import DEFAULT_HORIZONS, OBS_DIM, SCHEMA_VERSION
from controlled_scenarios_v6 import CONTROLLED_SCENARIOS, build_controlled_config, event_phase
from generate_consequence_data_v6 import _anchor_steps, _summarize
from policy_mdict import RGMDICTPolicy
from prepare_manifest_split import _config_for

ALL_SERVICES = tuple(service.value for service in ServiceType)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _anchor_sha256(anchors: list[int]) -> str:
    """Stable identity for a pre-declared anchor list (paired-ablation audit)."""
    return hashlib.sha256(
        json.dumps([int(a) for a in sorted(anchors)]).encode("utf-8")
    ).hexdigest()


def _anchor_plan(
    context_len: int, total: int, max_horizon: int, count: int,
    reference_context_len: int | None = None,
    reference_max_horizon: int | None = None,
) -> dict:
    """Pre-declared, future-free common anchor plan for paired ablations.

    Anchor *positions* are chosen from the REFERENCE configuration (the most
    restrictive context_len / max_horizon across the comparison arms) so the
    history-length and multi-vs-single-horizon ablations share the SAME anchor
    times.  A shorter-history or shorter-tail arm truncates each anchor's
    prefix/tail; it never re-selects anchors, so a "better-looking" arm cannot
    quietly shift where it samples.  No future outage/reward/who-wins
    information selects them.

    The anchor list plus its sha256 are recorded per episode and never chosen
    by outcome.  If the episode is too short to host any anchor under the
    reference prefix+tail, this reports zero available anchors instead of
    fabricating a one-point interval (no `high = low + 1`).
    """
    ref_ctx = int(reference_context_len if reference_context_len is not None else context_len)
    ref_hor = int(reference_max_horizon if reference_max_horizon is not None else max_horizon)
    if ref_ctx < 1 or ref_hor < 1:
        raise ValueError("anchor reference context_len and max_horizon must be >= 1")
    low = ref_ctx - 1
    high = total - ref_hor - 1
    if high < low:
        return {
            "anchors": [], "history_masked": True, "tail_masked": True,
            "zero_available": True, "sha256": _anchor_sha256([]),
        }
    anchors = sorted({int(np.clip(s, low, high)) for s in np.linspace(low, high, count, dtype=int)})
    return {
        "anchors": anchors,
        "history_masked": bool(context_len > ref_ctx),
        "tail_masked": bool(max_horizon > ref_hor),
        "zero_available": False,
        "sha256": _anchor_sha256(anchors),
    }


def _parse_horizons(raw: str) -> tuple[int, ...]:
    """Validate and normalize a comma-separated horizon list.

    Horizons must be non-empty, positive integers, strictly ascending (which
    implies deduplicated).  The consequence head (n_horizons) and the
    preference aggregation weights both assume this canonical ordering, so an
    unsorted or duplicated list is rejected rather than silently re-indexed.
    """
    parts = [part.strip() for part in raw.split(",")]
    if not any(parts):
        raise ValueError("horizons must be a non-empty comma-separated list of positive integers")
    out: list[int] = []
    for part in parts:
        if not part:
            raise ValueError("horizons contains an empty entry")
        try:
            value = int(part)
        except ValueError:
            raise ValueError(f"horizons entry {part!r} is not an integer")
        if value <= 0:
            raise ValueError(f"horizons entries must be positive; got {value}")
        out.append(value)
    if tuple(sorted(out)) != tuple(out):
        raise ValueError("horizons must be sorted ascending (units are rollout steps)")
    if len(set(out)) != len(out):
        raise ValueError("horizons must not contain duplicates")
    return tuple(out)


class _Spec:
    def __init__(self, service_type: str, intent):
        self.service_type = service_type
        self.intent = intent


def _direct_policy(checkpoint: str, device: str) -> RGMDICTPolicy:
    policy = RGMDICTPolicy(
        [checkpoint], device=device,
        catastrophic_risk_threshold=1.1, emergency_risk_threshold=1.1,
        ood_z_threshold=float("inf"),
    )
    # Invalid model outputs must fail generation, never silently become labels
    # supplied by a deployment fallback.
    def reject_fallback(*args, **kwargs):
        raise RuntimeError("D2 direct continuation attempted fallback")
    policy._fallback_action = reject_fallback
    return policy


def _clone_continuation(policy: RGMDICTPolicy) -> RGMDICTPolicy:
    cloned = copy(policy)
    cloned.states = list(policy.states)
    cloned.actions = list(policy.actions)
    cloned.rewards = list(policy.rewards)
    cloned.recent_risk = deque(policy.recent_risk, maxlen=policy.risk_window)
    cloned.reset_counters()
    return cloned


def _branch(
    anchor_env: MaritimeHandoverEnv, policy: RGMDICTPolicy, candidate: int,
    horizons: tuple[int, ...], gamma: float,
) -> tuple[np.ndarray, dict]:
    """Roll one candidate then continue with the fixed teacher.

    Returns (outcomes, diagnostics) where diagnostics records how many steps
    the branch actually executed, whether it terminated/truncated, whether it
    reached the full horizon, and whether a physical vs business outage
    occurred during the rollout. The continuation RTG is decayed via the single
    shared recursion in RGMDICTPolicy.observe.
    """
    branch = deepcopy(anchor_env)
    observation = branch._build_observation()
    anchor_state = branch.get_flat_observation().copy()
    continuation = _clone_continuation(policy)
    rows = []
    action = int(candidate)
    max_horizon = max(horizons)
    physical_outage = False
    business_outage = False
    terminated = truncated = False
    for offset in range(max_horizon):
        observation, reward, terminated, truncated, info = branch.step(action)
        rows.append({
            "reward": float(reward), "qos": dict(info["realized_qos"]),
            "breakdown": dict(info["reward_breakdown"]), "info": info,
        })
        physical_outage = physical_outage or bool(info["reward_breakdown"].get("physical_outage", False))
        business_outage = business_outage or not bool(info["reward_breakdown"].get("qos_satisfied", False))
        if offset == 0:
            continuation.states.append(anchor_state)
            continuation.actions.append(action)
            continuation.rewards.append(float(reward))
            continuation.desired_return -= float(reward)
        else:
            continuation.observe(float(reward), info)
        if terminated or truncated:
            break
        action = int(continuation.act(observation, branch))
    executed = len(rows)
    diagnostics = {
        "candidate_steps": executed,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "horizon_complete": executed >= max_horizon,
        "physical_outage": bool(physical_outage),
        "business_outage": bool(business_outage),
    }
    return _summarize(rows, horizons, gamma), diagnostics


def _save_payload(output: str, data: dict, horizons: tuple[int, ...]) -> None:
    payload = {key: np.asarray(value) for key, value in data.items()}
    payload.update(
        schema_version=SCHEMA_VERSION, horizons=np.asarray(horizons),
        traj_type=np.asarray("C"),
        continuation_policy=np.asarray("candidate_then_direct_mdict"),
    )
    np.savez_compressed(output, **payload)


def generate(
    checkpoint: str, output: str, split: str, n_episodes: int, base_seed: int,
    duration_s: float = 900.0, context_len: int = 60,
    anchors_per_episode: int = 12,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS, gamma: float = 0.99,
    exploration: float = 0.05, device: str = "cuda",
    scenario_offset: int = 0, independent_targets: bool = False,
    services: tuple[str, ...] = ALL_SERVICES,
    manifest_envs: list[dict] | None = None,
    anchor_reference_context_len: int | None = None,
    anchor_reference_max_horizon: int | None = None,
) -> dict:
    if split not in {"train_aggregation", "validation_aggregation"}:
        raise ValueError("D2 cannot aggregate confirmation or test environments; "
                         "split must be 'train_aggregation' or 'validation_aggregation'")
    if not horizons:
        raise ValueError("horizons must be non-empty")
    if len(set(horizons)) != len(horizons) or tuple(sorted(horizons)) != tuple(horizons):
        raise ValueError("horizons must be positive, sorted and deduplicated")
    if any(int(h) <= 0 for h in horizons):
        raise ValueError("horizons must be positive rollout-step counts")
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    checkpoint_sha256 = _sha256_file(os.path.abspath(checkpoint))
    data = {key: [] for key in (
        "states", "past_actions", "past_rewards", "attention_mask", "intents",
        "outcomes", "legal_masks", "episode_ids", "env_seeds", "anchor_steps",
        "anchor_reasons", "scenario_names", "target_networks",
        # D2 repair metadata
        "desired_returns", "normalized_desired_returns", "accumulated_rewards",
        "service_types", "switch_flags",
        "candidate_steps", "termination_flags", "truncation_flags",
        "horizon_complete_flags", "physical_outage_flags", "business_outage_flags",
    )}
    scenario_counts, phase_counts, service_counts = Counter(), Counter(), Counter()
    episode_diagnostics = []
    behavior = _direct_policy(checkpoint, device)
    return_scale = max(float(behavior.actor_return_scale), 1e-6)
    # The consequence head's horizon count is fixed by the teacher checkpoint.
    # A single-horizon --horizons against a multi-horizon teacher would silently
    # broadcast the shorter target across the wider head; reject it instead.
    model_n_horizons = int(behavior.models[0].n_horizons)
    if len(horizons) != model_n_horizons:
        raise ValueError(
            f"Teacher checkpoint predicts {model_n_horizons} consequence horizons "
            f"but --horizons requests {len(horizons)}.  The consequence head width "
            "is fixed at critic-training time; single-horizon outcome data cannot "
            "be consumed by a multi-horizon head.  Use the full horizon set for this "
            "checkpoint, or rebuild the critic with the target horizon count."
        )
    if int(context_len) != int(behavior.context_len):
        raise ValueError(
            f"--context-len {context_len} does not match the teacher checkpoint "
            f"context_len {behavior.context_len}; the history window must equal the "
            "deployed model's context length"
        )
    manifest_envs_list = list(manifest_envs) if manifest_envs else None
    if manifest_envs_list is not None:
        if int(n_episodes) > len(manifest_envs_list):
            raise ValueError(
                f"manifest D2 requests {n_episodes} episodes but the split provides "
                f"only {len(manifest_envs_list)} independent env families.  Cycling "
                "the manifest would repeat the same teacher/seed and inflate the "
                "sample count with duplicate families; request <= available families "
                "or produce a larger manifest."
            )
        keys = [
            (str(e.get("stable_id")), int(e.get("env_seed", -1)), int(e.get("traj_seed", -1)))
            for e in manifest_envs_list
        ]
        if len(set(keys)) != len(keys):
            raise ValueError("manifest contains duplicate env families (stable_id/env_seed/traj_seed)")
    for episode in range(int(n_episodes)):
        if manifest_envs_list is not None:
            # Manifest-driven: the env family (identity/split/business schedule/
            # scenario background) is the single source; reuse the exact same
            # config builder as the closed-loop behavior data (prepare_manifest_split),
            # so D2 branches roll out on the real env, traj seed, observation buffer
            # and switching dynamics — never a re-generated look-alike.
            env_spec = dict(manifest_envs_list[episode])
            scenario = env_spec["scenario"]
            service_type = env_spec["business"]
            seed = int(env_spec["env_seed"])
            rng = np.random.RandomState(seed + 77_777)
            config = _config_for(env_spec, duration_s)
            metadata = {"scenario": scenario, "manifest_driven": True,
                        "event_start": config.num_steps, "event_end": config.num_steps,
                        "target_network": "manifest"}
            env = MaritimeHandoverEnv(config)
            observation, initial_info = env.reset()
            behavior.reset(_Spec(service_type, None), observation, initial_info)
            anchors_plan = _anchor_plan(
                context_len, config.num_steps, max(horizons), anchors_per_episode,
                reference_context_len=anchor_reference_context_len,
                reference_max_horizon=anchor_reference_max_horizon,
            )
            anchors = set(anchors_plan["anchors"])
            anchor_plan_sha = anchors_plan["sha256"]
            zero_available_anchors = bool(anchors_plan["zero_available"])
        else:
            seed = int(base_seed) + episode
            rng = np.random.RandomState(seed + 77_777)
            index = episode + scenario_offset
            scenario = CONTROLLED_SCENARIOS[index % len(CONTROLLED_SCENARIOS)]
            service_type = services[index % len(services)]
            target = NETWORK_LABELS[(index // len(CONTROLLED_SCENARIOS)) % NUM_ACTIONS] if independent_targets else None
            config, metadata = build_controlled_config(seed, scenario, duration_s, target_network=target)
            # v3.1 repair: D2 branches span all five businesses, not only safety_message.
            config.service_type = ServiceType(service_type)
            config.intent_vector = RewardCalculator.build_intent_vector(ServiceType(service_type)).tolist()
            config.indexed_rng_streams = independent_targets
            env = MaritimeHandoverEnv(config)
            observation, initial_info = env.reset()
            behavior.reset(_Spec(service_type, None), observation, initial_info)
            anchor_list = _anchor_steps(
                metadata, config.num_steps, context_len, max(horizons), anchors_per_episode,
            )
            anchors = set(anchor_list)
            anchor_plan_sha = _anchor_sha256(sorted(anchor_list))
            zero_available_anchors = len(anchor_list) == 0
        action_counts = Counter()
        totals = Counter()
        replay = MaritimeHandoverEnv(deepcopy(config))
        replay.reset()
        for step in range(config.num_steps):
            if step in anchors:
                if env.replay_fingerprint() != replay.replay_fingerprint():
                    raise RuntimeError("Deterministic prefix replay mismatch")
                decision_states = behavior.states + [env.get_flat_observation().copy()]
                previous_actions = [NUM_ACTIONS] + behavior.actions
                previous_rewards = [0.0] + behavior.rewards
                take = min(context_len, len(decision_states))
                states = np.zeros((context_len, OBS_DIM), dtype=np.float32)
                actions = np.full(context_len, NUM_ACTIONS, dtype=np.int64)
                rewards = np.zeros((context_len, 1), dtype=np.float32)
                mask = np.zeros(context_len, dtype=np.float32)
                states[-take:] = np.asarray(decision_states[-take:], dtype=np.float32)
                actions[-take:] = np.asarray(previous_actions[-take:], dtype=np.int64)
                rewards[-take:, 0] = np.asarray(previous_rewards[-take:], dtype=np.float32)
                mask[-take:] = 1.0
                outcomes = []
                diagnostics = []
                for candidate in range(NUM_ACTIONS):
                    outcome, diag = _branch(env, behavior, candidate, horizons, gamma)
                    outcomes.append(outcome)
                    diagnostics.append(diag)
                outcomes = np.stack(outcomes)
                legal = behavior._legal_mask(observation, env).astype(np.float32)
                phase = "uniform" if metadata.get("manifest_driven") else event_phase(step, metadata)
                # switch flag: preferred action (single-reward utility argmax) != current
                current = int(np.argmax(states[-1, 45:50]))
                preferred = int(np.argmax(outcomes[:, -1, 0]))
                data["states"].append(states)
                data["past_actions"].append(actions)
                data["past_rewards"].append(rewards)
                data["attention_mask"].append(mask)
                data["intents"].append(env.current_intent.astype(np.float32))
                data["outcomes"].append(outcomes)
                data["legal_masks"].append(legal)
                data["episode_ids"].append(episode)
                data["env_seeds"].append(seed)
                data["anchor_steps"].append(step)
                data["anchor_reasons"].append(phase)
                data["scenario_names"].append(scenario)
                data["target_networks"].append(metadata["target_network"])
                data["desired_returns"].append(float(behavior.desired_return))
                data["normalized_desired_returns"].append(float(behavior.desired_return) / return_scale)
                data["accumulated_rewards"].append(float(sum(behavior.rewards)))
                data["service_types"].append(service_type)
                data["switch_flags"].append(bool(preferred != current))
                data["candidate_steps"].append([d["candidate_steps"] for d in diagnostics])
                data["termination_flags"].append([d["terminated"] for d in diagnostics])
                data["truncation_flags"].append([d["truncated"] for d in diagnostics])
                data["horizon_complete_flags"].append([d["horizon_complete"] for d in diagnostics])
                data["physical_outage_flags"].append([d["physical_outage"] for d in diagnostics])
                data["business_outage_flags"].append([d["business_outage"] for d in diagnostics])
                phase_counts[phase] += 1

            action = int(behavior.act(observation, env))
            legal = behavior._legal_mask(observation, env)
            if rng.rand() < exploration and np.any(legal):
                action = int(rng.choice(np.flatnonzero(legal)))
            observation, reward, terminated, truncated, info = env.step(action)
            replay.step(action)
            action_counts[action] += 1
            totals["return"] += float(reward)
            totals["completed_handovers"] += int(info.get("handover_completed", False))
            totals["hard_violations"] += int(info["reward_breakdown"].get("hard_violation", False))
            totals["outages"] += int(info["reward_breakdown"].get("outage_cost", 0) > 0)
            behavior.observe(float(reward), info)
            if terminated or truncated:
                break
        scenario_counts[scenario] += 1
        service_counts[service_type] += 1
        episode_diagnostics.append({"env_seed": seed, "scenario": scenario,
            "service_type": service_type, "target_network": metadata["target_network"],
            "steps": sum(action_counts.values()),
            "action_counts": dict(action_counts), **dict(totals),
            "fallback_behavior_actions": behavior.fallback_count,
            "prefix_replay_verified": True,
            "anchor_plan_sha256": anchor_plan_sha,
            "zero_available_anchors": zero_available_anchors})
        print(json.dumps({
            "completed_episodes": episode + 1,
            "total_episodes": int(n_episodes),
            "saved_anchors": len(data["states"]),
        }), flush=True)
        if (episode + 1) % 2 == 0 or episode + 1 == int(n_episodes):
            _save_payload(output, data, horizons)
            with open(output + ".progress.json", "w", encoding="utf-8") as handle:
                json.dump({
                    "complete": episode + 1 == int(n_episodes),
                    "completed_episodes": episode + 1,
                    "n_anchors": len(data["states"]),
                }, handle, indent=2)

    _save_payload(output, data, horizons)
    with open(output, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    manifest = {
        "schema_version": SCHEMA_VERSION, "split": split,
        "train_only_aggregation": True, "n_episodes": int(n_episodes),
        "n_unique_env_families": len(manifest_envs_list) if manifest_envs_list is not None else int(n_episodes),
        "n_anchors": len(data["states"]), "base_seed": int(base_seed),
        "duration_s": float(duration_s), "context_len": int(context_len),
        "horizons": list(horizons), "teacher_n_horizons": int(model_n_horizons),
        "anchor_reference_context_len": anchor_reference_context_len,
        "anchor_reference_max_horizon": anchor_reference_max_horizon,
        "scenario_counts": dict(scenario_counts),
        "service_counts": dict(service_counts), "phase_counts": dict(phase_counts),
        "traj_type": "C",
        "continuation_policy": "candidate_then_direct_mdict",
        "exploration_probability": float(exploration),
        "fallback_behavior_actions": 0,
        "checkpoint": os.path.abspath(checkpoint), "checkpoint_sha256": checkpoint_sha256,
        "sha256": digest, "return_scale": float(return_scale),
        "rtg": "global_initial_recursive_decrement",
        "preference_utility": "single_reward_candidate_return",
        "target_selection": ("manifest_driven" if manifest_envs_list is not None
                             else ("predeclared_balanced" if independent_targets else "legacy_reference")),
        "services": list(services),
        "episode_diagnostics": episode_diagnostics,
    }
    with open(output + ".manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--base-seed", type=int, required=True)
    parser.add_argument("--duration", type=float, default=900.0)
    parser.add_argument("--anchors", type=int, default=12)
    parser.add_argument("--exploration", type=float, default=0.05)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--services", default=",".join(ALL_SERVICES))
    parser.add_argument("--horizons", default=",".join(str(h) for h in DEFAULT_HORIZONS),
                       help="comma-separated candidate rollout horizons; must match the teacher "
                            "checkpoint's consequence-head width (default multi-horizon)")
    parser.add_argument("--anchor-reference-context-len", type=int, default=None,
                       help="reference history length that fixes the shared anchor positions "
                            "across paired ablation arms (defaults to --context-len)")
    parser.add_argument("--anchor-reference-max-horizon", type=int, default=None,
                       help="reference max rollout horizon that fixes shared anchor positions "
                            "across paired ablation arms (defaults to max(--horizons))")
    parser.add_argument("--manifest", default=None,
                       help="manifest JSON (train/val env families) for manifest-scenario D2; "
                            "when set, overrides controlled-scenario selection and reuses the "
                            "manifest env identity/config/business schedule")
    parser.add_argument("--context-len", type=int, default=60,
                       help="history context length (must match the teacher checkpoint; "
                            "history-length ablation uses 1)")
    args = parser.parse_args()
    if args.split not in ("train_aggregation", "validation_aggregation"):
        raise ValueError(
            "split must be 'train_aggregation' or 'validation_aggregation'; "
            f"got {args.split!r}"
        )
    horizons = _parse_horizons(args.horizons)
    manifest_envs = None
    if args.manifest:
        with open(args.manifest, encoding="utf-8") as handle:
            blob = json.load(handle)
        block = "train" if args.split == "train_aggregation" else "val"
        manifest_envs = blob[block]["envs"]
    print(json.dumps(generate(
        args.checkpoint, args.output, args.split, args.episodes, args.base_seed,
        args.duration, context_len=args.context_len,
        anchors_per_episode=args.anchors,
        horizons=horizons,
        exploration=args.exploration, device=args.device,
        services=tuple(args.services.split(",")),
        manifest_envs=manifest_envs,
        anchor_reference_context_len=args.anchor_reference_context_len,
        anchor_reference_max_horizon=args.anchor_reference_max_horizon,
    ), indent=2))


if __name__ == "__main__":
    main()
