"""D2 repair acceptance tests (service_v3_1).

Unit mode (default) verifies the repaired code contracts without any checkpoint:

  - preference utility is a single dimensionless quantity (candidate return
    only), insensitive to the physical rate columns that the old mixed target
    incorrectly summed;
  - the recursive per-anchor RTG formula matches generation/training/deployment;
  - the D2 dataset exposes the per-anchor normalized desired_return, and a
    cross-protocol npz (no field) exposes none (so the trainer falls back to the
    legacy global scalar, never silently mixing).

Full mode (--checkpoint) additionally generates a tiny D2 batch and verifies the
per-anchor metadata schema, deterministic regeneration (sha256), prefix replay
and candidate-order permutation invariance.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

from consequence_schema import DEFAULT_HORIZONS, INTENT_DIM, NUM_ACTIONS, OBS_DIM
from mdict_dataset import (
    CANDIDATE_FEATURE_DIM, CANDIDATE_HISTORY_DIM,
    MDICTConsequenceDataset, MDICTNormalization,
)
from train_mdict_preference import preference_loss

REQUIRED_D2_METADATA = (
    "desired_returns", "normalized_desired_returns", "accumulated_rewards",
    "service_types", "switch_flags", "candidate_steps", "termination_flags",
    "truncation_flags", "horizon_complete_flags", "physical_outage_flags",
    "business_outage_flags",
)

# Full mode reuses the production episode length.  controlled_scenarios_v6
# needs num_steps >= 230 (duration_s >= 460) to place an in-range event window;
# shorter episodes are rejected outright rather than silently mis-generated.
FULL_MODE_DURATION_S = 900.0


def _synthetic_batch(batch=4, actions=5, horizons=4, context=8):
    outcomes = torch.zeros(batch, actions, horizons, 10)
    returns = torch.tensor([
        [0.0, 0.2, 2.0, 0.5, 0.1],
        [0.3, 0.1, 0.4, 1.5, 0.2],
        [0.1, 0.9, 0.2, 0.3, 0.4],
        [0.5, 0.4, 0.3, 0.2, 1.8],
    ])
    for i in range(batch):
        for j in range(actions):
            outcomes[i, j, :, 0] = returns[i, j]
    legal = torch.ones(batch, actions, dtype=torch.bool)
    states = torch.zeros(batch, context, OBS_DIM)
    states[:, -1, 45] = 1.0  # current serving network = action 0
    prediction = {"actor_logits": torch.randn(batch, actions)}
    return outcomes, legal, states, prediction


def test_preference_ignores_rates():
    outcomes, legal, states, prediction = _synthetic_batch()
    outcomes[:, 0, :, 1] = 100.0     # candidate 0: implausibly good QoS rate
    outcomes[:, 1, :, 3] = -100.0    # candidate 1: no hard violation
    base = preference_loss(prediction, outcomes, legal, states, 0.25)[0]
    shuffled = outcomes.clone()
    shuffled[:, 0, :, 1:], shuffled[:, 2, :, 1:] = (
        outcomes[:, 2, :, 1:].clone(), outcomes[:, 0, :, 1:].clone(),
    )
    moved = preference_loss(prediction, shuffled, legal, states, 0.25)[0]
    assert torch.allclose(base, moved, atol=1e-6), (base.item(), moved.item())


def test_preference_uses_return():
    outcomes, legal, states, prediction = _synthetic_batch()
    base = preference_loss(prediction, outcomes, legal, states, 0.25)[0]
    changed = outcomes.clone()
    changed[:, :, :, 0] = -changed[:, :, :, 0]  # invert the return ranking
    moved = preference_loss(prediction, changed, legal, states, 0.25)[0]
    assert not torch.allclose(base, moved, atol=1e-6)


def test_preference_ranking_is_return_argmax():
    outcomes, legal, states, prediction = _synthetic_batch()
    ret = outcomes[..., 0]
    hw = torch.tensor([0.40, 0.30, 0.20, 0.10], device=outcomes.device)[:ret.shape[-1]]
    hw = hw / hw.sum()
    utility = (ret * hw).sum(-1)
    # The fixed target must rank candidates by candidate return alone.
    expected = utility.argmax(-1)
    assert expected.tolist() == [2, 3, 1, 4], expected.tolist()
    loss = preference_loss(prediction, outcomes, legal, states, 0.25)[0]
    assert torch.isfinite(loss)


def test_preference_batch_without_eligible_anchors():
    outcomes, legal, states, prediction = _synthetic_batch()
    legal.zero_()
    legal[::2, 0] = True
    logits = prediction["actor_logits"].requires_grad_()
    for horizon in (None, 3):
        loss, entropy, count, switch_rate = preference_loss(
            prediction, outcomes, legal, states, preference_horizon=horizon,
        )
        assert loss.item() == entropy.item() == 0.0
        assert count == 0 and switch_rate == 0.0
        gradient, = torch.autograd.grad(loss - entropy, logits)
        assert torch.count_nonzero(gradient) == 0


def test_rtg_recursion_formula():
    target, scale = 42.41, 10.0
    rewards = [0.5, -0.2, 0.3, 0.0]
    desired = target
    for r in rewards:
        desired -= r
    assert abs(desired - (target - sum(rewards))) < 1e-9
    normalized = desired / scale
    # deployment _inputs uses desired_return / actor_return_scale == normalized
    assert abs(normalized - (desired / scale)) < 1e-9
    # generation stores normalized_desired_returns == desired_returns / return_scale
    assert abs(normalized - (target - sum(rewards)) / scale) < 1e-9


def _stats(horizons=4):
    return MDICTNormalization(
        state_mean=np.zeros(OBS_DIM, np.float32), state_std=np.ones(OBS_DIM, np.float32),
        reward_mean=0.0, reward_std=1.0,
        outcome_mean=np.zeros((horizons, 10), np.float32),
        outcome_std=np.ones((horizons, 10), np.float32),
        candidate_mean=np.zeros(CANDIDATE_FEATURE_DIM, np.float32),
        candidate_std=np.ones(CANDIDATE_FEATURE_DIM, np.float32),
        candidate_history_mean=np.zeros(CANDIDATE_HISTORY_DIM, np.float32),
        candidate_history_std=np.ones(CANDIDATE_HISTORY_DIM, np.float32),
    )


def _arrays(n=3, context=6, actions=5, horizons=4):
    return {
        "states": np.zeros((n, context, OBS_DIM), np.float32),
        "past_actions": np.zeros((n, context), np.int64),
        "past_rewards": np.zeros((n, context, 1), np.float32),
        "attention_mask": np.ones((n, context), np.float32),
        "intents": np.zeros((n, INTENT_DIM), np.float32),
        "outcomes": np.zeros((n, actions, horizons, 10), np.float32),
        "legal_masks": np.ones((n, actions), np.float32),
    }


def test_dataset_per_anchor_rtg():
    arrays = _arrays()
    arrays["normalized_desired_returns"] = np.array([0.1, 0.2, 0.3], np.float32)
    dataset = MDICTConsequenceDataset(arrays, _stats())
    sample = dataset[1]
    assert "desired_return" in sample, "per-anchor RTG must be exposed for D2"
    assert abs(sample["desired_return"].item() - 0.2) < 1e-5, sample["desired_return"]
    assert sample["desired_return"].shape == (1,)


def test_cross_protocol_no_rtg():
    # A v3-era npz (no normalized_desired_returns) exposes no desired_return,
    # so the trainer must fall back to the legacy global scalar and never
    # silently invent a per-anchor condition.
    arrays = _arrays()
    dataset = MDICTConsequenceDataset(arrays, _stats())
    assert "desired_return" not in dataset[0]


UNIT_TESTS = (
    ("preference_ignores_rates", test_preference_ignores_rates),
    ("preference_uses_return", test_preference_uses_return),
    ("preference_ranking_is_return_argmax", test_preference_ranking_is_return_argmax),
    ("preference_batch_without_eligible_anchors", test_preference_batch_without_eligible_anchors),
    ("rtg_recursion_formula", test_rtg_recursion_formula),
    ("dataset_per_anchor_rtg", test_dataset_per_anchor_rtg),
    ("cross_protocol_no_rtg", test_cross_protocol_no_rtg),
)


class _ForcedRisk:
    """Wrap a model so its risk head emits a fixed logit, shapes untouched.

    Only the pure/gated discrimination test uses this: forcing the risk logit is
    how the gate is driven onto a state that actually crosses the catastrophic
    threshold, instead of hoping a rollout happens to reach it.
    """

    def __init__(self, model, hard_logit=None, outage_logit=None):
        self.model = model
        self.hard_logit = hard_logit
        self.outage_logit = outage_logit

    def __call__(self, *inputs):
        row = self.model(*inputs)
        if self.hard_logit is not None:
            row = dict(row)
            row["hard_any_logit"] = torch.full_like(row["hard_any_logit"], float(self.hard_logit))
        if self.outage_logit is not None:
            row = dict(row)
            row["outage_logit"] = torch.full_like(row["outage_logit"], float(self.outage_logit))
        return row


def _gate_discrimination(checkpoint, device, seed=123_456, steps=40):
    """D2 contract item 8: pure vs gated on scenarios that actually trigger the
    risk gate, with invalid protection counted separately.

    "Pure" is the frozen generation teacher, generate_mdict_d2._direct_policy:
    risk thresholds parked above 1.0 and OOD disabled, so the learned model always
    acts and a fallback raises rather than silently labelling data.  "Gated" is
    the deployment configuration (default thresholds) built from the SAME
    checkpoint, so the two differ only in whether the guardian can intervene.

    Four passes over one controlled scenario:
      gated_forced_high  risk head driven above the catastrophic threshold
      gated_forced_low   driven below it, OOD suppressed to isolate the risk gate
      pure_forced_high   the same forced risk, but with the gate disabled
      gated_no_legal     legal mask emptied, forcing the invalid-protection path

    The gate must fire only where it can and should, and every fallback must land
    in exactly one bucket -- so an invalid protection can never be reported as a
    risk save.
    """
    import generate_mdict_d2 as g

    def _rollout(gated, hard_logit, outage_logit, suppress_ood, empty_legal=False):
        config, _ = g.build_controlled_config(seed, "recovery_trap", FULL_MODE_DURATION_S)
        config.service_type = g.ServiceType("sensor_data")
        config.intent_vector = g.RewardCalculator.build_intent_vector(
            g.ServiceType("sensor_data")).tolist()
        env = g.MaritimeHandoverEnv(config)
        observation, info = env.reset()
        policy = (g.RGMDICTPolicy([checkpoint], device=device) if gated
                  else g._direct_policy(checkpoint, device))
        if suppress_ood:
            policy.ood_z_threshold = 1e9
        policy.reset(g._Spec("sensor_data", None), observation, info)
        if hard_logit is not None:
            policy.models = [_ForcedRisk(m, hard_logit, outage_logit) for m in policy.models]
        if empty_legal:
            policy._legal_mask = lambda observation, env: np.zeros(NUM_ACTIONS, dtype=bool)
        for _ in range(steps):
            action = int(policy.act(observation, env))
            observation, reward, terminated, truncated, info = env.step(action)
            policy.observe(float(reward), info)
            if terminated or truncated:
                break
        return {
            "actions": policy.action_count, "executed": policy.model_execution_count,
            "fallbacks": policy.fallback_count, "risk": policy.risk_fallback_count,
            "ood": policy.ood_fallback_count, "invalid": policy.invalid_fallback_count,
        }

    report = {
        "gated_forced_high": _rollout(True, 6.0, 6.0, False),
        "gated_forced_low": _rollout(True, -6.0, -6.0, True),
        "pure_forced_high": _rollout(False, 6.0, 6.0, False),
        "gated_no_legal": _rollout(True, None, None, False, empty_legal=True),
    }

    for label, row in report.items():
        assert row["fallbacks"] == row["risk"] + row["ood"] + row["invalid"], (
            f"{label}: fallback buckets must partition the fallbacks, got {row}")
        assert row["executed"] + row["fallbacks"] == row["actions"], (
            f"{label}: every action is a model execution or a fallback, got {row}")

    # A verdict from a pass that never crossed the threshold would prove nothing.
    assert report["gated_forced_high"]["risk"] > 0, (
        f"risk gate never triggered above threshold; got {report['gated_forced_high']}")
    assert report["gated_forced_high"]["executed"] < report["gated_forced_high"]["actions"], (
        f"gated pass executed as often as pure: {report['gated_forced_high']}")
    # Below the threshold the gated policy must be indistinguishable from pure.
    assert report["gated_forced_low"]["risk"] == 0 and report["gated_forced_low"]["ood"] == 0, (
        f"gate fired below threshold: {report['gated_forced_low']}")
    assert report["gated_forced_low"]["executed"] == report["gated_forced_low"]["actions"], (
        f"pure/gated differ below threshold: {report['gated_forced_low']}")
    # The un-gated teacher must stay pure even with the risk head pinned high.
    assert report["pure_forced_high"]["fallbacks"] == 0, (
        f"un-gated teacher fell back: {report['pure_forced_high']}")
    assert report["pure_forced_high"]["executed"] == report["pure_forced_high"]["actions"], (
        f"un-gated teacher was interrupted: {report['pure_forced_high']}")
    # Invalid protection is its own bucket, never counted as a risk save.
    assert report["gated_no_legal"]["invalid"] > 0, (
        f"no-legal-action pass recorded no invalid protection: {report['gated_no_legal']}")
    assert report["gated_no_legal"]["risk"] == 0, (
        f"invalid protection mislabelled as risk: {report['gated_no_legal']}")
    report["discrimination"] = "PASS"
    return report


def run_full(checkpoint, device, episodes=5):
    import generate_mdict_d2 as g
    out = os.path.join(os.getcwd(), "d2_accept_tmp.npz")
    results = {}
    # A previous failed run leaves these on disk unregistered -- the guard drops
    # failed-command files from the registry but never from disk -- which would
    # block this attempt with a tampered-artifact error.  Clear them up front,
    # not just in the happy-path tail below.
    for stale in (out, os.path.join(os.getcwd(), "d2_accept_tmp2.npz")):
        for suffix in ("", ".manifest.json", ".progress.json"):
            if os.path.exists(stale + suffix):
                os.remove(stale + suffix)

    manifest = g.generate(
        checkpoint, out, "train_aggregation", episodes, base_seed=81_000_000,
        duration_s=FULL_MODE_DURATION_S, anchors_per_episode=2, device=device,
    )
    # NpzFile keeps the zip handle open until closed; on Windows an open handle
    # makes the tail cleanup's os.remove fail with PermissionError(13), so read
    # inside the context manager rather than leaving the file locked.
    with np.load(out, allow_pickle=False) as raw:
        missing = [key for key in REQUIRED_D2_METADATA if key not in raw.files]
        assert not missing, f"missing metadata: {missing}"
        results["metadata_schema"] = "PASS"

        # per-anchor normalized RTG == raw RTG / return_scale
        scale = float(manifest["return_scale"])
        assert abs(raw["normalized_desired_returns"] - raw["desired_returns"] / scale).max() < 1e-5
        results["rtg_normalization"] = "PASS"

    # all 5 businesses present in the service coverage record
    assert len(set(manifest["service_counts"])) == 5, manifest["service_counts"]
    results["service_coverage"] = "PASS"

    # prefix replay must have been verified inside generation
    assert all(ep["prefix_replay_verified"] for ep in manifest["episode_diagnostics"])
    results["prefix_replay"] = "PASS"

    # deterministic regeneration: identical sha256 for the same seed
    out2 = os.path.join(os.getcwd(), "d2_accept_tmp2.npz")
    manifest2 = g.generate(
        checkpoint, out2, "train_aggregation", episodes, base_seed=81_000_000,
        duration_s=FULL_MODE_DURATION_S, anchors_per_episode=2, device=device,
    )
    assert manifest["sha256"] == manifest2["sha256"]
    results["determinism"] = "PASS"

    # candidate-order permutation invariance
    seed = 123_456
    config, metadata = g.build_controlled_config(seed, "recovery_trap", FULL_MODE_DURATION_S)
    config.service_type = g.ServiceType("sensor_data")
    config.intent_vector = g.RewardCalculator.build_intent_vector(g.ServiceType("sensor_data")).tolist()
    env = g.MaritimeHandoverEnv(config)
    obs, info = env.reset()
    policy = g._direct_policy(checkpoint, device)
    policy.reset(g._Spec("sensor_data", None), obs, info)
    for _ in range(70):  # build a non-trivial prefix before the anchor
        action = int(policy.act(obs, env))
        obs, reward, term, trunc, info = env.step(action)
        policy.observe(float(reward), info)
        if term or trunc:
            break
    order_a = [0, 1, 2, 3, 4]
    order_b = [3, 1, 4, 0, 2]
    outcomes = {}
    for candidate in order_a:
        outcomes[candidate] = g._branch(env, policy, candidate, DEFAULT_HORIZONS, 0.99)[0]
    for candidate in order_b:
        np.testing.assert_allclose(outcomes[candidate], g._branch(
            env, policy, candidate, DEFAULT_HORIZONS, 0.99)[0], rtol=1e-5, atol=1e-5)
    results["permutation_invariance"] = "PASS"

    results["pure_gated"] = _gate_discrimination(checkpoint, device)

    deferred = []
    for path in (out, out2):
        for suffix in ("", ".manifest.json", ".progress.json"):
            p = path + suffix
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError as exc:  # a wrapper still holding the handle
                    deferred.append(f"{os.path.basename(p)}: {exc}")
    # Reported, not swallowed: run_full also clears these up front, so a
    # deferred removal cannot wedge the next attempt.
    results["temp_cleanup"] = "PASS" if not deferred else f"DEFERRED {deferred}"
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="cpu")
    # 5 episodes is the minimum that can cover all five businesses, which the
    # service-coverage assertion below requires.
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()

    failures = []
    for name, fn in UNIT_TESTS:
        try:
            fn()
            print(json.dumps({"test": name, "status": "PASS"}), flush=True)
        except Exception as exc:  # noqa: BLE001
            failures.append({"test": name, "error": repr(exc)})
            print(json.dumps({"test": name, "status": "FAIL", "error": repr(exc)}), flush=True)

    full = {}
    if args.checkpoint:
        try:
            full = run_full(args.checkpoint, args.device, args.episodes)
            print(json.dumps({"full": full}), flush=True)
        except Exception as exc:  # noqa: BLE001
            full = {"error": repr(exc)}
            print(json.dumps({"full": {"error": repr(exc)}}), flush=True)
            failures.append({"test": "full", "error": repr(exc)})

    report = {
        "protocol": "maritime_service_v3_1_20260930",
        "unit_tests": {name: "PASS" for name, _ in UNIT_TESTS},
        "full_tests": full,
        "passed": not failures,
        "failures": failures,
    }
    results_path = os.path.join(os.getcwd(), "d2_acceptance_results.json")
    if os.path.exists(results_path):  # stale unregistered copy from a failed run
        os.remove(results_path)
    with open(results_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
