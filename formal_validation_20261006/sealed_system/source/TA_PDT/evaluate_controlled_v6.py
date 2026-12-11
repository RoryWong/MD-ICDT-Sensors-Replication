"""Development closed-loop evaluation on unseen controlled ICAM v6 scenarios."""
from __future__ import annotations
import argparse, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "maritime_sim_V6")
for path in (SIM, os.path.join(ROOT, "TA_PDT")):
    if path not in sys.path: sys.path.insert(0, path)

from behavior_policies import HysteresisPolicy
from controlled_scenarios_v6 import CONTROLLED_SCENARIOS, build_controlled_config
from evaluate_v2 import (BehaviorPolicyWrapper, EpisodeSpec, evaluate_episode,
                         exact_oracle_bounds, export_results)
from policy_consequence import ConsequenceAwarePolicy
from reward_function import ServiceType
from run_development_upper_bound_v25 import paired_bootstrap


def run(checkpoints, output, episodes=40, base_seed=980000, device="cuda",
        duration=900.0, min_return_lcb=-0.5, min_safe_probability=0.75,
        max_harm_probability=0.90, uncertainty_beta=1.0,
        uncertainty_threshold=float("inf"), cooldown_steps=150,
        scenarios=CONTROLLED_SCENARIOS, min_recent_reward=0.75,
        recent_reward_steps=15):
    scenarios = tuple(scenarios)
    unknown = set(scenarios) - set(CONTROLLED_SCENARIOS)
    if not scenarios or unknown:
        raise ValueError(f"Invalid controlled scenario subset: {sorted(unknown)}")
    os.makedirs(output, exist_ok=True)
    contract = {
        "evidence_tier": "development_controlled_unseen_environments",
        "question": "Does finite ICAM intervention improve frozen observed-Hysteresis in rule-failure scenes?",
        "episodes": int(episodes), "base_seed": int(base_seed), "duration_s": float(duration),
        "scenarios": list(scenarios),
        "thresholds_frozen_from_offline_validation": {
            "min_return_lcb": min_return_lcb, "min_safe_probability": min_safe_probability,
            "max_harm_probability": max_harm_probability,
            "uncertainty_beta": uncertainty_beta,
            "uncertainty_threshold": uncertainty_threshold,
            "cooldown_steps": cooldown_steps,
            "min_recent_reward": min_recent_reward,
            "recent_reward_steps": recent_reward_steps,
        },
        "deployment_semantics": "one learned action then at least cooldown_steps frozen-Hysteresis actions",
        "prohibited_inputs": ["true_qos", "generator event schedule", "future state", "oracle action"],
    }
    with open(os.path.join(output, "experiment_contract.json"), "w", encoding="utf-8") as handle:
        json.dump(contract, handle, ensure_ascii=False, indent=2)
    learned = ConsequenceAwarePolicy(
        checkpoints, device=device, min_return_lcb=min_return_lcb,
        min_safe_probability=min_safe_probability,
        max_harm_probability=max_harm_probability, uncertainty_beta=uncertainty_beta,
        uncertainty_threshold=uncertainty_threshold, cooldown_steps=cooldown_steps,
        min_recent_reward=min_recent_reward, recent_reward_steps=recent_reward_steps,
    )
    rows = []
    for episode in range(int(episodes)):
        seed = int(base_seed) + episode
        scenario = scenarios[episode % len(scenarios)]
        config, _ = build_controlled_config(seed, scenario, duration)
        spec = EpisodeSpec(episode, seed, seed + 7919, "safety_message",
                           traj_type="C", scenario=scenario,
                           intent=tuple(float(x) for x in config.intent_vector))
        bounds = exact_oracle_bounds(config)
        rule = BehaviorPolicyWrapper(HysteresisPolicy(
            ServiceType.SAFETY_MESSAGE, 0.1,
            intent_vector=config.intent_vector, qos_source="observed",
        ))
        rows.append(evaluate_episode("Hysteresis", rule, spec, config, seed=0,
                                     oracle_bounds=bounds))
        rows.append(evaluate_episode("ICAM-v6-Hybrid", learned, spec, config, seed=0,
                                     oracle_bounds=bounds))
        print(json.dumps({"episode": episode + 1, "scenario": scenario,
                          "rule_return": rows[-2].total_return,
                          "hybrid_return": rows[-1].total_return,
                          "takeover_rate": rows[-1].model_takeover_rate}), flush=True)
    result = export_results(rows, output)
    statistics = paired_bootstrap(result["rows"])
    with open(os.path.join(output, "paired_bootstrap.json"), "w", encoding="utf-8") as handle:
        json.dump(statistics, handle, ensure_ascii=False, indent=2)
    return {"aggregate": result["aggregate"], "paired_bootstrap": statistics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--output", required=True); parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--base-seed", type=int, default=980000)
    parser.add_argument("--device", default="cuda"); parser.add_argument("--duration", type=float, default=900)
    parser.add_argument("--min-return-lcb", type=float, default=-0.5)
    parser.add_argument("--min-safe-probability", type=float, default=0.75)
    parser.add_argument("--max-harm-probability", type=float, default=0.90)
    parser.add_argument("--uncertainty-beta", type=float, default=1.0)
    parser.add_argument("--uncertainty-threshold", type=float, default=float("inf"))
    parser.add_argument("--cooldown-steps", type=int, default=150)
    parser.add_argument("--scenarios", nargs="+", choices=CONTROLLED_SCENARIOS,
                        default=list(CONTROLLED_SCENARIOS))
    parser.add_argument("--min-recent-reward", type=float, default=0.75)
    parser.add_argument("--recent-reward-steps", type=int, default=15)
    args = parser.parse_args(); print(json.dumps(run(
        args.checkpoints, args.output, args.episodes, args.base_seed, args.device,
        args.duration, args.min_return_lcb, args.min_safe_probability,
        args.max_harm_probability, args.uncertainty_beta,
        args.uncertainty_threshold, args.cooldown_steps, args.scenarios,
        args.min_recent_reward, args.recent_reward_steps,
    ), indent=2))
