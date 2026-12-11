"""Run resolution checks and the four frozen policies on shared event timelines."""

import argparse
from copy import copy
from dataclasses import asdict
import gzip
import json
import time

import numpy as np
import torch

from physics import HERE, PROJECT, FORMAL, NETWORK_LABELS, build_physics, environment_panel, load, simulator_config
from project_paths import SNAPSHOT, STANDALONE_OUTPUT
from engine import Accounting, EventEnvironment, Timeline
import evaluate_independent as reference
from information_contract import dqn_state


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf-8")
    temporary.replace(path)


def read_keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"env_seed", "traj_seed"}:
                yield item
            else:
                yield from read_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from read_keys(item)


def check_inputs(items, protocol):
    old_manifests = [FORMAL / "independent_environment_manifest.json",
                     FORMAL / "stage100_environment_manifest.json",
                     PROJECT / "frozen_artifacts/episode_splits.json",
                     PROJECT / "rollout_distillation_20261117/confirmation_environments.json",
                     SNAPSHOT / "步长修正补充实验_20261202/事件驱动完整对照实验/results/manifest.json"]
    old_manifests.extend((FORMAL / "sealed_system/source/TA_PDT/configs").glob("*manifest.json"))
    used = set().union(*(set(read_keys(load(path))) for path in old_manifests))
    new = {row[key] for row in items for key in ("env_seed", "traj_seed")}
    assert not (used & new) and len(new) == len(items)*2
    assert len({row["stratum"] for row in items}) == 20
    assert all(sum(row["pulse_rate"] == x for row in items) == len(items)/2
               for x in protocol["pulse_rates_per_link_minute"])
    frozen = load(FORMAL / "evaluation_manifest.json")
    inputs = {}
    for method in protocol["methods"]:
        if method == "TOPSIS":
            continue
        for seed in protocol["seeds"]:
            path = reference.paths(seed)[method]
            digest = reference.sha(path)
            assert any(r["arm"] == method and r["seed"] == seed and r["sha256"] == digest for r in frozen["weights"])
            inputs[str(path.relative_to(PROJECT))] = digest
    for name, digest in load(FORMAL / "sealed_system/source_manifest.json").items():
        path = PROJECT / "source" / name
        assert reference.sha(path) == digest, path
    return inputs


class PolicyBatch:
    def __init__(self, method, seed, device):
        self.method, self.device = method, device
        if method == "RG-MD-ICDT":
            self.policy = reference.RGMDICTPolicy([str(reference.paths(seed)[method])], device=device,
                value_weight=0, hard_weight=0, outage_weight=0, catastrophic_risk_threshold=1.1,
                emergency_risk_threshold=1.1, ood_z_threshold=float("inf"))
        elif method == "Vanilla-DQN":
            self.stats = reference.NormalizationStats.load(str(PROJECT / "frozen_artifacts/normalization.json"))
            self.agent = reference.make_dqn(device)
            self.agent.load(str(reference.paths(seed)[method]))
            self.agent.q_net.eval()
            self.policy = reference.ContractDQNWrapper(self.agent, self.stats)
        elif method == "Vanilla-DT":
            self.stats = reference.NormalizationStats.load(str(PROJECT / "frozen_artifacts/normalization.json"))
            targets = load(PROJECT / "frozen_artifacts/validation_targets.json")
            self.model, meta = reference.IntentConditionedDT.load_checkpoint(str(reference.paths(seed)[method]), device)
            assert meta["seed"] == seed and self.model.intent_mode == "continuous"
            self.model.eval()
            self.policy = reference.DTPolicyWrapper(self.model, self.stats, targets["__global__"], device)

    def reset(self, environments, initial):
        self.members = []
        for (spec, env), (obs, info) in zip(environments, initial, strict=True):
            if self.method == "TOPSIS":
                member = reference.BehaviorPolicyWrapper(reference.ContractTOPSISPolicy())
            else:
                member = copy(self.policy)
            member.reset(spec, obs, info)
            self.members.append(member)

    def select(self, observations, envs):
        if self.method == "TOPSIS":
            return [member.act(obs, env) for member, obs, env in zip(self.members, observations, envs, strict=True)]
        if self.method == "Vanilla-DQN":
            states = np.stack([dqn_state(self.stats, env) for env in envs])
            tensor = torch.as_tensor(states, device=self.device)
            return self.agent.q_net(tensor).argmax(-1).cpu().tolist()
        if self.method == "Vanilla-DT":
            return self.select_dt(envs)
        return self.select_md(observations, envs)

    def select_dt(self, envs):
        for member, env in zip(self.members, envs, strict=True):
            member.intent = env.current_intent.astype(np.float32)
            member.states.append(self.stats.normalize_states(env.get_flat_observation()))
            member.rtgs.append(float(self.stats.normalize_rtg(member.desired_return)))
            member.timesteps.append(len(member.timesteps))
        history = min(len(self.members[0].states), self.model.context_len)
        arguments = (
            np.asarray([p.states[-history:] for p in self.members], dtype=np.float32),
            np.asarray([(p.actions+[-1])[-history:] for p in self.members], dtype=np.int64),
            np.asarray([p.rtgs[-history:] for p in self.members], dtype=np.float32)[:, :, None],
            np.asarray([p.timesteps[-history:] for p in self.members], dtype=np.int64),
        )
        batch = [torch.as_tensor(x, device=self.device) for x in arguments]
        intents = torch.as_tensor(np.stack([p.intent for p in self.members]), device=self.device)
        mask = torch.ones((len(envs), history), dtype=torch.bool, device=self.device)
        logits = self.model(*batch, mask, intents=intents)[:, -1]
        actions = logits.argmax(-1).cpu().tolist()
        margins = torch.topk(logits, 2, dim=1).values.detach().cpu().numpy()
        for i, member in enumerate(self.members):
            if margins[i, 0]-margins[i, 1] <= 1e-4:
                actions[i] = self.model.predict_action(arguments[0][i], arguments[1][i], arguments[2][i, :, 0],
                                                       intent=member.intent, timesteps=arguments[3][i], device=self.device)
            member.pending_action = actions[i]
        return actions

    def select_md(self, observations, envs):
        tensors = []
        for member, env in zip(self.members, envs, strict=True):
            member.states.append(env.get_flat_observation().copy())
            tensors.append(member._inputs(env))
        batch = [torch.cat(values, 0) for values in zip(*tensors, strict=True)]
        predictions = self.policy.models[0](*batch)
        legal = np.stack([reference.RGMDICTPolicy._legal_mask(obs, env)
                          for obs, env in zip(observations, envs, strict=True)])
        assert legal.any(axis=1).all()
        mask = torch.as_tensor(legal, device=self.device)
        finite = torch.stack([value.flatten(1).isfinite().all(dim=1) for value in predictions.values()]).all(dim=0)
        logits = predictions["actor_logits"].masked_fill(~mask, -torch.inf)
        actions = logits.argmax(dim=1).cpu().tolist()
        top = torch.topk(logits, 2, dim=1).values.detach().cpu().numpy()
        finite = finite.cpu().numpy()
        for i, member in enumerate(self.members):
            if not finite[i] or top[i,0]-top[i,1] <= 1e-4:
                member.states.pop()
                actions[i] = member.act(observations[i], envs[i])
            else:
                member.action_count += 1
                member.proposal_count += 1
                member.model_execution_count += 1
                member.last_decision = {"proposal": actions[i], "action": actions[i], "reason": None}
        return actions


def timing_gate(panel, business_by_intent, protocol):
    discrepancies = {"physical_outage": [], "qos_failure": [], "hard_violation": []}
    for item in panel:
        physics = build_physics(item, protocol)
        fine = Timeline(physics, item, business_by_intent, protocol, protocol["primary_mesh_s"])
        coarse = Timeline(physics, item, business_by_intent, protocol, protocol["comparison_mesh_s"])
        assert fine.snapshots == coarse.snapshots
        for index, network in enumerate(NETWORK_LABELS):
            target = NETWORK_LABELS[(index+1) % len(NETWORK_LABELS)]
            out = []
            for timeline in (fine, coarse):
                ledger = Accounting(timeline)
                for phase in range(0, protocol["duration_s"], 20):
                    for start, stop, active in ((phase, phase+8, network), (phase+8, phase+20, target)):
                        for piece in timeline.parts(active, False, start, stop):
                            ledger.log(*piece, active)
                out.append(ledger.summary())
            for business in out[0]:
                left, right = out[0][business], out[1][business]
                assert abs(left["exposure_s"]-right["exposure_s"]) < 1e-7
                for name, numerator in zip(discrepancies, ("outage_s", "bad_s", "hard_s"), strict=True):
                    discrepancies[name].append(100 * abs(left[numerator]-right[numerator])/left["exposure_s"])
    stats = {key: {"comparisons": len(values), "mean_abs_pp": float(np.mean(values)), "max_abs_pp": max(values)}
             for key, values in discrepancies.items()}
    accepted = all(row["mean_abs_pp"] <= protocol["convergence_gate_mean_pp"]
                   and row["max_abs_pp"] <= protocol["convergence_gate_max_pp"] for row in stats.values())
    return {"passed": accepted, "gate_environment_ids": [x["episode_id"] for x in panel], "metrics": stats}


def save_physics(root, identifier, physics):
    path = root / f"episode_{identifier:03}.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump({"duration_s": physics.duration, "native_physics_s": physics.native_step,
                   "field_order": ["throughput_mbps", "latency_ms", "packet_loss_rate", "snr_db", "rssi_dbm", "availability"],
                   "links": NETWORK_LABELS, "background_anchors": physics.raw.tolist(),
                   "incidents": [asdict(x) for x in physics.incidents], "load_windows": [asdict(x) for x in physics.weather],
                   "short_outages": physics.pulses, "load_phase": physics.load_phase, "load_intensity": physics.load_intensity}, handle)


@torch.inference_mode()
def roll_out(policy, items, timelines, protocol, duration):
    environments = []
    for item, timeline in zip(items, timelines, strict=True):
        spec, config = simulator_config(item, duration)
        environments.append((spec, EventEnvironment(config, timeline)))
    envs = [env for _, env in environments]
    initial = [env.reset() for env in envs]
    observations = [obs for obs, _ in initial]
    policy.reset(environments, initial)
    traces = [[] for _ in envs]
    policy_steps = [[] for _ in envs]
    for step in range(round(duration/protocol["decision_s"])):
        actions = policy.select(observations, envs)
        for i, (env, member, action) in enumerate(zip(envs, policy.members, actions, strict=True)):
            observations[i], reward, _, complete, info = env.step(action)
            member.observe(reward, info)
            traces[i].append((int(action), reward, env.last_service))
            if protocol.get("record_policy_steps"):
                detail = getattr(member, "last_decision", None) or {}
                policy_steps[i].append({"switch_charge": env.last_switch_charge,
                                        "fallback": detail.get("reason"), "proposal": detail.get("proposal")})
    assert all(env.time_s == duration for env in envs) and complete
    output = []
    for item, env, trace, audit in zip(items, envs, traces, policy_steps, strict=True):
        metrics = env.account.summary()
        assert abs(metrics["all"]["exposure_s"]-duration) < 1e-6
        assert metrics["all"]["outage_s"] <= metrics["all"]["bad_s"]+1e-7
        result = {**{key: item[key] for key in ("episode_id", "env_seed", "stratum", "pulse_rate")},
                       "requests": env.requests, "completed_handovers": env.completions,
                       "blocked_requests": env.blocks, "failed_handovers": env.failed,
                       "establishment_attempts": env.establishment_attempts,
                       "establishment_failures": env.establishment_failures,
                       "establishment_pending": int(env.handover_end is not None),
                       "v3_feedback_return": sum(row[1] for row in trace), "businesses": metrics,
                       "decisions": trace}
        if audit:
            result["policy_steps"] = audit
        output.append(result)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--batch-size", default=20, type=int)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(1)
    protocol = load(HERE / "protocol.json")
    panel = environment_panel(protocol)
    business_map = {tuple(x["intent"]): x["service_type"] for x in panel}
    assert len(business_map) == 5
    reference.runtime.ACTIVE.information_condition = "full"
    results = STANDALONE_OUTPUT / ("smoke_results" if args.smoke else "results")
    for folder in (results, results / "cells", results / "physics"):
        folder.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        panel = [panel[0], panel[6]]
    else:
        manifest = {"weights": check_inputs(panel, protocol), "panel": panel,
                    "mesh_s": protocol["primary_mesh_s"], "device": args.device, "torch": torch.__version__,
                    "batch_size": args.batch_size,
                    "code": {name: reference.sha(HERE / name) for name in ("physics.py", "engine.py", "run.py", "protocol.json", "实验设计.md")}}
        target = results / "manifest.json"
        if target.exists():
            assert load(target) == manifest, "Existing run has a different input manifest"
        else:
            write(target, manifest)
    gate_path = results / "resolution_gate.json"
    if not gate_path.exists():
        selected = panel if args.smoke else [panel[i*10 + (i%2)*5] for i in range(protocol["convergence_gate_episodes"])]
        gate = timing_gate(selected, business_map, protocol)
        write(gate_path, gate)
        print(f"Numerical resolution audit: {gate}", flush=True)
    assert load(gate_path)["passed"], "Numerical resolution audit did not pass"
    if args.gate_only:
        return
    cases = [(method, seed) for method in protocol["methods"]
             for seed in ([0] if method == "TOPSIS" or args.smoke else protocol["seeds"])]
    policies = {case: PolicyBatch(*case, args.device) for case in cases}
    chunks = []
    overall = 0
    for start in range(0, len(panel), args.batch_size):
        items = panel[start:start+args.batch_size]
        pending = []
        for method, seed in cases:
            path = results / "cells" / f"{start:03}_{method}_{seed}.json.gz"
            chunks.append(path.name)
            if not path.exists():
                pending.append(((method, seed), path))
        if pending:
            timelines = []
            for item in items:
                physics = build_physics(item, protocol)
                timelines.append(Timeline(physics, item, business_map, protocol, protocol["primary_mesh_s"]))
                save_physics(results / "physics", item["episode_id"], physics)
            for case, path in pending:
                begin = time.monotonic()
                records = roll_out(policies[case], items, timelines, protocol, protocol["duration_s"])
                temp = path.with_suffix(".tmp")
                with gzip.open(temp, "wt", encoding="utf-8") as handle:
                    json.dump({"method": case[0], "seed": case[1], "records": records}, handle, allow_nan=False)
                temp.replace(path)
                print(f"{start+len(items)}/{len(panel)} environments, {case[0]} seed {case[1]}: "
                      f"{time.monotonic()-begin:.1f} s", flush=True)
        overall += len(items)*len(cases)
    write(results / "complete.json", {"episodes": overall, "chunks": chunks,
                                         "decision_steps": overall*round(protocol["duration_s"]/protocol["decision_s"])})


if __name__ == "__main__":
    main()
