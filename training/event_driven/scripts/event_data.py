"""Event-integrated R0 data with observed-only policies and batched D2 rollouts."""

from collections import defaultdict
from copy import copy, deepcopy
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]
EVENT = PROJECT / "source" / "dual_link"
sys.path.insert(0, str(EVENT / "simulator"))
sys.path.insert(0, str(EVENT))
from physics import NETWORK_LABELS, build_physics, environment_panel, simulator_config
from engine import Accounting, EventEnvironment, Timeline
from run import read_keys, reference
from policies import frozen_inventory
from project_paths import COMPLETED_RUNS, RERUN_RUNS, SNAPSHOT
from behavior_policies import HysteresisPolicy, PolicyMixer, QoSGreedyPolicy, RandomPolicy, SNRGreedyPolicy
from consequence_dataset import candidate_histories_from_states
from consequence_schema import NUM_ACTIONS, OBS_DIM
from contract_policies import ContractTOPSISPolicy
from handover_env import NETWORK_TO_ACTION
from mdict_dataset import candidate_features_from_states
from reward_function import ServiceType
from scoring.score import COMPONENTS, cost_loss, duration_losses, score


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


CONFIG = read(ROOT / "configs" / "protocol.json")
PROTOCOL = read(EVENT / "simulator" / "protocol.json")
SCORE = read(EVENT / "scoring" / "locked.json")["scoring"]
HORIZONS = tuple(CONFIG["horizon_steps"])
GAMMA = CONFIG["discount"]
DISCOUNTS = GAMMA ** np.arange(max(HORIZONS))
MD = "RG-MD-ICDT"


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def save_arrays(path, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def make_panels():
    panels = {}
    for name, (env_base, traj_base) in CONFIG["seed_ranges"].items():
        reduced = name in {"val", "smoke_train", "smoke_val"}
        opts = {"replicas_per_stratum": 1} if reduced else {}
        data = environment_panel({**PROTOCOL, **opts, "environments": 20 if reduced else 100,
                                  "env_seed_base": env_base, "traj_seed_base": traj_base})
        if name.startswith("smoke"):
            data = [data[i] for i in ([0, 5, 10, 15] if name == "smoke_train" else [2, 13])]
        else:
            assert len({item["stratum"] for item in data}) == 20
            assert sum(item["pulse_rate"] == 1 for item in data) == len(data) // 2
        panels[name] = data
    known = [PROJECT / "frozen_artifacts" / "episode_splits.json"]
    known += list((PROJECT / "formal_validation_20261006").glob("*environment_manifest.json"))
    known += list((PROJECT / "source" / "TA_PDT" / "configs").glob("*manifest.json"))
    previous_suite = SNAPSHOT / "事件驱动综合评分重构实验_20261202" / "runs"
    for runs in (previous_suite, COMPLETED_RUNS, RERUN_RUNS):
        known.extend(runs.glob("*/*/manifest.json"))
    prior_timing = SNAPSHOT / "步长修正补充实验_20261202"
    known.extend(prior_timing.glob("*/results/manifest.json"))
    known.extend(prior_timing.glob("*/results/replay/manifest.json"))
    for folder in ("rollout_distillation_20261117", "supervision_ablation_20261012"):
        known.extend((PROJECT / folder).glob("*environments.json"))
    used = set().union(*(set(read_keys(read(path))) for path in known))
    for panel in panels.values():
        new = {int(item[key]) for item in panel for key in ("env_seed", "traj_seed")}
        if len(new) != 2 * len(panel) or new & used:
            raise ValueError("Train, validation or test seeds overlap")
        used |= new
    return panels


def build_timeline(item, labels, *, mesh=None, physics=None):
    if physics is None:
        physics = build_physics(item, PROTOCOL)
    return Timeline(physics, item, labels, PROTOCOL, mesh or PROTOCOL["primary_mesh_s"])


def fresh(item, timeline):
    spec, cfg = simulator_config(item, PROTOCOL["duration_s"])
    env = EventEnvironment(cfg, timeline)
    obs, info = env.reset()
    return spec, env, obs, info


def fork(env):
    # The service identity is part of continuity accounting. Only these
    # immutable objects may be shared with a live branch.
    timeline = env.timeline
    shared = {id(obj): obj for obj in (timeline, *timeline.services)}
    return deepcopy(env, shared)


@dataclass
class History:
    desired: float = 0.0
    states: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    rewards: list = field(default_factory=list)

    def append(self, row, action, reward):
        self.states.append(row)
        self.actions.append(int(action))
        self.rewards.append(float(reward))
        self.desired -= float(reward)

    def branch(self, context):
        length = context - 1
        return History(self.desired, self.states[-length:], self.actions[-context:], self.rewards[-context:])

    def window(self, current, context):
        previous = min(len(self.states), context - 1)
        size = previous + 1
        states = np.zeros((context, OBS_DIM), dtype=np.float32)
        actions = np.full(context, NUM_ACTIONS, dtype=np.int64)
        rewards = np.zeros((context, 1), dtype=np.float32)
        mask = np.zeros(context, dtype=bool)
        if previous:
            states[-size:-1] = self.states[-previous:]
            actions[-size:] = ([NUM_ACTIONS] + self.actions)[-size:]
            rewards[-size:, 0] = ([0.0] + self.rewards)[-size:]
        elif self.actions:
            actions[-1], rewards[-1, 0] = self.actions[-1], self.rewards[-1]
        states[-1] = current
        mask[-size:] = True
        return states, actions, rewards, mask


@dataclass
class Episode:
    spec: object
    env: object
    obs: dict
    info: dict
    history: History
    track: list = field(default_factory=list)
    handover_bad: float = 0.0
    handover_s: float = 0.0

    @classmethod
    def start(cls, item, timeline, initial_return=0.0):
        spec, env, obs, info = fresh(item, timeline)
        return cls(spec, env, obs, info, History(initial_return))

    def step(self, action, state=None, *, capture=False, summarize_handover=False):
        state = self.env.get_flat_observation() if state is None else state
        self.obs, reward, _, finished, self.info = self.env.step(int(action))
        self.history.append(state, self.info["requested_action"], reward)
        if capture:
            self.track.extend(self.env.last_service)
        preparation = self.info["handover_preparation_s"]
        if summarize_handover and preparation > 0:
            self.handover_s += preparation
            preparation_end = self.env.last_service[0][2] + preparation
            for network, degraded, left, right in self.env.last_service:
                right = min(right, preparation_end)
                if right > left:
                    self.handover_bad += sum((end - start) * bad for start, end, _, bad, *rest in
                                            self.env.timeline.parts(network, degraded, left, right))
        return reward, finished

    def branch(self, context):
        return Episode(self.spec, fork(self.env), self.obs, self.info, self.history.branch(context))


class GPUActor:
    """Normalize each group of histories and transfer each tensor only once."""

    def __init__(self, checkpoint, device, batch):
        self.policy = reference.RGMDICTPolicy(
            [str(checkpoint)], device=device, value_weight=0, hard_weight=0, outage_weight=0,
            catastrophic_risk_threshold=1.1, emergency_risk_threshold=1.1, ood_z_threshold=float("inf"),
        )
        self.device = device
        self.batch = batch
        self.context = self.policy.context_len
        self.initial_return = self.policy.validation_target_returns.get("__global__", self.policy.validation_target_return)

    def inputs(self, episodes, current):
        windows = [ep.history.window(row, self.context) for ep, row in zip(episodes, current, strict=True)]
        raw, actions, rewards, mask = [np.stack(column) for column in zip(*windows, strict=True)]
        stats = self.policy.stats
        state = (raw - stats.state_mean) / stats.state_std
        rewards = (rewards - stats.reward_mean) / stats.reward_std
        state[~mask] = 0
        rewards[~mask] = 0
        candidate = (candidate_features_from_states(raw[:, -1]) - stats.candidate_mean) / stats.candidate_std
        history = (candidate_histories_from_states(raw) - stats.candidate_history_mean) / stats.candidate_history_std
        history *= mask[:, None, :, None]
        intent = np.stack([ep.env.current_intent for ep in episodes])
        rtg = np.array([[ep.history.desired / self.policy.actor_return_scale] for ep in episodes])
        inputs = (state, actions, rewards, mask, intent, candidate, history, rtg)
        dtypes = (np.float32, np.int64, np.float32, bool, np.float32, np.float32, np.float32, np.float32)
        return tuple(torch.from_numpy(np.asarray(x, dtype=d)).to(self.device) for x, d in zip(inputs, dtypes, strict=True))

    @torch.inference_mode()
    def actions(self, episodes, current):
        actions = []
        for start in range(0, len(episodes), self.batch):
            group = episodes[start:start+self.batch]
            now = current[start:start+self.batch]
            legal = np.stack([self.policy._legal_mask(ep.obs, ep.env) for ep in group])
            if not legal.any(axis=1).all():
                raise ValueError("Empty deployment mask")
            outputs = self.policy.models[0](*self.inputs(group, now))
            logits = outputs["actor_logits"].masked_fill(~torch.from_numpy(legal).to(self.device), -torch.inf)
            best2 = torch.topk(logits, 2, dim=-1).values
            finite = torch.stack([torch.isfinite(x).flatten(1).all(1) for x in outputs.values()]).all(0)
            report = torch.stack((logits.argmax(-1), (best2[:, 0] - best2[:, 1] <= 1e-4) | ~finite), -1).cpu().numpy()
            for episode, (action, guarded) in zip(group, report, strict=True):
                if guarded:
                    # Preserve the deployed tie break and numerical fallback.
                    member = copy(self.policy)
                    member.reset(episode.spec, episode.obs, episode.info)
                    member.states = list(episode.history.states)
                    member.actions = list(episode.history.actions)
                    member.rewards = list(episode.history.rewards)
                    member.desired_return = episode.history.desired
                    action = member.act(episode.obs, episode.env)
                actions.append(int(action))
        return actions


class QoSGrid:
    """Time-weighted midpoint quadrature with all event and service edges."""

    def __init__(self, timeline, cfg):
        duration = timeline.physics.duration
        self.edges = np.unique(np.r_[np.arange(0, duration, PROTOCOL["primary_mesh_s"]),
                                    timeline.starts, timeline.physics.boundaries(), duration])
        left, right = self.edges[:-1], self.edges[1:]
        self.widths = right - left
        values, _ = timeline.physics.evaluate((left + right) / 2)
        regular = values[:, :, :3].copy()
        degraded = regular.copy()
        if cfg.handover_outage:
            degraded[:, :, 0] *= cfg.handover_outage_tput_factor
            degraded[:, :, 1] *= cfg.handover_outage_lat_factor
            degraded[:, :, 2] += cfg.handover_outage_plr_add
        self.qos = np.stack([regular, degraded])
        self.qos[..., 2] = np.clip(self.qos[..., 2], 0, 1)

    def quantiles(self, service):
        values, times = [], []
        for link, degraded, left, right in service:
            begin, end = self.edges.searchsorted([left, right])
            if self.edges[begin] != left or self.edges[end] != right:
                raise ValueError("Unaligned service edge in QoS grid")
            values.append(self.qos[int(degraded), begin:end, NETWORK_TO_ACTION[link]])
            times.append(self.widths[begin:end])
        values, times = np.concatenate(values), np.concatenate(times)
        quantiles = []
        for metric, fraction in zip(values.T, (.05, .95, .95), strict=True):
            order = np.argsort(metric)
            target = np.cumsum(times[order]).searchsorted(fraction * times.sum())
            quantiles.append(metric[order[target]])
        return quantiles


def anchor_at(history_len, count, steps=450):
    return tuple(np.linspace(history_len - 1, steps - max(HORIZONS) - 1, count, dtype=int))


def assert_fork_matches(ep, action):
    left, right = ep.branch(60), ep.branch(60)
    state = ep.env.get_flat_observation()
    for expected, actual in zip(ep.history.window(state, 60), left.history.window(state, 60), strict=True):
        np.testing.assert_array_equal(expected, actual)
    left.step(action, capture=True)
    right.step(action, capture=True)
    assert left.env.account.summary() == right.env.account.summary() and left.track == right.track
    assert left.history.rewards == right.history.rewards
    np.testing.assert_array_equal(left.env.get_flat_observation(), right.env.get_flat_observation())


def anchor_row(ep, context, scale):
    states, actions, rewards, mask = ep.history.window(ep.env.get_flat_observation(), context)
    legal = reference.RGMDICTPolicy._legal_mask(ep.obs, ep.env)
    return {
        "states": states, "past_actions": actions, "past_rewards": rewards, "attention_mask": mask,
        "intents": np.asarray(ep.env.current_intent, dtype=np.float32), "legal_masks": legal,
        "normalized_desired_returns": np.float32(ep.history.desired / scale),
        "env_seeds": ep.spec.env_seed, "anchor_steps": ep.env._step_idx,
        "outcomes": np.zeros((NUM_ACTIONS, len(HORIZONS), 10), dtype=np.float32),
    }


def counters(env):
    all_service = env.account.summary()["all"]
    return np.asarray([all_service[name] for name in ("exposure_s", "bad_s", "hard_s", "outage_s")]
                      + [env.completions])


def roll_branches(entries, actor=None):
    """Fill five candidate slots by running only actions with a positive mask."""
    branches = []
    for parent, row, grid, rule in entries:
        before = counters(parent.env)
        for action in np.flatnonzero(row["legal_masks"]):
            branch = parent.branch(len(row["attention_mask"]))
            branches.append((branch, row["outcomes"][action], grid, copy(rule), before, int(action)))
    for tick in range(max(HORIZONS)):
        active = [ep for ep, *_ in branches]
        current = [ep.env.get_flat_observation() for ep in active]
        if tick == 0:
            planned = [first for _, _, _, _, _, first in branches]
        elif actor is not None:
            planned = actor.actions(active, current)
        else:
            planned = [rule.act(ep.obs, ep.env)[0] for ep, _, _, rule, _, _ in branches]
        for (ep, _, _, _, _, _), action, state in zip(branches, planned, current, strict=True):
            _, finished = ep.step(action, state, capture=True)
            if finished and tick + 1 < max(HORIZONS):
                raise ValueError("Candidate branch stopped before the registered horizon")
        if tick + 1 in HORIZONS:
            index = HORIZONS.index(tick + 1)
            for ep, slot, grid, _, before, _ in branches:
                span, bad, hard, physical, switches = counters(ep.env) - before
                assert abs(span - (tick + 1) * PROTOCOL["decision_s"]) < 1e-6
                assert -1e-7 <= physical <= hard + 1e-7 <= bad + 2e-7 <= span + 3e-7
                returns = np.sum(np.asarray(ep.history.rewards[-tick-1:]) * DISCOUNTS[:tick+1])
                slot[index] = (returns, np.clip(1-bad/span, 0, 1), np.clip(hard/span, 0, 1), hard > 1e-7,
                               np.clip(physical/span, 0, 1), *grid.quantiles(ep.track), switches > 0, switches)


def pack(rows):
    return {name: np.stack([row[name] for row in rows]) for name in rows[0]}


def prepare_shared(argument):
    item, labels, anchors, context = argument
    timeline = build_timeline(item, labels)
    behavior = Episode.start(item, timeline)
    kind = ServiceType(item["service_type"])
    mixer = PolicyMixer([(QoSGreedyPolicy(kind), .5), (RandomPolicy(item["env_seed"]+5), .25),
                         (SNRGreedyPolicy(), .25)], seed=item["env_seed"])
    states, actions, intents, rewards = [], [], [], []
    for tick in range(450):
        state = behavior.env.get_flat_observation()
        action = mixer.act(behavior.obs, behavior.env)[0]
        intents.append(behavior.env.current_intent.copy())
        reward, done = behavior.step(action, state)
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        assert done == (tick == 449)
    payload = {"states": np.stack(states), "intents": np.stack(intents),
               "actions": np.asarray(actions, dtype=np.int8), "rewards": np.asarray(rewards, dtype=np.float32),
               "scenarios": np.asarray(item["scenario"]), "env_seeds": np.asarray(item["env_seed"])}
    parent = Episode.start(item, timeline)
    rule = HysteresisPolicy(kind, .1, qos_source="observed")
    grid = QoSGrid(timeline, parent.env.config)
    indices = anchor_at(context, anchors)
    entries = []
    for tick in range(indices[-1]+1):
        action = rule.act(parent.obs, parent.env)[0]
        if tick in indices:
            snapshot = parent.branch(context)
            if tick == indices[0]:
                assert_fork_matches(parent, action)
            row = anchor_row(snapshot, context, 1)
            row.pop("normalized_desired_returns")
            entries.append((snapshot, row, grid, rule))
        parent.step(action)
    roll_branches(entries)
    return payload, [row for _, row, _, _ in entries], timeline, grid


def prepare_environment(argument):
    item, labels = argument
    timeline = build_timeline(item, labels)
    _, cfg = simulator_config(item, PROTOCOL["duration_s"])
    return timeline, QoSGrid(timeline, cfg)


def acceptance_checks(item, labels, checkpoint, device, batch):
    timeline = build_timeline(item, labels)
    ledger = Accounting(timeline)
    network = NETWORK_LABELS[0]
    times = [(0., .7, 0), (.7, 1.0, 1), (1.0, 2.0, 0)]
    reward = sum(ledger.log(left, right, hard, hard, hard, -float(hard), 0., network)
                 for left, right, hard in times)
    np.testing.assert_allclose([ledger.summary()["all"]["outage_s"], reward], [.3, -.15], atol=1e-10)
    actor = GPUActor(checkpoint, device, batch)
    ep = Episode.start(item, timeline, actor.initial_return)
    serial = copy(actor.policy)
    serial.reset(ep.spec, ep.obs, ep.info)
    for tick in range(62):
        current = ep.env.get_flat_observation()
        state, proposed = actor.inputs([ep], [current]), actor.actions([ep], [current])[0]
        serial.states = list(ep.history.states) + [current]
        serial.actions = list(ep.history.actions)
        serial.rewards = list(ep.history.rewards)
        serial.desired_return = ep.history.desired
        for actual, expected in zip(state, serial._inputs(ep.env), strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
        serial.states.pop()
        assert proposed == serial.act(ep.obs, ep.env), f"Batch and serial chose different actions at {tick}"
        if tick == 60:
            assert_fork_matches(ep, proposed)
        ep.step(proposed, current)
    return {"short_outage_seconds": .3, "short_outage_reward": reward, "matched_policy_steps": 62,
            "fork_history_and_trajectory_match": True}


def prepare_d2(prepared, actor, anchors, env_batch, log):
    rows = []
    indices = anchor_at(actor.context, anchors)
    for start in range(0, len(prepared), env_batch):
        chunk = prepared[start:start+env_batch]
        trajectories = [Episode.start(item, timeline, actor.initial_return) for item, timeline, _ in chunk]
        entries = []
        for tick in range(indices[-1]+1):
            current = [ep.env.get_flat_observation() for ep in trajectories]
            if tick in indices:
                for ep, (_, _, grid) in zip(trajectories, chunk, strict=True):
                    snap = ep.branch(actor.context)
                    entries.append((snap, anchor_row(snap, actor.context, actor.policy.actor_return_scale), grid, None))
            if tick != indices[-1]:
                for ep, action, state in zip(trajectories, actor.actions(trajectories, current), current, strict=True):
                    ep.step(action, state)
        roll_branches(entries, actor)
        rows.extend(row for _, row, _, _ in entries)
        log(f"D2: {min(start+env_batch,len(prepared))}/{len(prepared)} environments, {len(rows)} anchors")
    return pack(rows)


def metric_rows(ep, method, seed):
    episode = ep.env.account.summary()
    weights = SCORE["weights"]
    multiple = SCORE["cost_saturation_budget_multiple"]
    cost = {name: cost_loss(row["expense"], row["budget"], multiple)
            for name, row in episode.items() if name != "all"}
    cost["all"] = sum(episode[name]["exposure_s"] * value for name, value in cost.items()) / episode["all"]["exposure_s"]
    for business, row in episode.items():
        loss = duration_losses(row["exposure_s"], row["outage_s"], row["hard_s"], row["bad_s"], row["excess_s"])
        yield {
            **row, "business": business, "business_present": 1,
            "method": method, "seed": seed, "env_seed": ep.spec.env_seed, "episode_id": ep.spec.episode_id,
            "requests": ep.env.requests, "completed_handovers": ep.env.completions, "blocked_requests": ep.env.blocks,
            "failed_handovers": ep.env.failed, "score_seconds": score({**loss, "budget_adjusted_cost": cost[business]}, weights) * row["exposure_s"],
            "available_hard_s": row["hard_s"] - row["outage_s"],
            "handover_bad_s": ep.handover_bad if business == "all" else 0.,
        }


def evaluate(prepared, method, seed, checkpoint, device, batch, log):
    actor = None if method == "TOPSIS" else GPUActor(checkpoint, device, batch)
    rows = []
    for start in range(0, len(prepared), batch):
        chunk = prepared[start:start+batch]
        episodes = [Episode.start(item, timeline, actor.initial_return if actor else 0.)
                    for item, timeline, _ in chunk]
        rules = [ContractTOPSISPolicy() for _ in episodes]
        for tick in range(450):
            current = [ep.env.get_flat_observation() for ep in episodes]
            actions = (actor.actions(episodes, current) if actor else
                       [rule.act(ep.obs, ep.env)[0] for rule, ep in zip(rules, episodes, strict=True)])
            for ep, action, state in zip(episodes, actions, current, strict=True):
                _, done = ep.step(action, state, summarize_handover=True)
                assert done == (tick == 449)
        for ep, (item, _, _) in zip(episodes, chunk, strict=True):
            rows.extend({**rec, "stratum": item["stratum"], "pulse_rate": item["pulse_rate"]}
                        for rec in metric_rows(ep, method, seed))
        log(f"{method}, seed {seed}: evaluated {min(start+batch,len(prepared))}/{len(prepared)} environments")
    return rows
