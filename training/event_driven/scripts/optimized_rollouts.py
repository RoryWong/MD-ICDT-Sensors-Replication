"""Faster rollouts with the existing event-time decision and reward contract."""

import numpy as np

from event_data import (
    ContractTOPSISPolicy, Episode, EventEnvironment, GPUActor, History, NETWORK_TO_ACTION,
    PROTOCOL, Timeline, anchor_at, anchor_row, metric_rows, pack,
    prepare_environment, roll_branches, simulator_config,
)
from engine import EPS


class BlockTimeline(Timeline):
    """Index integral-preserving service runs for full decision windows."""

    def __init__(self, timeline):
        self.__dict__.update(timeline.__dict__)
        count = int(round(self.physics.duration / self.decision_s))
        self.blocks = [[self._blocks(series, count) for series in group] for group in self.series]

    def _blocks(self, series, count):
        # Original series include the decision and service boundaries. Keep the
        # exact clipping path for any series without those decision boundaries.
        step = np.floor(series[:, :2].mean(axis=1) / self.decision_s).astype(int)
        left_edge = step * self.decision_s
        right_edge = left_edge + self.decision_s
        if (np.any((step < 0) | (step >= count))
                or np.any(series[:, 0] < left_edge - EPS)
                or np.any(series[:, 1] > right_edge + EPS)):
            return None
        segments = series.copy()
        segments[:, 0] = np.maximum(segments[:, 0], left_edge)
        segments[:, 1] = np.minimum(segments[:, 1], right_edge)
        valid = segments[:, 1] > segments[:, 0] + EPS
        step, segments = step[valid], segments[valid]
        result = [[] for _ in range(count)]
        if not len(segments):
            return tuple(map(tuple, result))
        service = self.starts.searchsorted(segments[:, :2].mean(axis=1), side="right")
        starts, ends = segments[:, 0], segments[:, 1]
        previous_break = ((step[1:] != step[:-1]) | (service[1:] != service[:-1])
                          | (starts[1:] != ends[:-1])
                          | np.any(segments[1:, 2:5] != segments[:-1, 2:5], axis=1))
        begin = np.r_[0, np.flatnonzero(previous_break) + 1]
        finish = np.r_[begin[1:] - 1, len(segments) - 1]
        duration = (ends - starts)[:, None]
        integral = np.add.reduceat(segments[:, 5:] * duration, begin, axis=0)
        # Accounting's continuity primitive telescopes within each run.
        # Use time-weighted reward densities to preserve the original integral.
        average = integral / (ends[finish] - starts[begin])[:, None]
        runs = np.column_stack((starts[begin], ends[finish], segments[begin, 2:5], average))
        for tick, run in zip(step[begin], runs.tolist(), strict=True):
            result[tick].append(tuple(run))
        return tuple(map(tuple, result))

    def parts(self, network, degraded, start, stop):
        tick = round(start / self.decision_s)
        blocks = self.blocks[NETWORK_TO_ACTION[network]][int(degraded)]
        if (blocks is not None and 0 <= tick < len(blocks)
                and start == tick * self.decision_s and stop == (tick + 1) * self.decision_s):
            return blocks[tick]
        return super().parts(network, degraded, start, stop)


class BufferedEventEnvironment(EventEnvironment):
    """Reuse the post-step telemetry observation and unchanged intent state."""

    def reset(self, **kwargs):
        self._next_intent_step = 0
        obs, info = super().reset(**kwargs)
        self._latest_observation = obs
        self._flat_observation = None
        return obs, info

    def step(self, action):
        result = super().step(action)
        self._latest_observation = result[0]
        self._flat_observation = None
        return result

    def _activate_intent_for_step(self, step):
        if step >= self._next_intent_step:
            super()._activate_intent_for_step(step)
            self._next_intent_step = next(
                (int(at) for at, _ in (self.config.intent_schedule or []) if int(at) > step),
                self.config.num_steps + 1,
            )
        else:
            self._intent_changed_this_step = False

    def get_flat_observation(self):
        if self._flat_observation is None:
            obs = self._latest_observation
            names = (
                "env_features", "observed_qos", "measurement_age", "measurement_mask",
                "current_network", "previous_action", "dwell_steps", "is_handover",
                "handover_remaining",
            )
            parts = [obs[name].ravel() for name in names]
            parts.append(obs["service_gap_s"].ravel() / 120.)
            self._flat_observation = np.concatenate(parts).astype(np.float32, copy=False)
        return self._flat_observation


class OptimizedEpisode(Episode):
    @classmethod
    def start(cls, item, timeline, initial_return=0.0):
        spec, config = simulator_config(item, PROTOCOL["duration_s"])
        env = BufferedEventEnvironment(config, timeline)
        obs, info = env.reset()
        return cls(spec, env, obs, info, History(initial_return))


class OptimizedActor(GPUActor):
    """Use the deployed action directly when the legal mask has one action."""

    def actions(self, episodes, current):
        result = [None] * len(episodes)
        pending = []
        for index, episode in enumerate(episodes):
            legal = np.flatnonzero(self.policy._legal_mask(episode.obs, episode.env))
            if len(legal) == 1:
                result[index] = int(legal[0])
            else:
                pending.append(index)
        choices = super().actions([episodes[i] for i in pending], [current[i] for i in pending])
        for index, choice in zip(pending, choices, strict=True):
            result[index] = choice
        return result


def prepare_optimized(argument):
    timeline, grid = prepare_environment(argument)
    return BlockTimeline(timeline), grid


def prepare_d2_optimized(prepared, actor, anchors, env_batch, log):
    rows = []
    indices = anchor_at(actor.context, anchors)
    for start in range(0, len(prepared), env_batch):
        chunk = prepared[start:start + env_batch]
        trajectories = [OptimizedEpisode.start(item, timeline, actor.initial_return)
                        for item, timeline, _ in chunk]
        entries = []
        for tick in range(indices[-1] + 1):
            current = [ep.env.get_flat_observation() for ep in trajectories]
            if tick in indices:
                for ep, (_, _, grid) in zip(trajectories, chunk, strict=True):
                    snap = ep.branch(actor.context)
                    row = anchor_row(snap, actor.context, actor.policy.actor_return_scale)
                    entries.append((snap, row, grid, None))
            if tick != indices[-1]:
                for ep, action, state in zip(trajectories, actor.actions(trajectories, current),
                                             current, strict=True):
                    ep.step(action, state)
        roll_branches(entries, actor)
        rows.extend(row for _, row, _, _ in entries)
        log(f"D2 optimized: {min(start + env_batch, len(prepared))}/{len(prepared)} environments, {len(rows)} anchors")
    return pack(rows)


def fast_evaluate(prepared, method, seed, checkpoint, device, batch, log):
    actor = None if method == "TOPSIS" else OptimizedActor(checkpoint, device, batch)
    rows = []
    steps = int(round(PROTOCOL["duration_s"] / PROTOCOL["decision_s"]))
    for start in range(0, len(prepared), batch):
        chunk = prepared[start:start + batch]
        episodes = [OptimizedEpisode.start(item, timeline, actor.initial_return if actor else 0.)
                    for item, timeline, _ in chunk]
        rules = [ContractTOPSISPolicy() for _ in episodes] if actor is None else ()
        for tick in range(steps):
            current = [ep.env.get_flat_observation() for ep in episodes]
            actions = (actor.actions(episodes, current) if actor else
                       [rule.act(ep.obs, ep.env)[0] for rule, ep in zip(rules, episodes, strict=True)])
            for ep, action, state in zip(episodes, actions, current, strict=True):
                _, done = ep.step(action, state, summarize_handover=True)
                assert done == (tick == steps - 1)
        for ep, (item, _, _) in zip(episodes, chunk, strict=True):
            rows.extend({**rec, "stratum": item["stratum"], "pulse_rate": item["pulse_rate"]}
                        for rec in metric_rows(ep, method, seed))
        log(f"{method}, seed {seed}: evaluated {min(start + batch, len(prepared))}/{len(prepared)} environments")
    return rows
