"""Two-second decisions over an independently timed simulation and telemetry clock."""

from collections import defaultdict
from dataclasses import dataclass
from math import ceil, floor

import numpy as np

from physics import FIELDS, T, L, P, AVAILABLE, NETWORK_LABELS, MaritimeHandoverEnv, simulator_config
from handover_env import ACTION_TO_NETWORK, NETWORK_TO_ACTION
from reward_function import RewardCalculator


PHYSICAL, BAD, HARD, V3, V4 = range(2, 7)
EPS = 1e-10


@dataclass
class Service:
    name: str
    calculator: RewardCalculator

    @property
    def limit(self):
        return round(self.calculator.requirements["max_gap_s"], 6)


def evaluate_segments(edges, left, right, calc, network):
    """Split a piecewise affine link at physical, QoS and utility breakpoints."""
    req = calc.requirements
    limits = {
        T: [0, req["min_throughput_mbps"], req["hard_min_throughput"]],
        L: [req["max_latency_ms"], 2*req["max_latency_ms"], req["hard_max_latency"]],
        P: [req["max_packet_loss"], 2*req["max_packet_loss"], req["hard_max_loss"], 1],
    }
    delta = right - left
    cuts = [np.zeros(len(left)), np.ones(len(left))]
    for field, thresholds in limits.items():
        for value in thresholds:
            fraction = np.divide(value-left[:, field], delta[:, field],
                                 out=np.ones(len(left)), where=delta[:, field] != 0)
            cuts.append(np.clip(fraction, 0, 1))
    cuts = np.sort(np.column_stack(cuts), axis=1)
    inside = np.diff(cuts, axis=1) * np.diff(edges)[:, None] > EPS
    index, piece = np.nonzero(inside)
    fraction = (cuts[index, piece]+cuts[index, piece+1])/2
    q = left[index] + delta[index]*fraction[:, None]
    t, l, p = q[:, T], q[:, L], np.clip(q[:, P], 0, 1)
    available = q[:, AVAILABLE] > .5
    hard = ~available | (t < req["hard_min_throughput"]) | (l > req["hard_max_latency"]) | (p > req["hard_max_loss"])
    passed = available & (t >= req["min_throughput_mbps"]) & (l <= req["max_latency_ms"]) & (p <= req["max_packet_loss"])
    physical = ~available | (t <= 0) | (p >= 1)
    weights = np.array([calc.weights[key] for key in ("throughput", "latency", "packet_loss")])
    weights = weights / weights.sum() if weights.sum() > 1e-12 else np.full(3, 1/3)
    lr, pr = l/req["max_latency_ms"], p/req["max_packet_loss"]
    tq = np.clip(t/req["min_throughput_mbps"], 0, 1)
    lq = np.maximum(0, np.where(lr <= 1, 1-.3*lr, .7*(2-lr)))
    pq = np.maximum(0, np.where(pr <= 1, 1-.5*pr, .5*(2-pr)))
    utility = tq*weights[0] + lq*weights[1] + pq*weights[2]
    cost, budget, w = calc.NETWORK_COST[network], req["budget_rate"], calc.weights["cost"]
    pass_v3 = .25+.50*utility+.25*w*(1-min(cost/budget, 1))-.05*w*max(0, cost-budget)
    pass_v4 = .75+np.clip(w*(1-cost/budget), -w, w)
    common = np.where(hard, -.75+.20*utility, -.50+.40*utility)
    reward3 = np.where(~available, -1, np.where(hard, common, np.where(passed, pass_v3, common)))
    reward4 = np.where(~available, -1, np.where(hard, common, np.where(passed, pass_v4, common)))
    width = edges[index+1]-edges[index]
    starts = edges[index] + cuts[index, piece]*width
    ends = edges[index] + cuts[index, piece+1]*width
    return np.column_stack((starts, ends, physical, ~passed, hard, reward3, reward4))


class Timeline:
    def __init__(self, physics, item, business_by_intent, protocol, mesh):
        self.physics = physics
        self.decision_s = protocol["decision_s"]
        self.telemetry_s = 2.0
        schedule = [(i*self.decision_s, Service(business_by_intent[tuple(intent)],
                    RewardCalculator(intent_vector=intent))) for i, intent in item["intent_schedule"]]
        self.starts = np.array([at for at, _ in schedule])
        self.services = [service for _, service in schedule]
        uniform = np.arange(0, physics.duration, mesh)
        windows = np.arange(0, physics.duration+self.decision_s, self.decision_s)
        edges = np.unique(np.concatenate((uniform, windows, self.starts, physics.boundaries(), [physics.duration])))
        mid = (edges[:-1]+edges[1:])/2
        left, _ = physics.evaluate(edges[:-1], mid)
        right, _ = physics.evaluate(edges[1:], mid)
        _, config = simulator_config(item, physics.duration)
        links = len(NETWORK_LABELS)
        self.profiles = [[[] for _ in range(2)] for _ in range(links)]
        for i, service in enumerate(self.services):
            a = np.searchsorted(edges, self.starts[i])
            b = np.searchsorted(edges, self.starts[i+1]) if i+1 < len(self.services) else len(edges)-1
            for link, name in enumerate(NETWORK_LABELS):
                lo, hi = left[a:b, link, :], right[a:b, link, :]
                for degraded in (False, True):
                    if degraded and config.handover_outage:
                        lo, hi = lo.copy(), hi.copy()
                        for q in (lo, hi):
                            q[:, T] *= config.handover_outage_tput_factor
                            q[:, L] *= config.handover_outage_lat_factor
                            # Keep the value unclipped until its exact PLR=1 crossing.
                            q[:, P] += config.handover_outage_plr_add
                    profile = evaluate_segments(edges[a:b+1], lo, hi, service.calculator, name)
                    self.profiles[link][int(degraded)].append(profile)
        self.series = [[np.concatenate(seq) for seq in link] for link in self.profiles]
        self.profiles = None
        # Decision and transport snapshots come from the same independent event timeline.
        self.ticks = np.arange(0, physics.duration+self.telemetry_s, self.telemetry_s)
        q, self.strength = physics.evaluate(self.ticks)
        q[:, :, P] = np.clip(q[:, :, P], 0, 1)
        self.snapshots = [{name: dict(zip(FIELDS, q[i, link], strict=True))
                           for link, name in enumerate(NETWORK_LABELS)} for i in range(len(q))]

    def service_index(self, time):
        return int(np.searchsorted(self.starts, time, side="right")-1)

    def parts(self, network, degraded, start, stop):
        series = self.series[NETWORK_TO_ACTION[network]][int(degraded)]
        first = int(np.searchsorted(series[:, 1], start+EPS, side="right"))
        last = int(np.searchsorted(series[:, 0], stop-EPS, side="left"))
        for left, right, physical, bad, hard, reward3, reward4 in series[first:last]:
            a, b = max(start, left), min(stop, right)
            if b > a+EPS:
                yield a, b, physical, bad, hard, reward3, reward4


def continuity_primitive(gap, limit, reference_s):
    scale = max(limit, reference_s)
    excess = max(0, gap-limit)
    return .10*(min(excess, scale)**2/(2*scale)+max(0, excess-scale))


def service_counters():
    return dict(exposure_s=0., outage_s=0., bad_s=0., hard_s=0., exceed_events=0,
                excess_s=0., physical_events=0, longest_outage_s=0., max_failure_s=0.,
                expense=0., budget=0., score=0.)


class Accounting:
    def __init__(self, timeline):
        self.timeline = timeline
        self.per_business = defaultdict(service_counters)
        self.current_service = None
        self.gap = self.physical_gap = self.business_physical_gap = 0.
        self.physical_events = 0
        self.longest_outage = self.longest_failure = 0.
        self.step_v4 = 0.

    def log(self, start, stop, physical, bad, hard, reward3, reward4, network):
        service = self.timeline.services[self.timeline.service_index((start+stop)/2)]
        if service is not self.current_service:
            self.gap = self.business_physical_gap = 0.
            self.current_service = service
        counts = self.per_business[service.name]
        seconds = stop-start
        limit = service.limit
        if bad:
            old = self.gap
            self.gap += seconds
            counts["exceed_events"] += int(old <= limit+EPS < self.gap)
            counts["excess_s"] += max(0., self.gap-limit)-max(0., old-limit)
            counts["max_failure_s"] = max(counts["max_failure_s"], self.gap)
            self.longest_failure = max(self.longest_failure, self.gap)
            penalty = (continuity_primitive(self.gap, limit, self.timeline.decision_s)
                       - continuity_primitive(old, limit, self.timeline.decision_s))
        else:
            self.gap, penalty = 0., 0.
        if physical:
            self.physical_events += int(self.physical_gap <= EPS)
            counts["physical_events"] += int(self.business_physical_gap <= EPS)
            self.physical_gap += seconds
            self.business_physical_gap += seconds
            self.longest_outage = max(self.longest_outage, self.physical_gap)
            counts["longest_outage_s"] = max(counts["longest_outage_s"], self.business_physical_gap)
        else:
            self.physical_gap = self.business_physical_gap = 0.
        counts["exposure_s"] += seconds
        counts["outage_s"] += seconds*physical
        counts["bad_s"] += seconds*bad
        counts["hard_s"] += seconds*hard
        counts["expense"] += seconds/60*service.calculator.NETWORK_COST[network]
        counts["budget"] += seconds/60*service.calculator.requirements["budget_rate"]
        score = (reward4*seconds-penalty)/self.timeline.decision_s
        counts["score"] += score
        self.step_v4 += score
        return (reward3*seconds-penalty)/self.timeline.decision_s

    def summary(self):
        overall = {key: sum(row[key] for row in self.per_business.values()) for key in service_counters()}
        overall.update(physical_events=self.physical_events, longest_outage_s=self.longest_outage,
                       max_failure_s=self.longest_failure)
        return {"all": overall, **self.per_business}


class EventEnvironment(MaritimeHandoverEnv):
    """Prepare the target while the source remains the sole payload link."""

    def __init__(self, config, timeline):
        super().__init__(config)
        self.timeline = timeline
        self.account = Accounting(timeline)
        self.connected_since = 0.
        self.handover_end = None
        self.requests = self.completions = self.blocks = self.failed = 0
        self.establishment_attempts = self.establishment_failures = 0
        self.last_service = []

    def _get_all_true_qos(self, vessel_state, step):
        return self.timeline.snapshots[step]

    def _telemetry(self, now):
        index = round(now/self.timeline.telemetry_s)
        assert abs(index*self.timeline.telemetry_s-now) < EPS
        self._true_qos = self.timeline.snapshots[index]
        self._network_condition_state = {name: {"event_strength": self.timeline.strength[index, k]}
                                         for k, name in enumerate(NETWORK_LABELS)}
        self._update_measurements(index)

    def reset(self, **kwargs):
        super().reset(**kwargs)
        self._time_s = 0.
        self._vessel_state = self.timeline.physics.vessel[0]
        assert self._current_network is not None, "The experiment requires a service link at time zero"
        return self._build_observation(), self._build_info()

    def _establish_target(self):
        target, at = self._handover_target, self.handover_end
        qualities, _ = self.timeline.physics.evaluate(np.array([at]))
        qos = qualities[0, NETWORK_TO_ACTION[target]]
        available = qos[AVAILABLE] > .5 and qos[AVAILABLE] >= self.config.availability_threshold
        if available and qos[T] > 0 and qos[P] < 1:
            self.connected_since = at
            self._current_network = target
            self.completions += 1
        else:
            self.failed += 1
            self.establishment_failures += 1
        self._handover_target = self.handover_end = None

    def step(self, action):
        cfg = self.config
        start = self._step_idx * self.timeline.decision_s
        stop = start+self.timeline.decision_s
        requested = ACTION_TO_NETWORK[int(action)]
        switch = requested != self._current_network
        self.requests += int(switch)
        charge = 0.
        if self.handover_end is None and switch:
            if (start-self.connected_since+EPS < cfg.min_dwell_steps*cfg.step_s
                    or self._true_qos[requested]["availability"] < cfg.availability_threshold):
                self.blocks += 1
            else:
                charge = cfg.lambda_handover
                if self._failure_tape[self._step_idx, int(action)] < cfg.handover_failure_prob:
                    self.failed += 1
                else:
                    duration = cfg.handover_delay_steps[self._current_network][requested]*cfg.step_s
                    if duration <= 0:
                        raise ValueError("A switch to another link needs a positive establishment duration")
                    self.establishment_attempts += 1
                    self.handover_end = start+duration
                    self._handover_target = requested
        reward = 0.
        self.account.step_v4 = 0.
        self.last_service = []
        def consume(network, left, right):
            self.last_service.append((network, False, left, right))
            return sum(self.account.log(*part, network) for part in self.timeline.parts(network, False, left, right))

        cursor = start
        if self.handover_end is not None:
            cursor = min(stop, self.handover_end)
            reward += consume(self._current_network, start, cursor)
            if self.handover_end <= stop+EPS:
                self._establish_target()
        if cursor < stop-EPS:
            reward += consume(self._current_network, cursor, stop)
        score_before_charge = self.account.step_v4
        self.last_switch_charge = charge
        discounted = float(np.clip(score_before_charge-charge, -1, 1))
        self.account.per_business[self.timeline.services[self.timeline.service_index(start)].name]["score"] += (
            discounted-score_before_charge)
        self._service_gap_s = self.account.gap
        self._previous_action = int(action)
        self._executed_action = NETWORK_TO_ACTION[self._current_network]
        self._step_idx += 1
        self._time_s = stop
        self._activate_intent_for_step(self._step_idx)
        self._dwell_steps = floor((stop-self.connected_since+EPS)/self.timeline.decision_s)
        self._handover_remaining_steps = (0 if self.handover_end is None else
                                          ceil((self.handover_end-stop-EPS)/self.timeline.decision_s))
        self._vessel_state = self.timeline.physics.vessel[round(stop/self.timeline.physics.native_step)]
        truncated = stop >= self.timeline.physics.duration-EPS
        if not truncated:
            self._telemetry(stop)
        return self._build_observation(), float(np.clip(reward-charge, -1, 1)), False, truncated, {
            "requested_action": int(action), "current_network_after": self._current_network,
            "handover_preparation_s": cursor-start,
        }
