"""Shared exogenous continuous-time link model and finite numerical representation."""

import json
import random
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from project_paths import WORKSPACE


PROJECT = WORKSPACE
FORMAL = PROJECT / "formal_validation_20261006"
sys.path[:0] = [str(FORMAL), str(PROJECT), str(PROJECT / "source/TA_PDT"),
               str(PROJECT / "source/maritime_sim_V6")]

from evaluate_independent import EpisodeSpec, _config_for_spec, base_config, scenario_overrides
from handover_env import MaritimeHandoverEnv, NETWORK_LABELS


FIELDS = ("throughput_mbps", "latency_ms", "packet_loss_rate", "snr_db", "rssi_dbm", "availability")
T, L, P, SNR, RSSI, AVAILABLE = range(6)
CONDITIONS = np.array([[.97,8,.30,.88],[.85,5,.22,.93],[.70,3,.15,.97],
                       [.88,4,.30,.93],[.90,5,.50,.90]])


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def simulator_config(item, duration):
    spec = EpisodeSpec(episode_id=item["episode_id"], env_seed=item["env_seed"], traj_seed=item["traj_seed"],
                       scenario=item["scenario"], service_type=item["service_type"], traj_type=item["traj_type"],
                       initial_network=item["initial_network"], intent=tuple(item["intent"]),
                       intent_schedule=tuple((at, tuple(intent)) for at, intent in item["intent_schedule"]))
    config = _config_for_spec(base_config(duration), spec, scenario_overrides(spec.scenario))
    if "delay_scale" in item:
        for delays in config.handover_delay_steps.values():
            for target, steps in delays.items():
                scaled_steps = steps * item["delay_scale"]
                if scaled_steps != int(scaled_steps) or (steps > 0 and scaled_steps <= 0):
                    raise ValueError("Handover condition must preserve positive integral delay steps")
                delays[target] = int(scaled_steps)
    return spec, config


def environment_panel(protocol):
    old = load(FORMAL / "stage100_environment_manifest.json")["environments"]
    if "replicas_per_stratum" in protocol:
        old = [item for item in old if item["replica"] < protocol["replicas_per_stratum"]]
    business_ids = {name: i for i, name in enumerate(sorted({row["service_type"] for row in old}))}
    result = []
    for i, item in enumerate(old):
        parity = (business_ids[item["service_type"]] + item["replica"]
                  + (item["business_schedule"] == "dynamic")) % 2
        result.append({**item, "episode_id": i, "parent_episode_id": item["episode_id"],
                       "env_seed": protocol["env_seed_base"] + i, "traj_seed": protocol["traj_seed_base"] + i,
                       "pulse_rate": protocol["pulse_rates_per_link_minute"][parity]})
    assert len(result) == protocol["environments"]
    return result


class RawSampler(MaritimeHandoverEnv):
    def _get_all_true_qos(self, vessel_state, step):
        # Keep native channel and physics draws, excluding effects represented by explicit events below.
        incidents, conditions = self._incident_scheduler, self.config.dynamic_network_conditions
        try:
            self._incident_scheduler = None
            self.config.dynamic_network_conditions = False
            return super()._get_all_true_qos(vessel_state, step)
        finally:
            self._incident_scheduler = incidents
            self.config.dynamic_network_conditions = conditions


@dataclass(frozen=True)
class Incident:
    start: float
    stop: float
    ramp: float
    links: tuple
    drop: float
    factor: float
    blocked: bool


@dataclass(frozen=True)
class WeatherWindow:
    start: float
    stop: float
    link: int
    peak: float


@dataclass
class Physics:
    duration: float
    native_step: float
    raw: np.ndarray
    vessel: list
    incidents: list
    weather: list
    pulses: list
    load_intensity: float
    load_phase: float

    def boundaries(self):
        boundaries = list(np.arange(self.native_step / 2, self.duration, self.native_step))
        for event in self.incidents:
            boundaries.extend((event.start, event.start + event.ramp, event.stop - event.ramp, event.stop))
            if event.blocked:
                boundaries.extend((event.start + event.ramp / 2, event.stop - event.ramp / 2))
        for event in self.weather:
            boundaries.extend((event.start, event.stop))
            threshold = CONDITIONS[event.link, 3]
            if event.peak > threshold:
                fraction = np.arcsin(np.sqrt(threshold / event.peak)) / np.pi
                offset = fraction * (event.stop - event.start)
                boundaries.extend((event.start + offset, event.stop - offset))
        for start, stop, _ in self.pulses:
            boundaries.extend((start, stop))
        return np.asarray([t for t in boundaries if 0 <= t <= self.duration])

    def evaluate(self, times, state_times=None):
        """Numeric QoS at each time; abrupt states come from inside the chosen interval."""
        times = np.asarray(times)
        state_times = times if state_times is None else np.asarray(state_times)
        index = np.minimum((times / self.native_step).astype(int), len(self.raw) - 2)
        frac = (times / self.native_step - index)[:, None, None]
        q = self.raw[index] + frac * (self.raw[index + 1] - self.raw[index])
        nearest = np.minimum((state_times / self.native_step + .5).astype(int), len(self.raw) - 1)
        q[:, :, AVAILABLE] = self.raw[nearest, :, AVAILABLE]
        for event in self.incidents:
            alpha = np.clip(np.minimum(times - event.start, event.stop - times) / event.ramp, 0, 1)
            inside = ((state_times >= event.start + event.ramp / 2)
                      & (state_times < event.stop - event.ramp / 2))
            for link in event.links:
                q[:, link, SNR] -= event.drop * alpha
                q[:, link, T] *= 1 - (1 - event.factor) * alpha
                q[:, link, P] += np.maximum(0, 5-q[:, link, SNR]) * .02 * alpha
                if event.blocked:
                    q[inside, link, AVAILABLE] = 0
        ns = np.arange(len(NETWORK_LABELS))
        background = np.clip((.5 + .5*np.sin(2*np.pi*times[:, None]/(240+55*ns)
                                              + self.load_phase + ns)) * .20 * self.load_intensity, 0, .4)
        strength = np.zeros_like(background)
        for event in self.weather:
            fraction = np.clip((times - event.start)/(event.stop-event.start), 0, 1)
            power = np.where((times >= event.start) & (times < event.stop),
                             event.peak * np.sin(np.pi * fraction)**2, 0)
            strength[:, event.link] = np.maximum(strength[:, event.link], power)
            threshold = CONDITIONS[event.link, 3]
            if event.peak > threshold:
                offset = np.arcsin(np.sqrt(threshold/event.peak))/np.pi*(event.stop-event.start)
                q[(state_times >= event.start+offset) & (state_times < event.stop-offset), event.link, AVAILABLE] = 0
        strength = np.clip(strength, 0, 1.5)
        combined = np.clip(background + strength, 0, 1.5)
        interference = np.clip(.1 * background + strength, 0, 1.5)
        q[:, :, T] *= np.maximum(.01, 1 - combined*CONDITIONS[:, 0])
        q[:, :, L] *= 1 + combined*CONDITIONS[:, 1]
        # Preserve the crossing of the saturation level for event accounting.
        q[:, :, P] += interference*CONDITIONS[:, 2]
        q[:, :, SNR] -= 8 * interference
        q[:, :, RSSI] -= 5 * interference
        for start, stop, link in self.pulses:
            affected = (state_times >= start) & (state_times < stop)
            q[affected, link, :] = (0, 5000, 1, -40, -170, 0)
        return q, strength


def build_physics(item, protocol):
    _, config = simulator_config(item, protocol["duration_s"])
    config.step_s = protocol["native_physics_s"]
    native = RawSampler(config)
    native.reset()
    spacing = config.step_s
    full = config.episode_duration_s
    snapshots = [native._vessel_state]
    raw = [native.true_qos]
    old_random, old_numpy = random.getstate(), np.random.get_state()
    random.setstate(native._physics_python_rng_state)
    np.random.set_state(native._physics_numpy_rng_state)
    try:
        for step in range(1, config.num_steps + 1):
            vessel = native._simulator.step()
            snapshots.append(vessel)
            raw.append(native._get_all_true_qos(vessel, step))
    finally:
        random.setstate(old_random)
        np.random.set_state(old_numpy)
    raw = np.asarray([[[snapshot[link][field] for field in FIELDS] for link in NETWORK_LABELS] for snapshot in raw])
    phase_rng = np.random.default_rng([protocol["phase_seed"], item["env_seed"]])
    incidents = []
    if native._incident_scheduler is not None:
        for step, group in native._incident_scheduler._events.items():
            start = step * spacing + phase_rng.uniform(0, spacing)
            for _, links, params in group:
                seconds = params["duration"] * spacing
                incidents.append(Incident(start, start+seconds, min(4., seconds/3),
                                          tuple(NETWORK_LABELS.index(link) for link in links),
                                          params["snr_drop_db"], params["tput_factor"], params["avail"] is not None))
    weather = []
    phases = {}
    for link, events in native._network_condition_schedule.items():
        for order, event in enumerate(events):
            start, stop = event["start"]*spacing, event["end"]*spacing
            kind = event.get("kind", "local")
            key = (kind, start, stop) if kind == "weather_front" else (link, order)
            if key not in phases:
                phases[key] = min(phase_rng.uniform(0, spacing), full-stop)
            offset = phases[key]
            weather.append(WeatherWindow(start+offset, stop+offset, NETWORK_LABELS.index(link), event["severity"]))
    pulses = []
    for link in range(len(NETWORK_LABELS)):
        rng = np.random.default_rng([protocol["pulse_seed"], item["env_seed"], link])
        count = rng.poisson(item["pulse_rate"] * full / 60)
        for start, length in zip(rng.uniform(0, full, count), rng.choice(protocol["pulse_durations_s"], count), strict=True):
            pulses.append((float(start), min(full, float(start+length)), link))
    phase = item["env_seed"]*.017 + item["traj_seed"]*.003
    return Physics(full, spacing, raw, snapshots, incidents, weather, pulses,
                   config.network_condition_intensity, phase)
