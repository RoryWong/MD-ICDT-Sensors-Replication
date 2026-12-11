"""Summarize all paired methods and the actual exposure of each business."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
MD = "RG-MD-ICDT"
METRICS = {
    "physical_availability_pct": ("outage_s", "exposure_s", -100, 100),
    "qos_satisfaction_pct": ("bad_s", "exposure_s", -100, 100),
    "hard_violation_pct": ("hard_s", "exposure_s", 100, 0),
    "physical_events_per_hour": ("physical_events", "exposure_s", 3600, 0),
    "exceed_events_per_hour": ("exceed_events", "exposure_s", 3600, 0),
    "excess_time_pct": ("excess_s", "exposure_s", 100, 0),
    "mean_longest_outage_s": ("longest_outage_s", "business_present", 1, 0),
    "mean_longest_service_failure_s": ("max_failure_s", "business_present", 1, 0),
    "expense_per_hour": ("expense", "exposure_s", 3600, 0),
    "mean_v4_score_per_decision": ("score", "exposure_s", 2, 0),
}
EPISODE_METRICS = {
    "v4_episode_score": ("score", "business_present", 1, 0),
    "v3_feedback_return": ("v3_feedback_return", "business_present", 1, 0),
    "requested_switches": ("requests", "business_present", 1, 0),
    "completed_handovers": ("completed_handovers", "business_present", 1, 0),
    "blocked_requests": ("blocked_requests", "business_present", 1, 0),
    "failed_handovers": ("failed_handovers", "business_present", 1, 0),
}
FALLBACK_METRICS = {f"{reason}_fallback_pct": (f"{reason}_fallback_count", "policy_steps_count", 100, 0)
                    for reason in ("risk", "ood", "invalid")}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_rows(results, manifest, complete, protocol):
    rows = []
    cases = set()
    panel = {row["env_seed"]: row for row in manifest["panel"]}
    for name in complete["chunks"]:
        path = results / "cells" / name
        if "chunk_sha256" in complete and hashlib.sha256(path.read_bytes()).hexdigest() != complete["chunk_sha256"][name]:
            raise ValueError(f"Trajectory chunk differs from manifest: {path}")
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            chunk = json.load(handle)
        method, seed = chunk["method"], chunk["seed"]
        for episode in chunk["records"]:
            key = (episode["env_seed"], method, seed)
            assert key not in cases
            cases.add(key)
            assert len(episode["decisions"]) == protocol["duration_s"]/protocol["decision_s"]
            base = {k: episode[k] for k in ("episode_id", "env_seed", "stratum", "pulse_rate",
                    "requests", "completed_handovers", "blocked_requests", "failed_handovers", "v3_feedback_return")}
            item = panel[episode["env_seed"]]
            for name in ("episode_id", "stratum", "pulse_rate"):
                if item[name] != episode[name]:
                    raise ValueError(f"Unexpected environment metadata: {key}")
            base.update({name: item[name] for name in ("traj_seed", "scenario", "service_type", "business_schedule")})
            if "policy_steps" in episode:
                audits = episode["policy_steps"]
                assert len(audits) == len(episode["decisions"])
                base["policy_steps_count"] = len(audits)
                for reason in ("risk", "ood", "invalid"):
                    base[f"{reason}_fallback_count"] = sum(step["fallback"] == reason for step in audits)
            for business, data in episode["businesses"].items():
                assert 0 <= data["outage_s"] <= data["bad_s"]+1e-6 <= data["exposure_s"]+2e-6
                assert data["excess_s"] <= data["bad_s"]+1e-6
                rows.append({**base, "method": method, "seed": seed, "business": business,
                             **data, "business_present": 1})
    expected = {(row["env_seed"], method, seed) for row in manifest["panel"]
                for method in protocol["methods"] for seed in ([0] if method == "TOPSIS" else protocol["seeds"])}
    assert cases == expected and len(cases) == complete["episodes"]
    assert complete["decision_steps"] == len(cases) * protocol["duration_s"]/protocol["decision_s"]
    frame = pd.DataFrame(rows)
    totals = frame[frame.business == "all"]
    assert np.allclose(totals.exposure_s, protocol["duration_s"], atol=1e-6, rtol=0)
    if not manifest.get("smoke", False) and "suite" not in protocol:
        assert frame.business.nunique() == 6
    return frame


class StratifiedDraws:
    def __init__(self, environments, protocol, seed_offset):
        self.environments = environments.sort_values("env_seed").reset_index(drop=True)
        self.methods = protocol["methods"]
        self.seeds = {method: [0] if method == "TOPSIS" else protocol["seeds"] for method in self.methods}
        draws = protocol["bootstrap_draws"]
        rng = np.random.default_rng(protocol["bootstrap_seed"]+seed_offset)
        self.env_weights = np.zeros((draws, len(environments)))
        self.point_weights = np.zeros(len(environments))
        for _, group in self.environments.groupby("stratum", sort=True):
            indices = group.index.to_numpy()
            selection = rng.choice(indices, (draws, len(indices)))
            np.add.at(self.env_weights, (np.arange(draws)[:, None], selection), 1/len(indices))
            self.point_weights[indices] = 1/len(indices)
        groups = protocol.get("seed_groups", {})
        group_draws = {}
        self.model_draws = {}
        for method, seeds in self.seeds.items():
            key = (groups.get(method, method), tuple(seeds))
            if key not in group_draws:
                group_draws[key] = rng.integers(0, len(seeds), size=(draws, len(seeds)))
            self.model_draws[method] = group_draws[key]

    def matrix(self, frame, method, key):
        subset = frame.loc[frame.method == method, ["env_seed", "seed", key]]
        pivot = subset.pivot(index="env_seed", columns="seed", values=key)
        return pivot.reindex(index=self.environments.env_seed, columns=self.seeds[method]).fillna(0).to_numpy()

    def estimate(self, frame, spec):
        numerator, denominator, factor, offset = spec
        common_exposure = self.matrix(frame, self.methods[0], denominator)[:, 0]
        div = np.sum(self.point_weights*common_exposure)
        boot_div = np.einsum("ij,j->i", self.env_weights, common_exposure)
        assert div > 0 and np.all(boot_div > 0)
        response = {}
        for method in self.methods:
            observed_exposure = self.matrix(frame, method, denominator)
            assert np.allclose(observed_exposure, common_exposure[:, None], rtol=0, atol=1e-6)
            counts = self.matrix(frame, method, numerator)
            mean = np.sum(self.point_weights*counts.mean(axis=1))/div
            resampled_by_seed = np.einsum("ij,jk->ik", self.env_weights, counts)
            selected = np.take_along_axis(resampled_by_seed, self.model_draws[method], axis=1)
            response[method] = (offset+factor*mean, offset+factor*selected.mean(axis=1)/boot_div)
        return response


def make_tables(frame, protocol, metrics=None, episode_metrics=None):
    metrics = METRICS if metrics is None else metrics
    episode_metrics = EPISODE_METRICS if episode_metrics is None else episode_metrics
    mean_rows, differences = [], []
    panels = [("weighted_mix", frame)]
    panels.extend((f"rate_{rate}", frame[frame.pulse_rate == rate]) for rate in protocol["pulse_rates_per_link_minute"]
                  if (frame.pulse_rate == rate).any())
    for panel_id, (panel_name, rows) in enumerate(panels):
        env = rows[["env_seed", "stratum"]].drop_duplicates()
        sampler = StratifiedDraws(env, protocol, panel_id)
        for business, business_rows in rows.groupby("business", sort=True):
            definitions = metrics | episode_metrics if business == "all" else metrics
            for metric, definition in definitions.items():
                estimate = sampler.estimate(business_rows, definition)
                for method, (mean, draws) in estimate.items():
                    bounds = (None, None) if protocol.get("descriptive_only") else np.quantile(draws, [.025, .975])
                    identity = {"panel": panel_name, "business": business, "metric": metric,
                                "environments": len(env)}
                    mean_rows.append({**identity, "method": method, "mean": mean,
                                      "descriptive_95_low": bounds[0], "descriptive_95_high": bounds[1]})
                    if method != MD:
                        md, md_draws = estimate[MD]
                        adjustment = protocol.get("primary_intervals", {}).get(method, {})
                        level = adjustment.get(metric, .95) if panel_name == "weighted_mix" and business == "all" else .95
                        alpha = (1-level)/2
                        low, high = ((None, None) if protocol.get("descriptive_only")
                                     else np.quantile(md_draws-draws, [alpha, 1-alpha]))
                        differences.append({**identity, "baseline": method, "md_icdt": md,
                                            "baseline_mean": mean, "md_minus_baseline": md-mean,
                                            "interval_level": None if protocol.get("descriptive_only") else level,
                                            "interval_low": low, "interval_high": high,
                                            "descriptive_95_low": low if level == .95 else None,
                                            "descriptive_95_high": high if level == .95 else None})
    return pd.DataFrame(mean_rows), pd.DataFrame(differences)


def main():
    import sys

    sys.path.insert(0, str(HERE.parent))
    from project_paths import STANDALONE_OUTPUT

    root = STANDALONE_OUTPUT / "results"
    manifest = read(root / "manifest.json")
    engine = read(root / "resolution_gate.json")
    complete = read(root / "complete.json")
    protocol = read(HERE / "protocol.json")
    assert engine["passed"]
    frame = load_rows(root, manifest, complete, protocol)
    means, differences = make_tables(frame, protocol)
    exposure = (frame.loc[frame.method == "TOPSIS"].groupby(["pulse_rate", "business"], sort=True)
                .agg(environments=("env_seed", "size"), total_exposure_s=("exposure_s", "sum")).reset_index())
    products = {"per_episode_business.csv.gz": frame, "means.csv": means,
                "paired_contrasts.csv": differences, "exposure.csv": exposure}
    for name, table in products.items():
        table.to_csv(root / name, index=False, float_format="%.9f")
    integrity = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in products}
    (root / "analysis_complete.json").write_text(json.dumps({"episodes": complete["episodes"],
        "decision_steps": complete["decision_steps"], "per_episode_business_rows": len(frame),
        "paired_contrasts": len(differences), "sha256": integrity}, indent=2)+"\n", encoding="utf-8")
    print(f"Validated {complete['episodes']} episodes; wrote {len(differences)} paired contrasts.", flush=True)


if __name__ == "__main__":
    main()
