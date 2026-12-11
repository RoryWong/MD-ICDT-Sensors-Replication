"""Compare the existing and proposed scores on the same closed-loop trajectories."""

import argparse
import hashlib
import json
import sys
from math import isclose
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scoring.score import cost_loss, duration_losses, score, weight_profiles
from simulator.analyze import EPISODE_METRICS, FALLBACK_METRICS, METRICS, load_rows, make_tables, read


EPISODE_KEYS = ["env_seed", "method", "seed"]
METRIC_NAMES = (
    "physical_availability_pct",
    "qos_satisfaction_pct",
    "hard_violation_pct",
    "physical_events_per_hour",
    "mean_longest_outage_s",
    "mean_longest_service_failure_s",
    "exceed_events_per_hour",
    "excess_time_pct",
    "expense_per_hour",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_episodes(source, protocol_path, protocol):
    manifest = read(source / "manifest.json")
    if sha256(protocol_path) != manifest["code"]["protocol.json"]:
        raise ValueError("The supplied simulation protocol does not match the source run")
    summary = source / "per_episode_business.csv.gz"
    if summary.is_file():
        expected = read(source / "analysis_complete.json")["sha256"][summary.name]
        if sha256(summary) != expected:
            raise ValueError("Episode summary does not match its recorded hash")
        return pd.read_csv(summary)
    if not read(source / "resolution_gate.json")["passed"]:
        raise ValueError("The source run did not pass the numerical resolution check")
    return load_rows(source, manifest, read(source / "complete.json"), protocol)


def add_scores(frame, config):
    profiles = weight_profiles(config)
    multiple = config["cost_saturation_budget_multiple"]
    output = []
    for _, episode in frame.groupby(EPISODE_KEYS, sort=False):
        business = episode.loc[episode.business != "all"]
        total = episode.loc[episode.business == "all"]
        if len(total) != 1 or business.business.duplicated().any():
            raise ValueError("Each episode needs one total and one row per active business")
        for field in ("exposure_s", "expense", "budget"):
            if not isclose(business[field].sum(), total[field].iat[0], abs_tol=1e-6):
                raise ValueError(f"Business rows do not sum to the episode total for {field}")
        business_costs = {
            row.business: cost_loss(row.expense, row.budget, multiple)
            for row in business.itertuples(index=False)
        }
        exposure = total.exposure_s.iat[0]
        business_costs["all"] = sum(
            row.exposure_s * business_costs[row.business]
            for row in business.itertuples(index=False)
        ) / exposure
        for row in episode.itertuples(index=False):
            losses = duration_losses(row.exposure_s, row.outage_s, row.hard_s, row.bad_s, row.excess_s)
            losses["budget_adjusted_cost"] = business_costs[row.business]
            record = {**row._asdict(), **losses}
            for name, weights in profiles.items():
                record[name] = score(losses, weights)
                record[f"{name}_seconds"] = record[name] * row.exposure_s
            output.append(record)
    return pd.DataFrame(output).drop(columns=["v3_feedback_return", "score"])


def score_tables(frame, protocol, config):
    metrics = {key: METRICS[key] for key in METRIC_NAMES}
    metrics["physical_outage_pct"] = ("outage_s", "exposure_s", 100, 0)
    contributions = {}
    for component, weight in config["weights"].items():
        seconds = frame[component] * frame.exposure_s
        ratio = f"{component}_seconds"
        deduction = f"deduction_{component}_points_seconds"
        contributions[ratio] = seconds
        contributions[deduction] = 100 * weight * seconds
        metrics[f"{component}_pct"] = (ratio, "exposure_s", 100, 0)
        metrics[f"deduction_{component}_points"] = (deduction, "exposure_s", 1, 0)
    for profile in weight_profiles(config):
        metrics[profile] = (f"{profile}_seconds", "exposure_s", 1, 0)
    episode_metrics = {key: value for key, value in EPISODE_METRICS.items()
                       if key != "v3_feedback_return" and value[0] in frame}
    episode_metrics.update({key: value for key, value in FALLBACK_METRICS.items() if value[0] in frame})
    return make_tables(frame.assign(**contributions), protocol, metrics=metrics, episode_metrics=episode_metrics)


def validate_archived_reference(source, means):
    reference = source / "means.csv"
    if not reference.is_file():
        return
    archive = read(source / "analysis_complete.json")["sha256"]
    if sha256(reference) != archive[reference.name]:
        raise ValueError("Archived means do not match their recorded hash")
    keys = ["panel", "business", "metric", "method"]
    anchored = ["physical_availability_pct", "v4_episode_score"]
    actual = means.loc[means.metric.isin(anchored), keys + ["mean"]]
    expected = pd.read_csv(reference).loc[lambda rows: rows.metric.isin(anchored), keys + ["mean"]]
    checked = actual.merge(expected, on=keys, how="outer", validate="one_to_one")
    if (len(checked) != len(expected) or checked[["mean_x", "mean_y"]].isna().any().any()
            or (checked.mean_x-checked.mean_y).abs().max() > 1e-6):
        raise ValueError("Archived score and availability could not be reproduced")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Completed event-time result directory")
    parser.add_argument("--protocol", type=Path, required=True, help="Protocol used to produce the source run")
    parser.add_argument("--weights", type=Path, required=True, help="Scoring specification in JSON")
    parser.add_argument("--output", type=Path, required=True, help="New result directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory to preserve previous runs")

    config = read(args.weights)
    protocol = read(args.protocol)
    source = read_episodes(args.input, args.protocol, protocol)
    frame = add_scores(source, config)
    means, contrasts = score_tables(frame, protocol, config)
    validate_archived_reference(args.input, means)

    args.output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(args.output / "per_episode_scores.csv", index=False)
    means.to_csv(args.output / "means.csv", index=False)
    contrasts.to_csv(args.output / "paired_contrasts.csv", index=False)
    run_record = {
        "source": str(args.input.resolve()),
        "source_manifest_sha256": sha256(args.input / "manifest.json"),
        "source_results_sha256": sha256(
            args.input / ("analysis_complete.json" if (args.input / "per_episode_business.csv.gz").exists()
                          else "complete.json")
        ),
        "simulation_protocol_sha256": sha256(args.protocol),
        "scoring_spec_sha256": sha256(args.weights),
        "scoring_spec": config,
        "source_episodes": int((frame.business == "all").sum()),
        "bootstrap_draws": protocol["bootstrap_draws"],
        "code_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (Path(__file__).resolve(), ROOT / "scoring/score.py", ROOT / "simulator/analyze.py")
        },
        "outputs_sha256": {path.name: sha256(path) for path in sorted(args.output.glob("*.csv"))},
    }
    (args.output / "complete.json").write_text(
        json.dumps(run_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
