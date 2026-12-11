"""Score completed suites and export grouped and paired estimates."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

from suite_common import ROOT, SUITES, locked_scoring, read, run_dir, sha
from rescore import add_scores, score_tables

sys.path.insert(0, str(ROOT))
from simulator.analyze import METRICS, load_rows, make_tables


def load_condition(path, phase, smoke, score_lock):
    protocol = read(path / "protocol.json")
    manifest = read(path / "manifest.json")
    if manifest["smoke"] != smoke or manifest["lock_sha256"] != score_lock:
        raise ValueError(f"Suite results have a different mode or score lock: {path}")
    if manifest["code"]["protocol.json"] != sha(path / "protocol.json"):
        raise ValueError(f"Run protocol has changed: {path}")
    if not read(path / "resolution_gate.json")["passed"]:
        raise ValueError(f"Resolution check failed: {path}")
    complete_name = "complete.json" if phase == "all" else f"phase_{phase}.json"
    if phase != "all":
        protocol["methods"] = protocol["phases"][phase]
    complete = read(path / complete_name)
    return load_rows(path, manifest, complete, protocol), protocol, sha(path / complete_name)


def grouped_main(frame, protocol):
    totals = frame.loc[frame.business == "all"]
    metrics = {key: METRICS[key] for key in ("physical_availability_pct", "qos_satisfaction_pct", "expense_per_hour")}
    metrics["proposed_score"] = ("proposed_score_seconds", "exposure_s", 1, 0)
    options = {**protocol, "pulse_rates_per_link_minute": [], "descriptive_only": True,
               "bootstrap_draws": 1}
    categories = [
        ("initial_business", [(key, rows, options) for key, rows in totals.groupby("service_type")]),
        ("scenario_schedule", [("/".join(key), rows, options)
                               for key, rows in totals.groupby(["scenario", "business_schedule"])]),
        ("seed", [(str(seed), totals.loc[(totals.method == "TOPSIS") | (totals.seed == seed)],
                   {**options, "seeds": [seed]}) for seed in protocol["seeds"]]),
    ]
    output = []
    for category, partitions in categories:
        for label, partition, setup in partitions:
            _, contrasts = make_tables(partition, setup, metrics=metrics, episode_metrics={})
            output.append(contrasts.assign(grouping=category, label=label))
    return pd.concat(output, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, choices=tuple(read(SUITES)["groups"]))
    parser.add_argument("--phase", choices=("main", "all"), default="all")
    parser.add_argument("--condition")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--lock", type=Path, default=ROOT / "scoring/locked.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or (args.phase == "main" and args.group != "A"):
        parser.error("Use a new output directory; only group A has a main-only summary")
    config = read(ROOT / "scoring/proposal.json") if args.smoke else locked_scoring(args.lock)
    lock_hash = None if args.smoke else sha(args.lock)
    definition = read(SUITES)["groups"][args.group]
    conditions = list(definition.get("conditions", {"baseline": {}}))
    if args.condition:
        if args.condition not in conditions:
            parser.error(f"Unknown condition {args.condition}")
        conditions = [args.condition]
    tables = {"per_episode_scores.csv.gz": [], "means.csv": [], "paired_contrasts.csv": [], "exposure.csv": []}
    sources = {}
    for condition in conditions:
        path = run_dir(args.group, condition, args.smoke, args.run_root)
        raw, protocol, complete_sha = load_condition(path, args.phase, args.smoke, lock_hash)
        frame = add_scores(raw, config)
        means, contrasts = score_tables(frame, protocol, config)
        available = frame.loc[frame.method == protocol["methods"][0]]
        exposure = available.drop_duplicates(["env_seed", "business"]).groupby(["pulse_rate", "business"]).agg(
            environments=("env_seed", "size"), total_exposure_s=("exposure_s", "sum")).reset_index()
        for name, table in zip(tables, (frame, means, contrasts, exposure), strict=True):
            tables[name].append(table.assign(condition=condition))
        sources[condition] = {"complete_sha256": complete_sha, "episodes": int((raw.business == "all").sum())}
        if args.group == "A":
            main_frame = frame.loc[frame.method.isin(protocol["phases"]["main"])]
            main_protocol = {**protocol, "methods": protocol["phases"]["main"]}
            tables["main_subgroups.csv"] = [grouped_main(main_frame, main_protocol)]

    products = {name: pd.concat(rows, ignore_index=True) for name, rows in tables.items()}
    if args.group == "D" and len(conditions) > 1:
        overall = products["paired_contrasts.csv"].query("panel == 'weighted_mix' and business == 'all'")
        contrasts = overall.pivot(index=["metric", "baseline"], columns="condition", values="md_minus_baseline")
        effects = contrasts.drop(columns="baseline").subtract(contrasts["baseline"], axis=0)
        products["condition_effects.csv"] = effects.add_suffix("_minus_baseline_gap").reset_index()
    args.output.mkdir(parents=True, exist_ok=False)
    for name, table in products.items():
        table.to_csv(args.output / name, index=False, float_format="%.9f")
    record = {"suite": args.group, "phase": args.phase, "smoke": args.smoke, "lock_sha256": lock_hash,
              "scoring": config, "sources": sources,
              "outputs_sha256": {name: sha(args.output / name) for name in products}}
    (args.output / "complete.json").write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
