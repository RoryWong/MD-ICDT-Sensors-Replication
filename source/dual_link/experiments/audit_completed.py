"""Check the integrity and completeness of the finished experiment suites."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import pandas as pd

from suite_common import ROOT, SUITES, locked_scoring, read, run_dir, sha
from project_paths import COMPLETED_RUNS, PUBLISHED_RESULTS, SNAPSHOT


def require(condition, description):
    if not condition:
        raise ValueError(description)


def check_hashes(directory, hashes):
    for name, expected in hashes.items():
        require(sha(directory / name) == expected, f"Checksum mismatch: {directory / name}")


def read_gzip_json(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def audit_budget_replay(directory, baseline, completion, factor):
    require(completion["chunks"] == baseline["chunks"], "Budget replay chunks do not match the baseline")
    for name in completion["chunks"]:
        original = read_gzip_json(directory.parent / "baseline" / "cells" / name)
        revised = read_gzip_json(directory / "cells" / name)
        for before, after in zip(original["records"], revised["records"], strict=True):
            for field in ("env_seed", "decisions", "policy_steps", "v3_feedback_return", "requests",
                          "completed_handovers", "blocked_requests", "failed_handovers"):
                require(before[field] == after[field], f"Fixed-budget replay changed {field}")
            for business, row in before["businesses"].items():
                revised_row = after["businesses"][business]
                for field, value in row.items():
                    if field not in {"score", "budget"}:
                        require(abs(revised_row[field] - value) <= 1e-6,
                                f"Fixed-budget replay changed {field} in {business}")
                require(abs(revised_row["budget"] - factor * row["budget"]) <= 1e-6,
                        f"Incorrect budget scaling in {business}")


def audit_group(group, definition, lock_hash, run_root, results_root):
    records = {}
    baseline_panel = None
    summary_name = "A_all" if group == "A" else group
    summary_path = results_root / summary_name
    summary = read(summary_path / "complete.json")
    require(summary["lock_sha256"] == lock_hash and not summary["smoke"], "Wrong summary score lock")
    check_hashes(summary_path, summary["outputs_sha256"])
    scores = pd.read_csv(summary_path / "per_episode_scores.csv.gz")
    total = scores.loc[scores.business == "all"]
    require("v3_feedback_return" not in scores.columns, "Training feedback appeared in evaluation score tables")
    require(not total.duplicated(["condition", "env_seed", "method", "seed"]).any(), "Duplicate evaluation result")
    require(scores.proposed_score.between(0, 100).all(), "Evaluation score is out of bounds")
    conditions = definition.get("conditions", {"baseline": {}})
    require(set(total.condition) == set(conditions), f"Suite {group} has incomplete sensitivity conditions")
    for condition, treatment in conditions.items():
        directory = run_dir(group, condition, False, run_root)
        protocol = read(directory / "protocol.json")
        complete_path = directory / "complete.json"
        completion = read(complete_path)
        manifest = read(directory / "manifest.json")
        require(manifest["lock_sha256"] == lock_hash and not manifest["smoke"], "Wrong simulation score lock")
        require(read(directory / "resolution_gate.json")["passed"], f"Timing gate failed: {directory}")
        expected_envs = 20 if group == "D" else 100
        panel = manifest["panel"]
        require(len(panel) == expected_envs, f"Unexpected number of environments: {directory}")
        env_pairs = {(row["env_seed"], row["traj_seed"]) for row in panel}
        require(len(env_pairs) == expected_envs, f"Duplicate environment: {directory}")
        strata = Counter(row["stratum"] for row in panel)
        require(len(strata) == 20 and set(strata.values()) == {expected_envs // 20},
                f"Unbalanced environment strata: {directory}")
        rates = Counter(row["pulse_rate"] for row in panel)
        require(rates == {1: expected_envs // 2, 3: expected_envs // 2},
                f"Unbalanced interruption intensities: {directory}")
        expected = {(row["env_seed"], method, seed) for row in panel for method in protocol["methods"]
                    for seed in ([0] if method == "TOPSIS" else protocol["seeds"])}
        selected = total.loc[total.condition == condition, ["env_seed", "method", "seed"]]
        require(set(selected.itertuples(index=False, name=None)) == expected,
                f"Coverage does not match the protocol: {directory}")
        require(completion["episodes"] == len(expected) and completion["decision_steps"] == len(expected) * 450,
                f"Run count does not match the protocol: {directory}")
        require(summary["sources"][condition] == {"complete_sha256": sha(complete_path), "episodes": len(expected)},
                f"Summary refers to a different run: {directory}")
        check_hashes(directory / "cells", completion["chunk_sha256"])
        physics_files = list((directory / "physics").glob("*.json.gz"))
        require(len(physics_files) == expected_envs, "Incomplete shared physical timelines")
        prior = SNAPSHOT / "事件驱动综合评分重构实验_20261202" / "runs" / group / condition
        prior_manifest = read(prior / "manifest.json")
        require(panel == prior_manifest["panel"], f"The executor comparison panel changed: {directory}")
        require(manifest["weights"] == prior_manifest["weights"], f"Frozen model identity changed: {directory}")
        for path in physics_files:
            with gzip.open(prior / "physics" / path.name, "rb") as source, gzip.open(path, "rb") as current:
                require(source.read() == current.read(), f"Exogenous event physics changed: {path}")
        for chunk in completion["chunks"]:
            for row in read_gzip_json(directory / "cells" / chunk)["records"]:
                require(row["establishment_attempts"] == row["completed_handovers"] + row["establishment_failures"]
                        + row["establishment_pending"], "Inconsistent establishment outcomes")
                require(row["establishment_failures"] <= row["failed_handovers"], "Invalid establishment failure count")
                require(not any(part[1] for step in row["decisions"] for part in step[2]), "Degraded target carried traffic")
        if condition == "baseline":
            baseline_panel = env_pairs
            baseline_complete = completion
        else:
            require(env_pairs == baseline_panel, "The parameter sensitivity panel changed")
            require(manifest["baseline_complete_sha256"] == sha(directory.parent / "baseline/complete.json"),
                    "The parameter sensitivity baseline changed")
            for path in physics_files:
                original = directory.parent / "baseline" / "physics" / path.name
                with gzip.open(original, "rb") as expected_physics, gzip.open(path, "rb") as actual_physics:
                    require(expected_physics.read() == actual_physics.read(), f"Changed physical timeline: {path}")
            if treatment.get("accounting_only"):
                audit_budget_replay(directory, baseline_complete, completion, treatment["budget_scale"])
        records[condition] = {"environments": expected_envs, "episodes": len(expected),
                              "decision_steps": completion["decision_steps"],
                              "fixed_trajectory": bool(treatment.get("accounting_only"))}
    return records, {seed for pair in baseline_panel for seed in pair}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=COMPLETED_RUNS)
    parser.add_argument("--results-root", type=Path, default=PUBLISHED_RESULTS)
    parser.add_argument("--output", type=Path, help="Write a new audit receipt instead of checking the existing receipt")
    args = parser.parse_args()
    lock = ROOT / "scoring/locked.json"
    locked_scoring(lock)
    lock_hash = sha(lock)
    groups = {}
    used = set()
    for group, definition in read(SUITES)["groups"].items():
        groups[group], seeds = audit_group(group, definition, lock_hash, args.run_root, args.results_root)
        require(not (used & seeds), "Two nominally independent suites reuse environment or trajectory seeds")
        used.update(seeds)
    main_run = run_dir("A", "baseline", False, args.run_root)
    primary = read(main_run / "phase_main.json")
    full = read(main_run / "complete.json")
    require(primary["episodes"] == 1600 and full["episodes"] == 3100, "Incorrect split of A phases")
    require(all(full["chunk_sha256"][name] == digest for name, digest in primary["chunk_sha256"].items()),
            "A ablations did not preserve original main trajectories")
    main_path = args.results_root / "A_main"
    main_summary = read(main_path / "complete.json")
    check_hashes(main_path, main_summary["outputs_sha256"])
    require(main_summary["sources"]["baseline"] ==
            {"complete_sha256": sha(main_run / "phase_main.json"), "episodes": 1600},
            "Main comparison summary refers to a different phase")
    rows = [item for conditions in groups.values() for item in conditions.values()]
    closed = sum(row["episodes"] for row in rows if not row["fixed_trajectory"])
    offline = sum(row["episodes"] for row in rows if row["fixed_trajectory"])
    require(closed == 6200 and offline == 240, "Unexpected total experiment volume")
    record = {"passed": True, "scoring_lock_sha256": lock_hash, "matched_old_executor_physics": True,
              "independent_closed_loop_episodes": closed, "fixed_budget_replays": offline,
              "independent_decision_steps": closed * 450, "groups": groups,
              "a_main_chunks_reused": len(primary["chunks"])}
    if args.output is None:
        receipt = args.results_root / "full_audit.json"
        require(read(receipt) == record, f"Stored receipt differs from the audited results: {receipt}")
    else:
        receipt = args.output
        receipt.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(receipt.resolve())


if __name__ == "__main__":
    main()
