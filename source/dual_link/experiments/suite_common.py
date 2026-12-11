"""Paths, run definitions and identities shared by the experiment entry points."""

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_paths import RERUN, RERUN_RUNS, SNAPSHOT, WORKSPACE


PROJECT = WORKSPACE
SUITES = ROOT / "experiments/suite_protocols.json"
BASE_PROTOCOL = ROOT / "simulator/protocol.json"
SCORE_CODE = ROOT / "scoring/score.py"
ARCHIVE = SNAPSHOT / "步长修正补充实验_20261202/事件驱动完整对照实验"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def group_protocol(group, smoke):
    suite = read(SUITES)
    definition = suite["groups"][group]
    methods = [method for phase in definition["phases"].values() for method in phase]
    protocol = {**read(BASE_PROTOCOL), **definition["overrides"], "suite": group, "methods": methods,
                "seed_groups": definition["seed_groups"], "primary_intervals": definition["primary_intervals"],
                "phases": definition["phases"], "record_policy_steps": True,
                "descriptive_only": group == "D" or smoke}
    if smoke:
        offset = 100 * list(suite["groups"]).index(group)
        protocol.update(env_seed_base=suite["smoke_env_seed_base"] + offset,
                        traj_seed_base=suite["smoke_traj_seed_base"] + offset, seeds=[0],
                        bootstrap_draws=200, primary_intervals={})
    return protocol


def run_dir(group, condition, smoke, root=None):
    base = root if root is not None else (RERUN / "validation" if smoke else RERUN_RUNS)
    return base / group / condition


def locked_scoring(path):
    record = read(path)
    if record["sha256"] != {name: sha(file) for name, file in {
        "suite_protocols": SUITES, "base_protocol": BASE_PROTOCOL, "score_code": SCORE_CODE}.items()}:
        raise ValueError("The score lock does not match the current formula or protocols")
    return record["scoring"]
