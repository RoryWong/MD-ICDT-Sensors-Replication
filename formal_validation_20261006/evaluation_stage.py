"""Load the pre-outcome, user-authorized first-stage evaluation subset."""
import hashlib
import json
from pathlib import Path

EXP = Path(__file__).resolve().parent


def load_stage():
    frozen = json.loads((EXP / "stage100_freeze_hashes.json").read_text(encoding="utf-8"))
    for name, digest in frozen.items():
        assert hashlib.sha256((EXP / name).read_bytes()).hexdigest() == digest, name
    stage = json.loads((EXP / "stage100_amendment.json").read_text(encoding="utf-8"))
    manifest = json.loads((EXP / stage["environment_manifest"]).read_text(encoding="utf-8"))
    return stage, manifest
