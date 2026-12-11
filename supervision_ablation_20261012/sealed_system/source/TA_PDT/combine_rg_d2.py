"""Combine audited independent D2 coverage rounds without mixing split identities."""
import argparse
import json
from pathlib import Path
from expand_mdict_d2 import digest, merge, write_json


def combine(sources, output):
    roots = [Path(p).resolve() for p in sources]
    contracts = [json.loads((p / "contract.json").read_text()) for p in roots]
    for root in roots:
        audit = json.loads((root / "quality_report.json").read_text())
        if not audit["integrity_passed"]:
            raise ValueError("A source did not pass its integrity audit")
    for c in contracts[1:]:
        for field in ("version", "checkpoint_sha256", "source_sha256", "rng_mode", "anchors", "duration_s", "target_selection"):
            if c[field] != contracts[0][field]:
                raise ValueError(f"Source mismatch: {field}")
    seen = set()
    combined = dict(contracts[0])
    combined["splits"] = {s: [] for s in contracts[0]["splits"]}
    combined["source_contracts"] = {str(p): digest(p / "contract.json") for p in roots}
    paths = {s: [] for s in combined["splits"]}
    for root, contract in zip(roots, contracts):
        for split, seeds in contract["splits"].items():
            if seen & set(seeds):
                raise ValueError("Environment identity reused across rounds or splits")
            seen.update(seeds)
            combined["splits"][split].extend(seeds)
            for seed in seeds:
                path = root / split / f"env_{seed}.npz"
                manifest = json.loads(Path(str(path) + ".manifest.json").read_text())
                if digest(path) != manifest["sha256"]:
                    raise ValueError("Source shard checksum mismatch")
                paths[split].append(path)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "contract.json").exists() and json.loads((output / "contract.json").read_text()) != combined:
        raise ValueError("Existing combined contract differs")
    write_json(output / "contract.json", combined)
    reports = {split: merge(items, output / (split + ".npz")) for split, items in paths.items()}
    write_json(output / "audit.json", reports)
    write_json(output / "status.json", {"state": "complete", "completed_environments": len(seen),
                                       "total_environments": len(seen)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sources", nargs="+", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    combine(a.sources, a.output)
