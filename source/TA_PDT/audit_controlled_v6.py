"""Audit whether controlled v6 scenes contain phase-local safe rule corrections."""
from __future__ import annotations
import argparse, json
import numpy as np


def audit(path):
    data = np.load(path, allow_pickle=False)
    outcome = data["outcomes"][:, :, -1]
    fallback = data["fallback_actions"].astype(int); index = np.arange(len(fallback))
    dr = outcome[:, :, 0] - outcome[index, fallback, None, 0]
    dq = outcome[:, :, 1] - outcome[index, fallback, None, 1]
    dh = outcome[:, :, 2] - outcome[index, fallback, None, 2]
    safe = (dr > 0.02) & (dq >= 0) & (dh <= 0) & data["legal_masks"].astype(bool)
    result = {}
    for group_name, values in (("phase", data["anchor_reasons"]),
                               ("scenario", data["scenario_names"])):
        rows = {}
        for value in np.unique(values):
            mask = values == value; has = safe[mask].any(1)
            best = np.where(safe[mask], dr[mask], -np.inf).max(1)
            rows[str(value)] = {"anchors": int(mask.sum()), "safe_anchor_rate": float(has.mean()),
                                "mean_best_safe_delta_return": float(best[has].mean()) if has.any() else 0.0}
        result[group_name] = rows
    result["overall"] = {"anchors": int(len(fallback)),
                         "safe_anchor_rate": float(safe.any(1).mean())}
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--data",required=True);parser.add_argument("--output",default="")
    args=parser.parse_args();result=audit(args.data);text=json.dumps(result,indent=2);print(text)
    if args.output: open(args.output,"w",encoding="utf-8").write(text+"\n")
