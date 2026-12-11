"""Validate and merge independently completed v3 episode shards."""
from __future__ import annotations
import argparse, glob, hashlib, json, os
from collections import Counter
import numpy as np
from consequence_schema import SCHEMA_VERSION


def merge(pattern, output, split):
    paths=sorted(glob.glob(pattern))
    if not paths: raise ValueError(f"No shards matched {pattern}")
    arrays=[]; manifests=[]; seen=set()
    for path in paths:
        raw=np.load(path,allow_pickle=False)
        if str(raw["schema_version"])!=SCHEMA_VERSION: raise ValueError(f"Bad schema: {path}")
        data={k:raw[k] for k in raw.files if k!="schema_version"}
        seeds=set(data["env_seeds"].tolist())
        if seen & seeds: raise ValueError(f"Duplicate environment seed in {path}")
        seen |= seeds; arrays.append(data)
        with open(path+".manifest.json",encoding="utf-8") as handle: manifests.append(json.load(handle))
    keys=set(arrays[0]);
    if any(set(x)!=keys for x in arrays): raise ValueError("Shard fields differ")
    merged={k:(arrays[0][k] if k=="horizons" else np.concatenate([x[k] for x in arrays])) for k in keys}
    os.makedirs(os.path.dirname(os.path.abspath(output)),exist_ok=True)
    np.savez_compressed(output,schema_version=SCHEMA_VERSION,**merged)
    with open(output,"rb") as handle: digest=hashlib.sha256(handle.read()).hexdigest()
    scenario=Counter();service=Counter();reasons=Counter()
    for m in manifests:
        scenario.update(m["scenario_counts"]);service.update(m["service_counts"])
        reasons.update(m.get("anchor_reason_counts",{}))
    manifest={"schema_version":SCHEMA_VERSION,"split":split,"n_shards":len(paths),
      "n_episodes":len(seen),"n_anchors":len(merged["states"]),"env_seeds":sorted(seen),
      "scenario_counts":dict(scenario),"service_counts":dict(service),
      "anchor_reason_counts":dict(reasons),"sha256":digest,
      "source_shards":[os.path.abspath(x) for x in paths]}
    with open(output+".manifest.json","w",encoding="utf-8") as handle: json.dump(manifest,handle,indent=2)
    return manifest

def main():
    p=argparse.ArgumentParser();p.add_argument("--pattern",required=True);p.add_argument("--output",required=True);p.add_argument("--split",required=True)
    a=p.parse_args();print(json.dumps(merge(a.pattern,a.output,a.split),indent=2))
if __name__=="__main__":main()
