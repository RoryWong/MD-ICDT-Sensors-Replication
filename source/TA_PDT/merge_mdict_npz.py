"""Merge compatible consequence NPZ files and preserve scalar metadata."""
from __future__ import annotations

import argparse
import json
import numpy as np


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--inputs",nargs="+",required=True)
    parser.add_argument("--output",required=True); args=parser.parse_args()
    sources=[np.load(path,allow_pickle=False) for path in args.inputs]
    keys=set(sources[0].files)
    if any(set(source.files)!=keys for source in sources[1:]): raise ValueError("NPZ keys differ")
    n=[len(source["states"]) for source in sources]; payload={}
    for key in keys:
        values=[source[key] for source in sources]
        if all(value.ndim and len(value)==count for value,count in zip(values,n)):
            payload[key]=np.concatenate(values,axis=0)
        else:
            if any(not np.array_equal(values[0],value) for value in values[1:]):
                raise ValueError(f"Scalar metadata differs for {key}")
            payload[key]=values[0]
    np.savez_compressed(args.output,**payload)
    print(json.dumps({"inputs":args.inputs,"anchors":len(payload["states"]),
                      "environments":int(len(np.unique(payload["env_seeds"])))},indent=2))


if __name__=="__main__": main()
