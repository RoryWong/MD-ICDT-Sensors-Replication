"""Attach validation-only per-service DT targets to an existing checkpoint."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from generate_v2_data import V2DataGenerator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--validation-data", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    episodes = V2DataGenerator.load_episodes_from_dir(args.validation_data)
    episodes = [
        episode for episode in episodes
        if episode and not any("oracle" in str(row.behavior_policy).lower() for row in episode)
    ]
    returns = {
        service: [
            sum(float(row.reward_total) for row in episode)
            for episode in episodes if episode[0].service_type == service
        ]
        for service in sorted({episode[0].service_type for episode in episodes})
    }
    all_returns = [value for values in returns.values() for value in values]
    targets = {"__global__": float(np.quantile(all_returns, 0.75))}
    targets.update({key: float(np.quantile(values, 0.75)) for key, values in returns.items()})
    checkpoint["validation_target_return"] = targets["__global__"]
    checkpoint["validation_target_returns"] = targets
    checkpoint["target_return_selection"] = "validation_non_oracle_per_service_episode_return_q75"
    with open(args.output, "wb") as handle:
        torch.save(checkpoint, handle)
    print(json.dumps(targets, indent=2))


if __name__ == "__main__":
    main()
