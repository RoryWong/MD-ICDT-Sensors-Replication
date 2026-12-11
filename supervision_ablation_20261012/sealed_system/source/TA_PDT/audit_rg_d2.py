"""Data integrity, coverage and frozen-critic calibration audit; never tunes gates."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from mdict_dataset import load_arrays, MDICTNormalization, MDICTConsequenceDataset
from model_mdict import model_from_checkpoint
from train_mdict_d2 import model_forward
from expand_mdict_d2 import digest, write_json


def calibration(probabilities, targets):
    p, y = np.asarray(probabilities).ravel(), np.asarray(targets).ravel()
    bins = []
    for low in np.arange(0, 1, .1):
        mask = (p >= low) & (p < low + .1 if low < .9 else p <= 1)
        if mask.any():
            bins.append({"lower": float(low), "count": int(mask.sum()),
                "predicted": float(p[mask].mean()), "observed": float(y[mask].mean())})
    return {"count": len(p), "mse": float(np.mean((p-y)**2)),
            "mean_predicted": float(p.mean()), "mean_observed": float(y.mean()),
            "calibration_bins": bins}


def run(args):
    torch.set_num_threads(1)
    root = Path(args.run)
    contract = json.loads((root / "contract.json").read_text())
    train = load_arrays(str(root / "train_aggregation.npz"))
    val = load_arrays(str(root / "validation_aggregation.npz"))
    if set(train["env_seeds"]) & set(val["env_seeds"]):
        raise ValueError("D2 split leakage")
    for split, arrays in (("train_aggregation", train), ("validation_aggregation", val)):
        if set(arrays["env_seeds"].astype(int)) != set(contract["splits"][split]):
            raise ValueError("Generated environments differ from frozen split")
        ids = list(zip(arrays["env_seeds"].tolist(), arrays["anchor_steps"].tolist()))
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate anchor identity")
        if str(arrays["continuation_policy"]) != "candidate_then_direct_mdict":
            raise ValueError("Wrong continuation identity")
    checkpoint = torch.load(contract["checkpoint"], map_location=args.device, weights_only=False)
    if digest(contract["checkpoint"]) != contract["checkpoint_sha256"]:
        raise ValueError("Generator checkpoint changed")
    model, _ = model_from_checkpoint(checkpoint, args.device)
    model.eval()
    stats = MDICTNormalization.from_json(checkpoint["normalization"])
    loader = DataLoader(MDICTConsequenceDataset(val, stats), batch_size=32)
    hard, outage, mask = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(args.device) for k, v in batch.items()}
            pred = model_forward(model, batch)
            hard.append(torch.sigmoid(pred["hard_any_logit"])[..., -1].cpu().numpy())
            outage.append(torch.sigmoid(pred["outage_logit"])[..., -1].cpu().numpy())
            mask.append(batch["legal_mask"].cpu().numpy())
    hard, outage, mask = np.concatenate(hard), np.concatenate(outage), np.concatenate(mask)
    hard_y, outage_y = val["outcomes"][..., -1, 3], val["outcomes"][..., -1, 4]
    per_scenario = {}
    for scenario in np.unique(val["scenario_names"]):
        select = mask & (val["scenario_names"] == scenario)[:, None]
        per_scenario[str(scenario)] = {"hard_any": calibration(hard[select], hard_y[select]),
            "outage_rate": calibration(outage[select], outage_y[select])}
    reports = json.loads((root / "audit.json").read_text())
    alerts = []
    behavior = {}
    for split, report in reports.items():
        if report["fallback_behavior_actions"] != 0 or not report["prefix_replay_verified"]:
            raise ValueError("Direct model ownership or replay audit failed")
        if max(report["action_fractions"]) > .95:
            alerts.append(f"{split}: >95% action concentration")
        episodes = report["episode_diagnostics"]
        switch_rates = np.array([e.get("completed_handovers", 0) * 4 for e in episodes])
        behavior[split] = {"action_counts": report["action_counts"],
            "action_fractions": report["action_fractions"],
            "completed_handovers_per_hour": {"mean": float(switch_rates.mean()),
                "p95": float(np.percentile(switch_rates, 95)), "max": float(switch_rates.max())},
            "by_scenario": {s: float(np.mean([e.get("completed_handovers", 0) * 4
                for e in episodes if e["scenario"] == s])) for s in report["scenario_counts"]},
            "interpretation": "Behavior includes 5% exploration. Switching is descriptive; no predeclared excess-switching acceptance threshold exists. Do not compare directly with pure deployment episodes."}
    report = {"integrity_passed": True, "paper_claim_allowed": False,
        "checkpoint_sha256": contract["checkpoint_sha256"],
        "train_environments": len(np.unique(train["env_seeds"])),
        "validation_environments": len(np.unique(val["env_seeds"])),
        "train_anchor_phases": dict(Counter(map(str, train["anchor_reasons"]))),
        "validation_anchor_phases": dict(Counter(map(str, val["anchor_reasons"]))),
        "legal_candidate_fraction": float(mask.mean()),
        "frozen_critic_hard_any": calibration(hard[mask], hard_y[mask]),
        "frozen_critic_outage_rate": calibration(outage[mask], outage_y[mask]),
        "by_scenario": per_scenario, "behavior_diagnostics": behavior, "alerts": alerts,
        "interpretation": "Frozen pre-expansion critic diagnostic on held-out branch environments. Hard-any MSE is Brier score; outage MSE targets a rate. No threshold selection or superiority claim."}
    write_json(root / "quality_report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in {"by_scenario", "frozen_critic_hard_any", "frozen_critic_outage_rate"}}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--device", default="cuda")
    run(p.parse_args())
