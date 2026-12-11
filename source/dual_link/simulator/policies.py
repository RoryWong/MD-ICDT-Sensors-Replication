"""Adapters for the frozen policies used by the event-driven experiment suites."""

from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
import sys

import numpy as np
import torch

from physics import FORMAL, PROJECT, load
from run import PolicyBatch, reference


MD = "RG-MD-ICDT"
GRU = "Simple-GRU-Rollout"
GATED = "RG-gated"
NO_INTENT = "RG-no-explicit-intent"
SUPERVISION_TAGS = {"RG-single-soft": "single_soft", "RG-multi-hard": "multi_hard"}
SUPERVISION = PROJECT / "supervision_ablation_20261012"
LIGHTWEIGHT = PROJECT / "rollout_distillation_20261117"


@contextmanager
def policy_information(method):
    runtime = reference.runtime.ACTIVE
    previous = runtime.information_condition
    runtime.information_condition = "no_intent" if method == NO_INTENT else "full"
    try:
        yield
    finally:
        runtime.information_condition = previous


def frozen_inventory(methods, seeds):
    original = load(FORMAL / "evaluation_manifest.json")["weights"]
    expected = {(row["arm"], row["seed"]): row["sha256"] for row in original}
    if set(methods) & SUPERVISION_TAGS.keys():
        inventory = load(SUPERVISION / "evaluation_manifest.json")["weight_inventory"]
        expected.update({(row["arm"], row["seed"]): row["sha256"]
                         for row in inventory if row["arm"] in SUPERVISION_TAGS})
    if GRU in methods:
        selected = load(LIGHTWEIGHT / "selection_audit.json")
        if not selected["passed"]:
            raise ValueError("The lightweight model selection audit did not pass")
        expected.update({(GRU, row["seed"]): row["sha256"] for row in selected["models"]})

    assets = {}
    for method in methods:
        if method == "TOPSIS":
            continue
        for seed in seeds:
            if method == GRU:
                path = LIGHTWEIGHT / "models" / f"seed_{seed}" / "selected.pt"
            elif method in SUPERVISION_TAGS:
                tag = SUPERVISION_TAGS[method]
                path = SUPERVISION / "sealed_system/runs/supervision_20261012" / f"{tag}_s{seed}_e20/best_d2_selected.pt"
            else:
                path = reference.paths(seed)[method]
            digest = reference.sha(path)
            if digest != expected[method, seed]:
                raise ValueError(f"Frozen checkpoint does not match its original manifest: {path}")
            assets[method, seed] = {"path": str(path.relative_to(PROJECT)), "sha256": digest}
    return assets


def load_simple_policy():
    # The original module imports a local helper which sets the legacy runtime.
    # Restore import state before any event environment or policy is executed.
    saved_path = sys.path[:]
    saved_modules = {name: sys.modules.get(name) for name in ("common", "runtime")}
    spec = spec_from_file_location("frozen_rollout_gru", LIGHTWEIGHT / "model.py")
    module = module_from_spec(spec)
    try:
        sys.path.insert(0, str(LIGHTWEIGHT))
        sys.modules.pop("common", None)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved_path
        for name, previous in saved_modules.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return module.SimplePolicy


class SuitePolicy(PolicyBatch):
    def __init__(self, method, seed, device, assets, serial=False):
        self.serial = serial or method == GATED
        if method in {"TOPSIS", "Vanilla-DQN", "Vanilla-DT", MD}:
            super().__init__(method, seed, device)
            return
        self.method, self.device = method, device
        path = PROJECT / assets[method, seed]["path"]
        if method == GRU:
            self.policy = load_simple_policy()(path, device)
            return
        gated = method == GATED
        self.policy = reference.RGMDICTPolicy([str(path)], device=device,
            value_weight=0, hard_weight=0, outage_weight=0,
            catastrophic_risk_threshold=.80 if gated else 1.1,
            emergency_risk_threshold=.995 if gated else 1.1,
            ood_z_threshold=8.0 if gated else float("inf"))

    def select(self, observations, envs):
        if self.serial:
            return [member.act(obs, env) for member, obs, env in zip(self.members, observations, envs, strict=True)]
        if self.method != GRU:
            return super().select(observations, envs)
        inputs = [member.inputs(obs, env)
                  for member, obs, env in zip(self.members, observations, envs, strict=True)]
        logits = self.policy.model({key: torch.cat([row[key] for row in inputs]) for key in inputs[0]})
        legal = np.stack([reference.RGMDICTPolicy._legal_mask(obs, env)
                          for obs, env in zip(observations, envs, strict=True)])
        if not legal.any(axis=1).all() or not torch.isfinite(logits).all():
            raise ValueError("Lightweight policy returned invalid or unavailable actions")
        logits = logits.masked_fill(~torch.as_tensor(legal, device=self.device), -torch.inf)
        actions = logits.argmax(-1).cpu().tolist()
        top = torch.topk(logits, 2, dim=1).values.cpu().numpy()
        for i, member in enumerate(self.members):
            if top[i, 0] - top[i, 1] <= 1e-4:
                member.states.pop()
                actions[i] = member.act(observations[i], envs[i])
            else:
                member.actions.append(actions[i])
        return actions
