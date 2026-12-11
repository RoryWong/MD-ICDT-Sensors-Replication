"""Meaningful objective checks run inside the new frozen provenance guard."""
import json
import torch
import torch.nn.functional as F
from train_mdict_preference import preference_loss


def manual_loss(logits, outcomes, legal, states, hard=False, single=None):
    returns = outcomes[..., 0]
    w = torch.tensor([.4, .3, .2, .1], dtype=returns.dtype, device=returns.device)
    if single is not None:
        w = torch.zeros_like(w); w[single] = 1
    utility = (returns * w).sum(-1).masked_fill(~legal, -1e4)
    preferred = utility.argmax(-1)
    target = F.one_hot(preferred, 5).to(logits.dtype) if hard else torch.softmax(utility / .5, -1)
    masked = logits.masked_fill(~legal, -1e4)
    row = -(target * torch.log_softmax(masked, -1)).sum(-1)
    weights = 1 + 1.5 * (preferred != states[:, -1, 45:50].argmax(-1)).to(logits.dtype)
    multi = legal.sum(-1) > 1
    return (row[multi] * weights[multi]).sum() / weights[multi].sum()


def main():
    torch.manual_seed(12001)
    logits = torch.randn(4, 5, dtype=torch.float64, requires_grad=True)
    outcomes = torch.randn(4, 5, 4, 10, dtype=torch.float64)
    legal = torch.tensor([[1, 1, 0, 1, 1], [1, 0, 1, 0, 1], [1, 0, 0, 0, 0], [0, 1, 1, 1, 0]], dtype=torch.bool)
    states = torch.zeros(4, 60, 59, dtype=torch.float64)
    states[:, -1, 45] = 1
    checks = {}
    for name, hard, single in [("multi_soft", False, None), ("single_soft", False, 3), ("multi_hard", True, None)]:
        actual = preference_loss({"actor_logits": logits}, outcomes, legal, states, .5,
                                 preference_horizon=single, target_mode="hard" if hard else "soft")[0]
        expected = manual_loss(logits, outcomes, legal, states, hard, single)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        ga = torch.autograd.grad(actual, logits, retain_graph=True)[0]
        ge = torch.autograd.grad(expected, logits, retain_graph=True)[0]
        torch.testing.assert_close(ga, ge, rtol=1e-12, atol=1e-12)
        assert not torch.count_nonzero(ga[~legal])
        assert not torch.count_nonzero(ga[2])  # One legal action is excluded from preference training.
        checks[name + "_value_gradient_and_legality"] = True
    modified = outcomes.clone(); modified[:, :, :3, 0] += 100
    a = preference_loss({"actor_logits": logits}, outcomes, legal, states, .5, preference_horizon=3)[0]
    b = preference_loss({"actor_logits": logits}, modified, legal, states, .5, preference_horizon=3)[0]
    assert torch.equal(a, b)
    checks["single_longest_ignores_other_three_horizons"] = True
    a = preference_loss({"actor_logits": logits}, outcomes, legal, states, .5, target_mode="hard")[0]
    b = preference_loss({"actor_logits": logits}, outcomes, legal, states, .05, target_mode="hard")[0]
    assert torch.equal(a, b)
    checks["hard_target_temperature_independent"] = True
    tied = torch.zeros_like(outcomes)
    assert tied.shape == outcomes.shape
    a = preference_loss({"actor_logits": logits}, tied, legal, states, .5, target_mode="hard")[0]
    b = manual_loss(logits, tied, legal, states, True)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    checks["hard_ties_first_legal_maximum"] = True
    a = preference_loss({"actor_logits": logits}, outcomes, legal, states)[0]
    b = preference_loss({"actor_logits": logits}, outcomes, legal, states, target_mode="soft")[0]
    assert torch.equal(a, b)
    checks["default_target_preserves_soft_behavior"] = True
    result = {"passed": True, "checks": checks, "scope": "loss semantics/gradients, not model performance"}
    with open("supervision_acceptance.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
