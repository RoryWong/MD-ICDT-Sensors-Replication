"""Compute the proposed evaluation score from completed event-time summaries."""

from math import isclose, isfinite


COMPONENTS = (
    "physical_outage",
    "available_hard_failure",
    "available_soft_failure",
    "excess_service_gap",
    "budget_adjusted_cost",
)
TOLERANCE_S = 1e-6


def cost_loss(expense, budget, saturation_multiple):
    if not all(isfinite(value) for value in (expense, budget, saturation_multiple)):
        raise ValueError("Expense, budget, and cost saturation must be finite")
    if expense < 0 or budget < 0 or saturation_multiple <= 0:
        raise ValueError("Expense and budget must be nonnegative and cost saturation positive")
    if budget == 0:
        return float(expense > 0)
    return min(1.0, expense / (saturation_multiple * budget))


def duration_losses(exposure, outage, hard, failure, excess):
    values = (exposure, outage, hard, failure, excess)
    if not all(map(isfinite, values)) or exposure <= 0:
        raise ValueError("Exposure must be positive and time counters finite")
    ordered = (0.0, outage, hard, failure, exposure)
    if any(left > right + TOLERANCE_S for left, right in zip(ordered, ordered[1:])):
        raise ValueError("Expected physical outage within hard failure within QoS failure")
    if excess < -TOLERANCE_S or excess > failure + TOLERANCE_S:
        raise ValueError("Excess service gap must be within the QoS failure time")
    return {
        "physical_outage": max(0.0, outage) / exposure,
        "available_hard_failure": max(0.0, hard - outage) / exposure,
        "available_soft_failure": max(0.0, failure - hard) / exposure,
        "excess_service_gap": max(0.0, excess) / exposure,
    }


def weight_profiles(config):
    weights = config["weights"]
    values = tuple(weights.values())
    if set(weights) != set(COMPONENTS) or not all(isfinite(value) and value >= 0 for value in values):
        raise ValueError("Specify nonnegative finite weights for all five losses")
    if not isclose(sum(values), 1.0, abs_tol=1e-12):
        raise ValueError("Weights must sum to one")
    availability = weights["physical_outage"]
    if not (0 < availability < 1):
        raise ValueError("Physical availability weight must be between zero and one")
    profiles = {"proposed_score": weights}
    for alternative in config["availability_weight_sensitivity"]:
        if not (0 < alternative < 1) or alternative == availability:
            raise ValueError("Sensitivity weights must differ from the main candidate and lie in (0, 1)")
        scale = (1 - alternative) / (1 - availability)
        profiles[f"score_availability_{alternative:g}"] = {
            name: value * scale for name, value in weights.items()
        }
        profiles[f"score_availability_{alternative:g}"]["physical_outage"] = alternative
    return profiles


def score(losses, weights):
    weighted_loss = sum(weights[name] * losses[name] for name in COMPONENTS)
    return 100 * (1 - min(1.0, max(0.0, weighted_loss)))
