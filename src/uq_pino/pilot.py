"""Validation heuristics for Section 5.2, chosen for this implementation.

Require relative mean L2 <= 25% and contraction above two paired standard
errors. A significant reversal needs investigation. For one retry, divide
by ten on nonfinite training, divide by three for poor sample mean fit,
or triple if all eligible models are within noise. A decrease wins.
Only passing baselines with adequate mean fit vote. Every voter must
confirm stability and measurable contraction at the final coefficient.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

LAMBDA_INCREASE = 3.0
LAMBDA_DECREASE_NONFINITE = 0.1
LAMBDA_DECREASE_MEAN = 1.0 / 3.0
MEAN_REL_FAIL = 0.25
MEASURABILITY_Z = 2.0


@dataclass(frozen=True)
class ArmRecommendation:
    model: str
    factor: float
    reason: str
    finite: bool
    baseline_rel: float
    sample_rel: float
    delta_T: float
    se: float
    gate_passed: bool


@dataclass(frozen=True)
class FreezeDecision:
    candidate: float
    factor: float
    reason: str
    models_used: tuple[str, ...]


def recommend_lambda_factor(
    *,
    finite: bool,
    baseline_rel: float,
    sample_rel: float,
    delta_T: float,
    se: float,
) -> tuple[float, str]:
    """Return (factor, reason) for one architecture. delta_T is T_baseline - T_sample."""
    if not math.isfinite(baseline_rel) or baseline_rel > MEAN_REL_FAIL:
        return 1.0, "baseline_mean_not_fit"
    if not finite or not all(math.isfinite(value) for value in (baseline_rel, sample_rel, delta_T, se)):
        return LAMBDA_DECREASE_NONFINITE, "nonfinite"
    if sample_rel > MEAN_REL_FAIL:
        return LAMBDA_DECREASE_MEAN, "sample_mean_fit"
    if delta_T < -MEASURABILITY_Z * se:
        return 1.0, "variance_increase"
    if abs(delta_T) <= MEASURABILITY_Z * se:
        return LAMBDA_INCREASE, "change_within_noise"
    return 1.0, "measurable_and_stable"


def propose_shared_lambda(lambda0: float, recommendations: list[ArmRecommendation]) -> FreezeDecision:
    """Choose one lambda for both architectures and every physics arm."""
    if lambda0 <= 0.0:
        raise ValueError(f"Provisional lambda must be positive, got {lambda0}.")
    if not recommendations:
        return FreezeDecision(lambda0, 1.0, "no_pilot", ())

    voters = [
        rec
        for rec in recommendations
        if rec.gate_passed and rec.reason != "baseline_mean_not_fit"
    ]
    if not voters:
        return FreezeDecision(lambda0, 1.0, "no_passing_baseline", ())

    factors = [rec.factor for rec in voters]
    names = tuple(rec.model for rec in voters)
    if any(rec.reason == "variance_increase" for rec in voters):
        return FreezeDecision(lambda0, 1.0, "variance_increase", names)
    if any(factor < 1.0 for factor in factors):
        factor = min(factor for factor in factors if factor < 1.0)
        return FreezeDecision(lambda0 * factor, factor, "decreased_for_stability", names)
    if all(factor > 1.0 for factor in factors):
        factor = min(factors)
        return FreezeDecision(lambda0 * factor, factor, "increased_for_measurability", names)
    return FreezeDecision(lambda0, 1.0, "kept_provisional", names)

def freeze_shared_lambda(
    decision: FreezeDecision, checks: list[ArmRecommendation], *, checked_lambda: float
) -> float | None:
    """Require results at the proposed weight from every original voter."""
    if not decision.models_used or checked_lambda != decision.candidate:
        return None
    confirmed = {
        rec.model for rec in checks
        if rec.gate_passed and rec.finite and rec.reason == "measurable_and_stable"
    }
    return decision.candidate if confirmed.issuperset(decision.models_used) else None
