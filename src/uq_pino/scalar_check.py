"""One-coordinate numerical check from Section 3 of PINO-Class-Project v3.

For Y ~ N(0, 1) and forecast X ~ N(0, sigma^2) with mean fixed at zero and unit squared-residual
weight, the population objective is:
    J_c(sigma) = sqrt(2 / pi) * sqrt(1 + sigma^2) - sigma / sqrt(pi) + c * sigma^2.

Since J_c''(sigma) = sqrt(2 / pi) * (1 + sigma^2)^{-3/2} + 2c > 0 on [0, inf), J_c is strictly
convex and has a unique minimizer sigma_*(c) in (0, 1] for all c >= 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
INV_SQRT_PI = 1.0 / math.sqrt(math.pi)


@dataclass(frozen=True)
class ScalarTableRow:
    """One row of the Section 3 scalar numerical check table."""

    label: str
    c: float
    sigma_star: float
    optimal_variance: float
    error_to_spread_ratio: float
    objective_value: float
    grad_abs_error: float


def scalar_objective(sigma: float, c: float) -> float:
    """Evaluate J_c(sigma) = sqrt(2/pi) * sqrt(1 + sigma^2) - sigma/sqrt(pi) + c * sigma^2."""
    return SQRT_2_OVER_PI * math.sqrt(1.0 + sigma * sigma) - sigma * INV_SQRT_PI + c * sigma * sigma


def scalar_objective_grad(sigma: float, c: float) -> float:
    """First derivative J_c'(sigma)."""
    return SQRT_2_OVER_PI * sigma / math.sqrt(1.0 + sigma * sigma) - INV_SQRT_PI + 2.0 * c * sigma


def scalar_objective_hess(sigma: float, c: float) -> float:
    """Second derivative J_c''(sigma) > 0."""
    return SQRT_2_OVER_PI * ((1.0 + sigma * sigma) ** (-1.5)) + 2.0 * c


def solve_scalar_minimizer(c: float, tol: float = 1e-14, max_iter: int = 100) -> float:
    """Find the unique minimizer sigma_*(c) of J_c(sigma) on [0, 1] via safeguarded Newton."""
    if c < 0.0:
        raise ValueError(f"Penalty coefficient c must be non-negative, got {c}.")
    if c == 0.0:
        return 1.0

    # Bracket [lo, hi] where J_c'(lo) < 0 < J_c'(hi)
    lo, hi = 0.0, 1.0
    sigma = 0.5
    for _ in range(max_iter):
        g = scalar_objective_grad(sigma, c)
        if abs(g) <= tol:
            return sigma
        if g < 0.0:
            lo = sigma
        else:
            hi = sigma
        h = scalar_objective_hess(sigma, c)
        cand = sigma - g / h
        if lo < cand < hi:
            sigma = cand
        else:
            sigma = 0.5 * (lo + hi)
    return sigma


def reproduce_scalar_table() -> list[ScalarTableRow]:
    """Reproduce the four-row scalar table from Section 3 of PINO-Class-Project v3."""
    specs = [
        ("None or unbiased mean in expectation", 0.0),
        ("Mean of 16", 1.0 / 16.0),
        ("Mean of 4", 1.0 / 4.0),
        ("Individual samples", 1.0),
    ]
    rows: list[ScalarTableRow] = []
    for label, c in specs:
        sigma_star = solve_scalar_minimizer(c)
        var = sigma_star * sigma_star
        rows.append(
            ScalarTableRow(
                label=label,
                c=c,
                sigma_star=sigma_star,
                optimal_variance=var,
                error_to_spread_ratio=1.0 / var,
                objective_value=scalar_objective(sigma_star, c),
                grad_abs_error=abs(scalar_objective_grad(sigma_star, c)),
            )
        )
    return rows
