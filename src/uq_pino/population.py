"""Exact population objective and global minimizer for the linear Fourier operator in Setting 2.

Assuming exact observed gains a_k = a_k^* = 1 / |xi_k|^2 (so observed modes cancel identically
in U - Y, U - U', and L U - f_obs) and independent circular complex Gaussian hidden draws
U_hat_k = b_k Z_k with modal variance v_k = b_k^2 on the 336 independent representatives H+:

    J_c(v) = ES_{L2}(Q_v, Y) + sum_{k in H+} ES_2(Q_k, P_k Y) + lambda_scaled * c * T_H(Q_v),

where:
- Pair energy scores (Rayleigh mean for isotropic 2D Gaussian P_k(U - Y) ~ N(0, (v_k + V_k^*) I_2)):
      ES_2(Q_k, P_k Y) = sqrt(pi / 2) * sqrt(v_k + V_k^*) - (sqrt(pi) / 2) * sqrt(v_k).
- Field energy score via the exact Laplace representation of E[sqrt(sum_k w_k E_k)] for
  E_k ~ i.i.d. Exp(1), since ||U - Y||_{L2}^2 = sum_{k in H+} 2 (v_k + V_k^*) E_k and
  ||U - U'||_{L2}^2 = sum_{k in H+} 4 v_k E_k':
      Phi(w) = E[sqrt(sum_k w_k E_k)]
             = (1 / (2 sqrt(pi))) * int_0^inf t^{-3/2} (1 - prod_k (1 + w_k t)^{-1}) dt,
      ES_{L2}(Q_v, Y) = Phi(2 (v + V^*)) - (1 / 2) Phi(4 v)
                      = sqrt(2) * Phi(v + V^*) - Phi(v).
- Hidden physics-weighted variance (both k_y = 0 and k_y > 0 representatives carry pair weight 2):
      T_H(Q_v) = 2 * sum_{k in H+} |xi_k|^4 v_k.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

from uq_pino.poisson import PoissonSetting2

SQRT_PI_OVER_2 = math.sqrt(math.pi / 2.0)
HALF_SQRT_PI = 0.5 * math.sqrt(math.pi)
INV_TWO_SQRT_PI = 1.0 / (2.0 * math.sqrt(math.pi))
SQRT_2 = math.sqrt(2.0)

ARM_C_VALUES: dict[str, float] = {
    "none": 0.0,
    "full_sample": 1.0,
    "mean_4": 1.0 / 4.0,
    "mean_16": 1.0 / 16.0,
    "unbiased_mean": 0.0,
    "observed_sample": 0.0,
}


@lru_cache(maxsize=16)
def _tan_quadrature(n_quad: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on theta in (0, pi/2) with u = tan^2(theta)."""
    if n_quad < 8:
        raise ValueError(f"n_quad must be at least 8, got {n_quad}.")
    x, w = np.polynomial.legendre.leggauss(n_quad)
    half_pi = 0.5 * math.pi
    theta = 0.5 * half_pi * (x + 1.0)
    dtheta = 0.5 * half_pi * w
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    u = (sin_t / cos_t) ** 2
    val_weight = dtheta * (2.0 / (sin_t * sin_t)) * INV_TWO_SQRT_PI
    grad_weight = dtheta * (2.0 / (cos_t * cos_t)) * INV_TWO_SQRT_PI
    return u, val_weight, grad_weight, theta


def expected_sqrt_weighted_exp(
    weights: np.ndarray,
    multiplicities: np.ndarray | None = None,
    n_quad: int = 128,
) -> tuple[float, np.ndarray]:
    """Compute Phi(w) = E[sqrt(sum_j w_j E_j)] and its exact analytic gradient dPhi/dw_j.

    When multiplicities m_j are given, each entry represents m_j independent Exp(1) variables
    sharing weight w_j, and the returned gradient is dPhi / dw_j (which includes the factor m_j).
    """
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size == 0:
        raise ValueError(f"weights must be a non-empty 1D array, got shape {w.shape}.")
    if np.any(w < 0.0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be finite and non-negative.")

    if multiplicities is None:
        m = np.ones_like(w, dtype=np.float64)
    else:
        m = np.asarray(multiplicities, dtype=np.float64)
        if m.shape != w.shape or np.any(m <= 0.0):
            raise ValueError("multiplicities must match weights shape and be strictly positive.")

    total = float(np.dot(m, w))
    if total == 0.0:
        return 0.0, np.zeros_like(w)

    w_norm = w / total  # sum_j m_j w_norm_j = 1
    u, val_weight, grad_weight, _ = _tan_quadrature(n_quad)

    # Shape: (n_quad, n_groups)
    wu = np.outer(u, w_norm)
    log_denom = np.log1p(wu)
    sum_log = log_denom @ m  # (n_quad,)

    # 1 - exp(-sum_log) = -expm1(-sum_log) avoids cancellation near theta = 0.
    phi_norm = float(np.dot(val_weight, -np.expm1(-sum_log)))

    prod_inv = np.exp(-sum_log)  # (n_quad,)
    # dPhi_norm / d(w_norm_j) = m_j * int_0^{pi/2} grad_weight * prod_inv / (1 + w_norm_j u)
    inv_one_plus = 1.0 / (1.0 + wu)
    grad_norm = m * ((grad_weight * prod_inv) @ inv_one_plus)

    sqrt_total = math.sqrt(total)
    return sqrt_total * phi_norm, grad_norm / sqrt_total


@dataclass(frozen=True)
class PopulationSpec:
    """Hidden-band spectral specification in RMS-scaled units for the 336 representatives H+."""

    sigma_u: float
    kx: np.ndarray
    ky: np.ndarray
    shells: np.ndarray
    k_sq: np.ndarray
    xi_sq: np.ndarray
    xi_4: np.ndarray
    v_star: np.ndarray
    b_star: np.ndarray
    t_star: float
    hidden_l2_star: float
    unique_k_sq: np.ndarray
    group_inverse: np.ndarray
    group_counts: np.ndarray
    group_v_star: np.ndarray
    group_b_star: np.ndarray
    group_xi_4: np.ndarray

    @classmethod
    def from_setting(cls, setting: PoissonSetting2, sigma_u: float) -> PopulationSpec:
        if not (math.isfinite(sigma_u) and sigma_u > 0.0):
            raise ValueError(f"sigma_u must be positive and finite, got {sigma_u}.")
        grid = setting.grid
        ix = grid.H_pos_ix
        iy = grid.H_pos_iy
        kx = grid.KX[ix, iy].detach().cpu().numpy().astype(np.int64)
        ky = grid.KY[ix, iy].detach().cpu().numpy().astype(np.int64)
        shells = np.maximum(np.abs(kx), np.abs(ky))
        k_sq = kx * kx + ky * ky
        xi_sq = grid.xi_sq[ix, iy].detach().cpu().numpy().astype(np.float64)
        xi_4 = grid.xi_4[ix, iy].detach().cpu().numpy().astype(np.float64)
        v_star = (setting.V_hid_grid[ix, iy].detach().cpu().numpy().astype(np.float64)) / (
            float(sigma_u) ** 2
        )
        b_star = np.sqrt(v_star)

        # Every representative in H+ (both ky > 0 and ky = 0) represents a conjugate pair {k, -k}
        # with total pair weight 2 in ||u||_{L2}^2 and T_H(Q).
        t_star = float(2.0 * np.sum(xi_4 * v_star))
        hidden_l2_star = float(2.0 * np.sum(v_star))

        unique_k_sq, first_idx, group_inverse, group_counts = np.unique(
            k_sq, return_index=True, return_inverse=True, return_counts=True
        )
        return cls(
            sigma_u=float(sigma_u),
            kx=kx,
            ky=ky,
            shells=shells,
            k_sq=k_sq,
            xi_sq=xi_sq,
            xi_4=xi_4,
            v_star=v_star,
            b_star=b_star,
            t_star=t_star,
            hidden_l2_star=hidden_l2_star,
            unique_k_sq=unique_k_sq,
            group_inverse=group_inverse,
            group_counts=group_counts.astype(np.float64),
            group_v_star=v_star[first_idx],
            group_b_star=b_star[first_idx],
            group_xi_4=xi_4[first_idx],
        )


@dataclass(frozen=True)
class PopulationObjectiveBreakdown:
    """Exact decomposition of J_c(b) and summary variance ratios at a gain vector b."""

    total: float
    field_es: float
    pair_es: float
    physics: float
    t_h_over_t_star: float
    r_l2: float
    error_to_spread_hidden: float


@dataclass(frozen=True)
class PopulationSolution:
    """Global minimizer of the linear Fourier operator population objective J_c."""

    c: float
    lambda_scaled: float
    lambda_orig: float
    sigma_u: float
    kappa_full: float
    kappa_eff: float
    scale: np.ndarray
    b_opt: np.ndarray
    variance_ratio: np.ndarray
    breakdown: PopulationObjectiveBreakdown
    grad_inf_norm: float
    converged: bool
    nit: int
    shell_variance_ratios: dict[int, float]
    max_group_asymmetry: float


def population_objective_and_grad(
    scale: np.ndarray,
    spec: PopulationSpec,
    lambda_scaled: float,
    c: float,
    *,
    n_quad: int = 128,
    grouped: bool = False,
) -> tuple[float, np.ndarray, PopulationObjectiveBreakdown]:
    """Evaluate exact J_c(s) and gradient dJ_c/ds where s_k = b_k / b_k^* >= 0."""
    if lambda_scaled < 0.0 or c < 0.0:
        raise ValueError(f"lambda_scaled and c must be non-negative, got {lambda_scaled}, {c}.")
    s = np.asarray(scale, dtype=np.float64)
    if grouped:
        v_star = spec.group_v_star
        b_star = spec.group_b_star
        xi_4 = spec.group_xi_4
        mult = spec.group_counts
    else:
        v_star = spec.v_star
        b_star = spec.b_star
        xi_4 = spec.xi_4
        mult = None

    if s.shape != v_star.shape:
        raise ValueError(f"Expected scale shape {v_star.shape}, got {s.shape}.")
    if np.any(s < 0.0) or not np.all(np.isfinite(s)):
        raise ValueError("scale must be finite and non-negative.")

    r = s * s
    v = r * v_star

    # 1. Field L2 energy score: sqrt(2) * Phi(v + V^*) - Phi(v)
    phi_uy, g_uy = expected_sqrt_weighted_exp(v + v_star, multiplicities=mult, n_quad=n_quad)
    phi_uu, g_uu = expected_sqrt_weighted_exp(v, multiplicities=mult, n_quad=n_quad)
    field_es = SQRT_2 * phi_uy - phi_uu
    grad_field = (SQRT_2 * g_uy - g_uu) * (2.0 * s * v_star)

    # 2. Summed hidden conjugate-pair energy scores
    sqrt_one_plus_r = np.sqrt(1.0 + r)
    per_pair = b_star * (SQRT_PI_OVER_2 * sqrt_one_plus_r - HALF_SQRT_PI * s)
    per_pair_grad = b_star * (SQRT_PI_OVER_2 * (s / sqrt_one_plus_r) - HALF_SQRT_PI)
    if mult is not None:
        pair_es = float(np.dot(mult, per_pair))
        grad_pair = mult * per_pair_grad
    else:
        pair_es = float(np.sum(per_pair))
        grad_pair = per_pair_grad

    # 3. Physics penalty: lambda_scaled * c * 2 * sum_{k in H+} |xi_k|^4 v_k
    coeff = 2.0 * float(lambda_scaled) * float(c)
    if mult is not None:
        t_h = float(2.0 * np.dot(mult, xi_4 * v))
        hidden_l2 = float(2.0 * np.dot(mult, v))
        grad_phys = mult * (2.0 * coeff * xi_4 * v_star * s)
    else:
        t_h = float(2.0 * np.sum(xi_4 * v))
        hidden_l2 = float(2.0 * np.sum(v))
        grad_phys = 2.0 * coeff * xi_4 * v_star * s

    physics = float(lambda_scaled) * float(c) * t_h
    total = field_es + pair_es + physics
    grad = grad_field + grad_pair + grad_phys

    t_h_ratio = t_h / spec.t_star
    r_l2 = hidden_l2 / spec.hidden_l2_star
    error_to_spread = 1.0 / r_l2 if r_l2 > 0.0 else math.inf
    breakdown = PopulationObjectiveBreakdown(
        total=total,
        field_es=field_es,
        pair_es=pair_es,
        physics=physics,
        t_h_over_t_star=t_h_ratio,
        r_l2=r_l2,
        error_to_spread_hidden=error_to_spread,
    )
    return total, grad, breakdown


def solve_population_optimum(
    spec: PopulationSpec,
    lambda_scaled: float,
    c: float,
    *,
    grouped: bool = False,
    init_scale: np.ndarray | None = None,
    n_quad: int = 128,
) -> PopulationSolution:
    """Solve for the global population minimizer b_k^*(c, lambda) via L-BFGS-B."""
    if lambda_scaled < 0.0 or c < 0.0:
        raise ValueError(f"lambda_scaled and c must be non-negative, got {lambda_scaled}, {c}.")

    dim = spec.unique_k_sq.size if grouped else spec.v_star.size
    if init_scale is None:
        x0 = np.full(dim, 0.85, dtype=np.float64)
    else:
        x0 = np.asarray(init_scale, dtype=np.float64).copy()
        if x0.shape != (dim,):
            raise ValueError(f"Expected init_scale shape {(dim,)}, got {x0.shape}.")

    def fun_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad, _ = population_objective_and_grad(
            x, spec, lambda_scaled, c, n_quad=n_quad, grouped=grouped
        )
        return val, grad

    bounds = [(1e-8, 2.0)] * dim
    res = minimize(
        fun_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 500, "maxcor": 20},
    )

    if grouped:
        full_scale = res.x[spec.group_inverse]
    else:
        full_scale = res.x.copy()

    _, full_grad, breakdown = population_objective_and_grad(
        full_scale, spec, lambda_scaled, c, n_quad=n_quad, grouped=False
    )
    grad_inf = float(np.max(np.abs(full_grad)))
    variance_ratio = full_scale * full_scale

    shell_ratios = {
        int(shell): float(np.mean(variance_ratio[spec.shells == shell]))
        for shell in np.unique(spec.shells)
    }

    max_asym = 0.0
    for g in range(spec.unique_k_sq.size):
        vals = full_scale[spec.group_inverse == g]
        if vals.size > 1:
            max_asym = max(max_asym, float(np.max(vals) - np.min(vals)))

    kappa_full = float(lambda_scaled) * spec.t_star
    return PopulationSolution(
        c=float(c),
        lambda_scaled=float(lambda_scaled),
        lambda_orig=float(lambda_scaled) / spec.sigma_u,
        sigma_u=spec.sigma_u,
        kappa_full=kappa_full,
        kappa_eff=float(c) * kappa_full,
        scale=full_scale,
        b_opt=full_scale * spec.b_star,
        variance_ratio=variance_ratio,
        breakdown=breakdown,
        grad_inf_norm=grad_inf,
        converged=bool(res.success and grad_inf < 1e-8),
        nit=int(res.nit),
        shell_variance_ratios=shell_ratios,
        max_group_asymmetry=max_asym,
    )
