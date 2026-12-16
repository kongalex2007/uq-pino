"""Conformal resolution transfer baselines (Section 2.5 of PINO-Research-Extension v3).

Implements two post-hoc split conformal prediction baselines for function-space UQ and
cross-resolution transfer evaluation:
1. Millard et al. (2025/2026) weighted-L2 conformal ball with relative quadrature-weighted
   score s_i = ||u_hat_i - u_i||_{L2} / max(||u_hat_i||_{L2}, eps), plus optional log-linear
   resolution transfer regression log q(N) = a + b log N.
2. Adapted Stent & Boulle (2026) spatial-fraction conformal bands with positive variance-floored
   local scale tilde_sigma(x) = sqrt(sigma_hat(x)^2 + (floor_rel * sigma_u)^2), measuring the
   probability of covering at least a (1 - gamma) spatial fraction against target 1 - alpha.

Note on units for Stent & Boulle:
- When predictions and targets are in normalized/scaled units (where dataset RMS sigma_u_scaled = 1.0),
  pass `sigma_u=1.0` so the floor is `floor_rel * 1.0 = 1e-3`.
- When predictions and targets are in original physical units, pass the dataset training RMS `sigma_u`
  so the floor is `floor_rel * sigma_u = 1e-3 * sigma_u`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import numpy as np
import torch

from uq_pino.fourier import spatial_l2_norm


def _exact_ceil_product(n: int, frac: float) -> int:
    """Compute ceil(n * frac) without IEEE-754 decimal overshoot (e.g., 100 * 0.7)."""
    exact = Decimal(n) * Decimal(str(frac))
    return int(math.ceil(exact))


def split_conformal_quantile(
    scores: torch.Tensor | np.ndarray,
    alpha: float,
) -> float:
    """Exact finite-sample split conformal quantile at miscoverage level alpha in (0, 1).

    Computes rank k = ceil((n_cal + 1) * (1 - alpha)):
      - If k > n_cal, returns +inf (finite-sample guarantee requires full real line).
      - Otherwise returns the k-th smallest calibration score (1-indexed).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"Miscoverage alpha must lie in (0, 1), got {alpha}.")

    if isinstance(scores, torch.Tensor):
        arr = scores.detach().cpu().to(dtype=torch.float64).reshape(-1).numpy()
    else:
        arr = np.asarray(scores, dtype=np.float64).reshape(-1)

    n_cal = int(arr.size)
    if n_cal < 1:
        raise ValueError("Calibration scores must be non-empty.")
    if not np.isfinite(arr).all():
        raise ValueError("Calibration scores must all be finite.")

    # Use Decimal(1) - Decimal(str(alpha)) to avoid e.g. 1.0 - 0.3 == 0.7000000000000001.
    one_minus_alpha = Decimal("1") - Decimal(str(alpha))
    k = int(math.ceil(Decimal(n_cal + 1) * one_minus_alpha))
    if k > n_cal:
        return float("inf")
    k = max(1, k)
    sorted_scores = np.sort(arr)
    return float(sorted_scores[k - 1])


# ---------------------------------------------------------------------------
# Millard et al. Weighted-L2 Conformal Ball
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MillardCalibration:
    """Split conformal calibration object for Millard et al. weighted-L2 ball."""

    alpha: float
    n_cal: int
    q_hat: float
    eps: float
    cal_scores: torch.Tensor
    resolution: int | None = None


def millard_scores(
    u_mean: torch.Tensor,
    u_true: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute Millard et al. relative quadrature-weighted L2 nonconformity scores.

        s_i = ||u_mean_i - u_true_i||_{L2} / max(||u_mean_i||_{L2}, eps),

    with predicted solution norm in the denominator (Section 2.5) and spatial quadrature
    1 / N^2 applied once via `spatial_l2_norm`.
    """
    if u_mean.shape != u_true.shape:
        raise ValueError(f"Shape mismatch: u_mean {tuple(u_mean.shape)} vs u_true {tuple(u_true.shape)}.")
    if eps <= 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps}.")

    u_m = u_mean.to(dtype=torch.float64)
    u_t = u_true.to(dtype=torch.float64)
    err_norm = spatial_l2_norm(u_m - u_t)
    pred_norm = spatial_l2_norm(u_m).clamp_min(float(eps))
    return err_norm / pred_norm


def calibrate_millard(
    u_mean_cal: torch.Tensor,
    u_true_cal: torch.Tensor,
    alpha: float = 0.10,
    eps: float = 1e-12,
) -> MillardCalibration:
    """Calibrate Millard et al. split conformal threshold q_hat on calibration set."""
    scores = millard_scores(u_mean_cal, u_true_cal, eps=eps)
    q_hat = split_conformal_quantile(scores, alpha=alpha)
    res = int(u_mean_cal.shape[-1]) if u_mean_cal.ndim >= 2 and u_mean_cal.shape[-1] == u_mean_cal.shape[-2] else None
    return MillardCalibration(
        alpha=float(alpha),
        n_cal=int(scores.numel()),
        q_hat=q_hat,
        eps=float(eps),
        cal_scores=scores,
        resolution=res,
    )


def evaluate_millard(
    u_mean_test: torch.Tensor,
    u_true_test: torch.Tensor,
    q_hat: float,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Evaluate a Millard et al. weighted-L2 conformal threshold q_hat on test predictions."""
    scores = millard_scores(u_mean_test, u_true_test, eps=eps)
    u_m = u_mean_test.to(dtype=torch.float64)
    u_t = u_true_test.to(dtype=torch.float64)
    pred_norms = spatial_l2_norm(u_m).clamp_min(float(eps))
    abs_errors = spatial_l2_norm(u_m - u_t)

    if math.isinf(q_hat) and q_hat > 0.0:
        covered = torch.ones_like(scores, dtype=torch.bool)
        radius_abs = torch.full_like(pred_norms, float("inf"))
    else:
        covered = scores <= float(q_hat)
        radius_abs = float(q_hat) * pred_norms

    return {
        "coverage": float(covered.to(dtype=torch.float64).mean().item()),
        "n_test": int(covered.numel()),
        "q_hat": float(q_hat),
        "mean_radius_rel": float(q_hat),
        "mean_radius_abs": float(radius_abs.mean().item()),
        "median_radius_abs": float(radius_abs.median().item()),
        "covered": covered,
        "scores": scores,
        "radius_abs": radius_abs,
        "abs_errors": abs_errors,
    }


def fit_millard_resolution_regression(
    cal_resolutions: list[int] | tuple[int, ...] | np.ndarray,
    cal_quantiles: list[float] | tuple[float, ...] | np.ndarray,
) -> dict[str, Any]:
    """Fit heuristic log-linear resolution transfer regression: log q(N) = a + b * log N.

    Requires at least 2 distinct calibration resolutions with strictly positive finite quantiles.
    """
    res_arr = np.asarray(cal_resolutions, dtype=np.float64).reshape(-1)
    q_arr = np.asarray(cal_quantiles, dtype=np.float64).reshape(-1)
    if res_arr.size < 2 or res_arr.size != q_arr.size:
        raise ValueError("Need at least 2 matched (resolution, quantile) pairs.")
    if np.any(res_arr <= 0.0) or not np.isfinite(res_arr).all():
        raise ValueError("All calibration resolutions must be finite and positive.")
    if np.unique(res_arr).size < 2:
        raise ValueError("Need at least 2 distinct calibration resolutions.")
    if np.any(q_arr <= 0.0) or not np.isfinite(q_arr).all():
        raise ValueError("All calibration quantiles must be finite and strictly positive.")

    x = np.log(res_arr)
    y = np.log(q_arr)
    x_mean = float(x.mean())
    y_mean = float(y.mean())
    denom = float(np.sum((x - x_mean) ** 2))
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom)
    intercept = float(y_mean - slope * x_mean)

    y_hat = intercept + slope * x
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y_mean) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0

    def predict_quantile(target_n: int | float) -> float:
        if target_n <= 0:
            raise ValueError(f"target_n must be positive, got {target_n}.")
        return float(math.exp(intercept + slope * math.log(float(target_n))))

    return {
        "intercept": intercept,
        "slope": slope,
        "r_squared": float(r_squared),
        "cal_resolutions": [int(r) for r in res_arr.tolist()],
        "cal_quantiles": [float(q) for q in q_arr.tolist()],
        "predict_quantile": predict_quantile,
    }


def compare_millard_transfer(
    cal_32: tuple[torch.Tensor, torch.Tensor],
    cal_target: tuple[torch.Tensor, torch.Tensor],
    test_target: tuple[torch.Tensor, torch.Tensor],
    alpha: float = 0.10,
    eps: float = 1e-12,
) -> dict[str, Any]:
    """Compare frozen 32^2 Millard threshold against target-grid recalibration on test_target."""
    calib_32 = calibrate_millard(cal_32[0], cal_32[1], alpha=alpha, eps=eps)
    calib_target = calibrate_millard(cal_target[0], cal_target[1], alpha=alpha, eps=eps)

    eval_frozen = evaluate_millard(test_target[0], test_target[1], calib_32.q_hat, eps=eps)
    eval_recal = evaluate_millard(test_target[0], test_target[1], calib_target.q_hat, eps=eps)

    q_ratio = (
        float(calib_32.q_hat / calib_target.q_hat)
        if math.isfinite(calib_32.q_hat) and math.isfinite(calib_target.q_hat) and calib_target.q_hat > 0.0
        else None
    )
    abs_ratio = (
        float(eval_frozen["mean_radius_abs"] / eval_recal["mean_radius_abs"])
        if math.isfinite(eval_frozen["mean_radius_abs"])
        and math.isfinite(eval_recal["mean_radius_abs"])
        and eval_recal["mean_radius_abs"] > 0.0
        else None
    )

    return {
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "calibration_frozen_32": calib_32,
        "calibration_target": calib_target,
        "eval_frozen_32": eval_frozen,
        "eval_recalibrated": eval_recal,
        "coverage_diff_frozen_minus_recal": float(eval_frozen["coverage"] - eval_recal["coverage"]),
        "q_hat_ratio_frozen_over_recal": q_ratio,
        "mean_radius_abs_ratio_frozen_over_recal": abs_ratio,
    }


# ---------------------------------------------------------------------------
# Adapted Stent & Boulle Spatial-Fraction Conformal
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StentBoulleCalibration:
    """Split conformal calibration object for adapted Stent & Boulle spatial-fraction bands."""

    alpha: float
    gamma: float
    sigma_u: float
    floor_rel: float
    n_cal: int
    q_hat: float
    cal_scores: torch.Tensor
    resolution: int | None = None


def local_scale_with_floor(
    std_field: torch.Tensor,
    sigma_u: float,
    floor_rel: float = 1e-3,
) -> torch.Tensor:
    """Positive variance-floored local error scale: tilde_sigma(x) = sqrt(sigma_hat(x)^2 + eps^2).

    Here eps = floor_rel * sigma_u (default floor_rel = 1e-3 per Section 2.5).
    Pass `sigma_u=1.0` when working in normalized/scaled solution units where sigma_u_scaled = 1.0,
    or the training-set solution RMS `sigma_u` when working in original physical units.
    """
    if sigma_u <= 0.0 or not math.isfinite(sigma_u):
        raise ValueError(f"sigma_u must be finite and strictly positive, got {sigma_u}.")
    if floor_rel < 0.0 or not math.isfinite(floor_rel):
        raise ValueError(f"floor_rel must be finite and non-negative, got {floor_rel}.")

    eps = float(floor_rel) * float(sigma_u)
    s64 = std_field.to(dtype=torch.float64)
    return torch.sqrt(s64.pow(2) + eps * eps)


def stent_boulle_scores(
    u_mean: torch.Tensor,
    u_std: torch.Tensor,
    u_true: torch.Tensor,
    sigma_u: float,
    gamma: float = 0.10,
    floor_rel: float = 1e-3,
) -> torch.Tensor:
    """Compute adapted Stent & Boulle per-function (1 - gamma) spatial-quantile scores.

    For each function i:
      1. Pointwise normalized error e_i(x) = |u_i(x) - u_mean_i(x)| / tilde_sigma_i(x).
      2. Score s_i is the k_sp-th smallest value of e_i(x) over the H * W grid points,
         where k_sp = ceil(N_pts * (1 - gamma)), so e_i(x) <= s_i holds on at least a
         (1 - gamma) fraction of spatial points.
    """
    if not (0.0 <= gamma < 1.0):
        raise ValueError(f"Spatial miscoverage gamma must lie in [0, 1), got {gamma}.")
    if not (u_mean.shape == u_std.shape == u_true.shape):
        raise ValueError(
            f"Shape mismatch: u_mean {tuple(u_mean.shape)}, u_std {tuple(u_std.shape)}, "
            f"u_true {tuple(u_true.shape)}."
        )
    if u_mean.ndim < 2:
        raise ValueError(f"Expected spatial tensors of shape (..., H, W), got {tuple(u_mean.shape)}.")

    tilde_sigma = local_scale_with_floor(u_std, sigma_u=sigma_u, floor_rel=floor_rel)
    norm_err = (u_true.to(dtype=torch.float64) - u_mean.to(dtype=torch.float64)).abs() / tilde_sigma

    lead_shape = norm_err.shape[:-2]
    n_pts = int(norm_err.shape[-2] * norm_err.shape[-1])
    flat = norm_err.reshape(*lead_shape, n_pts)
    sorted_err, _ = torch.sort(flat, dim=-1)

    one_minus_gamma = Decimal("1") - Decimal(str(gamma))
    k_sp = int(math.ceil(Decimal(n_pts) * one_minus_gamma))
    k_sp = max(1, min(n_pts, k_sp))
    return sorted_err[..., k_sp - 1]


def calibrate_stent_boulle(
    u_mean_cal: torch.Tensor,
    u_std_cal: torch.Tensor,
    u_true_cal: torch.Tensor,
    sigma_u: float,
    alpha: float = 0.10,
    gamma: float = 0.10,
    floor_rel: float = 1e-3,
) -> StentBoulleCalibration:
    """Calibrate adapted Stent & Boulle split conformal threshold q_hat."""
    scores = stent_boulle_scores(
        u_mean_cal, u_std_cal, u_true_cal, sigma_u=sigma_u, gamma=gamma, floor_rel=floor_rel
    )
    q_hat = split_conformal_quantile(scores, alpha=alpha)
    res = int(u_mean_cal.shape[-1]) if u_mean_cal.shape[-1] == u_mean_cal.shape[-2] else None
    return StentBoulleCalibration(
        alpha=float(alpha),
        gamma=float(gamma),
        sigma_u=float(sigma_u),
        floor_rel=float(floor_rel),
        n_cal=int(scores.numel()),
        q_hat=q_hat,
        cal_scores=scores,
        resolution=res,
    )


def evaluate_stent_boulle(
    u_mean_test: torch.Tensor,
    u_std_test: torch.Tensor,
    u_true_test: torch.Tensor,
    q_hat: float,
    sigma_u: float,
    gamma: float = 0.10,
    floor_rel: float = 1e-3,
) -> dict[str, Any]:
    """Evaluate adapted Stent & Boulle bands on test predictions.

    A test function i is counted as covered iff at least a (1 - gamma) fraction of its spatial
    grid points satisfy |u_i(x) - u_mean_i(x)| <= q_hat * tilde_sigma_i(x).
    """
    if not (0.0 <= gamma < 1.0):
        raise ValueError(f"Spatial miscoverage gamma must lie in [0, 1), got {gamma}.")

    tilde_sigma = local_scale_with_floor(u_std_test, sigma_u=sigma_u, floor_rel=floor_rel)
    abs_err = (u_true_test.to(dtype=torch.float64) - u_mean_test.to(dtype=torch.float64)).abs()
    norm_err = abs_err / tilde_sigma
    scores = stent_boulle_scores(
        u_mean_test, u_std_test, u_true_test, sigma_u=sigma_u, gamma=gamma, floor_rel=floor_rel
    )

    if math.isinf(q_hat) and q_hat > 0.0:
        pt_covered = torch.ones_like(norm_err, dtype=torch.bool)
        half_width = torch.full_like(tilde_sigma, float("inf"))
    else:
        pt_covered = norm_err <= float(q_hat)
        half_width = float(q_hat) * tilde_sigma

    spatial_fraction = pt_covered.to(dtype=torch.float64).mean(dim=(-2, -1))
    covered = spatial_fraction >= (1.0 - float(gamma) - 1e-12)
    per_sample_half_width = half_width.mean(dim=(-2, -1))
    per_sample_band_width = 2.0 * per_sample_half_width

    return {
        "coverage": float(covered.to(dtype=torch.float64).mean().item()),
        "mean_spatial_fraction": float(spatial_fraction.mean().item()),
        "mean_band_width": float(per_sample_band_width.mean().item()),
        "mean_half_width": float(per_sample_half_width.mean().item()),
        "median_band_width": float(per_sample_band_width.median().item()),
        "q_hat": float(q_hat),
        "gamma": float(gamma),
        "n_test": int(covered.numel()),
        "covered": covered,
        "spatial_fraction": spatial_fraction,
        "per_sample_band_width": per_sample_band_width,
        "per_sample_half_width": per_sample_half_width,
        "scores": scores,
    }


def compare_stent_boulle_transfer(
    cal_32: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    cal_target: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    test_target: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    sigma_u: float,
    alpha: float = 0.10,
    gamma: float = 0.10,
    floor_rel: float = 1e-3,
) -> dict[str, Any]:
    """Compare frozen 32^2 Stent & Boulle threshold against target-grid recalibration.

    Each dataset tuple is `(u_mean, u_std, u_true)`.
    """
    calib_32 = calibrate_stent_boulle(
        cal_32[0], cal_32[1], cal_32[2],
        sigma_u=sigma_u, alpha=alpha, gamma=gamma, floor_rel=floor_rel,
    )
    calib_target = calibrate_stent_boulle(
        cal_target[0], cal_target[1], cal_target[2],
        sigma_u=sigma_u, alpha=alpha, gamma=gamma, floor_rel=floor_rel,
    )

    eval_frozen = evaluate_stent_boulle(
        test_target[0], test_target[1], test_target[2],
        q_hat=calib_32.q_hat, sigma_u=sigma_u, gamma=gamma, floor_rel=floor_rel,
    )
    eval_recal = evaluate_stent_boulle(
        test_target[0], test_target[1], test_target[2],
        q_hat=calib_target.q_hat, sigma_u=sigma_u, gamma=gamma, floor_rel=floor_rel,
    )

    q_ratio = (
        float(calib_32.q_hat / calib_target.q_hat)
        if math.isfinite(calib_32.q_hat) and math.isfinite(calib_target.q_hat) and calib_target.q_hat > 0.0
        else None
    )
    width_ratio = (
        float(eval_frozen["mean_band_width"] / eval_recal["mean_band_width"])
        if math.isfinite(eval_frozen["mean_band_width"])
        and math.isfinite(eval_recal["mean_band_width"])
        and eval_recal["mean_band_width"] > 0.0
        else None
    )

    return {
        "alpha": float(alpha),
        "gamma": float(gamma),
        "target_coverage": float(1.0 - alpha),
        "calibration_frozen_32": calib_32,
        "calibration_target": calib_target,
        "eval_frozen_32": eval_frozen,
        "eval_recalibrated": eval_recal,
        "coverage_diff_frozen_minus_recal": float(eval_frozen["coverage"] - eval_recal["coverage"]),
        "q_hat_ratio_frozen_over_recal": q_ratio,
        "band_width_ratio_frozen_over_recal": width_ratio,
    }
