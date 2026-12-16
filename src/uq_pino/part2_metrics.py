"""Part II spectral bands, per-input diagnostics, overconfidence decision rules, and paired bootstrap.

Implements Sections 2.4 and 2.5 of PINO-Research-Extension v3:
- Spectral band partitions on rfft2 layout excluding all Nyquist boundaries {16, 32, 64, 128, 256, 512}
  and splitting Band 3 by physics-grid availability in Regime B.
- Per-input modal and band diagnostics for both sample-based predictors (with signed MC-bias
  correction |u_bar_k - u_k^*|^2 - v_hat_k / M, never clamped) and analytic Gaussian predictors.
- Hilbert-space L2 and H1 Energy Scores with unbiased M(M - 1) distinct-pair spread term.
- Safe band ratio aggregation distinguishing valid, pos_error_zero_spread, zero_over_zero, and
  nonpositive_error states, plus the four-condition net-harmful overconfidence decision rule.
- Spread-binned reliability, modal interval coverage (with draw-count support flagging),
  whole-input-family paired bootstrap, and separate between-seed descriptive summaries.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy.stats import norm

from uq_pino.fourier import FourierGrid, rfft2_norm, spatial_l2_norm

NYQUIST_BOUNDARIES: tuple[int, ...] = (16, 32, 64, 128, 256, 512)


# ---------------------------------------------------------------------------
# Spectral Bands (Section 2.4)
# ---------------------------------------------------------------------------


def part2_band_masks(
    grid: FourierGrid,
    K: int = 12,
    phys_grid_n: int | None = None,
    exclude_dc: bool = True,
) -> dict[str, torch.Tensor]:
    """Build Part II spectral band masks on rfft2 layout (N, N//2 + 1).

    Bands (Section 2.4):
      - "band1": ||k||_inf <= K (excluding DC when exclude_dc=True).
      - "band2": K < ||k||_inf <= 15 (empty when K == 15).
      - "band3": ||k||_inf > 16 excluding ALL Nyquist boundaries {16, 32, 64, 128, 256, 512}
                 as well as grid.n // 2 (and phys_grid_n // 2 when phys_grid_n is provided).
      - If phys_grid_n is not None (Regime B):
          - "band3_phys":   16 < ||k||_inf < phys_grid_n // 2, excluding Nyquist boundaries.
          - "band3_beyond": ||k||_inf > phys_grid_n // 2, excluding Nyquist boundaries.

    Because Band 1 and Band 2 lie strictly inside ||k||_inf <= 15 < 16 <= N // 2 for all
    evaluation grids N in {32, 64, 128, 256}, comparing Band 1 or Band 2 across grids
    automatically compares the exact same integer Fourier mode sets.
    """
    if not (1 <= K <= 15):
        raise ValueError(f"Fourier truncation K must satisfy 1 <= K <= 15, got {K}.")
    if K >= grid.n // 2:
        raise ValueError(f"K={K} must be strictly less than grid Nyquist {grid.n // 2}.")

    k_inf = grid.k_inf
    boundaries = set(NYQUIST_BOUNDARIES) | {grid.n // 2}
    if phys_grid_n is not None:
        if phys_grid_n % 2 != 0 or phys_grid_n < 32:
            raise ValueError(f"phys_grid_n must be an even integer >= 32, got {phys_grid_n}.")
        boundaries.add(phys_grid_n // 2)

    is_nyquist_boundary = torch.zeros_like(grid.mask_dc)
    for b in boundaries:
        is_nyquist_boundary = is_nyquist_boundary | (k_inf == b)

    band1 = (k_inf <= K) & (~grid.mask_dc) if exclude_dc else (k_inf <= K)
    band2 = (k_inf > K) & (k_inf <= 15)
    band3 = (k_inf > 16) & (~is_nyquist_boundary)

    masks: dict[str, torch.Tensor] = {
        "band1": band1,
        "band2": band2,
        "band3": band3,
    }

    if phys_grid_n is not None:
        phys_nyq = phys_grid_n // 2
        masks["band3_phys"] = (k_inf > 16) & (k_inf < phys_nyq) & (~is_nyquist_boundary)
        masks["band3_beyond"] = (k_inf > phys_nyq) & (~is_nyquist_boundary)

    return masks


def common_mode_mask(
    grid_a: FourierGrid,
    grid_b: FourierGrid,
    band_name: str,
    K: int = 12,
    phys_grid_n: int | None = None,
    exclude_dc: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return matched (mask_a, mask_b) selecting identical integer wavevectors on both grids."""
    masks_a = part2_band_masks(grid_a, K=K, phys_grid_n=phys_grid_n, exclude_dc=exclude_dc)
    masks_b = part2_band_masks(grid_b, K=K, phys_grid_n=phys_grid_n, exclude_dc=exclude_dc)
    if band_name not in masks_a or band_name not in masks_b:
        raise KeyError(f"Unknown band_name '{band_name}'. Available: {list(masks_a.keys())}.")

    shared_limit = min(grid_a.n, grid_b.n) // 2
    mask_a = masks_a[band_name] & (grid_a.k_inf < shared_limit)
    mask_b = masks_b[band_name] & (grid_b.k_inf < shared_limit)
    return mask_a, mask_b


def check_band_measurability(
    truth_power_band: float,
    total_l2_power: float,
    solver_floor: float,
    truth_h1_power_band: float | None = None,
    total_h1_power: float | None = None,
) -> dict[str, Any]:
    """Evaluate Stage 0 band measurability gate (Section 2.2).

    A band is measurable iff:
      1. truth_power_band >= 1e4 * solver_floor, AND
      2. truth_power_band >= 0.005 * total_l2_power (0.5% of L2 energy)
         OR (truth_h1_power_band >= 0.05 * total_h1_power (5% of H1 energy)).
    """
    above_floor = truth_power_band >= 1e4 * solver_floor
    l2_frac = truth_power_band / total_l2_power if total_l2_power > 0.0 else 0.0
    l2_ok = l2_frac >= 0.005

    h1_frac = None
    h1_ok = False
    if truth_h1_power_band is not None and total_h1_power is not None and total_h1_power > 0.0:
        h1_frac = truth_h1_power_band / total_h1_power
        h1_ok = h1_frac >= 0.05

    return {
        "measurable": bool(above_floor and (l2_ok or h1_ok)),
        "above_solver_floor": bool(above_floor),
        "l2_fraction": float(l2_frac),
        "h1_fraction": None if h1_frac is None else float(h1_frac),
        "passes_l2_threshold": bool(l2_ok),
        "passes_h1_threshold": bool(h1_ok),
    }


# ---------------------------------------------------------------------------
# Hilbert-Space Norms and Energy Scores (Section 2.5)
# ---------------------------------------------------------------------------


def spectral_h1_sq(u_hat: torch.Tensor, grid: FourierGrid) -> torch.Tensor:
    """Squared H^1 norm ||u||_{H1}^2 = ||u||_{L2}^2 + ||grad u||_{L2}^2 on rfft2 layout."""
    power = u_hat.real.pow(2) + u_hat.imag.pow(2)
    w = grid.hermitian_weights.to(device=u_hat.device, dtype=power.dtype)
    h1_mult = 1.0 + grid.xi_sq.to(device=u_hat.device, dtype=power.dtype)
    return (w * h1_mult * power).sum(dim=(-2, -1))


def hilbert_energy_score(
    U: torch.Tensor,
    y: torch.Tensor,
    grid: FourierGrid,
    norm_type: str = "l2",
) -> torch.Tensor:
    """Unbiased Hilbert-space Energy Score in L2 or H1 with M(M - 1) distinct-pair spread term.

        ES_M(Q, y) = (1 / M) sum_i ||U_i - y|| - (1 / (M (M - 1))) sum_{i < j} ||U_i - U_j||.

    Args:
        U: Ensemble predictions of shape (..., M, N, N), with M >= 2.
        y: Ground-truth targets of shape (..., N, N).
        grid: FourierGrid matching (N, N).
        norm_type: "l2" or "h1".
    """
    M = U.shape[-3]
    if M < 2:
        raise ValueError(f"Energy score requires M >= 2 draws, got M={M}.")
    norm_key = norm_type.lower()
    if norm_key not in ("l2", "h1"):
        raise ValueError(f"Unsupported norm_type '{norm_type}'; expected 'l2' or 'h1'.")

    U64 = U.to(dtype=torch.float64)
    y64 = y.to(dtype=torch.float64)

    if norm_key == "l2":
        term1 = spatial_l2_norm(U64 - y64.unsqueeze(-3)).mean(dim=-1)
        pair_sum = torch.zeros_like(term1)
        for i in range(M - 1):
            diff = U64[..., i : i + 1, :, :] - U64[..., i + 1 :, :, :]
            pair_sum = pair_sum + spatial_l2_norm(diff).sum(dim=-1)
        term2 = pair_sum / float(M * (M - 1))
        return term1 - term2

    U_hat = rfft2_norm(U64)
    y_hat = rfft2_norm(y64)
    term1 = spectral_h1_sq(U_hat - y_hat.unsqueeze(-3), grid).clamp_min(0.0).sqrt().mean(dim=-1)
    pair_sum = torch.zeros_like(term1)
    for i in range(M - 1):
        diff_hat = U_hat[..., i : i + 1, :, :] - U_hat[..., i + 1 :, :, :]
        pair_sum = pair_sum + spectral_h1_sq(diff_hat, grid).clamp_min(0.0).sqrt().sum(dim=-1)
    term2 = pair_sum / float(M * (M - 1))
    return term1 - term2


# ---------------------------------------------------------------------------
# Safe Ratios and 4-Condition Overconfidence Decision Rule (Section 2.5)
# ---------------------------------------------------------------------------


def safe_band_ratio(
    E_B: float,
    V_B: float,
    zero_tol: float = 1e-30,
) -> dict[str, Any]:
    """Safely compute band error-to-spread ratio r_B = E_B / V_B and log quantities.

    Status categories:
      - "valid":                 E_B > zero_tol and V_B > zero_tol
      - "pos_error_zero_spread": E_B > zero_tol and V_B <= zero_tol (r_B = inf, log_r_B = None)
      - "zero_over_zero":        |E_B| <= zero_tol and V_B <= zero_tol (r_B = None)
      - "nonpositive_error":     E_B <= zero_tol (except zero_over_zero; e.g. negative MC-corrected E_B)
      - "non_finite":            E_B or V_B is NaN or infinite
    """
    e = float(E_B)
    v = float(V_B)
    if not (math.isfinite(e) and math.isfinite(v)):
        return {
            "status": "non_finite",
            "E_B": e,
            "V_B": v,
            "r_B": None,
            "log_r_B": None,
            "abs_log_r_B": None,
        }

    if abs(e) <= zero_tol and v <= zero_tol:
        return {
            "status": "zero_over_zero",
            "E_B": e,
            "V_B": v,
            "r_B": None,
            "log_r_B": None,
            "abs_log_r_B": None,
        }

    if e <= zero_tol:
        return {
            "status": "nonpositive_error",
            "E_B": e,
            "V_B": v,
            "r_B": None,
            "log_r_B": None,
            "abs_log_r_B": None,
        }

    if v <= zero_tol:
        return {
            "status": "pos_error_zero_spread",
            "E_B": e,
            "V_B": v,
            "r_B": float("inf"),
            "log_r_B": None,
            "abs_log_r_B": None,
        }

    r_b = e / v
    log_r = math.log(r_b)
    return {
        "status": "valid",
        "E_B": e,
        "V_B": v,
        "r_B": float(r_b),
        "log_r_B": float(log_r),
        "abs_log_r_B": float(abs(log_r)),
    }


def classify_overconfidence_shift(
    E0: float,
    V0: float,
    E_lam: float,
    V_lam: float,
    measurable: bool = True,
    zero_tol: float = 1e-30,
) -> dict[str, Any]:
    """Apply the Section 2.5 four-condition decision rule comparing physics vs no-physics baseline.

    Computes dlog_E, dlog_V, dlog_r = dlog_E - dlog_V, and delta_abs_log_r = |log r_lam| - |log r_0|
    only when required logs are defined.

    Classifications:
      - "unmeasurable":               not measurable (failed Stage 0 measurability gate)
      - "undefined":                  any required ratio/log is undefined
      - "net_harmful_overconfidence": all four hold: dlog_V < 0, dlog_r > 0, r_lam > 1,
                                      |log r_lam| > |log r_0|
      - "overshoot_improving":        first three hold (dlog_V < 0, dlog_r > 0, r_lam > 1)
                                      and |log r_lam| <= |log r_0|
      - "improved_calibration":       |log r_lam| < |log r_0| (e.g. (4, 1) -> (1, 0.5))
      - "other_worsened":             otherwise (e.g., worsening underconfidence)
    """
    base = safe_band_ratio(E0, V0, zero_tol=zero_tol)
    phys = safe_band_ratio(E_lam, V_lam, zero_tol=zero_tol)

    dlog_E = (
        float(math.log(E_lam) - math.log(E0))
        if (math.isfinite(E0) and math.isfinite(E_lam) and E0 > zero_tol and E_lam > zero_tol)
        else None
    )
    dlog_V = (
        float(math.log(V_lam) - math.log(V0))
        if (math.isfinite(V0) and math.isfinite(V_lam) and V0 > zero_tol and V_lam > zero_tol)
        else None
    )

    if base["status"] != "valid" or phys["status"] != "valid":
        return {
            "classification": "unmeasurable" if not measurable else "undefined",
            "measurable": bool(measurable),
            "base": base,
            "phys": phys,
            "dlog_E": dlog_E,
            "dlog_V": dlog_V,
            "dlog_r": None,
            "delta_abs_log_r": None,
            "r0": base["r_B"],
            "r_lam": phys["r_B"],
            "abs_log_r_0": base["abs_log_r_B"],
            "abs_log_r_lam": phys["abs_log_r_B"],
            "conditions": None,
        }

    assert dlog_E is not None and dlog_V is not None
    dlog_r = float(dlog_E - dlog_V)
    abs_log_r_0 = float(base["abs_log_r_B"])
    abs_log_r_lam = float(phys["abs_log_r_B"])
    delta_abs_log_r = float(abs_log_r_lam - abs_log_r_0)
    r_lam = float(phys["r_B"])

    c1 = dlog_V < 0.0
    c2 = dlog_r > 0.0
    c3 = r_lam > 1.0
    c4 = abs_log_r_lam > abs_log_r_0
    conditions = {
        "variance_contracted": c1,
        "ratio_increased": c2,
        "overconfident_after_physics": c3,
        "abs_log_ratio_worsened": c4,
    }

    if not measurable:
        label = "unmeasurable"
    elif c1 and c2 and c3 and c4:
        label = "net_harmful_overconfidence"
    elif c1 and c2 and c3 and (not c4):
        label = "overshoot_improving"
    elif abs_log_r_lam < abs_log_r_0:
        label = "improved_calibration"
    else:
        label = "other_worsened"

    return {
        "classification": label,
        "measurable": bool(measurable),
        "base": base,
        "phys": phys,
        "dlog_E": dlog_E,
        "dlog_V": dlog_V,
        "dlog_r": dlog_r,
        "delta_abs_log_r": delta_abs_log_r,
        "r0": float(base["r_B"]),
        "r_lam": r_lam,
        "abs_log_r_0": abs_log_r_0,
        "abs_log_r_lam": abs_log_r_lam,
        "conditions": conditions,
    }


# ---------------------------------------------------------------------------
# Per-Input Modal and Band Diagnostics (Section 2.5)
# ---------------------------------------------------------------------------


def compute_per_input_band_metrics(
    u_draws: torch.Tensor | None,
    u_true: torch.Tensor,
    grid: FourierGrid,
    K: int = 12,
    phys_grid_n: int | None = None,
    analytic_mean: torch.Tensor | None = None,
    analytic_v_k: torch.Tensor | None = None,
    zero_tol: float = 1e-30,
) -> dict[str, Any]:
    """Compute per-input modal, band, and Hilbert-space diagnostics in float64.

    Supports both:
      - Sample-based predictors: pass `u_draws` of shape (B, M, N, N) with M >= 2.
        Uses signed MC-corrected squared mean error |u_bar_k - u_k^*|^2 - v_hat_k / M
        without clamping, alongside raw squared error, unbiased modal variance v_hat_k,
        and L2/H1 Energy Scores.
      - Analytic Gaussian predictors: pass `u_draws=None`, `analytic_mean` of shape (B, N, N),
        and `analytic_v_k` of shape (B, N, N//2 + 1).
    """
    sample_mode = u_draws is not None
    analytic_mode = (analytic_mean is not None) or (analytic_v_k is not None)
    if sample_mode == analytic_mode:
        raise ValueError(
            "Provide either u_draws (sample-based) OR both analytic_mean and analytic_v_k (analytic)."
        )
    if u_true.ndim != 3 or u_true.shape[-2:] != (grid.n, grid.n):
        raise ValueError(f"Expected u_true shape (B, {grid.n}, {grid.n}), got {tuple(u_true.shape)}.")

    B = int(u_true.shape[0])
    dev = u_true.device
    u_true64 = u_true.to(dtype=torch.float64)
    u_true_hat = rfft2_norm(u_true64)  # (B, N, N//2+1)
    truth_power_k = u_true_hat.real.pow(2) + u_true_hat.imag.pow(2)

    w = grid.hermitian_weights.to(device=dev, dtype=torch.float64)
    h1_mult = 1.0 + grid.xi_sq.to(device=dev, dtype=torch.float64)

    if sample_mode:
        assert u_draws is not None
        if u_draws.ndim != 4 or u_draws.shape[0] != B or u_draws.shape[-2:] != (grid.n, grid.n):
            raise ValueError(
                f"Expected u_draws shape ({B}, M, {grid.n}, {grid.n}), got {tuple(u_draws.shape)}."
            )
        M = int(u_draws.shape[1])
        if M < 2:
            raise ValueError(f"Sample-based diagnostics require M >= 2 draws, got M={M}.")

        u_draws64 = u_draws.to(device=dev, dtype=torch.float64)
        u_hat = rfft2_norm(u_draws64)  # (B, M, N, N//2+1)
        u_bar_hat = u_hat.mean(dim=-3)
        centered = u_hat - u_bar_hat.unsqueeze(-3)
        v_hat_k = (centered.real.pow(2) + centered.imag.pow(2)).sum(dim=-3) / float(M - 1)
        diff_mean = u_bar_hat - u_true_hat
        raw_err_k = diff_mean.real.pow(2) + diff_mean.imag.pow(2)
        corr_err_k = raw_err_k - v_hat_k / float(M)
        # Expected draw power per mode: (1/M) sum_i |u_hat_i|^2
        spurious_power_k = (u_hat.real.pow(2) + u_hat.imag.pow(2)).mean(dim=-3)

        es_l2 = hilbert_energy_score(u_draws64, u_true64, grid, norm_type="l2")
        es_h1 = hilbert_energy_score(u_draws64, u_true64, grid, norm_type="h1")
        n_draws_val: int | None = M
    else:
        if analytic_mean is None or analytic_v_k is None:
            raise ValueError("Analytic mode requires both analytic_mean and analytic_v_k.")
        if analytic_mean.shape != (B, grid.n, grid.n):
            raise ValueError(
                f"Expected analytic_mean shape {(B, grid.n, grid.n)}, got {tuple(analytic_mean.shape)}."
            )
        if analytic_v_k.shape != (B, grid.n, grid.n // 2 + 1):
            raise ValueError(
                f"Expected analytic_v_k shape {(B, grid.n, grid.n // 2 + 1)}, got {tuple(analytic_v_k.shape)}."
            )
        u_bar_hat = rfft2_norm(analytic_mean.to(device=dev, dtype=torch.float64))
        v_hat_k = analytic_v_k.to(device=dev, dtype=torch.float64)
        diff_mean = u_bar_hat - u_true_hat
        raw_err_k = diff_mean.real.pow(2) + diff_mean.imag.pow(2)
        corr_err_k = raw_err_k.clone()
        spurious_power_k = (u_bar_hat.real.pow(2) + u_bar_hat.imag.pow(2)) + v_hat_k
        es_l2 = None
        es_h1 = None
        n_draws_val = None

    masks = part2_band_masks(grid, K=K, phys_grid_n=phys_grid_n, exclude_dc=True)
    bands_out: dict[str, dict[str, Any]] = {}

    for name, mask in masks.items():
        mask_dev = mask.to(device=dev)
        n_modes = int(mask_dev.sum().item())
        wm = w * mask_dev.to(dtype=torch.float64)

        E_corr_pi = (wm * corr_err_k).sum(dim=(-2, -1))
        E_raw_pi = (wm * raw_err_k).sum(dim=(-2, -1))
        V_pi = (wm * v_hat_k).sum(dim=(-2, -1))
        truth_pi = (wm * truth_power_k).sum(dim=(-2, -1))
        truth_h1_pi = (wm * h1_mult * truth_power_k).sum(dim=(-2, -1))
        spurious_pi = (wm * spurious_power_k).sum(dim=(-2, -1))

        if n_modes > 0:
            nonpos_mode_count = int((corr_err_k[:, mask_dev] <= 0.0).sum().item())
            nonpos_mean_mode_count = int((corr_err_k.mean(dim=0)[mask_dev] <= 0.0).sum().item())
            nonpos_band_count = int((E_corr_pi <= 0.0).sum().item())
        else:
            nonpos_mode_count = 0
            nonpos_mean_mode_count = 0
            nonpos_band_count = 0

        E_corr_mean = float(E_corr_pi.mean().item())
        E_raw_mean = float(E_raw_pi.mean().item())
        V_mean = float(V_pi.mean().item())

        bands_out[name] = {
            "available": n_modes > 0,
            "n_modes": n_modes,
            "E_B_corr_per_input": E_corr_pi,
            "E_B_raw_per_input": E_raw_pi,
            "V_B_per_input": V_pi,
            "truth_power_B_per_input": truth_pi,
            "truth_h1_power_B_per_input": truth_h1_pi,
            "spurious_power_B_per_input": spurious_pi,
            "E_B_corr": E_corr_mean,
            "E_B_raw": E_raw_mean,
            "V_B": V_mean,
            "truth_power_B": float(truth_pi.mean().item()),
            "truth_h1_power_B": float(truth_h1_pi.mean().item()),
            "spurious_power_B": float(spurious_pi.mean().item()),
            "ratio_corr": safe_band_ratio(E_corr_mean, V_mean, zero_tol=zero_tol),
            "ratio_raw": safe_band_ratio(E_raw_mean, V_mean, zero_tol=zero_tol),
            "nonpositive_corrected_mode_count": nonpos_mode_count,
            "nonpositive_corrected_mean_mode_count": nonpos_mean_mode_count,
            "nonpositive_corrected_band_count": nonpos_band_count,
        }

    # Full-field L2 and H1 diagnostics per input
    truth_l2_sq = (w * truth_power_k).sum(dim=(-2, -1))
    truth_h1_sq = (w * h1_mult * truth_power_k).sum(dim=(-2, -1))
    l2_sq_raw = (w * raw_err_k).sum(dim=(-2, -1))
    l2_sq_corr = (w * corr_err_k).sum(dim=(-2, -1))
    l2_var = (w * v_hat_k).sum(dim=(-2, -1))
    h1_sq_raw = (w * h1_mult * raw_err_k).sum(dim=(-2, -1))
    h1_sq_corr = (w * h1_mult * corr_err_k).sum(dim=(-2, -1))
    h1_var = (w * h1_mult * v_hat_k).sum(dim=(-2, -1))

    rel_l2_raw = (l2_sq_raw / truth_l2_sq.clamp_min(zero_tol)).sqrt()
    rel_h1_raw = (h1_sq_raw / truth_h1_sq.clamp_min(zero_tol)).sqrt()
    rel_l2_sq_corr = l2_sq_corr / truth_l2_sq.clamp_min(zero_tol)
    rel_h1_sq_corr = h1_sq_corr / truth_h1_sq.clamp_min(zero_tol)
    rel_l2_corr = torch.where(
        rel_l2_sq_corr > 0.0,
        rel_l2_sq_corr.clamp_min(0.0).sqrt(),
        torch.full_like(rel_l2_sq_corr, float("nan")),
    )
    rel_h1_corr = torch.where(
        rel_h1_sq_corr > 0.0,
        rel_h1_sq_corr.clamp_min(0.0).sqrt(),
        torch.full_like(rel_h1_sq_corr, float("nan")),
    )

    return {
        "n_inputs": B,
        "n_draws": n_draws_val,
        "grid_n": grid.n,
        "K": int(K),
        "phys_grid_n": phys_grid_n,
        "bands": bands_out,
        "field": {
            "truth_l2_sq_per_input": truth_l2_sq,
            "truth_h1_sq_per_input": truth_h1_sq,
            "l2_sq_err_raw_per_input": l2_sq_raw,
            "l2_sq_err_corr_per_input": l2_sq_corr,
            "l2_var_per_input": l2_var,
            "h1_sq_err_raw_per_input": h1_sq_raw,
            "h1_sq_err_corr_per_input": h1_sq_corr,
            "h1_var_per_input": h1_var,
            "rel_l2_err_raw_per_input": rel_l2_raw,
            "rel_h1_err_raw_per_input": rel_h1_raw,
            "rel_l2_sq_err_corr_per_input": rel_l2_sq_corr,
            "rel_h1_sq_err_corr_per_input": rel_h1_sq_corr,
            "rel_l2_err_corr_per_input": rel_l2_corr,
            "rel_h1_err_corr_per_input": rel_h1_corr,
            "es_l2_per_input": es_l2,
            "es_h1_per_input": es_h1,
            "mean_rel_l2_err_raw": float(rel_l2_raw.mean().item()),
            "mean_rel_h1_err_raw": float(rel_h1_raw.mean().item()),
            "mean_es_l2": None if es_l2 is None else float(es_l2.mean().item()),
            "mean_es_h1": None if es_h1 is None else float(es_h1.mean().item()),
        },
        "modal": {
            "v_hat_k": v_hat_k,
            "raw_err_k": raw_err_k,
            "corr_err_k": corr_err_k,
            "truth_power_k": truth_power_k,
        },
    }


# ---------------------------------------------------------------------------
# Distributional Diagnostics (Section 2.5)
# ---------------------------------------------------------------------------


def spread_binned_reliability(
    var_vals: torch.Tensor | np.ndarray,
    sq_err_vals: torch.Tensor | np.ndarray,
    n_bins: int = 10,
    binning: str = "quantile",
) -> dict[str, Any]:
    """Bin squared prediction errors against predictive variances for reliability diagrams.

    Supports `binning="quantile"` (equal-count quantile bins) and `binning="log"`
    (log-spaced bins over strictly positive variances).
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
    v = (
        var_vals.detach().cpu().to(torch.float64).reshape(-1).numpy()
        if isinstance(var_vals, torch.Tensor)
        else np.asarray(var_vals, dtype=np.float64).reshape(-1)
    )
    e = (
        sq_err_vals.detach().cpu().to(torch.float64).reshape(-1).numpy()
        if isinstance(sq_err_vals, torch.Tensor)
        else np.asarray(sq_err_vals, dtype=np.float64).reshape(-1)
    )
    if v.shape != e.shape or v.size == 0:
        raise ValueError("var_vals and sq_err_vals must be non-empty and have matching size.")
    if not (np.isfinite(v).all() and np.isfinite(e).all()):
        raise ValueError("var_vals and sq_err_vals must contain only finite values.")

    if binning == "quantile":
        edges = np.quantile(v, np.linspace(0.0, 1.0, n_bins + 1))
        edges = np.unique(edges)
        if edges.size < 2:
            edges = np.array([float(v.min()), float(v.max()) + 1e-15], dtype=np.float64)
    elif binning == "log":
        pos = v[v > 0.0]
        if pos.size == 0:
            raise ValueError("Log binning requires at least one strictly positive variance value.")
        lo, hi = float(pos.min()), float(pos.max())
        if lo == hi:
            edges = np.array([lo, hi * (1.0 + 1e-12)], dtype=np.float64)
        else:
            edges = np.geomspace(lo, hi, n_bins + 1)
    else:
        raise ValueError(f"Unsupported binning '{binning}'; expected 'quantile' or 'log'.")

    n_actual = int(edges.size - 1)
    mean_var: list[float] = []
    mean_sq_err: list[float] = []
    counts: list[int] = []
    ratios: list[float | None] = []

    for b in range(n_actual):
        lo_edge, hi_edge = edges[b], edges[b + 1]
        if b < n_actual - 1:
            sel = (v >= lo_edge) & (v < hi_edge)
        else:
            sel = (v >= lo_edge) & (v <= hi_edge)
        cnt = int(sel.sum())
        counts.append(cnt)
        if cnt > 0:
            mv = float(v[sel].mean())
            me = float(e[sel].mean())
            mean_var.append(mv)
            mean_sq_err.append(me)
            ratios.append(float(me / mv) if mv > 0.0 else None)
        else:
            mean_var.append(float("nan"))
            mean_sq_err.append(float("nan"))
            ratios.append(None)

    return {
        "binning": binning,
        "bin_edges": edges.tolist(),
        "mean_var": mean_var,
        "mean_sq_err": mean_sq_err,
        "counts": counts,
        "ratios": ratios,
    }


def modal_interval_coverage(
    u_draws: torch.Tensor | None,
    u_true: torch.Tensor,
    grid: FourierGrid,
    mask: torch.Tensor,
    nominal_levels: tuple[float, ...] = (0.5, 0.8, 0.9),
    analytic_mean: torch.Tensor | None = None,
    analytic_var_real: torch.Tensor | None = None,
    analytic_var_imag: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Evaluate empirical modal interval coverage for Re and Im parts on positive representatives.

    Restricts `mask` to unique positive conjugate representatives (excluding DC, Nyquist, and
    conjugate-duplicate negative k_x entries on k_y = 0).

    For sample-based ensembles of size M, flags nominal levels exceeding (M - 1) / (M + 1)
    as unsupported by the draw count (e.g., M = 5 Deep Ensemble supports up to 4/6 = 66.7%).
    """
    sample_mode = u_draws is not None
    analytic_mode = analytic_mean is not None
    if sample_mode == analytic_mode:
        raise ValueError("Provide either u_draws OR (analytic_mean, analytic_var_real, analytic_var_imag).")

    dev = u_true.device
    pos_mask = (
        mask.to(device=dev)
        & ((grid.KY.to(device=dev) > 0) | ((grid.KY.to(device=dev) == 0) & (grid.KX.to(device=dev) > 0)))
        & (~grid.mask_dc.to(device=dev))
        & (~grid.mask_nyquist.to(device=dev))
    )
    ix, iy = torch.nonzero(pos_mask, as_tuple=True)
    n_modes = int(ix.numel())
    if n_modes == 0:
        raise ValueError("No positive non-DC non-Nyquist Fourier representatives in mask.")

    u_true_hat = rfft2_norm(u_true.to(dtype=torch.float64))
    true_re = u_true_hat[:, ix, iy].real  # (B, n_modes)
    true_im = u_true_hat[:, ix, iy].imag  # (B, n_modes)

    levels_out: dict[float, dict[str, Any]] = {}

    if sample_mode:
        assert u_draws is not None
        M = int(u_draws.shape[1])
        if M < 2:
            raise ValueError(f"Interval coverage requires M >= 2 draws, got M={M}.")
        max_supported = float(M - 1) / float(M + 1)
        u_hat = rfft2_norm(u_draws.to(device=dev, dtype=torch.float64))
        draws_re = u_hat[:, :, ix, iy].real  # (B, M, n_modes)
        draws_im = u_hat[:, :, ix, iy].imag  # (B, M, n_modes)

        for lvl in nominal_levels:
            lvl_f = float(lvl)
            if not (0.0 < lvl_f < 1.0):
                raise ValueError(f"Nominal level must lie in (0, 1), got {lvl_f}.")
            q_lo = 0.5 * (1.0 - lvl_f)
            q_hi = 0.5 * (1.0 + lvl_f)
            lo_re = torch.quantile(draws_re, q_lo, dim=1)
            hi_re = torch.quantile(draws_re, q_hi, dim=1)
            lo_im = torch.quantile(draws_im, q_lo, dim=1)
            hi_im = torch.quantile(draws_im, q_hi, dim=1)

            cov_re_pi = ((true_re >= lo_re) & (true_re <= hi_re)).to(torch.float64).mean(dim=-1)
            cov_im_pi = ((true_im >= lo_im) & (true_im <= hi_im)).to(torch.float64).mean(dim=-1)
            supported = bool(lvl_f <= max_supported + 1e-12)
            note = (
                ""
                if supported
                else f"Nominal level {lvl_f:.2f} exceeds max supported {(M - 1) / (M + 1):.4f} for M={M} draws (dof={M - 1})."
            )
            levels_out[lvl_f] = {
                "nominal": lvl_f,
                "supported": supported,
                "max_supported_level": max_supported,
                "dof": M - 1,
                "note": note,
                "coverage_real": float(cov_re_pi.mean().item()),
                "coverage_imag": float(cov_im_pi.mean().item()),
                "coverage_combined": float(0.5 * (cov_re_pi.mean().item() + cov_im_pi.mean().item())),
                "coverage_real_per_input": cov_re_pi,
                "coverage_imag_per_input": cov_im_pi,
            }
        return {
            "mode": "sample",
            "n_draws": M,
            "n_pos_modes": n_modes,
            "max_supported_level": max_supported,
            "levels": levels_out,
        }

    # Analytic Gaussian intervals
    if analytic_mean is None or analytic_var_real is None or analytic_var_imag is None:
        raise ValueError("Analytic mode requires analytic_mean, analytic_var_real, and analytic_var_imag.")
    mean_hat = rfft2_norm(analytic_mean.to(device=dev, dtype=torch.float64))
    mu_re = mean_hat[:, ix, iy].real
    mu_im = mean_hat[:, ix, iy].imag
    sd_re = analytic_var_real.to(device=dev, dtype=torch.float64)[:, ix, iy].clamp_min(0.0).sqrt()
    sd_im = analytic_var_imag.to(device=dev, dtype=torch.float64)[:, ix, iy].clamp_min(0.0).sqrt()

    for lvl in nominal_levels:
        lvl_f = float(lvl)
        if not (0.0 < lvl_f < 1.0):
            raise ValueError(f"Nominal level must lie in (0, 1), got {lvl_f}.")
        z = float(norm.ppf(0.5 * (1.0 + lvl_f)))
        cov_re_pi = ((true_re - mu_re).abs() <= z * sd_re).to(torch.float64).mean(dim=-1)
        cov_im_pi = ((true_im - mu_im).abs() <= z * sd_im).to(torch.float64).mean(dim=-1)
        levels_out[lvl_f] = {
            "nominal": lvl_f,
            "supported": True,
            "max_supported_level": 1.0,
            "dof": None,
            "note": "",
            "coverage_real": float(cov_re_pi.mean().item()),
            "coverage_imag": float(cov_im_pi.mean().item()),
            "coverage_combined": float(0.5 * (cov_re_pi.mean().item() + cov_im_pi.mean().item())),
            "coverage_real_per_input": cov_re_pi,
            "coverage_imag_per_input": cov_im_pi,
        }

    return {
        "mode": "analytic",
        "n_draws": None,
        "n_pos_modes": n_modes,
        "max_supported_level": 1.0,
        "levels": levels_out,
    }


# ---------------------------------------------------------------------------
# Whole-Input-Family Paired Bootstrap & Between-Seed Summary (Section 2.5)
# ---------------------------------------------------------------------------


def _extract_ev_arrays(d: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if "E" in d and "V" in d:
        e_raw, v_raw = d["E"], d["V"]
    elif "E_B_corr_per_input" in d and "V_B_per_input" in d:
        e_raw, v_raw = d["E_B_corr_per_input"], d["V_B_per_input"]
    else:
        raise KeyError("Expected keys ('E', 'V') or ('E_B_corr_per_input', 'V_B_per_input').")

    e_arr = (
        e_raw.detach().cpu().to(torch.float64).reshape(-1).numpy()
        if isinstance(e_raw, torch.Tensor)
        else np.asarray(e_raw, dtype=np.float64).reshape(-1)
    )
    v_arr = (
        v_raw.detach().cpu().to(torch.float64).reshape(-1).numpy()
        if isinstance(v_raw, torch.Tensor)
        else np.asarray(v_raw, dtype=np.float64).reshape(-1)
    )
    if e_arr.shape != v_arr.shape:
        raise ValueError(f"Mismatched E and V shapes: {e_arr.shape} vs {v_arr.shape}.")
    return e_arr, v_arr


def _ci_summary(point: float | None, boot_samples: np.ndarray, alpha_ci: float) -> dict[str, Any]:
    """Compute percentile CI; omit endpoints if any resample is undefined (never silently drop)."""
    n_undef = int((~np.isfinite(boot_samples)).sum())
    if point is not None and not math.isfinite(point):
        point = None
    if n_undef == 0 and boot_samples.size > 0:
        q_lo = 100.0 * (0.5 * alpha_ci)
        q_hi = 100.0 * (1.0 - 0.5 * alpha_ci)
        lo, hi = np.percentile(boot_samples, [q_lo, q_hi])
        low_val: float | None = float(lo)
        high_val: float | None = float(hi)
    else:
        low_val, high_val = None, None
    return {
        "estimate": point,
        "low": low_val,
        "high": high_val,
        "n_undefined_resamples": n_undef,
    }


def paired_bootstrap_band_comparison(
    base_per_input: dict[str, Any],
    phys_per_input: dict[str, Any],
    n_boot: int = 2000,
    seed: int = 0,
    measurable: bool = True,
    alpha_ci: float = 0.05,
    zero_tol: float = 1e-30,
) -> dict[str, Any]:
    """Whole-input-family paired bootstrap for Section 2.5 band calibration shift.

    Resamples whole input indices `idx` of shape (n_boot, N_inputs) once so baseline and
    physics arms stay strictly paired on every resample. Marks uncertain signs or threshold
    crossings (CI straddling 0 for dlog_V, dlog_r, delta_abs_log_r, or straddling 1 for r_lam)
    as "inconclusive".
    """
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}.")
    if not (0.0 < alpha_ci < 1.0):
        raise ValueError(f"alpha_ci must lie in (0, 1), got {alpha_ci}.")

    e0_arr, v0_arr = _extract_ev_arrays(base_per_input)
    el_arr, vl_arr = _extract_ev_arrays(phys_per_input)
    n_inputs = int(e0_arr.size)
    if el_arr.size != n_inputs or n_inputs < 2:
        raise ValueError(
            f"Need matched arrays with >= 2 inputs, got base={n_inputs}, phys={el_arr.size}."
        )

    # Point estimate on full held-out inputs
    e0_pt = float(e0_arr.mean())
    v0_pt = float(v0_arr.mean())
    el_pt = float(el_arr.mean())
    vl_pt = float(vl_arr.mean())
    point_res = classify_overconfidence_shift(
        e0_pt, v0_pt, el_pt, vl_pt, measurable=measurable, zero_tol=zero_tol
    )

    # Paired bootstrap resamples of whole input indices
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_inputs, size=(n_boot, n_inputs))

    e0_b = e0_arr[idx].mean(axis=1)
    v0_b = v0_arr[idx].mean(axis=1)
    el_b = el_arr[idx].mean(axis=1)
    vl_b = vl_arr[idx].mean(axis=1)

    valid_e = (e0_b > zero_tol) & (el_b > zero_tol)
    valid_v = (v0_b > zero_tol) & (vl_b > zero_tol)
    valid_0 = (e0_b > zero_tol) & (v0_b > zero_tol)
    valid_l = (el_b > zero_tol) & (vl_b > zero_tol)
    valid_all = valid_0 & valid_l

    dlog_E_b = np.full(n_boot, np.nan, dtype=np.float64)
    dlog_V_b = np.full(n_boot, np.nan, dtype=np.float64)
    r0_b = np.full(n_boot, np.nan, dtype=np.float64)
    r_lam_b = np.full(n_boot, np.nan, dtype=np.float64)
    dlog_r_b = np.full(n_boot, np.nan, dtype=np.float64)
    delta_abs_log_r_b = np.full(n_boot, np.nan, dtype=np.float64)

    dlog_E_b[valid_e] = np.log(el_b[valid_e]) - np.log(e0_b[valid_e])
    dlog_V_b[valid_v] = np.log(vl_b[valid_v]) - np.log(v0_b[valid_v])
    r0_b[valid_0] = e0_b[valid_0] / v0_b[valid_0]
    r_lam_b[valid_l] = el_b[valid_l] / vl_b[valid_l]
    dlog_r_b[valid_all] = dlog_E_b[valid_all] - dlog_V_b[valid_all]
    delta_abs_log_r_b[valid_all] = (
        np.abs(np.log(r_lam_b[valid_all])) - np.abs(np.log(r0_b[valid_all]))
    )

    # Classification fractions across bootstrap resamples
    c1_b = valid_all & (dlog_V_b < 0.0)
    c2_b = valid_all & (dlog_r_b > 0.0)
    c3_b = valid_all & (r_lam_b > 1.0)
    c4_b = valid_all & (delta_abs_log_r_b > 0.0)

    is_harmful = c1_b & c2_b & c3_b & c4_b
    is_overshoot = c1_b & c2_b & c3_b & (~c4_b)
    is_improved = valid_all & (~(c1_b & c2_b & c3_b)) & (delta_abs_log_r_b < 0.0)
    is_other = valid_all & (~is_harmful) & (~is_overshoot) & (~is_improved)
    is_undef = ~valid_all

    boot_fracs = {
        "net_harmful_overconfidence": float(is_harmful.mean()),
        "overshoot_improving": float(is_overshoot.mean()),
        "improved_calibration": float(is_improved.mean()),
        "other_worsened": float(is_other.mean()),
        "undefined": float(is_undef.mean()),
    }

    ci_E0 = _ci_summary(e0_pt, e0_b, alpha_ci)
    ci_V0 = _ci_summary(v0_pt, v0_b, alpha_ci)
    ci_El = _ci_summary(el_pt, el_b, alpha_ci)
    ci_Vl = _ci_summary(vl_pt, vl_b, alpha_ci)
    ci_dlog_E = _ci_summary(point_res["dlog_E"], dlog_E_b, alpha_ci)
    ci_dlog_V = _ci_summary(point_res["dlog_V"], dlog_V_b, alpha_ci)
    ci_dlog_r = _ci_summary(point_res["dlog_r"], dlog_r_b, alpha_ci)
    ci_delta_abs = _ci_summary(point_res["delta_abs_log_r"], delta_abs_log_r_b, alpha_ci)
    ci_r0 = _ci_summary(point_res["r0"], r0_b, alpha_ci)
    ci_r_lam = _ci_summary(point_res["r_lam"], r_lam_b, alpha_ci)

    # Bootstrap-calibrated decision rule: mark uncertain signs/crossings inconclusive.
    if not measurable:
        decision = "unmeasurable"
    elif (
        point_res["classification"] == "undefined"
        or ci_dlog_V["low"] is None
        or ci_dlog_r["low"] is None
        or ci_delta_abs["low"] is None
        or ci_r_lam["low"] is None
    ):
        decision = "inconclusive"
    else:
        c1_yes = ci_dlog_V["high"] < 0.0
        c1_no = ci_dlog_V["low"] >= 0.0
        c2_yes = ci_dlog_r["low"] > 0.0
        c2_no = ci_dlog_r["high"] <= 0.0
        c3_yes = ci_r_lam["low"] > 1.0
        c3_no = ci_r_lam["high"] <= 1.0
        c4_yes = ci_delta_abs["low"] > 0.0
        c4_no = ci_delta_abs["high"] < 0.0

        any_first3_no = c1_no or c2_no or c3_no

        if c1_yes and c2_yes and c3_yes and c4_yes:
            decision = "net_harmful_overconfidence"
        elif c1_yes and c2_yes and c3_yes and c4_no:
            decision = "overshoot_improving"
        elif c4_no and any_first3_no:
            decision = "improved_calibration"
        elif c4_yes and any_first3_no:
            decision = "other_worsened"
        else:
            decision = "inconclusive"

    return {
        "n_inputs": n_inputs,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha_ci": float(alpha_ci),
        "measurable": bool(measurable),
        "point": point_res,
        "decision": decision,
        "bootstrap_classification_fractions": boot_fracs,
        "intervals": {
            "E0": ci_E0,
            "V0": ci_V0,
            "E_lam": ci_El,
            "V_lam": ci_Vl,
            "dlog_E": ci_dlog_E,
            "dlog_V": ci_dlog_V,
            "dlog_r": ci_dlog_r,
            "delta_abs_log_r": ci_delta_abs,
            "r0": ci_r0,
            "r_lam": ci_r_lam,
        },
    }


def summarize_across_seeds(
    seed_records: list[dict[str, Any]],
    keys: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Descriptive mean and sample SD (ddof=1) across seeds, kept separate from paired bootstrap CIs."""
    if len(seed_records) == 0:
        raise ValueError("seed_records must be non-empty.")

    if keys is None:
        detected: list[str] = []
        seen: set[str] = set()
        for rec in seed_records:
            for k, v in rec.items():
                if k not in seen and isinstance(v, (int, float, np.number)) and not isinstance(v, bool):
                    seen.add(k)
                    detected.append(k)
        target_keys = detected
    else:
        target_keys = list(keys)

    metrics_summary: dict[str, dict[str, Any]] = {}
    for k in target_keys:
        vals: list[float] = []
        n_missing = 0
        for rec in seed_records:
            v = rec.get(k, None)
            if v is None or isinstance(v, bool):
                n_missing += 1
                continue
            fv = float(v)
            if math.isfinite(fv):
                vals.append(fv)
            else:
                n_missing += 1

        if len(vals) == 0:
            metrics_summary[k] = {
                "mean": None,
                "sd": None,
                "min": None,
                "max": None,
                "n_valid": 0,
                "n_missing": n_missing,
                "values": [],
            }
        else:
            arr = np.asarray(vals, dtype=np.float64)
            sd_val = float(arr.std(ddof=1)) if arr.size >= 2 else None
            metrics_summary[k] = {
                "mean": float(arr.mean()),
                "sd": sd_val,
                "min": float(arr.min()),
                "max": float(arr.max()),
                "n_valid": int(arr.size),
                "n_missing": n_missing,
                "values": vals,
            }

    return {
        "n_seeds": len(seed_records),
        "metrics": metrics_summary,
    }
