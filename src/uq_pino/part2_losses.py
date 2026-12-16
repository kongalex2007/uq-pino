"""Part II losses, Sobolev preconditioning, three-way Poisson residuals, and scale helpers.

Implements the Part II training and evaluation objectives from PINO-Research-Extension v3:
- Quadrature-normalized spatial H^1 norm and unbiased Hilbert Energy Scores in L^2 and H^1
  with M(M-1) ordered distinct pairs (unordered pairs i < j divided by M(M-1)).
- Three-way Poisson residuals on periodic grids (Section 4.1 guardrail 4):
    1. exact:          R_k = |xi_k|^2 U_hat_k - f_hat_k  (DC = 0)
    2. target_shifted: R_k = |xi_k|^2 (U_hat_k - f_hat_k / D_h(k))  (DC = 0)
    3. fd5:            R_k = D_h(k) U_hat_k - f_hat_k  (DC = 0)
- Sobolev preconditioning P = (I - Delta)^{-s/2} in Fourier space and scale matching
  lambda_H = lambda_raw * (1 + xi_ref^2)^s (Section 3 & Section 4.1 guardrail 3).
- Dimensionless weight conversions for energy-score PNO and squared-L^2 Deep Ensemble (Section 2.1).
- Unified Part II physics loss across arms ("none", "sample", "finite_mean", "unbiased_mean",
  "deterministic") with negative-batch monitoring and no clamping on the unbiased mean estimator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from uq_pino.fourier import (
    FourierGrid,
    rfft2_norm,
    spatial_l2_norm,
    spatial_l2_sq,
    spectral_l2_sq,
)
from uq_pino.losses import (
    physics_loss_finite_mean,
    physics_loss_full_sample,
    physics_loss_unbiased_mean,
)

PART2_PHYSICS_ARMS = ("none", "sample", "finite_mean", "unbiased_mean", "deterministic")
POISSON_RESIDUAL_MODES = ("exact", "target_shifted", "fd5")


@dataclass(frozen=True)
class Part2PhysicsLossResult:
    """Per-input and batch physics loss summary with unbiased-estimator diagnostics."""

    per_input: torch.Tensor
    mean: torch.Tensor
    negative_input_fraction: float
    is_batch_negative: bool


def _rfft2_xi_sq_and_weights(
    h: int,
    w: int,
    dtype: torch.dtype,
    device: torch.device,
    grid: FourierGrid | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (xi_sq, hermitian_weights) on rfft2 layout for spatial shape (h, w)."""
    if grid is not None:
        if (grid.n, grid.n) != (h, w):
            raise ValueError(
                f"Provided grid has shape ({grid.n}, {grid.n}), which does not match tensor shape ({h}, {w})."
            )
        return (
            grid.xi_sq.to(device=device, dtype=dtype),
            grid.hermitian_weights.to(device=device, dtype=dtype),
        )

    if h < 2 or w < 2:
        raise ValueError(f"Spatial dimensions must be at least 2, got ({h}, {w}).")

    kx = torch.round(torch.fft.fftfreq(h, d=1.0, device=device) * h).to(dtype)
    ky = torch.round(torch.fft.rfftfreq(w, d=1.0, device=device) * w).to(dtype)
    KX, KY = torch.meshgrid(kx, ky, indexing="ij")
    two_pi_sq = (2.0 * math.pi) ** 2
    xi_sq = two_pi_sq * (KX.pow(2) + KY.pow(2))

    ny = w // 2 + 1
    w_y = torch.full((ny,), 2.0, dtype=dtype, device=device)
    w_y[0] = 1.0
    if w % 2 == 0:
        w_y[-1] = 1.0
    weights = w_y.unsqueeze(0).expand(h, ny)
    return xi_sq, weights


def spatial_h1_sq(
    u: torch.Tensor,
    grid: FourierGrid | None = None,
) -> torch.Tensor:
    r"""Quadrature-normalized squared spatial H^1 norm on dynamic (H, W).

    Computes
        ||u||_{H^1}^2 = ||u||_{L^2}^2 + ||\nabla u||_{L^2}^2
                      = sum_k w_k (1 + |xi_k|^2) |u_hat_k|^2,
    using quadrature-normalized rfft2 (norm="forward") and Hermitian weights w_k.
    """
    if u.ndim < 2:
        raise ValueError(f"Expected tensor with at least 2 spatial dims, got shape {tuple(u.shape)}.")
    h, w = int(u.shape[-2]), int(u.shape[-1])
    u_hat = rfft2_norm(u)
    xi_sq, weights = _rfft2_xi_sq_and_weights(h, w, u_hat.real.dtype, u.device, grid=grid)
    power = u_hat.real.pow(2) + u_hat.imag.pow(2)
    return (weights * (1.0 + xi_sq) * power).sum(dim=(-2, -1))


def spatial_h1_norm(
    u: torch.Tensor,
    grid: FourierGrid | None = None,
    eps: float = 0.0,
) -> torch.Tensor:
    """Spatial H^1 norm ||u||_{H^1} = sqrt(||u||_{H^1}^2 [+ eps])."""
    if eps < 0.0:
        raise ValueError(f"eps must be non-negative, got {eps}.")
    sq = spatial_h1_sq(u, grid=grid)
    if eps > 0.0:
        return (sq + eps).sqrt()
    return sq.sqrt()


def _validate_energy_score_inputs(
    U: torch.Tensor,
    y: torch.Tensor,
    chunk_pairs: int | None,
) -> tuple[int, int, int]:
    if U.ndim < 3:
        raise ValueError(f"Expected U of shape (..., M, H, W), got {tuple(U.shape)}.")
    if y.shape != U.shape[:-3] + U.shape[-2:]:
        raise ValueError(
            f"Expected y of shape {tuple(U.shape[:-3] + U.shape[-2:])} to match U {tuple(U.shape)}, "
            f"got {tuple(y.shape)}."
        )
    M = int(U.shape[-3])
    if M < 2:
        raise ValueError(f"Hilbert energy score requires M >= 2 draws, got M={M}.")
    if chunk_pairs is not None and chunk_pairs < 1:
        raise ValueError(f"chunk_pairs must be positive when provided, got {chunk_pairs}.")
    return M, int(U.shape[-2]), int(U.shape[-1])


def hilbert_energy_score_l2(
    U: torch.Tensor,
    y: torch.Tensor,
    chunk_pairs: int | None = None,
) -> torch.Tensor:
    """Unbiased Hilbert Energy Score in L^2 on arbitrary grids (H, W).

    ES_{L^2}(U, y) = (1/M) sum_i ||U_i - y||_{L^2}
                     - (1/(M(M-1))) sum_{i < j} ||U_i - U_j||_{L^2}.

    Args:
        U: Ensemble draws of shape (..., M, H, W), with M >= 2.
        y: Target fields of shape (..., H, W).
        chunk_pairs: Optional chunk size over unordered pairs i < j to bound peak memory.

    Returns:
        Per-input energy score tensor of shape (...).
    """
    M, _, _ = _validate_energy_score_inputs(U, y, chunk_pairs)
    term1 = spatial_l2_norm(U - y.unsqueeze(-3)).mean(dim=-1)

    idx_i, idx_j = torch.triu_indices(M, M, offset=1, device=U.device)
    if chunk_pairs is None or chunk_pairs >= idx_i.numel():
        pair_sum = spatial_l2_norm(U[..., idx_i, :, :] - U[..., idx_j, :, :]).sum(dim=-1)
    else:
        pair_sum = torch.zeros_like(term1)
        for start in range(0, idx_i.numel(), chunk_pairs):
            ci = idx_i[start : start + chunk_pairs]
            cj = idx_j[start : start + chunk_pairs]
            pair_sum = pair_sum + spatial_l2_norm(U[..., ci, :, :] - U[..., cj, :, :]).sum(dim=-1)

    return term1 - pair_sum / (M * (M - 1))


def hilbert_energy_score_h1(
    U: torch.Tensor,
    y: torch.Tensor,
    grid: FourierGrid | None = None,
    chunk_pairs: int | None = None,
    eps: float = 0.0,
) -> torch.Tensor:
    """Unbiased Hilbert Energy Score in H^1 on arbitrary grids (H, W).

    ES_{H^1}(U, y) = (1/M) sum_i ||U_i - y||_{H^1}
                     - (1/(M(M-1))) sum_{i < j} ||U_i - U_j||_{H^1}.

    Computes rfft2_norm(U) and rfft2_norm(y) once and evaluates pairwise differences in
    Fourier space, which is algebraically identical to pairwise spatial H^1 norms while
    avoiding O(M^2) repeated FFTs.

    Args:
        U: Ensemble draws of shape (..., M, H, W), with M >= 2.
        y: Target fields of shape (..., H, W).
        grid: Optional FourierGrid matching (H, W).
        chunk_pairs: Optional chunk size over unordered pairs i < j to bound peak memory.
        eps: Optional non-negative smoothing constant inside sqrt.

    Returns:
        Per-input energy score tensor of shape (...).
    """
    if eps < 0.0:
        raise ValueError(f"eps must be non-negative, got {eps}.")
    M, h, w = _validate_energy_score_inputs(U, y, chunk_pairs)

    U_hat = rfft2_norm(U)
    y_hat = rfft2_norm(y)
    xi_sq, weights = _rfft2_xi_sq_and_weights(h, w, U_hat.real.dtype, U.device, grid=grid)
    h1_weight = weights * (1.0 + xi_sq)

    def _spectral_h1_norm(diff_hat: torch.Tensor) -> torch.Tensor:
        sq = (h1_weight * (diff_hat.real.pow(2) + diff_hat.imag.pow(2))).sum(dim=(-2, -1))
        return (sq + eps).sqrt() if eps > 0.0 else sq.sqrt()

    term1 = _spectral_h1_norm(U_hat - y_hat.unsqueeze(-3)).mean(dim=-1)

    idx_i, idx_j = torch.triu_indices(M, M, offset=1, device=U.device)
    if chunk_pairs is None or chunk_pairs >= idx_i.numel():
        pair_sum = _spectral_h1_norm(U_hat[..., idx_i, :, :] - U_hat[..., idx_j, :, :]).sum(dim=-1)
    else:
        pair_sum = torch.zeros_like(term1)
        for start in range(0, idx_i.numel(), chunk_pairs):
            ci = idx_i[start : start + chunk_pairs]
            cj = idx_j[start : start + chunk_pairs]
            pair_sum = pair_sum + _spectral_h1_norm(
                U_hat[..., ci, :, :] - U_hat[..., cj, :, :]
            ).sum(dim=-1)

    return term1 - pair_sum / (M * (M - 1))


def fd5_symbol(grid: FourierGrid) -> torch.Tensor:
    """Fourier symbol of the 5-point finite-difference negative Laplacian on [0, 1)^2.

    D_h(k) = (4 / h^2) * (sin^2(pi * k_x * h) + sin^2(pi * k_y * h)), where h = 1 / N.
    Shape is (N, N // 2 + 1) on rfft2 layout.
    """
    h = 1.0 / float(grid.n)
    kx = grid.KX.to(dtype=grid.dtype)
    ky = grid.KY.to(dtype=grid.dtype)
    sx = torch.sin(math.pi * kx * h).pow(2)
    sy = torch.sin(math.pi * ky * h).pow(2)
    return (4.0 / (h * h)) * (sx + sy)


def _prepare_poisson_spectra(
    U: torch.Tensor,
    f: torch.Tensor,
    grid: FourierGrid,
) -> tuple[torch.Tensor, torch.Tensor]:
    if U.shape[-2:] != (grid.n, grid.n) or f.shape[-2:] != (grid.n, grid.n):
        raise ValueError(
            f"Expected spatial shape ({grid.n}, {grid.n}), got U={tuple(U.shape)} and f={tuple(f.shape)}."
        )
    U_hat = rfft2_norm(U)
    f_hat = rfft2_norm(f)
    if U_hat.ndim == f_hat.ndim + 1:
        f_hat = f_hat.unsqueeze(-3)
    elif U_hat.ndim != f_hat.ndim:
        raise ValueError(
            f"Incompatible tensor ranks for U {tuple(U.shape)} and f {tuple(f.shape)}."
        )
    return U_hat, f_hat


def poisson_residual_exact_hat(
    U: torch.Tensor,
    f: torch.Tensor,
    grid: FourierGrid,
) -> torch.Tensor:
    """Exact spectral Poisson residual R_k = |xi_k|^2 U_hat_k - f_hat_k with DC set to 0."""
    U_hat, f_hat = _prepare_poisson_spectra(U, f, grid)
    real_dtype = U_hat.real.dtype
    xi_sq = grid.xi_sq.to(device=U_hat.device, dtype=real_dtype)
    nonzero = (~grid.mask_dc).to(device=U_hat.device, dtype=real_dtype)
    return nonzero * (xi_sq * U_hat - f_hat)


def poisson_residual_target_shifted_hat(
    U: torch.Tensor,
    f: torch.Tensor,
    grid: FourierGrid,
) -> torch.Tensor:
    """Pure target-mismatch Poisson residual (Section 4.1 guardrail 4).

    Uses the exact spectral weight |L_k|^2 = |xi_k|^4 with the 5-point FD shifted target
    t_k = f_hat_k / D_h(k) on nonzero modes:
        R_k = |xi_k|^2 (U_hat_k - f_hat_k / D_h(k))  for k != 0,   R_0 = 0.
    """
    U_hat, f_hat = _prepare_poisson_spectra(U, f, grid)
    real_dtype = U_hat.real.dtype
    dh = fd5_symbol(grid).to(device=U_hat.device, dtype=real_dtype)
    inv_dh = torch.where(dh > 0.0, 1.0 / dh.clamp_min(1e-30), torch.zeros_like(dh))
    xi_sq = grid.xi_sq.to(device=U_hat.device, dtype=real_dtype)
    # xi_sq[0, 0] == 0 so DC is identically zero.
    return xi_sq * (U_hat - f_hat * inv_dh)


def poisson_residual_fd5_hat(
    U: torch.Tensor,
    f: torch.Tensor,
    grid: FourierGrid,
) -> torch.Tensor:
    """Natural 5-point finite-difference Poisson residual R_k = D_h(k) U_hat_k - f_hat_k (DC = 0)."""
    U_hat, f_hat = _prepare_poisson_spectra(U, f, grid)
    real_dtype = U_hat.real.dtype
    dh = fd5_symbol(grid).to(device=U_hat.device, dtype=real_dtype)
    nonzero = (~grid.mask_dc).to(device=U_hat.device, dtype=real_dtype)
    return nonzero * (dh * U_hat - f_hat)


def poisson_residual_hat_by_mode(
    U: torch.Tensor,
    f: torch.Tensor,
    grid: FourierGrid,
    residual_mode: str = "exact",
) -> torch.Tensor:
    """Dispatch three-way Poisson residual by mode in {'exact', 'target_shifted', 'fd5'}."""
    if residual_mode == "exact":
        return poisson_residual_exact_hat(U, f, grid)
    if residual_mode == "target_shifted":
        return poisson_residual_target_shifted_hat(U, f, grid)
    if residual_mode == "fd5":
        return poisson_residual_fd5_hat(U, f, grid)
    raise ValueError(
        f"Unknown Poisson residual_mode {residual_mode!r}. Expected one of {POISSON_RESIDUAL_MODES}."
    )


def sobolev_multiplier(grid: FourierGrid, s: float = 2.0) -> torch.Tensor:
    """Fourier multiplier of P = (I - Delta)^{-s/2}: (1 + |xi_k|^2)^{-s/2}."""
    return (1.0 + grid.xi_sq).pow(-0.5 * float(s))


def apply_sobolev_filter_hat(
    R_hat: torch.Tensor,
    grid: FourierGrid,
    s: float = 2.0,
) -> torch.Tensor:
    """Apply P = (I - Delta)^{-s/2} in rfft2 Fourier space. Returns R_hat unchanged when s == 0."""
    if float(s) == 0.0:
        return R_hat
    mult = sobolev_multiplier(grid, s=float(s)).to(device=R_hat.device, dtype=R_hat.real.dtype)
    return mult * R_hat


def sobolev_scale_match(lambda_raw: float, xi_ref: float, s: float = 2.0) -> float:
    """Match raw L^2 and H^{-s} physics strengths at reference frequency xi_ref.

    Because ||P R||_{L^2}^2 weights mode k by (1 + |xi_k|^2)^{-s}, matching the modal weight
    at |xi_k| = xi_ref gives
        lambda_H = lambda_raw * (1 + xi_ref^2)^s.
    For s = 2 (elliptic H^{-2} preconditioning), lambda_H = lambda_raw * (1 + xi_ref^2)^2.
    """
    if lambda_raw < 0.0:
        raise ValueError(f"lambda_raw must be non-negative, got {lambda_raw}.")
    if xi_ref < 0.0:
        raise ValueError(f"xi_ref must be non-negative, got {xi_ref}.")
    return float(lambda_raw) * ((1.0 + float(xi_ref) ** 2) ** float(s))


def pno_lambda_from_tilde(lambda_tilde: float, sigma_u: float, l_ref_sq: float) -> float:
    """Convert dimensionless PNO weight lambda_tilde to original-units lambda_orig.

    In original units, the energy score scales linearly with sigma_u while the squared
    physics residual scales quadratically with sigma_u^2:
        ES_orig + lambda_orig * ||R_orig||^2
            = sigma_u * (ES_scaled + (lambda_orig * sigma_u) * ||R_scaled||^2).
    With dimensionless weight lambda_tilde = lambda_orig * sigma_u * |L_ref|^2:
        lambda_orig = lambda_tilde / (sigma_u * |L_ref|^2).
    """
    if lambda_tilde < 0.0:
        raise ValueError(f"lambda_tilde must be non-negative, got {lambda_tilde}.")
    if sigma_u <= 0.0:
        raise ValueError(f"sigma_u must be positive, got {sigma_u}.")
    if l_ref_sq <= 0.0:
        raise ValueError(f"l_ref_sq must be positive, got {l_ref_sq}.")
    return float(lambda_tilde) / (float(sigma_u) * float(l_ref_sq))


def pno_lambda_scaled_from_tilde(lambda_tilde: float, sigma_u: float, l_ref_sq: float) -> float:
    """Convert dimensionless PNO weight lambda_tilde to RMS-scaled training weight lambda_scaled.

    Since ES_orig = sigma_u * ES_scaled and ||R_orig||^2 = sigma_u^2 * ||R_scaled||^2,
    dividing the objective by sigma_u gives
        lambda_scaled = lambda_orig * sigma_u = lambda_tilde / |L_ref|^2.
    """
    lambda_orig = pno_lambda_from_tilde(lambda_tilde, sigma_u, l_ref_sq)
    return lambda_orig * float(sigma_u)


def pno_tilde_from_lambda(lambda_orig: float, sigma_u: float, l_ref_sq: float) -> float:
    """Inverse of pno_lambda_from_tilde: lambda_tilde = lambda_orig * sigma_u * |L_ref|^2."""
    if lambda_orig < 0.0:
        raise ValueError(f"lambda_orig must be non-negative, got {lambda_orig}.")
    if sigma_u <= 0.0:
        raise ValueError(f"sigma_u must be positive, got {sigma_u}.")
    if l_ref_sq <= 0.0:
        raise ValueError(f"l_ref_sq must be positive, got {l_ref_sq}.")
    return float(lambda_orig) * float(sigma_u) * float(l_ref_sq)


def de_lambda_from_tilde(lambda_tilde_de: float, l_ref_sq: float) -> float:
    """Convert dimensionless Deep Ensemble weight lambda_tilde_DE to lambda_DE.

    For a deterministic squared-L^2 data loss, both data and physics terms scale as sigma_u^2,
    so lambda_DE_scaled = lambda_DE_orig = lambda_tilde_DE / |L_ref|^2 (no sigma_u factor).
    """
    if lambda_tilde_de < 0.0:
        raise ValueError(f"lambda_tilde_de must be non-negative, got {lambda_tilde_de}.")
    if l_ref_sq <= 0.0:
        raise ValueError(f"l_ref_sq must be positive, got {l_ref_sq}.")
    return float(lambda_tilde_de) / float(l_ref_sq)


def de_tilde_from_lambda(lambda_de: float, l_ref_sq: float) -> float:
    """Inverse of de_lambda_from_tilde: lambda_tilde_DE = lambda_DE * |L_ref|^2."""
    if lambda_de < 0.0:
        raise ValueError(f"lambda_de must be non-negative, got {lambda_de}.")
    if l_ref_sq <= 0.0:
        raise ValueError(f"l_ref_sq must be positive, got {l_ref_sq}.")
    return float(lambda_de) * float(l_ref_sq)


def compute_part2_physics_loss(
    R_hat: torch.Tensor,
    grid: FourierGrid,
    arm: str,
    sobolev_s: float = 0.0,
) -> Part2PhysicsLossResult:
    """Compute unified Part II physics penalty with optional Sobolev preconditioning.

    Applies P = (I - Delta)^{-sobolev_s/2} to R_hat BEFORE taking squared L^2 norms:
      - "none":          zeros matching the batch shape
      - "sample":        (1/M) sum_i ||P R_i||_{L^2}^2
      - "finite_mean":   ||P R_bar||_{L^2}^2
      - "unbiased_mean": ||P R_bar||_{L^2}^2 - v_hat_{PR} / M  (UNCLAMPED)
      - "deterministic": ||P R||_{L^2}^2  (for deterministic Deep Ensemble members)

    Args:
        R_hat: Complex residual spectrum of shape (..., M, N, N//2 + 1) for stochastic arms
            or (..., N, N//2 + 1) for deterministic / none arms.
        grid: FourierGrid matching the trailing spatial spectrum (N, N//2 + 1).
        arm: One of PART2_PHYSICS_ARMS.
        sobolev_s: Sobolev preconditioning order s (0.0 for raw L^2, 2.0 for H^{-2}).

    Returns:
        Part2PhysicsLossResult(per_input, mean, negative_input_fraction, is_batch_negative).
    """
    if arm not in PART2_PHYSICS_ARMS:
        raise ValueError(f"Unknown arm {arm!r}. Expected one of {PART2_PHYSICS_ARMS}.")
    if R_hat.ndim < 2 or R_hat.shape[-2:] != (grid.n, grid.n // 2 + 1):
        raise ValueError(
            f"Expected R_hat trailing shape ({grid.n}, {grid.n // 2 + 1}), got {tuple(R_hat.shape)}."
        )

    if arm == "none":
        batch_shape = R_hat.shape[:-3] if R_hat.ndim >= 4 else R_hat.shape[:-2]
        per_input = torch.zeros(batch_shape, dtype=R_hat.real.dtype, device=R_hat.device)
    else:
        PR_hat = apply_sobolev_filter_hat(R_hat, grid, s=sobolev_s)
        if arm == "deterministic":
            per_input = spectral_l2_sq(PR_hat, grid)
        elif arm == "sample":
            if PR_hat.ndim < 3:
                raise ValueError(f"Arm 'sample' requires a draw dimension M, got shape {tuple(PR_hat.shape)}.")
            per_input = physics_loss_full_sample(PR_hat, grid)
        elif arm == "finite_mean":
            if PR_hat.ndim < 3:
                raise ValueError(
                    f"Arm 'finite_mean' requires a draw dimension M, got shape {tuple(PR_hat.shape)}."
                )
            per_input = physics_loss_finite_mean(PR_hat, grid)
        elif arm == "unbiased_mean":
            if PR_hat.ndim < 3:
                raise ValueError(
                    f"Arm 'unbiased_mean' requires a draw dimension M, got shape {tuple(PR_hat.shape)}."
                )
            per_input = physics_loss_unbiased_mean(PR_hat, grid)
        else:  # pragma: no cover
            raise AssertionError(f"Unhandled arm {arm!r}.")

    mean = per_input.mean()
    with torch.no_grad():
        neg_frac = (
            float((per_input < 0.0).to(torch.float64).mean().item())
            if per_input.numel() > 0
            else 0.0
        )
        is_batch_neg = bool(mean.item() < 0.0)

    return Part2PhysicsLossResult(
        per_input=per_input,
        mean=mean,
        negative_input_fraction=neg_frac,
        is_batch_negative=is_batch_neg,
    )


def deterministic_mse_loss(
    u_pred: torch.Tensor,
    u_true: torch.Tensor,
    reduction: str = "none",
) -> torch.Tensor:
    """Quadrature-normalized squared L^2 data loss ||u_pred - u_true||_{L^2}^2."""
    if u_pred.shape != u_true.shape:
        raise ValueError(
            f"u_pred shape {tuple(u_pred.shape)} must match u_true shape {tuple(u_true.shape)}."
        )
    per_input = spatial_l2_sq(u_pred - u_true)
    if reduction == "none":
        return per_input
    if reduction == "mean":
        return per_input.mean()
    raise ValueError(f"Unknown reduction {reduction!r}. Expected 'none' or 'mean'.")
