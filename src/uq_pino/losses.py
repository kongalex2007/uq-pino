"""Combined energy score, physics residual losses, and T(Q) diagnostics.

Implements the matched training and evaluation objectives from PINO-Class-Project v3:
- Combined energy score S(Q, y) = ES_{L2}(Q, y) + sum_{k in H+} ES_2(Q_k, P_k y),
  summing all 336 pair scores without averaging, with unbiased D(D-1) spread term.
- Distance-based estimator using d(u, v) = ||u - v||_{L2} + sum_{k in H+} ||P_k(u - v)||_2.
- Four physics loss arms on M draws R_i = L U_i - f_obs:
    1. Full sample physics:      (1/M) sum_i ||R_i||^2
    2. Finite-mean physics:      ||R_bar||^2  (with M = 4 or M = 16)
    3. Unbiased mean physics:    ||R_bar||^2 - v_hat_R / M  (no clamping!)
    4. Observed-mode sample:     (1/M) sum_i ||Pi_O R_i||^2 (fixed quadrature normalization)
- Physics-weighted variance decomposition T(Q) = T_H(Q) + T_{H^c}(Q).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from uq_pino.fourier import (
    FourierGrid,
    project_hidden_pairs,
    rfft2_norm,
    spatial_l2_norm,
    spectral_l2_sq,
)


@dataclass(frozen=True)
class EnergyScoreBreakdown:
    """Decomposed combined energy score with field and summed hidden-pair components."""

    total: torch.Tensor
    field: torch.Tensor
    pair_sum: torch.Tensor
    per_pair: torch.Tensor


@dataclass(frozen=True)
class TDiagnostics:
    """Empirical physics-weighted variance decomposition T(Q) = T_H(Q) + T_{H^c}(Q)."""

    T_total: torch.Tensor
    T_H: torch.Tensor
    T_H_comp: torch.Tensor
    v_hat_k: torch.Tensor
    hidden_l2_var: torch.Tensor


def combined_distance(
    u: torch.Tensor,
    v: torch.Tensor,
    grid: FourierGrid,
) -> torch.Tensor:
    """Compute d(u, v) = ||u - v||_{L2} + sum_{k in H+} ||P_k(u - v)||_2.

    Args:
        u, v: Real spatial fields of broadcastable shapes (..., N, N).
        grid: FourierGrid instance.

    Returns:
        Non-negative tensor of shape (...).
    """
    diff = u - v
    field_dist = spatial_l2_norm(diff)
    diff_hat = rfft2_norm(diff)
    pair_vecs = project_hidden_pairs(diff_hat, grid)  # (..., 336, 2)
    pair_dists = torch.linalg.vector_norm(pair_vecs, dim=-1).sum(dim=-1)
    return field_dist + pair_dists


def combined_energy_score_from_distance(
    U: torch.Tensor,
    y: torch.Tensor,
    grid: FourierGrid,
) -> torch.Tensor:
    """Compute unbiased combined energy score directly from d(u, v).

    S_hat_D = (1/D) sum_{i=1}^D d(U_i, y) - (1 / (D (D - 1))) sum_{1 <= i < j <= D} d(U_i, U_j).

    Args:
        U: Ensemble predictions of shape (..., D, N, N), with D >= 2.
        y: Target solutions of shape (..., N, N).
        grid: FourierGrid instance.

    Returns:
        Score tensor of shape (...).
    """
    D = U.shape[-3]
    if D < 2:
        raise ValueError(f"Energy score requires D >= 2 draws, got D={D}.")

    term1 = combined_distance(U, y.unsqueeze(-3), grid).mean(dim=-1)

    idx_i, idx_j = torch.triu_indices(D, D, offset=1, device=U.device)
    d_ij = combined_distance(U[..., idx_i, :, :], U[..., idx_j, :, :], grid)
    term2 = d_ij.sum(dim=-1) / (D * (D - 1))

    return term1 - term2


def combined_energy_score(
    U: torch.Tensor,
    y: torch.Tensor,
    grid: FourierGrid,
) -> EnergyScoreBreakdown:
    """Compute field and summed hidden-pair energy scores separately and return both + total.

    Uses the exact same draws U_1, ..., U_D and unbiased denominator D(D-1) on unordered
    distinct pairs i < j (avoiding i == j diagonal gradients).

    Args:
        U: Ensemble predictions of shape (..., D, N, N), with D >= 2.
        y: Target solutions of shape (..., N, N).
        grid: FourierGrid instance.

    Returns:
        EnergyScoreBreakdown(total, field, pair_sum, per_pair) where total = field + pair_sum.
    """
    D = U.shape[-3]
    if D < 2:
        raise ValueError(f"Energy score requires D >= 2 draws, got D={D}.")

    idx_i, idx_j = torch.triu_indices(D, D, offset=1, device=U.device)

    # 1. Full-field L2 energy score
    field_uy = spatial_l2_norm(U - y.unsqueeze(-3)).mean(dim=-1)
    field_uu = spatial_l2_norm(U[..., idx_i, :, :] - U[..., idx_j, :, :]).sum(dim=-1) / (
        D * (D - 1)
    )
    field_es = field_uy - field_uu

    # 2. Hidden conjugate-pair Euclidean energy scores (summed over all 336 pairs, no averaging)
    P_U = project_hidden_pairs(rfft2_norm(U), grid)  # (..., D, 336, 2)
    P_y = project_hidden_pairs(rfft2_norm(y), grid)  # (..., 336, 2)

    pair_uy = torch.linalg.vector_norm(P_U - P_y.unsqueeze(-3), dim=-1).mean(dim=-2)  # (..., 336)
    pair_uu = torch.linalg.vector_norm(
        P_U[..., idx_i, :, :] - P_U[..., idx_j, :, :], dim=-1
    ).sum(dim=-2) / (D * (D - 1))  # (..., 336)

    per_pair_es = pair_uy - pair_uu  # (..., 336)
    pair_sum_es = per_pair_es.sum(dim=-1)  # (...)

    return EnergyScoreBreakdown(
        total=field_es + pair_sum_es,
        field=field_es,
        pair_sum=pair_sum_es,
        per_pair=per_pair_es,
    )


def poisson_residual_hat(
    U: torch.Tensor,
    f_obs: torch.Tensor,
    grid: FourierGrid,
) -> torch.Tensor:
    """Compute Fourier-space Poisson residuals R_hat_i = |xi_k|^2 U_hat_i - f_obs_hat.

    Args:
        U: Predictions of shape (..., D, N, N) or (..., N, N).
        f_obs: Observed forcing of shape (..., N, N) (broadcast across draw dim if U has one).
        grid: FourierGrid instance.

    Returns:
        Complex tensor R_hat matching U_hat shape (..., [D,] N, N//2 + 1).
    """
    U_hat = rfft2_norm(U)
    f_hat = rfft2_norm(f_obs)
    if U_hat.ndim == f_hat.ndim + 1:
        f_hat = f_hat.unsqueeze(-3)
    xi_sq = grid.xi_sq.to(device=U_hat.device, dtype=U_hat.real.dtype)
    return xi_sq * U_hat - f_hat


def physics_loss_full_sample(R_hat: torch.Tensor, grid: FourierGrid) -> torch.Tensor:
    """Full sample physics loss: (1/M) sum_{i=1}^M ||R_i||_{L2}^2.

    Args:
        R_hat: Complex residual tensor of shape (..., M, N, N//2 + 1).
    """
    return spectral_l2_sq(R_hat, grid).mean(dim=-1)


def physics_loss_finite_mean(
    R_hat: torch.Tensor,
    grid: FourierGrid,
    n_mean: int | None = None,
) -> torch.Tensor:
    """Finite-mean physics loss: ||(1/M) sum_{i=1}^M R_i||_{L2}^2.

    If n_mean is provided (e.g., 4), averages only the first n_mean draws along dim -3.
    """
    R_sel = R_hat if n_mean is None else R_hat[..., :n_mean, :, :]
    R_bar = R_sel.mean(dim=-3)
    return spectral_l2_sq(R_bar, grid)


def physics_loss_unbiased_mean(R_hat: torch.Tensor, grid: FourierGrid) -> torch.Tensor:
    """Unbiased mean physics loss: ||R_bar||_{L2}^2 - v_hat_R / M (no clamping).

    Uses the unbiased sample residual variance v_hat_R = (1/(M-1)) sum_i ||R_i - R_bar||^2.
    Can take negative values on individual inputs/batches; intentionally preserved unclamped.
    """
    M = R_hat.shape[-3]
    if M < 2:
        raise ValueError(f"Unbiased mean physics requires M >= 2 draws, got M={M}.")
    R_bar = R_hat.mean(dim=-3)
    mean_sq = spectral_l2_sq(R_bar, grid)
    centered = R_hat - R_bar.unsqueeze(-3)
    v_hat_R = spectral_l2_sq(centered, grid).sum(dim=-1) / (M - 1)
    return mean_sq - v_hat_R / M


def physics_loss_unbiased_mean_ustat(R_hat: torch.Tensor, grid: FourierGrid) -> torch.Tensor:
    """Explicit O(M^2) U-statistic form (1/(M(M-1))) sum_{i != j} Re <R_i, R_j>_{L2}.

    Algebraically identical to physics_loss_unbiased_mean; provided for mathematical verification.
    """
    M = R_hat.shape[-3]
    if M < 2:
        raise ValueError(f"U-statistic requires M >= 2 draws, got M={M}.")
    idx_i, idx_j = torch.triu_indices(M, M, offset=1, device=R_hat.device)
    Ri = R_hat[..., idx_i, :, :]
    Rj = R_hat[..., idx_j, :, :]
    re_prod = Ri.real * Rj.real + Ri.imag * Rj.imag
    weights = grid.hermitian_weights.to(device=R_hat.device, dtype=re_prod.dtype)
    # 2 * sum_{i < j} Re <R_i, R_j> / (M (M - 1))
    inner_ij = (weights * re_prod).sum(dim=(-2, -1))
    return 2.0 * inner_ij.sum(dim=-1) / (M * (M - 1))


def physics_loss_observed_sample(R_hat: torch.Tensor, grid: FourierGrid) -> torch.Tensor:
    """Observed-mode sample physics loss: (1/M) sum_{i=1}^M ||Pi_O R_i||_{L2}^2.

    Keeps quadrature normalization fixed when masking to O.
    """
    return spectral_l2_sq(R_hat, grid, mask=grid.mask_O).mean(dim=-1)


def compute_T_diagnostics(U: torch.Tensor, grid: FourierGrid) -> TDiagnostics:
    """Compute empirical physics-weighted variance T(Q) = T_H(Q) + T_{H^c}(Q).

    Computes unbiased modal variance v_hat_k = (1/(D-1)) sum_i |U_hat_{i,k} - U_bar_k|^2
    directly from the complex Fourier coefficients (before the sqrt(2) pair scaling).

    Args:
        U: Ensemble draws of shape (..., D, N, N), with D >= 2.
        grid: FourierGrid instance.

    Returns:
        TDiagnostics with T_total, T_H, T_H_comp, v_hat_k (..., N, N//2 + 1), hidden_l2_var.
    """
    D = U.shape[-3]
    if D < 2:
        raise ValueError(f"T(Q) variance diagnostics require D >= 2 draws, got D={D}.")

    U_hat = rfft2_norm(U)
    U_bar = U_hat.mean(dim=-3, keepdim=True)
    diff = U_hat - U_bar
    v_hat_k = (diff.real.pow(2) + diff.imag.pow(2)).sum(dim=-3) / (D - 1)

    dtype = v_hat_k.dtype
    dev = v_hat_k.device
    w = grid.hermitian_weights.to(device=dev, dtype=dtype)
    xi_4 = grid.xi_4.to(device=dev, dtype=dtype)
    mask_H = grid.mask_H.to(device=dev, dtype=dtype)
    mask_H_comp = grid.mask_H_comp.to(device=dev, dtype=dtype)

    weighted_phys_var = w * xi_4 * v_hat_k
    T_H = (weighted_phys_var * mask_H).sum(dim=(-2, -1))
    T_H_comp = (weighted_phys_var * mask_H_comp).sum(dim=(-2, -1))
    T_total = T_H + T_H_comp

    hidden_l2_var = (w * v_hat_k * mask_H).sum(dim=(-2, -1))
    return TDiagnostics(
        T_total=T_total,
        T_H=T_H,
        T_H_comp=T_H_comp,
        v_hat_k=v_hat_k,
        hidden_l2_var=hidden_l2_var,
    )
