"""Proposition 1 and Proposition 3: Scalar/Multivariate Gaussian updates and Fitted Linear-Gaussian Last Layer (LLLA).

Implements Section 3 of PINO-Research-Extension v3:
- Proposition 1: Exact scalar and multivariate Gaussian posterior updates under exact and
  mismatched physics residuals, with analytic verification of contraction and mismatch regimes.
- Proposition 3: Fitted linear-Gaussian last layer on frozen no-physics FNO feature maps
  (latent noise and dropout disabled), with per-function averaged precision matrices:
      A_d = alpha * I_d + (1 / (sigma_d^2 * N_train)) * sum_n J_n^T W J_n
      B   = (lam / N_func_phys) * sum_m (P L_m J_{p,m})^T W_p (P L_m J_{p,m})
  where W = (1 / N_pts_data) I and W_p = (1 / N_pts_phys) I apply spatial quadrature once.
- Type-II marginal likelihood selection of (alpha, sigma_d > 0) on the data-only ridge problem,
  held fixed across data-only, raw-L2, and Sobolev-preconditioned (H^{-2}) readouts.
- Analytic spatial and rfft2 modal predictive moments at arbitrary evaluation resolution (H, W),
  plus Loewner-order and feature-expressivity verification helpers.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize

from uq_pino.fourier import FourierGrid, rfft2_norm, spatial_l2_sq


# ---------------------------------------------------------------------------
# Proposition 1: Scalar and Multivariate Gaussian Illustration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Prop1ScalarResult:
    """Result of Proposition 1 scalar Gaussian physics update."""

    t_k: Any
    q: Any
    e0: Any
    delta_k: Any
    m_lam: Any
    v_lam: Any
    sq_err_0: Any
    sq_err_lam: Any
    r0: Any
    r_lam: Any


@dataclass(frozen=True)
class Prop1MultivariateResult:
    """Result of Proposition 1 correlated multivariate Gaussian update."""

    m_lam: torch.Tensor
    C_lam: torch.Tensor
    precision_0: torch.Tensor
    precision_lam: torch.Tensor
    loewner_min_eig: float


def _is_torch_input(*values: Any) -> bool:
    return any(isinstance(v, torch.Tensor) for v in values)


def _is_numpy_input(*values: Any) -> bool:
    return any(isinstance(v, np.ndarray) for v in values)


def prop1_scalar_update(
    m0: Any,
    v0: Any,
    L_k: Any,
    f_k: Any,
    u_star: Any,
    lam: Any,
) -> Prop1ScalarResult:
    """Exact scalar Gaussian physics update from Proposition 1 (Section 3).

    For data-only posterior (m0, v0) with v0 > 0, operator symbol L_k != 0, forcing f_k,
    ground truth u_star, and residual precision lam >= 0:
        t_k     = f_k / L_k
        q       = lam * v0 * |L_k|^2
        e0      = m0 - u_star
        delta_k = t_k - u_star
        v_lam   = v0 / (1 + q)
        m_lam   = (m0 + q * t_k) / (1 + q)
        r_lam   = |m_lam - u_star|^2 / v_lam = |e0 + q * delta_k|^2 / (v0 * (1 + q))

    Supports Python scalars, NumPy arrays, and PyTorch tensors with full broadcasting
    (e.g., vectorized across modes k and lambda values simultaneously).
    """
    if _is_torch_input(m0, v0, L_k, f_k, u_star, lam):
        is_complex = any(
            isinstance(x, complex)
            or (isinstance(x, torch.Tensor) and x.is_complex())
            or (isinstance(x, np.ndarray) and np.iscomplexobj(x))
            for x in (m0, L_k, f_k, u_star)
        )
        # Resolve target device from the first tensor argument.
        ref_tensor = next(x for x in (m0, v0, L_k, f_k, u_star, lam) if isinstance(x, torch.Tensor))
        dev = ref_tensor.device
        real_dtype = torch.float64
        val_dtype = torch.complex128 if is_complex else torch.float64

        m0_t = torch.as_tensor(m0, dtype=val_dtype, device=dev)
        v0_t = torch.as_tensor(v0, dtype=real_dtype, device=dev)
        Lk_t = torch.as_tensor(L_k, dtype=val_dtype, device=dev)
        fk_t = torch.as_tensor(f_k, dtype=val_dtype, device=dev)
        us_t = torch.as_tensor(u_star, dtype=val_dtype, device=dev)
        lam_t = torch.as_tensor(lam, dtype=real_dtype, device=dev)

        if bool((v0_t <= 0).any().item()):
            raise ValueError("Prior/data variance v0 must be strictly positive.")
        if bool((lam_t < 0).any().item()):
            raise ValueError("Residual precision lam must be non-negative.")
        Lk_sq = Lk_t.abs().pow(2) if is_complex else Lk_t.pow(2)
        if bool((Lk_sq <= 0).any().item()):
            raise ValueError("Operator symbol L_k must be nonzero.")

        t_k = fk_t / Lk_t
        q = lam_t * v0_t * Lk_sq
        e0 = m0_t - us_t
        delta_k = t_k - us_t
        denom = 1.0 + q
        v_lam = v0_t / denom
        m_lam = (m0_t + q * t_k) / denom
        sq_err_0 = e0.abs().pow(2) if is_complex else e0.pow(2)
        e_lam = m_lam - us_t
        sq_err_lam = e_lam.abs().pow(2) if is_complex else e_lam.pow(2)
        r0 = sq_err_0 / v0_t
        r_lam = (
            (e0 + q * delta_k).abs().pow(2) if is_complex else (e0 + q * delta_k).pow(2)
        ) / (v0_t * denom)
        return Prop1ScalarResult(
            t_k=t_k,
            q=q,
            e0=e0,
            delta_k=delta_k,
            m_lam=m_lam,
            v_lam=v_lam,
            sq_err_0=sq_err_0,
            sq_err_lam=sq_err_lam,
            r0=r0,
            r_lam=r_lam,
        )

    all_scalar = not _is_numpy_input(m0, v0, L_k, f_k, u_star, lam)
    is_complex = any(
        isinstance(x, complex) or (isinstance(x, np.ndarray) and np.iscomplexobj(x))
        for x in (m0, L_k, f_k, u_star)
    )
    val_dtype_np = np.complex128 if is_complex else np.float64

    m0_a = np.asarray(m0, dtype=val_dtype_np)
    v0_a = np.asarray(v0, dtype=np.float64)
    Lk_a = np.asarray(L_k, dtype=val_dtype_np)
    fk_a = np.asarray(f_k, dtype=val_dtype_np)
    us_a = np.asarray(u_star, dtype=val_dtype_np)
    lam_a = np.asarray(lam, dtype=np.float64)

    if np.any(v0_a <= 0.0):
        raise ValueError("Prior/data variance v0 must be strictly positive.")
    if np.any(lam_a < 0.0):
        raise ValueError("Residual precision lam must be non-negative.")
    Lk_sq = np.abs(Lk_a) ** 2
    if np.any(Lk_sq <= 0.0):
        raise ValueError("Operator symbol L_k must be nonzero.")

    t_k = fk_a / Lk_a
    q = lam_a * v0_a * Lk_sq
    e0 = m0_a - us_a
    delta_k = t_k - us_a
    denom = 1.0 + q
    v_lam = v0_a / denom
    m_lam = (m0_a + q * t_k) / denom
    sq_err_0 = np.abs(e0) ** 2
    sq_err_lam = np.abs(m_lam - us_a) ** 2
    r0 = sq_err_0 / v0_a
    r_lam = (np.abs(e0 + q * delta_k) ** 2) / (v0_a * denom)

    if all_scalar:
        cast_v = complex if is_complex else float
        return Prop1ScalarResult(
            t_k=cast_v(t_k.item()),
            q=float(q.item()),
            e0=cast_v(e0.item()),
            delta_k=cast_v(delta_k.item()),
            m_lam=cast_v(m_lam.item()),
            v_lam=float(v_lam.item()),
            sq_err_0=float(sq_err_0.item()),
            sq_err_lam=float(sq_err_lam.item()),
            r0=float(r0.item()),
            r_lam=float(r_lam.item()),
        )

    return Prop1ScalarResult(
        t_k=t_k,
        q=q,
        e0=e0,
        delta_k=delta_k,
        m_lam=m_lam,
        v_lam=v_lam,
        sq_err_0=sq_err_0,
        sq_err_lam=sq_err_lam,
        r0=r0,
        r_lam=r_lam,
    )


def prop1_multivariate_update(
    m0: torch.Tensor,
    C0: torch.Tensor,
    L: torch.Tensor,
    f: torch.Tensor,
    lam: float,
) -> Prop1MultivariateResult:
    """Correlated multivariate Gaussian update C_lam = (C0^{-1} + lam * L^T L)^{-1} in float64.

    Args:
        m0: Prior/data mean vector of shape (d,).
        C0: Symmetric positive-definite covariance matrix of shape (d, d).
        L: Linear operator matrix of shape (m, d).
        f: Target/forcing vector of shape (m,).
        lam: Non-negative residual precision scalar.
    """
    if lam < 0.0:
        raise ValueError(f"lam must be non-negative, got {lam}.")
    m0_64 = m0.to(dtype=torch.float64)
    C0_64 = 0.5 * (C0.to(dtype=torch.float64) + C0.to(dtype=torch.float64).T)
    L_64 = L.to(dtype=torch.float64)
    f_64 = f.to(dtype=torch.float64)

    chol_C0 = torch.linalg.cholesky(C0_64)
    precision_0 = torch.cholesky_inverse(chol_C0)
    precision_0 = 0.5 * (precision_0 + precision_0.T)

    precision_lam = precision_0 + float(lam) * (L_64.T @ L_64)
    precision_lam = 0.5 * (precision_lam + precision_lam.T)

    chol_prec = torch.linalg.cholesky(precision_lam)
    C_lam = torch.cholesky_inverse(chol_prec)
    C_lam = 0.5 * (C_lam + C_lam.T)

    rhs = precision_0 @ m0_64 + float(lam) * (L_64.T @ f_64)
    m_lam = torch.cholesky_solve(rhs.unsqueeze(-1), chol_prec).squeeze(-1)

    diff = 0.5 * ((C0_64 - C_lam) + (C0_64 - C_lam).T)
    min_eig = float(torch.linalg.eigvalsh(diff).min().item())
    return Prop1MultivariateResult(
        m_lam=m_lam,
        C_lam=C_lam,
        precision_0=precision_0,
        precision_lam=precision_lam,
        loewner_min_eig=min_eig,
    )


def verify_prop1_identities() -> dict[str, Any]:
    """Verify all three Proposition 1 identities to machine precision.

    Checks:
      1. Exact physics (delta_k = 0): e_lam^2 / e0^2 == (1 + q)^{-2}, v_lam / v0 == (1 + q)^{-1},
         and r_lam / r0 == (1 + q)^{-1} < 1 for q > 0.
      2. Persistent mismatch (delta_k != 0): r_lam / (lam * |L_k|^2 * |delta_k|^2) -> 1 and
         r_lam -> inf as lam -> inf.
      3. Correlated multivariate Gaussian: C_lam = (C0^{-1} + lam * L^T L)^{-1} <= C0 in
         Loewner order and matches direct completion of the square and Woodbury identity.
    """
    # 1. Exact physics (delta_k = 0) across vectorized modes and lambdas
    k_vals = torch.tensor([1.0, 2.0, 5.0, 12.0], dtype=torch.float64)[:, None]
    L_k = (2.0 * math.pi * k_vals) ** 2
    lam_grid = torch.tensor([0.0, 1e-6, 1e-3, 1.0, 1e3], dtype=torch.float64)[None, :]
    u_star = torch.tensor([[1.3], [-0.7], [0.4], [-0.25]], dtype=torch.float64)
    m0 = u_star + torch.tensor([[0.5], [-0.3], [0.2], [0.1]], dtype=torch.float64)
    v0 = torch.tensor([[0.8], [0.4], [0.1], [0.05]], dtype=torch.float64)
    f_exact = L_k * u_star

    res_exact = prop1_scalar_update(m0, v0, L_k, f_exact, u_star, lam_grid)
    inv_1pq = 1.0 / (1.0 + res_exact.q)
    err_sq_ratio = float((res_exact.sq_err_lam / res_exact.sq_err_0 - inv_1pq.pow(2)).abs().max().item())
    var_ratio_err = float((res_exact.v_lam / v0 - inv_1pq).abs().max().item())
    r_ratio_err = float((res_exact.r_lam / res_exact.r0 - inv_1pq).abs().max().item())
    strict_decrease_pos_q = bool((res_exact.r_lam[:, 1:] < res_exact.r0).all().item())
    exact_ok = (
        err_sq_ratio < 1e-13
        and var_ratio_err < 1e-13
        and r_ratio_err < 1e-13
        and strict_decrease_pos_q
    )

    # 2. Persistent mismatch (delta_k != 0)
    delta_true = 0.25
    L_single = (2.0 * math.pi * 4.0) ** 2
    u_s = 1.0
    m0_s = 1.2
    v0_s = 0.5
    f_mismatched = L_single * (u_s + delta_true)
    lam_asymp = torch.tensor([1e2, 1e4, 1e6, 1e8], dtype=torch.float64)
    res_mis = prop1_scalar_update(m0_s, v0_s, L_single, f_mismatched, u_s, lam_asymp)
    asymp_target = lam_asymp * (L_single ** 2) * (delta_true ** 2)
    rel_asymp_err = float(((res_mis.r_lam[-1] - asymp_target[-1]).abs() / asymp_target[-1]).item())
    r_monotone_large = bool((res_mis.r_lam[1:] > res_mis.r_lam[:-1]).all().item())
    mismatch_ok = rel_asymp_err < 1e-5 and r_monotone_large and float(res_mis.r_lam[-1]) > 1e10

    # 3. Correlated multivariate Gaussian: Loewner order + completion of the square + Woodbury
    gen = torch.Generator().manual_seed(2026)
    d, m = 8, 5
    A_rand = torch.randn((d, d), generator=gen, dtype=torch.float64)
    C0 = A_rand @ A_rand.T + 0.5 * torch.eye(d, dtype=torch.float64)
    m0_vec = torch.randn((d,), generator=gen, dtype=torch.float64)
    L_mat = torch.randn((m, d), generator=gen, dtype=torch.float64)
    f_vec = torch.randn((m,), generator=gen, dtype=torch.float64)
    lam_mv = 2.5

    mv = prop1_multivariate_update(m0_vec, C0, L_mat, f_vec, lam_mv)

    # Check direct completion of the square at random test points u:
    # Q_direct(u) = (u - m0)^T C0^{-1} (u - m0) + lam ||L u - f||^2
    # Q_post(u)   = (u - m_lam)^T C_lam^{-1} (u - m_lam) + const
    U_test = torch.randn((20, d), generator=gen, dtype=torch.float64)
    dm0 = U_test - m0_vec
    dml = U_test - mv.m_lam
    q_direct = (
        torch.einsum("bi,ij,bj->b", dm0, mv.precision_0, dm0)
        + lam_mv * (U_test @ L_mat.T - f_vec).pow(2).sum(dim=-1)
    )
    q_post = torch.einsum("bi,ij,bj->b", dml, mv.precision_lam, dml)
    # Differences q_direct - q_post must be constant across all u
    const_diff = q_direct - q_post
    completion_max_spread = float((const_diff - const_diff.mean()).abs().max().item())

    # Check Woodbury identity: C_lam = C0 - C0 L^T (lam^{-1} I + L C0 L^T)^{-1} L C0
    S = (1.0 / lam_mv) * torch.eye(m, dtype=torch.float64) + L_mat @ C0 @ L_mat.T
    C_woodbury = C0 - C0 @ L_mat.T @ torch.linalg.solve(S, L_mat @ C0)
    woodbury_err = float((mv.C_lam - C_woodbury).abs().max().item())

    mv_ok = (
        mv.loewner_min_eig >= -1e-12
        and completion_max_spread < 1e-11
        and woodbury_err < 1e-12
    )

    return {
        "passed": bool(exact_ok and mismatch_ok and mv_ok),
        "exact_physics": {
            "passed": exact_ok,
            "sq_err_ratio_max_err": err_sq_ratio,
            "var_ratio_max_err": var_ratio_err,
            "r_ratio_max_err": r_ratio_err,
            "strict_decrease_pos_q": strict_decrease_pos_q,
        },
        "persistent_mismatch": {
            "passed": mismatch_ok,
            "rel_asymptotic_err": rel_asymp_err,
            "r_monotone_large_lam": r_monotone_large,
            "r_at_max_lam": float(res_mis.r_lam[-1].item()),
        },
        "multivariate_gaussian": {
            "passed": mv_ok,
            "loewner_min_eig": mv.loewner_min_eig,
            "completion_of_square_max_spread": completion_max_spread,
            "woodbury_max_err": woodbury_err,
        },
    }


# ---------------------------------------------------------------------------
# Proposition 3: Fitted Linear-Gaussian Last Layer (LLLA)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLLADataStats:
    """Precomputed data-term sufficient statistics for per-function averaged LLLA."""

    G_d: torch.Tensor
    h_d: torch.Tensor
    y_sq_mean: float
    n_train: int
    d: int
    center_spatial_mean: bool


@dataclass(frozen=True)
class LLLAPhysicsStats:
    """Precomputed physics-term sufficient statistics for per-function averaged LLLA."""

    G_p: torch.Tensor
    h_p: torch.Tensor
    f_sq_mean: float
    n_func_phys: int
    d: int
    sobolev_s: float
    grid_n: int
    center_spatial_mean: bool


@dataclass(frozen=True)
class LLLAPosterior:
    """Fitted linear-Gaussian last-layer posterior in weight space."""

    w_post: torch.Tensor
    Sigma_post: torch.Tensor
    A_d: torch.Tensor
    B: torch.Tensor
    precision: torch.Tensor
    alpha: float
    sigma_d: float
    lam: float
    sobolev_s: float
    center_spatial_mean: bool


@dataclass(frozen=True)
class LLLAPrediction:
    """Analytic spatial and rfft2 modal predictive moments from a fitted LLLA posterior."""

    mean_u: torch.Tensor
    var_u: torch.Tensor
    mean_u_hat: torch.Tensor | None
    v_k: torch.Tensor | None
    var_k_real: torch.Tensor | None
    var_k_imag: torch.Tensor | None


def center_features(Phi: torch.Tensor, center_spatial_mean: bool = True) -> torch.Tensor:
    """Remove per-channel spatial mean so any linear readout is mean-zero on the torus."""
    Phi64 = Phi.to(dtype=torch.float64)
    if not center_spatial_mean:
        return Phi64
    return Phi64 - Phi64.mean(dim=(-2, -1), keepdim=True)


def sobolev_filter_weights(grid: FourierGrid, s: float = 0.0) -> torch.Tensor:
    """Compute Fourier Sobolev filter P_k = (1 + |xi_k|^2)^{-s/2} in float64 on rfft2 layout."""
    xi_sq = grid.xi_sq.to(dtype=torch.float64)
    if s == 0.0:
        return torch.ones_like(xi_sq)
    return (1.0 + xi_sq).pow(-0.5 * float(s))


def match_sobolev_lambda(lam_raw: float, xi_ref_sq: float, s: float = 2.0) -> float:
    """Match Sobolev-preconditioned weight at reference frequency: lam_H = lam_raw * (1 + |xi_ref|^2)^s."""
    return float(lam_raw) * ((1.0 + float(xi_ref_sq)) ** float(s))


def fd5_poisson_symbol(grid: FourierGrid) -> torch.Tensor:
    """Exact 5-point finite-difference negative Laplacian symbol D_h(k) in float64 on rfft2 layout.

    D_h(k) = 4 h^{-2} * (sin^2(pi k_x h) + sin^2(pi k_y h)), where h = 1 / N.
    """
    h = 1.0 / float(grid.n)
    kx = grid.KX.to(dtype=torch.float64)
    ky = grid.KY.to(dtype=torch.float64)
    return (4.0 / (h * h)) * (
        torch.sin(math.pi * kx * h).pow(2) + torch.sin(math.pi * ky * h).pow(2)
    )


def make_fourier_multiplier_operator(
    symbol: torch.Tensor,
) -> Callable[[torch.Tensor, Any], torch.Tensor]:
    """Build an apply_operator_hat callable for any periodic Fourier multiplier symbol L_k."""
    sym64 = symbol.to(dtype=torch.complex128) if symbol.is_complex() else symbol.to(dtype=torch.float64)

    def _apply(phi_batch: torch.Tensor, meta_batch: Any = None) -> torch.Tensor:
        del meta_batch
        phi_hat = rfft2_norm(phi_batch.to(dtype=torch.float64))
        return sym64.to(device=phi_hat.device) * phi_hat

    return _apply


def make_spectral_poisson_operator(
    grid: FourierGrid,
) -> Callable[[torch.Tensor, Any], torch.Tensor]:
    """Build apply_operator_hat for exact spectral periodic Poisson: L_k = |xi_k|^2."""
    return make_fourier_multiplier_operator(grid.xi_sq.to(dtype=torch.float64))


def make_fd5_poisson_operator(
    grid: FourierGrid,
) -> Callable[[torch.Tensor, Any], torch.Tensor]:
    """Build apply_operator_hat for 5-point FD periodic Poisson: L_k = D_h(k)."""
    return make_fourier_multiplier_operator(fd5_poisson_symbol(grid))


def make_target_shifted_poisson_forcing(f_hat: torch.Tensor, grid: FourierGrid) -> torch.Tensor:
    """Effective forcing f_eff_k = (|xi_k|^2 / D_h(k)) * f_k for pure target mismatch (Section 4.1).

    Yields spectral residual L_k u_k - f_eff_k = |xi_k|^2 (u_k - f_k / D_h(k)), combining
    exact spectral weight |L_k|^2 with the 5-point FD shifted target t_k = f_k / D_h(k).
    """
    f_hat128 = f_hat.to(dtype=torch.complex128)
    xi_sq = grid.xi_sq.to(device=f_hat128.device, dtype=torch.float64)
    dh = fd5_poisson_symbol(grid).to(device=f_hat128.device, dtype=torch.float64)
    ratio = torch.zeros_like(xi_sq)
    nonzero = dh > 0.0
    ratio[nonzero] = xi_sq[nonzero] / dh[nonzero]
    return f_hat128 * ratio


def accumulate_data_stats(
    Phi_train: torch.Tensor,
    u_train: torch.Tensor,
    center_spatial_mean: bool = True,
    batch_size: int | None = None,
) -> LLLADataStats:
    """Accumulate per-function averaged data Gram matrix G_d, RHS h_d, and target power in float64.

    Computes:
        G_d       = (1 / N_train) sum_n J_n^T W J_n   with W = (1 / (H * W)) I
        h_d       = (1 / N_train) sum_n J_n^T W u_n
        y_sq_mean = (1 / N_train) sum_n ||u_n||_{L2}^2

    Args:
        Phi_train: Frozen feature maps of shape (N_train, d, H, W).
        u_train: Target fields of shape (N_train, H, W).
        center_spatial_mean: If True, remove per-channel spatial mean from Phi_train.
        batch_size: Optional batch chunk size to bound memory.
    """
    if Phi_train.ndim != 4:
        raise ValueError(f"Expected Phi_train shape (N, d, H, W), got {tuple(Phi_train.shape)}.")
    if u_train.ndim != 3 or u_train.shape[0] != Phi_train.shape[0] or u_train.shape[-2:] != Phi_train.shape[-2:]:
        raise ValueError(
            f"u_train shape {tuple(u_train.shape)} incompatible with Phi_train {tuple(Phi_train.shape)}."
        )

    n_train, d, H, W = Phi_train.shape
    n_pts = H * W
    dev = Phi_train.device
    step = n_train if batch_size is None else max(1, int(batch_size))

    G_sum = torch.zeros((d, d), dtype=torch.float64, device=dev)
    h_sum = torch.zeros((d,), dtype=torch.float64, device=dev)
    y_sq_sum = 0.0

    for start in range(0, n_train, step):
        end = min(start + step, n_train)
        phi_b = center_features(Phi_train[start:end], center_spatial_mean=center_spatial_mean)
        u_b = u_train[start:end].to(dtype=torch.float64)

        phi_flat = phi_b.reshape(end - start, d, n_pts)
        u_flat = u_b.reshape(end - start, n_pts)

        G_sum = G_sum + torch.einsum("bch,bdh->cd", phi_flat, phi_flat) / float(n_pts)
        h_sum = h_sum + torch.einsum("bch,bh->c", phi_flat, u_flat) / float(n_pts)
        y_sq_sum += float(spatial_l2_sq(u_b).sum().item())

    G_d = G_sum / float(n_train)
    G_d = 0.5 * (G_d + G_d.T)
    h_d = h_sum / float(n_train)
    y_sq_mean = y_sq_sum / float(n_train)

    return LLLADataStats(
        G_d=G_d,
        h_d=h_d,
        y_sq_mean=y_sq_mean,
        n_train=n_train,
        d=d,
        center_spatial_mean=center_spatial_mean,
    )


def _slice_meta(meta: Any, start: int, end: int) -> Any:
    if meta is None:
        return None
    if isinstance(meta, (torch.Tensor, np.ndarray, list, tuple)):
        return meta[start:end]
    if isinstance(meta, dict):
        return {k: _slice_meta(v, start, end) for k, v in meta.items()}
    return meta


def accumulate_physics_stats(
    Phi_phys: torch.Tensor,
    f_phys_hat: torch.Tensor,
    apply_operator_hat: Callable[[torch.Tensor, Any], torch.Tensor],
    grid: FourierGrid,
    sobolev_s: float = 0.0,
    meta: Any = None,
    center_spatial_mean: bool = True,
    batch_size: int | None = None,
) -> LLLAPhysicsStats:
    """Accumulate per-function averaged physics Gram matrix G_p and RHS h_p in float64.

    For each physics function m = 1, ..., N_func_phys, applies `apply_operator_hat` to the
    frozen feature maps, filters by P_k = (1 + |xi_k|^2)^{-s/2}, and sums with Hermitian
    weights w_k on the quadrature-normalized rfft2 layout (so W_p = (1 / N_pts_phys) I is
    applied exactly once by Parseval):
        G_p = (1 / N_func_phys) sum_m Re sum_k w_k (P L_m J_{p,m})_k^* (P L_m J_{p,m})_k^T
        h_p = (1 / N_func_phys) sum_m Re sum_k w_k (P L_m J_{p,m})_k^* (P f_m)_k

    Args:
        Phi_phys: Frozen feature maps of shape (N_func_phys, d, H_p, W_p).
        f_phys_hat: Complex rfft2_norm forcing tensor of shape (N_func_phys, H_p, W_p//2 + 1).
            (If a real spatial tensor of shape (N_func_phys, H_p, W_p) is passed, rfft2_norm
            is applied automatically.)
        apply_operator_hat: Callable (phi_batch, meta_batch) -> L_phi_hat of shape
            (batch, d, H_p, W_p//2 + 1).
        grid: FourierGrid matching (H_p, W_p).
        sobolev_s: Sobolev preconditioning exponent (0.0 for raw L2, 2.0 for H^{-2}).
        meta: Optional per-sample metadata passed sliced to apply_operator_hat.
        center_spatial_mean: If True, remove per-channel spatial mean from Phi_phys before
            applying the operator.
        batch_size: Optional batch chunk size.
    """
    if Phi_phys.ndim != 4:
        raise ValueError(f"Expected Phi_phys shape (N, d, H, W), got {tuple(Phi_phys.shape)}.")
    n_func, d, H_p, W_p = Phi_phys.shape
    if H_p != grid.n or W_p != grid.n:
        raise ValueError(f"Phi_phys spatial shape {(H_p, W_p)} does not match grid.n={grid.n}.")

    if not f_phys_hat.is_complex() and f_phys_hat.shape == (n_func, H_p, W_p):
        f_hat_all = rfft2_norm(f_phys_hat.to(dtype=torch.float64))
    else:
        f_hat_all = f_phys_hat.to(dtype=torch.complex128)
        if f_hat_all.shape != (n_func, H_p, W_p // 2 + 1):
            raise ValueError(
                f"Expected f_phys_hat shape {(n_func, H_p, W_p // 2 + 1)}, got {tuple(f_hat_all.shape)}."
            )

    dev = Phi_phys.device
    step = n_func if batch_size is None else max(1, int(batch_size))
    P_k = sobolev_filter_weights(grid, s=sobolev_s).to(device=dev, dtype=torch.float64)
    w_k = grid.hermitian_weights.to(device=dev, dtype=torch.float64)
    sqrt_w = w_k.sqrt()

    G_sum = torch.zeros((d, d), dtype=torch.float64, device=dev)
    h_sum = torch.zeros((d,), dtype=torch.float64, device=dev)
    f_sq_sum = 0.0

    for start in range(0, n_func, step):
        end = min(start + step, n_func)
        phi_b = center_features(Phi_phys[start:end], center_spatial_mean=center_spatial_mean)
        meta_b = _slice_meta(meta, start, end)
        L_phi_hat = apply_operator_hat(phi_b, meta_b).to(device=dev, dtype=torch.complex128)
        expected_shape = (end - start, d, H_p, W_p // 2 + 1)
        if tuple(L_phi_hat.shape) != expected_shape:
            raise ValueError(
                f"apply_operator_hat returned shape {tuple(L_phi_hat.shape)}, expected {expected_shape}."
            )

        f_b = f_hat_all[start:end].to(device=dev, dtype=torch.complex128)

        # Apply Sobolev filter P_k and Hermitian weight sqrt(w_k) once on each factor.
        weighted_L = L_phi_hat * (P_k * sqrt_w)  # (B, d, H, W_h)
        weighted_f = f_b * (P_k * sqrt_w)  # (B, H, W_h)

        n_modes = H_p * (W_p // 2 + 1)
        L_re = weighted_L.real.reshape(end - start, d, n_modes)
        L_im = weighted_L.imag.reshape(end - start, d, n_modes)
        f_re = weighted_f.real.reshape(end - start, n_modes)
        f_im = weighted_f.imag.reshape(end - start, n_modes)

        G_sum = (
            G_sum
            + torch.einsum("bck,bdk->cd", L_re, L_re)
            + torch.einsum("bck,bdk->cd", L_im, L_im)
        )
        h_sum = (
            h_sum
            + torch.einsum("bck,bk->c", L_re, f_re)
            + torch.einsum("bck,bk->c", L_im, f_im)
        )
        f_sq_sum += float((f_re.pow(2) + f_im.pow(2)).sum().item())

    G_p = G_sum / float(n_func)
    G_p = 0.5 * (G_p + G_p.T)
    h_p = h_sum / float(n_func)
    f_sq_mean = f_sq_sum / float(n_func)

    return LLLAPhysicsStats(
        G_p=G_p,
        h_p=h_p,
        f_sq_mean=f_sq_mean,
        n_func_phys=n_func,
        d=d,
        sobolev_s=float(sobolev_s),
        grid_n=grid.n,
        center_spatial_mean=center_spatial_mean,
    )


def fit_data_only_marginal_likelihood(
    G_d: torch.Tensor,
    h_d: torch.Tensor,
    y_sq_mean: float,
    n_eff: float | None = None,
    alpha_bounds: tuple[float, float] = (1e-10, 1e8),
    sigma_sq_bounds: tuple[float, float] = (1e-12, 1e6),
) -> tuple[float, float, dict[str, Any]]:
    """Select (alpha, sigma_d > 0) by maximizing Type-II log marginal likelihood on data-only ridge.

    Under the per-function averaged model with precision A_d = alpha * I_d + sigma_d^{-2} * G_d
    and n_eff effective observations (with per-observation noise variance tau^2 = n_eff * sigma_d^2),
    the exact Type-II log marginal likelihood is:
        L(alpha, sigma_d^2) = -(n_eff / 2) * log(2 * pi * n_eff * sigma_d^2)
                              + (d / 2) * log(alpha) - (1 / 2) * log det(A_d)
                              - (1 / 2) * (sigma_d^{-2} * RSS(w_d) + alpha * ||w_d||^2),
    where w_d = A_d^{-1} (sigma_d^{-2} * h_d) and RSS = y_sq_mean - 2 h_d^T w_d + w_d^T G_d w_d.

    When n_eff is None, defaults to max(10 * d, d + 10) effective observations so that
    n_eff > d guarantees well-conditioned, strictly positive (alpha, sigma_d). For dataset
    fitting, passing n_eff=float(data_stats.n_train) ties the evidence directly to N_train
    independent functional observations.

    Returns:
        Tuple (alpha, sigma_d, info_dict).
    """
    G = 0.5 * (G_d.detach().cpu().to(torch.float64) + G_d.detach().cpu().to(torch.float64).T)
    h = h_d.detach().cpu().to(torch.float64)
    d = int(G.shape[0])
    if G.shape != (d, d) or h.shape != (d,):
        raise ValueError(f"Expected G_d shape (d, d) and h_d shape (d,), got {tuple(G.shape)}, {tuple(h.shape)}.")
    if y_sq_mean < 0.0 or not math.isfinite(y_sq_mean):
        raise ValueError(f"y_sq_mean must be finite and non-negative, got {y_sq_mean}.")

    eff_n = float(max(10 * d, d + 10)) if n_eff is None else float(n_eff)
    if eff_n <= float(d):
        raise ValueError(f"n_eff must exceed feature dimension d={d}, got n_eff={eff_n}.")

    # Eigendecompose G_d = Q diag(mu) Q^T once for O(d) evidence & gradient evaluations.
    eigvals, eigvecs = torch.linalg.eigh(G)
    mu = np.maximum(eigvals.numpy(), 0.0)
    c = (eigvecs.T @ h).numpy()
    c_sq = c * c
    y2 = float(y_sq_mean)
    const_term = -0.5 * eff_n * math.log(2.0 * math.pi * eff_n)

    def _eval_neg_lml_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        log_alpha = float(theta[0])
        log_sigma_sq = float(theta[1])
        alpha = math.exp(log_alpha)
        sigma_sq = math.exp(log_sigma_sq)
        beta = 1.0 / sigma_sq

        a = alpha + beta * mu  # (d,)
        w_rot = (beta * c) / a
        w_norm_sq = float(np.sum(w_rot * w_rot))
        # Exact residual sum of squares in rotated coordinates; clamp tiny roundoff at 0.
        rss = float(y2 - 2.0 * np.sum(c * w_rot) + np.sum(mu * w_rot * w_rot))
        if rss < 0.0:
            rss = 0.0
        log_det_A = float(np.sum(np.log(a)))
        gamma = float(np.sum((beta * mu) / a))

        lml = (
            const_term
            - 0.5 * eff_n * log_sigma_sq
            + 0.5 * d * log_alpha
            - 0.5 * log_det_A
            - 0.5 * (beta * rss + alpha * w_norm_sq)
        )
        # Analytical derivatives of LML w.r.t. (log_alpha, log_sigma_sq):
        grad_log_alpha = 0.5 * (gamma - alpha * w_norm_sq)
        grad_log_sigma_sq = 0.5 * (beta * rss - (eff_n - gamma))
        return -lml, np.array([-grad_log_alpha, -grad_log_sigma_sq], dtype=np.float64)

    lo_la, hi_la = math.log(alpha_bounds[0]), math.log(alpha_bounds[1])
    lo_ls, hi_ls = math.log(sigma_sq_bounds[0]), math.log(sigma_sq_bounds[1])

    # Deterministic 2D coarse grid search to guarantee a good starting point.
    la_grid = np.linspace(lo_la, hi_la, 25)
    ls_grid = np.linspace(lo_ls, hi_ls, 25)
    best_val = float("inf")
    best_theta = np.array([0.0, -2.0], dtype=np.float64)
    for la in la_grid:
        for ls in ls_grid:
            val, _ = _eval_neg_lml_and_grad(np.array([la, ls], dtype=np.float64))
            if val < best_val:
                best_val = val
                best_theta = np.array([la, ls], dtype=np.float64)

    res = minimize(
        _eval_neg_lml_and_grad,
        x0=best_theta,
        method="L-BFGS-B",
        jac=True,
        bounds=[(lo_la, hi_la), (lo_ls, hi_ls)],
        options={"ftol": 0.0, "gtol": 1e-12, "maxiter": 500},
    )

    opt_theta = res.x.copy()
    best_neg_lml, best_neg_grad = _eval_neg_lml_and_grad(opt_theta)

    # Polish interior optimum with exact MacKay fixed-point iterations to reach ~1e-13 grad_norm.
    cur_alpha = math.exp(float(opt_theta[0]))
    cur_sigma_sq = math.exp(float(opt_theta[1]))
    for _ in range(100):
        if float(np.linalg.norm(best_neg_grad)) < 1e-12:
            break
        beta_c = 1.0 / cur_sigma_sq
        a_c = cur_alpha + beta_c * mu
        w_rot_c = (beta_c * c) / a_c
        w_norm_sq_c = float(np.sum(w_rot_c * w_rot_c))
        rss_c = max(0.0, float(y2 - 2.0 * np.sum(c * w_rot_c) + np.sum(mu * w_rot_c * w_rot_c)))
        gamma_c = float(np.sum((beta_c * mu) / a_c))
        if w_norm_sq_c <= 0.0 or (eff_n - gamma_c) <= 0.0 or rss_c <= 0.0:
            break
        next_alpha = min(max(gamma_c / w_norm_sq_c, alpha_bounds[0]), alpha_bounds[1])
        next_sigma_sq = min(max(rss_c / (eff_n - gamma_c), sigma_sq_bounds[0]), sigma_sq_bounds[1])
        cand_theta = np.array([math.log(next_alpha), math.log(next_sigma_sq)], dtype=np.float64)
        cand_neg_lml, cand_neg_grad = _eval_neg_lml_and_grad(cand_theta)
        lml_tol = 1e-11 * max(1.0, abs(best_neg_lml))
        grad_improved = float(np.linalg.norm(cand_neg_grad)) < float(np.linalg.norm(best_neg_grad))
        if (cand_neg_lml < best_neg_lml) or (cand_neg_lml <= best_neg_lml + lml_tol and grad_improved):
            opt_theta = cand_theta
            best_neg_lml = min(best_neg_lml, cand_neg_lml)
            best_neg_grad = cand_neg_grad
            cur_alpha, cur_sigma_sq = next_alpha, next_sigma_sq
        else:
            break

    alpha_opt = float(math.exp(float(opt_theta[0])))
    sigma_sq_opt = float(math.exp(float(opt_theta[1])))
    sigma_d_opt = float(math.sqrt(sigma_sq_opt))

    # Recompute final diagnostics at optimum.
    beta_opt = 1.0 / sigma_sq_opt
    a_opt = alpha_opt + beta_opt * mu
    w_rot_opt = (beta_opt * c) / a_opt
    rss_opt = max(0.0, float(y2 - 2.0 * np.sum(c * w_rot_opt) + np.sum(mu * w_rot_opt * w_rot_opt)))
    gamma_opt = float(np.sum((beta_opt * mu) / a_opt))
    neg_lml, neg_grad = best_neg_lml, best_neg_grad

    info = {
        "log_marginal_likelihood": float(-neg_lml),
        "n_eff": eff_n,
        "gamma_eff": gamma_opt,
        "rss": rss_opt,
        "w_norm_sq": float(np.sum(w_rot_opt * w_rot_opt)),
        "grad_norm": float(np.linalg.norm(neg_grad)),
        "converged": bool(res.success),
        "nit": int(res.nit),
        "message": str(res.message),
    }
    return alpha_opt, sigma_d_opt, info


def fit_llla_posterior(
    data_stats: LLLADataStats,
    alpha: float,
    sigma_d: float,
    phys_stats: LLLAPhysicsStats | None = None,
    lam: float = 0.0,
) -> LLLAPosterior:
    """Solve the exact linear-Gaussian last-layer posterior in float64 via Cholesky.

    Computes:
        A_d       = alpha * I_d + sigma_d^{-2} * G_d
        B         = lam * G_p  (or 0 if phys_stats is None or lam == 0)
        Sigma     = (A_d + B)^{-1}
        w_post    = Sigma * (sigma_d^{-2} * h_d + lam * h_p)
    """
    if alpha <= 0.0 or not math.isfinite(alpha):
        raise ValueError(f"alpha must be finite and strictly positive, got {alpha}.")
    if sigma_d <= 0.0 or not math.isfinite(sigma_d):
        raise ValueError(f"sigma_d must be finite and strictly positive, got {sigma_d}.")
    if lam < 0.0 or not math.isfinite(lam):
        raise ValueError(f"lam must be finite and non-negative, got {lam}.")

    d = data_stats.d
    dev = data_stats.G_d.device
    eye = torch.eye(d, dtype=torch.float64, device=dev)
    inv_sig_sq = 1.0 / (float(sigma_d) ** 2)

    A_d = float(alpha) * eye + inv_sig_sq * data_stats.G_d.to(dtype=torch.float64)
    A_d = 0.5 * (A_d + A_d.T)
    rhs = inv_sig_sq * data_stats.h_d.to(dtype=torch.float64)

    sobolev_s = 0.0
    if phys_stats is not None and lam > 0.0:
        if phys_stats.d != d:
            raise ValueError(f"Feature dimension mismatch: data d={d}, phys d={phys_stats.d}.")
        B = float(lam) * phys_stats.G_p.to(device=dev, dtype=torch.float64)
        B = 0.5 * (B + B.T)
        rhs = rhs + float(lam) * phys_stats.h_p.to(device=dev, dtype=torch.float64)
        sobolev_s = phys_stats.sobolev_s
    else:
        B = torch.zeros((d, d), dtype=torch.float64, device=dev)
        if phys_stats is not None:
            sobolev_s = phys_stats.sobolev_s

    precision = 0.5 * ((A_d + B) + (A_d + B).T)
    chol = torch.linalg.cholesky(precision)
    Sigma_post = torch.cholesky_inverse(chol)
    Sigma_post = 0.5 * (Sigma_post + Sigma_post.T)
    w_post = torch.cholesky_solve(rhs.unsqueeze(-1), chol).squeeze(-1)

    return LLLAPosterior(
        w_post=w_post,
        Sigma_post=Sigma_post,
        A_d=A_d,
        B=B,
        precision=precision,
        alpha=float(alpha),
        sigma_d=float(sigma_d),
        lam=float(lam),
        sobolev_s=float(sobolev_s),
        center_spatial_mean=data_stats.center_spatial_mean,
    )


def _psd_factor(Sigma: torch.Tensor) -> torch.Tensor:
    """Return real factor F (d, d) such that F @ F^T == Sigma with non-negative eigenvalues."""
    S = 0.5 * (Sigma.to(dtype=torch.float64) + Sigma.to(dtype=torch.float64).T)
    try:
        return torch.linalg.cholesky(S)
    except RuntimeError:
        eigvals, eigvecs = torch.linalg.eigh(S)
        return eigvecs * eigvals.clamp_min(0.0).sqrt().unsqueeze(0)


def predict_llla_moments(
    posterior: LLLAPosterior,
    Phi_test: torch.Tensor,
    compute_fourier: bool = True,
    batch_size: int | None = None,
) -> LLLAPrediction:
    """Compute exact analytic spatial and Fourier modal predictive moments at any resolution (H, W).

    For test feature maps Phi_test of shape (N_test, d, H, W):
      - Spatial mean: mean_u[n] = sum_j w_post[j] * Phi_test[n, j]
      - Spatial pointwise variance: var_u[n, x, y] = Phi_test[n, :, x, y]^T Sigma_post Phi_test[n, :, x, y]
      - Fourier modal variance on rfft2 layout:
            var_k_real = Re(Phi_hat_k)^T Sigma_post Re(Phi_hat_k)
            var_k_imag = Im(Phi_hat_k)^T Sigma_post Im(Phi_hat_k)
            v_k        = var_k_real + var_k_imag = E[|u_hat_k - E[u_hat_k]|^2]
    """
    if Phi_test.ndim != 4:
        raise ValueError(f"Expected Phi_test shape (N, d, H, W), got {tuple(Phi_test.shape)}.")
    n_test, d, H, W = Phi_test.shape
    if d != posterior.w_post.shape[0]:
        raise ValueError(f"Feature dim mismatch: Phi_test d={d}, posterior d={posterior.w_post.shape[0]}.")

    dev = Phi_test.device
    w_post = posterior.w_post.to(device=dev, dtype=torch.float64)
    F = _psd_factor(posterior.Sigma_post).to(device=dev, dtype=torch.float64)  # (d, d), F F^T = Sigma

    step = n_test if batch_size is None else max(1, int(batch_size))
    mean_chunks = []
    var_chunks = []
    mean_hat_chunks = []
    vk_chunks = []
    vk_re_chunks = []
    vk_im_chunks = []

    for start in range(0, n_test, step):
        end = min(start + step, n_test)
        phi_b = center_features(Phi_test[start:end], center_spatial_mean=posterior.center_spatial_mean)

        mean_b = torch.einsum("j,bjxy->bxy", w_post, phi_b)
        proj_b = torch.einsum("bjxy,jr->brxy", phi_b, F)
        var_b = proj_b.pow(2).sum(dim=1)
        mean_chunks.append(mean_b)
        var_chunks.append(var_b)

        if compute_fourier:
            phi_hat = rfft2_norm(phi_b)  # (B, d, H, W//2+1) complex128
            mean_hat_b = rfft2_norm(mean_b)
            z_re = torch.einsum("bjxy,jr->brxy", phi_hat.real, F)
            z_im = torch.einsum("bjxy,jr->brxy", phi_hat.imag, F)
            vre_b = z_re.pow(2).sum(dim=1)
            vim_b = z_im.pow(2).sum(dim=1)
            vk_b = vre_b + vim_b
            mean_hat_chunks.append(mean_hat_b)
            vk_re_chunks.append(vre_b)
            vk_im_chunks.append(vim_b)
            vk_chunks.append(vk_b)

    return LLLAPrediction(
        mean_u=torch.cat(mean_chunks, dim=0),
        var_u=torch.cat(var_chunks, dim=0),
        mean_u_hat=torch.cat(mean_hat_chunks, dim=0) if compute_fourier else None,
        v_k=torch.cat(vk_chunks, dim=0) if compute_fourier else None,
        var_k_real=torch.cat(vk_re_chunks, dim=0) if compute_fourier else None,
        var_k_imag=torch.cat(vk_im_chunks, dim=0) if compute_fourier else None,
    )


def sample_llla_draws(
    posterior: LLLAPosterior,
    Phi_test: torch.Tensor,
    n_draws: int,
    generator: torch.Generator | None = None,
    shared_weights: bool = False,
) -> torch.Tensor:
    """Draw M exact Gaussian posterior predictive samples u_i(x) = w_i^T Phi(x).

    Args:
        posterior: Fitted LLLAPosterior.
        Phi_test: Test feature maps of shape (N_test, d, H, W).
        n_draws: Number of posterior draws M >= 1.
        generator: Optional torch.Generator for reproducibility.
        shared_weights: If True, share the same M weight draws across all N_test inputs;
            if False (default), draw independent M weights per test input.

    Returns:
        Real float64 tensor of shape (N_test, M, H, W).
    """
    if n_draws < 1:
        raise ValueError(f"n_draws must be >= 1, got {n_draws}.")
    if Phi_test.ndim != 4:
        raise ValueError(f"Expected Phi_test shape (N, d, H, W), got {tuple(Phi_test.shape)}.")

    n_test, d, _, _ = Phi_test.shape
    dev = Phi_test.device
    phi = center_features(Phi_test, center_spatial_mean=posterior.center_spatial_mean)
    w_post = posterior.w_post.to(device=dev, dtype=torch.float64)
    F = _psd_factor(posterior.Sigma_post).to(device=dev, dtype=torch.float64)

    if shared_weights:
        eps = torch.randn((n_draws, d), generator=generator, dtype=torch.float64, device=dev)
        w_draws = w_post.unsqueeze(0) + eps @ F.T  # (M, d)
        return torch.einsum("mj,bjxy->bmxy", w_draws, phi)

    eps = torch.randn((n_test, n_draws, d), generator=generator, dtype=torch.float64, device=dev)
    w_draws = w_post.view(1, 1, d) + torch.einsum("bmr,jr->bmj", eps, F)
    return torch.einsum("bmj,bjxy->bmxy", w_draws, phi)


def sweep_llla_variants(
    data_stats: LLLADataStats,
    phys_stats_raw: LLLAPhysicsStats,
    phys_stats_sobolev: LLLAPhysicsStats,
    lambdas_raw: list[float] | tuple[float, ...],
    xi_ref_sq: float,
    n_eff: float | None = None,
    alpha: float | None = None,
    sigma_d: float | None = None,
) -> dict[str, Any]:
    """Fit data-only, raw-L2 sweep, and scale-matched Sobolev sweep holding (alpha, sigma_d) fixed."""
    if alpha is None or sigma_d is None:
        eff_n = float(data_stats.n_train) if (n_eff is None and data_stats.n_train > data_stats.d) else n_eff
        alpha_sel, sigma_d_sel, ml_info = fit_data_only_marginal_likelihood(
            data_stats.G_d, data_stats.h_d, data_stats.y_sq_mean, n_eff=eff_n
        )
    else:
        alpha_sel, sigma_d_sel, ml_info = float(alpha), float(sigma_d), {}

    data_only = fit_llla_posterior(data_stats, alpha_sel, sigma_d_sel, phys_stats=None, lam=0.0)
    raw_posteriors = {}
    sobolev_posteriors = {}
    for lam_r in lambdas_raw:
        lam_f = float(lam_r)
        raw_posteriors[lam_f] = fit_llla_posterior(
            data_stats, alpha_sel, sigma_d_sel, phys_stats=phys_stats_raw, lam=lam_f
        )
        lam_h = match_sobolev_lambda(lam_f, xi_ref_sq=xi_ref_sq, s=phys_stats_sobolev.sobolev_s)
        sobolev_posteriors[lam_f] = fit_llla_posterior(
            data_stats, alpha_sel, sigma_d_sel, phys_stats=phys_stats_sobolev, lam=lam_h
        )

    return {
        "alpha": alpha_sel,
        "sigma_d": sigma_d_sel,
        "marginal_likelihood_info": ml_info,
        "data_only": data_only,
        "raw_l2": raw_posteriors,
        "sobolev": sobolev_posteriors,
    }


# ---------------------------------------------------------------------------
# Verification Helpers
# ---------------------------------------------------------------------------


def check_loewner_bound(
    A_d: torch.Tensor,
    B: torch.Tensor,
    Phi_test: torch.Tensor | None = None,
    center_spatial_mean: bool = True,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Verify Proposition 3 Loewner bound: (A_d + B)^{-1} <= A_d^{-1} and non-increasing variance.

    Checks that all eigenvalues of A_d^{-1} - (A_d + B)^{-1} are >= -tol. If Phi_test is
    supplied, also checks that projected spatial pointwise variance and rfft2 modal variance
    do not increase anywhere under the added physics precision B.
    """
    A_64 = 0.5 * (A_d.to(dtype=torch.float64) + A_d.to(dtype=torch.float64).T)
    B_64 = 0.5 * (B.to(dtype=torch.float64) + B.to(dtype=torch.float64).T)
    A_plus_B = 0.5 * ((A_64 + B_64) + (A_64 + B_64).T)

    min_eig_B = float(torch.linalg.eigvalsh(B_64).min().item())
    Sigma_d = torch.cholesky_inverse(torch.linalg.cholesky(A_64))
    Sigma_p = torch.cholesky_inverse(torch.linalg.cholesky(A_plus_B))
    diff = 0.5 * ((Sigma_d - Sigma_p) + (Sigma_d - Sigma_p).T)
    eigs_diff = torch.linalg.eigvalsh(diff)

    min_eig_diff = float(eigs_diff.min().item())
    max_eig_diff = float(eigs_diff.max().item())
    trace_diff = float(torch.trace(diff).item())
    passed = (min_eig_B >= -tol) and (min_eig_diff >= -tol)

    out: dict[str, Any] = {
        "passed": passed,
        "min_eig_B": min_eig_B,
        "min_eig_Sigma_diff": min_eig_diff,
        "max_eig_Sigma_diff": max_eig_diff,
        "trace_Sigma_diff": trace_diff,
    }

    if Phi_test is not None:
        zeros_w = torch.zeros(A_64.shape[0], dtype=torch.float64, device=A_64.device)
        dummy_d = LLLAPosterior(
            w_post=zeros_w,
            Sigma_post=Sigma_d,
            A_d=A_64,
            B=torch.zeros_like(B_64),
            precision=A_64,
            alpha=1.0,
            sigma_d=1.0,
            lam=0.0,
            sobolev_s=0.0,
            center_spatial_mean=center_spatial_mean,
        )
        dummy_p = LLLAPosterior(
            w_post=zeros_w,
            Sigma_post=Sigma_p,
            A_d=A_64,
            B=B_64,
            precision=A_plus_B,
            alpha=1.0,
            sigma_d=1.0,
            lam=1.0,
            sobolev_s=0.0,
            center_spatial_mean=center_spatial_mean,
        )
        pred_d = predict_llla_moments(dummy_d, Phi_test, compute_fourier=True)
        pred_p = predict_llla_moments(dummy_p, Phi_test, compute_fourier=True)
        max_spatial_inc = float((pred_p.var_u - pred_d.var_u).max().item())
        assert pred_p.v_k is not None and pred_d.v_k is not None
        max_modal_inc = float((pred_p.v_k - pred_d.v_k).max().item())
        out["max_spatial_var_increase"] = max_spatial_inc
        out["max_modal_var_increase"] = max_modal_inc
        out["passed"] = bool(passed and max_spatial_inc <= tol and max_modal_inc <= tol)

    return out


def check_expressivity(
    w_data: torch.Tensor,
    Phi: torch.Tensor,
    u_true: torch.Tensor,
    center_spatial_mean: bool = True,
    eps: float = 1e-30,
) -> dict[str, Any]:
    """Check last-layer feature expressivity on data-only ridge fit (Section 3 verification note).

    Reports relative L2 fit error (mean per-sample and RMS), MSE, R^2, and spatial-mean residual.
    """
    phi = center_features(Phi, center_spatial_mean=center_spatial_mean)
    w64 = w_data.to(device=phi.device, dtype=torch.float64)
    u64 = u_true.to(device=phi.device, dtype=torch.float64)

    u_pred = torch.einsum("j,bjxy->bxy", w64, phi)
    err = u_pred - u64
    err_sq = spatial_l2_sq(err)
    tgt_sq = spatial_l2_sq(u64)

    rel_l2_per_sample = (err_sq / tgt_sq.clamp_min(eps)).sqrt()
    mse_l2 = float(err_sq.mean().item())
    target_power = float(tgt_sq.mean().item())
    rel_l2_rms = float(math.sqrt(mse_l2 / max(target_power, eps)))
    r2 = 1.0 - (mse_l2 / max(target_power, eps))

    return {
        "rel_l2_mean": float(rel_l2_per_sample.mean().item()),
        "rel_l2_median": float(rel_l2_per_sample.median().item()),
        "rel_l2_rms": rel_l2_rms,
        "mse_l2": mse_l2,
        "target_power_l2": target_power,
        "r2_score": float(r2),
        "max_abs_err": float(err.abs().max().item()),
        "max_abs_spatial_mean_pred": float(u_pred.mean(dim=(-2, -1)).abs().max().item()),
    }
