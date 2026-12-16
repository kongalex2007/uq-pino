r"""Multi-resolution spectral projections, de-aliased periodic Darcy operator, samplers, and PCG solver.

Implements Section 2.2, Section 2.3, and Section 4.1 (Guardrail 2) of PINO-Research-Extension v3:
- Periodic Darcy PDE on [0, 1)^2:
      L_a u = -div(a grad u) = f,   int u = 0,   int f = 0.
- Differentiable 3/2-rule zero-padded de-aliased spectral flux product a * grad(u).
- Anti-aliased low-pass spectral projection and zero-padded spectral upsampling (`spectral_project_rfft2`),
  plus point-subsampling ablation (`point_subsample`).
- Canonical compact Fourier-coefficient Matérn log-permeability sampler so the exact same
  realization of g is evaluated and exponentiated as a = exp(g) across grids 32^2..512^2.
- Fixed deterministic multi-frequency mean-zero forcing f with S_f(k) propto |k| through ||k||_inf <= 31.
- Batched float64 spectral Preconditioned Conjugate Gradient (PCG) reference solver with
  constant-coefficient preconditioner (-a_bar * Delta)^{-1}.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from uq_pino.fourier import (
    FourierGrid,
    enforce_rfft2_symmetry,
    irfft2_norm,
    rfft2_norm,
    spatial_l2_norm,
    spatial_l2_sq,
    spectral_l2_sq,
)

DEFAULT_FORCING_SEED = 202602


def dealiased_product_size(n: int) -> int:
    """Return the even 3/2-rule zero-padded grid size N_pad for an even grid N."""
    if n < 2 or n % 2 != 0:
        raise ValueError(f"Grid size n must be a positive even integer, got {n}.")
    n_pad = (3 * n) // 2
    if n_pad % 2 == 1:
        n_pad += 1
    return n_pad


def _validate_square_even_field(field: torch.Tensor, name: str = "field") -> int:
    if field.ndim < 2:
        raise ValueError(f"{name} must have at least 2 dimensions (..., N, N), got {tuple(field.shape)}.")
    nx, ny = int(field.shape[-2]), int(field.shape[-1])
    if nx != ny or nx < 2 or nx % 2 != 0:
        raise ValueError(f"{name} must have even square trailing shape (N, N), got ({nx}, {ny}).")
    return nx


def _frequency_axes(
    n: int,
    dtype: torch.dtype,
    device: torch.device,
    grid: FourierGrid | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (KX, KY, xi_x, xi_y, hermitian_weights) on rfft2 layout with Nyquist derivs zeroed."""
    if grid is not None:
        if grid.n != n:
            raise ValueError(f"FourierGrid n={grid.n} does not match tensor grid n={n}.")
        KX = grid.KX.to(device=device)
        KY = grid.KY.to(device=device)
        w = grid.hermitian_weights.to(device=device, dtype=dtype)
    else:
        kx = torch.round(torch.fft.fftfreq(n, d=1.0, device=device) * n).to(torch.int64)
        ky = torch.round(torch.fft.rfftfreq(n, d=1.0, device=device) * n).to(torch.int64)
        KX, KY = torch.meshgrid(kx, ky, indexing="ij")
        w_y = torch.full((n // 2 + 1,), 2.0, dtype=dtype, device=device)
        w_y[0] = 1.0
        w_y[-1] = 1.0
        w = w_y.unsqueeze(0).expand(n, n // 2 + 1)

    two_pi = 2.0 * math.pi
    half = n // 2
    interior = (KX.abs() < half) & (KY < half)
    interior_f = interior.to(dtype=dtype)
    xi_x = (two_pi * KX.to(dtype=dtype)) * interior_f
    xi_y = (two_pi * KY.to(dtype=dtype)) * interior_f
    return KX, KY, xi_x, xi_y, w


def _mul_pos_i(scale_real: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Compute +i * scale_real * z while strictly preserving z's complex dtype."""
    return torch.complex(-scale_real * z.imag, scale_real * z.real)


def _mul_neg_i(scale_real: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Compute -i * scale_real * z while strictly preserving z's complex dtype."""
    return torch.complex(scale_real * z.imag, -scale_real * z.real)


def _spectral_project_rfft2_hat_raw(u_hat: torch.Tensor, target_n: int) -> torch.Tensor:
    """Out-of-place, autograd-safe spectral projection/zero-padding on rfft2 layout.

    Preserves quadrature-normalized (norm='forward') Fourier coefficients on strictly resolved
    interior modes |k_x| < min(N, target_n)//2 and 0 <= k_y < min(N, target_n)//2, and sets
    all higher modes and Nyquist boundaries to zero.
    """
    n = int(u_hat.shape[-2])
    if n < 2 or n % 2 != 0:
        raise ValueError(f"Source rfft2 grid n must be even and >= 2, got {n}.")
    if target_n < 2 or target_n % 2 != 0:
        raise ValueError(f"target_n must be even and >= 2, got {target_n}.")
    if int(u_hat.shape[-1]) != n // 2 + 1:
        raise ValueError(
            f"Expected rfft2 trailing shape ({n}, {n // 2 + 1}), got {tuple(u_hat.shape[-2:])}."
        )

    m = min(n, target_n) // 2
    lead = u_hat.shape[:-2]

    pos_kx = u_hat[..., :m, :m]
    mid_zeros = torch.zeros(
        (*lead, target_n - 2 * m + 1, m),
        dtype=u_hat.dtype,
        device=u_hat.device,
    )
    if m > 1:
        neg_kx = u_hat[..., n - (m - 1) :, :m]
        proj_x = torch.cat((pos_kx, mid_zeros, neg_kx), dim=-2)
    else:
        proj_x = torch.cat((pos_kx, mid_zeros), dim=-2)

    right_pad = (target_n // 2 + 1) - m
    right_zeros = torch.zeros(
        (*lead, target_n, right_pad),
        dtype=u_hat.dtype,
        device=u_hat.device,
    )
    return torch.cat((proj_x, right_zeros), dim=-1)


def spectral_project_rfft2_hat(u_hat: torch.Tensor, target_n: int) -> torch.Tensor:
    """Project/zero-pad an rfft2 spectrum to target_n with exact real-field Hermitian symmetry."""
    out = _spectral_project_rfft2_hat_raw(u_hat, target_n)
    return enforce_rfft2_symmetry(out)


def spectral_project_rfft2(field: torch.Tensor, target_n: int) -> torch.Tensor:
    """Anti-aliased low-pass spectral projection (target_n < N) or upsampling (target_n > N).

    Preserves quadrature-normalized Fourier coefficients (norm='forward') on strictly resolved
    modes |k_x| < min(N, target_n)//2 and k_y < min(N, target_n)//2, dropping Nyquist boundaries
    so real-field Hermitian symmetry is exact. Supports arbitrary leading batch dims (..., N, N).
    """
    _validate_square_even_field(field, name="field")
    if target_n < 2 or target_n % 2 != 0:
        raise ValueError(f"target_n must be even and >= 2, got {target_n}.")

    u_hat = rfft2_norm(field)
    proj_hat = _spectral_project_rfft2_hat_raw(u_hat, target_n)
    if not field.requires_grad:
        proj_hat = enforce_rfft2_symmetry(proj_hat)
    return irfft2_norm(proj_hat, target_n)


def point_subsample(
    field: torch.Tensor,
    target_n: int,
    remove_mean: bool = True,
) -> torch.Tensor:
    """Point-subsampling ablation with stride N // target_n (and optional mean removal)."""
    n = _validate_square_even_field(field, name="field")
    if target_n < 1 or n % target_n != 0:
        raise ValueError(f"target_n must divide N={n} evenly, got target_n={target_n}.")
    stride = n // target_n
    sub = field[..., ::stride, ::stride]
    if remove_mean:
        sub = sub - sub.mean(dim=(-2, -1), keepdim=True)
    return sub


def dealiased_product_hat(
    x_hat: torch.Tensor,
    y_hat: torch.Tensor,
    n: int,
) -> torch.Tensor:
    """Compute rfft2 coefficients of the 3/2-rule de-aliased product of two fields."""
    n_pad = dealiased_product_size(n)
    x_pad = irfft2_norm(_spectral_project_rfft2_hat_raw(x_hat, n_pad), n_pad)
    y_pad = irfft2_norm(_spectral_project_rfft2_hat_raw(y_hat, n_pad), n_pad)
    prod_hat_pad = rfft2_norm(x_pad * y_pad)
    return _spectral_project_rfft2_hat_raw(prod_hat_pad, n)


def dealiased_product(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute the 3/2-rule zero-padded de-aliased product of real fields x and y.

    Supports broadcastable shapes (..., N, N) for even N and is fully PyTorch-differentiable.
    Exact on strictly resolved modes |k_x|, |k_y| < N//2 for inputs band-limited to < N//2.
    """
    nx = _validate_square_even_field(x, name="x")
    ny = _validate_square_even_field(y, name="y")
    if nx != ny:
        raise ValueError(f"x and y must share grid size N, got {nx} and {ny}.")
    prod_hat = dealiased_product_hat(rfft2_norm(x), rfft2_norm(y), nx)
    return irfft2_norm(prod_hat, nx)


def _apply_darcy_from_hat_and_apad(
    u_hat: torch.Tensor,
    a_pad: torch.Tensor,
    n: int,
    n_pad: int,
    xi_x: torch.Tensor,
    xi_y: torch.Tensor,
) -> torch.Tensor:
    """Core differentiable 3/2-rule Darcy operator acting on rfft2 spectrum u_hat and padded a."""
    du_dx_hat = _mul_pos_i(xi_x, u_hat)
    du_dy_hat = _mul_pos_i(xi_y, u_hat)

    du_dx_pad = irfft2_norm(_spectral_project_rfft2_hat_raw(du_dx_hat, n_pad), n_pad)
    du_dy_pad = irfft2_norm(_spectral_project_rfft2_hat_raw(du_dy_hat, n_pad), n_pad)

    qx_pad = a_pad * du_dx_pad
    qy_pad = a_pad * du_dy_pad

    qx_hat = _spectral_project_rfft2_hat_raw(rfft2_norm(qx_pad), n)
    qy_hat = _spectral_project_rfft2_hat_raw(rfft2_norm(qy_pad), n)

    div_q_hat = xi_x * qx_hat + xi_y * qy_hat
    return _mul_neg_i(torch.ones((), dtype=xi_x.dtype, device=xi_x.device), div_q_hat)


def apply_darcy_operator_hat(
    u: torch.Tensor,
    a: torch.Tensor,
    grid: FourierGrid | None = None,
) -> torch.Tensor:
    """Compute rfft2 coefficients of L_a u = -div(a grad u) with 3/2-rule de-aliasing.

    Args:
        u: Real field of shape (..., [M,] N, N).
        a: Real permeability field of shape (..., N, N) (broadcasts over draw dim M if u.ndim == a.ndim + 1).
        grid: Optional FourierGrid matching N.

    Returns:
        Complex rfft2 tensor of shape (..., [M,] N, N//2 + 1) with DC and Nyquist set to 0.
    """
    n = _validate_square_even_field(u, name="u")
    na = _validate_square_even_field(a, name="a")
    if n != na:
        raise ValueError(f"u and a must share grid size N, got {n} and {na}.")

    n_pad = dealiased_product_size(n)
    dtype = torch.promote_types(u.dtype, a.dtype)
    u_work = u.to(dtype=dtype)
    a_work = a.to(dtype=dtype, device=u.device)

    _, _, xi_x, xi_y, _ = _frequency_axes(n, dtype=dtype, device=u_work.device, grid=grid)

    a_hat = rfft2_norm(a_work)
    a_pad = irfft2_norm(_spectral_project_rfft2_hat_raw(a_hat, n_pad), n_pad)
    if u_work.ndim == a_work.ndim + 1:
        a_pad = a_pad.unsqueeze(-3)

    u_hat = rfft2_norm(u_work)
    return _apply_darcy_from_hat_and_apad(u_hat, a_pad, n, n_pad, xi_x, xi_y)


def apply_darcy_operator(
    u: torch.Tensor,
    a: torch.Tensor,
    grid: FourierGrid | None = None,
) -> torch.Tensor:
    """Apply L_a u = -div(a grad u) with 3/2-rule de-aliasing and return spatial field."""
    n = _validate_square_even_field(u, name="u")
    return irfft2_norm(apply_darcy_operator_hat(u, a, grid=grid), n)


def darcy_residual_hat(
    u: torch.Tensor,
    a: torch.Tensor,
    f: torch.Tensor,
    grid: FourierGrid | None = None,
) -> torch.Tensor:
    """Compute rfft2 Darcy residual R_hat = L_a u - f with DC zeroed.

    Broadcasts `a` and `f` over draw dim M when u has shape (..., M, N, N) and a/f have (..., N, N).
    """
    n = _validate_square_even_field(u, name="u")
    nf = _validate_square_even_field(f, name="f")
    if n != nf:
        raise ValueError(f"u and f must share grid size N, got {n} and {nf}.")

    Lu_hat = apply_darcy_operator_hat(u, a, grid=grid)
    f_hat = rfft2_norm(f.to(dtype=Lu_hat.real.dtype, device=Lu_hat.device))
    if Lu_hat.ndim == f_hat.ndim + 1:
        f_hat = f_hat.unsqueeze(-3)

    res_hat = Lu_hat - f_hat
    dc_mask = torch.ones((n, n // 2 + 1), dtype=Lu_hat.real.dtype, device=Lu_hat.device)
    dc_mask[0, 0] = 0.0
    return res_hat * dc_mask


def matern_power_grid(
    grid: FourierGrid,
    max_k: int = 8,
    tau: float = 4.0 * math.pi,
    alpha: float = 1.75,
    sigma_g: float = 0.5,
) -> torch.Tensor:
    """Compute Matérn-like power spectrum S_g(k) propto (tau^2 + |xi_k|^2)^{-alpha} on rfft2 layout.

    Supported on 0 < ||k||_inf <= max_k and normalized with Hermitian weights so
        sum_k w_k S_g(k) = sigma_g^2.
    """
    if max_k < 1 or max_k >= grid.n // 2:
        raise ValueError(f"Expected 1 <= max_k < grid.n//2={grid.n // 2}, got max_k={max_k}.")
    if sigma_g <= 0.0:
        raise ValueError(f"sigma_g must be positive, got {sigma_g}.")

    support = (grid.k_inf > 0) & (grid.k_inf <= max_k)
    power = torch.zeros_like(grid.xi_sq)
    raw = (tau ** 2 + grid.xi_sq[support]).pow(-alpha)
    w_sum = float((grid.hermitian_weights[support] * raw).sum().item())
    power[support] = raw * ((sigma_g ** 2) / w_sum)
    return power


def _compact_coeff_axes(
    max_k: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build canonical compact rfft2-order axes of shape (2*max_k + 1, max_k + 1)."""
    pos = torch.arange(0, max_k + 1, dtype=torch.int64, device=device)
    neg = torch.arange(-max_k, 0, dtype=torch.int64, device=device)
    kx = torch.cat((pos, neg), dim=0)
    ky = pos
    KX, KY = torch.meshgrid(kx, ky, indexing="ij")
    xi_sq = ((2.0 * math.pi) ** 2) * (KX.to(dtype).pow(2) + KY.to(dtype).pow(2))
    w_y = torch.full((max_k + 1,), 2.0, dtype=dtype, device=device)
    w_y[0] = 1.0
    w = w_y.unsqueeze(0).expand(2 * max_k + 1, max_k + 1)
    nonzero = (KX != 0) | (KY != 0)
    return KX, KY, xi_sq, w, nonzero


def sample_log_permeability_coeffs(
    batch_shape: tuple[int, ...],
    max_k: int = 8,
    tau: float = 4.0 * math.pi,
    alpha: float = 1.75,
    sigma_g: float = 0.5,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample compact canonical Fourier coefficients of mean-zero Matérn log-permeability g.

    Returns a complex tensor of shape (*batch_shape, 2*max_k + 1, max_k + 1) in standard
    rfft2 frequency order:
        axis -2: k_x in [0, 1, ..., max_k, -max_k, ..., -1]
        axis -1: k_y in [0, 1, ..., max_k]
    with exact conjugate symmetry on k_y = 0 so the exact same realization of g can be
    evaluated on any even periodic grid via `eval_coeffs_on_grid(coeffs, n)`.
    """
    if max_k < 1:
        raise ValueError(f"max_k must be >= 1, got {max_k}.")
    if sigma_g <= 0.0:
        raise ValueError(f"sigma_g must be positive, got {sigma_g}.")

    dev = torch.empty(0, device=device).device
    complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64

    KX, KY, xi_sq, w, nonzero = _compact_coeff_axes(max_k, dtype=dtype, device=dev)
    raw = torch.zeros_like(xi_sq)
    raw[nonzero] = (tau ** 2 + xi_sq[nonzero]).pow(-alpha)
    power = raw * ((sigma_g ** 2) / float((w * raw).sum().item()))

    pos_mask = nonzero & ((KY > 0) | ((KY == 0) & (KX > 0)))
    ix, iy = torch.nonzero(pos_mask, as_tuple=True)
    std = torch.sqrt(power[ix, iy] / 2.0)

    shape = (*batch_shape, int(ix.numel()))
    re = torch.randn(shape, generator=generator, dtype=dtype, device=dev) * std
    im = torch.randn(shape, generator=generator, dtype=dtype, device=dev) * std
    sampled = torch.complex(re, im)

    coeffs = torch.zeros((*batch_shape, 2 * max_k + 1, max_k + 1), dtype=complex_dtype, device=dev)
    coeffs[..., ix, iy] = sampled

    pos_kx_idx = torch.arange(1, max_k + 1, device=dev)
    neg_kx_idx = (2 * max_k + 1) - pos_kx_idx
    coeffs[..., neg_kx_idx, 0] = torch.conj(coeffs[..., pos_kx_idx, 0])
    return coeffs


def eval_coeffs_on_grid(coeffs: torch.Tensor, n: int) -> torch.Tensor:
    """Evaluate compact canonical Fourier coefficients of shape (..., 2*max_k+1, max_k+1) on an N x N grid.

    If max_k >= n // 2, cleanly projects to strictly resolved modes |k_x|, |k_y| < n // 2 without aliasing.
    """
    if coeffs.ndim < 2:
        raise ValueError(f"coeffs must have at least 2 dimensions, got {tuple(coeffs.shape)}.")
    if n < 2 or n % 2 != 0:
        raise ValueError(f"Grid size n must be even and >= 2, got {n}.")

    max_k = int(coeffs.shape[-1]) - 1
    if max_k < 0 or int(coeffs.shape[-2]) != 2 * max_k + 1:
        raise ValueError(
            f"Expected compact coeffs shape (..., 2*max_k+1, max_k+1), got {tuple(coeffs.shape)}."
        )

    m = min(max_k, n // 2 - 1)
    lead = coeffs.shape[:-2]
    u_hat = torch.zeros((*lead, n, n // 2 + 1), dtype=coeffs.dtype, device=coeffs.device)

    u_hat[..., : m + 1, : m + 1] = coeffs[..., : m + 1, : m + 1]
    if m >= 1:
        u_hat[..., n - m :, : m + 1] = coeffs[..., (2 * max_k + 1) - m :, : m + 1]

    u_hat = enforce_rfft2_symmetry(u_hat)
    return irfft2_norm(u_hat, n)


def permeability_diagnostics(a: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compute per-realization contrast and gradient norms of permeability field a (..., N, N)."""
    n = _validate_square_even_field(a, name="a")
    _, _, xi_x, xi_y, _ = _frequency_axes(n, dtype=a.dtype, device=a.device)

    a_min = a.amin(dim=(-2, -1))
    a_max = a.amax(dim=(-2, -1))
    a_mean = a.mean(dim=(-2, -1))
    contrast = a_max / a_min

    a_hat = rfft2_norm(a)
    da_dx = irfft2_norm(_mul_pos_i(xi_x, a_hat), n)
    da_dy = irfft2_norm(_mul_pos_i(xi_y, a_hat), n)
    grad_mag_sq = da_dx.pow(2) + da_dy.pow(2)
    grad_l2 = grad_mag_sq.mean(dim=(-2, -1)).sqrt()
    grad_max = grad_mag_sq.sqrt().amax(dim=(-2, -1))

    return {
        "contrast": contrast,
        "a_min": a_min,
        "a_max": a_max,
        "a_mean": a_mean,
        "grad_l2": grad_l2,
        "grad_max": grad_max,
    }


def make_fixed_darcy_forcing(
    n: int,
    max_k: int = 31,
    seed: int = DEFAULT_FORCING_SEED,
    target_rms: float = 1.0,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Create the fixed deterministic multi-frequency mean-zero Darcy forcing f on grid n x n.

    Generated deterministically in float64 on CPU with power spectrum S_f(k) propto |k|
    on 0 < ||k||_inf <= max_k, normalized to `target_rms` on N_max = max(256, 2*(max_k+1)),
    and spectrally projected to `n` without aliasing.
    """
    if n < 2 or n % 2 != 0:
        raise ValueError(f"Grid size n must be even and >= 2, got {n}.")
    if max_k < 1:
        raise ValueError(f"max_k must be >= 1, got {max_k}.")
    if target_rms <= 0.0:
        raise ValueError(f"target_rms must be positive, got {target_rms}.")

    cpu = torch.device("cpu")
    gen = torch.Generator(device=cpu).manual_seed(int(seed))
    KX, KY, _, _, nonzero = _compact_coeff_axes(max_k, dtype=torch.float64, device=cpu)
    k_mag = torch.sqrt(KX.to(torch.float64).pow(2) + KY.to(torch.float64).pow(2))

    pos_mask = nonzero & ((KY > 0) | ((KY == 0) & (KX > 0)))
    ix, iy = torch.nonzero(pos_mask, as_tuple=True)
    std = torch.sqrt(k_mag[ix, iy] / 2.0)

    re = torch.randn((int(ix.numel()),), generator=gen, dtype=torch.float64, device=cpu) * std
    im = torch.randn((int(ix.numel()),), generator=gen, dtype=torch.float64, device=cpu) * std

    coeffs = torch.zeros((2 * max_k + 1, max_k + 1), dtype=torch.complex128, device=cpu)
    coeffs[ix, iy] = torch.complex(re, im)
    pos_kx_idx = torch.arange(1, max_k + 1, device=cpu)
    neg_kx_idx = (2 * max_k + 1) - pos_kx_idx
    coeffs[neg_kx_idx, 0] = torch.conj(coeffs[pos_kx_idx, 0])

    n_ref = max(256, 2 * (max_k + 1))
    if n_ref % 2 == 1:
        n_ref += 1
    f_ref = eval_coeffs_on_grid(coeffs, n_ref)
    current_rms = float(spatial_l2_norm(f_ref).item())
    coeffs = coeffs * (float(target_rms) / current_rms)

    f_n = eval_coeffs_on_grid(coeffs, n)
    return f_n.to(device=device, dtype=dtype)


def make_fixed_darcy_cond_forcing(
    n: int,
    *,
    max_k_pde: int = 31,
    max_k_cond: int = 15,
    seed: int = DEFAULT_FORCING_SEED,
    target_rms: float = 1.0,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Create the grid-invariant band-limited Darcy conditioning forcing f_15 on grid n x n.

    Constructs the exact `max_k_pde` fixed Darcy PDE forcing (normalized to `target_rms` on
    `N_ref = max(256, 2*(max_k_pde+1))`), restricts it to strictly resolved conditioning modes
    `0 < ||k||_inf <= max_k_cond` (default 15, matching the 32^2 training grid), and evaluates
    on grid `n` without aliasing. Guarantees identical RMS and Fourier spectrum on all grids
    `n >= 2 * (max_k_cond + 1)` (e.g., 32^2..256^2).
    """
    if max_k_cond < 1 or max_k_cond > max_k_pde:
        raise ValueError(
            f"Expected 1 <= max_k_cond <= max_k_pde={max_k_pde}, got max_k_cond={max_k_cond}."
        )
    if n < 2 or n % 2 != 0:
        raise ValueError(f"Grid size n must be even and >= 2, got {n}.")
    n_cond_min = 2 * (max_k_cond + 1)
    f_band = make_fixed_darcy_forcing(
        n_cond_min,
        max_k=max_k_pde,
        seed=seed,
        target_rms=target_rms,
        dtype=torch.float64,
        device="cpu",
    )
    f_n = f_band if n == n_cond_min else spectral_project_rfft2(f_band, n)
    return f_n.to(device=device, dtype=dtype)


def _hermitian_dot(x_hat: torch.Tensor, y_hat: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Real L2 inner product <x, y> computed from rfft2 spectra with Hermitian weights."""
    return (w * (x_hat.real * y_hat.real + x_hat.imag * y_hat.imag)).sum(dim=(-2, -1))


def solve_periodic_darcy(
    a: torch.Tensor,
    f: torch.Tensor,
    tol: float = 1e-10,
    max_iter: int = 1000,
    grid: FourierGrid | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Solve -div(a grad u) = f with int u = 0 in float64 using batched spectral PCG.

    Uses the constant-coefficient spectral preconditioner M^{-1} = (-a_bar * Delta)^{-1}
    on strictly interior nonzero modes 0 < ||k||_inf < N//2 and exact 3/2-rule de-aliased
    operator applications.

    Args:
        a: Strictly positive permeability field of shape (..., N, N).
        f: Mean-zero forcing field of shape (..., N, N), broadcastable with `a`.
        tol: Relative L2 residual convergence tolerance.
        max_iter: Maximum PCG iterations.
        grid: Optional FourierGrid matching N.

    Returns:
        Tuple (u, info) where u has broadcast shape (*batch_shape, N, N) in float64 and
        info contains `rel_residual_max`, `rel_residual_median`, `abs_residual_max`,
        `iterations`, `iterations_mean`, and `converged`.
    """
    n = _validate_square_even_field(a, name="a")
    nf = _validate_square_even_field(f, name="f")
    if n != nf:
        raise ValueError(f"a and f must share grid size N, got {n} and {nf}.")

    device = a.device
    a_b, f_b = torch.broadcast_tensors(a.to(dtype=torch.float64), f.to(dtype=torch.float64, device=device))
    batch_shape = tuple(a_b.shape[:-2])
    B = math.prod(batch_shape) if batch_shape else 1
    a_flat = a_b.reshape(B, n, n)
    f_flat = f_b.reshape(B, n, n)

    if float(a_flat.amin().item()) <= 0.0:
        raise ValueError("Permeability field `a` must be strictly positive.")

    n_pad = dealiased_product_size(n)
    KX, KY, xi_x, xi_y, w = _frequency_axes(n, dtype=torch.float64, device=device, grid=grid)

    half = n // 2
    interior_nonzero = ((KX != 0) | (KY != 0)) & (KX.abs() < half) & (KY < half)
    interior_f = interior_nonzero.to(dtype=torch.float64)

    xi_sq = ((2.0 * math.pi) ** 2) * (KX.to(torch.float64).pow(2) + KY.to(torch.float64).pow(2))
    inv_xi_sq = torch.zeros_like(xi_sq)
    inv_xi_sq[interior_nonzero] = 1.0 / xi_sq[interior_nonzero]

    a_hat = rfft2_norm(a_flat)
    a_pad = irfft2_norm(_spectral_project_rfft2_hat_raw(a_hat, n_pad), n_pad)
    if float(a_pad.amin().item()) <= 0.0:
        raise ValueError("3/2-rule zero-padded permeability `a_pad` is not strictly positive.")

    a_bar = a_flat.mean(dim=(-2, -1))  # (B,)
    precond = inv_xi_sq.unsqueeze(0) / a_bar[:, None, None]  # (B, N, N//2 + 1)

    f_hat_full = rfft2_norm(f_flat)
    f_hat = f_hat_full * interior_f
    f_norm = _hermitian_dot(f_hat, f_hat, w).clamp_min(0.0).sqrt()

    u_hat = torch.zeros_like(f_hat)
    r_hat = f_hat.clone()
    z_hat = precond * r_hat
    p_hat = z_hat.clone()
    rz = _hermitian_dot(r_hat, z_hat, w)

    active = f_norm > 0.0
    iters_per_sample = torch.zeros((B,), dtype=torch.int64, device=device)
    rel_res = torch.zeros((B,), dtype=torch.float64, device=device)
    rel_res[active] = 1.0

    for it in range(1, max_iter + 1):
        if not bool(active.any().item()):
            break
        act = torch.nonzero(active, as_tuple=True)[0]

        Ap_hat = _apply_darcy_from_hat_and_apad(
            p_hat[act], a_pad[act], n, n_pad, xi_x, xi_y
        )
        pAp = _hermitian_dot(p_hat[act], Ap_hat, w)
        if bool((pAp <= 0.0).any().item()):
            raise RuntimeError("Encountered non-positive curvature p^T L_a p in Darcy PCG.")

        alpha = rz[act] / pAp
        u_hat[act] = u_hat[act] + alpha[:, None, None] * p_hat[act]
        r_hat[act] = r_hat[act] - alpha[:, None, None] * Ap_hat

        r_norm_act = _hermitian_dot(r_hat[act], r_hat[act], w).clamp_min(0.0).sqrt()
        rel_act = r_norm_act / f_norm[act]
        rel_res[act] = rel_act
        iters_per_sample[act] = it

        still_active = rel_act > tol
        active[act] = still_active
        if not bool(still_active.any().item()):
            continue

        rem = act[still_active]
        z_rem = precond[rem] * r_hat[rem]
        rz_new = _hermitian_dot(r_hat[rem], z_rem, w)
        beta = rz_new / rz[rem]
        p_hat[rem] = z_rem + beta[:, None, None] * p_hat[rem]
        rz[rem] = rz_new

    u_hat = enforce_rfft2_symmetry(u_hat)
    u_flat = irfft2_norm(u_hat, n)

    # Compute true final residual directly from u_flat (no CG drift)
    true_res_hat = _apply_darcy_from_hat_and_apad(
        rfft2_norm(u_flat), a_pad, n, n_pad, xi_x, xi_y
    ) - f_hat
    abs_res = _hermitian_dot(true_res_hat, true_res_hat, w).clamp_min(0.0).sqrt()
    safe_f_norm = torch.where(f_norm > 0.0, f_norm, torch.ones_like(f_norm))
    true_rel_res = torch.where(f_norm > 0.0, abs_res / safe_f_norm, torch.zeros_like(abs_res))

    info: dict[str, Any] = {
        "rel_residual_max": float(true_rel_res.max().item()),
        "rel_residual_median": float(true_rel_res.median().item()),
        "abs_residual_max": float(abs_res.max().item()),
        "iterations": int(iters_per_sample.max().item()),
        "iterations_mean": float(iters_per_sample.to(torch.float64).mean().item()),
        "converged": bool((true_rel_res <= tol).all().item()),
    }
    return u_flat.reshape(*batch_shape, n, n), info


def verify_darcy_convergence(
    n_ref: int = 256,
    n_fine: int = 512,
    n_samples: int = 4,
    seed: int = 0,
    max_k_g: int = 8,
    max_k_f: int = 31,
    forcing_seed: int = DEFAULT_FORCING_SEED,
    coarse_n: int = 32,
    K: int = 12,
    tol: float = 1e-10,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Verify periodic Darcy reference convergence (n_ref vs n_fine) and coarse projected residual.

    Evaluates identical log-permeability g realizations at `n_ref`, `n_fine`, and `coarse_n`,
    solves Darcy at `n_ref` and `n_fine`, projects `u_fine` to `n_ref`, and computes:
    - Relative L2 and relative H1 errors between `u_ref` and `Pi_{n_ref}(u_fine)`.
    - Per-band (Band 1/2/3) L2 solver floor errors and relative band errors.
    - Coarse-grid projected residual ||L_{a_32}(Pi_32 u_{n_ref}) - f_32||_{L2} / ||f_32||_{L2}.
    """
    if n_fine <= n_ref:
        raise ValueError(f"Expected n_fine > n_ref, got n_ref={n_ref}, n_fine={n_fine}.")

    dev = torch.empty(0, device=device).device
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    g_coeffs = sample_log_permeability_coeffs(
        (n_samples,), max_k=max_k_g, dtype=torch.float64, device=dev, generator=gen
    )

    a_ref = torch.exp(eval_coeffs_on_grid(g_coeffs, n_ref))
    a_fine = torch.exp(eval_coeffs_on_grid(g_coeffs, n_fine))
    a_coarse = torch.exp(eval_coeffs_on_grid(g_coeffs, coarse_n))

    f_ref = make_fixed_darcy_forcing(n_ref, max_k=max_k_f, seed=forcing_seed, dtype=torch.float64, device=dev)
    f_fine = make_fixed_darcy_forcing(n_fine, max_k=max_k_f, seed=forcing_seed, dtype=torch.float64, device=dev)
    f_coarse = make_fixed_darcy_forcing(coarse_n, max_k=max_k_f, seed=forcing_seed, dtype=torch.float64, device=dev)

    u_ref, info_ref = solve_periodic_darcy(a_ref, f_ref, tol=tol)
    u_fine, info_fine = solve_periodic_darcy(a_fine, f_fine, tol=tol)

    u_fine_proj = spectral_project_rfft2(u_fine, n_ref)
    diff = u_ref - u_fine_proj

    grid_ref = FourierGrid.create(n=n_ref, dtype=torch.float64, device=dev)
    diff_hat = rfft2_norm(diff)
    u_hat = rfft2_norm(u_fine_proj)
    w = grid_ref.hermitian_weights
    h1_weight = 1.0 + grid_ref.xi_sq

    diff_power = diff_hat.real.pow(2) + diff_hat.imag.pow(2)
    u_power = u_hat.real.pow(2) + u_hat.imag.pow(2)

    l2_diff_sq = (w * diff_power).sum(dim=(-2, -1))
    l2_u_sq = (w * u_power).sum(dim=(-2, -1))
    h1_diff_sq = (w * h1_weight * diff_power).sum(dim=(-2, -1))
    h1_u_sq = (w * h1_weight * u_power).sum(dim=(-2, -1))

    rel_l2_per_sample = (l2_diff_sq / l2_u_sq).sqrt()
    rel_h1_per_sample = (h1_diff_sq / h1_u_sq).sqrt()

    boundaries = (16, 32, 64, 128, 256, 512)
    nyq_excl = grid_ref.k_inf == (n_ref // 2)
    for bnd in boundaries:
        nyq_excl = nyq_excl | (grid_ref.k_inf == bnd)

    band_masks = {
        "band1": (grid_ref.k_inf > 0) & (grid_ref.k_inf <= K),
        "band2": (grid_ref.k_inf > K) & (grid_ref.k_inf <= 15),
        "band3": (grid_ref.k_inf > 16) & (~nyq_excl),
    }

    solver_floor_by_band: dict[str, float] = {}
    band_rel_l2: dict[str, float] = {}
    band_truth_l2: dict[str, float] = {}
    for name, mask in band_masks.items():
        floor_sq = float((w[mask] * diff_power[:, mask]).sum(dim=-1).mean().item())
        truth_sq = float((w[mask] * u_power[:, mask]).sum(dim=-1).mean().item())
        solver_floor_by_band[name] = floor_sq
        band_truth_l2[name] = truth_sq
        band_rel_l2[name] = math.sqrt(floor_sq / truth_sq) if truth_sq > 0.0 else 0.0

    # Coarse-grid projected residual: ||L_{a_32}(Pi_32 u_{n_ref}) - f_32||_{L2} / ||f_32||_{L2}
    u_coarse_proj = spectral_project_rfft2(u_ref, coarse_n)
    grid_coarse = FourierGrid.create(n=coarse_n, dtype=torch.float64, device=dev)
    res_coarse_hat = darcy_residual_hat(u_coarse_proj, a_coarse, f_coarse, grid=grid_coarse)
    res_coarse_sq = spectral_l2_sq(res_coarse_hat, grid_coarse)
    f_coarse_sq = spatial_l2_sq(f_coarse)
    coarse_rel_res = (res_coarse_sq / f_coarse_sq).sqrt()

    diag_ref = permeability_diagnostics(a_ref)

    return {
        "n_ref": n_ref,
        "n_fine": n_fine,
        "coarse_n": coarse_n,
        "n_samples": n_samples,
        "seed": seed,
        "rel_l2_mean": float(rel_l2_per_sample.mean().item()),
        "rel_l2_max": float(rel_l2_per_sample.max().item()),
        "rel_h1_mean": float(rel_h1_per_sample.mean().item()),
        "rel_h1_max": float(rel_h1_per_sample.max().item()),
        "solver_floor_by_band": solver_floor_by_band,
        "band_truth_l2": band_truth_l2,
        "band_rel_l2": band_rel_l2,
        "coarse_projected_residual_mean": float(coarse_rel_res.mean().item()),
        "coarse_projected_residual_max": float(coarse_rel_res.max().item()),
        "solver_info_ref": info_ref,
        "solver_info_fine": info_fine,
        "contrast_max": float(diag_ref["contrast"].max().item()),
        "contrast_mean": float(diag_ref["contrast"].mean().item()),
    }
