"""Fourier conventions, quadrature-normalized transforms, masks, and symmetry helpers.

Conventions (PINO-Class-Project v3, Section 2):
- Periodic unit square [0, 1)^2 with grid size N x N (default N = 32), cell area 1 / N^2.
- Axis -2 is x with integer frequencies k_x in {0, 1, ..., N/2 - 1, -N/2, ..., -1}.
- Axis -1 is y (rfft2 reduced axis) with integer frequencies k_y in {0, 1, ..., N/2}.
- Wavevectors xi_k = 2 * pi * k.
- Normalized FFT: u_hat = FFT(u) / N^2 (equivalently norm="forward" in torch.fft).
- Hermitian weights on rfft2 layout: 1 on k_y = 0 and k_y = N/2; 2 on 1 <= k_y <= N/2 - 1.
- Observed band O = {k : ||k||_inf <= 8}; hidden band H = {k : 9 <= ||k||_inf <= 15}.
- Hidden conjugate representatives H+ = {k in H : k_y > 0 or (k_y == 0 and k_x > 0)} (336 modes).
- Pair projection P_k u = sqrt(2) * (Re(u_hat_k), Im(u_hat_k)) for k in H+.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


def rfft2_norm(u: torch.Tensor) -> torch.Tensor:
    """Quadrature-normalized real 2D FFT: u_hat = rfft2(u) / N^2."""
    return torch.fft.rfft2(u, norm="forward")


def irfft2_norm(u_hat: torch.Tensor, n: int) -> torch.Tensor:
    """Inverse of rfft2_norm on an (n, n) periodic grid."""
    return torch.fft.irfft2(u_hat, s=(n, n), norm="forward")


def fft2_norm(u: torch.Tensor) -> torch.Tensor:
    """Quadrature-normalized full complex 2D FFT: u_hat = fft2(u) / N^2."""
    return torch.fft.fft2(u, norm="forward")


def spatial_l2_sq(u: torch.Tensor) -> torch.Tensor:
    """Squared spatial L2 norm with cell area 1/N^2 applied once."""
    return u.pow(2).mean(dim=(-2, -1))


def spatial_l2_norm(u: torch.Tensor) -> torch.Tensor:
    """Spatial L2 norm ||u||_{L2} = sqrt((1/N^2) sum_{i,j} u_{i,j}^2)."""
    return spatial_l2_sq(u).sqrt()


@dataclass(frozen=True)
class FourierGrid:
    """Precomputed frequency grids, Hermitian weights, and band masks on rfft2 layout."""

    n: int
    obs_max_k: int
    hid_max_k: int
    dtype: torch.dtype
    device: torch.device

    kx: torch.Tensor
    ky: torch.Tensor
    KX: torch.Tensor
    KY: torch.Tensor
    k_inf: torch.Tensor

    xi_sq: torch.Tensor
    xi_4: torch.Tensor
    inv_xi_sq: torch.Tensor
    hermitian_weights: torch.Tensor

    mask_dc: torch.Tensor
    mask_nyquist: torch.Tensor
    mask_O: torch.Tensor
    mask_O_nonzero: torch.Tensor
    mask_O_pos: torch.Tensor
    mask_H: torch.Tensor
    mask_H_pos: torch.Tensor
    mask_H_comp: torch.Tensor

    H_pos_ix: torch.Tensor
    H_pos_iy: torch.Tensor
    O_pos_ix: torch.Tensor
    O_pos_iy: torch.Tensor

    @classmethod
    def create(
        cls,
        n: int = 32,
        obs_max_k: int = 8,
        hid_max_k: int = 15,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
    ) -> FourierGrid:
        if n % 2 != 0:
            raise ValueError(f"Grid size n must be even, got {n}.")
        if not (0 < obs_max_k < hid_max_k < n // 2):
            raise ValueError(
                f"Expected 0 < obs_max_k < hid_max_k < n//2, got "
                f"obs_max_k={obs_max_k}, hid_max_k={hid_max_k}, n//2={n // 2}."
            )

        # Resolve "cuda" to the concrete "cuda:0" that tensors report, so device equality checks hold.
        dev = torch.empty(0, device=device).device
        kx = torch.round(torch.fft.fftfreq(n, d=1.0, device=dev) * n).to(torch.int64)
        ky = torch.round(torch.fft.rfftfreq(n, d=1.0, device=dev) * n).to(torch.int64)

        KX, KY = torch.meshgrid(kx, ky, indexing="ij")
        k_inf = torch.maximum(KX.abs(), KY.abs())

        two_pi = 2.0 * math.pi
        xi_sq = (two_pi ** 2) * (KX.to(dtype).pow(2) + KY.to(dtype).pow(2))
        xi_4 = xi_sq.pow(2)

        inv_xi_sq = torch.zeros_like(xi_sq)
        nonzero = (KX != 0) | (KY != 0)
        inv_xi_sq[nonzero] = 1.0 / xi_sq[nonzero]

        w_y = torch.full((n // 2 + 1,), 2.0, dtype=dtype, device=dev)
        w_y[0] = 1.0
        w_y[-1] = 1.0
        hermitian_weights = w_y.unsqueeze(0).expand(n, n // 2 + 1).clone()

        mask_dc = (KX == 0) & (KY == 0)
        mask_nyquist = k_inf == (n // 2)
        mask_O = k_inf <= obs_max_k
        mask_O_nonzero = mask_O & (~mask_dc)
        mask_O_pos = mask_O_nonzero & ((KY > 0) | ((KY == 0) & (KX > 0)))
        mask_H = (k_inf > obs_max_k) & (k_inf <= hid_max_k)
        mask_H_pos = mask_H & ((KY > 0) | ((KY == 0) & (KX > 0)))
        mask_H_comp = ~mask_H

        H_pos_ix, H_pos_iy = torch.nonzero(mask_H_pos, as_tuple=True)
        O_pos_ix, O_pos_iy = torch.nonzero(mask_O_pos, as_tuple=True)

        return cls(
            n=n,
            obs_max_k=obs_max_k,
            hid_max_k=hid_max_k,
            dtype=dtype,
            device=dev,
            kx=kx,
            ky=ky,
            KX=KX,
            KY=KY,
            k_inf=k_inf,
            xi_sq=xi_sq,
            xi_4=xi_4,
            inv_xi_sq=inv_xi_sq,
            hermitian_weights=hermitian_weights,
            mask_dc=mask_dc,
            mask_nyquist=mask_nyquist,
            mask_O=mask_O,
            mask_O_nonzero=mask_O_nonzero,
            mask_O_pos=mask_O_pos,
            mask_H=mask_H,
            mask_H_pos=mask_H_pos,
            mask_H_comp=mask_H_comp,
            H_pos_ix=H_pos_ix,
            H_pos_iy=H_pos_iy,
            O_pos_ix=O_pos_ix,
            O_pos_iy=O_pos_iy,
        )

    @property
    def complex_dtype(self) -> torch.dtype:
        if self.dtype == torch.float64:
            return torch.complex128
        if self.dtype == torch.float32:
            return torch.complex64
        raise ValueError(f"Unsupported real dtype: {self.dtype}")

    @property
    def num_H_pos(self) -> int:
        return int(self.H_pos_ix.numel())

    @property
    def num_O_pos(self) -> int:
        return int(self.O_pos_ix.numel())

    def spatial_coords(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return periodic unit-square grid coordinates (X, Y) of shape (N, N)."""
        c = torch.arange(self.n, dtype=self.dtype, device=self.device) / self.n
        return torch.meshgrid(c, c, indexing="ij")

    def full_fft2_masks(self) -> dict[str, torch.Tensor]:
        """Return full (N, N) fft2 integer frequency grids and O/H masks for verification."""
        k = torch.round(torch.fft.fftfreq(self.n, d=1.0, device=self.device) * self.n).to(
            torch.int64
        )
        KX_full, KY_full = torch.meshgrid(k, k, indexing="ij")
        k_inf_full = torch.maximum(KX_full.abs(), KY_full.abs())
        mask_dc = (KX_full == 0) & (KY_full == 0)
        mask_O = k_inf_full <= self.obs_max_k
        mask_O_nonzero = mask_O & (~mask_dc)
        mask_H = (k_inf_full > self.obs_max_k) & (k_inf_full <= self.hid_max_k)
        return {
            "KX": KX_full,
            "KY": KY_full,
            "k_inf": k_inf_full,
            "mask_dc": mask_dc,
            "mask_O": mask_O,
            "mask_O_nonzero": mask_O_nonzero,
            "mask_H": mask_H,
        }


def spectral_l2_sq(
    u_hat: torch.Tensor,
    grid: FourierGrid,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hermitian-weighted spectral L2 norm squared on rfft2 layout.

    Matches spatial_l2_sq(irfft2_norm(u_hat, grid.n)) by Parseval's theorem.
    When mask is given, keeps the quadrature/Hermitian normalization fixed.
    """
    power = u_hat.real.pow(2) + u_hat.imag.pow(2)
    weights = grid.hermitian_weights.to(device=u_hat.device, dtype=power.dtype)
    if mask is not None:
        weights = weights * mask.to(device=u_hat.device, dtype=power.dtype)
    return (weights * power).sum(dim=(-2, -1))


def project_hidden_pairs(u_hat: torch.Tensor, grid: FourierGrid) -> torch.Tensor:
    """Project rfft2 spectrum onto hidden conjugate-pair vectors P_k u in R^2.

    For each k in H+ (336 representatives), returns
        P_k u = sqrt(2) * (Re(u_hat_k), Im(u_hat_k)),
    so ||P_k u||_2^2 = 2 |u_hat_k|^2 accounts for both k and -k without further Hermitian weights.

    Args:
        u_hat: Complex tensor of shape (..., N, N//2 + 1).
        grid: FourierGrid instance.

    Returns:
        Real tensor of shape (..., 336, 2).
    """
    coeffs = u_hat[..., grid.H_pos_ix.to(u_hat.device), grid.H_pos_iy.to(u_hat.device)]
    scale = math.sqrt(2.0)
    return scale * torch.stack((coeffs.real, coeffs.imag), dim=-1)


def enforce_rfft2_symmetry(u_hat: torch.Tensor) -> torch.Tensor:
    """Enforce exact real-field Hermitian symmetry on an rfft2-layout spectrum.

    Specifically:
    - On k_y = 0 (column 0): f(-k_x, 0) = conj(f(k_x, 0)) for k_x = 1..N/2-1,
      and self-conjugate entries (0, 0) and (N/2, 0) have zero imaginary part.
    - On k_y = N/2 (last column): f(-k_x, N/2) = conj(f(k_x, N/2)) for k_x = 1..N/2-1,
      and self-conjugate entries (0, N/2) and (N/2, N/2) have zero imaginary part.

    This ensures irfft2_norm(u_hat) round-trips losslessly through rfft2_norm and
    does not silently halve variance on the k_y = 0 axis.
    """
    n = u_hat.shape[-2]
    half = n // 2
    out = u_hat.clone()

    pos_idx = torch.arange(1, half, device=u_hat.device)
    neg_idx = n - pos_idx

    # k_y = 0 column
    out[..., neg_idx, 0] = torch.conj(out[..., pos_idx, 0])
    out[..., 0, 0] = torch.complex(out[..., 0, 0].real, torch.zeros_like(out[..., 0, 0].real))
    out[..., half, 0] = torch.complex(
        out[..., half, 0].real, torch.zeros_like(out[..., half, 0].real)
    )

    # k_y = N/2 column
    out[..., neg_idx, half] = torch.conj(out[..., pos_idx, half])
    out[..., 0, half] = torch.complex(
        out[..., 0, half].real, torch.zeros_like(out[..., 0, half].real)
    )
    out[..., half, half] = torch.complex(
        out[..., half, half].real, torch.zeros_like(out[..., half, half].real)
    )

    return out


def sample_circular_gaussian_rfft2(
    power_grid: torch.Tensor,
    pos_mask: torch.Tensor,
    batch_shape: tuple[int, ...],
    grid: FourierGrid,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample real-valued zero-mean circular complex Gaussian fields on rfft2 layout.

    Each mode k in pos_mask has E[|f_hat_k|^2] = S_k (power_grid[k]), with independent
    real and imaginary components of variance S_k / 2. Exact conjugate symmetry
    f(-k_x, 0) = conj(f(k_x, 0)) is explicitly enforced on the k_y = 0 column.

    Args:
        power_grid: Non-negative real tensor of shape (N, N//2 + 1) giving S_k = E|f_k|^2.
        pos_mask: Boolean mask of shape (N, N//2 + 1) selecting positive conjugate representatives
            (strictly excluding DC and Nyquist modes).
        batch_shape: Leading batch dimensions (e.g. (B,) or (B, D)).
        grid: FourierGrid instance.
        generator: Optional torch.Generator for reproducibility.

    Returns:
        Tuple (f_spatial, f_hat) of shapes (*batch_shape, N, N) and (*batch_shape, N, N//2 + 1).
    """
    ix, iy = torch.nonzero(pos_mask, as_tuple=True)
    num_modes = int(ix.numel())
    std = torch.sqrt(power_grid[ix, iy].to(dtype=grid.dtype, device=grid.device) / 2.0)

    shape = (*batch_shape, num_modes)
    re = torch.randn(shape, generator=generator, dtype=grid.dtype, device=grid.device) * std
    im = torch.randn(shape, generator=generator, dtype=grid.dtype, device=grid.device) * std
    coeffs = torch.complex(re, im)

    f_hat = torch.zeros(
        (*batch_shape, grid.n, grid.n // 2 + 1),
        dtype=grid.complex_dtype,
        device=grid.device,
    )
    f_hat[..., ix, iy] = coeffs
    f_hat = enforce_rfft2_symmetry(f_hat)
    f_spatial = irfft2_norm(f_hat, grid.n)
    return f_spatial, f_hat
