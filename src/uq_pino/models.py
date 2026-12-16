"""Setting 2 predictors: a learned linear Fourier operator and a latent FNO.

Model A learns one real gain per conjugate pair. Observed modes are a deterministic
multiple of f_obs. Hidden modes are an independent standard circular Gaussian times
a learned gain. Training uses uniform scales within each band.

Model B is a latent Fourier neural operator. An independent band-limited Gaussian
field z is concatenated with f_obs. Four spectral blocks keep every mode in the
infinity-norm ball ||k||_inf <= K, including |k_x| = K, and leave Nyquist bins out
of the learned convolution. Pointwise GELU layers and the decoder are free to write
the remaining output frequencies so the spurious-variance check can see them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from uq_pino.fourier import (
    FourierGrid,
    irfft2_norm,
    rfft2_norm,
    sample_circular_gaussian_rfft2,
)
from uq_pino.losses import compute_T_diagnostics, physics_loss_observed_sample, poisson_residual_hat

DEFAULT_INIT_SCALE = 0.5
DEFAULT_WIDTH = 64
DEFAULT_LAYERS = 4
DEFAULT_MODES = 15
DEFAULT_PART2_MODES = 12
DEFAULT_PROJ_WIDTH = 128
DEFAULT_LATENT_RMS = 1.0
VALID_DROPOUT_MODES = ("none", "dropout2d", "pointwise")
VALID_LATENT_MODES = ("band_limited", "full_grid_smooth")


def parameter_count(model: nn.Module) -> dict[str, int]:
    """Count real and complex parameters. Complex entries count as two real numbers."""
    n_real = 0
    n_complex = 0
    for param in model.parameters():
        if param.is_complex():
            n_complex += int(param.numel())
        else:
            n_real += int(param.numel())
    return {
        "real": n_real,
        "complex": n_complex,
        "real_equivalent": n_real + 2 * n_complex,
    }


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def _complex_uniform(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    scale: float,
) -> torch.Tensor:
    real = torch.rand(shape, dtype=dtype, device=device)
    imag = torch.rand(shape, dtype=dtype, device=device)
    return scale * torch.complex(real, imag)


def differentiable_rfft_symmetry(u_hat: torch.Tensor) -> torch.Tensor:
    """Conjugate-symmetrize ky=0 and the Nyquist column without in-place writes.

    Gradients flow through the positive-kx bins. This matches enforce_rfft2_symmetry
    on values, but that helper assigns into a clone and breaks backward.
    """
    n = u_hat.shape[-2]
    half = n // 2
    pos = torch.arange(1, half, device=u_hat.device)
    neg = n - pos
    anchors = torch.tensor([0, half], device=u_hat.device)

    def symmetrize_column(column: torch.Tensor) -> torch.Tensor:
        conjugated = torch.conj(column.index_select(-1, pos))
        neg_index = neg.view(*([1] * (column.ndim - 1)), -1).expand(*column.shape[:-1], neg.numel())
        updated = column.scatter(-1, neg_index, conjugated)
        anchor_index = anchors.view(*([1] * (column.ndim - 1)), -1).expand(*updated.shape[:-1], 2)
        anchor_values = torch.stack(
            (
                torch.complex(updated[..., 0].real, torch.zeros_like(updated[..., 0].real)),
                torch.complex(updated[..., half].real, torch.zeros_like(updated[..., half].real)),
            ),
            dim=-1,
        )
        return updated.scatter(-1, anchor_index, anchor_values)

    columns = []
    nyquist_ky = u_hat.shape[-1] - 1
    for ky in range(u_hat.shape[-1]):
        column = u_hat[..., ky]
        if ky == 0 or ky == nyquist_ky:
            column = symmetrize_column(column)
        columns.append(column.unsqueeze(-1))
    return torch.cat(columns, dim=-1)


def scatter_to_grid(
    values: torch.Tensor,
    ix: torch.Tensor,
    iy: torch.Tensor,
    n: int,
    ny: int,
) -> torch.Tensor:
    """Scatter positive-representative values onto an (n, ny) rfft2 grid. Gradients flow to values."""
    flat = values.new_zeros(n * ny)
    linear = ix.to(device=values.device) * ny + iy.to(device=values.device)
    return flat.scatter(0, linear, values).view(n, ny)


class LinearFourierOperator(nn.Module):
    """Diagonal Fourier multiplier with tied real gains and explicit hidden noise.

    Each band uses one constant to keep Adam updates in practical units.
    No frequency or target spectrum enters the trainable parameterization.
    """

    A_SCALE = 0.005
    B_SCALE = 0.02

    def __init__(
        self,
        grid: FourierGrid,
        s_hid: float,
        sigma_u: float,
        init_scale: float = DEFAULT_INIT_SCALE,
    ) -> None:
        super().__init__()
        if sigma_u <= 0.0:
            raise ValueError(f"sigma_u must be positive, got {sigma_u}.")
        if init_scale == 0.0:
            raise ValueError("Hidden gains must be initialized away from zero.")

        self.n = grid.n
        self.ny = grid.n // 2 + 1
        self.obs_max_k = grid.obs_max_k
        self.hid_max_k = grid.hid_max_k
        self.sigma_u = float(sigma_u)
        self.s_hid = float(s_hid)
        self.init_scale = float(init_scale)

        o_ix = grid.O_pos_ix
        o_iy = grid.O_pos_iy
        h_ix = grid.H_pos_ix
        h_iy = grid.H_pos_iy

        self.register_buffer("o_ix", o_ix.clone())
        self.register_buffer("o_iy", o_iy.clone())
        self.register_buffer("h_ix", h_ix.clone())
        self.register_buffer("h_iy", h_iy.clone())
        self.alpha = nn.Parameter(torch.full((o_ix.numel(),), init_scale, dtype=grid.dtype, device=grid.device))
        self.beta = nn.Parameter(torch.full((h_ix.numel(),), init_scale, dtype=grid.dtype, device=grid.device))

    @property
    def dtype(self) -> torch.dtype:
        return self.alpha.dtype

    def check_grid(self, grid: FourierGrid) -> None:
        if (grid.n, grid.obs_max_k, grid.hid_max_k) != (self.n, self.obs_max_k, self.hid_max_k):
            raise ValueError("Grid resolution or bands do not match the linear operator.")
        if grid.dtype != self.dtype or grid.device != self.alpha.device:
            raise ValueError(
                f"Grid dtype/device ({grid.dtype}, {grid.device}) do not match the model "
                f"({self.dtype}, {self.alpha.device})."
            )
        if not torch.equal(grid.O_pos_ix, self.o_ix) or not torch.equal(grid.H_pos_ix, self.h_ix):
            raise ValueError("Positive-mode index order does not match the linear operator.")

    @torch.no_grad()
    def set_oracle_gains_for_verification(self, grid: FourierGrid) -> None:
        self.check_grid(grid)
        self.alpha.copy_(1 / grid.xi_sq[self.o_ix, self.o_iy] / self.A_SCALE)
        self.beta.copy_(math.sqrt(self.s_hid) / self.sigma_u / grid.xi_sq[self.h_ix, self.h_iy] / self.B_SCALE)

    def gains(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.alpha * self.A_SCALE, self.beta * self.B_SCALE

    def architecture_dict(self) -> dict[str, Any]:
        return {
            "type": "linear_fourier",
            "a_scale": self.A_SCALE,
            "b_scale": self.B_SCALE,
            "init_scale": self.init_scale,
            "sigma_u": self.sigma_u,
            "n_observed_gains": int(self.alpha.numel()),
            "n_hidden_gains": int(self.beta.numel()),
            "parameters": parameter_count(self),
        }

    def sample(
        self,
        f_obs: torch.Tensor,
        n_draws: int,
        grid: FourierGrid,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw solutions of shape (batch, n_draws, n, n).

        Observed coefficients are shared across draws. Hidden coefficients are
        b_k Z_k with a fresh standard circular Gaussian Z, conjugate-symmetric on k_y = 0.
        """
        if n_draws < 1:
            raise ValueError(f"n_draws must be positive, got {n_draws}.")
        if f_obs.ndim != 3 or f_obs.shape[-2:] != (self.n, self.n):
            raise ValueError(f"Expected f_obs of shape (batch, {self.n}, {self.n}), got {tuple(f_obs.shape)}.")
        if f_obs.dtype != self.dtype or grid.dtype != self.dtype:
            raise ValueError("f_obs, grid, and the linear operator must share a dtype.")
        if f_obs.device != grid.device or grid.device != self.alpha.device:
            raise ValueError("f_obs, grid, and the linear operator must share a device.")

        f_hat = rfft2_norm(f_obs)
        power = torch.zeros((self.n, self.ny), dtype=grid.dtype, device=grid.device)
        power[grid.mask_H_pos] = 1.0
        _, z_hat = sample_circular_gaussian_rfft2(
            power,
            grid.mask_H_pos,
            (f_obs.shape[0], n_draws),
            grid,
            generator,
        )
        a_k, b_k = self.gains()
        a_grid = scatter_to_grid(a_k, self.o_ix, self.o_iy, self.n, self.ny)
        b_grid = scatter_to_grid(b_k, self.h_ix, self.h_iy, self.n, self.ny)
        u_hat = a_grid * f_hat.unsqueeze(1) + b_grid * z_hat
        u_hat = differentiable_rfft_symmetry(u_hat)
        return irfft2_norm(u_hat, self.n)


class SpectralConv2d(nn.Module):
    """Spectral convolution on the symmetric mask ||k||_inf <= modes for dynamic even (H, W).

    rfft2 stores k_x in fftfreq order: indices 0..H/2 are k_x = 0..H/2, and the
    negative frequencies follow, with index H/2 equal to the Nyquist bin k_x = -H/2.
    Keeping output bins :modes+1 and -modes: retains k_x = -modes..modes and drops
    Nyquist. The usual FNO slices :modes and -modes: would drop |k_x| = modes and
    keep the Nyquist bin instead, which cuts off the outer hidden modes at K = 15.

    Because PyTorch's default rfft2/irfft2 (norm="backward") scales forward sums by H*W
    and divides inverse sums by H*W, multiplying retained low-frequency modes <= modes
    is discretization-consistent across arbitrary even resolutions (H, W).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes: int,
        n: int | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if modes < 1:
            raise ValueError(f"modes must be positive, got {modes}.")
        if n is not None:
            if n % 2 != 0:
                raise ValueError(f"Grid size n must be even, got {n}.")
            if not 1 <= modes <= n // 2 - 1:
                raise ValueError(
                    f"modes must lie in [1, {n // 2 - 1}] so Nyquist stays outside the mask, got {modes}."
                )
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f"Unsupported dtype {dtype}.")
        dev = torch.empty(0, device=device).device
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        self.n = n
        scale = 1.0 / (in_channels * out_channels)
        self.w_pos = nn.Parameter(
            _complex_uniform((in_channels, out_channels, modes + 1, modes + 1), dtype, dev, scale)
        )
        self.w_neg = nn.Parameter(
            _complex_uniform((in_channels, out_channels, modes, modes + 1), dtype, dev, scale)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input (B, C, H, W), got shape {tuple(x.shape)}.")
        h, w = int(x.shape[-2]), int(x.shape[-1])
        if h % 2 != 0 or w % 2 != 0:
            raise ValueError(f"Spatial dimensions (H, W) must be even, got ({h}, {w}).")
        if self.modes > h // 2 - 1 or self.modes > w // 2 - 1:
            raise ValueError(
                f"modes={self.modes} exceeds grid Nyquist limit ({h // 2 - 1}, {w // 2 - 1}) "
                f"for spatial shape ({h}, {w})."
            )
        x_ft = torch.fft.rfft2(x)
        out_ft = x_ft.new_zeros(x.shape[0], self.out_channels, h, w // 2 + 1)
        modes = self.modes
        out_ft[:, :, : modes + 1, : modes + 1] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, : modes + 1, : modes + 1],
            self.w_pos,
        )
        out_ft[:, :, -modes:, : modes + 1] = torch.einsum(
            "bixy,ioxy->boxy",
            x_ft[:, :, -modes:, : modes + 1],
            self.w_neg,
        )
        return torch.fft.irfft2(out_ft, s=(h, w))


class FNOBlock(nn.Module):
    """One FNO block: spectral convolution plus a parallel pointwise linear map, then GELU.

    Optionally applies channel-structured ("dropout2d") or pointwise ("pointwise") dropout
    after GELU. Default ("none", p=0.0) matches Part I bit-for-bit.
    """

    def __init__(
        self,
        width: int,
        modes: int,
        n: int | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
        dropout_mode: str = "none",
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        if dropout_mode not in VALID_DROPOUT_MODES:
            raise ValueError(
                f"Unknown dropout_mode {dropout_mode!r}. Expected one of {VALID_DROPOUT_MODES}."
            )
        if not 0.0 <= dropout_p < 1.0:
            raise ValueError(f"dropout_p must lie in [0, 1), got {dropout_p}.")
        dev = torch.empty(0, device=device).device
        self.spec = SpectralConv2d(width, width, modes, n, dtype=dtype, device=dev)
        self.pointwise = nn.Conv2d(width, width, kernel_size=1, dtype=dtype, device=dev)
        self.dropout_mode = dropout_mode
        self.dropout_p = float(dropout_p)
        if dropout_mode == "dropout2d" and self.dropout_p > 0.0:
            self.dropout: nn.Module | None = nn.Dropout2d(p=self.dropout_p)
        elif dropout_mode == "pointwise" and self.dropout_p > 0.0:
            self.dropout = nn.Dropout(p=self.dropout_p)
        else:
            self.dropout = None

    def forward(
        self,
        x: torch.Tensor,
        mc_dropout: bool = False,
        generator: torch.Generator | None = None,
        disable_dropout: bool = False,
    ) -> torch.Tensor:
        out = torch.nn.functional.gelu(self.spec(x) + self.pointwise(x))
        if disable_dropout or self.dropout_mode == "none" or self.dropout_p == 0.0:
            return out
        active = self.training or mc_dropout
        if not active:
            return out
        if generator is not None:
            keep_prob = 1.0 - self.dropout_p
            if self.dropout_mode == "dropout2d":
                mask_shape = (out.shape[0], out.shape[1], 1, 1)
            else:
                mask_shape = tuple(out.shape)
            keep = (
                torch.rand(mask_shape, dtype=out.dtype, device=out.device, generator=generator)
                >= self.dropout_p
            ).to(out.dtype)
            return out * (keep / keep_prob)
        if self.dropout_mode == "dropout2d":
            return torch.nn.functional.dropout2d(out, p=self.dropout_p, training=True)
        return torch.nn.functional.dropout(out, p=self.dropout_p, training=True)


class LatentFNO(nn.Module):
    """Width-64 latent FNO. Output spatial mean is removed. No grid-dependent normalization.

    f_obs is divided by the fixed training-set forcing RMS before the lift so the two
    input channels start at the same magnitude. That constant is not a grid-dependent
    norm: physics and the energy score still see sigma_u-scaled f_obs and u.
    z is a flat-spectrum Gaussian on 0 < ||k||_inf <= K with spatial RMS `latent_rms`.
    Changing latent_rms is the validation-only scale adjustment allowed if a baseline
    misses the recovery gate. It is not divided back out.
    """

    def __init__(
        self,
        grid: FourierGrid,
        width: int = DEFAULT_WIDTH,
        n_layers: int = DEFAULT_LAYERS,
        modes: int = DEFAULT_MODES,
        proj_width: int = DEFAULT_PROJ_WIDTH,
        latent_rms: float = DEFAULT_LATENT_RMS,
        f_channel_rms: float = 1.0,
        enforce_hidden_modes: bool = True,
    ) -> None:
        super().__init__()
        if enforce_hidden_modes and modes < grid.hid_max_k:
            raise ValueError(
                f"Spectral modes K={modes} must retain every hidden mode (hid_max_k={grid.hid_max_k})."
            )
        if not 1 <= modes <= grid.n // 2 - 1:
            raise ValueError(
                f"Spectral modes K={modes} must lie in [1, {grid.n // 2 - 1}] for grid n={grid.n}."
            )
        if latent_rms <= 0.0:
            raise ValueError(f"latent_rms must be positive, got {latent_rms}.")
        if f_channel_rms <= 0.0:
            raise ValueError(f"f_channel_rms must be positive, got {f_channel_rms}.")
        if n_layers < 1:
            raise ValueError(f"n_layers must be positive, got {n_layers}.")

        self.n = grid.n
        self.ny = grid.n // 2 + 1
        self.width = width
        self.n_layers = n_layers
        self.modes = modes
        self.proj_width = proj_width
        self.latent_rms = float(latent_rms)
        self.enforce_hidden_modes = bool(enforce_hidden_modes)

        latent_mask = (grid.k_inf <= modes) & (~grid.mask_dc)
        n_full = float(grid.hermitian_weights[latent_mask].sum().item())
        if n_full <= 0.0:
            raise ValueError("Latent mask is empty.")
        self.n_latent_modes = n_full

        self.lift = nn.Conv2d(2, width, kernel_size=1, dtype=grid.dtype, device=grid.device)
        self.blocks = nn.ModuleList(
            [FNOBlock(width, modes, grid.n, grid.dtype, grid.device) for _ in range(n_layers)]
        )
        self.proj1 = nn.Conv2d(width, proj_width, kernel_size=1, dtype=grid.dtype, device=grid.device)
        self.proj2 = nn.Conv2d(proj_width, 1, kernel_size=1, dtype=grid.dtype, device=grid.device)
        self.register_buffer(
            "f_channel_rms",
            torch.tensor(float(f_channel_rms), dtype=grid.dtype, device=grid.device),
        )
        self.register_buffer(
            "latent_mode_power",
            torch.tensor(latent_rms**2 / n_full, dtype=grid.dtype, device=grid.device),
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.lift.weight.dtype

    def check_grid(self, grid: FourierGrid) -> None:
        if grid.n % 2 != 0 or grid.n < 2 * (self.modes + 1):
            raise ValueError(
                f"Grid n={grid.n} must be even and >= 2*(modes+1)={2 * (self.modes + 1)}."
            )
        if grid.dtype != self.dtype or grid.device != self.lift.weight.device:
            raise ValueError(
                f"Grid dtype/device ({grid.dtype}, {grid.device}) do not match the FNO "
                f"({self.dtype}, {self.lift.weight.device})."
            )
        if self.enforce_hidden_modes and self.modes < grid.hid_max_k:
            raise ValueError("FNO modes no longer cover the grid hidden band.")

    def architecture_dict(self) -> dict[str, Any]:
        return {
            "type": "latent_fno",
            "width": self.width,
            "n_layers": self.n_layers,
            "modes": self.modes,
            "proj_width": self.proj_width,
            "latent_rms": self.latent_rms,
            "f_channel_rms": float(self.f_channel_rms.detach().cpu()),
            "n_latent_modes": self.n_latent_modes,
            "activation": "gelu",
            "normalization": "none",
            "parameters": parameter_count(self),
        }

    def sample_latent(
        self,
        batch_shape: tuple[int, ...],
        grid: FourierGrid,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Band-limited latent field with E[||z||_L2^2] = latent_rms^2 on any grid >= 2*(modes+1)."""
        if grid.n % 2 != 0 or grid.n < 2 * (self.modes + 1):
            raise ValueError(
                f"Grid n={grid.n} must be even and >= 2*(modes+1)={2 * (self.modes + 1)}."
            )
        ny = grid.n // 2 + 1
        power = torch.zeros((grid.n, ny), dtype=grid.dtype, device=grid.device)
        mask = (grid.k_inf <= self.modes) & (~grid.mask_dc)
        power[mask] = self.latent_mode_power.to(dtype=grid.dtype, device=grid.device)
        pos = mask & ((grid.KY > 0) | ((grid.KY == 0) & (grid.KX > 0)))
        field, _ = sample_circular_gaussian_rfft2(power, pos, batch_shape, grid, generator)
        return field

    def forward_field(self, inputs: torch.Tensor) -> torch.Tensor:
        """Map a batch of (f_obs, z) channels to a mean-zero solution. inputs: (batch, 2, H, W)."""
        if inputs.ndim != 4 or inputs.shape[1] != 2:
            raise ValueError(f"Expected inputs of shape (batch, 2, H, W), got {tuple(inputs.shape)}.")
        scaled = torch.stack((inputs[:, 0] / self.f_channel_rms, inputs[:, 1]), dim=1)
        hidden = self.lift(scaled)
        for block in self.blocks:
            hidden = block(hidden)
        field = self.proj2(torch.nn.functional.gelu(self.proj1(hidden)))
        field = field - field.mean(dim=(-2, -1), keepdim=True)
        return field[:, 0]

    def sample(
        self,
        f_obs: torch.Tensor,
        n_draws: int,
        grid: FourierGrid,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if n_draws < 1:
            raise ValueError(f"n_draws must be positive, got {n_draws}.")
        if grid.n % 2 != 0 or grid.n < 2 * (self.modes + 1):
            raise ValueError(
                f"Grid n={grid.n} must be even and >= 2*(modes+1)={2 * (self.modes + 1)}."
            )
        n = grid.n
        if f_obs.ndim != 3 or f_obs.shape[-2:] != (n, n):
            raise ValueError(f"Expected f_obs of shape (batch, {n}, {n}), got {tuple(f_obs.shape)}.")
        if f_obs.dtype != self.dtype or grid.dtype != self.dtype or f_obs.device != grid.device:
            raise ValueError("f_obs and grid must match the FNO dtype and device.")
        batch = f_obs.shape[0]
        latent = self.sample_latent((batch, n_draws), grid, generator)
        forcing = f_obs[:, None, :, :].expand(batch, n_draws, n, n)
        paired = torch.stack((forcing, latent), dim=2).reshape(batch * n_draws, 2, n, n)
        return self.forward_field(paired).reshape(batch, n_draws, n, n)


@dataclass(frozen=True)
class LatentCoefficients:
    """Grid-independent positive-representative Fourier coefficients for coupled latent draws."""

    kx: torch.Tensor
    ky: torch.Tensor
    coeffs: torch.Tensor
    max_k: int
    latent_rms: float
    latent_mode: str


def _complex_dtype_for(dtype: torch.dtype) -> torch.dtype:
    if dtype == torch.float32:
        return torch.complex64
    if dtype == torch.float64:
        return torch.complex128
    raise ValueError(f"Unsupported real dtype {dtype}.")


def _canonical_positive_modes(max_k: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return canonical (kx, ky) positive conjugate representatives for 0 < ||k||_inf <= max_k."""
    if max_k < 1:
        raise ValueError(f"max_k must be positive, got {max_k}.")
    kx_axis = torch.arange(1, max_k + 1, dtype=torch.int64, device=device)
    ky_axis = torch.zeros_like(kx_axis)

    kx_pos_y = torch.arange(-max_k, max_k + 1, dtype=torch.int64, device=device)
    ky_pos_y = torch.arange(1, max_k + 1, dtype=torch.int64, device=device)
    KX_y, KY_y = torch.meshgrid(kx_pos_y, ky_pos_y, indexing="ij")

    kx = torch.cat((kx_axis, KX_y.reshape(-1)), dim=0)
    ky = torch.cat((ky_axis, KY_y.reshape(-1)), dim=0)
    return kx, ky


def sample_latent_coefficients(
    batch_shape: tuple[int, ...],
    max_k: int = DEFAULT_MODES,
    latent_rms: float = DEFAULT_LATENT_RMS,
    latent_mode: str = "band_limited",
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
    finest_n: int | None = None,
) -> LatentCoefficients:
    """Sample resolution-independent Fourier coefficients for a real periodic Gaussian field z.

    Supported latent_mode values:
      - "band_limited": flat spectrum on 0 < ||k||_inf <= max_k scaled so E[||z||_L2^2] = latent_rms^2.
      - "full_grid_smooth": S_z(k) proportional to (1 + |xi_k|^2)^{-2} on all nonzero non-Nyquist
        modes of the finest grid (k_max = finest_n // 2 - 1 when finest_n is given, else max_k),
        normalized so E[||z||_L2^2] = latent_rms^2 on that finest grid.
    """
    if latent_rms <= 0.0:
        raise ValueError(f"latent_rms must be positive, got {latent_rms}.")
    if latent_mode not in VALID_LATENT_MODES:
        raise ValueError(
            f"Unknown latent_mode {latent_mode!r}. Expected one of {VALID_LATENT_MODES}."
        )
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"Unsupported dtype {dtype}.")
    dev = torch.empty(0, device=device).device

    if latent_mode == "full_grid_smooth" and finest_n is not None:
        if finest_n % 2 != 0 or finest_n < 4:
            raise ValueError(f"finest_n must be even and >= 4, got {finest_n}.")
        effective_max_k = finest_n // 2 - 1
    else:
        effective_max_k = int(max_k)

    kx, ky = _canonical_positive_modes(effective_max_k, dev)
    num_pos = int(kx.numel())

    # Every positive representative in 0 < ||k||_inf <= effective_max_k corresponds to a
    # distinct conjugate pair {k, -k} with combined Hermitian weight 2.
    if latent_mode == "band_limited":
        n_full = 2.0 * float(num_pos)
        power = torch.full((num_pos,), float(latent_rms) ** 2 / n_full, dtype=dtype, device=dev)
    else:
        two_pi_sq = (2.0 * math.pi) ** 2
        xi_sq = two_pi_sq * (kx.to(dtype).pow(2) + ky.to(dtype).pow(2))
        unnorm = (1.0 + xi_sq).pow(-2.0)
        total_power = 2.0 * unnorm.sum()
        power = (float(latent_rms) ** 2) * (unnorm / total_power)

    std = torch.sqrt(power / 2.0)
    sample_shape = (*batch_shape, num_pos)
    re = torch.randn(sample_shape, generator=generator, dtype=dtype, device=dev) * std
    im = torch.randn(sample_shape, generator=generator, dtype=dtype, device=dev) * std
    coeffs = torch.complex(re, im)
    return LatentCoefficients(
        kx=kx,
        ky=ky,
        coeffs=coeffs,
        max_k=effective_max_k,
        latent_rms=float(latent_rms),
        latent_mode=latent_mode,
    )


def eval_latent_on_grid(
    coeffs_spec: LatentCoefficients,
    n: int | tuple[int, int],
) -> torch.Tensor:
    """Evaluate grid-independent LatentCoefficients on an even periodic grid (H, W).

    For "band_limited", requires all stored modes to sit strictly below Nyquist on (H, W).
    For "full_grid_smooth", spectrally truncates to modes strictly below Nyquist on (H, W).
    """
    if isinstance(n, int):
        h, w = n, n
    else:
        h, w = int(n[0]), int(n[1])
    if h % 2 != 0 or w % 2 != 0 or h < 4 or w < 4:
        raise ValueError(f"Grid dimensions (H, W) must be even and >= 4, got ({h}, {w}).")

    max_kx = h // 2 - 1
    max_ky = w // 2 - 1
    if coeffs_spec.latent_mode == "band_limited":
        if coeffs_spec.max_k > max_kx or coeffs_spec.max_k > max_ky:
            raise ValueError(
                f"Band-limited latent max_k={coeffs_spec.max_k} exceeds non-Nyquist limit "
                f"({max_kx}, {max_ky}) for grid ({h}, {w})."
            )
        kx = coeffs_spec.kx
        ky = coeffs_spec.ky
        coeffs = coeffs_spec.coeffs
    else:
        keep = (coeffs_spec.kx.abs() <= max_kx) & (coeffs_spec.ky <= max_ky)
        kx = coeffs_spec.kx[keep]
        ky = coeffs_spec.ky[keep]
        coeffs = coeffs_spec.coeffs[..., keep]

    batch_shape = coeffs.shape[:-1]
    z_hat = torch.zeros(
        (*batch_shape, h, w // 2 + 1),
        dtype=coeffs.dtype,
        device=coeffs.device,
    )
    ix = torch.remainder(kx, h)
    iy = ky
    z_hat[..., ix, iy] = coeffs

    # Conjugate symmetry on k_y = 0 for the retained positive k_x modes.
    axis_mask = ky == 0
    if bool(axis_mask.any()):
        kx_axis = kx[axis_mask]
        neg_ix = h - kx_axis
        z_hat[..., neg_ix, 0] = torch.conj(coeffs[..., axis_mask])

    return torch.fft.irfft2(z_hat, s=(h, w), norm="forward")


def sample_coupled_latents(
    batch_shape: tuple[int, ...],
    grid_sizes: Sequence[int | FourierGrid],
    latent_rms: float = DEFAULT_LATENT_RMS,
    latent_mode: str = "band_limited",
    latent_max_k: int = DEFAULT_MODES,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> dict[int, torch.Tensor]:
    """Sample coupled latent fields sharing common Fourier coefficients across grid_sizes."""
    sizes = [g.n if isinstance(g, FourierGrid) else int(g) for g in grid_sizes]
    if not sizes:
        raise ValueError("grid_sizes must be non-empty.")
    finest_n = max(sizes) if latent_mode == "full_grid_smooth" else None
    spec = sample_latent_coefficients(
        batch_shape=batch_shape,
        max_k=latent_max_k,
        latent_rms=latent_rms,
        latent_mode=latent_mode,
        dtype=dtype,
        device=device,
        generator=generator,
        finest_n=finest_n,
    )
    return {size: eval_latent_on_grid(spec, size) for size in sizes}


def sample_coupled_latent(
    batch_shape: tuple[int, ...],
    grids_or_n: int | FourierGrid | Sequence[int | FourierGrid],
    latent_rms: float = DEFAULT_LATENT_RMS,
    latent_mode: str = "band_limited",
    latent_max_k: int = DEFAULT_MODES,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor | dict[int, torch.Tensor]:
    """Sample a single latent tensor (if grids_or_n is an int/FourierGrid) or a coupled dict."""
    if isinstance(grids_or_n, (int, FourierGrid)):
        n = grids_or_n.n if isinstance(grids_or_n, FourierGrid) else int(grids_or_n)
        finest_n = n if latent_mode == "full_grid_smooth" else None
        spec = sample_latent_coefficients(
            batch_shape=batch_shape,
            max_k=latent_max_k,
            latent_rms=latent_rms,
            latent_mode=latent_mode,
            dtype=dtype,
            device=device,
            generator=generator,
            finest_n=finest_n,
        )
        return eval_latent_on_grid(spec, n)
    return sample_coupled_latents(
        batch_shape=batch_shape,
        grid_sizes=grids_or_n,
        latent_rms=latent_rms,
        latent_mode=latent_mode,
        latent_max_k=latent_max_k,
        dtype=dtype,
        device=device,
        generator=generator,
    )


class Part2FNO(nn.Module):
    """Part II 4-layer width-64 FNO with smooth GELU, zero grid-dependent norm, and dynamic (H, W).

    Supports:
      - Arbitrary conditioning channels (1 for Poisson [f], 2 for Darcy [a, f]),
      - Optional resolution-coupled latent noise channel (band-limited or full-grid smooth),
      - Optional channel-structured ("dropout2d") or pointwise ("pointwise") dropout,
      - Fixed per-channel RMS input scaling buffer (training-set constants, not grid-dependent),
      - Exact last-layer feature extraction for Proposition 3 LLLA.
    """

    def __init__(
        self,
        in_channels: int = 1,
        width: int = DEFAULT_WIDTH,
        n_layers: int = DEFAULT_LAYERS,
        modes: int = DEFAULT_PART2_MODES,
        proj_width: int = DEFAULT_PROJ_WIDTH,
        use_latent: bool = True,
        latent_rms: float = DEFAULT_LATENT_RMS,
        latent_mode: str = "band_limited",
        latent_max_k: int = DEFAULT_MODES,
        dropout_mode: str = "none",
        dropout_p: float = 0.0,
        channel_rms: Sequence[float] | torch.Tensor | float | None = None,
        remove_mean: bool = True,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be positive, got {in_channels}.")
        if width < 1 or n_layers < 1 or proj_width < 1:
            raise ValueError("width, n_layers, and proj_width must be positive.")
        if modes < 1:
            raise ValueError(f"modes must be positive, got {modes}.")
        if use_latent and latent_rms <= 0.0:
            raise ValueError(f"latent_rms must be positive when use_latent=True, got {latent_rms}.")
        if latent_mode not in VALID_LATENT_MODES:
            raise ValueError(
                f"Unknown latent_mode {latent_mode!r}. Expected one of {VALID_LATENT_MODES}."
            )
        if latent_max_k < 1:
            raise ValueError(f"latent_max_k must be positive, got {latent_max_k}.")
        if dropout_mode not in VALID_DROPOUT_MODES:
            raise ValueError(
                f"Unknown dropout_mode {dropout_mode!r}. Expected one of {VALID_DROPOUT_MODES}."
            )
        if not 0.0 <= dropout_p < 1.0:
            raise ValueError(f"dropout_p must lie in [0, 1), got {dropout_p}.")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f"Unsupported dtype {dtype}.")

        dev = torch.empty(0, device=device).device
        rms_tensor = self._parse_channel_rms(channel_rms, in_channels, dtype, dev)

        self.in_channels = int(in_channels)
        self.width = int(width)
        self.n_layers = int(n_layers)
        self.modes = int(modes)
        self.proj_width = int(proj_width)
        self.use_latent = bool(use_latent)
        self.latent_rms = float(latent_rms)
        self.latent_mode = latent_mode
        self.latent_max_k = int(latent_max_k)
        self.dropout_mode = dropout_mode
        self.dropout_p = float(dropout_p)
        self.remove_mean = bool(remove_mean)

        total_in = self.in_channels + (1 if self.use_latent else 0)
        self.lift = nn.Conv2d(total_in, self.width, kernel_size=1, dtype=dtype, device=dev)
        self.blocks = nn.ModuleList(
            [
                FNOBlock(
                    self.width,
                    self.modes,
                    n=None,
                    dtype=dtype,
                    device=dev,
                    dropout_mode=self.dropout_mode,
                    dropout_p=self.dropout_p,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.proj1 = nn.Conv2d(self.width, self.proj_width, kernel_size=1, dtype=dtype, device=dev)
        self.proj2 = nn.Conv2d(self.proj_width, 1, kernel_size=1, dtype=dtype, device=dev)
        self.register_buffer("channel_rms", rms_tensor)

    @staticmethod
    def _parse_channel_rms(
        channel_rms: Sequence[float] | torch.Tensor | float | None,
        in_channels: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if channel_rms is None:
            t = torch.ones((in_channels,), dtype=dtype, device=device)
        elif isinstance(channel_rms, (int, float)):
            t = torch.full((in_channels,), float(channel_rms), dtype=dtype, device=device)
        elif isinstance(channel_rms, torch.Tensor):
            t = channel_rms.detach().to(dtype=dtype, device=device).reshape(-1).clone()
        else:
            t = torch.tensor([float(v) for v in channel_rms], dtype=dtype, device=device)
        if t.numel() != in_channels:
            raise ValueError(
                f"channel_rms must have length in_channels={in_channels}, got {t.numel()}."
            )
        if not bool(torch.isfinite(t).all()) or bool((t <= 0.0).any()):
            raise ValueError("All entries of channel_rms must be finite and strictly positive.")
        return t

    @property
    def dtype(self) -> torch.dtype:
        return self.lift.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.lift.weight.device

    def _validate_cond_inputs(self, cond_inputs: torch.Tensor) -> tuple[int, int, int]:
        if cond_inputs.ndim != 4 or cond_inputs.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected cond_inputs of shape (B, {self.in_channels}, H, W), "
                f"got {tuple(cond_inputs.shape)}."
            )
        if cond_inputs.dtype != self.dtype or cond_inputs.device != self.device:
            raise ValueError(
                f"cond_inputs dtype/device ({cond_inputs.dtype}, {cond_inputs.device}) must match "
                f"model ({self.dtype}, {self.device})."
            )
        b, _, h, w = cond_inputs.shape
        if h % 2 != 0 or w % 2 != 0:
            raise ValueError(f"Spatial dimensions (H, W) must be even, got ({h}, {w}).")
        if self.modes > h // 2 - 1 or self.modes > w // 2 - 1:
            raise ValueError(
                f"Spatial shape ({h}, {w}) is too small for modes={self.modes} "
                f"(requires H, W >= {2 * (self.modes + 1)})."
            )
        return int(b), int(h), int(w)

    def _scale_cond_inputs(self, cond_inputs: torch.Tensor) -> torch.Tensor:
        return cond_inputs / self.channel_rms.view(1, self.in_channels, 1, 1)

    def _backbone_features(
        self,
        full_inputs: torch.Tensor,
        mc_dropout: bool = False,
        generator: torch.Generator | None = None,
        disable_dropout: bool = False,
    ) -> torch.Tensor:
        hidden = self.lift(full_inputs)
        for block in self.blocks:
            hidden = block(
                hidden,
                mc_dropout=mc_dropout,
                generator=generator,
                disable_dropout=disable_dropout,
            )
        return torch.nn.functional.gelu(self.proj1(hidden))

    def _readout(self, features: torch.Tensor) -> torch.Tensor:
        field = self.proj2(features)
        if self.remove_mean:
            field = field - field.mean(dim=(-2, -1), keepdim=True)
        return field[:, 0]

    def extract_features(
        self,
        cond_inputs: torch.Tensor,
        center_spatial_mean: bool = False,
    ) -> torch.Tensor:
        """Extract frozen post-proj1 + GELU feature maps phi of shape (B, proj_width, H, W).

        Always sets the latent channel to zero (if use_latent=True) and disables dropout
        regardless of model.training. When remove_mean=True and center_spatial_mean=True,
        each feature channel has its spatial mean subtracted so
            einsum('bchw,oc->bohw', phi_centered, self.proj2.weight[:, :, 0, 0])[:, 0]
        matches forward_deterministic(cond_inputs) identically (proj2.bias cancels under
        spatial-mean removal).
        """
        b, h, w = self._validate_cond_inputs(cond_inputs)
        scaled = self._scale_cond_inputs(cond_inputs)
        if self.use_latent:
            zeros = torch.zeros((b, 1, h, w), dtype=self.dtype, device=self.device)
            full_inputs = torch.cat((scaled, zeros), dim=1)
        else:
            full_inputs = scaled
        features = self._backbone_features(full_inputs, mc_dropout=False, disable_dropout=True)
        if center_spatial_mean:
            features = features - features.mean(dim=(-2, -1), keepdim=True)
        return features

    def forward_deterministic(self, cond_inputs: torch.Tensor) -> torch.Tensor:
        """Deterministic forward map (B, in_channels, H, W) -> (B, H, W).

        Uses a zero latent channel if use_latent=True; dropout is controlled by self.training
        (off in eval mode).
        """
        b, h, w = self._validate_cond_inputs(cond_inputs)
        scaled = self._scale_cond_inputs(cond_inputs)
        if self.use_latent:
            zeros = torch.zeros((b, 1, h, w), dtype=self.dtype, device=self.device)
            full_inputs = torch.cat((scaled, zeros), dim=1)
        else:
            full_inputs = scaled
        features = self._backbone_features(full_inputs, mc_dropout=False, disable_dropout=False)
        return self._readout(features)

    def forward(self, cond_inputs: torch.Tensor) -> torch.Tensor:
        return self.forward_deterministic(cond_inputs)

    def sample(
        self,
        cond_inputs: torch.Tensor,
        n_draws: int,
        generator: torch.Generator | None = None,
        latent: torch.Tensor | None = None,
        mc_dropout: bool = False,
    ) -> torch.Tensor:
        """Draw n_draws predictions of shape (B, n_draws, H, W) on any even grid >= 2*(modes+1).

        Args:
            cond_inputs: Conditioning inputs of shape (B, in_channels, H, W).
            n_draws: Number of draws M >= 1.
            generator: Optional torch.Generator for latent sampling and/or coupled MC dropout.
            latent: Optional pre-sampled latent tensor of shape (B, n_draws, H, W) when
                use_latent=True (enables resolution-coupled evaluation across grids).
            mc_dropout: If True, activates dropout in FNO blocks without mutating self.training.
        """
        if n_draws < 1:
            raise ValueError(f"n_draws must be positive, got {n_draws}.")
        b, h, w = self._validate_cond_inputs(cond_inputs)
        scaled = self._scale_cond_inputs(cond_inputs)
        expanded_cond = (
            scaled.unsqueeze(1)
            .expand(b, n_draws, self.in_channels, h, w)
            .reshape(b * n_draws, self.in_channels, h, w)
        )

        if self.use_latent:
            if latent is not None:
                if latent.shape != (b, n_draws, h, w):
                    raise ValueError(
                        f"Expected latent of shape ({b}, {n_draws}, {h}, {w}), got {tuple(latent.shape)}."
                    )
                if latent.dtype != self.dtype or latent.device != self.device:
                    raise ValueError(
                        f"latent dtype/device ({latent.dtype}, {latent.device}) must match "
                        f"model ({self.dtype}, {self.device})."
                    )
                z = latent
            else:
                finest_n = max(h, w) if self.latent_mode == "full_grid_smooth" else None
                spec = sample_latent_coefficients(
                    batch_shape=(b, n_draws),
                    max_k=self.latent_max_k,
                    latent_rms=self.latent_rms,
                    latent_mode=self.latent_mode,
                    dtype=self.dtype,
                    device=self.device,
                    generator=generator,
                    finest_n=finest_n,
                )
                z = eval_latent_on_grid(spec, (h, w))
            full_inputs = torch.cat((expanded_cond, z.reshape(b * n_draws, 1, h, w)), dim=1)
        else:
            if latent is not None:
                raise ValueError("Cannot provide pre-sampled latent when use_latent=False.")
            full_inputs = expanded_cond

        dropout_gen = generator if (mc_dropout and not self.use_latent) else None
        features = self._backbone_features(
            full_inputs,
            mc_dropout=mc_dropout,
            generator=dropout_gen,
            disable_dropout=False,
        )
        return self._readout(features).reshape(b, n_draws, h, w)

    def architecture_dict(self) -> dict[str, Any]:
        return {
            "type": "part2_fno",
            "in_channels": self.in_channels,
            "width": self.width,
            "n_layers": self.n_layers,
            "modes": self.modes,
            "proj_width": self.proj_width,
            "use_latent": self.use_latent,
            "latent_rms": self.latent_rms,
            "latent_mode": self.latent_mode,
            "latent_max_k": self.latent_max_k,
            "dropout_mode": self.dropout_mode,
            "dropout_p": self.dropout_p,
            "channel_rms": [float(v) for v in self.channel_rms.detach().cpu().tolist()],
            "remove_mean": self.remove_mean,
            "activation": "gelu",
            "normalization": "none",
            "parameters": parameter_count(self),
        }


class DeepEnsembleFNO(nn.Module):
    """Deep Ensemble of independent deterministic Part2FNO models (default 5 members)."""

    def __init__(
        self,
        n_members: int = 5,
        *,
        in_channels: int = 1,
        width: int = DEFAULT_WIDTH,
        n_layers: int = DEFAULT_LAYERS,
        modes: int = DEFAULT_PART2_MODES,
        proj_width: int = DEFAULT_PROJ_WIDTH,
        dropout_mode: str = "none",
        dropout_p: float = 0.0,
        channel_rms: Sequence[float] | torch.Tensor | float | None = None,
        remove_mean: bool = True,
        member_seeds: Sequence[int] | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if n_members < 1:
            raise ValueError(f"n_members must be positive, got {n_members}.")
        if member_seeds is not None and len(member_seeds) != n_members:
            raise ValueError(
                f"member_seeds length ({len(member_seeds)}) must equal n_members ({n_members})."
            )
        dev = torch.empty(0, device=device).device
        fork_devices = [dev] if dev.type == "cuda" else []

        members: list[Part2FNO] = []
        for idx in range(n_members):
            if member_seeds is not None:
                with torch.random.fork_rng(devices=fork_devices):
                    torch.manual_seed(int(member_seeds[idx]))
                    member = Part2FNO(
                        in_channels=in_channels,
                        width=width,
                        n_layers=n_layers,
                        modes=modes,
                        proj_width=proj_width,
                        use_latent=False,
                        dropout_mode=dropout_mode,
                        dropout_p=dropout_p,
                        channel_rms=channel_rms,
                        remove_mean=remove_mean,
                        dtype=dtype,
                        device=dev,
                    )
            else:
                member = Part2FNO(
                    in_channels=in_channels,
                    width=width,
                    n_layers=n_layers,
                    modes=modes,
                    proj_width=proj_width,
                    use_latent=False,
                    dropout_mode=dropout_mode,
                    dropout_p=dropout_p,
                    channel_rms=channel_rms,
                    remove_mean=remove_mean,
                    dtype=dtype,
                    device=dev,
                )
            members.append(member)

        self.n_members = int(n_members)
        self.members = nn.ModuleList(members)

    @classmethod
    def from_members(cls, members: Sequence[Part2FNO]) -> DeepEnsembleFNO:
        """Wrap an existing sequence of deterministic Part2FNO instances."""
        if not members:
            raise ValueError("members must be non-empty.")
        first = members[0]
        for idx, member in enumerate(members):
            if not isinstance(member, Part2FNO):
                raise TypeError(f"Member {idx} is not a Part2FNO instance.")
            if member.use_latent:
                raise ValueError(f"DeepEnsembleFNO member {idx} must have use_latent=False.")
            if member.in_channels != first.in_channels:
                raise ValueError("All ensemble members must share in_channels.")
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.n_members = len(members)
        obj.members = nn.ModuleList(list(members))
        return obj

    def sample_members(self, cond_inputs: torch.Tensor) -> torch.Tensor:
        """Evaluate all ensemble members: (B, in_channels, H, W) -> (B, n_members, H, W)."""
        return torch.stack([member.forward_deterministic(cond_inputs) for member in self.members], dim=1)

    def forward(self, cond_inputs: torch.Tensor) -> torch.Tensor:
        return self.sample_members(cond_inputs)

    def member_state_dicts(self) -> list[dict[str, torch.Tensor]]:
        """Return a list of state dicts, one per ensemble member."""
        return [member.state_dict() for member in self.members]

    def load_member_state_dicts(
        self,
        state_dicts: Sequence[dict[str, torch.Tensor]],
        strict: bool = True,
    ) -> None:
        """Load per-member state dicts cleanly."""
        if len(state_dicts) != self.n_members:
            raise ValueError(
                f"Expected {self.n_members} member state dicts, got {len(state_dicts)}."
            )
        for member, sd in zip(self.members, state_dicts, strict=True):
            member.load_state_dict(sd, strict=strict)

    def architecture_dict(self) -> dict[str, Any]:
        return {
            "type": "deep_ensemble_fno",
            "n_members": self.n_members,
            "member_architecture": self.members[0].architecture_dict(),
            "parameters": parameter_count(self),
        }


def _rel_stats(error: torch.Tensor) -> dict[str, float]:
    flat = error.detach().double().cpu().reshape(-1)
    return {
        "median": float(flat.median()),
        "mean": float(flat.mean()),
        "max": float(flat.max()),
    }


@torch.no_grad()
def compare_linear_gains(
    model: LinearFourierOperator,
    grid: FourierGrid,
    s_hid: float,
    sigma_u: float,
    n_draws: int = 1024,
    n_inputs: int = 4,
    seed: int = 0,
) -> dict[str, Any]:
    """Compare learned gains with the analytic targets and with the variance the sampler actually draws.

    Exact learned variance is b_k^2. The Monte Carlo estimate is the unbiased modal variance of
    independent forward draws with f_obs = 0, so only hidden noise is present.
    """
    model.check_grid(grid)
    a_star = 1.0 / grid.xi_sq[grid.O_pos_ix, grid.O_pos_iy]
    b_star = math.sqrt(float(s_hid) / float(sigma_u) ** 2) / grid.xi_sq[grid.H_pos_ix, grid.H_pos_iy]
    a_k, b_k = model.gains()
    a_err = (a_k.detach() - a_star).abs() / a_star.abs()
    b_err = (b_k.detach() - b_star).abs() / b_star.abs()

    generator = make_generator(grid.device, seed)
    zeros = torch.zeros((n_inputs, grid.n, grid.n), dtype=grid.dtype, device=grid.device)
    draws = model.sample(zeros, n_draws, grid, generator)
    diag = compute_T_diagnostics(draws, grid)
    v_hat = diag.v_hat_k.mean(dim=0)
    v_hidden = v_hat[grid.H_pos_ix, grid.H_pos_iy]
    b2 = b_k.detach().abs().pow(2)
    var_rel = (v_hidden - b2).abs() / b2.clamp_min(1e-30)
    # ky>0 representatives already carry Hermitian weight 2. ky=0 stores both conjugates,
    # each with weight 1, and symmetry copies b_k onto the negative partner.
    pair_weight = grid.hermitian_weights[grid.H_pos_ix, grid.H_pos_iy]
    on_zero_axis = grid.KY[grid.H_pos_ix, grid.H_pos_iy] == 0
    pair_weight = torch.where(on_zero_axis, pair_weight * 2, pair_weight)
    xi4_pos = grid.xi_4[grid.H_pos_ix, grid.H_pos_iy]
    t_exact = float((pair_weight * xi4_pos * b2).sum().item())
    # diag.T_H already sums both conjugates. Average over the zero-forcing inputs.
    t_mc = float(diag.T_H.mean().item())
    outside = ~(grid.mask_O | grid.mask_H)
    outside_max = float(rfft2_norm(draws)[..., outside].abs().max().item())
    observed_var_max = float(v_hat[grid.mask_O_nonzero].max().item())

    return {
        "a_rel": _rel_stats(a_err),
        "b_rel": _rel_stats(b_err),
        "mc_var_rel": _rel_stats(var_rel),
        "mc_T_over_b2": t_mc / t_exact if t_exact > 0.0 else math.nan,
        "outside_mode_max_abs": outside_max,
        "observed_var_max": observed_var_max,
        "alpha_mean": float(model.alpha.detach().mean().item()),
        "beta_mean": float(model.beta.detach().mean().item()),
    }


@torch.no_grad()
def verify_linear_oracle_gains(
    grid: FourierGrid,
    s_hid: float,
    sigma_u: float,
    f_obs: torch.Tensor,
    m_star: torch.Tensor,
    n_draws: int = 2048,
    seed: int = 0,
) -> dict[str, Any]:
    """Put the linear operator on the analytic gains and check the conditional law.

    f_obs and m_star are already scaled by sigma_u. At the oracle multipliers the observed
    coefficients match m_star exactly, hidden variance matches V_k^*, and modes outside
    O union H stay at zero.
    """
    if f_obs.shape[0] != m_star.shape[0]:
        raise ValueError("f_obs and m_star batches do not match.")
    model = LinearFourierOperator(grid, s_hid, sigma_u, init_scale=DEFAULT_INIT_SCALE)
    if float(model.beta.detach().abs().min().item()) <= 0.0:
        raise AssertionError("Hidden gains were initialized at zero.")
    model.set_oracle_gains_for_verification(grid)
    model.check_grid(grid)

    report = compare_linear_gains(
        model,
        grid,
        s_hid,
        sigma_u,
        n_draws=n_draws,
        n_inputs=4,
        seed=seed,
    )
    if report["a_rel"]["max"] > 1e-8:
        raise AssertionError(f"Oracle observed gain missed 1/|xi|^2 by {report['a_rel']['max']}.")
    if report["b_rel"]["max"] > 1e-8:
        raise AssertionError(f"Oracle hidden gain missed sqrt(S)/|xi|^2 by {report['b_rel']['max']}.")
    if report["mc_var_rel"]["median"] > 0.08:
        raise AssertionError(
            f"Monte Carlo hidden variance does not match b_k^2 (median rel {report['mc_var_rel']['median']})."
        )
    if abs(report["mc_T_over_b2"] - 1.0) > 0.05:
        raise AssertionError(f"Monte Carlo T_H / sum |xi|^4 b_k^2 = {report['mc_T_over_b2']}.")
    if report["outside_mode_max_abs"] > 1e-8:
        raise AssertionError(f"Linear oracle leaked outside O union H ({report['outside_mode_max_abs']}).")
    if report["observed_var_max"] > 1e-10:
        raise AssertionError(f"Observed modes have variance under the linear oracle ({report['observed_var_max']}).")

    generator = make_generator(grid.device, seed + 1)
    draws = model.sample(f_obs, n_draws=2, grid=grid, generator=generator)
    pred_hat = rfft2_norm(draws[:, 0])
    mean_hat = rfft2_norm(m_star)
    obs_err = float((pred_hat - mean_hat)[..., grid.mask_O].abs().max().item())
    if obs_err > 1e-8:
        raise AssertionError(f"Oracle observed coefficients differ from m_star by {obs_err}.")
    residual = poisson_residual_hat(draws, f_obs, grid)
    obs_phys = float(physics_loss_observed_sample(residual, grid).max().item())
    if obs_phys > 1e-8:
        raise AssertionError(f"Oracle observed residual is {obs_phys}.")

    report["observed_coefficient_max_abs"] = obs_err
    report["observed_residual_max"] = obs_phys
    report["n_draws"] = n_draws
    report["passed"] = True
    return report
