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
DEFAULT_PROJ_WIDTH = 128
DEFAULT_LATENT_RMS = 1.0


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
    """Spectral convolution on the symmetric mask ||k||_inf <= modes.

    rfft2 stores k_x in fftfreq order: indices 0..n/2 are k_x = 0..n/2, and the
    negative frequencies follow, with index n/2 equal to the Nyquist bin k_x = -n/2.
    Keeping output bins :modes+1 and -modes: retains k_x = -modes..modes and drops
    Nyquist. The usual FNO slices :modes and -modes: would drop |k_x| = modes and
    keep the Nyquist bin instead, which cuts off the outer hidden modes at K = 15.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes: int,
        n: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        if n % 2 != 0:
            raise ValueError(f"Grid size n must be even, got {n}.")
        if not 1 <= modes <= n // 2 - 1:
            raise ValueError(f"modes must lie in [1, {n // 2 - 1}] so Nyquist stays outside the mask, got {modes}.")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        self.n = n
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f"Unsupported dtype {dtype}.")
        scale = 1.0 / (in_channels * out_channels)
        self.w_pos = nn.Parameter(
            _complex_uniform((in_channels, out_channels, modes + 1, modes + 1), dtype, device, scale)
        )
        self.w_neg = nn.Parameter(
            _complex_uniform((in_channels, out_channels, modes, modes + 1), dtype, device, scale)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_ft = torch.fft.rfft2(x)
        out_ft = x_ft.new_zeros(x.shape[0], self.out_channels, self.n, self.n // 2 + 1)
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
        return torch.fft.irfft2(out_ft, s=(self.n, self.n))


class FNOBlock(nn.Module):
    """One FNO block: spectral convolution plus a parallel pointwise linear map, then GELU."""

    def __init__(self, width: int, modes: int, n: int, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.spec = SpectralConv2d(width, width, modes, n, dtype=dtype, device=device)
        self.pointwise = nn.Conv2d(width, width, kernel_size=1, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.gelu(self.spec(x) + self.pointwise(x))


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
    ) -> None:
        super().__init__()
        if modes < grid.hid_max_k:
            raise ValueError(
                f"Spectral modes K={modes} must retain every hidden mode (hid_max_k={grid.hid_max_k})."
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
        if grid.n != self.n:
            raise ValueError(f"Grid n={grid.n} does not match the FNO n={self.n}.")
        if grid.dtype != self.dtype or grid.device != self.lift.weight.device:
            raise ValueError(
                f"Grid dtype/device ({grid.dtype}, {grid.device}) do not match the FNO "
                f"({self.dtype}, {self.lift.weight.device})."
            )
        if self.modes < grid.hid_max_k:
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
        """Band-limited latent field with E[||z||_L2^2] = latent_rms^2."""
        power = torch.zeros((self.n, self.ny), dtype=grid.dtype, device=grid.device)
        mask = (grid.k_inf <= self.modes) & (~grid.mask_dc)
        power[mask] = self.latent_mode_power.to(dtype=grid.dtype, device=grid.device)
        pos = mask & ((grid.KY > 0) | ((grid.KY == 0) & (grid.KX > 0)))
        field, _ = sample_circular_gaussian_rfft2(power, pos, batch_shape, grid, generator)
        return field

    def forward_field(self, inputs: torch.Tensor) -> torch.Tensor:
        """Map a batch of (f_obs, z) channels to a mean-zero solution. inputs: (batch, 2, n, n)."""
        if inputs.ndim != 4 or inputs.shape[1] != 2:
            raise ValueError(f"Expected inputs of shape (batch, 2, n, n), got {tuple(inputs.shape)}.")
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
        if f_obs.ndim != 3 or f_obs.shape[-2:] != (self.n, self.n):
            raise ValueError(f"Expected f_obs of shape (batch, {self.n}, {self.n}), got {tuple(f_obs.shape)}.")
        if f_obs.dtype != self.dtype or grid.dtype != self.dtype or f_obs.device != grid.device:
            raise ValueError("f_obs and grid must match the FNO dtype and device.")
        batch = f_obs.shape[0]
        latent = self.sample_latent((batch, n_draws), grid, generator)
        forcing = f_obs[:, None, :, :].expand(batch, n_draws, self.n, self.n)
        paired = torch.stack((forcing, latent), dim=2).reshape(batch * n_draws, 2, self.n, self.n)
        return self.forward_field(paired).reshape(batch, n_draws, self.n, self.n)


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
