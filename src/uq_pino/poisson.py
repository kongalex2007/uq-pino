r"""Setting 2: Hidden-forcing periodic Poisson solver, forcing spectrum, and oracle generator.

Solves -Delta u = f_obs + f_hidden on the periodic unit square [0, 1)^2 with zero spatial mean:
- Observed forcing f_obs on O = {k : ||k||_inf <= 8} (DC = 0), default unit power S_O = 1.
- Hidden forcing f_hidden on H = {k : 9 <= ||k||_inf <= 15}, constant power S_H chosen so
  expected hidden solution L2 energy is 20% of total solution L2 energy:
      S_H = 0.25 * sum_{k in O\{0}} |xi_k|^{-4} / sum_{k in H} |xi_k|^{-4}.
- Exact conditional mean m_* = L^{-1} f_obs, hidden variance V_k^* = S_k / |xi_k|^4.
- RMS scaling: divide u and f by training-set RMS sigma_u; divide variance targets by sigma_u^2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from uq_pino.fourier import (
    FourierGrid,
    irfft2_norm,
    rfft2_norm,
    sample_circular_gaussian_rfft2,
)


@dataclass(frozen=True)
class PilotConstants:
    """Physics weight pilot constants in RMS-scaled and original units (Section 2)."""

    sigma_u: float
    T_star_unscaled: float
    T_star_scaled: float
    xi_ref: float
    lambda_scaled: float
    lambda_orig: float
    lambda_tilde: float
    kappa_by_arm: dict[str, float]


class PoissonSetting2:
    """Exact spectral Poisson problem and oracle generator for Setting 2."""

    def __init__(
        self,
        n: int = 32,
        obs_max_k: int = 8,
        hid_max_k: int = 15,
        s_obs: float = 1.0,
        hidden_energy_fraction: float = 0.20,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str = "cpu",
    ) -> None:
        if not (0.0 < hidden_energy_fraction < 1.0):
            raise ValueError(
                f"hidden_energy_fraction must lie in (0, 1), got {hidden_energy_fraction}."
            )

        self.grid = FourierGrid.create(
            n=n,
            obs_max_k=obs_max_k,
            hid_max_k=hid_max_k,
            dtype=dtype,
            device=device,
        )
        self.s_obs = float(s_obs)
        self.hidden_energy_fraction = float(hidden_energy_fraction)

        w = self.grid.hermitian_weights
        inv_xi_4 = self.grid.inv_xi_sq.pow(2)

        obs_inv_xi4_sum = float((w * inv_xi_4)[self.grid.mask_O_nonzero].sum().item())
        hid_inv_xi4_sum = float((w * inv_xi_4)[self.grid.mask_H].sum().item())

        # E_H / (E_O + E_H) = rho  <=>  E_H / E_O = rho / (1 - rho)
        ratio = self.hidden_energy_fraction / (1.0 - self.hidden_energy_fraction)
        self.s_hid = self.s_obs * ratio * (obs_inv_xi4_sum / hid_inv_xi4_sum)

        # Modal forcing power grids S_k = E|f_k|^2 on rfft2 layout
        self.S_obs_grid = torch.zeros_like(self.grid.xi_sq)
        self.S_obs_grid[self.grid.mask_O_nonzero] = self.s_obs

        self.S_hid_grid = torch.zeros_like(self.grid.xi_sq)
        self.S_hid_grid[self.grid.mask_H] = self.s_hid

        self.S_total_grid = self.S_obs_grid + self.S_hid_grid

        # Exact solution power per mode E|u_k|^2 = S_k / |xi_k|^4
        self.V_obs_grid = self.S_obs_grid * inv_xi_4
        self.V_hid_grid = self.S_hid_grid * inv_xi_4  # V_k^* on H, 0 outside H
        self.V_total_grid = self.V_obs_grid + self.V_hid_grid

        # Exact analytical energy & physics-weighted variance summaries (unscaled)
        self.E_obs_exact = float((w * self.V_obs_grid).sum().item())
        self.E_hid_exact = float((w * self.V_hid_grid).sum().item())
        self.E_total_exact = self.E_obs_exact + self.E_hid_exact
        self.hidden_energy_fraction_exact = self.E_hid_exact / self.E_total_exact
        self.theoretical_sigma_u = math.sqrt(self.E_total_exact)

        # T(Q_*) = sum_{k in H} |xi_k|^4 V_k^* = sum_{k in H} S_k (over all 672 full-grid modes)
        self.T_star_unscaled = float((w * self.S_hid_grid).sum().item())

        # Solution-energy-weighted RMS frequency xi_ref
        xi_sq_energy = float((w * self.grid.xi_sq * self.V_total_grid).sum().item())
        self.xi_ref = math.sqrt(xi_sq_energy / self.E_total_exact)

    def apply_laplacian_hat(self, u_hat: torch.Tensor) -> torch.Tensor:
        """Apply L = -Delta in normalized rfft2 space (sets DC to zero)."""
        xi_sq = self.grid.xi_sq.to(device=u_hat.device, dtype=u_hat.real.dtype)
        return xi_sq * u_hat

    def apply_laplacian(self, u: torch.Tensor) -> torch.Tensor:
        """Apply L = -Delta in physical space via spectral differentiation."""
        return irfft2_norm(self.apply_laplacian_hat(rfft2_norm(u)), self.grid.n)

    def solve_hat(self, f_hat: torch.Tensor) -> torch.Tensor:
        """Solve (-Delta) u = f in normalized rfft2 space with zero spatial mean."""
        inv_xi_sq = self.grid.inv_xi_sq.to(device=f_hat.device, dtype=f_hat.real.dtype)
        return inv_xi_sq * f_hat

    def solve(self, f: torch.Tensor) -> torch.Tensor:
        """Solve (-Delta) u = f in physical space with zero spatial mean."""
        return irfft2_norm(self.solve_hat(rfft2_norm(f)), self.grid.n)

    def sample_observed_forcing(
        self,
        batch_shape: tuple[int, ...],
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Sample observed forcing f_obs supported on O \ {0}."""
        return sample_circular_gaussian_rfft2(
            self.S_obs_grid, self.grid.mask_O_pos, batch_shape, self.grid, generator
        )

    def sample_hidden_forcing(
        self,
        batch_shape: tuple[int, ...],
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample hidden forcing f_hidden supported on H."""
        return sample_circular_gaussian_rfft2(
            self.S_hid_grid, self.grid.mask_H_pos, batch_shape, self.grid, generator
        )

    def sample_oracle_completions(
        self,
        f_obs: torch.Tensor,
        n_draws: int,
        generator: torch.Generator | None = None,
        sigma_u: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Generate n_draws independent oracle completions for each observed input f_obs.

        Args:
            f_obs: Observed forcing in UNSCALED units, shape (*batch_shape, N, N).
            n_draws: Number of independent hidden completions per observed input.
            generator: Optional torch.Generator.
            sigma_u: Solution RMS scale. Both forcing and solution outputs are divided by sigma_u.

        Returns:
            Dictionary with keys:
                f_obs: (*batch_shape, N, N) scaled observed forcing
                m_star: (*batch_shape, N, N) exact conditional mean L^{-1} f_obs (scaled)
                f_hid: (*batch_shape, n_draws, N, N) scaled hidden forcing draws
                u_hid: (*batch_shape, n_draws, N, N) scaled hidden solution draws
                u: (*batch_shape, n_draws, N, N) scaled oracle solution draws m_star + u_hid
        """
        batch_shape = tuple(f_obs.shape[:-2])
        m_star = self.solve(f_obs)
        f_hid, f_hid_hat = self.sample_hidden_forcing((*batch_shape, n_draws), generator=generator)
        u_hid = irfft2_norm(self.solve_hat(f_hid_hat), self.grid.n)
        u = m_star.unsqueeze(-3) + u_hid

        inv_scale = 1.0 / float(sigma_u)
        return {
            "f_obs": f_obs * inv_scale,
            "m_star": m_star * inv_scale,
            "f_hid": f_hid * inv_scale,
            "u_hid": u_hid * inv_scale,
            "u": u * inv_scale,
        }

    def sample_training_pairs(
        self,
        n_samples: int = 1000,
        seed: int = 0,
    ) -> dict[str, torch.Tensor | float]:
        """Sample independent (f_obs, u) training pairs and compute the training-set RMS sigma_u."""
        gen = torch.Generator(device=self.grid.device).manual_seed(seed)
        f_obs, f_obs_hat = self.sample_observed_forcing((n_samples,), generator=gen)
        f_hid, f_hid_hat = self.sample_hidden_forcing((n_samples,), generator=gen)
        m_star = irfft2_norm(self.solve_hat(f_obs_hat), self.grid.n)
        u_hid = irfft2_norm(self.solve_hat(f_hid_hat), self.grid.n)
        u = m_star + u_hid
        sigma_u = float(u.pow(2).mean().sqrt().item())
        return {
            "f_obs": f_obs / sigma_u,
            "u": u / sigma_u,
            "m_star": m_star / sigma_u,
            "f_hid": f_hid / sigma_u,
            "u_hid": u_hid / sigma_u,
            "sigma_u": sigma_u,
        }

    def pilot_constants(
        self,
        sigma_u: float | None = None,
        target_kappa_sample: float = 0.3,
    ) -> PilotConstants:
        """Compute Section 2 physics weight pilot constants in RMS-scaled and original units."""
        su = self.theoretical_sigma_u if sigma_u is None else float(sigma_u)
        T_star_scaled = self.T_star_unscaled / (su ** 2)
        lambda_scaled = float(target_kappa_sample) / T_star_scaled
        lambda_orig = lambda_scaled / su
        lambda_tilde = lambda_orig * su * (self.xi_ref ** 4)
        kappa_by_arm = {
            "full_sample": lambda_scaled * 1.0 * T_star_scaled,
            "mean_4": lambda_scaled * (1.0 / 4.0) * T_star_scaled,
            "mean_16": lambda_scaled * (1.0 / 16.0) * T_star_scaled,
            "unbiased_mean": 0.0,
        }
        return PilotConstants(
            sigma_u=su,
            T_star_unscaled=self.T_star_unscaled,
            T_star_scaled=T_star_scaled,
            xi_ref=self.xi_ref,
            lambda_scaled=lambda_scaled,
            lambda_orig=lambda_orig,
            lambda_tilde=lambda_tilde,
            kappa_by_arm=kappa_by_arm,
        )
