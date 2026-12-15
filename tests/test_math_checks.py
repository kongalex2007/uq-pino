"""Pytest suite for Section 5.1 mathematical checks of PINO-Class-Project v3."""

from __future__ import annotations

import math

import pytest
import torch

from uq_pino.fourier import (
    FourierGrid,
    fft2_norm,
    irfft2_norm,
    project_hidden_pairs,
    rfft2_norm,
    spatial_l2_sq,
    spectral_l2_sq,
)
from uq_pino.losses import (
    combined_energy_score,
    combined_energy_score_from_distance,
    compute_T_diagnostics,
    physics_loss_finite_mean,
    physics_loss_full_sample,
    physics_loss_observed_sample,
    physics_loss_unbiased_mean,
    physics_loss_unbiased_mean_ustat,
    poisson_residual_hat,
)
from uq_pino.poisson import PoissonSetting2
from uq_pino.scalar_check import reproduce_scalar_table


@pytest.fixture(scope="module")
def setting() -> PoissonSetting2:
    return PoissonSetting2(n=32, obs_max_k=8, hid_max_k=15, dtype=torch.float64, device="cpu")


def test_scalar_table_reproduction() -> None:
    rows = reproduce_scalar_table()
    expected = [
        (0.0, 1.000, 1.00),
        (1.0 / 16.0, 0.540, 1.85),
        (1.0 / 4.0, 0.212, 4.71),
        (1.0, 0.041, 24.31),
    ]
    assert len(rows) == 4
    for row, (exp_c, exp_var, exp_ratio) in zip(rows, expected, strict=True):
        assert math.isclose(row.c, exp_c, abs_tol=1e-15)
        assert row.grad_abs_error < 1e-13
        assert round(row.optimal_variance, 3) == exp_var
        assert round(row.error_to_spread_ratio, 2) == exp_ratio


def test_336_representatives_and_pair_norm_identity(setting: PoissonSetting2) -> None:
    grid = setting.grid
    full = grid.full_fft2_masks()
    assert grid.num_H_pos == 336
    assert grid.num_O_pos == 144
    assert int(full["mask_H"].sum().item()) == 672
    assert int(grid.hermitian_weights[grid.mask_H].sum().item()) == 672

    gen = torch.Generator().manual_seed(101)
    u = torch.randn((8, 32, 32), generator=gen, dtype=torch.float64)
    u_hat = rfft2_norm(u)
    u_hat_full = fft2_norm(u)

    P_u = project_hidden_pairs(u_hat, grid)
    assert P_u.shape == (8, 336, 2)
    lhs = P_u.pow(2).sum(dim=(-2, -1))
    rhs_rfft = spectral_l2_sq(u_hat, grid, mask=grid.mask_H)
    rhs_full = (u_hat_full.real.pow(2) + u_hat_full.imag.pow(2))[..., full["mask_H"]].sum(dim=-1)

    assert torch.allclose(lhs, rhs_rfft, atol=1e-14, rtol=1e-14)
    assert torch.allclose(lhs, rhs_full, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("D", [4, 16, 64])
def test_energy_score_distance_vs_separate(setting: PoissonSetting2, D: int) -> None:
    grid = setting.grid
    gen = torch.Generator().manual_seed(200 + D)
    f_obs, _ = setting.sample_observed_forcing((4,), generator=gen)
    draws = setting.sample_oracle_completions(
        f_obs, n_draws=D + 1, generator=gen, sigma_u=setting.theoretical_sigma_u
    )
    U = draws["u"][:, :D]
    y = draws["u"][:, D]

    s_dist = combined_energy_score_from_distance(U, y, grid)
    breakdown = combined_energy_score(U, y, grid)

    assert torch.allclose(s_dist, breakdown.total, atol=1e-12, rtol=1e-12)
    assert torch.allclose(breakdown.total, breakdown.field + breakdown.pair_sum, atol=1e-14)
    assert breakdown.per_pair.shape == (4, 336)


def test_energy_score_float32_gradients() -> None:
    grid32 = FourierGrid.create(n=32, dtype=torch.float32)
    gen = torch.Generator().manual_seed(303)
    U = torch.randn((2, 16, 32, 32), generator=gen, dtype=torch.float32, requires_grad=True)
    y = torch.randn((2, 32, 32), generator=gen, dtype=torch.float32)
    loss = combined_energy_score(U, y, grid32).total.mean()
    loss.backward()
    assert U.grad is not None
    assert torch.isfinite(U.grad).all()


def test_parseval_normalization(setting: PoissonSetting2) -> None:
    grid = setting.grid
    gen = torch.Generator().manual_seed(404)
    u = torch.randn((16, 32, 32), generator=gen, dtype=torch.float64)
    sp = spatial_l2_sq(u)
    rfft_p = spectral_l2_sq(rfft2_norm(u), grid)
    full_hat = fft2_norm(u)
    fft_p = (full_hat.real.pow(2) + full_hat.imag.pow(2)).sum(dim=(-2, -1))

    assert torch.allclose(sp, rfft_p, atol=1e-13, rtol=1e-13)
    assert torch.allclose(sp, fft_p, atol=1e-13, rtol=1e-13)


def test_axis_symmetry_deterministic_and_stochastic(setting: PoissonSetting2) -> None:
    grid = setting.grid
    X, Y = grid.spatial_coords()
    for m in range(1, grid.n // 2):
        cx = torch.cos(2.0 * math.pi * m * X)
        cy = torch.cos(2.0 * math.pi * m * Y)
        assert math.isclose(float(spatial_l2_sq(cx)), 0.5, abs_tol=1e-14)
        assert math.isclose(float(spatial_l2_sq(cy)), 0.5, abs_tol=1e-14)
        assert math.isclose(float(spectral_l2_sq(rfft2_norm(cx), grid)), 0.5, abs_tol=1e-14)
        assert math.isclose(float(spectral_l2_sq(rfft2_norm(cy), grid)), 0.5, abs_tol=1e-14)

    gen = torch.Generator().manual_seed(505)
    f_hid, f_hid_hat = setting.sample_hidden_forcing((4000,), generator=gen)
    pos = torch.arange(1, grid.n // 2)
    neg = grid.n - pos
    assert torch.equal(f_hid_hat[:, neg, 0], torch.conj(f_hid_hat[:, pos, 0]))

    roundtrip = rfft2_norm(f_hid)
    assert torch.allclose(roundtrip, f_hid_hat, atol=1e-12, rtol=1e-12)

    m_hid = torch.arange(grid.obs_max_k + 1, grid.hid_max_k + 1)
    var_ky0 = float((roundtrip[:, m_hid, 0].abs().pow(2)).mean().item()) / setting.s_hid
    var_kx0 = float((roundtrip[:, 0, m_hid].abs().pow(2)).mean().item()) / setting.s_hid
    assert abs(var_ky0 - 1.0) < 0.05
    assert abs(var_kx0 - 1.0) < 0.05


def test_hidden_energy_balance_and_pilot(setting: PoissonSetting2) -> None:
    assert math.isclose(setting.hidden_energy_fraction_exact, 0.20, abs_tol=1e-14)
    gen = torch.Generator().manual_seed(606)
    _, f_obs_hat = setting.sample_observed_forcing((4000,), generator=gen)
    _, f_hid_hat = setting.sample_hidden_forcing((4000,), generator=gen)
    u_obs = irfft2_norm(setting.solve_hat(f_obs_hat), setting.grid.n)
    u_hid = irfft2_norm(setting.solve_hat(f_hid_hat), setting.grid.n)
    frac = float(spatial_l2_sq(u_hid).mean() / spatial_l2_sq(u_obs + u_hid).mean())
    assert 0.185 <= frac <= 0.215

    pilot = setting.pilot_constants()
    assert math.isclose(pilot.kappa_by_arm["full_sample"], 0.30000, abs_tol=1e-12)
    assert math.isclose(pilot.kappa_by_arm["mean_4"], 0.07500, abs_tol=1e-12)
    assert math.isclose(pilot.kappa_by_arm["mean_16"], 0.01875, abs_tol=1e-12)
    assert pilot.kappa_by_arm["unbiased_mean"] == 0.0


def test_zero_observed_residual_on_oracle_samples(setting: PoissonSetting2) -> None:
    grid = setting.grid
    gen = torch.Generator().manual_seed(707)
    sigma_u = setting.theoretical_sigma_u
    T_star = setting.T_star_unscaled / (sigma_u ** 2)
    f_obs_raw, _ = setting.sample_observed_forcing((16,), generator=gen)
    draws = setting.sample_oracle_completions(
        f_obs_raw, n_draws=16, generator=gen, sigma_u=sigma_u
    )
    f_obs_sq = float(spatial_l2_sq(draws["f_obs"]).mean().item())

    R_mean_hat = poisson_residual_hat(draws["m_star"], draws["f_obs"], grid)
    assert float(spectral_l2_sq(R_mean_hat, grid).max().item()) / f_obs_sq < 1e-26

    R_oracle_hat = poisson_residual_hat(draws["u"], draws["f_obs"], grid)
    assert float(physics_loss_observed_sample(R_oracle_hat, grid).max().item()) / f_obs_sq < 1e-26
    assert (
        float(spectral_l2_sq(R_oracle_hat, grid, mask=grid.mask_H_comp).max().item()) / T_star
        < 1e-26
    )


def test_contraction_scaling_and_prop2a_identities(setting: PoissonSetting2) -> None:
    grid = setting.grid
    gen = torch.Generator().manual_seed(808)
    sigma_u = setting.theoretical_sigma_u
    T_star = setting.T_star_unscaled / (sigma_u ** 2)

    f_obs_raw, _ = setting.sample_observed_forcing((32,), generator=gen)
    draws = setting.sample_oracle_completions(
        f_obs_raw, n_draws=32, generator=gen, sigma_u=sigma_u
    )
    T_base = compute_T_diagnostics(draws["u"], grid).T_total

    for t in (0.0, 0.3, 0.7, 1.0, 1.25):
        X_t = draws["m_star"].unsqueeze(-3) + t * draws["u_hid"]
        diag_t = compute_T_diagnostics(X_t, grid)
        assert float(((diag_t.T_total - (t * t) * T_base).abs() / T_star).max().item()) < 1e-13
        assert float(diag_t.T_H_comp.abs().max().item()) / T_star < 1e-26

    # Proposition 2A + U-statistic equivalence
    f_obs_2a, _ = setting.sample_observed_forcing((1000,), generator=gen)
    draws_2a = setting.sample_oracle_completions(
        f_obs_2a, n_draws=16, generator=gen, sigma_u=sigma_u
    )
    R_hat = poisson_residual_hat(draws_2a["u"], draws_2a["f_obs"], grid)

    unbiased = physics_loss_unbiased_mean(R_hat, grid)
    ustat = physics_loss_unbiased_mean_ustat(R_hat, grid)
    assert float(((unbiased - ustat).abs() / T_star).max().item()) < 1e-13

    assert abs(float(physics_loss_full_sample(R_hat, grid).mean().item()) / T_star - 1.0) < 0.02
    assert abs(float(physics_loss_finite_mean(R_hat, grid, n_mean=4).mean().item()) / T_star - 0.25) < 0.02
    assert abs(float(physics_loss_finite_mean(R_hat, grid, n_mean=16).mean().item()) / T_star - 0.0625) < 0.015
    assert abs(float(unbiased.mean().item()) / T_star) < 0.015
