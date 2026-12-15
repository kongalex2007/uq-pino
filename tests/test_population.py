"""Unit tests for the exact linear Fourier operator population optimum solver."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from uq_pino.losses import combined_energy_score, physics_loss_full_sample, poisson_residual_hat
from uq_pino.models import LinearFourierOperator
from uq_pino.poisson import PoissonSetting2
from uq_pino.population import (
    PopulationSpec,
    expected_sqrt_weighted_exp,
    population_objective_and_grad,
    solve_population_optimum,
)


@pytest.fixture(scope="module")
def setting_and_spec() -> tuple[PoissonSetting2, PopulationSpec, float]:
    setting = PoissonSetting2()
    sigma_u = setting.theoretical_sigma_u
    spec = PopulationSpec.from_setting(setting, sigma_u)
    lam = setting.pilot_constants(sigma_u=sigma_u).lambda_scaled
    return setting, spec, lam


def test_laplace_quadrature_matches_single_mode_and_finite_diff(
    setting_and_spec: tuple[PoissonSetting2, PopulationSpec, float],
) -> None:
    _setting, spec, lam = setting_and_spec

    # Single nonzero mode: E[sqrt(w * Exp(1))] = (sqrt(pi) / 2) * sqrt(w)
    w_single = np.array([3.5, 0.0, 0.0], dtype=np.float64)
    val, grad = expected_sqrt_weighted_exp(w_single, n_quad=128)
    expected_val = 0.5 * math.sqrt(math.pi) * math.sqrt(3.5)
    assert math.isclose(val, expected_val, rel_tol=1e-12)
    assert math.isclose(grad[0], 0.5 * expected_val / 3.5, rel_tol=1e-12)

    # Quadrature convergence and central finite-difference gradient check on full 336 modes
    rng = np.random.default_rng(7)
    s = rng.uniform(0.5, 1.2, size=spec.v_star.size)
    v64, g64, _ = population_objective_and_grad(s, spec, lam, 1.0, n_quad=64)
    v128, g128, _ = population_objective_and_grad(s, spec, lam, 1.0, n_quad=128)
    assert abs(v64 - v128) < 1e-13
    assert float(np.max(np.abs(g64 - g128))) < 1e-13

    eps = 1e-6
    for idx in (0, 17, 150, 335):
        sp = s.copy()
        sm = s.copy()
        sp[idx] += eps
        sm[idx] -= eps
        vp, _, _ = population_objective_and_grad(sp, spec, lam, 1.0)
        vm, _, _ = population_objective_and_grad(sm, spec, lam, 1.0)
        fd = (vp - vm) / (2.0 * eps)
        assert abs(fd - g128[idx]) < 1e-7


def test_population_objective_matches_losses_monte_carlo(
    setting_and_spec: tuple[PoissonSetting2, PopulationSpec, float],
) -> None:
    setting, spec, lam = setting_and_spec
    sol = solve_population_optimum(spec, lam, c=1.0)
    grid = setting.grid
    model = LinearFourierOperator(grid, setting.s_hid, spec.sigma_u)

    with torch.no_grad():
        model.set_oracle_gains_for_verification(grid)
        model.beta.mul_(torch.from_numpy(sol.scale).to(dtype=grid.dtype))

        gen = torch.Generator(device=grid.device).manual_seed(1234)
        fields, pairs, physs = [], [], []
        for _ in range(16):
            f_raw, _ = setting.sample_observed_forcing((250,), generator=gen)
            oracle = setting.sample_oracle_completions(
                f_raw, n_draws=1, generator=gen, sigma_u=spec.sigma_u
            )
            f_obs = oracle["f_obs"]
            y = oracle["u"][:, 0]
            U = model.sample(f_obs, 2, grid, generator=gen)
            es = combined_energy_score(U, y, grid)
            R = poisson_residual_hat(U, f_obs, grid)
            ph = physics_loss_full_sample(R, grid)
            fields.append(es.field.cpu().numpy())
            pairs.append(es.pair_sum.cpu().numpy())
            physs.append((lam * ph).cpu().numpy())

    f_arr = np.concatenate(fields)
    p_arr = np.concatenate(pairs)
    ph_arr = np.concatenate(physs)
    tot_arr = f_arr + p_arr + ph_arr
    ex = sol.breakdown
    n = float(tot_arr.size)

    # Check every component within 4 Monte Carlo standard errors (and tight relative tolerance)
    for exact, arr in (
        (ex.field_es, f_arr),
        (ex.pair_es, p_arr),
        (ex.physics, ph_arr),
        (ex.total, tot_arr),
    ):
        mean = float(arr.mean())
        se = float(arr.std(ddof=1) / math.sqrt(n))
        assert abs(mean - exact) < 4.0 * se
        assert abs(mean - exact) / exact < 2.5e-3


def test_c_zero_recovers_oracle_gains(
    setting_and_spec: tuple[PoissonSetting2, PopulationSpec, float],
) -> None:
    _setting, spec, lam = setting_and_spec
    # Perturbed start confirms the optimizer actively converges to b_k = b_k^*
    rng = np.random.default_rng(42)
    init = rng.uniform(0.6, 1.3, size=spec.v_star.size)
    sol = solve_population_optimum(spec, lam, c=0.0, init_scale=init)
    assert sol.converged
    assert math.isclose(sol.breakdown.t_h_over_t_star, 1.0, abs_tol=1e-7)
    assert math.isclose(sol.breakdown.r_l2, 1.0, abs_tol=1e-7)
    assert float(np.max(np.abs(sol.scale - 1.0))) < 1e-6


def test_strict_contraction_monotonicity_and_frequency_symmetry(
    setting_and_spec: tuple[PoissonSetting2, PopulationSpec, float],
) -> None:
    setting, spec, lam = setting_and_spec
    c_values = (0.0, 1.0 / 16.0, 1.0 / 4.0, 1.0, 4.0)
    t_ratios = []
    r_l2s = []
    for c in c_values:
        sol_free = solve_population_optimum(spec, lam, c, grouped=False)
        sol_grp = solve_population_optimum(spec, lam, c, grouped=True)
        assert sol_free.converged and sol_grp.converged
        assert sol_free.max_group_asymmetry < 1e-7
        assert float(np.max(np.abs(sol_free.scale - sol_grp.scale))) < 1e-6
        t_ratios.append(sol_free.breakdown.t_h_over_t_star)
        r_l2s.append(sol_free.breakdown.r_l2)
        if c > 0.0:
            # Every single hidden representative contracts strictly below oracle variance
            assert float(np.max(sol_free.variance_ratio)) < 1.0
            # Higher shells contract strictly more strongly than lower shells
            shells = [sol_free.shell_variance_ratios[s] for s in range(9, 16)]
            assert all(shells[i] > shells[i + 1] for i in range(len(shells) - 1))

    # Strict monotone decrease of T_H / T_* and R_L2 in kappa_eff = lambda * c * T_*
    assert all(t_ratios[i] > t_ratios[i + 1] for i in range(len(t_ratios) - 1))
    assert all(r_l2s[i] > r_l2s[i + 1] for i in range(len(r_l2s) - 1))

    # Scale invariance of optimal variance ratios under fixed lambda_orig
    lam_orig = lam / spec.sigma_u
    spec_alt = PopulationSpec.from_setting(setting, spec.sigma_u * 1.07)
    sol_a = solve_population_optimum(spec, lam, c=1.0)
    sol_b = solve_population_optimum(spec_alt, lam_orig * spec_alt.sigma_u, c=1.0)
    assert float(np.max(np.abs(sol_a.variance_ratio - sol_b.variance_ratio))) < 1e-6
