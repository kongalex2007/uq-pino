#!/usr/bin/env python3
"""Section 5.1 mathematical verification suite for PINO-Class-Project v3.

Checks every requirement in Section 5.1 ("Check the mathematics"):
  1. Reproduce the one-coordinate scalar table (Section 3) + Monte Carlo validation.
  2. Confirm exactly 336 hidden representatives in H+ and verify
       sum_{k in H+} ||P_k u||_2^2 = sum_{k in H} |u_hat_k|^2.
  3. Compare the combined distance estimator S_hat_D against separately computed
     field and summed pair energy scores (plus finite-gradient sanity check).
  4. Check Parseval normalization (spatial L2 vs Hermitian rfft2 vs full fft2).
  5. Check axis symmetry (isotropic cosines, exact k_y=0 conjugate symmetry,
     lossless irfft2->rfft2 round-trip, and empirical variance symmetry across axes).
  6. Check hidden solution energy balance (20% exact & empirical) and pilot constants.
  7. Check zero observed residual on oracle samples (and exact conditional mean).
  8. Check T(Q_t) = t^2 T(Q_*), Proposition 2A residual identities (including U-statistic
     equivalence for the unbiased mean estimator), and Proposition 2B local contraction.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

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
from uq_pino.scalar_check import reproduce_scalar_table, scalar_objective


def check_1_scalar_table(seed: int) -> dict:
    """Reproduce the Section 3 scalar table and cross-check J_c(sigma) via Monte Carlo."""
    rows = reproduce_scalar_table()
    expected = [
        (0.0, 1.000, 1.00),
        (1.0 / 16.0, 0.540, 1.85),
        (1.0 / 4.0, 0.212, 4.71),
        (1.0, 0.041, 24.31),
    ]

    print("\n[Check 1] One-coordinate scalar table (Section 3)")
    print(f"  {'Physics term':<38s} {'c':>8s} {'Opt var':>10s} {'Err/Spread':>12s} {'|J_c\'|':>10s}")
    print("  " + "-" * 82)

    table_out = []
    for row, (exp_c, exp_var, exp_ratio) in zip(rows, expected, strict=True):
        assert math.isclose(row.c, exp_c, rel_tol=0.0, abs_tol=1e-15)
        assert row.grad_abs_error < 1e-13, f"Gradient residual too large: {row.grad_abs_error}"
        assert round(row.optimal_variance, 3) == exp_var, (
            f"Variance mismatch for c={row.c}: got {row.optimal_variance:.6f}, expected {exp_var:.3f}"
        )
        assert round(row.error_to_spread_ratio, 2) == exp_ratio, (
            f"Ratio mismatch for c={row.c}: got {row.error_to_spread_ratio:.6f}, expected {exp_ratio:.2f}"
        )
        print(
            f"  {row.label:<38s} {row.c:8.4f} {row.optimal_variance:10.6f} "
            f"{row.error_to_spread_ratio:12.4f} {row.grad_abs_error:10.2e}"
        )
        table_out.append(
            {
                "label": row.label,
                "c": row.c,
                "sigma_star": row.sigma_star,
                "optimal_variance": row.optimal_variance,
                "error_to_spread_ratio": row.error_to_spread_ratio,
                "objective_value": row.objective_value,
            }
        )

    # Monte Carlo cross-check of J_c(sigma) formula at c = 1/4, sigma = sigma_*
    gen = torch.Generator().manual_seed(seed)
    n_mc = 200_000
    c_test = 0.25
    sigma_test = rows[2].sigma_star
    y = torch.randn(n_mc, generator=gen, dtype=torch.float64)
    x = torch.randn(n_mc, generator=gen, dtype=torch.float64) * sigma_test
    x_prime = torch.randn(n_mc, generator=gen, dtype=torch.float64) * sigma_test
    mc_val = float(
        (x - y).abs().mean() - 0.5 * (x - x_prime).abs().mean() + c_test * x.pow(2).mean()
    )
    exact_val = scalar_objective(sigma_test, c_test)
    mc_err = abs(mc_val - exact_val)
    assert mc_err < 5e-3, f"MC vs exact J_c(sigma) mismatch: {mc_err}"
    print(f"  MC check at c=1/4, sigma*: exact={exact_val:.6f}, MC={mc_val:.6f}, diff={mc_err:.2e}")
    print("  -> PASS")
    return {"table": table_out, "mc_abs_diff": mc_err}


def check_2_hidden_reps_and_pair_identity(setting: PoissonSetting2, seed: int) -> dict:
    """Confirm 336 representatives in H+ and sum_{k in H+} ||P_k u||^2 = sum_{k in H} |u_hat_k|^2."""
    grid = setting.grid
    full = grid.full_fft2_masks()

    num_H_pos = grid.num_H_pos
    num_O_pos = grid.num_O_pos
    num_H_full = int(full["mask_H"].sum().item())
    num_O_nz_full = int(full["mask_O_nonzero"].sum().item())
    num_H_rfft_weighted = int(grid.hermitian_weights[grid.mask_H].sum().item())

    assert num_H_pos == 336, f"Expected 336 H+ representatives, got {num_H_pos}"
    assert num_H_full == 672, f"Expected 672 full H modes, got {num_H_full}"
    assert num_H_rfft_weighted == 672, f"Expected 672 weighted rfft H modes, got {num_H_rfft_weighted}"
    assert num_O_pos == 144, f"Expected 144 O+ representatives, got {num_O_pos}"
    assert num_O_nz_full == 288, f"Expected 288 full O\\{{0}} modes, got {num_O_nz_full}"

    # Verify on arbitrary real spatial fields (including non-bandlimited noise and oracle fields)
    gen = torch.Generator(device=grid.device).manual_seed(seed + 1)
    u_noise = torch.randn((16, grid.n, grid.n), generator=gen, dtype=grid.dtype, device=grid.device)
    u_hat = rfft2_norm(u_noise)
    u_hat_full = fft2_norm(u_noise)

    P_u = project_hidden_pairs(u_hat, grid)  # (16, 336, 2)
    assert P_u.shape == (16, 336, 2)

    lhs_pair_sum = P_u.pow(2).sum(dim=(-2, -1))
    rhs_rfft_H = spectral_l2_sq(u_hat, grid, mask=grid.mask_H)
    rhs_full_H = (u_hat_full.real.pow(2) + u_hat_full.imag.pow(2))[..., full["mask_H"]].sum(dim=-1)

    err_vs_rfft = float((lhs_pair_sum - rhs_rfft_H).abs().max().item())
    err_vs_full = float((lhs_pair_sum - rhs_full_H).abs().max().item())
    assert err_vs_rfft < 1e-14, f"Pair norm sum vs rfft2 H sum error too large: {err_vs_rfft}"
    assert err_vs_full < 1e-14, f"Pair norm sum vs full fft2 H sum error too large: {err_vs_full}"

    print("\n[Check 2] Hidden representatives (H+) & pair-projection norm identity")
    print(f"  |H+| = {num_H_pos} (full |H| = {num_H_full}), |O+| = {num_O_pos} (full |O\\{{0}}| = {num_O_nz_full})")
    print(f"  max |sum_{{k in H+}} ||P_k u||^2 - sum_{{k in H}} w_k |u_hat_k|^2| (rfft2): {err_vs_rfft:.3e}")
    print(f"  max |sum_{{k in H+}} ||P_k u||^2 - sum_{{k in H}} |u_hat_k|^2|    (fft2):  {err_vs_full:.3e}")
    print("  -> PASS")
    return {
        "num_H_pos": num_H_pos,
        "num_H_full": num_H_full,
        "max_err_vs_rfft2": err_vs_rfft,
        "max_err_vs_fft2": err_vs_full,
    }


def check_3_energy_score_equivalence(setting: PoissonSetting2, seed: int) -> dict:
    """Compare combined distance estimator against separately computed field + pair scores."""
    grid = setting.grid
    gen = torch.Generator(device=grid.device).manual_seed(seed + 2)

    results = {}
    print("\n[Check 3] Combined energy score: distance estimator vs separate field & pair scores")
    for D in (16, 64):
        B = 8
        f_obs, _ = setting.sample_observed_forcing((B,), generator=gen)
        draws = setting.sample_oracle_completions(
            f_obs, n_draws=D + 1, generator=gen, sigma_u=setting.theoretical_sigma_u
        )
        U = draws["u"][:, :D]  # (B, D, 32, 32)
        y = draws["u"][:, D]   # (B, 32, 32)

        s_dist = combined_energy_score_from_distance(U, y, grid)
        breakdown = combined_energy_score(U, y, grid)

        max_abs_diff = float((s_dist - breakdown.total).abs().max().item())
        rel_diff = float(((s_dist - breakdown.total).abs() / breakdown.total.abs().clamp_min(1e-12)).max().item())
        assert max_abs_diff < 1e-12, f"Distance vs separate score mismatch (D={D}): {max_abs_diff}"
        assert breakdown.per_pair.shape == (B, 336)

        print(
            f"  D={D:2d}: field={breakdown.field.mean().item():.6f}, "
            f"pair_sum={breakdown.pair_sum.mean().item():.6f}, "
            f"total={breakdown.total.mean().item():.6f}, "
            f"max|diff|={max_abs_diff:.3e}"
        )
        results[f"D={D}"] = {
            "field_mean": float(breakdown.field.mean().item()),
            "pair_sum_mean": float(breakdown.pair_sum.mean().item()),
            "total_mean": float(breakdown.total.mean().item()),
            "max_abs_diff": max_abs_diff,
            "max_rel_diff": rel_diff,
        }

    # Gradient finiteness check in float32 (matching training dtype)
    grid32 = FourierGrid.create(n=grid.n, dtype=torch.float32, device=grid.device)
    gen32 = torch.Generator(device=grid.device).manual_seed(seed + 3)
    U32 = torch.randn((4, 16, grid.n, grid.n), generator=gen32, dtype=torch.float32, requires_grad=True)
    y32 = torch.randn((4, grid.n, grid.n), generator=gen32, dtype=torch.float32)
    loss32 = combined_energy_score(U32, y32, grid32).total.mean()
    loss32.backward()
    assert U32.grad is not None and torch.isfinite(U32.grad).all().item(), "Non-finite gradient in ES!"
    print(f"  float32 autograd check (D=16): finite={bool(torch.isfinite(U32.grad).all().item())}, grad_norm={U32.grad.norm().item():.4e}")
    print("  -> PASS")
    return results


def check_4_parseval_normalization(setting: PoissonSetting2, seed: int) -> dict:
    """Verify Parseval's identity across spatial L2, Hermitian-weighted rfft2, and full fft2."""
    grid = setting.grid
    gen = torch.Generator(device=grid.device).manual_seed(seed + 4)

    # Test on (a) general non-bandlimited white noise, (b) oracle solutions, (c) Nyquist mode
    u_white = torch.randn((32, grid.n, grid.n), generator=gen, dtype=grid.dtype, device=grid.device)
    f_obs, _ = setting.sample_observed_forcing((32,), generator=gen)
    u_oracle = setting.sample_oracle_completions(f_obs, n_draws=1, generator=gen)["u"].squeeze(-3)

    X, Y = grid.spatial_coords()
    nyq_x = torch.cos(2.0 * math.pi * (grid.n // 2) * X)  # (-1)^i, L2^2 = 1.0
    nyq_xy = torch.cos(2.0 * math.pi * (grid.n // 2) * X) * torch.cos(
        2.0 * math.pi * (grid.n // 2) * Y
    )  # (-1)^{i+j}, L2^2 = 1.0
    u_nyq = torch.stack((nyq_x, nyq_xy), dim=0)

    max_errs = {}
    print("\n[Check 4] Parseval normalization (cell area 1/N^2, u_hat = FFT(u)/N^2)")
    for name, u in (("white_noise", u_white), ("oracle_u", u_oracle), ("nyquist_modes", u_nyq)):
        sp = spatial_l2_sq(u)
        rfft_p = spectral_l2_sq(rfft2_norm(u), grid)
        full_hat = fft2_norm(u)
        fft_p = (full_hat.real.pow(2) + full_hat.imag.pow(2)).sum(dim=(-2, -1))

        err_rfft = float((sp - rfft_p).abs().max().item())
        err_fft = float((sp - fft_p).abs().max().item())
        assert err_rfft < 1e-13, f"Parseval rfft2 mismatch on {name}: {err_rfft}"
        assert err_fft < 1e-13, f"Parseval fft2 mismatch on {name}: {err_fft}"
        print(f"  {name:<15s}: max|spatial - rfft2|={err_rfft:.3e}, max|spatial - fft2|={err_fft:.3e}")
        max_errs[name] = {"rfft2": err_rfft, "fft2": err_fft}

    print("  -> PASS")
    return max_errs


def check_5_axis_symmetry(setting: PoissonSetting2, seed: int) -> dict:
    """Check deterministic isotropic cosines and stochastic k_y=0 vs k_x=0 variance symmetry."""
    grid = setting.grid
    X, Y = grid.spatial_coords()

    # (a) Deterministic isotropic cosines cos(2*pi*m*x) vs cos(2*pi*m*y) for m = 1..15
    max_cos_diff = 0.0
    max_cos_exact_err = 0.0
    for m in range(1, grid.n // 2):
        cx = torch.cos(2.0 * math.pi * m * X)
        cy = torch.cos(2.0 * math.pi * m * Y)
        px_sp = float(spatial_l2_sq(cx).item())
        py_sp = float(spatial_l2_sq(cy).item())
        px_hat = float(spectral_l2_sq(rfft2_norm(cx), grid).item())
        py_hat = float(spectral_l2_sq(rfft2_norm(cy), grid).item())

        max_cos_diff = max(max_cos_diff, abs(px_sp - py_sp), abs(px_hat - py_hat))
        max_cos_exact_err = max(
            max_cos_exact_err, abs(px_hat - 0.5), abs(py_hat - 0.5)
        )
    assert max_cos_diff < 1e-14, f"Isotropic cosine asymmetry: {max_cos_diff}"
    assert max_cos_exact_err < 1e-14, f"Isotropic cosine power != 0.5: {max_cos_exact_err}"

    # (b) Stochastic generator: exact conjugate symmetry on k_y = 0 and lossless irfft2->rfft2
    gen = torch.Generator(device=grid.device).manual_seed(seed + 5)
    n_mc = 8000
    f_hid, f_hid_hat = setting.sample_hidden_forcing((n_mc,), generator=gen)

    # Exact conjugate symmetry check: f(-k_x, 0) == conj(f(k_x, 0)) for k_x = 1..15
    pos = torch.arange(1, grid.n // 2, device=grid.device)
    neg = grid.n - pos
    conj_err = float((f_hid_hat[:, neg, 0] - torch.conj(f_hid_hat[:, pos, 0])).abs().max().item())
    assert conj_err == 0.0, f"Conjugate symmetry violated on k_y=0: {conj_err}"

    # Round-trip check: rfft2(irfft2(f_hat)) == f_hat
    roundtrip_hat = rfft2_norm(f_hid)
    roundtrip_err = float((roundtrip_hat - f_hid_hat).abs().max().item())
    assert roundtrip_err < 1e-12, f"irfft2->rfft2 round-trip error too large: {roundtrip_err}"

    # Empirical variance symmetry on k_y=0 axis vs k_x=0 axis for hidden modes m in 9..15
    # Under silent variance halving, ratio E|f(m,0)|^2 / S_H would be ~0.5 instead of ~1.0!
    m_hid = torch.arange(grid.obs_max_k + 1, grid.hid_max_k + 1, device=grid.device)
    emp_var_ky0 = (roundtrip_hat[:, m_hid, 0].abs().pow(2)).mean(dim=0) / setting.s_hid
    emp_var_kx0 = (roundtrip_hat[:, 0, m_hid].abs().pow(2)).mean(dim=0) / setting.s_hid
    mean_ratio_ky0 = float(emp_var_ky0.mean().item())
    mean_ratio_kx0 = float(emp_var_kx0.mean().item())
    axis_ratio = mean_ratio_ky0 / mean_ratio_kx0

    assert abs(mean_ratio_ky0 - 1.0) < 0.04, f"k_y=0 variance ratio off from 1.0: {mean_ratio_ky0}"
    assert abs(mean_ratio_kx0 - 1.0) < 0.04, f"k_x=0 variance ratio off from 1.0: {mean_ratio_kx0}"
    assert abs(axis_ratio - 1.0) < 0.05, f"Axis variance ratio k_y=0 / k_x=0 off: {axis_ratio}"

    print("\n[Check 5] Axis symmetry (isotropic cosines & k_y=0 conjugate symmetry)")
    print(f"  cos(2pi m x) vs cos(2pi m y) (m=1..15): max_diff={max_cos_diff:.3e}, max|P-0.5|={max_cos_exact_err:.3e}")
    print(f"  k_y=0 conjugate symmetry max|f(-kx,0)-conj(f(kx,0))|={conj_err:.3e}, round-trip err={roundtrip_err:.3e}")
    print(
        f"  MC variance / S_H (N={n_mc}, m=9..15): k_y=0 mean={mean_ratio_ky0:.4f}, "
        f"k_x=0 mean={mean_ratio_kx0:.4f}, ratio={axis_ratio:.4f}"
    )
    print("  -> PASS")
    return {
        "max_cos_diff": max_cos_diff,
        "conj_err": conj_err,
        "roundtrip_err": roundtrip_err,
        "mean_var_ratio_ky0": mean_ratio_ky0,
        "mean_var_ratio_kx0": mean_ratio_kx0,
        "axis_ratio": axis_ratio,
    }


def check_6_hidden_energy_and_pilot(setting: PoissonSetting2, seed: int) -> dict:
    """Verify exact & empirical 20% hidden solution energy and Setting 2 pilot constants."""
    assert math.isclose(setting.hidden_energy_fraction_exact, 0.20, rel_tol=0.0, abs_tol=1e-14)

    gen = torch.Generator(device=setting.grid.device).manual_seed(seed + 6)
    n_mc = 10_000
    f_obs, f_obs_hat = setting.sample_observed_forcing((n_mc,), generator=gen)
    f_hid, f_hid_hat = setting.sample_hidden_forcing((n_mc,), generator=gen)
    u_obs = irfft2_norm(setting.solve_hat(f_obs_hat), setting.grid.n)
    u_hid = irfft2_norm(setting.solve_hat(f_hid_hat), setting.grid.n)
    u_tot = u_obs + u_hid

    e_obs_emp = float(spatial_l2_sq(u_obs).mean().item())
    e_hid_emp = float(spatial_l2_sq(u_hid).mean().item())
    e_tot_emp = float(spatial_l2_sq(u_tot).mean().item())
    frac_emp = e_hid_emp / e_tot_emp

    # Verify orthogonality E||u_obs + u_hid||^2 = E||u_obs||^2 + E||u_hid||^2
    cross_err = abs(e_tot_emp - (e_obs_emp + e_hid_emp))
    assert cross_err < 1e-14, f"O and H bands are not orthogonal: {cross_err}"
    assert 0.19 <= frac_emp <= 0.21, f"Empirical hidden energy fraction out of range: {frac_emp}"

    # Verify training-set RMS scaling (1,000 training pairs) and pilot kappa table
    train = setting.sample_training_pairs(n_samples=1000, seed=seed + 7)
    sigma_u_train = float(train["sigma_u"])
    rms_scaled = float(train["u"].pow(2).mean().sqrt().item())
    assert math.isclose(rms_scaled, 1.0, rel_tol=0.0, abs_tol=1e-14)

    pilot = setting.pilot_constants(sigma_u=sigma_u_train)
    assert math.isclose(pilot.kappa_by_arm["full_sample"], 0.30000, abs_tol=1e-12)
    assert math.isclose(pilot.kappa_by_arm["mean_4"], 0.07500, abs_tol=1e-12)
    assert math.isclose(pilot.kappa_by_arm["mean_16"], 0.01875, abs_tol=1e-12)
    assert pilot.kappa_by_arm["unbiased_mean"] == 0.0

    print("\n[Check 6] Hidden solution energy balance & Setting 2 pilot constants")
    print(f"  S_O = {setting.s_obs:.6f}, S_H = {setting.s_hid:.6f}")
    print(
        f"  Exact hidden energy fraction = {setting.hidden_energy_fraction_exact:.6f} "
        f"(empirical N={n_mc}: {frac_emp:.6f})"
    )
    print(
        f"  Theoretical sigma_u = {setting.theoretical_sigma_u:.6e}, "
        f"1000-sample train sigma_u = {sigma_u_train:.6e}, xi_ref = {pilot.xi_ref:.4f}"
    )
    print(
        f"  T_* (unscaled) = {pilot.T_star_unscaled:.4f}, T_* (scaled) = {pilot.T_star_scaled:.4e}"
    )
    print(
        f"  Pilot weights: lambda_scaled={pilot.lambda_scaled:.6e}, "
        f"lambda_orig={pilot.lambda_orig:.6e}, lambda_tilde={pilot.lambda_tilde:.6e}"
    )
    print(
        "  Initial kappa: "
        + ", ".join(f"{k}={v:.5f}" for k, v in pilot.kappa_by_arm.items())
    )
    print("  -> PASS")
    return {
        "s_hid": setting.s_hid,
        "hidden_energy_exact": setting.hidden_energy_fraction_exact,
        "hidden_energy_empirical": frac_emp,
        "theoretical_sigma_u": setting.theoretical_sigma_u,
        "train_sigma_u": sigma_u_train,
        "T_star_scaled": pilot.T_star_scaled,
        "lambda_scaled": pilot.lambda_scaled,
        "lambda_orig": pilot.lambda_orig,
        "lambda_tilde": pilot.lambda_tilde,
    }


def check_7_zero_observed_residual(setting: PoissonSetting2, seed: int) -> dict:
    """Verify zero observed residual on oracle samples and exact conditional mean."""
    grid = setting.grid
    gen = torch.Generator(device=grid.device).manual_seed(seed + 8)
    sigma_u = setting.theoretical_sigma_u

    f_obs_raw, _ = setting.sample_observed_forcing((32,), generator=gen)
    draws = setting.sample_oracle_completions(
        f_obs_raw, n_draws=16, generator=gen, sigma_u=sigma_u
    )
    f_obs = draws["f_obs"]
    m_star = draws["m_star"]
    u_oracle = draws["u"]
    f_hid = draws["f_hid"]

    f_obs_sq_ref = float(spatial_l2_sq(f_obs).mean().item())
    T_star_scaled = setting.T_star_unscaled / (sigma_u ** 2)

    # 1. Exact conditional mean m_* satisfies L m_* - f_obs = 0 everywhere
    R_mean_hat = poisson_residual_hat(m_star, f_obs, grid)
    mean_res_sq = float(spectral_l2_sq(R_mean_hat, grid).max().item())
    mean_res_rel = mean_res_sq / f_obs_sq_ref
    assert mean_res_rel < 1e-26, f"Conditional mean residual nonzero: rel={mean_res_rel}"

    # 2. Oracle samples satisfy Pi_O (L u - f_obs) = 0 and L u - f_obs == f_hidden
    R_oracle_hat = poisson_residual_hat(u_oracle, f_obs, grid)
    obs_res_loss = float(physics_loss_observed_sample(R_oracle_hat, grid).max().item())
    obs_res_rel = obs_res_loss / f_obs_sq_ref
    assert obs_res_rel < 1e-26, f"Observed residual on oracle samples nonzero: rel={obs_res_rel}"

    # Check complement of H (DC, O, Nyquist) has zero residual
    comp_res_sq = float(spectral_l2_sq(R_oracle_hat, grid, mask=grid.mask_H_comp).max().item())
    comp_res_rel = comp_res_sq / T_star_scaled
    assert comp_res_rel < 1e-26, f"Non-H residual on oracle samples nonzero: rel={comp_res_rel}"

    # Check L u - f_obs == f_hid in physical space and spatial vs spectral Parseval match
    R_spatial = setting.apply_laplacian(u_oracle) - f_obs.unsqueeze(-3)
    f_hid_rel_diff = float((R_spatial - f_hid).abs().max().item() / f_hid.abs().max().item())
    spatial_vs_spectral_rel = float(
        ((spatial_l2_sq(R_spatial) - spectral_l2_sq(R_oracle_hat, grid)).abs() / T_star_scaled)
        .max()
        .item()
    )
    assert f_hid_rel_diff < 1e-13, f"L u - f_obs != f_hid: rel={f_hid_rel_diff}"
    assert spatial_vs_spectral_rel < 1e-13, (
        f"Spatial vs spectral residual norm mismatch: rel={spatial_vs_spectral_rel}"
    )

    print("\n[Check 7] Zero observed residual on oracle samples")
    print(f"  max ||L m_* - f_obs||^2:                  {mean_res_sq:.3e} (rel={mean_res_rel:.3e})")
    print(f"  max (1/M) sum ||Pi_O (L u_i - f_obs)||^2: {obs_res_loss:.3e} (rel={obs_res_rel:.3e})")
    print(f"  max ||Pi_{{H^c}} (L u_i - f_obs)||^2:       {comp_res_sq:.3e} (rel={comp_res_rel:.3e})")
    print(f"  max |L u - f_obs - f_hid| / max|f_hid|:   {f_hid_rel_diff:.3e}")
    print("  -> PASS")
    return {
        "max_mean_res_sq": mean_res_sq,
        "max_mean_res_rel": mean_res_rel,
        "max_obs_res_loss": obs_res_loss,
        "max_obs_res_rel": obs_res_rel,
        "max_comp_res_sq": comp_res_sq,
        "max_comp_res_rel": comp_res_rel,
        "max_f_hid_rel_diff": f_hid_rel_diff,
    }


def check_8_contraction_and_prop2a_2b(setting: PoissonSetting2, seed: int) -> dict:
    """Verify T(Q_t) = t^2 T(Q_*), Proposition 2A identities, and Proposition 2B contraction."""
    grid = setting.grid
    gen = torch.Generator(device=grid.device).manual_seed(seed + 9)
    sigma_u = setting.theoretical_sigma_u
    T_star = setting.T_star_unscaled / (sigma_u ** 2)

    # (a) Exact scaling T(Q_t) = t^2 T(Q_*) on contracted oracle draws X_t = m_* + t (X - m_*)
    f_obs_raw, _ = setting.sample_observed_forcing((64,), generator=gen)
    draws = setting.sample_oracle_completions(
        f_obs_raw, n_draws=64, generator=gen, sigma_u=sigma_u
    )
    m_star = draws["m_star"]
    u_oracle = draws["u"]
    u_hid = draws["u_hid"]  # X - m_*

    diag_base = compute_T_diagnostics(u_oracle, grid)
    T_base = diag_base.T_total

    t_values = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1]
    max_t_scaling_rel = 0.0
    max_spurious_rel = 0.0
    print("\n[Check 8] T(Q_t) = t^2 T(Q_*), Proposition 2A identities, and Proposition 2B contraction")
    for t in t_values:
        X_t = m_star.unsqueeze(-3) + t * u_hid
        diag_t = compute_T_diagnostics(X_t, grid)
        scaling_rel = float(((diag_t.T_total - (t * t) * T_base).abs() / T_star).max().item())
        spurious_rel = float((diag_t.T_H_comp.abs() / T_star).max().item())
        max_t_scaling_rel = max(max_t_scaling_rel, scaling_rel)
        max_spurious_rel = max(max_spurious_rel, spurious_rel)

    # Empirical mean of T(Q_*) over 64x64 oracle samples vs exact T_*
    T_emp_ratio = float(diag_base.T_H.mean().item() / T_star)
    assert max_t_scaling_rel < 1e-13, f"T(Q_t) != t^2 T(Q_*): max_rel_err={max_t_scaling_rel}"
    assert max_spurious_rel < 1e-26, f"Spurious complement variance on oracle: rel={max_spurious_rel}"
    assert abs(T_emp_ratio - 1.0) < 0.02, f"Empirical T(Q_*) / T_* off from 1: {T_emp_ratio}"
    print(
        f"  T(Q_t) = t^2 T(Q_1) across t={t_values}: max_rel_err={max_t_scaling_rel:.3e}, "
        f"max T_{{H^c}}/T_*={max_spurious_rel:.3e}"
    )
    print(f"  Empirical E[T_H(Q_*)] / T_* (64x64 draws) = {T_emp_ratio:.5f}")

    # (b) Proposition 2A identities & U-statistic equivalence on B=2000 inputs, M=16 draws
    f_obs_2a, _ = setting.sample_observed_forcing((2000,), generator=gen)
    draws_2a = setting.sample_oracle_completions(
        f_obs_2a, n_draws=16, generator=gen, sigma_u=sigma_u
    )
    R_hat = poisson_residual_hat(draws_2a["u"], draws_2a["f_obs"], grid)

    loss_sample = physics_loss_full_sample(R_hat, grid)
    loss_mean4 = physics_loss_finite_mean(R_hat, grid, n_mean=4)
    loss_mean16 = physics_loss_finite_mean(R_hat, grid, n_mean=16)
    loss_unbiased = physics_loss_unbiased_mean(R_hat, grid)
    loss_ustat = physics_loss_unbiased_mean_ustat(R_hat, grid)

    ustat_rel_diff = float(((loss_unbiased - loss_ustat).abs() / T_star).max().item())
    assert ustat_rel_diff < 1e-13, f"Unbiased mean != U-statistic: rel={ustat_rel_diff}"

    # Verify normalized expectations match c = 1, 1/4, 1/16, 0
    r_sample = float(loss_sample.mean().item() / T_star)
    r_mean4 = float(loss_mean4.mean().item() / T_star)
    r_mean16 = float(loss_mean16.mean().item() / T_star)
    r_unbiased = float(loss_unbiased.mean().item() / T_star)
    neg_rate = float((loss_unbiased < 0).to(torch.float64).mean().item())

    assert abs(r_sample - 1.0) < 0.015, f"Sample ratio != 1: {r_sample}"
    assert abs(r_mean4 - 0.25) < 0.015, f"Mean-4 ratio != 0.25: {r_mean4}"
    assert abs(r_mean16 - 0.0625) < 0.01, f"Mean-16 ratio != 0.0625: {r_mean16}"
    assert abs(r_unbiased) < 0.01, f"Unbiased mean ratio != 0: {r_unbiased}"

    print(
        f"  Unbiased O(M) vs U-statistic max_rel_diff = {ustat_rel_diff:.3e} "
        f"(neg batch rate = {neg_rate:.3f})"
    )
    print(
        f"  Prop 2A E[loss]/T_* (B=2000): sample={r_sample:.4f} (1.0), "
        f"mean4={r_mean4:.4f} (0.25), mean16={r_mean16:.4f} (0.0625), "
        f"unbiased={r_unbiased:+.4f} (0.0)"
    )

    # (c) Proposition 2B numerical check: J_c(Q_t) < J_c(Q_*) for t slightly below 1 (c = 1)
    # Use a single fixed input with large Monte Carlo evaluation of F(Q_t) + lambda * t^2 * T_*
    lam = setting.pilot_constants(sigma_u=sigma_u).lambda_scaled
    f_obs_1, _ = setting.sample_observed_forcing((512,), generator=gen)
    draws_2b = setting.sample_oracle_completions(
        f_obs_1, n_draws=17, generator=gen, sigma_u=sigma_u
    )
    m_1 = draws_2b["m_star"]
    y_1 = draws_2b["u"][:, 16]
    u_hid_1 = draws_2b["u_hid"][:, :16]

    def eval_J_sample(t_val: float) -> float:
        U_t = m_1.unsqueeze(-3) + t_val * u_hid_1
        es_t = combined_energy_score(U_t, y_1, grid).total.mean().item()
        R_t = poisson_residual_hat(U_t, draws_2b["f_obs"], grid)
        phys_t = physics_loss_full_sample(R_t, grid).mean().item()
        return es_t + lam * phys_t

    J_100 = eval_J_sample(1.0)
    J_095 = eval_J_sample(0.95)
    assert J_095 < J_100, f"Proposition 2B contraction did not reduce J_1: J(0.95)={J_095} >= J(1.0)={J_100}"
    print(
        f"  Prop 2B local contraction (c=1, lambda_pilot): J(t=1.00)={J_100:.6f} -> "
        f"J(t=0.95)={J_095:.6f} (delta={J_095 - J_100:+.6f} < 0)"
    )
    print("  -> PASS")
    return {
        "max_t_scaling_rel": max_t_scaling_rel,
        "max_spurious_rel": max_spurious_rel,
        "T_emp_ratio": T_emp_ratio,
        "ustat_rel_diff": ustat_rel_diff,
        "prop2a_ratios": {
            "sample": r_sample,
            "mean4": r_mean4,
            "mean16": r_mean16,
            "unbiased": r_unbiased,
        },
        "unbiased_neg_rate": neg_rate,
        "prop2b_J_100": J_100,
        "prop2b_J_095": J_095,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Section 5.1 mathematical verification checks.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for Monte Carlo checks.")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save verification summary as JSON.",
    )
    args = parser.parse_args()

    print("=" * 86)
    print("PINO-Class-Project v3 · Section 5.1 Mathematical Verification Suite")
    print("=" * 86)

    setting = PoissonSetting2(n=32, obs_max_k=8, hid_max_k=15, dtype=torch.float64, device="cpu")

    summary = {
        "check_1_scalar_table": check_1_scalar_table(args.seed),
        "check_2_hidden_reps": check_2_hidden_reps_and_pair_identity(setting, args.seed),
        "check_3_energy_score": check_3_energy_score_equivalence(setting, args.seed),
        "check_4_parseval": check_4_parseval_normalization(setting, args.seed),
        "check_5_axis_symmetry": check_5_axis_symmetry(setting, args.seed),
        "check_6_hidden_energy_pilot": check_6_hidden_energy_and_pilot(setting, args.seed),
        "check_7_zero_obs_residual": check_7_zero_observed_residual(setting, args.seed),
        "check_8_contraction_prop2": check_8_contraction_and_prop2a_2b(setting, args.seed),
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2))
        print(f"\nSaved summary JSON to {args.json_out}")

    print("\n" + "=" * 86)
    print("ALL SECTION 5.1 MATHEMATICAL CHECKS PASSED.")
    print("=" * 86)
    return 0


if __name__ == "__main__":
    sys.exit(main())
