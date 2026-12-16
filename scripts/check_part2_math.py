#!/usr/bin/env python3
"""Stage 0 mathematical and numerical verification suite for PINO-Research-Extension v3 (§4.2).

Checks:
  1. Proposition 1 scalar & multivariate Gaussian identities (`verify_prop1_identities`).
  2. Dynamic-grid `SpectralConv2d` & `Part2FNO` discretization consistency across
     32^2, 64^2, 128^2, 256^2 + Fourier Parseval & Hermitian isotropy + L^2/H^1 Energy Scores.
  3. Poisson 3-way mismatch & Sobolev H^{-2} seminorm identity + `sobolev_scale_match`.
  4. Proposition 3 fixed-feature matrix Loewner bound on frozen `Part2FNO` features (32^2 & 64^2).
  5. Darcy operator self-adjointness, 3/2-rule dealiasing, manufactured solution, and PCG convergence.
  6. Band measurability gate (§2.2) across band-limited/fine Poisson and standard/fine Darcy.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

from uq_pino.darcy import (
    apply_darcy_operator,
    dealiased_product,
    eval_coeffs_on_grid,
    sample_log_permeability_coeffs,
    solve_periodic_darcy,
    verify_darcy_convergence,
)
from uq_pino.fourier import (
    FourierGrid,
    fft2_norm,
    irfft2_norm,
    rfft2_norm,
    spatial_l2_norm,
    spatial_l2_sq,
    spectral_l2_sq,
)
from uq_pino.llla import (
    accumulate_data_stats,
    accumulate_physics_stats,
    check_loewner_bound,
    fit_llla_posterior,
    make_spectral_poisson_operator,
    verify_prop1_identities,
)
from uq_pino.models import Part2FNO, SpectralConv2d, sample_coupled_latents
from uq_pino.part2_data import (
    Part2DarcyConfig,
    Part2PoissonConfig,
    build_part2_darcy_splits,
    build_part2_poisson_splits,
    check_band_measurability,
)
from uq_pino.part2_losses import (
    apply_sobolev_filter_hat,
    fd5_symbol,
    hilbert_energy_score_h1,
    hilbert_energy_score_l2,
    poisson_residual_hat_by_mode,
    sobolev_scale_match,
)
from uq_pino.part2_train import dump_json, resolve_device


def check_1_prop1(seed: int) -> dict[str, Any]:
    """Check 1: Proposition 1 scalar & multivariate Gaussian identities."""
    del seed
    res = verify_prop1_identities()
    passed = bool(res["passed"])
    return {
        "name": "Prop 1 scalar & multivariate Gaussian",
        "passed": passed,
        "detail": (
            f"exact_err={res['exact_physics']['r_ratio_max_err']:.2e}, "
            f"mismatch_asymp={res['persistent_mismatch']['rel_asymptotic_err']:.2e}, "
            f"woodbury={res['multivariate_gaussian']['woodbury_max_err']:.2e}"
        ),
        "metrics": res,
    }


def check_2_dynamic_grid_and_fourier(seed: int, device: torch.device) -> dict[str, Any]:
    """Check 2: Dynamic-grid SpectralConv2d & Part2FNO consistency + Parseval & isotropy."""
    grid_sizes = (32, 64, 128, 256)
    gen = torch.Generator(device=device).manual_seed(seed + 11)

    max_parseval_rfft = 0.0
    max_parseval_fft = 0.0
    max_isotropy_diff = 0.0

    for n in grid_sizes:
        grid = FourierGrid.create(n=n, dtype=torch.float64, device=device)
        u = torch.randn((4, n, n), generator=gen, dtype=torch.float64, device=device)
        sp = spatial_l2_sq(u)
        rfft_p = spectral_l2_sq(rfft2_norm(u), grid)
        full_hat = fft2_norm(u)
        fft_p = (full_hat.real.pow(2) + full_hat.imag.pow(2)).sum(dim=(-2, -1))
        max_parseval_rfft = max(max_parseval_rfft, float((sp - rfft_p).abs().max().item()))
        max_parseval_fft = max(max_parseval_fft, float((sp - fft_p).abs().max().item()))

        X, Y = grid.spatial_coords()
        for m in (1, 5, 12, n // 2 - 1):
            cx = torch.cos(2.0 * math.pi * m * X)
            cy = torch.cos(2.0 * math.pi * m * Y)
            px = float(spectral_l2_sq(rfft2_norm(cx), grid).item())
            py = float(spectral_l2_sq(rfft2_norm(cy), grid).item())
            max_isotropy_diff = max(max_isotropy_diff, abs(px - 0.5), abs(py - 0.5), abs(px - py))

    # Dynamic-grid SpectralConv2d consistency on a common band-limited input (||k||_inf <= 12)
    torch.manual_seed(seed + 12)
    sconv = SpectralConv2d(3, 3, modes=12, n=None, dtype=torch.float64, device=device)
    coeffs = sample_log_permeability_coeffs(
        (2, 3), max_k=12, dtype=torch.float64, device=device, generator=gen
    )
    out_hats_low: dict[int, torch.Tensor] = {}
    for n in grid_sizes:
        x_n = eval_coeffs_on_grid(coeffs, n)
        y_n = sconv(x_n)
        y_hat = rfft2_norm(y_n)
        # Extract modes k_x in [0..12, -12..-1], k_y in [0..12]
        pos = y_hat[..., :13, :13]
        neg = y_hat[..., -12:, :13]
        out_hats_low[n] = torch.cat((pos, neg), dim=-2)

    ref_hat = out_hats_low[32]
    max_sconv_diff = max(
        float((out_hats_low[n] - ref_hat).abs().max().item()) for n in grid_sizes[1:]
    )

    # Part2FNO forward + coupled latents across all 4 grids
    torch.manual_seed(seed + 13)
    fno = Part2FNO(
        in_channels=1,
        width=16,
        n_layers=2,
        modes=12,
        proj_width=32,
        use_latent=True,
        latent_rms=1.0,
        latent_mode="band_limited",
        latent_max_k=15,
        dtype=torch.float64,
        device=device,
    )
    fno.eval()
    coupled = sample_coupled_latents(
        (2, 3),
        grid_sizes,
        latent_rms=1.0,
        latent_mode="band_limited",
        latent_max_k=15,
        dtype=torch.float64,
        device=device,
        generator=gen,
    )
    f_coeffs = sample_log_permeability_coeffs(
        (2,), max_k=12, dtype=torch.float64, device=device, generator=gen
    )

    max_latent_coupling_diff = 0.0
    max_output_mean = 0.0
    z32_hat = rfft2_norm(coupled[32])
    z32_low = torch.cat((z32_hat[..., :16, :16], z32_hat[..., -15:, :16]), dim=-2)
    with torch.no_grad():
        for n in grid_sizes:
            zn_hat = rfft2_norm(coupled[n])
            zn_low = torch.cat((zn_hat[..., :16, :16], zn_hat[..., -15:, :16]), dim=-2)
            max_latent_coupling_diff = max(
                max_latent_coupling_diff, float((zn_low - z32_low).abs().max().item())
            )
            f_n = eval_coeffs_on_grid(f_coeffs, n).unsqueeze(1)
            draws_n = fno.sample(f_n, n_draws=3, latent=coupled[n])
            assert draws_n.shape == (2, 3, n, n)
            max_output_mean = max(
                max_output_mean, float(draws_n.mean(dim=(-2, -1)).abs().max().item())
            )

    # Energy score L^2 & H^1 chunk equivalence and float32 gradient check
    U_es = torch.randn((2, 6, 32, 32), generator=gen, dtype=torch.float64, device=device)
    y_es = torch.randn((2, 32, 32), generator=gen, dtype=torch.float64, device=device)
    es_l2_diff = float(
        (
            hilbert_energy_score_l2(U_es, y_es)
            - hilbert_energy_score_l2(U_es, y_es, chunk_pairs=4)
        )
        .abs()
        .max()
        .item()
    )
    es_h1_diff = float(
        (
            hilbert_energy_score_h1(U_es, y_es)
            - hilbert_energy_score_h1(U_es, y_es, chunk_pairs=4)
        )
        .abs()
        .max()
        .item()
    )
    U32 = U_es.to(torch.float32).detach().requires_grad_(True)
    y32 = y_es.to(torch.float32)
    (hilbert_energy_score_l2(U32, y32).mean() + hilbert_energy_score_h1(U32, y32).mean()).backward()
    es_grad_finite = bool(U32.grad is not None and torch.isfinite(U32.grad).all().item())

    passed = (
        max_parseval_rfft < 1e-12
        and max_parseval_fft < 1e-12
        and max_isotropy_diff < 1e-13
        and max_sconv_diff < 1e-12
        and max_latent_coupling_diff < 1e-13
        and max_output_mean < 1e-13
        and es_l2_diff < 1e-13
        and es_h1_diff < 1e-13
        and es_grad_finite
    )
    return {
        "name": "Dynamic-grid FNO, Parseval & isotropy",
        "passed": passed,
        "detail": (
            f"parseval={max_parseval_rfft:.2e}, iso={max_isotropy_diff:.2e}, "
            f"sconv={max_sconv_diff:.2e}, latent={max_latent_coupling_diff:.2e}"
        ),
        "metrics": {
            "max_parseval_rfft": max_parseval_rfft,
            "max_parseval_fft": max_parseval_fft,
            "max_isotropy_diff": max_isotropy_diff,
            "max_sconv_diff": max_sconv_diff,
            "max_latent_coupling_diff": max_latent_coupling_diff,
            "max_output_mean": max_output_mean,
            "es_l2_chunk_diff": es_l2_diff,
            "es_h1_chunk_diff": es_h1_diff,
            "es_grad_finite": es_grad_finite,
        },
    }


def check_3_poisson_mismatch_and_sobolev(seed: int, device: torch.device) -> dict[str, Any]:
    """Check 3: Poisson 3-way mismatch & Sobolev H^{-2} seminorm identity."""
    n = 32
    grid = FourierGrid.create(n=n, dtype=torch.float64, device=device)
    dh = fd5_symbol(grid)

    # Check k = (12, 0) on N = 32: L_k/D_h - 1 approx +62.6%, (D_h/L_k)^2 approx 0.378
    lk_12 = float(grid.xi_sq[12, 0].item())
    dh_12 = float(dh[12, 0].item())
    target_shift_rel = lk_12 / dh_12 - 1.0
    weight_ratio_sq = (dh_12 / lk_12) ** 2
    shift_ok = abs(target_shift_rel - 0.626) < 0.002
    weight_ok = abs(weight_ratio_sq - 0.378) < 0.002

    # Check fd5_hat matches spatial 5-point finite-difference stencil
    gen = torch.Generator(device=device).manual_seed(seed + 21)
    u = torch.randn((4, n, n), generator=gen, dtype=torch.float64, device=device)
    u = u - u.mean(dim=(-2, -1), keepdim=True)
    f = torch.randn((4, n, n), generator=gen, dtype=torch.float64, device=device)
    f = f - f.mean(dim=(-2, -1), keepdim=True)

    h = 1.0 / float(n)
    fd5_spatial = (
        4.0 * u
        - torch.roll(u, 1, dims=-2)
        - torch.roll(u, -1, dims=-2)
        - torch.roll(u, 1, dims=-1)
        - torch.roll(u, -1, dims=-1)
    ) / (h * h) - f
    r_fd5_hat = poisson_residual_hat_by_mode(u, f, grid, residual_mode="fd5")
    r_fd5_spatial = irfft2_norm(r_fd5_hat, n)
    fd5_stencil_err = float(
        (r_fd5_spatial - fd5_spatial).abs().max().item()
        / fd5_spatial.abs().max().clamp_min(1e-12).item()
    )

    # Check target_shifted residual vanishes identically at u_k = f_k / D_h(k)
    f_hat = rfft2_norm(f)
    inv_dh = torch.where(dh > 0.0, 1.0 / dh.clamp_min(1e-30), torch.zeros_like(dh))
    u_fd5_sol = irfft2_norm(f_hat * inv_dh, n)
    r_ts_at_fd5 = poisson_residual_hat_by_mode(u_fd5_sol, f, grid, residual_mode="target_shifted")
    ts_zero_err = float(spectral_l2_sq(r_ts_at_fd5, grid).max().item())

    # Check inhomogeneous H^{-2} squared weight >= (4*pi^2 / (1 + 4*pi^2))^2 ~ 0.9512 for all k != 0
    nonzero = ~grid.mask_dc
    ratio_sq_grid = (grid.xi_sq[nonzero] / (1.0 + grid.xi_sq[nonzero])).pow(2)
    min_h2_weight = float(ratio_sq_grid.min().item())
    max_h2_weight = float(ratio_sq_grid.max().item())
    theory_min = (4.0 * math.pi ** 2 / (1.0 + 4.0 * math.pi ** 2)) ** 2

    u_star = irfft2_norm(grid.inv_xi_sq * f_hat, n)
    r_exact_hat = poisson_residual_hat_by_mode(u, f, grid, residual_mode="exact")
    pr_hat = apply_sobolev_filter_hat(r_exact_hat, grid, s=2.0)
    pr_norm_sq = spectral_l2_sq(pr_hat, grid)
    err_norm_sq = spatial_l2_sq(u - u_star)
    seminorm_ratios = pr_norm_sq / err_norm_sq
    min_seminorm_ratio = float(seminorm_ratios.min().item())
    max_seminorm_ratio = float(seminorm_ratios.max().item())

    # Check sobolev_scale_match exactness at xi_ref
    xi_ref = 14.37
    lam_raw = 2.5e-4
    lam_h = sobolev_scale_match(lam_raw, xi_ref, s=2.0)
    matched_modal_weight = lam_h * ((1.0 + xi_ref ** 2) ** -2.0)
    scale_match_rel_err = abs(matched_modal_weight - lam_raw) / lam_raw

    passed = (
        shift_ok
        and weight_ok
        and fd5_stencil_err < 1e-12
        and ts_zero_err < 1e-22
        and abs(min_h2_weight - theory_min) < 1e-14
        and min_h2_weight > 0.9512
        and max_h2_weight <= 1.0 + 1e-15
        and min_seminorm_ratio >= theory_min - 1e-12
        and max_seminorm_ratio <= 1.0 + 1e-12
        and scale_match_rel_err < 1e-15
    )
    return {
        "name": "Poisson 3-way mismatch & H^{-2} seminorm",
        "passed": passed,
        "detail": (
            f"k=(12,0): shift={target_shift_rel*100:+.2f}%, wt_ratio={weight_ratio_sq:.4f}; "
            f"fd5_err={fd5_stencil_err:.2e}; H^-2_min={min_h2_weight:.5f}"
        ),
        "metrics": {
            "target_shift_rel_k12": target_shift_rel,
            "weight_ratio_sq_k12": weight_ratio_sq,
            "fd5_stencil_rel_err": fd5_stencil_err,
            "target_shifted_zero_err": ts_zero_err,
            "min_h2_weight": min_h2_weight,
            "theory_min_h2_weight": theory_min,
            "min_seminorm_ratio": min_seminorm_ratio,
            "max_seminorm_ratio": max_seminorm_ratio,
            "scale_match_rel_err": scale_match_rel_err,
        },
    }


def check_4_prop3_loewner(seed: int, device: torch.device) -> dict[str, Any]:
    """Check 4: Proposition 3 fixed-feature matrix Loewner bound on frozen Part2FNO."""
    torch.manual_seed(seed + 31)
    model = Part2FNO(
        in_channels=1,
        width=16,
        n_layers=2,
        modes=12,
        proj_width=24,
        use_latent=True,
        dropout_mode="dropout2d",
        dropout_p=0.1,
        dtype=torch.float64,
        device=device,
    )
    model.eval()

    gen = torch.Generator(device=device).manual_seed(seed + 32)
    grid32 = FourierGrid.create(n=32, dtype=torch.float64, device=device)

    f_train_coeffs = sample_log_permeability_coeffs(
        (20,), max_k=12, dtype=torch.float64, device=device, generator=gen
    )
    f_train = eval_coeffs_on_grid(f_train_coeffs, 32)
    u_train = irfft2_norm(grid32.inv_xi_sq * rfft2_norm(f_train), 32)
    x_train = f_train.unsqueeze(1)

    # Verify extract_features(..., center_spatial_mean=True) reproduces forward_deterministic
    with torch.no_grad():
        phi_train = model.extract_features(x_train, center_spatial_mean=True)
        w_readout = model.proj2.weight[0, :, 0, 0]
        u_from_phi = torch.einsum("c,bchw->bhw", w_readout, phi_train)
        u_det = model.forward_deterministic(x_train)
        feature_match_err = float((u_from_phi - u_det).abs().max().item())

        # Build test features at 32^2 and 64^2
        f_test_coeffs = sample_log_permeability_coeffs(
            (6,), max_k=12, dtype=torch.float64, device=device, generator=gen
        )
        phi_test_32 = model.extract_features(
            eval_coeffs_on_grid(f_test_coeffs, 32).unsqueeze(1), center_spatial_mean=True
        )
        phi_test_64 = model.extract_features(
            eval_coeffs_on_grid(f_test_coeffs, 64).unsqueeze(1), center_spatial_mean=True
        )

    data_stats = accumulate_data_stats(phi_train, u_train, center_spatial_mean=True)
    op_poisson = make_spectral_poisson_operator(grid32)
    f_train_hat = rfft2_norm(f_train)

    phys_raw = accumulate_physics_stats(
        phi_train, f_train_hat, op_poisson, grid32, sobolev_s=0.0, center_spatial_mean=True
    )
    phys_h2 = accumulate_physics_stats(
        phi_train, f_train_hat, op_poisson, grid32, sobolev_s=2.0, center_spatial_mean=True
    )

    alpha, sigma_d = 1e-2, 0.2
    post_raw = fit_llla_posterior(data_stats, alpha, sigma_d, phys_stats=phys_raw, lam=1e-4)
    post_h2 = fit_llla_posterior(data_stats, alpha, sigma_d, phys_stats=phys_h2, lam=1e-1)

    loewner_raw_32 = check_loewner_bound(post_raw.A_d, post_raw.B, Phi_test=phi_test_32)
    loewner_raw_64 = check_loewner_bound(post_raw.A_d, post_raw.B, Phi_test=phi_test_64)
    loewner_h2_32 = check_loewner_bound(post_h2.A_d, post_h2.B, Phi_test=phi_test_32)
    loewner_h2_64 = check_loewner_bound(post_h2.A_d, post_h2.B, Phi_test=phi_test_64)

    passed = (
        feature_match_err < 1e-13
        and loewner_raw_32["passed"]
        and loewner_raw_64["passed"]
        and loewner_h2_32["passed"]
        and loewner_h2_64["passed"]
    )
    return {
        "name": "Prop 3 LLLA feature match & Loewner bound",
        "passed": passed,
        "detail": (
            f"feat_err={feature_match_err:.2e}, "
            f"min_eig(raw)={loewner_raw_32['min_eig_Sigma_diff']:.2e}, "
            f"min_eig(H^-2)={loewner_h2_32['min_eig_Sigma_diff']:.2e}"
        ),
        "metrics": {
            "feature_match_err": feature_match_err,
            "loewner_raw_32": loewner_raw_32,
            "loewner_raw_64": loewner_raw_64,
            "loewner_h2_32": loewner_h2_32,
            "loewner_h2_64": loewner_h2_64,
        },
    }


def check_5_darcy_operator_and_convergence(
    seed: int, device: torch.device, fast: bool
) -> dict[str, Any]:
    """Check 5: Darcy self-adjointness, 3/2-rule dealiasing, manufactured exact solve & PCG convergence."""
    gen = torch.Generator(device=device).manual_seed(seed + 41)
    n = 32
    grid32 = FourierGrid.create(n=n, dtype=torch.float64, device=device)

    # (a) Self-adjointness and positivity: <L_a u, v> == <u, L_a v> and <L_a u, u> > 0
    g_c = sample_log_permeability_coeffs((4,), max_k=8, dtype=torch.float64, device=device, generator=gen)
    a = torch.exp(eval_coeffs_on_grid(g_c, n))
    u = torch.randn((4, n, n), generator=gen, dtype=torch.float64, device=device)
    v = torch.randn((4, n, n), generator=gen, dtype=torch.float64, device=device)
    u = u - u.mean(dim=(-2, -1), keepdim=True)
    v = v - v.mean(dim=(-2, -1), keepdim=True)

    Lu = apply_darcy_operator(u, a, grid=grid32)
    Lv = apply_darcy_operator(v, a, grid=grid32)
    ip_uv = (Lu * v).mean(dim=(-2, -1))
    ip_vu = (u * Lv).mean(dim=(-2, -1))
    self_adj_rel = float(((ip_uv - ip_vu).abs() / ip_uv.abs().clamp_min(1e-12)).max().item())
    min_energy = float((Lu * u).mean(dim=(-2, -1)).min().item())

    # (b) 3/2-rule dealiasing exactness vs 2N exact convolution for modes < N/2
    c1 = sample_log_permeability_coeffs((2,), max_k=14, dtype=torch.float64, device=device, generator=gen)
    c2 = sample_log_permeability_coeffs((2,), max_k=14, dtype=torch.float64, device=device, generator=gen)
    p_dealiased = dealiased_product(eval_coeffs_on_grid(c1, n), eval_coeffs_on_grid(c2, n))
    p_fine_exact = eval_coeffs_on_grid(c1, 2 * n) * eval_coeffs_on_grid(c2, 2 * n)
    # Compare strictly resolved modes |k| < n/2
    h_deal = rfft2_norm(p_dealiased)
    h_fine = rfft2_norm(p_fine_exact)
    half = n // 2
    diff_pos = (h_deal[:, :half, :half] - h_fine[:, :half, :half]).abs().max()
    diff_neg = (h_deal[:, n - (half - 1) :, :half] - h_fine[:, 2 * n - (half - 1) :, :half]).abs().max()
    dealias_err = float(torch.maximum(diff_pos, diff_neg).item())

    # (c) Manufactured exact periodic Darcy solution
    X, Y = grid32.spatial_coords()
    two_pi = 2.0 * math.pi
    a_mfg = 2.0 + 0.5 * torch.cos(two_pi * X) + 0.4 * torch.sin(two_pi * Y)
    ax_mfg = -math.pi * torch.sin(two_pi * X)
    ay_mfg = 0.8 * math.pi * torch.cos(two_pi * Y)

    u_mfg = torch.sin(two_pi * X) * torch.cos(two_pi * Y) + 0.3 * torch.cos(
        4.0 * math.pi * X - two_pi * Y
    )
    ux_mfg = two_pi * torch.cos(two_pi * X) * torch.cos(two_pi * Y) - 1.2 * math.pi * torch.sin(
        4.0 * math.pi * X - two_pi * Y
    )
    uy_mfg = -two_pi * torch.sin(two_pi * X) * torch.sin(two_pi * Y) + 0.6 * math.pi * torch.sin(
        4.0 * math.pi * X - two_pi * Y
    )
    uxx_mfg = -4.0 * (math.pi ** 2) * torch.sin(two_pi * X) * torch.cos(
        two_pi * Y
    ) - 4.8 * (math.pi ** 2) * torch.cos(4.0 * math.pi * X - two_pi * Y)
    uyy_mfg = -4.0 * (math.pi ** 2) * torch.sin(two_pi * X) * torch.cos(
        two_pi * Y
    ) - 1.2 * (math.pi ** 2) * torch.cos(4.0 * math.pi * X - two_pi * Y)
    f_mfg = -(ax_mfg * ux_mfg + ay_mfg * uy_mfg + a_mfg * (uxx_mfg + uyy_mfg))

    u_sol, mfg_info = solve_periodic_darcy(a_mfg, f_mfg, tol=1e-12)
    mfg_rel_l2 = float((spatial_l2_norm(u_sol - u_mfg) / spatial_l2_norm(u_mfg)).item())

    # (d) Reference vs fine grid PCG convergence & coarse 32^2 projected residual
    n_ref, n_fine, n_samples = (64, 128, 2) if fast else (256, 512, 4)
    conv = verify_darcy_convergence(
        n_ref=n_ref,
        n_fine=n_fine,
        n_samples=n_samples,
        seed=seed + 42,
        coarse_n=32,
        K=12,
        tol=1e-10,
        device=device,
    )
    conv_tol = 2e-2 if fast else 5e-4
    passed = (
        self_adj_rel < 1e-13
        and min_energy > 0.0
        and dealias_err < 1e-13
        and mfg_info["converged"]
        and mfg_rel_l2 < 1e-11
        and conv["solver_info_ref"]["converged"]
        and conv["solver_info_fine"]["converged"]
        and conv["rel_l2_max"] < conv_tol
    )
    return {
        "name": f"Darcy self-adj, 3/2-rule & PCG ({n_ref} vs {n_fine})",
        "passed": passed,
        "detail": (
            f"self_adj={self_adj_rel:.2e}, dealias={dealias_err:.2e}, "
            f"mfg={mfg_rel_l2:.2e}, rel_L2({n_ref}/{n_fine})={conv['rel_l2_max']:.2e}, "
            f"coarse32_res={conv['coarse_projected_residual_mean']:.3f}"
        ),
        "metrics": {
            "self_adj_rel": self_adj_rel,
            "min_energy": min_energy,
            "dealias_err": dealias_err,
            "mfg_rel_l2": mfg_rel_l2,
            "convergence": conv,
        },
    }


def check_6_band_measurability(
    seed: int,
    device: torch.device,
    fast: bool,
    darcy_solver_floor: dict[str, float] | None,
) -> dict[str, Any]:
    """Check 6: Stage 0 band measurability gate (§2.2) on Poisson and Darcy."""
    n_ref = 64 if fast else 256
    grids = (32, 64) if fast else (32, 64, 128, 256)
    n_train = 4 if fast else 8
    n_eval = 4 if fast else 16
    n_other = 1 if fast else 4

    p_ds = build_part2_poisson_splits(
        Part2PoissonConfig(
            n_train=n_train,
            n_unlabeled=0,
            n_val=n_eval,
            n_cal=n_other,
            n_test=n_other,
            n_test_fine=n_eval,
            n_ref=n_ref,
            grids=grids,
            phys_grid_regime_b=min(128, n_ref),
        ),
        seed=seed + 51,
        device=device,
    )
    d_ds = build_part2_darcy_splits(
        Part2DarcyConfig(
            n_train=n_train,
            n_unlabeled=0,
            n_val=n_eval,
            n_cal=n_other,
            n_test=n_other,
            n_test_fine=n_eval,
            n_ref=n_ref,
            grids=grids,
            phys_grid_regime_b=min(128, n_ref),
            solver_batch_size=8,
        ),
        seed=seed + 52,
        device=device,
    )

    p_bl = p_ds["measurability"]["bandlimited_val"]
    p_fine = p_ds["measurability"]["fine_test"]

    # Re-check Darcy measurability with actual measured solver floor from Check 5 (if available)
    grid_ref = FourierGrid.create(n=n_ref, dtype=torch.float64, device=device)
    floor_arg = darcy_solver_floor if darcy_solver_floor is not None else 1e-20
    d_std = check_band_measurability(
        d_ds["val"][n_ref]["u"], solver_floor_by_band=floor_arg, K=12, grid=grid_ref
    )
    d_fine = check_band_measurability(
        d_ds["test_fine"][n_ref]["u"], solver_floor_by_band=floor_arg, K=12, grid=grid_ref
    )

    p_bl_ok = p_bl["bands"]["band1"]["passes"] and p_bl["bands"]["band2"]["passes"]
    p_fine_ok = p_fine["all_available_pass"] and set(p_fine["passing_bands"]) == {
        "band1",
        "band2",
        "band3",
    }
    d_std_ok = d_std["all_available_pass"] and set(d_std["passing_bands"]) == {
        "band1",
        "band2",
        "band3",
    }
    d_fine_ok = d_fine["all_available_pass"] and set(d_fine["passing_bands"]) == {
        "band1",
        "band2",
        "band3",
    }

    passed = p_bl_ok and p_fine_ok and d_std_ok and d_fine_ok
    return {
        "name": "Band measurability gate (§2.2)",
        "passed": passed,
        "detail": (
            f"Poisson(BL)={p_bl['passing_bands']}, Poisson(fine)={p_fine['passing_bands']}, "
            f"Darcy(std)={d_std['passing_bands']}, Darcy(fine)={d_fine['passing_bands']}"
        ),
        "metrics": {
            "poisson_bandlimited": p_bl,
            "poisson_fine": p_fine,
            "darcy_standard": d_std,
            "darcy_fine": d_fine,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast CI mode (64 vs 128 Darcy check and smaller sample counts).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save full JSON verification report.",
    )
    args = parser.parse_args()
    device = resolve_device(args.device)

    print("=" * 94)
    mode_tag = "FAST" if args.fast else "FULL"
    print(f"PINO-Research-Extension v3 · Stage 0 Verification Suite ({mode_tag}, device={device})")
    print("=" * 94)

    t_all = time.perf_counter()
    results: list[dict[str, Any]] = []

    checks = [
        ("1", lambda: check_1_prop1(args.seed)),
        ("2", lambda: check_2_dynamic_grid_and_fourier(args.seed, device)),
        ("3", lambda: check_3_poisson_mismatch_and_sobolev(args.seed, device)),
        ("4", lambda: check_4_prop3_loewner(args.seed, device)),
        ("5", lambda: check_5_darcy_operator_and_convergence(args.seed, device, args.fast)),
    ]

    darcy_floor: dict[str, float] | None = None
    for idx, fn in checks:
        t0 = time.perf_counter()
        res = fn()
        res["seconds"] = time.perf_counter() - t0
        res["id"] = idx
        results.append(res)
        if idx == "5":
            darcy_floor = res["metrics"]["convergence"]["solver_floor_by_band"]
        status = "PASS" if res["passed"] else "FAIL"
        print(f"[{idx}] {status:<4s} | {res['name']} ({res['seconds']:.2f}s)")
        print(f"       {res['detail']}")

    t0 = time.perf_counter()
    res6 = check_6_band_measurability(args.seed, device, args.fast, darcy_floor)
    res6["seconds"] = time.perf_counter() - t0
    res6["id"] = "6"
    results.append(res6)
    status6 = "PASS" if res6["passed"] else "FAIL"
    print(f"[6] {status6:<4s} | {res6['name']} ({res6['seconds']:.2f}s)")
    print(f"       {res6['detail']}")

    total_sec = time.perf_counter() - t_all
    all_passed = all(r["passed"] for r in results)

    print("\n" + "-" * 94)
    print(f"{'#':<4s} {'Status':<8s} {'Time':>7s}  {'Check'}")
    print("-" * 94)
    for r in results:
        st = "PASS" if r["passed"] else "FAIL"
        print(f"{r['id']:<4s} {st:<8s} {r['seconds']:6.2f}s  {r['name']}")
    print("-" * 94)
    overall = "ALL STAGE 0 CHECKS PASSED" if all_passed else "STAGE 0 VERIFICATION FAILED"
    print(f"{overall} in {total_sec:.2f}s")
    print("=" * 94)

    if args.json_out is not None:
        dump_json(
            args.json_out,
            {
                "mode": mode_tag,
                "seed": args.seed,
                "device": str(device),
                "all_passed": all_passed,
                "total_seconds": total_sec,
                "checks": results,
            },
        )
        print(f"Saved report to {args.json_out}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
