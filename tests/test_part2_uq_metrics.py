"""Comprehensive pytest suite for Wave 1C Part II UQ and metrics modules:
- uq_pino.llla (Propositions 1 & 3, marginal likelihood, analytic moments, Loewner bound)
- uq_pino.conformal (split conformal quantile, Millard et al., adapted Stent & Boulle)
- uq_pino.part2_metrics (spectral bands, per-input diagnostics, decision rules, paired bootstrap)
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from uq_pino.conformal import (
    calibrate_millard,
    calibrate_stent_boulle,
    compare_millard_transfer,
    compare_stent_boulle_transfer,
    evaluate_millard,
    evaluate_stent_boulle,
    fit_millard_resolution_regression,
    local_scale_with_floor,
    millard_scores,
    split_conformal_quantile,
    stent_boulle_scores,
)
from uq_pino.fourier import FourierGrid, irfft2_norm, rfft2_norm, spatial_l2_norm, spatial_l2_sq
from uq_pino.llla import (
    accumulate_data_stats,
    accumulate_physics_stats,
    center_features,
    check_expressivity,
    check_loewner_bound,
    fd5_poisson_symbol,
    fit_data_only_marginal_likelihood,
    fit_llla_posterior,
    make_fd5_poisson_operator,
    make_spectral_poisson_operator,
    make_target_shifted_poisson_forcing,
    match_sobolev_lambda,
    predict_llla_moments,
    prop1_scalar_update,
    sample_llla_draws,
    sobolev_filter_weights,
    sweep_llla_variants,
    verify_prop1_identities,
)
from uq_pino.part2_metrics import (
    NYQUIST_BOUNDARIES,
    check_band_measurability,
    classify_overconfidence_shift,
    common_mode_mask,
    compute_per_input_band_metrics,
    hilbert_energy_score,
    modal_interval_coverage,
    paired_bootstrap_band_comparison,
    part2_band_masks,
    safe_band_ratio,
    spectral_h1_sq,
    spread_binned_reliability,
    summarize_across_seeds,
)


# ===========================================================================
# 1. Proposition 1 & Proposition 3 (llla.py)
# ===========================================================================


def test_prop1_verify_identities() -> None:
    report = verify_prop1_identities()
    assert report["passed"] is True
    assert report["exact_physics"]["passed"] is True
    assert report["persistent_mismatch"]["passed"] is True
    assert report["multivariate_gaussian"]["passed"] is True
    assert report["multivariate_gaussian"]["loewner_min_eig"] >= -1e-12
    assert report["multivariate_gaussian"]["completion_of_square_max_spread"] < 1e-11
    assert report["multivariate_gaussian"]["woodbury_max_err"] < 1e-12


def test_prop1_scalar_vectorized_types_and_validation() -> None:
    # Scalar real
    res_s = prop1_scalar_update(m0=1.5, v0=0.5, L_k=2.0, f_k=2.0, u_star=1.0, lam=0.5)
    # t_k = 1.0, delta_k = 0.0, q = 0.5 * 0.5 * 4 = 1.0, v_lam = 0.25, m_lam = 1.25
    assert math.isclose(res_s.t_k, 1.0, abs_tol=1e-15)
    assert math.isclose(res_s.q, 1.0, abs_tol=1e-15)
    assert math.isclose(res_s.v_lam, 0.25, abs_tol=1e-15)
    assert math.isclose(res_s.m_lam, 1.25, abs_tol=1e-15)
    assert math.isclose(res_s.r_lam, 0.25, abs_tol=1e-15)
    assert math.isclose(res_s.r_lam / res_s.r0, 0.5, abs_tol=1e-15)

    # Scalar complex
    res_c = prop1_scalar_update(
        m0=1.0 + 0.5j, v0=0.4, L_k=3.0, f_k=3.0 * (0.5 - 0.2j), u_star=0.5 - 0.2j, lam=1.0
    )
    assert math.isclose(res_c.q, 3.6, abs_tol=1e-14)
    assert math.isclose(res_c.r_lam / res_c.r0, 1.0 / 4.6, abs_tol=1e-14)

    # Vectorized numpy arrays across (K, Lambda)
    L_np = np.array([1.0, 4.0, 16.0])[:, None]
    lam_np = np.array([0.0, 0.1, 1.0, 10.0])[None, :]
    res_np = prop1_scalar_update(1.2, 0.3, L_np, L_np * 1.1, 1.0, lam_np)
    assert isinstance(res_np.r_lam, np.ndarray)
    assert res_np.r_lam.shape == (3, 4)

    # Vectorized torch tensors across (K, Lambda)
    L_t = torch.tensor([1.0, 4.0, 16.0], dtype=torch.float64)[:, None]
    lam_t = torch.tensor([0.0, 0.1, 1.0, 10.0], dtype=torch.float64)[None, :]
    res_t = prop1_scalar_update(1.2, 0.3, L_t, L_t * 1.1, 1.0, lam_t)
    assert isinstance(res_t.r_lam, torch.Tensor)
    assert res_t.r_lam.shape == (3, 4)
    assert np.allclose(res_np.r_lam, res_t.r_lam.numpy(), atol=1e-14, rtol=1e-14)

    # Input validation
    with pytest.raises(ValueError):
        prop1_scalar_update(0.0, 0.0, 1.0, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        prop1_scalar_update(0.0, 1.0, 1.0, 1.0, 1.0, -0.1)
    with pytest.raises(ValueError):
        prop1_scalar_update(0.0, 1.0, 0.0, 1.0, 1.0, 1.0)


def test_llla_center_features_parseval_and_chunking() -> None:
    grid = FourierGrid.create(n=32, dtype=torch.float64)
    gen = torch.Generator().manual_seed(11)
    N, d = 12, 8
    Phi = torch.randn((N, d, 32, 32), generator=gen, dtype=torch.float64) + 3.5
    u = torch.randn((N, 32, 32), generator=gen, dtype=torch.float64)
    u = u - u.mean(dim=(-2, -1), keepdim=True)

    Phi_c = center_features(Phi, center_spatial_mean=True)
    assert float(Phi_c.mean(dim=(-2, -1)).abs().max().item()) < 1e-14

    stats_full = accumulate_data_stats(Phi, u, center_spatial_mean=True)
    stats_chunk = accumulate_data_stats(Phi, u, center_spatial_mean=True, batch_size=5)
    assert torch.allclose(stats_full.G_d, stats_chunk.G_d, atol=1e-13, rtol=1e-13)
    assert torch.allclose(stats_full.h_d, stats_chunk.h_d, atol=1e-13, rtol=1e-13)
    assert math.isclose(stats_full.y_sq_mean, stats_chunk.y_sq_mean, rel_tol=1e-13)

    # Parseval check: spatial G_d & h_d == Fourier-space Hermitian-weighted G_p & h_p with L = I, s = 0
    ident_op = lambda phi_b, _meta: rfft2_norm(phi_b)
    stats_fourier = accumulate_physics_stats(
        Phi, rfft2_norm(u), ident_op, grid, sobolev_s=0.0, center_spatial_mean=True
    )
    assert torch.allclose(stats_full.G_d, stats_fourier.G_p, atol=1e-13, rtol=1e-13)
    assert torch.allclose(stats_full.h_d, stats_fourier.h_p, atol=1e-13, rtol=1e-13)
    assert math.isclose(stats_full.y_sq_mean, stats_fourier.f_sq_mean, rel_tol=1e-13)


def test_llla_physics_operators_fd5_shift_and_sobolev() -> None:
    grid = FourierGrid.create(n=32, dtype=torch.float64)

    # Section 4.1 Guardrail 4 check at k = (12, 0) on 32^2:
    # L_k / D_h - 1 = +62.6%, (D_h / L_k)^2 = 0.378
    dh = fd5_poisson_symbol(grid)
    L_12 = float(grid.xi_sq[12, 0].item())
    D_12 = float(dh[12, 0].item())
    assert abs((L_12 / D_12 - 1.0) - 0.626) < 0.002
    assert abs((D_12 / L_12) ** 2 - 0.378) < 0.002

    # Section 3 Sobolev lower bound on unit-torus Poisson: (4*pi^2 / (1 + 4*pi^2))^2 >= 0.9512
    P2 = sobolev_filter_weights(grid, s=2.0)
    nonzero = ~grid.mask_dc
    rel_weight = (P2[nonzero] * grid.xi_sq[nonzero]).pow(2)
    assert float(rel_weight.min().item()) >= 0.9512

    # Target-shifted forcing matches L_k * (f_k / D_h(k))
    gen = torch.Generator().manual_seed(22)
    f = torch.randn((6, 32, 32), generator=gen, dtype=torch.float64)
    f = f - f.mean(dim=(-2, -1), keepdim=True)
    f_hat = rfft2_norm(f)
    f_eff = make_target_shifted_poisson_forcing(f_hat, grid)
    assert abs(complex(f_eff[0, 0, 0].item())) == 0.0
    assert torch.allclose(f_eff[:, 12, 0], f_hat[:, 12, 0] * (L_12 / D_12), atol=1e-13)

    # Compare spectral, FD5, and custom meta-dependent operator accumulation (PSD check)
    Phi = torch.randn((6, 5, 32, 32), generator=gen, dtype=torch.float64)
    p_spec = accumulate_physics_stats(
        Phi, f_hat, make_spectral_poisson_operator(grid), grid, sobolev_s=0.0
    )
    p_h2 = accumulate_physics_stats(
        Phi, f_hat, make_spectral_poisson_operator(grid), grid, sobolev_s=2.0
    )
    p_fd5 = accumulate_physics_stats(
        Phi, f_hat, make_fd5_poisson_operator(grid), grid, sobolev_s=0.0
    )
    for st in (p_spec, p_h2, p_fd5):
        eigs = torch.linalg.eigvalsh(st.G_p)
        assert float(eigs.min().item()) >= -1e-12
    # Sobolev s=2 strictly damps operator norm relative to raw L2
    assert float(torch.trace(p_h2.G_p).item()) < float(torch.trace(p_spec.G_p).item())

    # Custom operator with per-sample meta slicing
    scales = torch.tensor([1.0, 2.0, 0.5, 1.5, 0.8, 1.2], dtype=torch.float64)

    def scaled_lap_op(phi_b: torch.Tensor, meta_b: torch.Tensor) -> torch.Tensor:
        return meta_b.view(-1, 1, 1, 1) * grid.xi_sq * rfft2_norm(phi_b)

    p_meta_full = accumulate_physics_stats(Phi, f_hat, scaled_lap_op, grid, meta=scales)
    p_meta_chunk = accumulate_physics_stats(
        Phi, f_hat, scaled_lap_op, grid, meta=scales, batch_size=2
    )
    assert torch.allclose(p_meta_full.G_p, p_meta_chunk.G_p, atol=1e-13, rtol=1e-13)
    assert torch.allclose(p_meta_full.h_p, p_meta_chunk.h_p, atol=1e-13, rtol=1e-13)


def test_llla_marginal_likelihood_and_mackay_optimality() -> None:
    gen = torch.Generator().manual_seed(33)
    n_train, d = 120, 10
    Phi = torch.randn((n_train, d, 16, 16), generator=gen, dtype=torch.float64)
    Phi_c = center_features(Phi, center_spatial_mean=True)

    # True weights from N(0, 1/alpha_true * I) and noise
    w_true = torch.randn((d,), generator=gen, dtype=torch.float64) * 0.7
    noise = torch.randn((n_train, 16, 16), generator=gen, dtype=torch.float64) * 0.35
    noise = noise - noise.mean(dim=(-2, -1), keepdim=True)
    u = torch.einsum("j,bjxy->bxy", w_true, Phi_c) + noise

    data_stats = accumulate_data_stats(Phi, u, center_spatial_mean=True)
    alpha, sigma_d, info = fit_data_only_marginal_likelihood(
        data_stats.G_d, data_stats.h_d, data_stats.y_sq_mean, n_eff=float(n_train)
    )
    assert alpha > 0.0 and math.isfinite(alpha)
    assert sigma_d > 0.0 and math.isfinite(sigma_d)
    assert info["converged"] is True
    assert info["grad_norm"] < 1e-8

    # Check MacKay fixed-point identities at interior optimum:
    # alpha * ||w_d||^2 == gamma_eff, and (1/sigma_d^2) * rss == n_eff - gamma_eff
    assert abs(alpha * info["w_norm_sq"] - info["gamma_eff"]) < 1e-6
    assert abs((info["rss"] / (sigma_d ** 2)) - (n_train - info["gamma_eff"])) < 1e-6

    # Also verify noiseless edge case remains finite and strictly positive
    u_clean = torch.einsum("j,bjxy->bxy", w_true, Phi_c)
    stats_clean = accumulate_data_stats(Phi, u_clean, center_spatial_mean=True)
    a_c, s_c, info_c = fit_data_only_marginal_likelihood(
        stats_clean.G_d, stats_clean.h_d, stats_clean.y_sq_mean, n_eff=float(n_train)
    )
    assert a_c > 0.0 and math.isfinite(a_c)
    assert s_c > 0.0 and math.isfinite(s_c)
    assert math.isfinite(info_c["log_marginal_likelihood"])


def test_llla_loewner_parseval_sampling_and_sweep() -> None:
    grid32 = FourierGrid.create(n=32, dtype=torch.float64)
    grid64 = FourierGrid.create(n=64, dtype=torch.float64)
    gen = torch.Generator().manual_seed(44)

    n_train, n_test, d = 32, 6, 8
    # Construct smooth band-limited features so expressivity is high
    Phi_tr = torch.randn((n_train, d, 32, 32), generator=gen, dtype=torch.float64)
    Phi_te32 = torch.randn((n_test, d, 32, 32), generator=gen, dtype=torch.float64)
    Phi_te64 = torch.randn((n_test, d, 64, 64), generator=gen, dtype=torch.float64)

    w_true = torch.randn((d,), generator=gen, dtype=torch.float64)
    u_tr = torch.einsum("j,bjxy->bxy", w_true, center_features(Phi_tr)) + 0.05 * torch.randn(
        (n_train, 32, 32), generator=gen, dtype=torch.float64
    )
    f_tr_hat = grid32.xi_sq * rfft2_norm(u_tr)

    d_stats = accumulate_data_stats(Phi_tr, u_tr, center_spatial_mean=True)
    p_raw = accumulate_physics_stats(
        Phi_tr, f_tr_hat, make_spectral_poisson_operator(grid32), grid32, sobolev_s=0.0
    )
    p_h2 = accumulate_physics_stats(
        Phi_tr, f_tr_hat, make_spectral_poisson_operator(grid32), grid32, sobolev_s=2.0
    )

    xi_ref_sq = (2.0 * math.pi * 4.0) ** 2
    sweep = sweep_llla_variants(
        d_stats, p_raw, p_h2, lambdas_raw=[1e-6, 1e-4], xi_ref_sq=xi_ref_sq, n_eff=float(n_train)
    )
    post_d = sweep["data_only"]
    post_raw = sweep["raw_l2"][1e-4]
    post_h2 = sweep["sobolev"][1e-4]

    # Hyperparameters held strictly fixed across all variants
    assert post_d.alpha == post_raw.alpha == post_h2.alpha
    assert post_d.sigma_d == post_raw.sigma_d == post_h2.sigma_d
    assert math.isclose(post_h2.lam, match_sobolev_lambda(1e-4, xi_ref_sq, s=2.0), rel_tol=1e-14)

    # Loewner bound holds at both 32^2 and 64^2 resolutions!
    loewner32 = check_loewner_bound(post_raw.A_d, post_raw.B, Phi_test=Phi_te32)
    loewner64 = check_loewner_bound(post_h2.A_d, post_h2.B, Phi_test=Phi_te64)
    assert loewner32["passed"] is True
    assert loewner64["passed"] is True
    assert loewner32["max_spatial_var_increase"] <= 1e-12
    assert loewner64["max_modal_var_increase"] <= 1e-12

    # Analytic predictive moments satisfy Parseval: mean_xy(var_u) == sum_k w_k v_k
    pred64 = predict_llla_moments(post_h2, Phi_te64, compute_fourier=True)
    assert pred64.mean_u.shape == (n_test, 64, 64)
    assert pred64.var_u.shape == (n_test, 64, 64)
    assert pred64.v_k is not None
    assert pred64.v_k.shape == (n_test, 64, 33)
    spatial_tot_var = pred64.var_u.mean(dim=(-2, -1))
    spectral_tot_var = (grid64.hermitian_weights * pred64.v_k).sum(dim=(-2, -1))
    assert torch.allclose(spatial_tot_var, spectral_tot_var, atol=1e-13, rtol=1e-13)
    assert float(pred64.mean_u.mean(dim=(-2, -1)).abs().max().item()) < 1e-13

    # Exact Gaussian sampling matches analytic mean & modal variance
    draws = sample_llla_draws(post_d, Phi_te32[:2], n_draws=4000, generator=gen)
    assert draws.shape == (2, 4000, 32, 32)
    pred32 = predict_llla_moments(post_d, Phi_te32[:2], compute_fourier=True)
    emp_mean = draws.mean(dim=1)
    emp_var = draws.var(dim=1, unbiased=True)
    assert float((emp_mean - pred32.mean_u).abs().max().item()) < 0.08
    rel_var_err = float(
        (emp_var.mean(dim=(-2, -1)) - pred32.var_u.mean(dim=(-2, -1))).abs().max().item()
        / pred32.var_u.mean().item()
    )
    assert rel_var_err < 0.06

    # Expressivity check
    expr = check_expressivity(post_d.w_post, Phi_tr, u_tr)
    assert expr["r2_score"] > 0.99
    assert expr["rel_l2_rms"] < 0.1
    assert expr["max_abs_spatial_mean_pred"] < 1e-13


# ===========================================================================
# 2. Conformal Resolution Transfer (conformal.py)
# ===========================================================================


def test_split_conformal_quantile_exact_ranks_and_validation() -> None:
    scores = np.arange(1, 100, dtype=np.float64)  # n_cal = 99
    # k = ceil((99 + 1) * (1 - 0.10)) = ceil(90) = 90 -> 90.0
    assert split_conformal_quantile(scores, alpha=0.10) == 90.0
    # Decimal precision trap check: (99 + 1) * (1 - 0.3) = 70.0 (NOT 71!)
    assert split_conformal_quantile(scores, alpha=0.30) == 70.0
    # Edge where k = n_cal: n_cal = 9, alpha = 0.10 -> ceil(10 * 0.9) = 9
    assert split_conformal_quantile(np.arange(1, 10, dtype=np.float64), alpha=0.10) == 9.0
    # Edge where k > n_cal -> +inf: n_cal = 8, alpha = 0.10 -> ceil(9 * 0.9) = 9 > 8
    assert math.isinf(split_conformal_quantile(np.arange(1, 9, dtype=np.float64), alpha=0.10))

    with pytest.raises(ValueError):
        split_conformal_quantile(scores, alpha=0.0)
    with pytest.raises(ValueError):
        split_conformal_quantile(scores, alpha=1.0)
    with pytest.raises(ValueError):
        split_conformal_quantile(np.array([]), alpha=0.10)
    with pytest.raises(ValueError):
        split_conformal_quantile(np.array([1.0, float("nan")]), alpha=0.10)


def test_millard_exchangeable_coverage_and_regression() -> None:
    # Verify denominator uses predicted norm ||u_mean||_{L2}
    u_mean = torch.full((2, 8, 8), 2.0, dtype=torch.float64)
    u_true = torch.full((2, 8, 8), 3.0, dtype=torch.float64)
    s = millard_scores(u_mean, u_true)
    # ||u_mean - u_true|| = 1.0, ||u_mean|| = 2.0 -> score = 0.5
    assert torch.allclose(s, torch.full((2,), 0.5, dtype=torch.float64), atol=1e-15)

    # Finite-sample exchangeable coverage check averaged over many splits
    gen = torch.Generator().manual_seed(55)
    alpha = 0.10
    n_cal, n_test = 99, 200
    covs = []
    for _ in range(40):
        all_mean = torch.randn((n_cal + n_test, 16, 16), generator=gen, dtype=torch.float64)
        all_true = all_mean + 0.25 * torch.randn(
            (n_cal + n_test, 16, 16), generator=gen, dtype=torch.float64
        )
        cal = calibrate_millard(all_mean[:n_cal], all_true[:n_cal], alpha=alpha)
        ev = evaluate_millard(all_mean[n_cal:], all_true[n_cal:], cal.q_hat)
        covs.append(ev["coverage"])
    mean_cov = float(np.mean(covs))
    # Exact theoretical marginal coverage for continuous scores is ceil(100*0.9)/100 = 0.90
    assert 0.885 <= mean_cov <= 0.925

    # Log-linear resolution regression exact recovery: q(N) = 0.05 * N^0.25
    res_list = [32, 64, 128]
    q_list = [0.05 * (n ** 0.25) for n in res_list]
    reg = fit_millard_resolution_regression(res_list, q_list)
    assert math.isclose(reg["slope"], 0.25, abs_tol=1e-13)
    assert math.isclose(reg["r_squared"], 1.0, abs_tol=1e-13)
    assert math.isclose(reg["predict_quantile"](256), 0.05 * (256 ** 0.25), rel_tol=1e-13)

    # Compare frozen 32^2 vs target recalibration under resolution error growth
    u_m32 = torch.randn((150, 32, 32), generator=gen, dtype=torch.float64)
    u_t32 = u_m32 + 0.1 * torch.randn((150, 32, 32), generator=gen, dtype=torch.float64)
    u_m64_cal = torch.randn((150, 64, 64), generator=gen, dtype=torch.float64)
    u_t64_cal = u_m64_cal + 0.3 * torch.randn((150, 64, 64), generator=gen, dtype=torch.float64)
    u_m64_te = torch.randn((200, 64, 64), generator=gen, dtype=torch.float64)
    u_t64_te = u_m64_te + 0.3 * torch.randn((200, 64, 64), generator=gen, dtype=torch.float64)

    comp = compare_millard_transfer(
        (u_m32, u_t32), (u_m64_cal, u_t64_cal), (u_m64_te, u_t64_te), alpha=0.10
    )
    assert comp["eval_frozen_32"]["coverage"] < 0.5
    assert comp["eval_recalibrated"]["coverage"] >= 0.85


def test_stent_boulle_floor_spatial_quantile_and_exchangeable_coverage() -> None:
    # Variance floor prevents division by zero
    zero_std = torch.zeros((2, 16, 16), dtype=torch.float64)
    scale = local_scale_with_floor(zero_std, sigma_u=2.5, floor_rel=1e-3)
    assert torch.allclose(scale, torch.full((2, 16, 16), 2.5e-3, dtype=torch.float64), atol=1e-16)

    # Spatial quantile guarantees >= (1 - gamma) fraction covered when threshold == score
    gen = torch.Generator().manual_seed(66)
    u_m = torch.randn((5, 16, 16), generator=gen, dtype=torch.float64)
    u_s = torch.rand((5, 16, 16), generator=gen, dtype=torch.float64) * 0.5
    u_t = u_m + torch.randn((5, 16, 16), generator=gen, dtype=torch.float64) * (u_s + 0.1)
    gamma = 0.10
    scores = stent_boulle_scores(u_m, u_s, u_t, sigma_u=1.0, gamma=gamma)
    for i in range(5):
        ev_i = evaluate_stent_boulle(
            u_m[i : i + 1], u_s[i : i + 1], u_t[i : i + 1], q_hat=float(scores[i].item()), sigma_u=1.0, gamma=gamma
        )
        assert ev_i["coverage"] == 1.0
        assert ev_i["mean_spatial_fraction"] >= 1.0 - gamma - 1e-12

    # Exchangeable finite-sample coverage check
    alpha = 0.10
    n_cal, n_test = 99, 200
    covs = []
    for _ in range(30):
        m_all = torch.randn((n_cal + n_test, 16, 16), generator=gen, dtype=torch.float64)
        s_all = 0.2 + 0.3 * torch.rand((n_cal + n_test, 16, 16), generator=gen, dtype=torch.float64)
        t_all = m_all + s_all * torch.randn((n_cal + n_test, 16, 16), generator=gen, dtype=torch.float64)
        cal = calibrate_stent_boulle(
            m_all[:n_cal], s_all[:n_cal], t_all[:n_cal], sigma_u=1.0, alpha=alpha, gamma=gamma
        )
        ev = evaluate_stent_boulle(
            m_all[n_cal:], s_all[n_cal:], t_all[n_cal:], q_hat=cal.q_hat, sigma_u=1.0, gamma=gamma
        )
        covs.append(ev["coverage"])
    assert 0.88 <= float(np.mean(covs)) <= 0.93

    # Transfer comparison: shifted error scale at 64^2 breaks frozen 32^2, recalibration restores it
    m32 = torch.zeros((150, 32, 32), dtype=torch.float64)
    s32 = torch.ones((150, 32, 32), dtype=torch.float64) * 0.2
    t32 = torch.randn((150, 32, 32), generator=gen, dtype=torch.float64) * 0.2

    m64_c = torch.zeros((150, 64, 64), dtype=torch.float64)
    s64_c = torch.ones((150, 64, 64), dtype=torch.float64) * 0.2
    t64_c = torch.randn((150, 64, 64), generator=gen, dtype=torch.float64) * 0.5

    m64_t = torch.zeros((200, 64, 64), dtype=torch.float64)
    s64_t = torch.ones((200, 64, 64), dtype=torch.float64) * 0.2
    t64_t = torch.randn((200, 64, 64), generator=gen, dtype=torch.float64) * 0.5

    comp = compare_stent_boulle_transfer(
        (m32, s32, t32), (m64_c, s64_c, t64_c), (m64_t, s64_t, t64_t), sigma_u=1.0, alpha=0.10, gamma=0.10
    )
    assert comp["eval_frozen_32"]["coverage"] < 0.1
    assert comp["eval_recalibrated"]["coverage"] >= 0.85
    assert comp["band_width_ratio_frozen_over_recal"] < 0.5


# ===========================================================================
# 3. Part II Spectral Bands, Diagnostics, Decision Rules & Bootstrap
# ===========================================================================


def test_part2_band_masks_nyquist_exclusion_and_regime_b() -> None:
    g32 = FourierGrid.create(n=32, dtype=torch.float64)
    g64 = FourierGrid.create(n=64, dtype=torch.float64)
    g128 = FourierGrid.create(n=128, dtype=torch.float64)
    g256 = FourierGrid.create(n=256, dtype=torch.float64)

    # K = 15 makes Band 2 empty
    m32_k15 = part2_band_masks(g32, K=15)
    assert int(m32_k15["band2"].sum().item()) == 0
    assert int(m32_k15["band3"].sum().item()) == 0

    # K = 12 on 32^2: Band 1 and Band 2 nonempty, Band 3 empty, DC excluded
    m32 = part2_band_masks(g32, K=12)
    assert not bool(m32["band1"][0, 0].item())
    assert int(m32["band1"].sum().item()) > 0
    assert int(m32["band2"].sum().item()) > 0
    assert int(m32["band3"].sum().item()) == 0
    # Full Hermitian weight count of Band 1 (||k||_inf <= 12, excl DC) is (25^2 - 1) = 624
    assert int(g32.hermitian_weights[m32["band1"]].sum().item()) == 25 * 25 - 1
    # Band 2 (13 <= ||k||_inf <= 15) has (31^2 - 25^2) = 336 full-FFT modes
    assert int(g32.hermitian_weights[m32["band2"]].sum().item()) == 31 * 31 - 25 * 25

    # Across all grids, Band 1 and Band 2 select the EXACT same integer mode sets
    for g_hi in (g64, g128, g256):
        m_hi = part2_band_masks(g_hi, K=12, phys_grid_n=128)
        assert int(g_hi.hermitian_weights[m_hi["band1"]].sum().item()) == 25 * 25 - 1
        assert int(g_hi.hermitian_weights[m_hi["band2"]].sum().item()) == 31 * 31 - 25 * 25

        # ALL Nyquist boundaries {16, 32, 64, 128, 256, 512} are excluded from band3
        b3_kinf = g_hi.k_inf[m_hi["band3"]]
        for nyq in NYQUIST_BOUNDARIES:
            assert not bool((b3_kinf == nyq).any().item())
        assert not bool((b3_kinf == g_hi.n // 2).any().item())

        # Regime B split (phys_grid_n = 128 -> boundary 64): disjoint exact partition of band3
        assert not bool((m_hi["band3_phys"] & m_hi["band3_beyond"]).any().item())
        assert torch.equal(m_hi["band3_phys"] | m_hi["band3_beyond"], m_hi["band3"])

    # At 64^2 and 128^2, band3_beyond is empty (since max k_inf < 64); at 256^2 it is nonempty!
    assert int(part2_band_masks(g64, K=12, phys_grid_n=128)["band3_beyond"].sum().item()) == 0
    assert int(part2_band_masks(g128, K=12, phys_grid_n=128)["band3_beyond"].sum().item()) == 0
    assert int(part2_band_masks(g256, K=12, phys_grid_n=128)["band3_beyond"].sum().item()) > 0

    # common_mode_mask selects identical integer (kx, ky) sets across 64^2 and 256^2 for band3
    ma, mb = common_mode_mask(g64, g256, "band3", K=12)
    modes_a = set(zip(g64.KX[ma].tolist(), g64.KY[ma].tolist(), strict=True))
    modes_b = set(zip(g256.KX[mb].tolist(), g256.KY[mb].tolist(), strict=True))
    assert modes_a == modes_b and len(modes_a) > 0

    # Measurability gate (Section 2.2)
    gate_pass_l2 = check_band_measurability(0.01, total_l2_power=1.0, solver_floor=1e-10)
    assert gate_pass_l2["measurable"] is True
    gate_fail_floor = check_band_measurability(0.01, total_l2_power=1.0, solver_floor=1e-5)
    assert gate_fail_floor["measurable"] is False
    gate_pass_h1 = check_band_measurability(
        0.001, total_l2_power=1.0, solver_floor=1e-10, truth_h1_power_band=0.6, total_h1_power=10.0
    )
    assert gate_pass_h1["measurable"] is True


def test_per_input_band_metrics_mc_unbiasedness_h1_es_and_nonpositive() -> None:
    grid = FourierGrid.create(n=64, dtype=torch.float64)
    gen = torch.Generator().manual_seed(77)

    # Verify H1 norm identity: ||cos(2*pi*m*x)||_{H1}^2 = 0.5 * (1 + (2*pi*m)^2)
    X, _ = grid.spatial_coords()
    c3 = torch.cos(2.0 * math.pi * 3.0 * X)
    h1_sq = float(spectral_h1_sq(rfft2_norm(c3), grid).item())
    assert math.isclose(h1_sq, 0.5 * (1.0 + (2.0 * math.pi * 3.0) ** 2), rel_tol=1e-13)

    # Create band-limited truth (||k||_inf <= 15 -> Band 3 truth power == 0!)
    raw_t = torch.randn((40, 64, 64), generator=gen, dtype=torch.float64)
    t_hat = rfft2_norm(raw_t)
    t_hat = t_hat * ((grid.k_inf <= 15) & (~grid.mask_dc))
    u_true = irfft2_norm(t_hat, 64)

    # Case A: Perfect mean (u_mean == u_true) + i.i.d. zero-mean noise draws
    # MC-corrected E_B must have expectation 0 (and produce ~half negative inputs -> counted!)
    M = 8
    noise = torch.randn((40, M, 64, 64), generator=gen, dtype=torch.float64) * 0.2
    u_draws = u_true.unsqueeze(1) + noise

    res = compute_per_input_band_metrics(u_draws, u_true, grid, K=12, phys_grid_n=128)
    b1 = res["bands"]["band1"]
    b3 = res["bands"]["band3"]
    # Band 3 truth power is zero while spurious output power is strictly positive
    assert b3["truth_power_B"] < 1e-26
    assert b3["spurious_power_B"] > 0.0
    # Unbiased MC correction removes the V_B / M bias so E_B_corr << E_B_raw and near 0
    assert abs(b1["E_B_corr"]) < 0.25 * b1["E_B_raw"]
    assert b1["nonpositive_corrected_mode_count"] > 0
    assert b1["nonpositive_corrected_band_count"] > 0

    # Energy scores are finite and proper (zero-bias draws beat shifted draws)
    es_l2_good = res["field"]["mean_es_l2"]
    es_h1_good = res["field"]["mean_es_h1"]
    assert es_l2_good is not None and es_h1_good is not None
    es_l2_bad = float(hilbert_energy_score(u_draws + 1.0, u_true, grid, norm_type="l2").mean().item())
    es_h1_bad = float(hilbert_energy_score(u_draws + c3, u_true, grid, norm_type="h1").mean().item())
    assert es_l2_good < es_l2_bad
    assert es_h1_good < es_h1_bad

    # Case B: Analytic mode matches exact sample limit
    analytic_v_k = res["modal"]["v_hat_k"]
    analytic_mean = u_draws.mean(dim=1)
    res_ana = compute_per_input_band_metrics(
        None, u_true, grid, K=12, phys_grid_n=128, analytic_mean=analytic_mean, analytic_v_k=analytic_v_k
    )
    assert math.isclose(res_ana["bands"]["band1"]["E_B_raw"], b1["E_B_raw"], rel_tol=1e-13)
    assert math.isclose(res_ana["bands"]["band1"]["V_B"], b1["V_B"], rel_tol=1e-13)
    assert res_ana["field"]["es_l2_per_input"] is None


def test_safe_band_ratio_and_overconfidence_decision_rule() -> None:
    # All 4 safe_band_ratio statuses
    r_valid = safe_band_ratio(4.0, 2.0)
    assert r_valid["status"] == "valid"
    assert math.isclose(r_valid["r_B"], 2.0)
    assert math.isclose(r_valid["log_r_B"], math.log(2.0))

    r_pos_zero = safe_band_ratio(1e-2, 0.0)
    assert r_pos_zero["status"] == "pos_error_zero_spread"
    assert math.isinf(r_pos_zero["r_B"]) and r_pos_zero["log_r_B"] is None

    r_zz = safe_band_ratio(0.0, 0.0)
    assert r_zz["status"] == "zero_over_zero"
    assert r_zz["r_B"] is None and r_zz["log_r_B"] is None

    r_neg = safe_band_ratio(-0.05, 0.2)
    assert r_neg["status"] == "nonpositive_error"
    assert r_neg["r_B"] is None and r_neg["log_r_B"] is None

    # Section 2.5 explicit example: (4, 1) -> (1, 0.5) reduces V but improves r from 4 to 2
    ex_imp = classify_overconfidence_shift(4.0, 1.0, 1.0, 0.5, measurable=True)
    assert ex_imp["classification"] == "improved_calibration"
    assert ex_imp["dlog_V"] < 0.0
    assert ex_imp["dlog_r"] < 0.0
    assert ex_imp["delta_abs_log_r"] < 0.0

    # Overshoot from underconfidence that still improves |log r|: (1, 4) -> (1.5, 1)
    # r0 = 0.25 (|log r0| = ln 4), r_lam = 1.5 (|log r_lam| = ln 1.5 < ln 4)
    ex_over = classify_overconfidence_shift(1.0, 4.0, 1.5, 1.0, measurable=True)
    assert ex_over["classification"] == "overshoot_improving"
    assert ex_over["conditions"]["variance_contracted"] is True
    assert ex_over["conditions"]["ratio_increased"] is True
    assert ex_over["conditions"]["overconfident_after_physics"] is True
    assert ex_over["conditions"]["abs_log_ratio_worsened"] is False

    # Net-harmful increasing overconfidence: (1, 1) -> (1, 0.25) and (2, 1) -> (2, 0.5)
    ex_harm1 = classify_overconfidence_shift(1.0, 1.0, 1.0, 0.25, measurable=True)
    assert ex_harm1["classification"] == "net_harmful_overconfidence"
    assert all(ex_harm1["conditions"].values())

    ex_harm2 = classify_overconfidence_shift(2.0, 1.0, 2.0, 0.5, measurable=True)
    assert ex_harm2["classification"] == "net_harmful_overconfidence"

    # Worsening underconfidence: (1, 2) -> (0.5, 4)
    ex_under = classify_overconfidence_shift(1.0, 2.0, 0.5, 4.0, measurable=True)
    assert ex_under["classification"] == "other_worsened"

    # Unmeasurable gate overrides classification
    ex_unm = classify_overconfidence_shift(2.0, 1.0, 2.0, 0.5, measurable=False)
    assert ex_unm["classification"] == "unmeasurable"

    # Nonpositive MC-corrected error leaves undefined logs as None
    ex_undef = classify_overconfidence_shift(-0.1, 1.0, 1.0, 0.5, measurable=True)
    assert ex_undef["classification"] == "undefined"
    assert ex_undef["dlog_E"] is None
    assert ex_undef["dlog_r"] is None
    assert ex_undef["dlog_V"] is not None


def test_distributional_diagnostics_bins_and_modal_coverage() -> None:
    rng = np.random.default_rng(88)
    v = np.exp(rng.normal(0.0, 1.0, size=500))
    e = v * (rng.normal(0.0, 1.0, size=500) ** 2)

    q_bins = spread_binned_reliability(v, e, n_bins=10, binning="quantile")
    assert sum(q_bins["counts"]) == 500
    assert len(q_bins["mean_var"]) == len(q_bins["mean_sq_err"]) == 10

    l_bins = spread_binned_reliability(v, e, n_bins=8, binning="log")
    assert sum(l_bins["counts"]) == 500

    # Modal interval coverage: draw-count support flagging for M = 5 vs M = 64
    grid = FourierGrid.create(n=32, dtype=torch.float64)
    masks = part2_band_masks(grid, K=12)
    gen = torch.Generator().manual_seed(99)
    u_true = torch.randn((30, 32, 32), generator=gen, dtype=torch.float64)
    u_draws_5 = torch.randn((30, 5, 32, 32), generator=gen, dtype=torch.float64)
    u_draws_64 = torch.randn((30, 64, 32, 32), generator=gen, dtype=torch.float64)

    cov5 = modal_interval_coverage(u_draws_5, u_true, grid, masks["band1"], nominal_levels=(0.5, 0.8, 0.9))
    assert cov5["levels"][0.5]["supported"] is True
    assert cov5["levels"][0.8]["supported"] is False
    assert cov5["levels"][0.9]["supported"] is False
    assert cov5["levels"][0.8]["dof"] == 4

    cov64 = modal_interval_coverage(u_draws_64, u_true, grid, masks["band1"], nominal_levels=(0.5, 0.8, 0.9))
    assert all(cov64["levels"][lvl]["supported"] is True for lvl in (0.5, 0.8, 0.9))

    # Analytic Gaussian coverage matches nominal closely when truth ~ N(0, var)
    # For real white noise N(0, 1) on N x N, Re(u_hat_k) ~ N(0, 1 / (2 N^2)) on positive interior modes!
    var_re = torch.full((30, 32, 17), 1.0 / (2.0 * 32 * 32), dtype=torch.float64)
    var_im = torch.full((30, 32, 17), 1.0 / (2.0 * 32 * 32), dtype=torch.float64)
    zero_mean = torch.zeros_like(u_true)
    cov_ana = modal_interval_coverage(
        None,
        u_true,
        grid,
        masks["band1"],
        nominal_levels=(0.5, 0.8, 0.9),
        analytic_mean=zero_mean,
        analytic_var_real=var_re,
        analytic_var_imag=var_im,
    )
    assert abs(cov_ana["levels"][0.5]["coverage_combined"] - 0.5) < 0.03
    assert abs(cov_ana["levels"][0.8]["coverage_combined"] - 0.8) < 0.03
    assert abs(cov_ana["levels"][0.9]["coverage_combined"] - 0.9) < 0.03


def test_paired_bootstrap_reproducibility_decisions_and_seed_summary() -> None:
    rng = np.random.default_rng(123)
    n = 100
    # Shared per-input difficulty factor so pairing dramatically tightens contrasts
    scale = np.exp(rng.normal(0.0, 0.6, size=n))

    # 1. Clear net-harmful overconfidence: (E0, V0) ~ (2, 1) -> (2, 0.4)
    base_harm = {"E": 2.0 * scale, "V": 1.0 * scale}
    phys_harm = {"E": 2.0 * scale * (1.0 + rng.normal(0, 0.02, n)), "V": 0.4 * scale}
    boot1 = paired_bootstrap_band_comparison(base_harm, phys_harm, n_boot=1000, seed=42)
    boot2 = paired_bootstrap_band_comparison(base_harm, phys_harm, n_boot=1000, seed=42)
    assert boot1["decision"] == "net_harmful_overconfidence"
    assert boot1["intervals"]["dlog_V"] == boot2["intervals"]["dlog_V"]
    assert boot1["intervals"]["dlog_r"] == boot2["intervals"]["dlog_r"]
    assert boot1["intervals"]["dlog_V"]["high"] < 0.0
    assert boot1["intervals"]["dlog_r"]["low"] > 0.0
    assert boot1["intervals"]["r_lam"]["low"] > 1.0
    assert boot1["intervals"]["delta_abs_log_r"]["low"] > 0.0

    # 2. Clear improved calibration: (4, 1) -> (1, 0.5)
    base_imp = {"E": 4.0 * scale, "V": 1.0 * scale}
    phys_imp = {"E": 1.0 * scale, "V": 0.5 * scale}
    boot_imp = paired_bootstrap_band_comparison(base_imp, phys_imp, n_boot=500, seed=7)
    assert boot_imp["decision"] == "improved_calibration"

    # 3. Clear overshoot improving: (1, 4) -> (1.5, 1)
    base_ov = {"E": 1.0 * scale, "V": 4.0 * scale}
    phys_ov = {"E": 1.5 * scale, "V": 1.0 * scale}
    boot_ov = paired_bootstrap_band_comparison(base_ov, phys_ov, n_boot=500, seed=7)
    assert boot_ov["decision"] == "overshoot_improving"

    # 4. Inconclusive when CI straddles threshold (r_lam near 1.0)
    base_inc = {"E": 1.0 * scale, "V": 1.2 * scale}
    phys_inc = {"E": (1.0 + rng.normal(0.0, 0.25, n)).clip(0.1) * scale, "V": 1.0 * scale}
    boot_inc = paired_bootstrap_band_comparison(base_inc, phys_inc, n_boot=500, seed=7)
    assert boot_inc["decision"] == "inconclusive"

    # 5. Inconclusive when some resamples have nonpositive MC-corrected E (never drop NaNs!)
    e_noisy = rng.normal(0.01, 0.2, size=n)  # mean ~ 0, many negative bootstrap means
    boot_neg = paired_bootstrap_band_comparison(
        {"E": e_noisy, "V": np.ones(n)},
        {"E": e_noisy, "V": np.full(n, 0.5)},
        n_boot=500,
        seed=7,
    )
    assert boot_neg["decision"] == "inconclusive"
    assert boot_neg["intervals"]["dlog_r"]["n_undefined_resamples"] > 0
    assert boot_neg["intervals"]["dlog_r"]["low"] is None

    # 6. Unmeasurable gate
    boot_unm = paired_bootstrap_band_comparison(
        base_harm, phys_harm, n_boot=200, seed=7, measurable=False
    )
    assert boot_unm["decision"] == "unmeasurable"

    # 7. Between-seed descriptive summary (separate from within-seed bootstrap CIs)
    seed_recs = [
        {"dlog_V": -0.5, "dlog_r": 0.4, "es_l2": 0.10},
        {"dlog_V": -0.6, "dlog_r": 0.5, "es_l2": 0.12},
        {"dlog_V": -0.4, "dlog_r": None, "es_l2": 0.11},
    ]
    summ = summarize_across_seeds(seed_recs)
    assert summ["n_seeds"] == 3
    assert math.isclose(summ["metrics"]["dlog_V"]["mean"], -0.5, abs_tol=1e-15)
    assert math.isclose(summ["metrics"]["dlog_V"]["sd"], 0.1, abs_tol=1e-15)
    assert summ["metrics"]["dlog_r"]["n_valid"] == 2
    assert summ["metrics"]["dlog_r"]["n_missing"] == 1
    assert math.isclose(summ["metrics"]["dlog_r"]["mean"], 0.45, abs_tol=1e-15)
