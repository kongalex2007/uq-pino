"""Unit tests for Part II multi-resolution projections, Darcy solver, and dataset builders."""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="module", autouse=True)
def _single_thread_cpu_fft() -> Iterator[None]:
    """Avoid OpenMP barrier thrashing on small/medium CPU rfft2 loops under WSL."""
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)

from uq_pino.darcy import (
    apply_darcy_operator,
    apply_darcy_operator_hat,
    darcy_residual_hat,
    dealiased_product,
    eval_coeffs_on_grid,
    make_fixed_darcy_cond_forcing,
    make_fixed_darcy_forcing,
    matern_power_grid,
    permeability_diagnostics,
    point_subsample,
    sample_log_permeability_coeffs,
    solve_periodic_darcy,
    spectral_project_rfft2,
    verify_darcy_convergence,
)
from uq_pino.fourier import (
    FourierGrid,
    rfft2_norm,
    spatial_l2_norm,
    spatial_l2_sq,
    spectral_l2_sq,
)
from uq_pino.part2_data import (
    build_part2_darcy_splits,
    build_part2_poisson_splits,
    check_band_measurability,
    empirical_xi_ref,
    load_part2_dataset,
    save_part2_dataset,
)


def _manufactured_darcy_solution(n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form periodic Darcy test: a = 2 + cos(2pi x) + 0.5 sin(2pi y), u = sin(2pi x) cos(2pi y)."""
    grid = FourierGrid.create(n=n, obs_max_k=4, hid_max_k=7, dtype=torch.float64) if n < 32 else FourierGrid.create(n=n, dtype=torch.float64)
    X, Y = grid.spatial_coords()
    two_pi = 2.0 * math.pi
    a = 2.0 + torch.cos(two_pi * X) + 0.5 * torch.sin(two_pi * Y)
    u = torch.sin(two_pi * X) * torch.cos(two_pi * Y)
    f = (
        (4.0 * math.pi ** 2) * (4.0 * torch.sin(two_pi * X) + 1.5 * torch.sin(2.0 * two_pi * X)) * torch.cos(two_pi * Y)
        + (3.0 * math.pi ** 2) * torch.sin(two_pi * X) * torch.sin(2.0 * two_pi * Y)
    )
    return a, u, f


def test_spectral_project_roundtrip_parseval_symmetry_and_aliasing() -> None:
    # Band-limited field (||k||_inf <= 12) round-trips losslessly across 32 <-> 64 <-> 128
    gen = torch.Generator().manual_seed(11)
    coeffs = sample_log_permeability_coeffs((2, 3), max_k=12, dtype=torch.float64, generator=gen)
    f32 = eval_coeffs_on_grid(coeffs, 32)
    f64 = eval_coeffs_on_grid(coeffs, 64)
    f128 = eval_coeffs_on_grid(coeffs, 128)

    assert torch.allclose(spectral_project_rfft2(f32, 64), f64, atol=1e-13, rtol=1e-13)
    assert torch.allclose(spectral_project_rfft2(f128, 32), f32, atol=1e-13, rtol=1e-13)
    assert torch.allclose(spectral_project_rfft2(spectral_project_rfft2(f32, 128), 32), f32, atol=1e-13, rtol=1e-13)

    # Parseval consistency: projected L2 energy equals exact resolved spectral energy on source grid
    raw_64 = torch.randn((4, 64, 64), generator=gen, dtype=torch.float64)
    grid64 = FourierGrid.create(n=64, dtype=torch.float64)
    proj_32 = spectral_project_rfft2(raw_64, 32)
    resolved_mask = grid64.k_inf < 16
    expected_energy = spectral_l2_sq(rfft2_norm(raw_64), grid64, mask=resolved_mask)
    assert torch.allclose(spatial_l2_sq(proj_32), expected_energy, atol=1e-13, rtol=1e-13)

    # Real-field Hermitian symmetry on k_y = 0 and zeroed Nyquist
    proj_hat = rfft2_norm(proj_32)
    pos = torch.arange(1, 16)
    assert torch.allclose(proj_hat[:, 32 - pos, 0], torch.conj(proj_hat[:, pos, 0]), atol=1e-13)
    assert float(proj_hat[:, 16, :].abs().max().item()) < 1e-14
    assert float(proj_hat[:, :, 16].abs().max().item()) < 1e-14

    # Autograd through spectral_project_rfft2
    x = torch.randn((2, 64, 64), dtype=torch.float32, requires_grad=True)
    loss = spectral_project_rfft2(x, 32).pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().max()) > 0.0

    # Aliasing contrast: cos(2pi * 30 * x) on 64^2 has k_x = 30.
    # spectral_project_rfft2 -> 32^2 cleanly eliminates it (0), while point_subsample aliases it to k_x = 2!
    X64, _ = grid64.spatial_coords()
    hi_mode = torch.cos(2.0 * math.pi * 30 * X64)
    anti_aliased = spectral_project_rfft2(hi_mode, 32)
    subsampled = point_subsample(hi_mode, 32, remove_mean=True)
    assert float(spatial_l2_norm(anti_aliased).item()) < 1e-14
    X32, _ = FourierGrid.create(n=32, dtype=torch.float64).spatial_coords()
    aliased_expected = torch.cos(2.0 * math.pi * 2 * X32)
    assert torch.allclose(subsampled, aliased_expected, atol=1e-13)


def test_dealiased_product_exactness_and_gradients() -> None:
    # Two fields band-limited to <= 15 on 32^2: their exact product truncated to < 16 must match
    # fine-grid (128^2) multiplication projected to 32^2 to machine precision!
    gen = torch.Generator().manual_seed(22)
    c_x = sample_log_permeability_coeffs((3,), max_k=15, dtype=torch.float64, generator=gen)
    c_y = sample_log_permeability_coeffs((3,), max_k=15, dtype=torch.float64, generator=gen)
    x32, y32 = eval_coeffs_on_grid(c_x, 32), eval_coeffs_on_grid(c_y, 32)
    x128, y128 = eval_coeffs_on_grid(c_x, 128), eval_coeffs_on_grid(c_y, 128)

    prod_dealiased = dealiased_product(x32, y32)
    prod_exact = spectral_project_rfft2(x128 * y128, 32)
    assert torch.allclose(prod_dealiased, prod_exact, atol=1e-13, rtol=1e-13)

    # Naive pointwise product on 32^2 suffers aliasing error
    naive_err = float(spatial_l2_norm(x32 * y32 - prod_exact).max().item())
    assert naive_err > 1e-3

    # Verify differentiability (float32 and float64) + finite-difference gradient check
    x_g = x32[0].clone().detach().requires_grad_(True)
    y_g = y32[0].clone().detach().requires_grad_(True)
    w = torch.randn((32, 32), generator=gen, dtype=torch.float64)
    val = (dealiased_product(x_g, y_g) * w).sum()
    val.backward()
    assert x_g.grad is not None and y_g.grad is not None
    assert torch.isfinite(x_g.grad).all() and torch.isfinite(y_g.grad).all()

    eps = 1e-6
    direction = torch.randn((32, 32), generator=gen, dtype=torch.float64)
    fd = (
        ((dealiased_product(x32[0] + eps * direction, y32[0]) * w).sum())
        - ((dealiased_product(x32[0] - eps * direction, y32[0]) * w).sum())
    ) / (2.0 * eps)
    ad = (x_g.grad * direction).sum()
    assert math.isclose(float(fd.item()), float(ad.item()), rel_tol=1e-7, abs_tol=1e-9)

    # Float32 dtype preservation
    x32_f = x32.to(torch.float32).requires_grad_(True)
    y32_f = y32.to(torch.float32)
    p32 = dealiased_product(x32_f, y32_f)
    assert p32.dtype == torch.float32
    p32.pow(2).mean().backward()
    assert x32_f.grad is not None and torch.isfinite(x32_f.grad).all()


def test_darcy_operator_manufactured_self_adjoint_spd_and_autograd() -> None:
    # 1. Exactness on manufactured periodic 2D analytic solution
    for n in (16, 32, 64):
        a, u, f_exact = _manufactured_darcy_solution(n)
        Lu = apply_darcy_operator(u, a)
        rel_err = float(spatial_l2_norm(Lu - f_exact) / spatial_l2_norm(f_exact))
        assert rel_err < 1e-12

    # 2. Self-adjointness <L_a u, v> = <u, L_a v> and positive-definiteness on mean-zero interior fields
    gen = torch.Generator().manual_seed(33)
    g_c = sample_log_permeability_coeffs((4,), max_k=8, dtype=torch.float64, generator=gen)
    a = torch.exp(eval_coeffs_on_grid(g_c, 32))
    u = eval_coeffs_on_grid(sample_log_permeability_coeffs((4,), max_k=15, dtype=torch.float64, generator=gen), 32)
    v = eval_coeffs_on_grid(sample_log_permeability_coeffs((4,), max_k=15, dtype=torch.float64, generator=gen), 32)

    grid32 = FourierGrid.create(n=32, dtype=torch.float64)
    Lu = apply_darcy_operator(u, a, grid=grid32)
    Lv = apply_darcy_operator(v, a, grid=grid32)

    lhs = (Lu * v).mean(dim=(-2, -1))
    rhs = (u * Lv).mean(dim=(-2, -1))
    assert torch.allclose(lhs, rhs, atol=1e-12, rtol=1e-12)

    quad = (Lu * u).mean(dim=(-2, -1))
    assert bool((quad > 0.0).all().item())

    # 3. Draw-dimension broadcasting + residual + autograd (float32)
    u_draws = torch.randn((2, 5, 32, 32), generator=gen, dtype=torch.float32, requires_grad=True)
    a_b = a[:2].to(torch.float32)
    f_b = make_fixed_darcy_forcing(32, dtype=torch.float32).unsqueeze(0).expand(2, 32, 32)
    grid32_f = FourierGrid.create(n=32, dtype=torch.float32)
    res_hat = darcy_residual_hat(u_draws, a_b, f_b, grid=grid32_f)
    assert res_hat.shape == (2, 5, 32, 17)
    assert res_hat.dtype == torch.complex64
    assert float(res_hat[..., 0, 0].abs().max().item()) == 0.0
    loss = spectral_l2_sq(res_hat, grid32_f).mean()
    loss.backward()
    assert u_draws.grad is not None and torch.isfinite(u_draws.grad).all()


def test_solve_periodic_darcy_manufactured_and_random() -> None:
    # Manufactured analytic solution recovery to < 1e-11
    a, u_exact, f = _manufactured_darcy_solution(32)
    u_sol, info = solve_periodic_darcy(a, f, tol=1e-12)
    assert info["converged"] is True
    assert info["rel_residual_max"] < 1e-11
    rel_err = float(spatial_l2_norm(u_sol - u_exact) / spatial_l2_norm(u_exact))
    assert rel_err < 1e-11

    # Random batched Matérn permeability with broadcast fixed forcing f
    gen = torch.Generator().manual_seed(44)
    g_c = sample_log_permeability_coeffs((4,), max_k=8, dtype=torch.float64, generator=gen)
    a_batch = torch.exp(eval_coeffs_on_grid(g_c, 64))
    f64 = make_fixed_darcy_forcing(64, dtype=torch.float64)
    u_batch, b_info = solve_periodic_darcy(a_batch, f64, tol=1e-11)
    assert u_batch.shape == (4, 64, 64)
    assert b_info["converged"] is True
    assert b_info["rel_residual_max"] < 1e-10
    assert float(u_batch.mean(dim=(-2, -1)).abs().max().item()) < 1e-14

    # Direct check with darcy_residual_hat
    grid64 = FourierGrid.create(n=64, dtype=torch.float64)
    res_hat = darcy_residual_hat(u_batch, a_batch, f64.unsqueeze(0).expand_as(a_batch), grid=grid64)
    direct_rel = (spectral_l2_sq(res_hat, grid64) / spatial_l2_sq(f64)).sqrt()
    assert float(direct_rel.max().item()) < 1e-10


def test_verify_darcy_convergence_fast_and_256() -> None:
    # Fast convergence check (64 vs 128 with forcing strictly inside 64^2)
    conv_fast = verify_darcy_convergence(
        n_ref=64, n_fine=128, n_samples=2, seed=0, max_k_f=15, tol=1e-11
    )
    assert conv_fast["solver_info_ref"]["converged"] is True
    assert conv_fast["solver_info_fine"]["converged"] is True
    assert conv_fast["rel_l2_max"] < 1e-4
    assert conv_fast["rel_h1_max"] < 1e-3
    # Coarse 32^2 projected residual is strictly positive (unresolved mode closure error)
    assert conv_fast["coarse_projected_residual_mean"] > 1e-3

    # Reference 256^2 vs 512^2 convergence check on 1 sample with full max_k_f=31 forcing
    conv_256 = verify_darcy_convergence(n_ref=256, n_fine=512, n_samples=1, seed=1, tol=1e-10)
    assert conv_256["solver_info_ref"]["converged"] is True
    assert conv_256["solver_info_fine"]["converged"] is True
    assert conv_256["rel_l2_max"] < 1e-9
    assert conv_256["rel_h1_max"] < 1e-8
    assert conv_256["coarse_projected_residual_mean"] > 0.05


def test_matern_same_g_multires_forcing_and_diagnostics() -> None:
    grid64 = FourierGrid.create(n=64, dtype=torch.float64)
    S_g = matern_power_grid(grid64, max_k=8, tau=4.0 * math.pi, alpha=1.75, sigma_g=0.5)
    total_var = float((grid64.hermitian_weights * S_g).sum().item())
    assert math.isclose(total_var, 0.25, rel_tol=1e-13)

    # Same g evaluated at 32, 64, 128, 256 matches exact grid values on shared coarse coordinates
    gen = torch.Generator().manual_seed(55)
    g_coeffs = sample_log_permeability_coeffs((3,), max_k=8, dtype=torch.float64, generator=gen)
    a32 = torch.exp(eval_coeffs_on_grid(g_coeffs, 32))
    a64 = torch.exp(eval_coeffs_on_grid(g_coeffs, 64))
    a256 = torch.exp(eval_coeffs_on_grid(g_coeffs, 256))
    assert torch.allclose(a32, a64[:, ::2, ::2], atol=1e-13, rtol=1e-13)
    assert torch.allclose(a32, a256[:, ::8, ::8], atol=1e-13, rtol=1e-13)

    diag = permeability_diagnostics(a256)
    assert set(diag.keys()) == {"contrast", "a_min", "a_max", "a_mean", "grad_l2", "grad_max"}
    assert bool((diag["contrast"] > 1.0).all().item())
    assert bool((diag["grad_max"] >= diag["grad_l2"]).all().item())
    assert torch.allclose(diag["contrast"], diag["a_max"] / diag["a_min"], atol=1e-14)

    # Fixed forcing determinism, target_rms on 256, exact spectral projection to 32
    f256_a = make_fixed_darcy_forcing(256, seed=202602, target_rms=1.0)
    f256_b = make_fixed_darcy_forcing(256, seed=202602, target_rms=1.0)
    f32 = make_fixed_darcy_forcing(32, seed=202602, target_rms=1.0)
    assert torch.equal(f256_a, f256_b)
    assert math.isclose(float(spatial_l2_norm(f256_a).item()), 1.0, rel_tol=1e-13)
    assert abs(float(f256_a.mean().item())) < 1e-15
    assert torch.allclose(f32, spectral_project_rfft2(f256_a, 32), atol=1e-14)


def test_part2_poisson_splits_and_measurability(tmp_path: Path) -> None:
    ds = build_part2_poisson_splits(
        seed=0,
        n_train=16,
        n_unlabeled=10,
        n_val=8,
        n_cal=6,
        n_test=8,
        n_ref=128,
        grids=(32, 64, 128),
        phys_grid_regime_b=64,
    )
    assert ds["pde"] == "poisson"
    assert ds["sigma_u"] > 0.0
    assert ds["xi_ref"] > 0.0
    assert math.isclose(ds["l_ref_sq"], ds["xi_ref"] ** 4, rel_tol=1e-13)

    # Training 32^2 target RMS is 1.0 by definition
    u_tr = ds["train"][32]["u"]
    f_tr = ds["train"][32]["f"]
    assert math.isclose(float(u_tr.pow(2).mean().sqrt().item()), 1.0, rel_tol=1e-13)

    # Exact Poisson PDE holds on scaled fields across all grids
    for n in (32, 64, 128):
        grid_n = FourierGrid.create(n=n, dtype=torch.float64)
        u_v = ds["val"][n]["u"]
        f_v = ds["val"][n]["f"]
        res = grid_n.xi_sq * rfft2_norm(u_v) - rfft2_norm(f_v)
        rel = (spectral_l2_sq(res, grid_n) / spatial_l2_sq(f_v)).sqrt()
        assert float(rel.max().item()) < 1e-12

    # Same realization kept together across grids
    assert torch.allclose(
        spectral_project_rfft2(ds["test"][128]["u"], 32), ds["test"][32]["u"], atol=1e-13
    )

    # Realization isolation across splits & seeds
    assert not torch.allclose(ds["val"][32]["f"][:6], ds["cal"][32]["f"])
    ds_seed1 = build_part2_poisson_splits(
        seed=1,
        n_train=8,
        n_unlabeled=4,
        n_val=4,
        n_cal=4,
        n_test=4,
        n_ref=128,
        grids=(32, 64),
        phys_grid_regime_b=64,
    )
    assert not torch.allclose(ds["train"][32]["f"][:8], ds_seed1["train"][32]["f"])

    # Unlabeled splits contain forcing only (no reference solves)
    assert set(ds["unlabeled"][32].keys()) == {"f"}
    assert set(ds["unlabeled_fine"][64].keys()) == {"f"}
    assert ds["unlabeled"][32]["f"].shape == (10, 32, 32)
    assert ds["unlabeled_fine"][64]["f"].shape == (10, 64, 64)

    # Measurability gate: band-limited passes Band 1 & Band 2, fails Band 3 (0 truth power);
    # fine-input passes Band 1, Band 2, AND Band 3!
    m_bl = ds["measurability"]["bandlimited_val"]
    assert m_bl["bands"]["band1"]["passes"] is True
    assert m_bl["bands"]["band2"]["passes"] is True
    assert m_bl["bands"]["band3"]["passes"] is False
    assert m_bl["bands"]["band3"]["truth_l2"] < 1e-28

    m_fine = ds["measurability"]["fine_test"]
    assert m_fine["bands"]["band1"]["passes"] is True
    assert m_fine["bands"]["band2"]["passes"] is True
    assert m_fine["bands"]["band3"]["passes"] is True

    # Point-subsample ablation runs cleanly
    ds_sub = build_part2_poisson_splits(
        seed=0,
        n_train=4,
        n_unlabeled=2,
        n_val=4,
        n_cal=2,
        n_test=2,
        n_ref=128,
        grids=(32, 64),
        phys_grid_regime_b=64,
        downsample_mode="point_subsample",
    )
    assert ds_sub["train"][32]["u"].shape == (4, 32, 32)

    # Save / load round-trip
    out_file = tmp_path / "poisson_part2.pt"
    save_part2_dataset(ds, out_file)
    loaded = load_part2_dataset(out_file)
    assert loaded["sigma_u"] == ds["sigma_u"]
    assert torch.equal(loaded["test"][64]["u"], ds["test"][64]["u"])


def test_part2_darcy_splits_and_measurability(tmp_path: Path) -> None:
    ds = build_part2_darcy_splits(
        seed=0,
        n_train=6,
        n_unlabeled=8,
        n_val=4,
        n_cal=4,
        n_test=4,
        n_ref=128,
        grids=(32, 64, 128),
        phys_grid_regime_b=64,
        solver_tol=1e-10,
    )
    assert ds["pde"] == "darcy"
    assert ds["sigma_u"] > 0.0
    assert ds["a_bar"] > 0.0
    assert math.isclose(ds["l_ref"], ds["a_bar"] * (ds["xi_ref"] ** 2), rel_tol=1e-13)
    assert math.isclose(ds["l_ref_sq"], ds["l_ref"] ** 2, rel_tol=1e-13)

    # Training 32^2 target RMS is 1.0
    assert math.isclose(float(ds["train"][32]["u"].pow(2).mean().sqrt().item()), 1.0, rel_tol=1e-13)
    # empirical_xi_ref is strictly scale-invariant
    assert math.isclose(
        empirical_xi_ref(ds["train"][32]["u"]),
        empirical_xi_ref(ds["train"][32]["u"] * 7.5),
        rel_tol=1e-13,
    )

    # Scaled PDE identity L_a (u / sigma_u) = f / sigma_u holds on n_ref (a is NOT divided by sigma_u)
    grid_ref = FourierGrid.create(n=128, dtype=torch.float64)
    a_val = ds["val"][128]["a"]
    u_val = ds["val"][128]["u"]
    f_val = ds["forcing"][128].unsqueeze(0).expand_as(a_val)
    res_hat = darcy_residual_hat(u_val, a_val, f_val, grid=grid_ref)
    rel_res = (spectral_l2_sq(res_hat, grid_ref) / spatial_l2_sq(ds["forcing"][128])).sqrt()
    assert float(rel_res.max().item()) < 1e-9

    # Permeability is dimensionless (mean ~ exp(sigma_g^2 / 2) ~ 1.13, not scaled by 1/sigma_u)
    assert 0.5 < float(a_val.mean().item()) < 2.5

    # Same g realization across grids (a_32 equals a_128 at stride 4)
    assert torch.allclose(ds["test"][32]["a"], ds["test"][128]["a"][:, ::4, ::4], atol=1e-13)
    # Same solution projected across grids
    assert torch.allclose(
        spectral_project_rfft2(ds["test"][128]["u"], 32), ds["test"][32]["u"], atol=1e-13
    )

    # Unlabeled split has permeability only (no u solves), shared across Regime A (32) and B (64)
    assert set(ds["unlabeled"][32].keys()) == {"a"}
    assert set(ds["unlabeled"][64].keys()) == {"a"}
    assert ds["unlabeled"][32]["a"].shape == (8, 32, 32)
    assert ds["unlabeled"][64]["a"].shape == (8, 64, 64)
    assert torch.allclose(ds["unlabeled"][32]["a"], ds["unlabeled"][64]["a"][:, ::2, ::2], atol=1e-13)

    # Diagnostics recorded per split
    for split_name in ("train", "unlabeled", "val", "cal", "test", "test_fine"):
        diag = ds[split_name]["diagnostics"]
        assert diag["contrast_max"] >= diag["contrast_min"] > 1.0
        assert diag["grad_l2_mean"] > 0.0

    # Stage 0 band measurability gate passes on Band 1, Band 2, AND Band 3 for Darcy!
    m_std = ds["measurability"]["standard_val"]
    assert m_std["bands"]["band1"]["passes"] is True
    assert m_std["bands"]["band2"]["passes"] is True
    assert m_std["bands"]["band3"]["passes"] is True

    m_fine = ds["measurability"]["fine_test"]
    assert m_fine["bands"]["band1"]["passes"] is True
    assert m_fine["bands"]["band2"]["passes"] is True
    assert m_fine["bands"]["band3"]["passes"] is True

    # Artificial huge solver floor fails the measurability gate cleanly
    m_fail = check_band_measurability(u_val, solver_floor_by_band=1.0, K=12, grid=grid_ref)
    assert m_fail["passing_bands"] == []

    # Save / load round-trip
    out_file = tmp_path / "darcy_part2.pt"
    save_part2_dataset(ds, out_file)
    loaded = load_part2_dataset(out_file)
    assert loaded["l_ref_sq"] == ds["l_ref_sq"]
    assert torch.equal(loaded["val"][128]["u"], ds["val"][128]["u"])


def test_darcy_option_b_cond_forcing_grid_invariance_and_residual_separation() -> None:
    """Option B: f_15 conditioning channel has identical RMS & spectrum across 32^2..256^2,
    while PDE forcing f_31 retains high modes and is used by compute_residual_hat."""
    from uq_pino.part2_train import build_cond_inputs, compute_channel_rms, compute_residual_hat

    grids = (32, 64, 128, 256)
    f_cond = {n: make_fixed_darcy_cond_forcing(n, max_k_pde=31, max_k_cond=15) for n in grids}
    f_pde = {n: make_fixed_darcy_forcing(n, max_k=31) for n in grids}

    # On 32^2, f_cond == f_pde; on >= 64^2, f_pde has extra energy in 16 <= ||k||_inf <= 31
    assert torch.allclose(f_cond[32], f_pde[32], atol=1e-14)
    rms_32 = float(spatial_l2_norm(f_cond[32]).item())
    f32_hat = rfft2_norm(f_cond[32])
    ref_low = torch.cat((f32_hat[:16, :16], f32_hat[-15:, :16]), dim=0)

    for n in grids:
        assert math.isclose(float(spatial_l2_norm(f_cond[n]).item()), rms_32, rel_tol=1e-13)
        gn = FourierGrid.create(n=n, dtype=torch.float64)
        fn_hat = rfft2_norm(f_cond[n])
        low = torch.cat((fn_hat[:16, :16], fn_hat[-15:, :16]), dim=0)
        assert torch.allclose(low, ref_low, atol=1e-13)
        high_mask = gn.k_inf > 15
        if bool(high_mask.any().item()):
            assert float(fn_hat[high_mask].abs().max().item()) < 1e-14
            if n > 32:
                assert float(rfft2_norm(f_pde[n])[high_mask].abs().max().item()) > 1e-3

    # Build a small Darcy split and verify channel_rms invariance across 32^2, 64^2, 128^2
    ds = build_part2_darcy_splits(
        seed=7,
        n_train=4,
        n_unlabeled=4,
        n_val=4,
        n_cal=2,
        n_test=2,
        n_ref=128,
        grids=(32, 64, 128),
        phys_grid_regime_b=64,
    )
    assert "cond_forcing" in ds
    rms_by_grid = {}
    for n in (32, 64, 128):
        cond_n = build_cond_inputs(ds["val"], "darcy", n, dtype=torch.float64, forcing=ds["cond_forcing"])
        rms_by_grid[n] = compute_channel_rms(cond_n)
    # Channel 1 (cond_forcing f_15) RMS is identical across all grids
    assert math.isclose(rms_by_grid[32][1], rms_by_grid[64][1], rel_tol=1e-12)
    assert math.isclose(rms_by_grid[32][1], rms_by_grid[128][1], rel_tol=1e-12)

    # compute_residual_hat requires explicit phys_forcing for Darcy (no silent fallback to cond_inputs[:, 1])
    grid128 = FourierGrid.create(n=128, dtype=torch.float64)
    cond128 = build_cond_inputs(ds["val"], "darcy", 128, dtype=torch.float64, forcing=ds["cond_forcing"])
    u128 = ds["val"][128]["u"]
    with pytest.raises(ValueError, match="phys_forcing"):
        compute_residual_hat(u128, cond128, "darcy", "darcy_dealiased", grid128)

    # With phys_forcing=ds["forcing"][128] (full f_31), residual on true u_128 is near zero,
    # whereas passing band-limited cond_forcing (f_15) leaves a large high-frequency mismatch.
    res_pde = compute_residual_hat(
        u128, cond128, "darcy", "darcy_dealiased", grid128, phys_forcing=ds["forcing"][128]
    )
    res_cond = compute_residual_hat(
        u128, cond128, "darcy", "darcy_dealiased", grid128, phys_forcing=ds["cond_forcing"][128]
    )
    rel_pde = float((spectral_l2_sq(res_pde, grid128) / spatial_l2_sq(ds["forcing"][128])).sqrt().max().item())
    rel_cond = float((spectral_l2_sq(res_cond, grid128) / spatial_l2_sq(ds["forcing"][128])).sqrt().max().item())
    assert rel_pde < 1e-9
    assert rel_cond > 0.1
