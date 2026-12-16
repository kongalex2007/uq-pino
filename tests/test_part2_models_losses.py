"""Comprehensive tests for Part II generalized models, coupled latents, and losses."""

from __future__ import annotations

import math

import pytest
import torch

from uq_pino.fourier import (
    FourierGrid,
    irfft2_norm,
    rfft2_norm,
    spatial_l2_sq,
    spectral_l2_sq,
)
from uq_pino.losses import (
    combined_energy_score,
    physics_loss_unbiased_mean_ustat,
)
from uq_pino.models import (
    DeepEnsembleFNO,
    FNOBlock,
    LatentFNO,
    Part2FNO,
    SpectralConv2d,
    eval_latent_on_grid,
    sample_coupled_latent,
    sample_coupled_latents,
    sample_latent_coefficients,
)
from uq_pino.part2_losses import (
    PART2_PHYSICS_ARMS,
    POISSON_RESIDUAL_MODES,
    apply_sobolev_filter_hat,
    compute_part2_physics_loss,
    de_lambda_from_tilde,
    de_tilde_from_lambda,
    deterministic_mse_loss,
    fd5_symbol,
    hilbert_energy_score_h1,
    hilbert_energy_score_l2,
    pno_lambda_from_tilde,
    pno_lambda_scaled_from_tilde,
    pno_tilde_from_lambda,
    poisson_residual_exact_hat,
    poisson_residual_fd5_hat,
    poisson_residual_hat_by_mode,
    poisson_residual_target_shifted_hat,
    sobolev_multiplier,
    sobolev_scale_match,
    spatial_h1_norm,
    spatial_h1_sq,
)
from uq_pino.poisson import PoissonSetting2


# ---------------------------------------------------------------------------
# 1. Generalized SpectralConv2d, FNOBlock, and LatentFNO
# ---------------------------------------------------------------------------


def test_spectral_conv_dynamic_resolutions_and_discretization_consistency() -> None:
    torch.manual_seed(101)
    layer = SpectralConv2d(2, 3, modes=12, n=None, dtype=torch.float64, device="cpu")

    # Band-limited continuous signal with ||k||_inf <= 10 evaluated on 32^2, 64^2, 128^2.
    gen = torch.Generator().manual_seed(102)
    spec = sample_latent_coefficients(
        batch_shape=(2, 2),
        max_k=10,
        latent_rms=1.0,
        latent_mode="band_limited",
        dtype=torch.float64,
        device="cpu",
        generator=gen,
    )
    x32 = eval_latent_on_grid(spec, 32)
    x64 = eval_latent_on_grid(spec, 64)
    x128 = eval_latent_on_grid(spec, 128)
    x_rect = eval_latent_on_grid(spec, (32, 64))

    with torch.no_grad():
        y32 = layer(x32)
        y64 = layer(x64)
        y128 = layer(x128)
        y_rect = layer(x_rect)

    assert y32.shape == (2, 3, 32, 32)
    assert y64.shape == (2, 3, 64, 64)
    assert y128.shape == (2, 3, 128, 128)
    assert y_rect.shape == (2, 3, 32, 64)

    # Discretization consistency: exact match at shared collocation points across grids!
    torch.testing.assert_close(y64[..., ::2, ::2], y32, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(y128[..., ::4, ::4], y32, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(y_rect[..., :, ::2], y32, atol=1e-12, rtol=1e-12)

    # Invalid spatial sizes are rejected.
    with pytest.raises(ValueError, match="even"):
        layer(torch.zeros(1, 2, 33, 32, dtype=torch.float64))
    with pytest.raises(ValueError, match="Nyquist"):
        layer(torch.zeros(1, 2, 24, 32, dtype=torch.float64))


def test_fno_block_dropout_modes_and_coupled_channel_masks() -> None:
    torch.manual_seed(103)
    block_none = FNOBlock(8, modes=6, dtype=torch.float64)
    assert block_none.dropout is None

    block_2d = FNOBlock(8, modes=6, dtype=torch.float64, dropout_mode="dropout2d", dropout_p=0.5)
    assert isinstance(block_2d.dropout, torch.nn.Dropout2d)
    block_2d.eval()

    x32 = torch.randn(2, 8, 32, 32, dtype=torch.float64)
    # In eval with mc_dropout=False, output is deterministic.
    y_det1 = block_2d(x32)
    y_det2 = block_2d(x32)
    torch.testing.assert_close(y_det1, y_det2, atol=0.0, rtol=0.0)

    # With mc_dropout=True, entire spatial channels are dropped coherently, and training flag is unchanged.
    gen_a = torch.Generator().manual_seed(77)
    with torch.no_grad():
        y_mc = block_2d(x32, mc_dropout=True, generator=gen_a)
    assert not block_2d.training
    # For each (b, c), either all pixels are 0 or all pixels equal y_det1 / (1 - p).
    for b in range(2):
        for c in range(8):
            chan = y_mc[b, c]
            if float(chan.abs().max()) == 0.0:
                assert torch.equal(chan, torch.zeros_like(chan))
            else:
                torch.testing.assert_close(chan, y_det1[b, c].detach() * 2.0, atol=1e-12, rtol=1e-12)

    # Coupled generator produces identical channel keep masks across 32^2 and 64^2.
    spec = sample_latent_coefficients(
        (2, 8), max_k=5, latent_rms=1.0, dtype=torch.float64, generator=torch.Generator().manual_seed(78)
    )
    in32 = eval_latent_on_grid(spec, 32)
    in64 = eval_latent_on_grid(spec, 64)
    out32 = block_2d(in32, mc_dropout=True, generator=torch.Generator().manual_seed(99))
    out64 = block_2d(in64, mc_dropout=True, generator=torch.Generator().manual_seed(99))
    torch.testing.assert_close(out64[..., ::2, ::2], out32, atol=1e-12, rtol=1e-12)

    # Pointwise dropout drops individual pixels rather than whole channels.
    block_pw = FNOBlock(8, modes=6, dtype=torch.float64, dropout_mode="pointwise", dropout_p=0.5)
    assert isinstance(block_pw.dropout, torch.nn.Dropout)
    block_pw.eval()
    y_pw = block_pw(x32, mc_dropout=True, generator=torch.Generator().manual_seed(88))
    zeros_per_chan = (y_pw == 0.0).float().mean(dim=(-2, -1))
    assert bool(((zeros_per_chan > 0.1) & (zeros_per_chan < 0.9)).all())

    # disable_dropout suppresses dropout even in train mode.
    block_2d.train()
    y_disabled = block_2d(x32, disable_dropout=True)
    torch.testing.assert_close(y_disabled, y_det1, atol=1e-12, rtol=1e-12)


def test_latent_fno_backward_compat_and_multires_eval() -> None:
    grid32 = FourierGrid.create(n=32, obs_max_k=8, hid_max_k=15, dtype=torch.float32)
    grid64 = FourierGrid.create(n=64, obs_max_k=8, hid_max_k=15, dtype=torch.float32)
    grid128 = FourierGrid.create(n=128, obs_max_k=8, hid_max_k=15, dtype=torch.float32)

    # Default enforce_hidden_modes=True still rejects modes < hid_max_k.
    with pytest.raises(ValueError, match="hidden mode"):
        LatentFNO(grid32, modes=12)

    # enforce_hidden_modes=False permits K=12.
    model_k12 = LatentFNO(grid32, width=8, n_layers=2, modes=12, proj_width=16, enforce_hidden_modes=False)
    model_k12.check_grid(grid64)

    # Standard Part I LatentFNO works on 32^2, 64^2, 128^2.
    model = LatentFNO(grid32, width=8, n_layers=2, modes=15, proj_width=16, f_channel_rms=3.0)
    for g in (grid32, grid64, grid128):
        model.check_grid(g)
        f = torch.randn(2, g.n, g.n, dtype=torch.float32)
        with torch.no_grad():
            draws = model.sample(f, n_draws=3, grid=g, generator=torch.Generator().manual_seed(5))
        assert draws.shape == (2, 3, g.n, g.n)
        assert float(draws.mean(dim=(-2, -1)).abs().max()) < 1e-5


# ---------------------------------------------------------------------------
# 2. Resolution-coupled latent sampling
# ---------------------------------------------------------------------------


def test_coupled_latent_band_limited_consistency_and_rms() -> None:
    gen = torch.Generator().manual_seed(201)
    latents = sample_coupled_latents(
        batch_shape=(4, 3),
        grid_sizes=[32, 64, 128, 256],
        latent_rms=1.5,
        latent_mode="band_limited",
        latent_max_k=15,
        dtype=torch.float64,
        generator=gen,
    )
    assert set(latents.keys()) == {32, 64, 128, 256}
    z32, z64, z128, z256 = latents[32], latents[64], latents[128], latents[256]

    # Exact collocation match across all four grids!
    torch.testing.assert_close(z64[..., ::2, ::2], z32, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(z128[..., ::4, ::4], z32, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(z256[..., ::8, ::8], z32, atol=1e-12, rtol=1e-12)

    # Zero DC and zero power above max_k=15.
    grid64 = FourierGrid.create(n=64, dtype=torch.float64)
    z64_hat = rfft2_norm(z64)
    assert float(z64_hat[..., 0, 0].abs().max()) < 1e-14
    assert float(z64_hat[..., grid64.k_inf > 15].abs().max()) < 1e-14

    # Empirical RMS matches latent_rms=2.5.
    big = sample_coupled_latent(
        batch_shape=(512,),
        grids_or_n=32,
        latent_rms=2.5,
        latent_mode="band_limited",
        latent_max_k=15,
        dtype=torch.float64,
        generator=torch.Generator().manual_seed(202),
    )
    assert isinstance(big, torch.Tensor)
    emp_rms = float(spatial_l2_sq(big).mean().sqrt())
    assert abs(emp_rms - 2.5) / 2.5 < 0.04


def test_coupled_latent_full_grid_smooth_truncation_and_rms() -> None:
    gen = torch.Generator().manual_seed(203)
    latents = sample_coupled_latents(
        batch_shape=(3, 2),
        grid_sizes=[32, 64, 128],
        latent_rms=1.0,
        latent_mode="full_grid_smooth",
        dtype=torch.float64,
        generator=gen,
    )
    z32_hat = rfft2_norm(latents[32])
    z64_hat = rfft2_norm(latents[64])
    z128_hat = rfft2_norm(latents[128])

    # Coarser grids share identical Fourier coefficients on all modes with ||k||_inf <= n//2 - 1.
    for kx in range(-15, 16):
        for ky in range(0, 16):
            torch.testing.assert_close(
                z32_hat[..., kx % 32, ky],
                z128_hat[..., kx % 128, ky],
                atol=1e-12,
                rtol=1e-12,
            )
    for kx in range(-31, 32):
        for ky in range(0, 32):
            torch.testing.assert_close(
                z64_hat[..., kx % 64, ky],
                z128_hat[..., kx % 128, ky],
                atol=1e-12,
                rtol=1e-12,
            )

    # Finest grid has expected L^2 RMS equal to latent_rms.
    big = sample_coupled_latent(
        batch_shape=(600,),
        grids_or_n=64,
        latent_rms=1.7,
        latent_mode="full_grid_smooth",
        dtype=torch.float64,
        generator=torch.Generator().manual_seed(204),
    )
    assert isinstance(big, torch.Tensor)
    emp_rms = float(spatial_l2_sq(big).mean().sqrt())
    assert abs(emp_rms - 1.7) / 1.7 < 0.08


# ---------------------------------------------------------------------------
# 3. Part2FNO and DeepEnsembleFNO
# ---------------------------------------------------------------------------


def test_part2_fno_poisson_and_darcy_multires_and_llla_features() -> None:
    # Darcy 2-channel input + latent -> 3 lift channels, K=12.
    torch.manual_seed(301)
    model = Part2FNO(
        in_channels=2,
        width=16,
        n_layers=4,
        modes=12,
        proj_width=32,
        use_latent=True,
        latent_rms=1.0,
        channel_rms=[2.0, 5.0],
        remove_mean=True,
        dtype=torch.float64,
    )
    assert model.lift.in_channels == 3
    arch = model.architecture_dict()
    assert arch["type"] == "part2_fno"
    assert arch["modes"] == 12
    assert arch["channel_rms"] == [2.0, 5.0]
    assert arch["normalization"] == "none"

    # Evaluate across 32^2, 64^2, 128^2 with coupled latent draws.
    latents = sample_coupled_latents(
        (2, 4), [32, 64, 128], latent_rms=1.0, dtype=torch.float64, generator=torch.Generator().manual_seed(302)
    )
    for n in (32, 64, 128):
        cond = torch.randn(2, 2, n, n, dtype=torch.float64)
        with torch.no_grad():
            out = model.sample(cond, n_draws=4, latent=latents[n])
        assert out.shape == (2, 4, n, n)
        assert float(out.mean(dim=(-2, -1)).abs().max()) < 1e-13

    # Also test internal latent sampling and backward pass.
    cond32 = torch.randn(2, 2, 32, 32, dtype=torch.float64)
    draws = model.sample(cond32, n_draws=3, generator=torch.Generator().manual_seed(303))
    draws.pow(2).mean().backward()
    assert model.lift.weight.grad is not None and torch.isfinite(model.lift.weight.grad).all()
    assert model.proj2.weight.grad is not None and torch.isfinite(model.proj2.weight.grad).all()

    # Proposition 3 LLLA feature identity:
    # forward_deterministic(x) == einsum('bchw,oc->bohw', centered_phi, proj2.weight[:, :, 0, 0])[:, 0]
    model_drop = Part2FNO(
        in_channels=1,
        width=12,
        n_layers=2,
        modes=8,
        proj_width=24,
        use_latent=True,
        dropout_mode="dropout2d",
        dropout_p=0.3,
        remove_mean=True,
        dtype=torch.float64,
    )
    # Give proj2 a nontrivial bias to verify bias cancellation under spatial-mean removal.
    with torch.no_grad():
        model_drop.proj2.bias.fill_(3.14159)
    x = torch.randn(3, 1, 32, 32, dtype=torch.float64)

    model_drop.eval()
    u_det = model_drop.forward_deterministic(x)
    # Even if model_drop is in train() mode, extract_features disables dropout and zeroes latent.
    model_drop.train()
    phi_centered = model_drop.extract_features(x, center_spatial_mean=True)
    assert phi_centered.shape == (3, 24, 32, 32)
    reconstructed = torch.einsum("bchw,oc->bohw", phi_centered, model_drop.proj2.weight[:, :, 0, 0])[:, 0]
    torch.testing.assert_close(reconstructed, u_det, atol=1e-12, rtol=1e-12)

    # MC dropout in eval mode produces stochastic draws without toggling model.training.
    det_drop = Part2FNO(
        in_channels=1,
        width=12,
        n_layers=2,
        modes=8,
        proj_width=16,
        use_latent=False,
        dropout_mode="dropout2d",
        dropout_p=0.4,
        dtype=torch.float64,
    )
    det_drop.eval()
    mc_draws = det_drop.sample(x, n_draws=6, generator=torch.Generator().manual_seed(304), mc_dropout=True)
    assert not det_drop.training
    assert mc_draws.shape == (3, 6, 32, 32)
    assert float(mc_draws.var(dim=1).mean()) > 0.0


def test_deep_ensemble_fno_members_and_state_roundtrip() -> None:
    ens = DeepEnsembleFNO(
        n_members=5,
        in_channels=2,
        width=8,
        n_layers=2,
        modes=8,
        proj_width=16,
        channel_rms=[1.5, 2.5],
        member_seeds=[10, 11, 12, 13, 14],
        dtype=torch.float64,
    )
    assert len(ens.members) == 5
    # Distinct member initializations.
    assert not torch.equal(ens.members[0].lift.weight, ens.members[1].lift.weight)

    x32 = torch.randn(2, 2, 32, 32, dtype=torch.float64)
    x64 = torch.randn(2, 2, 64, 64, dtype=torch.float64)
    out32 = ens.sample_members(x32)
    out64 = ens.sample_members(x64)
    assert out32.shape == (2, 5, 32, 32)
    assert out64.shape == (2, 5, 64, 64)
    assert float(out32.var(dim=1).mean()) > 0.0

    # Round-trip member state dicts into a fresh ensemble.
    ens2 = DeepEnsembleFNO(
        n_members=5,
        in_channels=2,
        width=8,
        n_layers=2,
        modes=8,
        proj_width=16,
        channel_rms=[1.5, 2.5],
        member_seeds=[20, 21, 22, 23, 24],
        dtype=torch.float64,
    )
    ens2.load_member_state_dicts(ens.member_state_dicts())
    torch.testing.assert_close(ens2.sample_members(x32), out32, atol=0.0, rtol=0.0)

    # from_members rejects latent models.
    latent_m = Part2FNO(in_channels=1, width=8, n_layers=1, modes=4, proj_width=8, use_latent=True)
    with pytest.raises(ValueError, match="use_latent=False"):
        DeepEnsembleFNO.from_members([latent_m])


# ---------------------------------------------------------------------------
# 4. Spatial H^1 norm & Hilbert Energy Scores (L^2 and H^1)
# ---------------------------------------------------------------------------


def test_spatial_h1_norm_matches_spectral_gradient_and_analytic_mode() -> None:
    for n in (32, 64):
        grid = FourierGrid.create(n=n, dtype=torch.float64)
        X, Y = grid.spatial_coords()
        # Analytic mode: u(x, y) = cos(2*pi*3*x) * cos(2*pi*4*y)
        # ||u||_{L^2}^2 = 1/4, ||grad u||_{L^2}^2 = (2*pi)^2 * (3^2 + 4^2) * (1/4)
        u = torch.cos(2.0 * math.pi * 3.0 * X) * torch.cos(2.0 * math.pi * 4.0 * Y)
        expected_h1_sq = 0.25 * (1.0 + (2.0 * math.pi) ** 2 * (9.0 + 16.0))

        got_with_grid = spatial_h1_sq(u, grid=grid)
        got_dynamic = spatial_h1_sq(u, grid=None)
        assert float(got_with_grid) == pytest.approx(expected_h1_sq, rel=1e-12)
        assert float(got_dynamic) == pytest.approx(expected_h1_sq, rel=1e-12)
        assert float(spatial_h1_norm(u, grid=grid)) == pytest.approx(math.sqrt(expected_h1_sq), rel=1e-12)

        # Random smooth (non-Nyquist) field: exact match with spectral du_dx, du_dy.
        spec = sample_latent_coefficients(
            (3,), max_k=10, latent_rms=1.0, dtype=torch.float64, generator=torch.Generator().manual_seed(401 + n)
        )
        field = eval_latent_on_grid(spec, n)
        f_hat = rfft2_norm(field)
        du_dx = irfft2_norm(1j * (2.0 * math.pi * grid.KX.to(torch.float64)) * f_hat, n)
        du_dy = irfft2_norm(1j * (2.0 * math.pi * grid.KY.to(torch.float64)) * f_hat, n)
        expected = spatial_l2_sq(field) + spatial_l2_sq(du_dx) + spatial_l2_sq(du_dy)
        torch.testing.assert_close(spatial_h1_sq(field, grid=grid), expected, atol=1e-11, rtol=1e-11)
        torch.testing.assert_close(spatial_h1_sq(field, grid=None), expected, atol=1e-11, rtol=1e-11)

    # Rectangular grid support without grid object.
    spec_r = sample_latent_coefficients(
        (2,), max_k=6, latent_rms=1.0, dtype=torch.float64, generator=torch.Generator().manual_seed(499)
    )
    f_sq = eval_latent_on_grid(spec_r, 32)
    f_rect = eval_latent_on_grid(spec_r, (32, 64))
    torch.testing.assert_close(spatial_h1_sq(f_rect), spatial_h1_sq(f_sq), atol=1e-11, rtol=1e-11)


def test_hilbert_energy_scores_l2_and_h1_exactness_chunking_and_grads() -> None:
    grid = FourierGrid.create(n=32, dtype=torch.float64)
    gen = torch.Generator().manual_seed(501)
    U = torch.randn(3, 8, 32, 32, generator=gen, dtype=torch.float64, requires_grad=True)
    y = torch.randn(3, 32, 32, generator=gen, dtype=torch.float64)

    # L^2 Hilbert energy score matches Part I combined_energy_score(...).field identically.
    es_l2 = hilbert_energy_score_l2(U, y)
    es_l2_chunked = hilbert_energy_score_l2(U, y, chunk_pairs=5)
    part1_field = combined_energy_score(U, y, grid).field
    torch.testing.assert_close(es_l2, part1_field, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(es_l2, es_l2_chunked, atol=1e-12, rtol=1e-12)

    # H^1 Hilbert energy score matches explicit pairwise spatial_h1_norm.
    es_h1 = hilbert_energy_score_h1(U, y, grid=grid)
    es_h1_dyn = hilbert_energy_score_h1(U, y, grid=None)
    es_h1_chunked = hilbert_energy_score_h1(U, y, grid=grid, chunk_pairs=7)
    idx_i, idx_j = torch.triu_indices(8, 8, offset=1)
    naive_h1 = (
        spatial_h1_norm(U - y.unsqueeze(1), grid=grid).mean(dim=-1)
        - spatial_h1_norm(U[:, idx_i] - U[:, idx_j], grid=grid).sum(dim=-1) / (8 * 7)
    )
    torch.testing.assert_close(es_h1, naive_h1, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(es_h1_dyn, naive_h1, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(es_h1_chunked, naive_h1, atol=1e-12, rtol=1e-12)

    # Gradients are finite for both L^2 and H^1 energy scores.
    (es_l2.mean() + es_h1.mean()).backward()
    assert U.grad is not None and torch.isfinite(U.grad).all()

    # Dynamic 64^2 grid check.
    U64 = torch.randn(2, 6, 64, 64, dtype=torch.float64)
    y64 = torch.randn(2, 64, 64, dtype=torch.float64)
    assert hilbert_energy_score_l2(U64, y64).shape == (2,)
    assert hilbert_energy_score_h1(U64, y64).shape == (2,)


# ---------------------------------------------------------------------------
# 5. Three-way Poisson residuals, Sobolev preconditioning & scale matching
# ---------------------------------------------------------------------------


def test_three_way_poisson_residuals_and_fd5_stencil_identity() -> None:
    grid = FourierGrid.create(n=32, dtype=torch.float64)
    dh = fd5_symbol(grid)
    assert dh.shape == (32, 17)
    assert float(dh[0, 0]) == 0.0
    assert bool((dh[~grid.mask_dc] > 0.0).all())

    # Verify exact Section 4.1 guardrail 4 numbers at N=32, k=(12, 0).
    l_12 = float(grid.xi_sq[12, 0])
    d_12 = float(dh[12, 0])
    assert l_12 / d_12 - 1.0 == pytest.approx(0.62604, abs=1e-3)
    assert (d_12 / l_12) ** 2 == pytest.approx(0.3782, abs=1e-3)

    # Build a mean-zero forcing f and a random candidate U.
    gen = torch.Generator().manual_seed(601)
    f = torch.randn(2, 32, 32, generator=gen, dtype=torch.float64)
    f = f - f.mean(dim=(-2, -1), keepdim=True)
    U = torch.randn(2, 4, 32, 32, generator=gen, dtype=torch.float64, requires_grad=True)

    # Spatial 5-point FD stencil identity: irfft2_norm(R_fd5) == (4U - neighbors)/h^2 - f.
    r_fd5_hat = poisson_residual_fd5_hat(U, f, grid)
    r_fd5_phys = irfft2_norm(r_fd5_hat, grid.n)
    h = 1.0 / grid.n
    fd5_u = (
        4.0 * U
        - torch.roll(U, shifts=1, dims=-2)
        - torch.roll(U, shifts=-1, dims=-2)
        - torch.roll(U, shifts=1, dims=-1)
        - torch.roll(U, shifts=-1, dims=-1)
    ) / (h * h)
    expected_fd5 = fd5_u - f.unsqueeze(1)
    torch.testing.assert_close(r_fd5_phys, expected_fd5, atol=1e-9, rtol=1e-9)

    # Exact spectral solution u_exact = L^{-1} f zeroes exact residual, NOT target_shifted/fd5.
    f_hat = rfft2_norm(f)
    u_exact = irfft2_norm(grid.inv_xi_sq * f_hat, grid.n)
    assert float(poisson_residual_exact_hat(u_exact, f, grid).abs().max()) < 1e-11
    assert float(poisson_residual_target_shifted_hat(u_exact, f, grid).abs().max()) > 1e-2

    # 5-point FD solution u_fd5 = D_h^{-1} f zeroes BOTH target_shifted and fd5 residuals!
    inv_dh = torch.where(dh > 0.0, 1.0 / dh.clamp_min(1e-30), torch.zeros_like(dh))
    u_fd5 = irfft2_norm(inv_dh * f_hat, grid.n)
    assert float(poisson_residual_fd5_hat(u_fd5, f, grid).abs().max()) < 1e-11
    assert float(poisson_residual_target_shifted_hat(u_fd5, f, grid).abs().max()) < 1e-11

    # Pure target-shifted squared norm uses exact |xi_k|^4 weight on (U_hat - f_hat / D_h).
    r_shift_hat = poisson_residual_target_shifted_hat(U, f, grid)
    diff_hat = rfft2_norm(U) - (inv_dh * f_hat).unsqueeze(1)
    expected_shift_sq = (
        grid.hermitian_weights * grid.xi_4 * (diff_hat.real.pow(2) + diff_hat.imag.pow(2))
    ).sum(dim=(-2, -1))
    torch.testing.assert_close(spectral_l2_sq(r_shift_hat, grid), expected_shift_sq, atol=1e-9, rtol=1e-9)

    # DC mode is identically 0 across all three modes, and backward works cleanly.
    total = torch.zeros((), dtype=torch.float64)
    for mode in POISSON_RESIDUAL_MODES:
        r_hat = poisson_residual_hat_by_mode(U, f, grid, residual_mode=mode)
        assert float(r_hat[..., 0, 0].abs().max()) == 0.0
        total = total + spectral_l2_sq(r_hat, grid).mean()
    total.backward()
    assert U.grad is not None and torch.isfinite(U.grad).all()

    with pytest.raises(ValueError, match="residual_mode"):
        poisson_residual_hat_by_mode(U.detach(), f, grid, residual_mode="bad")


def test_sobolev_preconditioning_prop3_bound_and_scale_matching() -> None:
    grid = FourierGrid.create(n=32, dtype=torch.float64)
    mult0 = sobolev_multiplier(grid, s=0.0)
    torch.testing.assert_close(mult0, torch.ones_like(mult0))

    # Proposition 3 bound on mean-zero periodic Poisson with s = 2.0:
    # squared modal weight |xi_k|^4 / (1 + |xi_k|^2)^2 in [(4*pi^2/(1+4*pi^2))^2, 1.0] for k != 0.
    mult2 = sobolev_multiplier(grid, s=2.0)
    effective_sq = (grid.xi_sq * mult2).pow(2)
    nonzero = ~grid.mask_dc
    lower_bound = (4.0 * math.pi**2 / (1.0 + 4.0 * math.pi**2)) ** 2
    assert lower_bound == pytest.approx(0.9512, abs=1e-4)
    assert float(effective_sq[nonzero].min()) == pytest.approx(lower_bound, rel=1e-12)
    assert float(effective_sq[nonzero].max()) < 1.0

    # Verify ||P (L u - f)||_{L^2}^2 / ||u - u^*||_{L^2}^2 sits in [lower_bound, 1.0].
    gen = torch.Generator().manual_seed(701)
    f = torch.randn(4, 32, 32, generator=gen, dtype=torch.float64)
    f = f - f.mean(dim=(-2, -1), keepdim=True)
    u = torch.randn(4, 32, 32, generator=gen, dtype=torch.float64)
    u = u - u.mean(dim=(-2, -1), keepdim=True)
    u_star = irfft2_norm(grid.inv_xi_sq * rfft2_norm(f), grid.n)

    r_hat = poisson_residual_exact_hat(u, f, grid)
    pr_hat = apply_sobolev_filter_hat(r_hat, grid, s=2.0)
    ratios = spectral_l2_sq(pr_hat, grid) / spatial_l2_sq(u - u_star)
    assert bool((ratios >= lower_bound - 1e-12).all())
    assert bool((ratios <= 1.0 + 1e-12).all())

    # Scale matching at xi_ref: lambda_H * (1 + xi_ref^2)^{-s} == lambda_raw.
    xi_ref = 27.5
    lam_raw = 1.25e-5
    for s in (0.0, 1.0, 2.0):
        lam_h = sobolev_scale_match(lam_raw, xi_ref, s=s)
        assert lam_h * ((1.0 + xi_ref**2) ** (-s)) == pytest.approx(lam_raw, rel=1e-12)


def test_dimensionless_lambda_unit_algebra_for_pno_and_deep_ensemble() -> None:
    setting = PoissonSetting2(n=32, dtype=torch.float64)
    sigma_u = setting.theoretical_sigma_u
    l_ref_sq = setting.xi_ref**4

    # Cross-check against Part I pilot_constants.
    pilot = setting.pilot_constants(sigma_u=sigma_u, target_kappa_sample=0.3)
    assert pno_lambda_from_tilde(pilot.lambda_tilde, sigma_u, l_ref_sq) == pytest.approx(
        pilot.lambda_orig, rel=1e-12
    )
    assert pno_lambda_scaled_from_tilde(pilot.lambda_tilde, sigma_u, l_ref_sq) == pytest.approx(
        pilot.lambda_scaled, rel=1e-12
    )
    assert pno_tilde_from_lambda(pilot.lambda_orig, sigma_u, l_ref_sq) == pytest.approx(
        pilot.lambda_tilde, rel=1e-12
    )

    # Objective unit invariance for PNO:
    # ES_orig + lambda_orig * ||R_orig||^2 == sigma_u * (ES_scaled + lambda_scaled * ||R_scaled||^2).
    grid = setting.grid
    gen = torch.Generator().manual_seed(801)
    U_scaled = torch.randn(3, 6, 32, 32, generator=gen, dtype=torch.float64)
    y_scaled = torch.randn(3, 32, 32, generator=gen, dtype=torch.float64)
    f_scaled = torch.randn(3, 32, 32, generator=gen, dtype=torch.float64)

    U_orig = sigma_u * U_scaled
    y_orig = sigma_u * y_scaled
    f_orig = sigma_u * f_scaled

    lam_tilde = 0.05
    lam_orig = pno_lambda_from_tilde(lam_tilde, sigma_u, l_ref_sq)
    lam_scaled = pno_lambda_scaled_from_tilde(lam_tilde, sigma_u, l_ref_sq)

    r_scaled = poisson_residual_exact_hat(U_scaled, f_scaled, grid)
    r_orig = poisson_residual_exact_hat(U_orig, f_orig, grid)
    obj_scaled = (
        hilbert_energy_score_l2(U_scaled, y_scaled).mean()
        + lam_scaled * compute_part2_physics_loss(r_scaled, grid, arm="sample").mean
    )
    obj_orig = (
        hilbert_energy_score_l2(U_orig, y_orig).mean()
        + lam_orig * compute_part2_physics_loss(r_orig, grid, arm="sample").mean
    )
    assert float(obj_orig) == pytest.approx(sigma_u * float(obj_scaled), rel=1e-11)

    # Objective unit invariance for Deep Ensemble (squared L^2 data loss):
    # MSE_orig + lambda_de * ||R_orig||^2 == sigma_u^2 * (MSE_scaled + lambda_de * ||R_scaled||^2).
    lam_tilde_de = 0.12
    lam_de = de_lambda_from_tilde(lam_tilde_de, l_ref_sq)
    assert de_tilde_from_lambda(lam_de, l_ref_sq) == pytest.approx(lam_tilde_de, rel=1e-12)

    u_det_scaled = U_scaled[:, 0]
    u_det_orig = U_orig[:, 0]
    rd_scaled = poisson_residual_exact_hat(u_det_scaled, f_scaled, grid)
    rd_orig = poisson_residual_exact_hat(u_det_orig, f_orig, grid)
    de_obj_scaled = (
        deterministic_mse_loss(u_det_scaled, y_scaled, reduction="mean")
        + lam_de * compute_part2_physics_loss(rd_scaled, grid, arm="deterministic").mean
    )
    de_obj_orig = (
        deterministic_mse_loss(u_det_orig, y_orig, reduction="mean")
        + lam_de * compute_part2_physics_loss(rd_orig, grid, arm="deterministic").mean
    )
    assert float(de_obj_orig) == pytest.approx((sigma_u**2) * float(de_obj_scaled), rel=1e-11)


# ---------------------------------------------------------------------------
# 6. Unified Part II physics loss & deterministic MSE
# ---------------------------------------------------------------------------


def test_unified_part2_physics_loss_arms_sobolev_and_unclamped_negatives() -> None:
    grid = FourierGrid.create(n=32, dtype=torch.float64)
    gen = torch.Generator().manual_seed(901)
    re = torch.randn(4, 16, 32, 17, generator=gen, dtype=torch.float64)
    im = torch.randn(4, 16, 32, 17, generator=gen, dtype=torch.float64)
    R_hat = torch.complex(re, im)

    for s in (0.0, 2.0):
        PR_hat = apply_sobolev_filter_hat(R_hat, grid, s=s)
        res_none = compute_part2_physics_loss(R_hat, grid, arm="none", sobolev_s=s)
        res_sample = compute_part2_physics_loss(R_hat, grid, arm="sample", sobolev_s=s)
        res_fmean = compute_part2_physics_loss(R_hat, grid, arm="finite_mean", sobolev_s=s)
        res_umean = compute_part2_physics_loss(R_hat, grid, arm="unbiased_mean", sobolev_s=s)

        torch.testing.assert_close(res_none.per_input, torch.zeros(4, dtype=torch.float64))
        assert res_none.negative_input_fraction == 0.0
        assert not res_none.is_batch_negative

        # Exact ordering for non-degenerate draws: sample >= finite_mean >= unbiased_mean.
        assert bool((res_sample.per_input > res_fmean.per_input).all())
        assert bool((res_fmean.per_input > res_umean.per_input).all())

        # Unbiased mean matches U-statistic identically after Sobolev filtering!
        expected_ustat = physics_loss_unbiased_mean_ustat(PR_hat, grid)
        torch.testing.assert_close(res_umean.per_input, expected_ustat, atol=1e-11, rtol=1e-11)

        # Deterministic arm on (B, N, N//2 + 1).
        det_res = compute_part2_physics_loss(R_hat[:, 0], grid, arm="deterministic", sobolev_s=s)
        torch.testing.assert_close(det_res.per_input, spectral_l2_sq(PR_hat[:, 0], grid), atol=1e-12, rtol=1e-12)

    # Zero-mean draws guarantee strictly negative unbiased_mean (must NOT be clamped!).
    R_centered = R_hat - R_hat.mean(dim=1, keepdim=True)
    neg_res = compute_part2_physics_loss(R_centered, grid, arm="unbiased_mean", sobolev_s=2.0)
    assert bool((neg_res.per_input < 0.0).all())
    assert neg_res.negative_input_fraction == pytest.approx(1.0)
    assert neg_res.is_batch_negative is True
    assert float(neg_res.mean) < 0.0

    # Deterministic MSE loss check.
    a = torch.randn(3, 32, 32, dtype=torch.float64)
    b = torch.randn(3, 32, 32, dtype=torch.float64)
    torch.testing.assert_close(deterministic_mse_loss(a, b), spatial_l2_sq(a - b))
    torch.testing.assert_close(deterministic_mse_loss(a, b, reduction="mean"), spatial_l2_sq(a - b).mean())

    assert set(PART2_PHYSICS_ARMS) == {"none", "sample", "finite_mean", "unbiased_mean", "deterministic"}
    with pytest.raises(ValueError, match="Unknown arm"):
        compute_part2_physics_loss(R_hat, grid, arm="invalid")
