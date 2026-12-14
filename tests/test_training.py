"""Tests for Section 5.2 models, gates, and the physics-weight pilot."""

from __future__ import annotations

import math

import pytest
import torch

from uq_pino.data import build_splits, primary_targets
from uq_pino.fourier import FourierGrid, rfft2_norm, spatial_l2_sq
from uq_pino.gates import apply_recovery_gates, evaluate_model
from uq_pino.losses import (
    combined_energy_score,
    physics_loss_finite_mean,
    physics_loss_full_sample,
    physics_loss_observed_sample,
    physics_loss_unbiased_mean,
)
from uq_pino.models import (
    LatentFNO,
    LinearFourierOperator,
    SpectralConv2d,
    verify_linear_oracle_gains,
)
from uq_pino.pilot import ArmRecommendation, freeze_shared_lambda, propose_shared_lambda, recommend_lambda_factor
from uq_pino.poisson import PoissonSetting2
from uq_pino.train import PHYSICS_ARMS, TrainConfig, physics_per_input, train_model


@pytest.fixture(scope="module")
def setting() -> PoissonSetting2:
    return PoissonSetting2(n=32, obs_max_k=8, hid_max_k=15, dtype=torch.float64, device="cpu")


def test_linear_initialization_is_spectrum_independent(setting: PoissonSetting2) -> None:
    sigma = 0.05
    model = LinearFourierOperator(setting.grid, setting.s_hid, sigma, init_scale=0.5)
    a, b = model.gains()
    assert a.unique().numel() == b.unique().numel() == 1
    assert b[0] != 0
    other = LinearFourierOperator(setting.grid, 2 * setting.s_hid, 3 * sigma)
    assert all(torch.equal(x, y) for x, y in zip(model.gains(), other.gains()))
    assert torch.allclose(model.alpha, torch.full_like(model.alpha, 0.5))
    assert torch.allclose(model.beta, torch.full_like(model.beta, 0.5))
    assert model.alpha.numel() == 144
    assert model.beta.numel() == 336


def test_oracle_gains_reproduce_conditional_law(setting: PoissonSetting2) -> None:
    generator = torch.Generator().manual_seed(11)
    f_raw, _ = setting.sample_observed_forcing((6,), generator=generator)
    sigma = setting.theoretical_sigma_u
    report = verify_linear_oracle_gains(
        setting.grid,
        setting.s_hid,
        sigma,
        f_raw / sigma,
        setting.solve(f_raw) / sigma,
        n_draws=400,
        seed=11,
    )
    assert report["passed"] is True
    assert report["mc_var_rel"]["median"] < 0.08
    assert abs(report["mc_T_over_b2"] - 1.0) < 0.05


def test_linear_backward_reaches_both_gains(setting: PoissonSetting2) -> None:
    model = LinearFourierOperator(setting.grid, setting.s_hid, setting.theoretical_sigma_u)
    generator = torch.Generator().manual_seed(12)
    f_raw, _ = setting.sample_observed_forcing((4,), generator=generator)
    sigma = setting.theoretical_sigma_u
    target = setting.solve(f_raw) / sigma
    predictions = model.sample(f_raw / sigma, 4, setting.grid)
    loss = (predictions - target[:, None]).pow(2).mean()
    loss.backward()
    assert model.alpha.grad is not None and float(model.alpha.grad.abs().sum()) > 0.0
    assert model.beta.grad is not None and float(model.beta.grad.abs().sum()) > 0.0
    assert torch.isfinite(model.alpha.grad).all()
    assert torch.isfinite(model.beta.grad).all()


def test_linear_support_is_observed_plus_hidden(setting: PoissonSetting2) -> None:
    model = LinearFourierOperator(setting.grid, setting.s_hid, setting.theoretical_sigma_u)
    model.set_oracle_gains_for_verification(setting.grid)
    generator = torch.Generator().manual_seed(13)
    f_raw, _ = setting.sample_observed_forcing((2,), generator=generator)
    with torch.no_grad():
        draws = model.sample(f_raw / setting.theoretical_sigma_u, 3, setting.grid, generator)
    spectrum = rfft2_norm(draws)
    outside = ~(setting.grid.mask_O | setting.grid.mask_H)
    assert float(spectrum[..., outside].abs().max()) < 1e-8


def test_spectral_conv_keeps_outer_hidden_mode_and_drops_nyquist() -> None:
    n = 32
    layer = SpectralConv2d(1, 1, modes=15, n=n, dtype=torch.float64, device=torch.device("cpu"))
    with torch.no_grad():
        layer.w_pos.fill_(1 + 0j)
        layer.w_neg.fill_(1 + 0j)
    assert tuple(layer.w_pos.shape) == (1, 1, 16, 16)
    assert tuple(layer.w_neg.shape) == (1, 1, 15, 16)
    grid = FourierGrid.create(n=n, dtype=torch.float64)
    x_coord, y_coord = grid.spatial_coords()
    mode_15 = torch.cos(2.0 * math.pi * 15.0 * x_coord)
    corner = torch.cos(2.0 * math.pi * 15.0 * x_coord) * torch.cos(2.0 * math.pi * 15.0 * y_coord)
    nyquist = torch.cos(2.0 * math.pi * (n // 2) * x_coord)
    assert torch.allclose(layer(mode_15[None, None]), mode_15[None, None], atol=1e-10)
    assert torch.allclose(layer(corner[None, None]), corner[None, None], atol=1e-10)
    with torch.no_grad():
        assert float(layer(nyquist[None, None]).abs().max()) < 1e-8

    mixed = SpectralConv2d(3, 5, modes=15, n=n, dtype=torch.float32, device=torch.device("cpu"))
    output = mixed(torch.randn(2, 3, n, n))
    assert output.shape == (2, 5, n, n)


def test_latent_field_has_unit_rms_and_fno_backward() -> None:
    grid = FourierGrid.create(n=32, dtype=torch.float32)
    torch.manual_seed(14)
    model = LatentFNO(grid, f_channel_rms=10.0, latent_rms=1.0)
    generator = torch.Generator().manual_seed(14)
    latent = model.sample_latent((300,), grid, generator)
    rms = float(spatial_l2_sq(latent).mean().sqrt())
    assert abs(rms - 1.0) < 0.08

    forcing = torch.randn(2, 32, 32)
    predictions = model.sample(forcing, 2, grid)
    assert predictions.shape == (2, 2, 32, 32)
    assert float(predictions.detach().mean(dim=(-2, -1)).abs().max()) < 1e-5
    spectrum = rfft2_norm(predictions.detach())
    assert float(spectrum[..., grid.mask_nyquist].abs().mean()) > 0.0
    predictions.pow(2).mean().backward()
    assert model.lift.weight.grad is not None
    weight_grad = model.blocks[0].spec.w_pos.grad
    assert weight_grad is not None
    assert torch.isfinite(weight_grad.real).all() and torch.isfinite(weight_grad.imag).all()


def test_physics_arms_match_loss_functions() -> None:
    grid = FourierGrid.create(n=32, dtype=torch.float64)
    generator = torch.Generator().manual_seed(15)
    real = torch.randn(5, 16, 32, 17, generator=generator, dtype=torch.float64)
    imag = torch.randn(5, 16, 32, 17, generator=generator, dtype=torch.float64)
    residual = torch.complex(real, imag)
    assert torch.allclose(physics_per_input("full_sample", residual, grid), physics_loss_full_sample(residual, grid))
    assert torch.allclose(
        physics_per_input("mean_4", residual, grid),
        physics_loss_finite_mean(residual, grid, n_mean=4),
    )
    assert torch.allclose(
        physics_per_input("mean_16", residual, grid),
        physics_loss_finite_mean(residual, grid, n_mean=16),
    )
    assert torch.allclose(
        physics_per_input("unbiased_mean", residual, grid),
        physics_loss_unbiased_mean(residual, grid),
    )
    assert torch.allclose(
        physics_per_input("observed_sample", residual, grid),
        physics_loss_observed_sample(residual, grid),
    )
    assert torch.equal(physics_per_input("none", residual, grid), torch.zeros(5, dtype=torch.float64))
    assert len(PHYSICS_ARMS) == 6
    with pytest.raises(ValueError):
        physics_per_input("mean_16", residual[:, :4], grid)


def test_splits_use_training_rms_only(setting: PoissonSetting2) -> None:
    payload = build_splits(setting, n_train=40, n_val=10, n_test=8, n_completions=3, seed=16)
    train_u = payload["train"]["u"]
    assert train_u.shape == (40, 32, 32)
    assert abs(float(train_u.pow(2).mean().sqrt()) - 1.0) < 1e-12
    assert payload["val"]["u"].shape == (10, 3, 32, 32)
    assert payload["test"]["f_obs"].shape == (8, 32, 32)
    sigma = float(payload["sigma_u"])
    rebuilt = setting.solve(payload["train"]["f_obs"] * sigma) / sigma
    assert torch.allclose(rebuilt, payload["train"]["m_star"], atol=1e-10, rtol=1e-10)
    assert primary_targets(payload["val"]["u"]).shape == (10, 32, 32)
    assert not torch.allclose(payload["train"]["f_obs"][:8], payload["val"]["f_obs"][:8])


def test_recovery_gate_accepts_oracle_and_rejects_zero_predictor(setting: PoissonSetting2) -> None:
    sigma = setting.theoretical_sigma_u
    generator = torch.Generator().manual_seed(17)
    f_raw, _ = setting.sample_observed_forcing((20,), generator=generator)
    draws = setting.sample_oracle_completions(f_raw, n_draws=1, generator=generator, sigma_u=sigma)
    model = LinearFourierOperator(setting.grid, setting.s_hid, sigma)
    model.set_oracle_gains_for_verification(setting.grid)
    v_star = setting.V_hid_grid / sigma**2
    t_star = setting.T_star_unscaled / sigma**2
    result = evaluate_model(
        model,
        setting.grid,
        draws["f_obs"],
        draws["m_star"],
        draws["u"][:, 0],
        v_star,
        t_star,
        n_draws=48,
        batch_size=5,
        seed=17,
    )
    report = apply_recovery_gates(result, setting.grid, v_star, t_star)
    assert result.mean_sq[setting.grid.mask_O].abs().max() < 1e-12
    assert report.passed, gate_failure_message(report)
    assert report.n_hidden_modes == 336
    assert abs(report.t_h_over_t_star - 1.0) < 0.08
    assert report.t_hc_over_t_star < 0.01

    # Two stored entries at (+9, 0) and (-9, 0) represent one failed mode.
    axis = (setting.grid.KX.abs() == 9) & (setting.grid.KY == 0)
    result.mean_v[axis] = 0
    result.mean_sq[axis] = v_star[axis]
    failed = apply_recovery_gates(result, setting.grid, v_star, t_star)
    assert failed.n_fail_log_var == failed.n_fail_mean == failed.n_fail_either == 1
    assert [(mode["kx"], mode["ky"]) for mode in failed.failing_modes] == [(9, 0)]
    assert not failed.passed

    class ZeroPredictor(torch.nn.Module):
        def check_grid(self, grid: FourierGrid) -> None:
            return None

        def sample(self, f_obs: torch.Tensor, n_draws: int, grid: FourierGrid, generator=None) -> torch.Tensor:
            return torch.zeros(f_obs.shape[0], n_draws, grid.n, grid.n, dtype=f_obs.dtype)

    zero = evaluate_model(
        ZeroPredictor(),
        setting.grid,
        draws["f_obs"],
        draws["m_star"],
        None,
        v_star,
        t_star,
        n_draws=8,
        batch_size=5,
        seed=18,
    )
    zero_report = apply_recovery_gates(zero, setting.grid, v_star, t_star)
    assert not zero_report.per_mode_pass
    assert not zero_report.aggregate_pass
    assert zero_report.n_fail_either == zero_report.n_hidden_modes == 336


def gate_failure_message(report) -> str:
    return (
        f"failing={report.n_fail_either}, max |log var|={report.max_abs_log_var_ratio}, "
        f"max mean/V={report.max_mean_sq_over_v}, T_H/T*={report.t_h_over_t_star}, "
        f"T_Hc/T*={report.t_hc_over_t_star}"
    )


def test_lambda_freeze_rules() -> None:
    assert recommend_lambda_factor(finite=False, baseline_rel=0.1, sample_rel=0.1, delta_T=1.0, se=0.1) == (
        0.1,
        "nonfinite",
    )
    assert recommend_lambda_factor(finite=True, baseline_rel=0.8, sample_rel=0.2, delta_T=1.0, se=0.01)[1] == (
        "baseline_mean_not_fit"
    )
    assert recommend_lambda_factor(finite=True, baseline_rel=0.1, sample_rel=0.7, delta_T=1.0, se=0.01)[0] == pytest.approx(
        1.0 / 3.0
    )
    assert recommend_lambda_factor(finite=True, baseline_rel=0.1, sample_rel=0.1, delta_T=0.01, se=0.1)[1] == (
        "change_within_noise"
    )
    assert recommend_lambda_factor(finite=True, baseline_rel=0.1, sample_rel=0.1, delta_T=1.0, se=0.1) == (
        1.0,
        "measurable_and_stable",
    )

    def rec(model: str, factor: float, reason: str, passed: bool) -> ArmRecommendation:
        return ArmRecommendation(model, factor, reason, True, 0.1, 0.1, 1.0, 0.1, passed)

    kept = propose_shared_lambda(2.0, [rec("linear", 1.0, "measurable_and_stable", True), rec("fno", 3.0, "change_within_noise", False)])
    assert kept.reason == "kept_provisional"
    assert kept.candidate == 2.0

    increased = propose_shared_lambda(
        2.0,
        [rec("linear", 3.0, "change_within_noise", True), rec("fno", 3.0, "change_within_noise", True)],
    )
    assert increased.reason == "increased_for_measurability"
    assert increased.candidate == 6.0

    decreased = propose_shared_lambda(
        2.0,
        [rec("linear", 0.1, "nonfinite", True), rec("fno", 3.0, "change_within_noise", True)],
    )
    assert decreased.reason == "decreased_for_stability"
    assert decreased.candidate == pytest.approx(0.2)

    inconclusive = propose_shared_lambda(2.0, [rec("fno", 3.0, "change_within_noise", False)])
    assert inconclusive.reason == "no_passing_baseline"
    stable = [rec("linear", 1.0, "measurable_and_stable", True)]
    assert freeze_shared_lambda(inconclusive, stable, checked_lambda=2.0) is None
    assert freeze_shared_lambda(kept, stable, checked_lambda=2.0) == 2.0
    assert freeze_shared_lambda(increased, stable, checked_lambda=2.0) is None
    assert freeze_shared_lambda(increased, stable, checked_lambda=6.0) is None
    stable.append(rec("fno", 1.0, "measurable_and_stable", True))
    assert freeze_shared_lambda(increased, stable, checked_lambda=6.0) == 6.0
    assert recommend_lambda_factor(finite=True, baseline_rel=0.1, sample_rel=0.1,
                                   delta_T=-1, se=0.1)[1] == "variance_increase"


def test_linear_training_lowers_the_energy_score(setting: PoissonSetting2) -> None:
    payload = build_splits(setting, n_train=48, n_val=12, n_test=4, n_completions=2, seed=19)
    grid = FourierGrid.create(n=32, dtype=torch.float32)
    model = LinearFourierOperator(grid, setting.s_hid, float(payload["sigma_u"]), init_scale=0.5)
    f_obs = payload["train"]["f_obs"][:16].to(dtype=torch.float32)
    target = payload["train"]["u"][:16].to(dtype=torch.float32)
    with torch.no_grad():
        before = combined_energy_score(model.sample(f_obs, 8, grid), target, grid).total.mean()
    summary = train_model(
        model,
        grid,
        payload["train"]["f_obs"],
        payload["train"]["u"],
        payload["val"]["f_obs"],
        primary_targets(payload["val"]["u"]),
        TrainConfig(
            arm="none",
            lambda_scaled=0.0,
            epochs=12,
            batch_size=16,
            lr=1e-2,
            weight_decay=1e-4,
            train_draws=4,
            val_draws=4,
            seed=19,
            model_name="linear",
        ),
    )
    assert summary["finite"]
    assert summary["history"][-1]["train_energy"] < float(before)
    assert summary["history"][-1]["val_objective"] < summary["history"][0]["val_objective"]
    assert summary["best_epoch"] >= 0


def test_smoke_preserves_attempts_and_withholds_weight(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_baselines

    root = tmp_path / "runs"
    monkeypatch.setattr(sys, "argv", [
        "train_baselines", "--device", "cpu", "--smoke", "--skip-fno",
        "--out-dir", str(root), "--data-path", str(tmp_path / "data.pt"),
    ])
    assert train_baselines.main() == 0
    first = root / "attempt_001"
    decision = first / "pilot_decision.json"
    original = decision.read_bytes()
    assert json.loads(original)["lambda_scaled_frozen"] is None
    assert not (first / "frozen_lambda.json").exists()
    probes = json.loads((first / "linear/initial/pilot.json").read_text())["unbiased_probes"]
    assert len({probe["batch_size"] for probe in probes}) == 2
    assert len({probe["lr"] for probe in probes}) == 2
    for probe in probes:
        metrics = probe["epochs"][0]
        assert metrics["negative_batch_rate"] in (0, 1)
        assert 0 <= metrics["negative_input_rate"] <= 1
        assert math.isfinite(metrics["T_H_over_T_star"])
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--skip-pilot"])
    assert train_baselines.main() == 0
    assert decision.read_bytes() == original
    assert (root / "attempt_002/linear/none/gate.json").exists()
