"""Regression tests for paired resampling, spectral diagnostics and decision boundaries."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from uq_pino.evaluation import (
    ORDER, arm_statistics, bootstrap_weights, decision, family_metrics, interval,
    modal_statistics, paired_statistics, ratio,
)
from uq_pino.losses import combined_energy_score
from uq_pino.poisson import PoissonSetting2
from uq_pino.train import PHYSICS_ARMS


@pytest.mark.parametrize(("low", "high", "expected"), [
    (-0.019, 0.01, "equivalent"), (-0.03, -0.021, "suppressed"), (0.021, 0.06, "inflated"),
    (-0.02, 0.01, "inconclusive"), (-0.01, 0.02, "inconclusive"), (0.02, 0.05, "inconclusive"),
    (-0.03, -0.02, "inconclusive"), (-0.03, 0.03, "inconclusive"), (None, None, "inconclusive"),
])
def test_equivalence_requires_strict_containment(low, high, expected):
    assert decision(low, high) == expected


def test_bootstrap_matches_resampling_whole_families_and_recomputes_ratios():
    rng_seed = 97
    weights = bootstrap_weights(3, rng_seed, 200)
    idx = np.random.default_rng(rng_seed).integers(3, size=(200, 3))
    raw = np.array([1., 5., 10.])
    np.testing.assert_allclose((weights @ raw)[1:], raw[idx].mean(axis=1))
    arms = {name: {"t_h": weights @ raw, "energy": weights @ raw}
            for name in PHYSICS_ARMS}
    control = np.array([1.2, 4.3, 10.5])
    arms["observed_sample"]["t_h"] = weights @ control
    contrasts, controls = paired_statistics(arms, True)
    computed = next(row for row in controls if row["arm"] == "observed_sample" and row["primary_margin"])
    expected = control[idx].mean(axis=1) / raw[idx].mean(axis=1) - 1
    assert computed["estimate"] == pytest.approx(control.mean() / raw.mean() - 1)
    np.testing.assert_allclose([computed["low"], computed["high"]], np.percentile(expected, [2.5, 97.5]))
    assert all(r["low"] == r["high"] == 0 for r in contrasts if r["metric"] == "energy")
    assert all(any(r["arm"] == left and r["reference"] == right for r in contrasts)
               for left, right in zip(ORDER, ORDER[1:]))
    assert {r["margin"] for r in controls} == {0.01, 0.02, 0.05}
    assert all(r["decision"] == "inconclusive" for r in paired_statistics(arms, False)[1])
    undefined = ratio(np.ones(3), np.array([1, 0, 1]))
    assert interval(undefined) == {"estimate": 1., "low": None, "high": None}


def test_family_metrics_preserve_modes_and_all_completions():
    setting = PoissonSetting2()
    g = setting.grid
    sigma = setting.theoretical_sigma_u
    gen = torch.Generator().manual_seed(31)
    f, _ = setting.sample_observed_forcing((4,), gen)
    truth = setting.sample_oracle_completions(f, 8, gen, sigma)
    pred = setting.sample_oracle_completions(f, 5, gen, sigma)["u"]
    # Exactly centered draws give negative corrected estimates, which must survive.
    mean = truth["m_star"]
    pred = pred - pred.mean(dim=1, keepdim=True) + mean[:, None]
    raw = family_metrics(pred, truth["u"], mean, g, setting.V_hid_grid / sigma**2,
                         setting.T_star_unscaled / sigma**2)
    expected = torch.stack([combined_energy_score(pred, target, g).total
                            for target in truth["u"].unbind(dim=1)], dim=1)
    torch.testing.assert_close(raw["scores_by_completion"], expected)
    torch.testing.assert_close(raw["field_score"] + raw["pair_score"], expected.mean(dim=1))
    torch.testing.assert_close(raw["mean_sq_hidden"], -raw["spread_hidden"] / 5)
    assert raw["mode_variance_ratio"].shape == (4, 336)
    arrays = {k: v.numpy() for k, v in raw.items()}
    weights = bootstrap_weights(4, 52, 100)
    stats = arm_statistics(arrays, weights)
    np.testing.assert_allclose(stats["t_total"], stats["t_h"] + stats["t_hc"])
    assert stats["error_to_spread_field"][0] == pytest.approx(
        arrays["error_field"].mean() / arrays["spread_field"].mean())
    modes = modal_statistics(arrays, weights, setting, sigma)
    assert len(modes) == 336
    assert all(m["ky"] > 0 or m["kx"] > 0 for m in modes)
    assert all(m["mode_mean_sq"] < 0 for m in modes)
    assert np.mean([m["mode_variance_ratio"] for m in modes]) == pytest.approx(stats["t_h"][0])


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import evaluate_recovery
    return evaluate_recovery


def test_reject_incomplete_run_and_invalid_splits(tmp_path, cli):
    (tmp_path / "arguments.json").write_text(json.dumps({"arms": ["none"]}))
    with pytest.raises(ValueError, match="all-arms"):
        cli.collect(tmp_path, tmp_path / "out", "cpu")
    with pytest.raises(ValueError, match="Unsupported split"):
        cli.collect(tmp_path, tmp_path / "out", "cpu", split="train")
    (tmp_path / "arguments.json").write_text(json.dumps({
        "arms": list(PHYSICS_ARMS), "seed": 0, "smoke": False, "protocol": "development",
    }))
    with pytest.raises(ValueError, match="frozen replication"):
        cli.collect(tmp_path, tmp_path / "out", "cpu", split="test")
    (tmp_path / "manifest.json").write_text(json.dumps({"split": "train"}))
    with pytest.raises(ValueError, match="Unsupported split"):
        cli.report(tmp_path, tmp_path / "out")


def test_compare_seeds_excludes_development_duplicate_and_mixed_splits(cli, tmp_path):
    dirs = [tmp_path / f"seed{i}" for i in range(3)]
    for seed, dest in enumerate(dirs):
        dest.mkdir()
        (dest / "analysis.json").write_text(json.dumps({
            "protocol": "frozen_replication" if seed else "development", "split": "val", "seed": seed,
        }))
        row = {"model": "linear", "policy": "fixed", "arm": "full_sample",
               "checkpoint": "best", "metric": "t_h", "estimate": 0.1 * seed}
        cli.write_csv(dest / "estimates.csv", [row])
        cli.write_csv(dest / "contrasts.csv", [{**row, "reference": "none"}])
    with pytest.raises(ValueError, match="frozen replication"):
        cli.compare_seeds(dirs, tmp_path)
    with pytest.raises(ValueError, match="Duplicate"):
        cli.compare_seeds([dirs[1], dirs[1]], tmp_path)
    cli.compare_seeds(dirs[1:], tmp_path)
    with (tmp_path / "between_seeds.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[1]["reference"] == "none"
    assert float(rows[0]["mean"]) == pytest.approx(0.15)
    assert float(rows[0]["sample_sd"]) == pytest.approx(np.std([0.1, 0.2], ddof=1))

    # Homogeneous test reports combine cleanly; mixing val and test is rejected.
    test_dirs = [tmp_path / f"test_seed{i}" for i in (1, 2)]
    for seed, dest in zip((1, 2), test_dirs, strict=True):
        dest.mkdir()
        (dest / "analysis.json").write_text(json.dumps({
            "protocol": "frozen_replication", "split": "test", "seed": seed,
        }))
        row = {"model": "linear", "policy": "fixed", "arm": "full_sample",
               "checkpoint": "best", "metric": "t_h", "estimate": 0.2 * seed}
        cli.write_csv(dest / "estimates.csv", [row])
        cli.write_csv(dest / "contrasts.csv", [{**row, "reference": "none"}])
    with pytest.raises(ValueError, match="Cannot mix"):
        cli.compare_seeds([dirs[1], test_dirs[1]], tmp_path)
    test_out = tmp_path / "between_test"
    test_out.mkdir()
    cli.compare_seeds(test_dirs, test_out)
    with (test_out / "between_seeds.csv").open() as f:
        test_rows = list(csv.DictReader(f))
    assert len(test_rows) == 2
    assert float(test_rows[0]["mean"]) == pytest.approx(0.3)


def test_resume_keeps_completed_fields_and_rejects_settings_drift(cli, tmp_path, monkeypatch):
    # Simulate an interruption during the second checkpoint without running a trainer.
    setting = PoissonSetting2()
    data = cli.build_splits(setting, n_train=8, n_val=4, n_test=2, n_completions=2)
    sigma = data["sigma_u"]
    monkeypatch.setattr(cli, "build_splits", lambda *args, **kwargs: data)
    args = {"arms": PHYSICS_ARMS, "seed": 0, "smoke": True, "sigma_u": sigma,
            "T_star_scaled": setting.T_star_unscaled / sigma**2, "lambda_scaled": 1e-8,
            "eval_seed": 123, "eval_draws": 8, "fno_save_steps": [2, 3]}
    (tmp_path / "arguments.json").write_text(json.dumps(args))
    for model in ("linear", "fno"):
        for policy in ("fixed", "fresh"):
            for arm in PHYSICS_ARMS:
                path = tmp_path / model / policy / arm
                path.mkdir(parents=True)
                cfg = {"model_name": model, "targets": policy, "arm": arm, "seed": 0,
                       "lambda_scaled": 0 if arm == "none" else args["lambda_scaled"]}
                (path / "config.json").write_text(json.dumps(cfg))
                for ck in ("best", "last", "step_000002", "step_000003"):
                    (path / f"{ck}.pt").touch()
                    if arm == "none":
                        (path / f"{ck}_gate.json").write_text('{"passed":true}')
    seen = []

    def fake_eval(path, *args):
        if len(seen) == 1:
            raise InterruptedError
        seen.append(path)
        return {"t_h": np.ones(4)}

    monkeypatch.setattr(cli, "evaluate_checkpoint", fake_eval)
    fields = tmp_path / "out"
    with pytest.raises(InterruptedError):
        cli.collect(tmp_path, fields, "cpu")
    with pytest.raises(ValueError, match="settings"):
        cli.collect(tmp_path, fields, "cpu", batch_size=3, resume=True)
    monkeypatch.setattr(cli, "evaluate_checkpoint", lambda path, *args: {"t_h": np.zeros(4)})
    cli.collect(tmp_path, fields, "cpu", resume=True)
    assert len(list(fields.rglob("*.npz"))) == 72
    with np.load(fields / "fno/fixed/best/none.npz") as first:
        assert first["t_h"].sum() == 4

    # Held-out test split uses data["test"] (n_test=2 in smoke), supports resume, and rejects split drift.
    test_fields = tmp_path / "test_out"
    seen_shapes = []

    def fake_test_eval(path, split_data, *rest):
        seen_shapes.append(tuple(split_data["u"].shape))
        return {"t_h": np.ones(len(split_data["f_obs"]))}

    monkeypatch.setattr(cli, "evaluate_checkpoint", fake_test_eval)
    meta = cli.collect(tmp_path, test_fields, "cpu", split="test")
    assert meta["split"] == "test"
    assert meta["n_inputs"] == 2
    assert seen_shapes and all(shape == (2, 2, 32, 32) for shape in seen_shapes)
    with pytest.raises(ValueError, match="settings"):
        cli.collect(tmp_path, test_fields, "cpu", split="val", resume=True)
    cli.collect(tmp_path, test_fields, "cpu", split="test", resume=True)
    assert len(list(test_fields.rglob("*.npz"))) == 72


def test_write_summary_distinguishes_test_and_validation(tmp_path, cli):
    base_meta = {
        "run": "runs/section_5_2/seed1/attempt_001", "protocol": "frozen_replication",
        "seed": 1, "n_inputs": 400, "completions": 8, "draws": 64, "bootstrap_repeats": 10000,
        "checkpoints": {"linear": ["best", "last"], "fno": ["best", "step_000250", "step_000375", "last"]},
    }
    estimates = [
        {"model": "linear", "policy": "fixed", "checkpoint": "best", "arm": "none",
         "metric": "t_h", "estimate": 1.0, "low": 0.99, "high": 1.01, "selected_gate_passed": True},
        {"model": "linear", "policy": "fixed", "checkpoint": "best", "arm": "none",
         "metric": "t_total", "estimate": 1.0, "low": 0.99, "high": 1.01, "selected_gate_passed": True},
    ]
    cli.write_summary(tmp_path, {**base_meta, "split": "test"}, estimates, [], [])
    test_text = (tmp_path / "summary.md").read_text()
    assert test_text.startswith("# Held-out test results for seed 1")
    assert "confirmatory on held-out test" in test_text
    assert "held-out test inputs" in test_text
    cli.write_summary(tmp_path, {**base_meta, "split": "val"}, estimates, [], [])
    val_text = (tmp_path / "summary.md").read_text()
    assert val_text.startswith("# Validation results for seed 1")
    assert "diagnostic on validation" in val_text
