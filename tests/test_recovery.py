"""Regression checks for the paired, validation-only recovery experiment."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from uq_pino.data import build_splits, primary_targets, refresh_training_targets
from uq_pino.fourier import rfft2_norm
from uq_pino.models import LinearFourierOperator
from uq_pino.poisson import PoissonSetting2
from uq_pino.train import TrainConfig, train_model


def test_refresh_only_replaces_hidden_solution():
    setting = PoissonSetting2()
    pairs = setting.sample_training_pairs(128, seed=42)
    mean, sigma = pairs["m_star"], pairs["sigma_u"]
    rng = torch.get_rng_state()
    fresh = refresh_training_targets(setting, mean, sigma, seed=500)
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.equal(fresh, refresh_training_targets(setting, mean, sigma, seed=500))
    assert not torch.equal(fresh, refresh_training_targets(setting, mean, sigma, seed=501))
    spectrum = rfft2_norm(fresh - pairs["u"])
    assert spectrum[:, ~setting.grid.mask_H].abs().max() < 1e-12
    oracle = setting.sample_oracle_completions(
        pairs["f_obs"] * sigma, 1, torch.Generator().manual_seed(500), sigma
    )
    torch.testing.assert_close(fresh, oracle["u"][:, 0])


def test_early_checks_leave_training_unchanged_and_select_by_step(tmp_path):
    setting = PoissonSetting2()
    data = build_splits(setting, n_train=7, n_val=4, n_test=1, n_completions=2)
    train, val = data["train"], data["val"]

    def run(interval):
        model = LinearFourierOperator(setting.grid, setting.s_hid, data["sigma_u"])
        config = TrainConfig(
            arm="none", lambda_scaled=0, epochs=2, batch_size=2, lr=0.01, weight_decay=0,
            train_draws=4, val_draws=4, validation_seed=42, first_epoch_val_every=interval,
        )
        dest = tmp_path / str(interval)
        train_model(model, setting.grid, train["f_obs"], train["u"], val["f_obs"],
                    primary_targets(val["u"]), config, dest)
        return torch.load(dest / "last.pt", weights_only=True)["model"]

    sparse, dense = run(0), run(1)
    for key in sparse:
        torch.testing.assert_close(sparse[key], dense[key], rtol=0, atol=0)
    checks = json.loads((tmp_path / "1/validation.json").read_text())
    assert [row["step"] for row in checks] == [1, 2, 3, 4, 8]
    best = torch.load(tmp_path / "1/best.pt", weights_only=True)
    assert best["step"] == min(checks, key=lambda row: row["objective"])["step"]


def test_recovery_smoke_pairs_first_epoch_and_preserves_attempts(tmp_path):
    existing = tmp_path / "attempt_001"
    existing.mkdir()
    root = Path(__file__).resolve().parents[1]
    # One CPU thread fixes float32 reduction order, so the shared first epoch
    # is reproducible. Multithreaded runs differ near 1e-6 relative.
    subprocess.run(
        [sys.executable, "scripts/train_recovery.py", "--smoke", "--device", "cpu",
         "--out-dir", str(tmp_path)],
        cwd=root, check=True, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    assert not list(existing.iterdir())
    run = tmp_path / "attempt_002"
    summary = json.loads((run / "recovery_summary.json").read_text())
    for name in ("linear", "fno"):
        fixed, fresh = [
            json.loads((run / name / mode / "none/validation.json").read_text())
            for mode in ("fixed", "fresh")
        ]
        configs = [
            json.loads((run / name / mode / "none/config.json").read_text())
            for mode in ("fixed", "fresh")
        ]
        for key in ("seed", "validation_seed"):
            assert configs[0][key] == configs[1][key]
        # Small tolerances guard against platform-level FFT differences.
        assert [row["epoch"] for row in fixed] == ([0, 1] if name == "linear" else [0, 0, 1])
        for left, right in zip(fixed, fresh, strict=True):
            assert (left["epoch"], left["step"]) == (right["epoch"], right["step"])
            if left["epoch"] == 0:
                assert left == pytest.approx(right, rel=1e-6, abs=1e-7)
        # Tiny FNO predictions can round to the same float32 validation loss.
        losses = [
            json.loads((run / name / mode / "none/history.json").read_text())[-1]["train_loss"]
            for mode in ("fixed", "fresh")
        ]
        assert losses[0] != losses[1]
        steps = ("step_000002", "step_000003") if name == "fno" else ()
        for checkpoint in ("best", *steps, "last"):
            for mode in ("fixed", "fresh"):
                metric = summary[f"{name}/{mode}/none"][checkpoint]
                assert "train_label_projection" in metric and "gate_passed" in metric
                assert metric["T_total_over_T_star"] == pytest.approx(
                    metric["T_H_over_T_star"] + metric["T_Hc_over_T_star"], rel=1e-12
                )
                fields = torch.load(
                    run / name / mode / "none" / f"{checkpoint}_eval_fields.pt", weights_only=True
                )
                assert set(fields) == {"mean_v", "mean_sq", "t_h_per", "t_hc_per"}
                assert fields["t_h_per"].shape == (4,) and fields["t_hc_per"].shape == (4,)
            assert checkpoint in summary[f"{name}/paired/none"]
        for step in steps:
            saved = torch.load(run / name / "fixed/none" / f"{step}.pt", weights_only=True)
            assert saved["step"] == int(step.split("_")[1])
        metrics = json.loads((run / name / "fixed/none/metrics.json").read_text())
        assert metrics["saved_steps"] == ([2, 3] if name == "fno" else [])


def _load_recovery_module():
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    spec = importlib.util.spec_from_file_location("train_recovery", root / "scripts/train_recovery.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _frozen_reference(setting, sigma_u):
    constants = setting.pilot_constants(sigma_u)
    return {
        "scientific_run": True, "status": "validated", "sigma_u": sigma_u,
        "T_star_scaled": constants.T_star_scaled, "lambda_scaled_frozen": constants.lambda_scaled,
        "lambda_orig": constants.lambda_orig,
    }


def test_replication_lambda_holds_original_units_fixed():
    recovery = _load_recovery_module()
    setting = PoissonSetting2()
    frozen = _frozen_reference(setting, 0.07)
    assert recovery.replication_lambda(frozen, 0.07) == pytest.approx(frozen["lambda_scaled_frozen"], rel=1e-12)
    assert recovery.replication_lambda(frozen, 0.077) == pytest.approx(1.1 * frozen["lambda_scaled_frozen"], rel=1e-12)
    broken = {**frozen, "lambda_orig": 2 * frozen["lambda_orig"]}
    with pytest.raises(ValueError):
        recovery.replication_lambda(broken, 0.07)


def test_replication_seed_builds_splits_and_carries_lambda(tmp_path):
    setting = PoissonSetting2()
    sizes = {"n_train": 8, "n_val": 4, "n_test": 2, "n_completions": 2}
    reference = tmp_path / "runs/seed0/attempt_001"
    reference.mkdir(parents=True)
    base = build_splits(setting, seed=0, **sizes)
    frozen = _frozen_reference(setting, base["sigma_u"])
    (reference / "frozen_lambda.json").write_text(json.dumps(frozen))
    (reference / "arguments.json").write_text(json.dumps({**sizes, "seed": 0, "data_path": "unused"}))
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, "scripts/train_recovery.py", "--device", "cpu", "--seed", "3",
         "--reference", str(reference), "--data-dir", str(tmp_path / "data"),
         "--linear-epochs", "2", "--fno-epochs", "2", "--width", "4",
         "--first-epoch-val-every", "1", "--fno-save-steps", "1"],
        cwd=root, check=True, env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    data = torch.load(tmp_path / "data/setting2_seed3.pt", weights_only=False)
    assert data["seed"] == 3 and data["n_train"] == 8
    rebuilt = build_splits(setting, seed=3, **sizes)
    torch.testing.assert_close(data["train"]["u"], rebuilt["train"]["u"])
    args = json.loads((tmp_path / "runs/seed3/attempt_001/arguments.json").read_text())
    assert args["seed"] == 3 and args["sigma_u"] == data["sigma_u"]
    assert args["lambda_orig"] == pytest.approx(frozen["lambda_orig"], rel=1e-12)
    assert args["lambda_scaled"] == pytest.approx(frozen["lambda_orig"] * data["sigma_u"], rel=1e-12)
    assert args["xi_ref"] == pytest.approx(setting.xi_ref, rel=1e-12)
    assert args["lambda_tilde"] == pytest.approx(args["lambda_scaled"] * setting.xi_ref**4, rel=1e-12)
    # Shortened budgets are not the frozen protocol.
    assert args["protocol"] == "development" and args["scientific_run"] is False
    config = json.loads((tmp_path / "runs/seed3/attempt_001/fno/fixed/none/config.json").read_text())
    assert config["seed"] == 3


def test_frozen_protocol_flag_order_and_smoke(monkeypatch):
    recovery = _load_recovery_module()
    monkeypatch.setattr(sys, "argv", ["train_recovery", "--all-arms", "--fno-save-steps", "375", "250"])
    parsed = recovery.parse_args()
    assert parsed.fno_save_steps == [250, 375]
    assert parsed.frozen_protocol is True

    monkeypatch.setattr(sys, "argv", ["train_recovery", "--smoke", "--all-arms"])
    smoke = recovery.parse_args()
    assert smoke.frozen_protocol is False


def test_refresh_seeds_are_reproducible_and_disjoint_across_replications():
    recovery = _load_recovery_module()
    keys = {(seed, epoch): recovery.refresh_seed(seed, epoch)
            for seed in range(4) for epoch in range(1, 80)}
    assert len(set(keys.values())) == len(keys)
    assert all(keys[0, epoch] == 100_000 + epoch for epoch in range(1, 80))
    for pair, key in keys.items():
        assert recovery.refresh_seed(*pair) == key
    setting = PoissonSetting2()
    mean = torch.zeros(3, 32, 32, dtype=torch.float64)
    # These two previously generated the same innovations.
    first = refresh_training_targets(setting, mean, 1.0, keys[1, 2])
    second = refresh_training_targets(setting, mean, 1.0, keys[2, 1])
    assert not torch.equal(first, second)
