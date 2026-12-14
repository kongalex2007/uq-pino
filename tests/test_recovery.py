"""Regression checks for the paired, validation-only recovery experiment."""

import json
import subprocess
import sys
from pathlib import Path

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
    subprocess.run(
        [sys.executable, "scripts/train_recovery.py", "--smoke", "--device", "cpu",
         "--out-dir", str(tmp_path)],
        cwd=root, check=True,
    )
    assert not list(existing.iterdir())
    run = tmp_path / "attempt_002"
    summary = json.loads((run / "recovery_summary.json").read_text())
    for name in ("linear", "fno"):
        fixed, fresh = [
            json.loads((run / name / mode / "none/validation.json").read_text())
            for mode in ("fixed", "fresh")
        ]
        assert fixed[:-1] == fresh[:-1]
        # Tiny FNO predictions can round to the same float32 validation loss.
        losses = [
            json.loads((run / name / mode / "none/history.json").read_text())[-1]["train_loss"]
            for mode in ("fixed", "fresh")
        ]
        assert losses[0] != losses[1]
        for checkpoint in ("best", "last"):
            metric = summary[f"{name}/fresh/none"][checkpoint]
            assert "train_label_projection" in metric and "gate_passed" in metric
