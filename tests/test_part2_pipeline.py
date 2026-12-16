"""End-to-end integration tests for the Part II CLI pipeline (Stages 0, 1, 2 & evaluation).

All temporary datasets, training attempts, evaluation reports, and plots are written strictly
inside pytest `tmp_path`, leaving repository `runs/` and `data/` completely untouched.
"""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run_script(script_name: str, args: list[str], *, expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [sys.executable, str(ROOT / "scripts" / script_name), *args]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if expect_ok and proc.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
        )
    return proc


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _assert_nonempty_files(paths: list[Path]) -> None:
    for p in paths:
        assert p.is_file(), f"Missing expected file: {p}"
        assert p.stat().st_size > 0, f"Expected non-empty file: {p}"


def _assert_finite(value: object, name: str) -> float:
    assert value is not None and value != "", f"{name} is missing/empty"
    v = float(value)  # type: ignore[arg-type]
    assert math.isfinite(v), f"{name} is not finite: {value!r}"
    return v


def test_check_part2_math_fast_exits_zero(tmp_path: Path) -> None:
    json_out = tmp_path / "stage0_fast.json"
    _run_script("check_part2_math.py", ["--fast", "--device", "cpu", "--json-out", str(json_out)])
    assert json_out.is_file()
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["all_passed"] is True
    assert len(report["checks"]) == 6
    assert all(bool(c["passed"]) for c in report["checks"])


def test_pilot_part2_smoke_writes_finite_summary(tmp_path: Path) -> None:
    pilot_root = tmp_path / "pilot"
    _run_script(
        "pilot_part2.py",
        ["--smoke", "--device", "cpu", "--output-root", str(pilot_root)],
    )
    attempt_dir = pilot_root / "attempt_001"
    summary_path = attempt_dir / "pilot_summary.json"
    _assert_nonempty_files([attempt_dir / "arguments.json", summary_path])

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["smoke"] is True

    p1 = summary["pilot_1_spread_survival"]
    assert isinstance(p1["spread_survived"], bool)
    assert isinstance(p1["spread_survived_selected"], bool)
    assert isinstance(p1["spread_survived_last"], bool)
    assert p1["spread_survived"] == (p1["spread_survived_selected"] and p1["spread_survived_last"])
    for ckpt_key, gate_key in (("selected", "selected_gate"), ("last", "last_gate")):
        stats = p1[ckpt_key]
        gate = p1[gate_key]
        assert isinstance(gate["band1_passed"], bool)
        assert isinstance(gate["band2_passed"], bool)
        assert gate["spread_survived"] == (gate["band1_passed"] and gate["band2_passed"])
        assert gate["gate_thresholds"] == {"min_v_over_e": 0.1, "min_survival_ratio": 1e-3}
        assert _assert_finite(gate["survival_ratio_band1"], f"{gate_key}.survival_ratio_band1") > 0.0
        assert _assert_finite(gate["survival_ratio_band2"], f"{gate_key}.survival_ratio_band2") > 0.0
        _assert_finite(stats["V_band1"], f"{ckpt_key}.V_band1")
        _assert_finite(stats["V_band2"], f"{ckpt_key}.V_band2")
        e1 = _assert_finite(stats["E_band1"], f"{ckpt_key}.E_band1")
        e2 = _assert_finite(stats["E_band2"], f"{ckpt_key}.E_band2")
        e1_raw = _assert_finite(stats["E_raw_band1"], f"{ckpt_key}.E_raw_band1")
        e2_raw = _assert_finite(stats["E_raw_band2"], f"{ckpt_key}.E_raw_band2")
        assert 0.0 <= e1 <= e1_raw + 1e-12
        assert 0.0 <= e2 <= e2_raw + 1e-12
        _assert_finite(stats["rel_l2_mean_error"], f"{ckpt_key}.rel_l2_mean_error")
    _assert_finite(p1["initial"]["V_band1"], "p1.initial.V_band1")
    _assert_finite(p1["initial"]["V_band2"], "p1.initial.V_band2")

    p2 = summary["pilot_2_unbiased_mean_stability"]
    assert p2["all_finite"] is True
    _assert_finite(p2["negative_batch_fraction"], "p2.negative_batch_fraction")
    _assert_finite(p2["grad_norm_median"], "p2.grad_norm_median")
    _assert_finite(p2["grad_norm_max"], "p2.grad_norm_max")

    p3 = summary["pilot_3_darcy_regime_b_timing"]
    assert p3["data_grid"] == 32
    assert p3["phys_grid"] == 128
    assert p3["dealiased_pad_grid"] == 192
    assert _assert_finite(p3["step_seconds_mean"], "p3.step_seconds_mean") > 0.0
    assert _assert_finite(p3["step_ms_mean"], "p3.step_ms_mean") > 0.0
    assert _assert_finite(p3["regime_a_step_seconds_mean"], "p3.regime_a_step_seconds_mean") > 0.0
    assert _assert_finite(p3["regime_a_step_ms_mean"], "p3.regime_a_step_ms_mean") > 0.0
    assert p3["val_n_samples"] == 8
    assert p3["val_n_draws"] == 4
    assert _assert_finite(p3["val_pass_seconds_mean"], "p3.val_pass_seconds_mean") > 0.0
    assert _assert_finite(p3["val_pass_ms_mean"], "p3.val_pass_ms_mean") > 0.0
    proj = p3["stage2_budget_projection"]
    assert _assert_finite(proj["validation_hours"], "p3.stage2_budget_projection.validation_hours") > 0.0
    assert _assert_finite(
        proj["measured_regime_a_to_regime_b_ratio"],
        "p3.stage2_budget_projection.measured_regime_a_to_regime_b_ratio",
    ) > 0.0
    assert _assert_finite(
        proj["total_projected_hours"],
        "p3.stage2_budget_projection.total_projected_hours",
    ) > 0.0


def test_poisson_end_to_end_train_evaluate_and_plot_only(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    dataset_path = tmp_path / "poisson.pt"

    _run_script(
        "train_part2.py",
        [
            "--experiment",
            "poisson_mismatch",
            "--smoke",
            "--device",
            "cpu",
            "--arms",
            "none",
            "sample",
            "--residual-modes",
            "exact",
            "fd5",
            "--lambda-tildes",
            "0.01",
            "--output-root",
            str(runs_root),
            "--dataset",
            str(dataset_path),
        ],
    )

    attempt_dir = runs_root / "poisson" / "poisson_mismatch" / "seed0" / "attempt_001"
    _assert_nonempty_files(
        [
            dataset_path,
            attempt_dir / "arguments.json",
            attempt_dir / "manifest.json",
            attempt_dir / "summary.json",
        ]
    )
    train_manifest = json.loads((attempt_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(train_manifest["runs"]) == 3
    for rec in train_manifest["runs"]:
        _assert_nonempty_files(
            [
                attempt_dir / rec["best_checkpoint"],
                attempt_dir / rec["last_checkpoint"],
                attempt_dir / rec["history_path"],
            ]
        )

    eval_parent = tmp_path / "eval_val"
    _run_script(
        "evaluate_part2.py",
        [
            "--run",
            str(attempt_dir),
            "--split",
            "val",
            "--draws",
            "4",
            "--n-boot",
            "50",
            "--device",
            "cpu",
            "--out-dir",
            str(eval_parent),
        ],
    )
    eval_dir = eval_parent / "attempt_001"
    _assert_nonempty_files(
        [
            eval_dir / "manifest.json",
            eval_dir / "band_metrics.csv",
            eval_dir / "contrasts.csv",
            eval_dir / "llla_metrics.csv",
            eval_dir / "llla_diagnostics.json",
            eval_dir / "conformal.csv",
            eval_dir / "summary.md",
        ]
    )

    llla_diag = json.loads((eval_dir / "llla_diagnostics.json").read_text(encoding="utf-8"))
    assert llla_diag["all_loewner_passed"] is True
    assert len(llla_diag["loewner_checks"]) > 0
    assert all(bool(v["passed"]) for v in llla_diag["loewner_checks"].values())

    # Check generated figures (.pdf and .png) exist and are non-empty
    fig_dir = eval_dir / "figures"
    pdfs = sorted(fig_dir.glob("*.pdf"))
    pngs = sorted(fig_dir.glob("*.png"))
    assert len(pdfs) >= 3, f"Expected >= 3 PDF figures, got {pdfs}"
    assert len(pngs) >= 3, f"Expected >= 3 PNG figures, got {pngs}"
    _assert_nonempty_files(pdfs + pngs)

    # Band 3 on band-limited Poisson at N=64 must be marked measurable=False with spurious power and blank r_B
    band_rows = _read_csv(eval_dir / "band_metrics.csv")
    b3_64_rows = [
        r
        for r in band_rows
        if r["input_family"] == "fixed_bandlimited"
        and int(r["grid_n"]) == 64
        and r["band"] == "band3"
    ]
    assert len(b3_64_rows) > 0
    for r in b3_64_rows:
        assert r["measurable"] == "False"
        assert r["r_B"] == ""
        assert r["log_r_B"] == ""
        assert r["abs_log_r_B"] == ""
        assert r["ratio_status"] == "unmeasurable"
        sp = _assert_finite(r["spurious_power_B"], "spurious_power_B")
        assert sp >= 0.0

    # --plot-only regenerates figures into a fresh output directory without re-running inference
    replot_dir = tmp_path / "replot"
    _run_script(
        "evaluate_part2.py",
        ["--plot-only", str(eval_dir), "--out-dir", str(replot_dir)],
    )
    re_pdfs = sorted(replot_dir.glob("*.pdf"))
    re_pngs = sorted(replot_dir.glob("*.png"))
    assert [p.name for p in re_pdfs] == [p.name for p in pdfs]
    assert [p.name for p in re_pngs] == [p.name for p in pngs]
    _assert_nonempty_files(re_pdfs + re_pngs)


def test_darcy_pno_deep_ensemble_multiseed_test_eval_and_compare(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    ds_s1 = tmp_path / "darcy_s1.pt"
    ds_s2 = tmp_path / "darcy_s2.pt"

    # 1. Seed 1 PNO (none + sample across raw & h_minus_2)
    _run_script(
        "train_part2.py",
        [
            "--experiment",
            "darcy_core",
            "--smoke",
            "--device",
            "cpu",
            "--seed",
            "1",
            "--arms",
            "none",
            "sample",
            "--preconditioners",
            "raw",
            "h_minus_2",
            "--lambda-tildes",
            "0.01",
            "--output-root",
            str(runs_root),
            "--dataset",
            str(ds_s1),
        ],
    )
    s1_pno_attempt = runs_root / "darcy" / "darcy_core" / "seed1" / "attempt_001"
    assert (s1_pno_attempt / "manifest.json").is_file()

    # 2. Seed 1 Deep Ensemble (none + deterministic, raw) sharing ds_s1
    _run_script(
        "train_part2.py",
        [
            "--experiment",
            "darcy_core",
            "--model-family",
            "deep_ensemble",
            "--smoke",
            "--device",
            "cpu",
            "--seed",
            "1",
            "--arms",
            "none",
            "deterministic",
            "--preconditioners",
            "raw",
            "--lambda-tildes",
            "0.01",
            "--output-root",
            str(runs_root),
            "--dataset",
            str(ds_s1),
        ],
    )
    s1_de_attempt = runs_root / "darcy" / "darcy_core" / "seed1" / "attempt_002"
    assert (s1_de_attempt / "manifest.json").is_file()

    # 3. Seed 2 PNO via --multi-seed-from <s1_pno_attempt>
    _run_script(
        "train_part2.py",
        [
            "--experiment",
            "darcy_core",
            "--smoke",
            "--device",
            "cpu",
            "--seed",
            "2",
            "--multi-seed-from",
            str(s1_pno_attempt),
            "--output-root",
            str(runs_root),
            "--dataset",
            str(ds_s2),
        ],
    )
    s2_pno_attempt = runs_root / "darcy" / "darcy_core" / "seed2" / "attempt_001"
    s2_manifest = json.loads((s2_pno_attempt / "manifest.json").read_text(encoding="utf-8"))
    assert len(s2_manifest["runs"]) == 3

    # 4. Evaluate seed 1 PNO on val & test
    s1_val_parent = tmp_path / "eval_s1_val"
    s1_test_parent = tmp_path / "eval_s1_test"
    for split, parent in (("val", s1_val_parent), ("test", s1_test_parent)):
        _run_script(
            "evaluate_part2.py",
            [
                "--run",
                str(s1_pno_attempt),
                "--split",
                split,
                "--draws",
                "4",
                "--n-boot",
                "50",
                "--device",
                "cpu",
                "--out-dir",
                str(parent),
            ],
        )
    s1_val_eval = s1_val_parent / "attempt_001"
    s1_test_eval = s1_test_parent / "attempt_001"

    # Darcy LLLA Loewner bound must pass on both val and test
    for ed in (s1_val_eval, s1_test_eval):
        diag = json.loads((ed / "llla_diagnostics.json").read_text(encoding="utf-8"))
        assert diag["all_loewner_passed"] is True
        assert len(diag["loewner_checks"]) > 0

    # --split test must include newly_revealed_fine rows
    test_band_rows = _read_csv(s1_test_eval / "band_metrics.csv")
    test_families = {r["input_family"] for r in test_band_rows}
    assert "fixed_bandlimited" in test_families
    assert "newly_revealed_fine" in test_families
    test_contrast_rows = _read_csv(s1_test_eval / "contrasts.csv")
    assert "newly_revealed_fine" in {r["input_family"] for r in test_contrast_rows}

    # 5. Evaluate seed 1 Deep Ensemble on val (check both corrected and raw error modes)
    s1_de_val_parent = tmp_path / "eval_s1_de_val"
    _run_script(
        "evaluate_part2.py",
        [
            "--run",
            str(s1_de_attempt),
            "--split",
            "val",
            "--draws",
            "4",
            "--n-boot",
            "50",
            "--device",
            "cpu",
            "--out-dir",
            str(s1_de_val_parent),
        ],
    )
    s1_de_val_eval = s1_de_val_parent / "attempt_001"
    de_band_rows = _read_csv(s1_de_val_eval / "band_metrics.csv")
    de_error_modes = {r["error_mode"] for r in de_band_rows}
    assert {"corrected", "raw"}.issubset(de_error_modes)
    de_contrast_rows = _read_csv(s1_de_val_eval / "contrasts.csv")
    assert {"corrected", "raw"}.issubset({r["error_mode"] for r in de_contrast_rows})

    # 6. Evaluate seed 2 PNO on val
    s2_val_parent = tmp_path / "eval_s2_val"
    _run_script(
        "evaluate_part2.py",
        [
            "--run",
            str(s2_pno_attempt),
            "--split",
            "val",
            "--draws",
            "4",
            "--n-boot",
            "50",
            "--device",
            "cpu",
            "--out-dir",
            str(s2_val_parent),
        ],
    )
    s2_val_eval = s2_val_parent / "attempt_001"

    # 7. --compare across seeds 1 & 2 on val
    compare_parent = tmp_path / "between_seeds"
    _run_script(
        "evaluate_part2.py",
        [
            "--compare",
            str(s1_val_eval),
            str(s2_val_eval),
            "--out-dir",
            str(compare_parent),
        ],
    )
    compare_dir = compare_parent / "attempt_001"
    _assert_nonempty_files(
        [
            compare_dir / "between_seeds_band_metrics.csv",
            compare_dir / "between_seeds_contrasts.csv",
            compare_dir / "between_seeds_llla.csv",
            compare_dir / "between_seeds_conformal.csv",
            compare_dir / "sources.json",
            compare_dir / "summary.md",
        ]
    )
    agg_band = _read_csv(compare_dir / "between_seeds_band_metrics.csv")
    assert len(agg_band) > 0
    two_seed_rows = [r for r in agg_band if int(r["n_seeds"]) == 2]
    assert len(two_seed_rows) == len(agg_band)
    for r in two_seed_rows:
        _assert_finite(r["E_B_mean"], "E_B_mean")
        _assert_finite(r["V_B_mean"], "V_B_mean")
        _assert_finite(r["E_B_sd"], "E_B_sd")
        _assert_finite(r["V_B_sd"], "V_B_sd")

    agg_contrasts = _read_csv(compare_dir / "between_seeds_contrasts.csv")
    assert len(agg_contrasts) > 0
    for r in agg_contrasts:
        assert int(r["n_seeds"]) == 2
        _assert_finite(r["dlog_V_mean"], "dlog_V_mean")
        _assert_finite(r["dlog_V_sd"], "dlog_V_sd")

    # 8. --compare must refuse mixing val and test reports
    bad_compare = _run_script(
        "evaluate_part2.py",
        [
            "--compare",
            str(s1_val_eval),
            str(s1_test_eval),
            "--out-dir",
            str(tmp_path / "between_seeds_mixed"),
        ],
        expect_ok=False,
    )
    assert bad_compare.returncode != 0
    assert "mix val and test" in (bad_compare.stderr + bad_compare.stdout).lower()


def test_mc_debiased_validation_selection_and_defaults() -> None:
    """Verify MC-debiased validation error in evaluate_pno_validation and n_val_draws=64 default."""
    import torch

    from uq_pino.fourier import FourierGrid
    from uq_pino.part2_train import Part2TrainConfig, evaluate_pno_validation

    assert Part2TrainConfig().n_val_draws == 64

    class _StubPNO(torch.nn.Module):
        def __init__(self, true_u: torch.Tensor, bias: float, noise_std: float) -> None:
            super().__init__()
            self.use_latent = True
            self.dropout_mode = "none"
            self.dropout_p = 0.0
            self.true_u = true_u
            self.bias = bias
            self.noise_std = noise_std

        def sample(
            self,
            x: torch.Tensor,
            n_draws: int,
            generator: torch.Generator | None = None,
            mc_dropout: bool = False,
        ) -> torch.Tensor:
            del mc_dropout
            b, _, h, w = x.shape
            base = self.true_u[:b] + self.bias
            noise = torch.randn((b, n_draws, h, w), generator=generator, dtype=base.dtype) * self.noise_std
            return base.unsqueeze(1) + noise

    gen = torch.Generator().manual_seed(123)
    val_u = torch.randn((8, 32, 32), generator=gen, dtype=torch.float64)
    val_u = val_u - val_u.mean(dim=(-2, -1), keepdim=True)
    val_x = torch.zeros((8, 1, 32, 32), dtype=torch.float64)
    grid32 = FourierGrid.create(n=32, dtype=torch.float64)

    # Zero-bias noisy predictor: raw error is ~ noise_std / sqrt(M), while debiased error is ~0 (clamped)
    noisy_unbiased = _StubPNO(val_u, bias=0.0, noise_std=0.5)
    m_unbiased = evaluate_pno_validation(
        noisy_unbiased,  # type: ignore[arg-type]
        val_x,
        val_u,
        grid32,
        n_val_draws=64,
        batch_size=8,
        val_seed=99,
    )
    assert m_unbiased["val_rel_l2_raw_mean_error"] > 0.04
    assert m_unbiased["val_rel_l2_mean_error"] < 0.02
    assert m_unbiased["val_nonpositive_debiased_frac"] > 0.0

    # Biased predictor with spread: verify exact debiased <= raw and finite keys
    biased = _StubPNO(val_u, bias=0.3, noise_std=0.4)
    m_biased = evaluate_pno_validation(
        biased,  # type: ignore[arg-type]
        val_x,
        val_u,
        grid32,
        n_val_draws=64,
        batch_size=4,
        val_seed=99,
    )
    assert m_biased["val_rel_l2_mean_error"] < m_biased["val_rel_l2_raw_mean_error"]
    assert 0.0 <= m_biased["val_nonpositive_debiased_frac"] <= 1.0


def test_darcy_unlabeled_preset_and_pilot_spread_gate() -> None:
    """Verify darcy_unlabeled preset in train_part2.py and spread_survived gate in pilot_part2.py."""
    import importlib.util

    def _load_script(name: str):
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    train_mod = _load_script("train_part2")
    assert "darcy_unlabeled" in train_mod.EXPERIMENTS
    p_du = train_mod.get_experiment_preset("darcy_unlabeled", None)
    p_pu = train_mod.get_experiment_preset("poisson_unlabeled", None)
    assert p_du.pde == "darcy"
    assert p_du.regime == "A"
    assert p_du.phys_grid_n == 32
    assert p_du.use_unlabeled_physics is True
    assert p_du.preconditioners == ("raw", "h_minus_2")
    assert p_du.residual_modes == ("darcy_dealiased",)
    assert p_du.pno_arms == p_pu.pno_arms == ("none", "sample", "finite_mean", "unbiased_mean")
    assert p_du.de_arms == p_pu.de_arms == ("none", "deterministic")

    pilot_mod = _load_script("pilot_part2")
    init = {"V_band1": 1.0, "V_band2": 1.0}
    # Passing case: V_band1 > 0 and Band 2 meets V/E >= 0.1 and V_final/V_init >= 1e-3
    g_pass = pilot_mod.evaluate_spread_survival_gate(
        init, {"V_band1": 1e-4, "E_band1": 1.0, "V_band2": 0.12, "E_band2": 1.0}
    )
    assert g_pass["spread_survived"] is True
    assert g_pass["band1_passed"] is True
    assert g_pass["band2_passed"] is True
    assert g_pass["gate_thresholds"] == {"min_v_over_e": 0.1, "min_survival_ratio": 1e-3}
    # Fails tightened V_band2 / E_band2 < 0.1 on Band 2
    g_fail_ratio = pilot_mod.evaluate_spread_survival_gate(
        init, {"V_band1": 0.05, "E_band1": 1.0, "V_band2": 0.05, "E_band2": 1.0}
    )
    assert g_fail_ratio["spread_survived"] is False
    assert g_fail_ratio["band1_passed"] is True
    assert g_fail_ratio["band2_passed"] is False
    # Fails V_band2_final / V_band2_init < 1e-3 on Band 2 (even if V_band2 / E_band2 >= 0.1)
    g_fail_surv = pilot_mod.evaluate_spread_survival_gate(
        init, {"V_band1": 0.05, "E_band1": 1.0, "V_band2": 5e-4, "E_band2": 1e-3}
    )
    assert g_fail_surv["spread_survived"] is False
    assert g_fail_surv["band1_passed"] is True
    assert g_fail_surv["band2_passed"] is False
    # Fails V_band1 <= 0.0
    g_fail_b1 = pilot_mod.evaluate_spread_survival_gate(
        init, {"V_band1": 0.0, "E_band1": 1.0, "V_band2": 0.2, "E_band2": 1.0}
    )
    assert g_fail_b1["spread_survived"] is False
    assert g_fail_b1["band1_passed"] is False
    assert g_fail_b1["band2_passed"] is True


def test_edge_of_grid_lambda_selection_and_multi_dir_sweeps(tmp_path: Path) -> None:
    """Verify §4.3 edge-of-grid 0.5% rule and multi-directory --multi-seed-from support."""
    from uq_pino.part2_train import group_key_for_run, select_best_lambda_from_sweeps

    def _rec(arm: str, precond: str, lt: float, err: float) -> dict[str, object]:
        return {
            "run_id": f"pno__{arm}__{precond}__exact__lt{lt:g}",
            "model_family": "pno",
            "arm": arm,
            "preconditioner": precond,
            "sobolev_s": 0.0 if precond == "raw" else 2.0,
            "residual_mode": "exact",
            "lambda_tilde": lt,
            "lambda_scaled": lt,
            "lambda_orig": lt,
            "val_rel_l2_mean_error": err,
            "val_es_l2": err,
        }

    base_dir = tmp_path / "sweep_base"
    ext_dir = tmp_path / "sweep_ext"
    base_dir.mkdir()
    ext_dir.mkdir()

    base_runs = [
        _rec("none", "raw", 0.0, 0.2000),
        # Upper boundary hit (1.0), extension at 10.0 improves by only 0.4% (< 0.5% -> rejected)
        _rec("sample", "raw", 1e-3, 0.1500),
        _rec("sample", "raw", 1e-2, 0.1300),
        _rec("sample", "raw", 1e-1, 0.1100),
        _rec("sample", "raw", 1.0, 0.1000),
        # Lower boundary hit (1e-3), extension at 1e-4 improves by 1.0% (> 0.5% -> adopted)
        _rec("finite_mean", "raw", 1e-3, 0.1000),
        _rec("finite_mean", "raw", 1e-2, 0.1100),
        _rec("finite_mean", "raw", 1e-1, 0.1200),
        _rec("finite_mean", "raw", 1.0, 0.1300),
        # Interior winner (1e-2): no boundary hit even if extension run exists
        _rec("unbiased_mean", "raw", 1e-3, 0.1200),
        _rec("unbiased_mean", "raw", 1e-2, 0.0950),
        _rec("unbiased_mean", "raw", 1e-1, 0.1100),
        _rec("unbiased_mean", "raw", 1.0, 0.1250),
    ]
    ext_runs = [
        _rec("sample", "raw", 10.0, 0.0996),  # 0.4% improvement -> reject
        _rec("finite_mean", "raw", 1e-4, 0.0990),  # 1.0% improvement -> adopt
        _rec("unbiased_mean", "raw", 10.0, 0.0500),  # ignored because base winner is interior
    ]

    (base_dir / "manifest.json").write_text(json.dumps({"runs": base_runs}), encoding="utf-8")
    (ext_dir / "manifest.json").write_text(json.dumps({"runs": ext_runs}), encoding="utf-8")

    selected = select_best_lambda_from_sweeps([base_dir, ext_dir])

    g_none = selected[group_key_for_run("pno", "none", "raw", "exact")]
    assert g_none["lambda_tilde"] == 0.0
    assert g_none["boundary_hit"] is False
    assert g_none["extension_adopted"] is False

    g_sample = selected[group_key_for_run("pno", "sample", "raw", "exact")]
    assert g_sample["lambda_tilde"] == 1.0
    assert g_sample["boundary_hit"] is True
    assert g_sample["boundary_side"] == "upper"
    assert g_sample["extension_evaluated"] is True
    assert g_sample["extension_adopted"] is False

    g_fm = selected[group_key_for_run("pno", "finite_mean", "raw", "exact")]
    assert g_fm["lambda_tilde"] == 1e-4
    assert g_fm["boundary_hit"] is True
    assert g_fm["boundary_side"] == "lower"
    assert g_fm["extension_evaluated"] is True
    assert g_fm["extension_adopted"] is True

    g_um = selected[group_key_for_run("pno", "unbiased_mean", "raw", "exact")]
    assert g_um["lambda_tilde"] == 1e-2
    assert g_um["boundary_hit"] is False
    assert g_um["extension_evaluated"] is False
    assert g_um["extension_adopted"] is False

    # Verify CLI --multi-seed-from accepts multiple directories and applies the merged selection
    runs_root = tmp_path / "runs_multi"
    ds_path = tmp_path / "poisson_multi.pt"
    _run_script(
        "train_part2.py",
        [
            "--experiment",
            "poisson_mismatch",
            "--smoke",
            "--device",
            "cpu",
            "--seed",
            "1",
            "--arms",
            "none",
            "sample",
            "finite_mean",
            "--residual-modes",
            "exact",
            "--multi-seed-from",
            str(base_dir),
            str(ext_dir),
            "--output-root",
            str(runs_root),
            "--dataset",
            str(ds_path),
        ],
    )
    attempt_dir = runs_root / "poisson" / "poisson_mismatch" / "seed1" / "attempt_001"
    args_json = json.loads((attempt_dir / "arguments.json").read_text(encoding="utf-8"))
    assert args_json["multi_seed_from"] == [str(base_dir), str(ext_dir)]
    manifest = json.loads((attempt_dir / "manifest.json").read_text(encoding="utf-8"))
    by_arm = {r["arm"]: r["lambda_tilde"] for r in manifest["runs"]}
    assert by_arm["none"] == 0.0
    assert by_arm["sample"] == 1.0
    assert by_arm["finite_mean"] == 1e-4


def test_poisson_mismatch_multi_seed_includes_matched_exact_lambda() -> None:
    """Section 4.3: poisson_mismatch multi-seed replication pairs own lambda* with matched exact lambda*."""
    import importlib.util
    from uq_pino.part2_train import group_key_for_run

    spec = importlib.util.spec_from_file_location(
        "train_part2_mod", Path(__file__).resolve().parents[1] / "scripts" / "train_part2.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_part2_mod"] = mod
    spec.loader.exec_module(mod)

    selected = {
        group_key_for_run("pno", "sample", "raw", "exact"): {"lambda_tilde": 0.01},
        group_key_for_run("pno", "sample", "raw", "target_shifted"): {"lambda_tilde": 1e-4},
        group_key_for_run("pno", "sample", "raw", "fd5"): {"lambda_tilde": 0.01},  # equals exact -> deduped
        group_key_for_run("pno", "finite_mean", "raw", "exact"): {"lambda_tilde": 1.0},
        group_key_for_run("pno", "finite_mean", "raw", "target_shifted"): {"lambda_tilde": 1e-4},
        group_key_for_run("pno", "finite_mean", "raw", "fd5"): {"lambda_tilde": 1e-3},
    }
    plan = mod._build_fit_plan(
        experiment="poisson_mismatch",
        model_family="pno",
        arms=("none", "sample", "finite_mean"),
        preconditioners=("raw",),
        residual_modes=("exact", "target_shifted", "fd5"),
        lambda_tildes=(1e-3, 1e-2, 1e-1, 1.0),
        dropout_mode="none",
        dropout_p=0.0,
        latent_mode="band_limited",
        downsample_mode="spectral",
        selected_by_group=selected,
    )
    by_pair: dict[tuple[str, str], list[float]] = {}
    for item in plan:
        by_pair.setdefault((item.arm, item.residual_mode), []).append(item.lambda_tilde)

    assert by_pair[("none", "exact")] == [0.0]
    assert by_pair[("sample", "exact")] == [0.01]
    assert by_pair[("sample", "target_shifted")] == [1e-4, 0.01]
    assert by_pair[("sample", "fd5")] == [0.01]  # deduplicated when own == exact
    assert by_pair[("finite_mean", "exact")] == [1.0]
    assert by_pair[("finite_mean", "target_shifted")] == [1e-4, 1.0]
    assert by_pair[("finite_mean", "fd5")] == [1e-3, 1.0]
