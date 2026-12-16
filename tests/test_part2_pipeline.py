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
    assert p1["spread_survived"] is True
    _assert_finite(p1["initial"]["V_band1"], "p1.initial.V_band1")
    _assert_finite(p1["final"]["V_band1"], "p1.final.V_band1")
    _assert_finite(p1["final"]["V_band2"], "p1.final.V_band2")
    _assert_finite(p1["final"]["rel_l2_mean_error"], "p1.final.rel_l2_mean_error")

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
    assert _assert_finite(
        p3["stage2_budget_projection"]["total_projected_hours"],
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
