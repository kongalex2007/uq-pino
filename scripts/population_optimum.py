#!/usr/bin/env python3
"""Solve the linear population optimum J_c(b) and compare against seeds 1-2 held-out test results.

Writes CSV/JSON tables, a markdown summary, and publication-quality figures (PNG + PDF)
under a new runs/exploratory/population_optimum/attempt_NNN/ directory.
Reads ONLY cached evaluation reports (never touches any data/*.pt test splits).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from train_baselines import dump_json, reserve_attempt
from uq_pino.losses import combined_energy_score, physics_loss_full_sample, poisson_residual_hat
from uq_pino.models import LinearFourierOperator
from uq_pino.poisson import PoissonSetting2
from uq_pino.population import ARM_C_VALUES, PopulationSpec, solve_population_optimum

DEFAULT_OUT_PARENT = Path("runs/exploratory/population_optimum")
FROZEN_REFERENCE = Path("runs/section_5_2/seed0/attempt_004/frozen_lambda.json")
SEED_SOURCES = {
    1: {
        "args": Path("runs/section_5_2/seed1/attempt_001/arguments.json"),
        "report": Path("runs/test_evaluation/seed1/attempt_001/report"),
    },
    2: {
        "args": Path("runs/section_5_2/seed2/attempt_001/arguments.json"),
        "report": Path("runs/test_evaluation/seed2/attempt_001/report"),
    },
}
GROUPS: tuple[tuple[str, str, str, str], ...] = (
    ("linear", "fixed", "best", "Linear · fixed (best)"),
    ("linear", "fresh", "best", "Linear · refreshed (best)"),
    ("fno", "fixed", "best", "FNO · fixed (best*)"),
    ("fno", "fixed", "step_000250", "FNO · fixed (step 250)"),
    ("fno", "fresh", "best", "FNO · refreshed (best)"),
)
BIASED_ARMS: tuple[str, ...] = ("full_sample", "mean_4", "mean_16")
ALL_COMPARE_ARMS: tuple[str, ...] = (
    "none",
    "full_sample",
    "mean_4",
    "mean_16",
    "unbiased_mean",
    "observed_sample",
)
ARM_LABELS = {
    "none": "None (c=0)",
    "full_sample": "Full sample (c=1)",
    "mean_4": "Mean of 4 (c=1/4)",
    "mean_16": "Mean of 16 (c=1/16)",
    "unbiased_mean": "Unbiased mean (c=0)",
    "observed_sample": "Observed sample (c=0)",
}
ARM_COLORS = {
    "full_sample": "#BD552B",
    "mean_4": "#14655D",
    "mean_16": "#524F96",
    "none": "#5A6570",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV to {path}.")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def verify_objective_monte_carlo(
    setting: PoissonSetting2,
    spec: PopulationSpec,
    lambda_scaled: float,
    c: float = 1.0,
    n_inputs: int = 40_000,
    batch_size: int = 1000,
    seed: int = 2026,
) -> dict[str, float]:
    """Verify exact J_c(b^*) against unbiased D=2 Monte Carlo using src/uq_pino/losses.py."""
    sol = solve_population_optimum(spec, lambda_scaled, c)
    grid = setting.grid
    model = LinearFourierOperator(grid, setting.s_hid, spec.sigma_u)
    with torch.no_grad():
        model.set_oracle_gains_for_verification(grid)
        model.beta.mul_(torch.from_numpy(sol.scale).to(dtype=grid.dtype))

        gen = torch.Generator(device=grid.device).manual_seed(seed)
        fields, pairs, physs = [], [], []
        n_batches = math.ceil(n_inputs / batch_size)
        for b in range(n_batches):
            cur = min(batch_size, n_inputs - b * batch_size)
            f_raw, _ = setting.sample_observed_forcing((cur,), generator=gen)
            oracle = setting.sample_oracle_completions(
                f_raw, n_draws=1, generator=gen, sigma_u=spec.sigma_u
            )
            f_obs = oracle["f_obs"]
            y = oracle["u"][:, 0]
            U = model.sample(f_obs, 2, grid, generator=gen)
            es = combined_energy_score(U, y, grid)
            R = poisson_residual_hat(U, f_obs, grid)
            ph = physics_loss_full_sample(R, grid)
            fields.append(es.field.cpu().numpy())
            pairs.append(es.pair_sum.cpu().numpy())
            physs.append((lambda_scaled * c * ph).cpu().numpy())

    f_arr = np.concatenate(fields)
    p_arr = np.concatenate(pairs)
    ph_arr = np.concatenate(physs)
    tot_arr = f_arr + p_arr + ph_arr

    ex = sol.breakdown
    n = float(tot_arr.size)
    return {
        "n_inputs": int(n),
        "draws_per_input": 2,
        "c": float(c),
        "field_exact": ex.field_es,
        "field_mc": float(f_arr.mean()),
        "field_se": float(f_arr.std(ddof=1) / math.sqrt(n)),
        "field_rel_err": abs(float(f_arr.mean()) - ex.field_es) / ex.field_es,
        "pair_exact": ex.pair_es,
        "pair_mc": float(p_arr.mean()),
        "pair_se": float(p_arr.std(ddof=1) / math.sqrt(n)),
        "pair_rel_err": abs(float(p_arr.mean()) - ex.pair_es) / ex.pair_es,
        "physics_exact": ex.physics,
        "physics_mc": float(ph_arr.mean()),
        "physics_se": float(ph_arr.std(ddof=1) / math.sqrt(n)),
        "physics_rel_err": abs(float(ph_arr.mean()) - ex.physics) / ex.physics,
        "total_exact": ex.total,
        "total_mc": float(tot_arr.mean()),
        "total_se": float(tot_arr.std(ddof=1) / math.sqrt(n)),
        "total_rel_err": abs(float(tot_arr.mean()) - ex.total) / ex.total,
    }


def load_held_out_reports() -> tuple[dict, dict, dict]:
    """Load estimates, contrasts, and modal ratios for seeds 1 and 2 from cached test reports."""
    est_by_seed: dict[int, dict] = {}
    con_by_seed: dict[int, dict] = {}
    mode_by_seed: dict[int, dict] = {}
    for seed, paths in SEED_SOURCES.items():
        report = paths["report"]
        est = {}
        for r in read_csv(report / "estimates.csv"):
            key = (r["model"], r["policy"], r["checkpoint"], r["arm"], r["metric"])
            est[key] = float(r["estimate"])
        con = {}
        for r in read_csv(report / "contrasts.csv"):
            key = (r["model"], r["policy"], r["checkpoint"], r["arm"], r["reference"], r["metric"])
            con[key] = float(r["estimate"])
        modes = {}
        for r in read_csv(report / "modes.csv"):
            key = (r["model"], r["policy"], r["checkpoint"], r["arm"], int(r["kx"]), int(r["ky"]))
            modes[key] = float(r["mode_variance_ratio"])
        est_by_seed[seed] = est
        con_by_seed[seed] = con
        mode_by_seed[seed] = modes
    return est_by_seed, con_by_seed, mode_by_seed


def save_figure(fig: Figure, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")


def plot_aggregate_and_shells(
    out: Path,
    theory_by_arm: dict[str, object],
    agg_rows: list[dict],
    shell_rows: list[dict],
) -> None:
    fig = Figure(figsize=(12.2, 5.2), layout="constrained")
    ax_agg, ax_shell = fig.subplots(1, 2, width_ratios=[1.05, 1.15])

    # Panel A: Aggregate T_H / T_* and R_L2 for biased arms (2-seed held-out test means vs theory)
    agg_lookup = {
        (r["model"], r["policy"], r["checkpoint"], r["arm"]): r
        for r in agg_rows
    }
    group_styles = [
        (("linear", "fixed", "best"), "Linear · fixed", "o", "#14655D", -0.22),
        (("linear", "fresh", "best"), "Linear · fresh", "s", "#3B9A8C", -0.11),
        (("fno", "fixed", "best"), "FNO · fixed (best*)", "^", "#BD552B", 0.00),
        (("fno", "fixed", "step_000250"), "FNO · fixed (step 250)", "v", "#E08E45", 0.11),
        (("fno", "fresh", "best"), "FNO · fresh (best)", "D", "#524F96", 0.22),
    ]

    x_arms = np.arange(len(BIASED_ARMS))
    for i, arm in enumerate(BIASED_ARMS):
        th = theory_by_arm[arm].breakdown
        # Theory bars/horizontal spans for T_H/T* (solid) and R_L2 (dashed)
        ax_agg.hlines(th.t_h_over_t_star, i - 0.34, i + 0.34, colors="#111111", lw=2.2, zorder=3)
        ax_agg.hlines(th.r_l2, i - 0.34, i + 0.34, colors="#111111", lw=1.6, ls="--", zorder=3)
        for key, label, marker, color, dx in group_styles:
            row = agg_lookup[(*key, arm)]
            ax_agg.plot(
                i + dx,
                row["emp_t_h_mean"],
                marker=marker,
                ms=6.5,
                color=color,
                mec="white",
                mew=0.6,
                zorder=5,
            )
            ax_agg.plot(
                i + dx,
                row["emp_r_l2_mean"],
                marker=marker,
                ms=6.0,
                mfc="white",
                mec=color,
                mew=1.4,
                zorder=5,
            )

    ax_agg.set_xticks(x_arms, ["Full sample\n(c = 1)", "Mean of 4\n(c = 1/4)", "Mean of 16\n(c = 1/16)"])
    ax_agg.set_ylabel("Ratio to oracle truth")
    ax_agg.set_ylim(0.60, 1.03)
    ax_agg.set_title("A. Aggregate ratios: theory vs. held-out test (seeds 1–2)", loc="left", fontweight="bold", fontsize=10.5)
    ax_agg.grid(axis="y", lw=0.5, color="#D8DFE2")
    ax_agg.spines[["right", "top"]].set_visible(False)

    legend_handles = [
        Line2D([], [], color="#111111", lw=2.2, label="Theory $T_{\\mathcal{H}}/T_*$"),
        Line2D([], [], color="#111111", lw=1.6, ls="--", label="Theory $R_{L^2}$"),
    ] + [
        Line2D([], [], color=c, marker=m, ls="none", ms=6, label=lbl)
        for _, lbl, m, c, _ in group_styles
    ]
    ax_agg.legend(handles=legend_handles, frameon=False, fontsize=8.0, loc="lower right", ncol=2)
    ax_agg.text(
        0.02, 0.96, "Filled markers: $T_{\\mathcal{H}}/T_*$  |  Hollow markers: $R_{L^2}$",
        transform=ax_agg.transAxes, va="top", fontsize=8.2, color="#444444",
    )

    # Panel B: Per-shell variance ratio V_k / V_k^* across shells 9..15
    shells = np.arange(9, 16)
    shell_lookup = {
        (r["model"], r["policy"], r["checkpoint"], r["arm"], int(r["shell"])): r["emp_mean"]
        for r in shell_rows
    }
    shell_groups = [
        (("linear", "fixed", "best"), "Linear · fixed", "o", 5.5, 1.0),
        (("fno", "fixed", "best"), "FNO · fixed (best*)", "^", 5.8, 0.95),
        (("fno", "fixed", "step_000250"), "FNO · fixed (step 250)", "v", 5.5, 0.85),
        (("fno", "fresh", "best"), "FNO · fresh (best)", "D", 5.2, 0.95),
    ]
    for arm in BIASED_ARMS:
        color = ARM_COLORS[arm]
        th_vals = [theory_by_arm[arm].shell_variance_ratios[int(s)] for s in shells]
        ax_shell.plot(shells, th_vals, color=color, lw=2.2, zorder=3)
        for idx, (key, _, marker, ms, alpha) in enumerate(shell_groups):
            offset = (idx - 1.5) * 0.08
            emp_vals = [shell_lookup[(*key, arm, int(s))] for s in shells]
            ax_shell.plot(
                shells + offset,
                emp_vals,
                ls="none",
                marker=marker,
                ms=ms,
                color=color,
                mec="white",
                mew=0.6,
                alpha=alpha,
                zorder=5,
            )

    ax_shell.axhline(1.0, color="#888888", ls=":", lw=1.0)
    ax_shell.set_xticks(shells, [str(s) for s in shells])
    ax_shell.set_xlabel("Hidden Fourier shell $\\|k\\|_\\infty$")
    ax_shell.set_ylabel("Mean modal variance ratio $V_k / V_k^*$")
    ax_shell.set_ylim(0.52, 1.11)
    ax_shell.set_title("B. Per-shell spectral selectivity: theory lines vs. learned markers", loc="left", fontweight="bold", fontsize=10.5)
    ax_shell.grid(axis="y", lw=0.5, color="#D8DFE2")
    ax_shell.spines[["right", "top"]].set_visible(False)

    arm_handles = [
        Line2D([], [], color=ARM_COLORS[a], lw=2.2, label=ARM_LABELS[a]) for a in BIASED_ARMS
    ]
    marker_handles = [
        Line2D([], [], color="#333333", ls="none", marker=m, ms=5.5, label=lbl)
        for _, lbl, m, _, _ in shell_groups
    ]
    leg1 = ax_shell.legend(handles=arm_handles, frameon=False, fontsize=8.2, loc="lower left")
    ax_shell.add_artist(leg1)
    ax_shell.legend(handles=marker_handles, frameon=False, fontsize=7.8, loc="upper center", ncol=2)

    save_figure(fig, out, "aggregate_and_shells")


def plot_per_mode_comparison(
    out: Path,
    spec: PopulationSpec,
    theory_by_arm: dict[str, object],
    mode_rows: list[dict],
) -> None:
    """Plot all 336 independent hidden representatives vs radial wavenumber |k|_2."""
    k_rad = np.sqrt(spec.k_sq.astype(np.float64))
    order = np.argsort(k_rad)
    k_sorted = k_rad[order]

    # Build lookup: (model, policy, checkpoint, arm) -> array of 336 2-seed mean ratios
    by_group: dict[tuple[str, str, str, str], np.ndarray] = {}
    coord_index = {(int(spec.kx[i]), int(spec.ky[i])): i for i in range(spec.kx.size)}
    for r in mode_rows:
        gkey = (r["model"], r["policy"], r["checkpoint"], r["arm"])
        if gkey not in by_group:
            by_group[gkey] = np.empty(spec.kx.size, dtype=np.float64)
        by_group[gkey][coord_index[(int(r["kx"]), int(r["ky"]))]] = r["emp_mean"]

    panels = [
        ("linear", "fixed", "best", "Linear · fixed (best)"),
        ("linear", "fresh", "best", "Linear · refreshed (best)"),
        ("fno", "fixed", "best", "FNO · fixed (best*)"),
        ("fno", "fixed", "step_000250", "FNO · fixed (step 250)"),
        ("fno", "fresh", "best", "FNO · refreshed (best)"),
    ]

    fig = Figure(figsize=(13.5, 7.6), layout="constrained")
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    axes_flat = axes.ravel()

    for idx, (model, policy, ckpt, title) in enumerate(panels):
        ax = axes_flat[idx]
        for arm in BIASED_ARMS:
            color = ARM_COLORS[arm]
            th_curve = theory_by_arm[arm].variance_ratio[order]
            emp_vals = by_group[(model, policy, ckpt, arm)][order]
            mae = float(np.mean(np.abs(emp_vals - th_curve)))
            ax.scatter(
                k_sorted,
                emp_vals,
                s=11,
                color=color,
                alpha=0.45,
                edgecolors="none",
                zorder=3,
            )
            ax.plot(
                k_sorted,
                th_curve,
                color="#111111",
                lw=2.4,
                zorder=4,
            )
            ax.plot(
                k_sorted,
                th_curve,
                color=color,
                lw=1.3,
                zorder=5,
                label=f"{ARM_LABELS[arm]} (MAE {mae:.3f})",
            )
        ax.axhline(1.0, color="#888888", ls=":", lw=0.9)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
        ax.grid(axis="y", lw=0.5, color="#D8DFE2")
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(frameon=False, fontsize=7.8, loc="lower left")
        if idx >= 3:
            ax.set_xlabel("Radial wavenumber $\\|k\\|_2 = |\\xi_k| / (2\\pi)$")
        if idx % 3 == 0:
            ax.set_ylabel("Modal variance ratio $V_k / V_k^*$")

    # Panel 6: Residual distribution (emp - theory) for full_sample across all 5 groups
    ax_res = axes_flat[5]
    ax_res.set_visible(False)
    # Create an independent axis in slot 6 (unshared y) for clean full_sample residuals
    ax_res = fig.add_subplot(2, 3, 6, sharex=axes_flat[0])
    res_colors = ["#14655D", "#3B9A8C", "#BD552B", "#E08E45", "#524F96"]
    th_full = theory_by_arm["full_sample"].variance_ratio[order]
    for (model, policy, ckpt, title), color in zip(panels, res_colors, strict=True):
        emp_vals = by_group[(model, policy, ckpt, "full_sample")][order]
        resid = emp_vals - th_full
        # Binned trend by shell for readability
        shells_ord = spec.shells[order]
        sh_k = [float(np.mean(k_sorted[shells_ord == s])) for s in range(9, 16)]
        sh_r = [float(np.mean(resid[shells_ord == s])) for s in range(9, 16)]
        ax_res.plot(sh_k, sh_r, marker="o", ms=4.5, lw=1.6, color=color, label=title)
    ax_res.axhline(0.0, color="#111111", ls="--", lw=1.0)
    ax_res.set_title("Full-sample shell residual (learned − theory)", loc="left", fontweight="bold", fontsize=10)
    ax_res.set_xlabel("Radial wavenumber $\\|k\\|_2 = |\\xi_k| / (2\\pi)$")
    ax_res.set_ylabel("Mean shell residual $\\Delta(V_k / V_k^*)$")
    ax_res.set_ylim(-0.032, 0.036)
    ax_res.grid(axis="y", lw=0.5, color="#D8DFE2")
    ax_res.spines[["right", "top"]].set_visible(False)
    ax_res.legend(frameon=False, fontsize=7.4, loc="upper right")

    axes_flat[0].set_ylim(0.45, 1.08)
    fig.suptitle(
        "Per-mode hidden variance ratio (336 independent representatives): exact population optimum vs. held-out test (seeds 1–2 mean)",
        fontsize=12.5,
        fontweight="bold",
    )
    save_figure(fig, out, "per_mode_theory_vs_learned")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_PARENT)
    parser.add_argument("--mc-inputs", type=int, default=40_000)
    parser.add_argument(
        "--replot",
        type=Path,
        default=None,
        help="Re-render figures from cached CSVs in an existing population_optimum attempt dir.",
    )
    args = parser.parse_args()

    setting = PoissonSetting2()
    frozen = json.loads(FROZEN_REFERENCE.read_text())
    lam_orig = float(frozen["lambda_orig"])

    if args.replot is not None:
        out = args.replot
        su1 = float(json.loads(SEED_SOURCES[1]["args"].read_text())["sigma_u"])
        spec1 = PopulationSpec.from_setting(setting, su1)
        sols1 = {
            arm: solve_population_optimum(spec1, lam_orig * su1, ARM_C_VALUES[arm])
            for arm in ("none", *BIASED_ARMS)
        }
        agg_rows = [
            {
                **r,
                "emp_t_h_mean": float(r["emp_t_h_mean"]),
                "emp_r_l2_mean": float(r["emp_r_l2_mean"]),
            }
            for r in read_csv(out / "aggregate_comparison.csv")
        ]
        shell_rows = [
            {**r, "shell": int(r["shell"]), "emp_mean": float(r["emp_mean"])}
            for r in read_csv(out / "shell_comparison.csv")
        ]
        mode_rows = [
            {**r, "kx": int(r["kx"]), "ky": int(r["ky"]), "emp_mean": float(r["emp_mean"])}
            for r in read_csv(out / "mode_comparison.csv")
        ]
        plot_aggregate_and_shells(out, sols1, agg_rows, shell_rows)
        plot_per_mode_comparison(out, spec1, sols1, mode_rows)
        print(f"Replotted figures in {out}")
        return

    out = reserve_attempt(args.out_dir)

    # Solve exact population optimum for seed 0 pilot and seeds 1-2
    seed_meta: dict[str, dict] = {}
    seed_solutions: dict[int, dict[str, object]] = {}
    for seed, su, lam_scaled in [
        (0, float(frozen["sigma_u"]), float(frozen["lambda_scaled_frozen"])),
        *[
            (
                s,
                float(json.loads(SEED_SOURCES[s]["args"].read_text())["sigma_u"]),
                float(json.loads(SEED_SOURCES[s]["args"].read_text())["lambda_scaled"]),
            )
            for s in (1, 2)
        ],
    ]:
        spec = PopulationSpec.from_setting(setting, su)
        assert math.isclose(lam_scaled, lam_orig * su, rel_tol=1e-12)
        sols = {}
        seed_info = {
            "sigma_u": su,
            "T_star_scaled": spec.t_star,
            "lambda_scaled": lam_scaled,
            "lambda_orig": lam_orig,
            "kappa_full": lam_scaled * spec.t_star,
            "arms": {},
        }
        for arm in ("none", "mean_16", "mean_4", "full_sample"):
            c = ARM_C_VALUES[arm]
            sol_free = solve_population_optimum(spec, lam_scaled, c, grouped=False)
            sol_grp = solve_population_optimum(spec, lam_scaled, c, grouped=True)
            free_vs_grp = float(np.max(np.abs(sol_free.scale - sol_grp.scale)))
            if free_vs_grp > 1e-6:
                raise RuntimeError(f"Free vs grouped optimum differed by {free_vs_grp} for seed {seed}, {arm}")
            sols[arm] = sol_free
            b = sol_free.breakdown
            seed_info["arms"][arm] = {
                "c": c,
                "kappa_eff": sol_free.kappa_eff,
                "t_h_over_t_star": b.t_h_over_t_star,
                "relative_t_h": b.t_h_over_t_star - 1.0,
                "r_l2": b.r_l2,
                "error_to_spread_hidden": b.error_to_spread_hidden,
                "field_es": b.field_es,
                "pair_es": b.pair_es,
                "physics": b.physics,
                "total_objective": b.total,
                "grad_inf_norm": sol_free.grad_inf_norm,
                "max_group_asymmetry": sol_free.max_group_asymmetry,
                "free_vs_grouped_max_diff": free_vs_grp,
                "shell_variance_ratios": sol_free.shell_variance_ratios,
            }
        # Map control arms (c = 0) to the same c = 0 solution
        sols["unbiased_mean"] = sols["none"]
        sols["observed_sample"] = sols["none"]
        seed_solutions[seed] = sols
        seed_meta[f"seed{seed}"] = seed_info

    # Verify exact invariance of optimal variance ratios across seeds under fixed lambda_orig
    invariance_diffs = {}
    for arm in BIASED_ARMS:
        r0 = seed_solutions[0][arm].variance_ratio
        invariance_diffs[arm] = {
            "seed1_vs_seed0_max_abs": float(np.max(np.abs(seed_solutions[1][arm].variance_ratio - r0))),
            "seed2_vs_seed0_max_abs": float(np.max(np.abs(seed_solutions[2][arm].variance_ratio - r0))),
        }

    # Verify exact population objective against Monte Carlo with losses.py
    spec0 = PopulationSpec.from_setting(setting, float(frozen["sigma_u"]))
    mc_check = verify_objective_monte_carlo(
        setting,
        spec0,
        float(frozen["lambda_scaled_frozen"]),
        c=1.0,
        n_inputs=args.mc_inputs,
    )
    if mc_check["total_rel_err"] >= 1e-4 or mc_check["field_rel_err"] >= 1e-3:
        print(f"Warning: MC check relative error: {mc_check}")

    # Load cached held-out test reports for seeds 1-2
    est_by_seed, con_by_seed, mode_by_seed = load_held_out_reports()

    # 1. Aggregate comparison table
    agg_rows: list[dict] = []
    for model, policy, ckpt, _ in GROUPS:
        for arm in ALL_COMPARE_ARMS:
            th = seed_solutions[1][arm].breakdown  # identical across seeds under fixed lambda_orig
            t_h_s1 = est_by_seed[1][(model, policy, ckpt, arm, "t_h")]
            t_h_s2 = est_by_seed[2][(model, policy, ckpt, arm, "t_h")]
            t_h_mean = 0.5 * (t_h_s1 + t_h_s2)

            r_l2_s1 = est_by_seed[1][(model, policy, ckpt, arm, "r_l2")]
            r_l2_s2 = est_by_seed[2][(model, policy, ckpt, arm, "r_l2")]
            r_l2_mean = 0.5 * (r_l2_s1 + r_l2_s2)

            es_s1 = est_by_seed[1][(model, policy, ckpt, arm, "error_to_spread_hidden")]
            es_s2 = est_by_seed[2][(model, policy, ckpt, arm, "error_to_spread_hidden")]
            es_mean = 0.5 * (es_s1 + es_s2)

            if arm == "none":
                rel_s1 = rel_s2 = rel_mean = 0.0
            else:
                rel_s1 = con_by_seed[1][(model, policy, ckpt, arm, "none", "relative_t_h")]
                rel_s2 = con_by_seed[2][(model, policy, ckpt, arm, "none", "relative_t_h")]
                rel_mean = 0.5 * (rel_s1 + rel_s2)

            th_rel = th.t_h_over_t_star - 1.0
            agg_rows.append(
                {
                    "model": model,
                    "policy": policy,
                    "checkpoint": ckpt,
                    "arm": arm,
                    "c": ARM_C_VALUES[arm],
                    "theory_t_h": th.t_h_over_t_star,
                    "emp_t_h_seed1": t_h_s1,
                    "emp_t_h_seed2": t_h_s2,
                    "emp_t_h_mean": t_h_mean,
                    "diff_t_h_mean": t_h_mean - th.t_h_over_t_star,
                    "theory_relative_t_h": th_rel,
                    "emp_relative_t_h_seed1": rel_s1,
                    "emp_relative_t_h_seed2": rel_s2,
                    "emp_relative_t_h_mean": rel_mean,
                    "diff_relative_t_h_pp": (rel_mean - th_rel) * 100.0,
                    "theory_r_l2": th.r_l2,
                    "emp_r_l2_seed1": r_l2_s1,
                    "emp_r_l2_seed2": r_l2_s2,
                    "emp_r_l2_mean": r_l2_mean,
                    "diff_r_l2_mean": r_l2_mean - th.r_l2,
                    "theory_error_to_spread": th.error_to_spread_hidden,
                    "emp_error_to_spread_seed1": es_s1,
                    "emp_error_to_spread_seed2": es_s2,
                    "emp_error_to_spread_mean": es_mean,
                    "diff_error_to_spread_mean": es_mean - th.error_to_spread_hidden,
                }
            )
    write_csv(out / "aggregate_comparison.csv", agg_rows)

    # 2. Per-mode (336 reps) and per-shell (shells 9..15) comparison tables
    mode_rows: list[dict] = []
    shell_rows: list[dict] = []
    mode_summary_stats: dict[str, dict] = {}
    spec1 = PopulationSpec.from_setting(setting, float(json.loads(SEED_SOURCES[1]["args"].read_text())["sigma_u"]))
    for model, policy, ckpt, _ in GROUPS:
        for arm in ("none", *BIASED_ARMS):
            th_sol = seed_solutions[1][arm]
            shell_buckets: dict[int, list[tuple[float, float]]] = defaultdict(list)
            diffs_mean = []
            emp_means = []
            th_vec = th_sol.variance_ratio
            for i in range(spec1.kx.size):
                kx_i = int(spec1.kx[i])
                ky_i = int(spec1.ky[i])
                shell_i = int(spec1.shells[i])
                v1 = mode_by_seed[1][(model, policy, ckpt, arm, kx_i, ky_i)]
                v2 = mode_by_seed[2][(model, policy, ckpt, arm, kx_i, ky_i)]
                vm = 0.5 * (v1 + v2)
                vt = float(th_vec[i])
                mode_rows.append(
                    {
                        "model": model,
                        "policy": policy,
                        "checkpoint": ckpt,
                        "arm": arm,
                        "kx": kx_i,
                        "ky": ky_i,
                        "shell": shell_i,
                        "k_norm": math.sqrt(kx_i * kx_i + ky_i * ky_i),
                        "xi_norm": math.sqrt(float(spec1.xi_sq[i])),
                        "theory_ratio": vt,
                        "emp_seed1": v1,
                        "emp_seed2": v2,
                        "emp_mean": vm,
                        "diff_mean": vm - vt,
                    }
                )
                shell_buckets[shell_i].append((v1, v2))
                diffs_mean.append(vm - vt)
                emp_means.append(vm)

            diffs_arr = np.array(diffs_mean, dtype=np.float64)
            emp_arr = np.array(emp_means, dtype=np.float64)
            corr = (
                float(np.corrcoef(emp_arr, th_vec)[0, 1])
                if float(np.std(th_vec)) > 1e-12
                else math.nan
            )
            mode_summary_stats[f"{model}/{policy}/{ckpt}/{arm}"] = {
                "mae": float(np.mean(np.abs(diffs_arr))),
                "rmse": float(np.sqrt(np.mean(diffs_arr**2))),
                "max_abs_diff": float(np.max(np.abs(diffs_arr))),
                "mean_signed_diff": float(np.mean(diffs_arr)),
                "pearson_r": corr,
            }

            for shell in range(9, 16):
                vals = shell_buckets[shell]
                s1 = float(np.mean([a for a, _ in vals]))
                s2 = float(np.mean([b for _, b in vals]))
                sm = 0.5 * (s1 + s2)
                st = th_sol.shell_variance_ratios[shell]
                shell_rows.append(
                    {
                        "model": model,
                        "policy": policy,
                        "checkpoint": ckpt,
                        "arm": arm,
                        "shell": shell,
                        "n_reps": len(vals),
                        "theory_ratio": st,
                        "emp_seed1": s1,
                        "emp_seed2": s2,
                        "emp_mean": sm,
                        "diff_mean": sm - st,
                    }
                )

    write_csv(out / "mode_comparison.csv", mode_rows)
    write_csv(out / "shell_comparison.csv", shell_rows)

    # Figures
    plot_aggregate_and_shells(out, seed_solutions[1], agg_rows, shell_rows)
    plot_per_mode_comparison(out, spec1, seed_solutions[1], mode_rows)

    # Metadata JSON
    metadata = {
        "protocol": "exploratory_population_optimum",
        "scientific_run": False,
        "frozen_reference": str(FROZEN_REFERENCE),
        "held_out_sources": {f"seed{s}": str(p["report"]) for s, p in SEED_SOURCES.items()},
        "seeds": seed_meta,
        "invariance_under_fixed_lambda_orig": invariance_diffs,
        "monte_carlo_verification": mc_check,
        "per_mode_summary": mode_summary_stats,
    }
    dump_json(out / "metadata.json", metadata)

    # Concise Markdown summary
    lines = [
        "# Linear population optimum vs. held-out test results (seeds 1–2)",
        "",
        "Exact population minimizer of $J_c(b)$ for Setting 2 at frozen $\\lambda_{\\mathrm{orig}} = 5.0757 \\times 10^{-7}$ "
        "(strictly scale-invariant across seeds 0, 1, and 2 under $\\lambda_{\\mathrm{scaled}} = \\lambda_{\\mathrm{orig}} \\sigma_u$).",
        "",
        "## Monte Carlo verification (`src/uq_pino/losses.py`, `c=1` optimum)",
        "",
        f"- Inputs: `{mc_check['n_inputs']}`, unbiased `D={mc_check['draws_per_input']}` draws/input",
        f"- Field ES: exact `{mc_check['field_exact']:.6f}`, MC `{mc_check['field_mc']:.6f} ± {mc_check['field_se']:.2e}` (rel `{mc_check['field_rel_err']:.2e}`)",
        f"- Pair ES sum: exact `{mc_check['pair_exact']:.6f}`, MC `{mc_check['pair_mc']:.6f} ± {mc_check['pair_se']:.2e}` (rel `{mc_check['pair_rel_err']:.2e}`)",
        f"- Physics term: exact `{mc_check['physics_exact']:.6f}`, MC `{mc_check['physics_mc']:.6f} ± {mc_check['physics_se']:.2e}` (rel `{mc_check['physics_rel_err']:.2e}`)",
        f"- Total $J_1(b^*)$: exact `{mc_check['total_exact']:.6f}`, MC `{mc_check['total_mc']:.6f} ± {mc_check['total_se']:.2e}` (rel `{mc_check['total_rel_err']:.2e}`)",
        "",
        "## Aggregate comparison (2-seed held-out test mean vs. exact theory)",
        "",
        "| Group | Arm | Theory rel $\\Delta T_{\\mathcal H}$ | Learned rel $\\Delta T_{\\mathcal H}$ | Diff (pp) | Theory $R_{L^2}$ | Learned $R_{L^2}$ | Theory E/S | Learned E/S |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in agg_rows:
        if r["arm"] not in BIASED_ARMS:
            continue
        lines.append(
            f"| `{r['model']}/{r['policy']}/{r['checkpoint']}` | `{r['arm']}` "
            f"| {r['theory_relative_t_h']*100:+.3f}% | {r['emp_relative_t_h_mean']*100:+.3f}% "
            f"| {r['diff_relative_t_h_pp']:+.3f} "
            f"| {r['theory_r_l2']:.4f} | {r['emp_r_l2_mean']:.4f} "
            f"| {r['theory_error_to_spread']:.4f} | {r['emp_error_to_spread_mean']:.4f} |"
        )
    lines.append("")
    lines.append("## Per-shell variance ratios (`full_sample`, 2-seed held-out test mean)")
    lines.append("")
    lines.append("| Shell | Theory | Linear fixed | Linear fresh | FNO fixed (best*) | FNO fixed (step 250) | FNO fresh (best) |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    sh_map = {(r["model"], r["policy"], r["checkpoint"], r["arm"], r["shell"]): r["emp_mean"] for r in shell_rows}
    for s in range(9, 16):
        th_v = seed_solutions[1]["full_sample"].shell_variance_ratios[s]
        vals = [sh_map[(m, p, c, "full_sample", s)] for m, p, c, _ in GROUPS]
        lines.append(
            f"| {s} | {th_v:.4f} | " + " | ".join(f"{v:.4f}" for v in vals) + " |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"Saved population optimum comparison to {out}")


if __name__ == "__main__":
    main()
