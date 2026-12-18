#!/usr/bin/env python3
"""Generate publication-grade vector PDF figures for the Part I paper from cached artifacts.

Reads only cached evaluation outputs under runs/test_evaluation/ and runs/exploratory/.
Never touches any held-out test data or retrains models.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "paper" / "figures"

TEST_SEED1 = REPO_ROOT / "runs" / "test_evaluation" / "seed1" / "attempt_001" / "report"
TEST_SEED2 = REPO_ROOT / "runs" / "test_evaluation" / "seed2" / "attempt_001" / "report"
POP_DIR = REPO_ROOT / "runs" / "exploratory" / "population_optimum" / "attempt_001"
SWEEP_DIR = REPO_ROOT / "runs" / "exploratory" / "lambda_sweep" / "attempt_001"

ARMS = ["none", "full_sample", "mean_4", "mean_16", "unbiased_mean", "observed_sample"]
ARM_LABELS = {
    "none": "None",
    "full_sample": "Full\nsample",
    "mean_4": "Mean\n(M=4)",
    "mean_16": "Mean\n(M=16)",
    "unbiased_mean": "Unbiased\nmean",
    "observed_sample": "Observed\nsample",
}
ARM_SHORT = {
    "none": "None",
    "full_sample": "Full sample",
    "mean_4": "Mean (M=4)",
    "mean_16": "Mean (M=16)",
    "unbiased_mean": "Unbiased mean",
    "observed_sample": "Observed sample",
}

PALETTE = {
    "none": "#4C566A",
    "full_sample": "#C0392B",
    "mean_4": "#D97706",
    "mean_16": "#2E86AB",
    "unbiased_mean": "#2D8A56",
    "observed_sample": "#6B4C9A",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
            "mathtext.fontset": "cm",
            "font.size": 9.5,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def index_estimates(rows: list[dict[str, str]]) -> dict[tuple[str, str, str, str, str], tuple[float, float, float]]:
    out = {}
    for r in rows:
        key = (r["model"], r["policy"], r["checkpoint"], r["arm"], r["metric"])
        out[key] = (float(r["estimate"]), float(r["low"]), float(r["high"]))
    return out


def index_contrasts(rows: list[dict[str, str]]) -> dict[tuple[str, str, str, str, str, str], tuple[float, float, float]]:
    out = {}
    for r in rows:
        key = (r["model"], r["policy"], r["checkpoint"], r["arm"], r["reference"], r["metric"])
        out[key] = (float(r["estimate"]), float(r["low"]), float(r["high"]))
    return out


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=220)
    plt.close(fig)


def make_fig1_scalar() -> None:
    """1D Gaussian scalar objective J_c(sigma) and minimizers."""
    sigmas = np.linspace(0.001, 1.45, 600)
    cases = [
        (0.0, "None / Unbiased ($c=0$)", PALETTE["unbiased_mean"], "-"),
        (1.0 / 16.0, "Mean of 16 ($c=1/16$)", PALETTE["mean_16"], "-."),
        (1.0 / 4.0, "Mean of 4 ($c=1/4$)", PALETTE["mean_4"], "--"),
        (1.0, "Full sample ($c=1$)", PALETTE["full_sample"], ":"),
    ]
    c_grid = np.logspace(-3, 0.4, 250)
    opt_var = []
    for c in c_grid:
        s_fine = np.linspace(1e-4, 1.2, 8000)
        j = math.sqrt(2.0 / math.pi) * np.sqrt(1.0 + s_fine**2) - s_fine / math.sqrt(math.pi) + c * s_fine**2
        opt_var.append(float(s_fine[int(np.argmin(j))] ** 2))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.15, 1.0]})

    for c, label, color, ls in cases:
        j = math.sqrt(2.0 / math.pi) * np.sqrt(1.0 + sigmas**2) - sigmas / math.sqrt(math.pi) + c * sigmas**2
        idx = int(np.argmin(j))
        s_star = sigmas[idx]
        j_star = j[idx]
        ax1.plot(sigmas, j - j_star, label=label, color=color, linestyle=ls, linewidth=1.7)
        ax1.scatter([s_star], [0.0], color=color, s=36, zorder=5, edgecolor="white", linewidth=0.7)

    ax1.axvline(1.0, color="#888888", linestyle=":", linewidth=1.0, zorder=1)
    ax1.set_xlabel(r"Forecast standard deviation $\sigma$")
    ax1.set_ylabel(r"Excess objective $J_c(\sigma) - J_c(\sigma_c^*)$")
    ax1.set_title("(a) Shifted scalar objective")
    ax1.set_xlim(0.0, 1.4)
    ax1.set_ylim(-0.015, 0.35)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")

    ax2.plot(c_grid, opt_var, color="#222222", linewidth=1.8, label=r"Optimal variance $(\sigma_c^*)^2$")
    points = [
        (1.0 / 16.0, 0.540, PALETTE["mean_16"], "$c=1/16$\n(0.540)", (0.09, 0.62)),
        (1.0 / 4.0, 0.212, PALETTE["mean_4"], "$c=1/4$\n(0.212)", (0.35, 0.33)),
        (1.0, 0.041, PALETTE["full_sample"], "$c=1$\n(0.041)", (0.42, 0.08)),
    ]
    for c, v, color, txt, xy_txt in points:
        ax2.scatter([c], [v], color=color, s=42, zorder=6, edgecolor="white", linewidth=0.7)
        ax2.annotate(
            txt,
            xy=(c, v),
            xytext=xy_txt,
            fontsize=7.8,
            color=color,
            arrowprops=dict(arrowstyle="-", color=color, lw=0.8),
        )
    ax2.axhline(1.0, color="#888888", linestyle=":", linewidth=1.0, label="Oracle variance ($c=0$)")
    ax2.set_xscale("log")
    ax2.set_xlabel(r"Penalty coefficient $c$")
    ax2.set_ylabel(r"Optimal variance $(\sigma_c^*)^2$")
    ax2.set_title("(b) Variance contraction vs. $c$")
    ax2.set_xlim(1e-3, 2.2)
    ax2.set_ylim(-0.03, 1.08)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower left")

    fig.tight_layout()
    save_fig(fig, "fig1_scalar")


def make_fig2_variance_arms(est1: dict, est2: dict) -> None:
    """Unified 2-seed held-out variance-by-arm figure (Linear fixed, FNO fixed step_250, FNO fresh)."""
    theory_th = {
        "none": 1.0,
        "full_sample": 1.0 - 0.33958,
        "mean_4": 1.0 - 0.11959,
        "mean_16": 1.0 - 0.03366,
        "unbiased_mean": 1.0,
        "observed_sample": 1.0,
    }
    panels = [
        ("linear", "fixed", "best", "(a) Linear operator (fixed, primary)"),
        ("fno", "fixed", "step_000250", "(b) Latent FNO (fixed, common step 250)"),
        ("fno", "fresh", "best", "(c) Latent FNO (refreshed, converged)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.85), sharey=True)
    x = np.arange(len(ARMS))

    for ax, (model, policy, ckpt, title) in zip(axes, panels):
        th_means, thc_means = [], []
        th_s1, th_s2 = [], []
        for arm in ARMS:
            v1 = est1[(model, policy, ckpt, arm, "t_h")][0]
            v2 = est2[(model, policy, ckpt, arm, "t_h")][0]
            c1 = est1[(model, policy, ckpt, arm, "t_hc")][0]
            c2 = est2[(model, policy, ckpt, arm, "t_hc")][0]
            th_means.append(0.5 * (v1 + v2))
            thc_means.append(0.5 * (c1 + c2))
            th_s1.append(v1)
            th_s2.append(v2)

        colors = [PALETTE[a] for a in ARMS]
        ax.bar(x, th_means, width=0.58, color=colors, alpha=0.88, edgecolor="#222222", linewidth=0.5, label=r"$T_{\mathcal{H}}/T_*$ (hidden)")
        ax.bar(
            x,
            thc_means,
            bottom=th_means,
            width=0.58,
            color="#D0D7DE",
            edgecolor="#222222",
            linewidth=0.5,
            hatch="///",
            label=r"$T_{\mathcal{H}^c}/T_*$ (spurious)",
        )
        # Overlay exact linear population optimum markers
        th_theory = [theory_th[a] for a in ARMS]
        ax.scatter(x, th_theory, marker="_", s=110, linewidths=1.8, color="#111111", zorder=6, label="Exact theory ($J_c$)")
        # Overlay individual seed dots
        ax.scatter(x - 0.08, th_s1, s=11, color="white", edgecolor="#111111", linewidth=0.6, zorder=7)
        ax.scatter(x + 0.08, th_s2, s=11, color="#111111", edgecolor="white", linewidth=0.4, zorder=7)

        ax.axhline(1.0, color="#666666", linestyle=":", linewidth=1.0, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels([ARM_LABELS[a] for a in ARMS], fontsize=7.5)
        ax.set_title(title, fontsize=9.0)
        ax.set_ylim(0.0, 1.12)

    axes[0].set_ylabel(r"Normalized variance $T / T_*$")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "fig2_variance_arms")


def make_fig3_spectral_theory() -> None:
    """Per-shell & 336-mode population optimum comparison (held-out test seeds 1-2 mean)."""
    shell_rows = load_csv(POP_DIR / "shell_comparison.csv")
    mode_rows = load_csv(POP_DIR / "mode_comparison.csv")

    # Left panel: per-shell full_sample variance ratio across shells 9..15
    shells = sorted({int(r["shell"]) for r in shell_rows})
    by_group_shell = {}
    theory_shell = {}
    for r in shell_rows:
        if r["arm"] != "full_sample":
            continue
        sh = int(r["shell"])
        grp = f"{r['model']}/{r['policy']}/{r['checkpoint']}"
        theory_shell[sh] = float(r["theory_ratio"])
        by_group_shell[(grp, sh)] = float(r["emp_mean"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1.05, 1.0]})

    ax1.plot(shells, [theory_shell[s] for s in shells], color="#111111", linewidth=2.0, marker="s", markersize=4.5, label="Exact theory ($J_1$)", zorder=6)
    series = [
        ("linear/fixed/best", "Linear fixed (best)", "#2E86AB", "o", "-"),
        ("fno/fixed/step_000250", "FNO fixed (step 250)", "#D97706", "^", "--"),
        ("fno/fresh/best", "FNO refreshed (best)", "#C0392B", "D", "-."),
    ]
    for grp, lbl, col, mk, ls in series:
        vals = [by_group_shell[(grp, s)] for s in shells]
        ax1.plot(shells, vals, color=col, marker=mk, markersize=4.2, linestyle=ls, linewidth=1.35, label=lbl, alpha=0.92)

    ax1.axhline(1.0, color="#888888", linestyle=":", linewidth=1.0)
    ax1.set_xticks(shells)
    ax1.set_xlabel(r"Fourier shell $\|k\|_\infty$")
    ax1.set_ylabel(r"Mean hidden variance ratio $V_k / V_k^*$")
    ax1.set_title("(a) Per-shell contraction (full sample)")
    ax1.set_ylim(0.50, 0.86)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=7.6)

    # Right panel: 336-mode scatter (full_sample) for linear/fixed/best, fno/fixed/step_000250, fno/fresh/best
    scatter_groups = [
        ("fno/fixed/step_000250", "FNO fixed s250 (MAE 0.039, r=0.870)", "#D97706", 10, 0.35),
        ("linear/fixed/best", "Linear fixed (MAE 0.012, r=0.986)", "#2E86AB", 12, 0.55),
        ("fno/fresh/best", "FNO fresh (MAE 0.012, r=0.995)", "#C0392B", 12, 0.55),
    ]
    for grp, lbl, col, sz, alp in scatter_groups:
        xs = [float(r["theory_ratio"]) for r in mode_rows if f"{r['model']}/{r['policy']}/{r['checkpoint']}" == grp and r["arm"] == "full_sample"]
        ys = [float(r["emp_mean"]) for r in mode_rows if f"{r['model']}/{r['policy']}/{r['checkpoint']}" == grp and r["arm"] == "full_sample"]
        ax2.scatter(xs, ys, s=sz, color=col, alpha=alp, edgecolors="none", label=lbl)

    lims = [0.50, 0.90]
    ax2.plot(lims, lims, color="#111111", linestyle="--", linewidth=1.1, zorder=6)
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel(r"Exact population optimum $v_k^* / V_k^*$")
    ax2.set_ylabel(r"Learned held-out ratio $V_k / V_k^*$")
    ax2.set_title("(b) All 336 hidden modes (full sample)")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=7.2, markerscale=1.4)

    fig.tight_layout()
    save_fig(fig, "fig3_spectral_theory")


def make_fig4_fno_memorization(est1: dict, est2: dict) -> None:
    """Fixed-label FNO memorization collapse vs refreshed-label FNO variance retention."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    x = np.arange(len(ARMS))
    w = 0.36

    for ax, policy, title in [
        (ax1, "fixed", "(a) Fixed-label FNO (1 completion/input)"),
        (ax2, "fresh", "(b) Refreshed-label FNO (fresh each epoch)"),
    ]:
        best_vals, last_vals = [], []
        for arm in ARMS:
            b = 0.5 * (est1[("fno", policy, "best", arm, "t_h")][0] + est2[("fno", policy, "best", arm, "t_h")][0])
            l = 0.5 * (est1[("fno", policy, "last", arm, "t_h")][0] + est2[("fno", policy, "last", arm, "t_h")][0])
            best_vals.append(b)
            last_vals.append(l)

        ax.bar(x - w / 2, best_vals, width=w, color="#2E86AB", edgecolor="#222222", linewidth=0.5, label="Selected checkpoint (best)")
        ax.bar(x + w / 2, last_vals, width=w, color="#C0392B", alpha=0.85, edgecolor="#222222", linewidth=0.5, label="Final checkpoint (epoch 40)")
        ax.axhline(1.0, color="#666666", linestyle=":", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([ARM_LABELS[a] for a in ARMS], fontsize=7.5)
        ax.set_title(title, fontsize=9.2)
        ax.set_yscale("log")
        ax.set_ylim(8e-4, 1.55)

        if policy == "fixed":
            ax.annotate(
                "Memorization collapse\n($T_{\\mathcal{H}}/T_* \\approx 0.0018$)",
                xy=(2.5 + w / 2, 0.0022),
                xytext=(1.0, 0.025),
                fontsize=7.8,
                color="#922B21",
                ha="center",
                arrowprops=dict(arrowstyle="->", color="#922B21", lw=0.9),
            )

    ax1.set_ylabel(r"Hidden variance ratio $T_{\mathcal{H}} / T_*$ (log scale)")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "fig4_fno_memorization")


def make_fig5_lambda_sweep() -> None:
    """Exploratory lambda sweep: universal collapse in kappa_eff + control stability."""
    rows = load_csv(SWEEP_DIR / "sweep_results.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: universal collapse
    biased = [r for r in rows if r["arm"] in ("full_sample", "mean_4", "mean_16")]
    biased_sorted = sorted(biased, key=lambda r: float(r["kappa_eff"]))
    k_theory = [float(r["kappa_eff"]) for r in biased_sorted]
    th_theory = [float(r["theory_t_h_over_t_star"]) for r in biased_sorted]
    ax1.plot(k_theory, th_theory, color="#111111", linewidth=1.8, label=r"Exact theory $T_{\mathcal{H}}^*(\kappa_{\mathrm{eff}})/T_*$", zorder=4)

    for arm, mk, lbl in [
        ("full_sample", "o", "Full sample ($c=1$)"),
        ("mean_4", "s", "Mean of 4 ($c=1/4$)"),
        ("mean_16", "^", "Mean of 16 ($c=1/16$)"),
    ]:
        sub = [r for r in biased if r["arm"] == arm]
        xs = [float(r["kappa_eff"]) for r in sub]
        ys = [float(r["exact_t_h_over_t_star"]) for r in sub]
        ax1.scatter(xs, ys, marker=mk, s=34, color=PALETTE[arm], edgecolor="white", linewidth=0.5, label=lbl, zorder=5)

    ax1.axvline(0.30, color="#888888", linestyle=":", linewidth=1.0)
    ax1.text(0.33, 0.93, "Frozen\n$\\kappa_{\\mathrm{full}}=0.30$", fontsize=7.3, color="#555555", va="top")
    ax1.set_xscale("log")
    ax1.set_xlabel(r"Effective penalty $\kappa_{\mathrm{eff}} = c \cdot \lambda_{\mathrm{scaled}} T_*$")
    ax1.set_ylabel(r"Hidden variance ratio $T_{\mathcal{H}} / T_*$")
    ax1.set_title("(a) Universal collapse across $c$ and $\\lambda$")
    ax1.set_ylim(0.08, 1.05)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left", fontsize=7.4)

    # Right: control stability (relative drift % and max grad norm)
    unb = sorted([r for r in rows if r["arm"] == "unbiased_mean"], key=lambda r: float(r["kappa_full"]))
    obs = sorted([r for r in rows if r["arm"] == "observed_sample"], key=lambda r: float(r["kappa_full"]))
    full = sorted([r for r in rows if r["arm"] == "full_sample"], key=lambda r: float(r["kappa_full"]))
    ks = [float(r["kappa_full"]) for r in unb]

    ax2.plot(ks, [100.0 * float(r["rel_t_h_vs_none"]) for r in unb], color=PALETTE["unbiased_mean"], marker="o", markersize=4.5, linewidth=1.5, label="Unbiased mean $\\Delta T_{\\mathcal{H}}$ (%)")
    ax2.plot(ks, [100.0 * float(r["rel_t_h_vs_none"]) for r in obs], color=PALETTE["observed_sample"], marker="s", markersize=4.0, linestyle="--", linewidth=1.4, label="Observed sample $\\Delta T_{\\mathcal{H}}$ (%)")
    ax2.axhline(0.0, color="#888888", linestyle=":", linewidth=0.9)
    ax2.set_xscale("log")
    ax2.set_xlabel(r"Full-sample penalty $\kappa_{\mathrm{full}} = \lambda_{\mathrm{scaled}} T_*$")
    ax2.set_ylabel(r"Control drift $\Delta T_{\mathcal{H}}$ (%)")
    ax2.set_ylim(-0.02, 0.11)
    ax2.set_title("(b) Control stability up to $10\\times\\lambda$")

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.plot(ks, [float(r["max_grad_norm"]) for r in unb], color=PALETTE["unbiased_mean"], linestyle=":", marker="^", markersize=3.5, alpha=0.7, label="Unbiased max $\\|\\nabla\\|$")
    ax2b.plot(ks, [float(r["max_grad_norm"]) for r in full], color=PALETTE["full_sample"], linestyle=":", marker="v", markersize=3.5, alpha=0.65, label="Full-sample max $\\|\\nabla\\|$")
    ax2b.set_ylabel(r"Max batch grad norm $\|\nabla\|$", color="#555555")
    ax2b.tick_params(axis="y", colors="#555555")
    ax2b.set_ylim(0.0, 0.72)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.92, loc="upper left", fontsize=6.9)

    fig.tight_layout()
    save_fig(fig, "fig5_lambda_sweep")


def print_table3_verification(est1: dict, est2: dict, con1: dict, con2: dict) -> None:
    """Print exact FNO side-benefit and memorization numbers for verification."""
    print("=== FNO Control Side Benefits (Held-Out Test) ===")
    for policy in ("fixed", "fresh"):
        for ckpt in (("best", "step_000250") if policy == "fixed" else ("best",)):
            print(f"\n--- fno/{policy}/{ckpt} ---")
            for seed, est, con in [(1, est1, con1), (2, est2, con2)]:
                t_hc_none = est[("fno", policy, ckpt, "none", "t_hc")][0]
                t_hc_obs = est[("fno", policy, ckpt, "observed_sample", "t_hc")][0]
                t_hc_unb = est[("fno", policy, ckpt, "unbiased_mean", "t_hc")][0]
                mr_none = est[("fno", policy, ckpt, "none", "mean_residual_observed")][0]
                mr_obs = est[("fno", policy, ckpt, "observed_sample", "mean_residual_observed")][0]
                mr_unb = est[("fno", policy, ckpt, "unbiased_mean", "mean_residual_observed")][0]
                de_obs = con[("fno", policy, ckpt, "observed_sample", "none", "energy")]
                de_unb = con[("fno", policy, ckpt, "unbiased_mean", "none", "energy")]
                print(
                    f"  seed{seed}: t_hc none={t_hc_none:.5f}, obs={t_hc_obs:.5f} ({100*(t_hc_obs/t_hc_none-1):+.1f}%), "
                    f"unb={t_hc_unb:.5f} ({100*(t_hc_unb/t_hc_none-1):+.1f}%)"
                )
                print(
                    f"         obs_res none={mr_none:.3e}, obs={mr_obs:.3e} ({100*(mr_obs/mr_none-1):+.1f}%), "
                    f"unb={mr_unb:.3e} ({100*(mr_unb/mr_none-1):+.1f}%)"
                )
                print(
                    f"         dEnergy obs={de_obs[0]:+.2e} [{de_obs[1]:+.2e}, {de_obs[2]:+.2e}], "
                    f"unb={de_unb[0]:+.2e} [{de_unb[1]:+.2e}, {de_unb[2]:+.2e}]"
                )


def main() -> None:
    setup_style()
    est1 = index_estimates(load_csv(TEST_SEED1 / "estimates.csv"))
    est2 = index_estimates(load_csv(TEST_SEED2 / "estimates.csv"))
    con1 = index_contrasts(load_csv(TEST_SEED1 / "contrasts.csv"))
    con2 = index_contrasts(load_csv(TEST_SEED2 / "contrasts.csv"))

    make_fig1_scalar()
    make_fig2_variance_arms(est1, est2)
    make_fig3_spectral_theory()
    make_fig4_fno_memorization(est1, est2)
    make_fig5_lambda_sweep()
    print(f"Wrote 5 vector PDF/PNG figures to {OUT_DIR}")
    print_table3_verification(est1, est2, con1, con2)


if __name__ == "__main__":
    main()
