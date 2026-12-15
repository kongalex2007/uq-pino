"""Part I figures for a single seed. Use the selected weights throughout."""

from pathlib import Path

import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from uq_pino.scalar_check import reproduce_scalar_table
from uq_pino.train import PHYSICS_ARMS

LABELS = ("Data only", "Full sample", "Mean of 4", "Mean of 16", "Unbiased", "Observed")
COLORS = ("#14655D", "#BD552B", "#524F96")
GROUPS = (("linear", "fixed"), ("linear", "fresh"), ("fno", "fixed"), ("fno", "fresh"))


def save(fig, out: Path, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=180, bbox_inches="tight")


def scalar_figure(out):
    fig = Figure(figsize=(9, 4.4), layout="constrained")
    ax = fig.subplots()
    sigma = np.linspace(0, 1.2, 401)
    base = np.sqrt(2 / np.pi) * np.hypot(1, sigma) - sigma / np.sqrt(np.pi)
    for row, color in zip(reproduce_scalar_table(), (*COLORS, "#926600"), strict=True):
        ax.plot(sigma, base + row.c * sigma**2, lw=2, color=color,
                label=f"c = {row.c:g}     optimal variance {row.optimal_variance:.3f}")
        ax.scatter(row.sigma_star, row.objective_value, s=60, color=color, edgecolor="white", zorder=5)
    ax.set(xlabel="Predictive standard deviation σ", ylabel="Population objective")
    ax.set_title("Scalar Gaussian check", loc="left", fontweight="bold")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    save(fig, out, "scalar")


def group_label(model, policy):
    return ("FNO" if model == "fno" else "Linear") + (" · fixed" if policy == "fixed" else " · refreshed")


def variance_figure(out, caption, estimates):
    fig = Figure(figsize=(11, 10), layout="constrained")
    axes = fig.subplots(4, 2, sharex="col", width_ratios=[2, 1])
    data = {(r["model"], r["policy"], r["arm"], r["metric"]): r for r in estimates
            if r["checkpoint"] == "best"}
    for i, (model, policy) in enumerate(GROUPS):
        ax, right = axes[i]
        ax.set_title(group_label(model, policy), loc="left", fontsize=11, fontweight="bold")
        for metric, color, axis, offset in zip(("t_h", "t_total", "t_hc"), COLORS, (ax, ax, right),
                                               (-0.14, 0.14, 0), strict=True):
            for j, arm in enumerate(PHYSICS_ARMS):
                r = data[model, policy, arm, metric]
                axis.hlines(j + offset, r["low"], r["high"], lw=1.8, color=color)
                axis.plot(r["estimate"], j + offset, "o", ms=4, color=color)
        for axis in (ax, right):
            axis.axvline(1 if axis is ax else 0, color="#777777", ls="--", lw=1)
            axis.set_ylim(len(LABELS) - 0.5, -0.5)
            axis.set_yticks(range(len(LABELS)), LABELS if axis is ax else [])
            axis.tick_params(length=0, labelsize=9)
            axis.grid(axis="y", lw=0.5, color="#DBE1E2")
            axis.spines[:].set_visible(False)
    axes[0, 1].set_title("Outside the hidden band", loc="left", fontsize=11)
    axes[-1, 0].set_xlabel("Weighted variance / oracle")
    axes[-1, 1].set_xlabel("Spurious variance / oracle")
    axes[0, 0].legend(handles=[Line2D([], [], color=c, marker="o", ms=4, label=l)
                               for c, l in zip(COLORS, ("Hidden", "Total", "Spurious"), strict=True)],
                      loc="lower right", bbox_to_anchor=(1, 1), frameon=False, ncol=3, fontsize=9)
    fig.suptitle(f"Variance at selected checkpoints  ·  {caption}  ·  95% input intervals",
                 fontsize=14, fontweight="bold")
    save(fig, out, "variance")


def spectrum_figure(out, caption, modes):
    # Each column is one independent pair. Shells run left to right, then kx, ky.
    selected = [r for r in modes if r["checkpoint"] == "best"]
    selected.sort(key=lambda r: (max(abs(r["kx"]), r["ky"]), r["kx"], r["ky"]))
    lookup = {}
    for row in selected:
        lookup.setdefault((row["model"], row["policy"], row["arm"]), []).append(row)
    coords = lookup["linear", "fixed", "none"]
    shells = np.array([max(abs(r["kx"]), r["ky"]) for r in coords])
    edges = np.r_[0, np.flatnonzero(np.diff(shells)) + 1, len(shells)]
    fig = Figure(figsize=(13, 9), layout="constrained")
    axes = fig.subplots(4, 2, sharex=True)
    for col, (metric, center, title) in enumerate([
        ("mode_variance_ratio", 1, "Variance / true variance"),
        ("mode_mean_sq_over_truth", 0, "Debiased squared mean error / true variance"),
    ]):
        radius = max(max(abs(r[metric] - center) for r in selected), 1e-8)
        norm = TwoSlopeNorm(center, vmin=center - radius, vmax=center + radius)
        for i, (model, policy) in enumerate(GROUPS):
            ax = axes[i, col]
            values = [[r[metric] for r in lookup[model, policy, arm]] for arm in PHYSICS_ARMS]
            img = ax.imshow(values, cmap="RdBu_r", norm=norm, interpolation="nearest", aspect="auto")
            ax.set_yticks(range(len(LABELS)), LABELS if col == 0 else [])
            ax.set_xticks((edges[1:] + edges[:-1] - 1) / 2, np.unique(shells))
            for edge in edges[1:-1]:
                ax.axvline(edge - 0.5, color="#374047", lw=0.5)
            ax.tick_params(length=0, labelsize=9)
            ax.spines[:].set_visible(False)
            if col == 0:
                ax.set_title(group_label(model, policy), loc="left", fontweight="bold", fontsize=10)
        axes[-1, col].set_xlabel("Shell max(|kx|, |ky|)")
        fig.colorbar(img, ax=axes[:, col], location="bottom", aspect=45, pad=0.04, label=title)
    fig.suptitle(f"Hidden Fourier pairs at selected checkpoints  ·  {caption}", fontsize=14, fontweight="bold")
    save(fig, out, "spectrum")


def plot_recovery(out, meta, estimates, modes):
    split_label = "held-out test" if meta.get("split") == "test" else "validation"
    caption = f"Seed {meta['seed']} / {split_label}"
    scalar_figure(out)
    variance_figure(out, caption, estimates)
    spectrum_figure(out, caption, modes)
