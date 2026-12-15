#!/usr/bin/env python3
"""Exploratory validation-only lambda sweep for the linear Fourier operator on seed 0.

Separate from the frozen replication protocol (`scientific_run: false`,
`protocol: "exploratory_lambda_sweep"`). Uses ONLY `data/setting2_seed0.pt` train and
validation splits — NEVER touches any held-out test split.

Uses an exact Parseval spectral fast path for `LinearFourierOperator` (algebraically
identical to `src/uq_pino/losses.py` to float32 machine epsilon ~1e-7) with the exact
frozen linear optimizer settings (80 epochs, batch_size=32, D=16, AdamW lr=0.01,
weight_decay=1e-4, CosineAnnealingLR, seed=0, validation_seed=40_000).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from train_baselines import EVAL_SEED_OFFSET, dump_json, reserve_attempt
from uq_pino.data import batch_indices, load_splits, primary_targets
from uq_pino.fourier import FourierGrid, rfft2_norm
from uq_pino.models import LinearFourierOperator
from uq_pino.poisson import PoissonSetting2
from uq_pino.population import ARM_C_VALUES, PopulationSpec, solve_population_optimum
from uq_pino.train import PHYSICS_ARMS

DEFAULT_DATA_PATH = Path("data/setting2_seed0.pt")
DEFAULT_OUT_PARENT = Path("runs/exploratory/lambda_sweep")
DEFAULT_KAPPAS = (0.05, 0.15, 0.30, 0.60, 1.0, 2.0, 3.0)
FROZEN_KAPPA = 0.30
VALIDATION_SEED = 40_000

BIASED_ARMS = ("full_sample", "mean_4", "mean_16")
CONTROL_ARMS = ("unbiased_mean", "observed_sample")
ARM_COLORS = {
    "full_sample": "#BD552B",
    "mean_4": "#14655D",
    "mean_16": "#524F96",
    "unbiased_mean": "#926600",
    "observed_sample": "#2E6F9E",
    "none": "#5A6570",
}
ARM_MARKERS = {
    "full_sample": "o",
    "mean_4": "s",
    "mean_16": "^",
    "unbiased_mean": "D",
    "observed_sample": "v",
}
ARM_LABELS = {
    "full_sample": "Full sample (c = 1)",
    "mean_4": "Mean of 4 (c = 1/4)",
    "mean_16": "Mean of 16 (c = 1/16)",
    "unbiased_mean": "Unbiased mean (c = 0)",
    "observed_sample": "Observed sample (c = 0)",
}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _spectral_objective_linear(
    a_k: torch.Tensor,
    b_k: torch.Tensor,
    f_O: torch.Tensor,
    y_O: torch.Tensor,
    y_H_re: torch.Tensor,
    y_H_im: torch.Tensor,
    xi2_O: torch.Tensor,
    xi2_H: torch.Tensor,
    idx_i: torch.Tensor,
    idx_j: torch.Tensor,
    arm: str,
    lam: float,
    n_draws: int,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Parseval spectral objective for LinearFourierOperator (matches losses.py to ~1e-7)."""
    B = f_O.shape[0]
    n_hid = b_k.shape[0]
    inv_sqrt2 = math.sqrt(0.5)
    sqrt2 = math.sqrt(2.0)

    Z_re = torch.randn((B, n_draws, n_hid), generator=generator, dtype=a_k.dtype) * inv_sqrt2
    Z_im = torch.randn((B, n_draws, n_hid), generator=generator, dtype=a_k.dtype) * inv_sqrt2

    # Observed modes (shared across draws)
    diff_O = a_k * f_O - y_O
    diff_O_sq = (diff_O.real.square() + diff_O.imag.square()).sum(dim=-1)  # (B,)

    # Hidden modes
    dH_re = b_k * Z_re - y_H_re.unsqueeze(1)
    dH_im = b_k * Z_im - y_H_im.unsqueeze(1)
    dH_sq = dH_re.square() + dH_im.square()  # (B, D, 336)

    # Full-field L2 energy score
    field_uy = (2.0 * (diff_O_sq.unsqueeze(1) + dH_sq.sum(dim=-1))).sqrt().mean(dim=-1)
    dZ_re = Z_re[:, idx_i] - Z_re[:, idx_j]
    dZ_im = Z_im[:, idx_i] - Z_im[:, idx_j]
    dZ_sq = dZ_re.square() + dZ_im.square()  # (B, D*(D-1)/2, 336)
    b_sq = b_k.square()
    denom = float(n_draws * (n_draws - 1))
    field_uu = (2.0 * (dZ_sq * b_sq).sum(dim=-1)).sqrt().sum(dim=-1) / denom
    field_es = field_uy - field_uu

    # Summed hidden conjugate-pair energy scores
    pair_uy = (sqrt2 * dH_sq.sqrt()).mean(dim=1).sum(dim=-1)
    pair_uu = (sqrt2 * b_k.abs() * (dZ_sq.sqrt().sum(dim=1) / denom)).sum(dim=-1)
    pair_es = pair_uy - pair_uu
    energy = field_es + pair_es

    # Physics residual penalty
    if arm == "none":
        physics = torch.zeros(B, dtype=a_k.dtype)
    else:
        rO = (xi2_O * a_k - 1.0) * f_O
        rO_sq = 2.0 * (rO.real.square() + rO.imag.square()).sum(dim=-1)  # (B,)
        if arm == "observed_sample":
            physics = rO_sq
        else:
            wb = xi2_H * b_k
            rH_re = wb * Z_re
            rH_im = wb * Z_im
            if arm == "full_sample":
                rH_sq = 2.0 * (rH_re.square() + rH_im.square()).sum(dim=-1)
                physics = rO_sq + rH_sq.mean(dim=-1)
            elif arm == "mean_4":
                m_re = rH_re[:, :4].mean(dim=1)
                m_im = rH_im[:, :4].mean(dim=1)
                physics = rO_sq + 2.0 * (m_re.square() + m_im.square()).sum(dim=-1)
            elif arm == "mean_16":
                m_re = rH_re.mean(dim=1)
                m_im = rH_im.mean(dim=1)
                physics = rO_sq + 2.0 * (m_re.square() + m_im.square()).sum(dim=-1)
            elif arm == "unbiased_mean":
                m_re = rH_re.mean(dim=1)
                m_im = rH_im.mean(dim=1)
                mean_sq = rO_sq + 2.0 * (m_re.square() + m_im.square()).sum(dim=-1)
                c_re = rH_re - m_re.unsqueeze(1)
                c_im = rH_im - m_im.unsqueeze(1)
                v_hat_R = 2.0 * (c_re.square() + c_im.square()).sum(dim=(-1, -2)) / (n_draws - 1)
                physics = mean_sq - v_hat_R / n_draws
            else:
                raise ValueError(f"Unknown arm {arm!r}")

    return energy + lam * physics, energy.detach(), physics.detach()


def _fit_one_job(job: dict[str, Any]) -> dict[str, Any]:
    """Fit one (kappa_full, arm) pair on seed-0 train/val ONLY and return validation metrics."""
    torch.set_num_threads(int(job["threads_per_worker"]))

    data_path = Path(job["data_path"])
    arm = str(job["arm"])
    kappa_full = float(job["kappa_full"])
    epochs = int(job["epochs"])
    batch_size = int(job["batch_size"])
    lr = float(job["lr"])
    weight_decay = float(job["weight_decay"])
    n_draws = int(job["n_draws"])
    eval_draws = int(job["eval_draws"])
    seed = int(job["seed"])

    setting = PoissonSetting2()
    data = load_splits(data_path)
    # Explicitly drop test split immediately so it can never be touched.
    data.pop("test", None)
    train, val = data["train"], data["val"]
    sigma = float(data["sigma_u"])
    t_star = setting.T_star_unscaled / (sigma**2)
    v_star = setting.V_hid_grid / (sigma**2)
    lam = 0.0 if arm == "none" else (kappa_full / t_star)

    grid = FourierGrid.create(n=32, dtype=torch.float32, device="cpu")
    torch.manual_seed(seed)
    model = LinearFourierOperator(grid, setting.s_hid, sigma)

    # Precompute Fourier coefficients for train and val (completion 0 for val selection)
    f_tr_hat = rfft2_norm(train["f_obs"].float())
    y_tr_hat = rfft2_norm(primary_targets(train["u"]).float())
    f_tr_O = f_tr_hat[:, grid.O_pos_ix, grid.O_pos_iy]
    y_tr_O = y_tr_hat[:, grid.O_pos_ix, grid.O_pos_iy]
    y_tr_H = y_tr_hat[:, grid.H_pos_ix, grid.H_pos_iy]
    y_tr_H_re, y_tr_H_im = y_tr_H.real.contiguous(), y_tr_H.imag.contiguous()

    f_va_hat = rfft2_norm(val["f_obs"].float())
    y_va_hat = rfft2_norm(primary_targets(val["u"]).float())
    f_va_O = f_va_hat[:, grid.O_pos_ix, grid.O_pos_iy]
    y_va_O = y_va_hat[:, grid.O_pos_ix, grid.O_pos_iy]
    y_va_H = y_va_hat[:, grid.H_pos_ix, grid.H_pos_iy]
    y_va_H_re, y_va_H_im = y_va_H.real.contiguous(), y_va_H.imag.contiguous()

    xi2_O = grid.xi_sq[grid.O_pos_ix, grid.O_pos_iy]
    xi2_H = grid.xi_sq[grid.H_pos_ix, grid.H_pos_iy]
    idx_i, idx_j = torch.triu_indices(n_draws, n_draws, offset=1)

    # Paired RNG streams matching train_model(seed=seed, validation_seed=seed+VALIDATION_SEED)
    torch.manual_seed(seed)
    shuffle_gen = torch.Generator().manual_seed(seed)
    train_noise_gen = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_obj = math.inf
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    finite = True

    total_batches = 0
    total_neg_batches = 0
    total_inputs = 0
    total_neg_inputs = 0
    grad_norms: list[float] = []
    max_grad_norm = 0.0
    last_epoch_neg_batch_frac = 0.0
    last_epoch_neg_input_frac = 0.0

    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        ep_batches = 0
        ep_neg_batches = 0
        ep_inputs = 0
        ep_neg_inputs = 0
        for idx in batch_indices(f_tr_O.shape[0], batch_size, generator=shuffle_gen, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            a_k, b_k = model.gains()
            per_input, _energy, physics = _spectral_objective_linear(
                a_k,
                b_k,
                f_tr_O[idx],
                y_tr_O[idx],
                y_tr_H_re[idx],
                y_tr_H_im[idx],
                xi2_O,
                xi2_H,
                idx_i,
                idx_j,
                arm,
                lam,
                n_draws,
                train_noise_gen,
            )
            loss = per_input.mean()
            if not torch.isfinite(loss):
                finite = False
                break
            loss.backward()
            g_sq = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    g_sq += float(torch.linalg.vector_norm(p.grad.detach().reshape(-1)).item()) ** 2
            gn = math.sqrt(g_sq)
            if not math.isfinite(gn):
                finite = False
                break
            grad_norms.append(gn)
            max_grad_norm = max(max_grad_norm, gn)
            ep_batches += 1
            ep_neg_batches += int(physics.mean().item() < 0.0)
            ep_inputs += int(idx.numel())
            ep_neg_inputs += int((physics < 0.0).sum().item())
            optimizer.step()

        total_batches += ep_batches
        total_neg_batches += ep_neg_batches
        total_inputs += ep_inputs
        total_neg_inputs += ep_neg_inputs
        last_epoch_neg_batch_frac = ep_neg_batches / ep_batches if ep_batches else math.nan
        last_epoch_neg_input_frac = ep_neg_inputs / ep_inputs if ep_inputs else math.nan

        if not finite:
            break

        # Validation checkpoint selection (seed 0 validation split ONLY)
        model.eval()
        with torch.no_grad():
            val_gen = torch.Generator().manual_seed(seed + VALIDATION_SEED)
            val_sum = 0.0
            val_seen = 0
            a_k, b_k = model.gains()
            for idx in batch_indices(f_va_O.shape[0], batch_size, shuffle=False):
                per_input, _, _ = _spectral_objective_linear(
                    a_k,
                    b_k,
                    f_va_O[idx],
                    y_va_O[idx],
                    y_va_H_re[idx],
                    y_va_H_im[idx],
                    xi2_O,
                    xi2_H,
                    idx_i,
                    idx_j,
                    arm,
                    lam,
                    n_draws,
                    val_gen,
                )
                val_sum += float(per_input.sum().item())
                val_seen += int(idx.numel())
            val_obj = val_sum / val_seen
            if not math.isfinite(val_obj):
                finite = False
                break
            if val_obj < best_val_obj:
                best_val_obj = val_obj
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        scheduler.step()

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    # Exact learned-gain metrics on the 336 independent hidden representatives + 144 observed
    with torch.no_grad():
        a_k, b_k = model.gains()
        a_np = a_k.detach().double().cpu().numpy()
        b_np = b_k.detach().double().cpu().numpy()
        v_learned = b_np * b_np

        spec = PopulationSpec.from_setting(setting, sigma)
        var_ratio = v_learned / spec.v_star
        exact_t_h_ratio = float(2.0 * np.sum(spec.xi_4 * v_learned) / spec.t_star)
        exact_r_l2 = float(2.0 * np.sum(v_learned) / spec.hidden_l2_star)
        exact_shell_ratios = {
            int(s): float(np.mean(var_ratio[spec.shells == s])) for s in range(9, 16)
        }
        a_star = (1.0 / setting.grid.xi_sq[setting.grid.O_pos_ix, setting.grid.O_pos_iy]).numpy()
        obs_gain_rel_err_max = float(np.max(np.abs(a_np - a_star) / np.abs(a_star)))
        obs_gain_rel_err_mean = float(np.mean(np.abs(a_np - a_star) / np.abs(a_star)))

        # Fast Parseval validation scoring on data["val"] (200 inputs, eval_draws draws/input)
        eval_gen = torch.Generator().manual_seed(seed + EVAL_SEED_OFFSET)
        inv_sqrt2 = math.sqrt(0.5)
        n_val = f_va_O.shape[0]
        # Exact analytical validation mean error (since linear model's E[U|f_obs] = a_k * f_obs)
        m_star_hat = rfft2_norm(val["m_star"].float())
        m_star_O = m_star_hat[:, grid.O_pos_ix, grid.O_pos_iy]
        mean_err_sq = float(2.0 * ((a_k * f_va_O - m_star_O).abs().square()).sum().item())
        mean_ref_sq = float(2.0 * (m_star_O.abs().square()).sum().item())
        val_rel_l2_mean_err = math.sqrt(mean_err_sq / mean_ref_sq)

        # Sampled validation energy score and T_H / R_L2 on val split (using 16-draw batches)
        val_es_sum = 0.0
        val_th_sum = 0.0
        val_l2_sum = 0.0
        xi4_H = grid.xi_4[grid.H_pos_ix, grid.H_pos_iy]
        for idx in batch_indices(n_val, batch_size, shuffle=False):
            _, es_b, _ = _spectral_objective_linear(
                a_k, b_k, f_va_O[idx], y_va_O[idx], y_va_H_re[idx], y_va_H_im[idx],
                xi2_O, xi2_H, idx_i, idx_j, "none", 0.0, n_draws, eval_gen,
            )
            val_es_sum += float(es_b.sum().item())
            B_cur = int(idx.numel())
            z_r = torch.randn((B_cur, eval_draws, b_k.shape[0]), generator=eval_gen, dtype=a_k.dtype) * inv_sqrt2
            z_i = torch.randn((B_cur, eval_draws, b_k.shape[0]), generator=eval_gen, dtype=a_k.dtype) * inv_sqrt2
            u_r = b_k * z_r
            u_i = b_k * z_i
            c_r = u_r - u_r.mean(dim=1, keepdim=True)
            c_i = u_i - u_i.mean(dim=1, keepdim=True)
            v_hat = (c_r.square() + c_i.square()).sum(dim=1) / (eval_draws - 1)  # (B_cur, 336)
            val_th_sum += float((2.0 * v_hat * xi4_H).sum().item())
            val_l2_sum += float((2.0 * v_hat).sum().item())
        val_energy_score = val_es_sum / n_val
        val_t_h_ratio = (val_th_sum / n_val) / t_star
        val_r_l2 = (val_l2_sum / n_val) / spec.hidden_l2_star

    c = ARM_C_VALUES[arm]
    kappa_eff = 0.0 if arm == "none" else (c * kappa_full)

    # Exact theoretical prediction at this kappa_eff on seed 0
    th_sol = solve_population_optimum(spec, lam, c)
    th = th_sol.breakdown

    return {
        "kappa_full": 0.0 if arm == "none" else kappa_full,
        "arm": arm,
        "c": c,
        "kappa_eff": kappa_eff,
        "lambda_scaled": lam,
        "lambda_orig": lam / sigma,
        "finite": finite,
        "best_epoch": best_epoch,
        "best_val_objective": best_val_obj,
        "seconds": elapsed,
        "exact_t_h_over_t_star": exact_t_h_ratio,
        "exact_r_l2": exact_r_l2,
        "exact_error_to_spread": 1.0 / exact_r_l2 if exact_r_l2 > 0 else math.inf,
        "val_t_h_over_t_star": val_t_h_ratio,
        "val_t_hc_over_t_star": 0.0,
        "val_r_l2": val_r_l2,
        "val_energy_score": val_energy_score,
        "val_rel_l2_mean_err": val_rel_l2_mean_err,
        "theory_t_h_over_t_star": th.t_h_over_t_star,
        "theory_r_l2": th.r_l2,
        "theory_error_to_spread": th.error_to_spread_hidden,
        "diff_t_h_vs_theory": exact_t_h_ratio - th.t_h_over_t_star,
        "diff_r_l2_vs_theory": exact_r_l2 - th.r_l2,
        "mode_mae_vs_theory": float(np.mean(np.abs(var_ratio - th_sol.variance_ratio))),
        "mode_max_abs_vs_theory": float(np.max(np.abs(var_ratio - th_sol.variance_ratio))),
        "shell_9_ratio": exact_shell_ratios[9],
        "shell_15_ratio": exact_shell_ratios[15],
        "obs_gain_rel_err_mean": obs_gain_rel_err_mean,
        "obs_gain_rel_err_max": obs_gain_rel_err_max,
        "train_neg_batch_frac": total_neg_batches / total_batches if total_batches else math.nan,
        "train_neg_input_frac": total_neg_inputs / total_inputs if total_inputs else math.nan,
        "last_epoch_neg_batch_frac": last_epoch_neg_batch_frac,
        "last_epoch_neg_input_frac": last_epoch_neg_input_frac,
        "mean_grad_norm": float(np.mean(grad_norms)) if grad_norms else math.nan,
        "max_grad_norm": max_grad_norm,
    }


def save_figure(fig: Figure, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")


def plot_lambda_sweep(
    out: Path,
    spec: PopulationSpec,
    rows: list[dict[str, Any]],
    kappas: tuple[float, ...],
) -> None:
    """Create two publication-quality figures: universal curve collapse & high-lambda control stability."""
    # Dense theoretical curve over kappa_eff in [0, 3.1]
    k_grid = np.concatenate(
        (
            np.array([0.0]),
            np.geomspace(1e-3, max(kappas) * 1.05, 90),
        )
    )
    th_t_h = []
    th_r_l2 = []
    for ke in k_grid:
        sol = solve_population_optimum(spec, float(ke) / spec.t_star, 1.0, grouped=True)
        th_t_h.append(sol.breakdown.t_h_over_t_star)
        th_r_l2.append(sol.breakdown.r_l2)
    th_t_h_arr = np.array(th_t_h)
    th_r_l2_arr = np.array(th_r_l2)

    none_row = next(r for r in rows if r["arm"] == "none")

    # Figure 1: Universal curve collapse in kappa_eff = c * kappa_full + dose-response in kappa_full
    fig1 = Figure(figsize=(12.6, 5.2), layout="constrained")
    ax_u, ax_k = fig1.subplots(1, 2)

    # Left: Universal collapse vs kappa_eff (log-x axis for clarity from 0.003 to 3.0)
    mask_pos = k_grid > 0
    ax_u.plot(k_grid[mask_pos], th_t_h_arr[mask_pos], color="#111111", lw=2.3, label="Exact theory $T_{\\mathcal{H}}^*(\\kappa_{\\mathrm{eff}})/T_*$", zorder=3)
    ax_u.plot(k_grid[mask_pos], th_r_l2_arr[mask_pos], color="#111111", lw=1.7, ls="--", label="Exact theory $R_{L^2}^*(\\kappa_{\\mathrm{eff}})$", zorder=3)

    for arm in BIASED_ARMS:
        sub = sorted([r for r in rows if r["arm"] == arm], key=lambda x: x["kappa_eff"])
        xs = [r["kappa_eff"] for r in sub]
        ys_t = [r["exact_t_h_over_t_star"] for r in sub]
        ys_r = [r["exact_r_l2"] for r in sub]
        ax_u.plot(
            xs, ys_t, ls="none", marker=ARM_MARKERS[arm], ms=6.8, color=ARM_COLORS[arm],
            mec="white", mew=0.6, label=ARM_LABELS[arm], zorder=5,
        )
        ax_u.plot(
            xs, ys_r, ls="none", marker=ARM_MARKERS[arm], ms=6.0, mfc="white",
            mec=ARM_COLORS[arm], mew=1.4, zorder=5,
        )

    ax_u.axvline(FROZEN_KAPPA, color="#777777", ls=":", lw=1.1)
    ax_u.text(FROZEN_KAPPA * 1.08, 0.22, "Frozen\n$\\kappa_{\\mathrm{full}}=0.30$", fontsize=8.0, color="#555555")
    ax_u.set_xscale("log")
    ax_u.set_xlim(2.2e-3, 3.8)
    ax_u.set_ylim(0.15, 1.04)
    ax_u.set_xlabel("Effective penalty $\\kappa_{\\mathrm{eff}} = c \\cdot \\lambda_{\\mathrm{scaled}} T_*$ (log scale)")
    ax_u.set_ylabel("Ratio to oracle truth")
    ax_u.set_title("A. Universal collapse of biased arms onto $T_{\\mathcal{H}}^*(\\kappa_{\\mathrm{eff}})/T_*$", loc="left", fontweight="bold", fontsize=10.5)
    ax_u.grid(True, which="major", axis="both", lw=0.5, color="#D8DFE2")
    ax_u.spines[["right", "top"]].set_visible(False)
    ax_u.legend(frameon=False, fontsize=8.0, loc="lower left")
    ax_u.text(
        0.98, 0.96, "Filled: $T_{\\mathcal{H}}/T_*$  |  Hollow: $R_{L^2}$",
        transform=ax_u.transAxes, ha="right", va="top", fontsize=8.0, color="#444444",
    )

    # Right: All 5 physics arms vs kappa_full (linear x axis) showing dose-response & flat controls
    k_lin = np.linspace(0.0, max(kappas), 120)
    for arm in BIASED_ARMS:
        c = ARM_C_VALUES[arm]
        th_c = [
            solve_population_optimum(spec, float(c * kf) / spec.t_star, 1.0, grouped=True).breakdown.t_h_over_t_star
            for kf in k_lin
        ]
        ax_k.plot(k_lin, th_c, color=ARM_COLORS[arm], lw=1.8, alpha=0.85, zorder=2)

    ax_k.axhline(none_row["exact_t_h_over_t_star"], color="#5A6570", ls="--", lw=1.2, label="Data-only baseline (none)", zorder=2)
    for arm in (*BIASED_ARMS, *CONTROL_ARMS):
        sub = sorted([r for r in rows if r["arm"] == arm], key=lambda x: x["kappa_full"])
        xs = [r["kappa_full"] for r in sub]
        ys = [r["exact_t_h_over_t_star"] for r in sub]
        ls = "-" if arm in CONTROL_ARMS else "none"
        ax_k.plot(
            xs, ys, ls=ls, lw=1.4, marker=ARM_MARKERS[arm], ms=6.2,
            color=ARM_COLORS[arm], mec="white", mew=0.6, label=ARM_LABELS[arm], zorder=5,
        )

    ax_k.axvline(FROZEN_KAPPA, color="#777777", ls=":", lw=1.1)
    ax_k.text(FROZEN_KAPPA + 0.06, 0.55, "Frozen\n$\\kappa_{\\mathrm{full}}=0.30$", fontsize=8.0, color="#555555")
    ax_k.set_xlim(-0.08, max(kappas) + 0.15)
    ax_k.set_ylim(0.14, 1.06)
    ax_k.set_xlabel("Full-sample physics scale $\\kappa_{\\mathrm{full}} = \\lambda_{\\mathrm{scaled}} T_*$")
    ax_k.set_ylabel("Hidden variance ratio $T_{\\mathcal{H}} / T_*$")
    ax_k.set_title("B. Dose–response vs. $\\kappa_{\\mathrm{full}}$ (seed 0 validation, exploratory)", loc="left", fontweight="bold", fontsize=10.5)
    ax_k.grid(axis="y", lw=0.5, color="#D8DFE2")
    ax_k.spines[["right", "top"]].set_visible(False)
    ax_k.legend(frameon=False, fontsize=7.8, loc="lower left")

    save_figure(fig1, out, "universal_curve_and_dose_response")

    # Figure 2: Control stability & unbiased_mean diagnostics across kappa_full in [0.05, 3.0]
    fig2 = Figure(figsize=(12.6, 4.3), layout="constrained")
    ax_c1, ax_c2, ax_c3 = fig2.subplots(1, 3)

    unb = sorted([r for r in rows if r["arm"] == "unbiased_mean"], key=lambda x: x["kappa_full"])
    obs = sorted([r for r in rows if r["arm"] == "observed_sample"], key=lambda x: x["kappa_full"])
    full = sorted([r for r in rows if r["arm"] == "full_sample"], key=lambda x: x["kappa_full"])
    ks = [r["kappa_full"] for r in unb]

    # Panel 1: Relative T_H drift (%) of controls vs none
    base_t = none_row["exact_t_h_over_t_star"]
    unb_rel = [(r["exact_t_h_over_t_star"] / base_t - 1.0) * 100.0 for r in unb]
    obs_rel = [(r["exact_t_h_over_t_star"] / base_t - 1.0) * 100.0 for r in obs]
    ax_c1.axhline(0.0, color="#777777", ls="--", lw=1.0)
    ax_c1.plot(ks, unb_rel, marker="D", ms=5.5, lw=1.8, color=ARM_COLORS["unbiased_mean"], label="Unbiased mean")
    ax_c1.plot(ks, obs_rel, marker="v", ms=5.5, lw=1.8, color=ARM_COLORS["observed_sample"], label="Observed sample")
    ax_c1.axvline(FROZEN_KAPPA, color="#777777", ls=":", lw=1.0)
    ax_c1.set_xlabel("$\\kappa_{\\mathrm{full}} = \\lambda_{\\mathrm{scaled}} T_*$")
    ax_c1.set_ylabel("Relative $\\Delta T_{\\mathcal{H}}$ vs. data-only (%)")
    ax_c1.set_title("A. Control drift across $10\\times$ higher $\\lambda$", loc="left", fontweight="bold", fontsize=10)
    ax_c1.grid(axis="y", lw=0.5, color="#D8DFE2")
    ax_c1.spines[["right", "top"]].set_visible(False)
    ax_c1.legend(frameon=False, fontsize=8.2)

    # Panel 2: Gradient norms (mean & max) for unbiased_mean vs observed_sample vs full_sample
    for sub, arm, lbl in [
        (unb, "unbiased_mean", "Unbiased mean"),
        (obs, "observed_sample", "Observed sample"),
        (full, "full_sample", "Full sample"),
    ]:
        ax_c2.plot(
            ks, [r["mean_grad_norm"] for r in sub], marker=ARM_MARKERS[arm], ms=5.5, lw=1.8,
            color=ARM_COLORS[arm], label=f"{lbl} (mean)",
        )
        ax_c2.plot(
            ks, [r["max_grad_norm"] for r in sub], marker=ARM_MARKERS[arm], ms=4.5, lw=1.2, ls="--",
            color=ARM_COLORS[arm], alpha=0.65,
        )
    ax_c2.axvline(FROZEN_KAPPA, color="#777777", ls=":", lw=1.0)
    ax_c2.set_yscale("log")
    ax_c2.set_xlabel("$\\kappa_{\\mathrm{full}} = \\lambda_{\\mathrm{scaled}} T_*$")
    ax_c2.set_ylabel("Gradient $L^2$ norm (solid: mean, dashed: max)")
    ax_c2.set_title("B. Optimizer gradient norm vs. $\\kappa_{\\mathrm{full}}$", loc="left", fontweight="bold", fontsize=10)
    ax_c2.grid(axis="y", lw=0.5, color="#D8DFE2")
    ax_c2.spines[["right", "top"]].set_visible(False)
    ax_c2.legend(frameon=False, fontsize=7.8, loc="upper left")

    # Panel 3: Unbiased mean negative batch & input fractions
    ax_c3.plot(
        ks, [r["train_neg_batch_frac"] for r in unb], marker="o", ms=5.5, lw=1.8,
        color=ARM_COLORS["unbiased_mean"], label="Negative mini-batches (all epochs)",
    )
    ax_c3.plot(
        ks, [r["train_neg_input_frac"] for r in unb], marker="s", ms=5.0, lw=1.6, ls="--",
        color="#BD552B", label="Negative per-input physics (all epochs)",
    )
    ax_c3.axhline(0.5, color="#777777", ls=":", lw=1.0)
    ax_c3.axvline(FROZEN_KAPPA, color="#777777", ls=":", lw=1.0)
    ax_c3.set_ylim(0.35, 0.70)
    ax_c3.set_xlabel("$\\kappa_{\\mathrm{full}} = \\lambda_{\\mathrm{scaled}} T_*$")
    ax_c3.set_ylabel("Fraction with physics loss < 0")
    ax_c3.set_title("C. Unclamped unbiased-mean negative rates", loc="left", fontweight="bold", fontsize=10)
    ax_c3.grid(axis="y", lw=0.5, color="#D8DFE2")
    ax_c3.spines[["right", "top"]].set_visible(False)
    ax_c3.legend(frameon=False, fontsize=7.8, loc="lower right")

    fig2.suptitle(
        "Exploratory $\\lambda$ sweep · Control stability & gradient diagnostics (linear/fixed, seed 0 validation only)",
        fontsize=12,
        fontweight="bold",
    )
    save_figure(fig2, out, "control_stability_diagnostics")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_PARENT)
    parser.add_argument("--kappas", type=float, nargs="+", default=list(DEFAULT_KAPPAS))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--n-draws", type=int, default=16)
    parser.add_argument("--eval-draws", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=2)
    parser.add_argument("--replot", type=Path, default=None, help="Re-render figures from cached sweep_results.csv.")
    args = parser.parse_args()

    setting = PoissonSetting2()
    if args.replot is not None:
        out = args.replot
        meta = json.loads((out / "metadata.json").read_text())
        spec = PopulationSpec.from_setting(setting, float(meta["sigma_u"]))
        with (out / "sweep_results.csv").open(newline="") as f:
            raw_rows = list(csv.DictReader(f))
        float_cols = {
            "kappa_full", "c", "kappa_eff", "exact_t_h_over_t_star", "exact_r_l2",
            "mean_grad_norm", "max_grad_norm", "train_neg_batch_frac", "train_neg_input_frac",
        }
        rows = [{k: (float(v) if k in float_cols else v) for k, v in r.items()} for r in raw_rows]
        plot_lambda_sweep(out, spec, rows, tuple(float(k) for k in meta["kappas"]))
        print(f"Replotted lambda sweep figures in {out}")
        return

    kappas = tuple(sorted(set(float(k) for k in args.kappas)))
    if any(k <= 0.0 or not math.isfinite(k) for k in kappas):
        raise ValueError(f"All kappas must be positive and finite, got {kappas}.")

    data = load_splits(args.data_path)
    data.pop("test", None)  # Strictly validation-only
    sigma = float(data["sigma_u"])
    seed = int(data["seed"])
    if seed != 0:
        raise ValueError(f"Exploratory lambda sweep is restricted to seed 0 development data, got seed={seed}.")
    spec = PopulationSpec.from_setting(setting, sigma)

    out = reserve_attempt(args.out_dir)
    print(f"exploratory_lambda_sweep | validation only | {out} | kappas={kappas} | workers={args.workers}", flush=True)

    # Build paired job list: 1 `none` baseline + 5 physics arms per kappa
    jobs: list[dict[str, Any]] = [
        {
            "data_path": str(args.data_path),
            "arm": "none",
            "kappa_full": 0.0,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "n_draws": args.n_draws,
            "eval_draws": args.eval_draws,
            "seed": seed,
            "threads_per_worker": args.threads_per_worker,
        }
    ]
    for kf in kappas:
        for arm in PHYSICS_ARMS:
            if arm == "none":
                continue
            jobs.append(
                {
                    **jobs[0],
                    "arm": arm,
                    "kappa_full": kf,
                }
            )

    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    if args.workers <= 1:
        for i, job in enumerate(jobs, 1):
            row = _fit_one_job(job)
            results.append(row)
            print(
                f"[{i:2d}/{len(jobs)}] kappa={row['kappa_full']:4.2f} {row['arm']:<16s} "
                f"T_H/T*={row['exact_t_h_over_t_star']:.4f} (theory {row['theory_t_h_over_t_star']:.4f}) "
                f"grad_max={row['max_grad_norm']:.2e} ({row['seconds']:.1f}s)",
                flush=True,
            )
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            futs = {pool.submit(_fit_one_job, job): job for job in jobs}
            for i, fut in enumerate(as_completed(futs), 1):
                row = fut.result()
                results.append(row)
                print(
                    f"[{i:2d}/{len(jobs)}] kappa={row['kappa_full']:4.2f} {row['arm']:<16s} "
                    f"T_H/T*={row['exact_t_h_over_t_star']:.4f} (theory {row['theory_t_h_over_t_star']:.4f}) "
                    f"grad_max={row['max_grad_norm']:.2e} ({row['seconds']:.1f}s)",
                    flush=True,
                )

    total_wall = time.perf_counter() - t_start
    arm_order = {a: i for i, a in enumerate(PHYSICS_ARMS)}
    results.sort(key=lambda r: (r["kappa_full"], arm_order[r["arm"]]))

    # Add relative_t_h vs paired `none`
    none_t_h = next(r["exact_t_h_over_t_star"] for r in results if r["arm"] == "none")
    for r in results:
        r["rel_t_h_vs_none"] = r["exact_t_h_over_t_star"] / none_t_h - 1.0
        r["theory_rel_t_h"] = r["theory_t_h_over_t_star"] - 1.0
        r["diff_rel_t_h_pp"] = (r["rel_t_h_vs_none"] - r["theory_rel_t_h"]) * 100.0

    write_csv(out / "sweep_results.csv", results)
    plot_lambda_sweep(out, spec, results, kappas)

    # Summary statistics for metadata
    biased_rows = [r for r in results if r["arm"] in BIASED_ARMS]
    unb_rows = [r for r in results if r["arm"] == "unbiased_mean"]
    obs_rows = [r for r in results if r["arm"] == "observed_sample"]
    metadata = {
        "protocol": "exploratory_lambda_sweep",
        "scientific_run": False,
        "split_used": "val",
        "test_split_untouched": True,
        "data_path": str(args.data_path),
        "seed": seed,
        "sigma_u": sigma,
        "T_star_scaled": spec.t_star,
        "kappas": list(kappas),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "n_draws": args.n_draws,
        "eval_draws": args.eval_draws,
        "n_fits": len(results),
        "all_finite": all(r["finite"] for r in results),
        "wall_seconds": total_wall,
        "biased_vs_universal_theory": {
            "max_abs_t_h_diff": max(abs(r["diff_t_h_vs_theory"]) for r in biased_rows),
            "mean_abs_t_h_diff": float(np.mean([abs(r["diff_t_h_vs_theory"]) for r in biased_rows])),
            "max_abs_rel_t_h_diff_pp": max(abs(r["diff_rel_t_h_pp"]) for r in biased_rows),
            "max_abs_r_l2_diff": max(abs(r["diff_r_l2_vs_theory"]) for r in biased_rows),
        },
        "control_stability": {
            "unbiased_mean_max_abs_rel_drift_pct": max(abs(r["rel_t_h_vs_none"]) * 100.0 for r in unb_rows),
            "observed_sample_max_abs_rel_drift_pct": max(abs(r["rel_t_h_vs_none"]) * 100.0 for r in obs_rows),
            "unbiased_mean_max_grad_norm_at_max_kappa": unb_rows[-1]["max_grad_norm"],
            "unbiased_mean_neg_batch_frac_range": [
                min(r["train_neg_batch_frac"] for r in unb_rows),
                max(r["train_neg_batch_frac"] for r in unb_rows),
            ],
        },
    }
    dump_json(out / "metadata.json", metadata)

    # Markdown summary table
    lines = [
        "# Exploratory $\\lambda$ sweep (linear/fixed, seed 0 validation only)",
        "",
        "Exploratory analysis outside the frozen replication protocol (`scientific_run: false`, validation split only; test split untouched).",
        f"Completed `{len(results)}` paired linear fits in `{total_wall:.1f}s` (all finite: `{metadata['all_finite']}`).",
        "",
        "## Biased arms vs. exact universal curve $T_{\\mathcal H}^*(\\kappa_{\\mathrm{eff}})/T_*$",
        "",
        "| $\\kappa_{\\mathrm{full}}$ | Arm | $\\kappa_{\\mathrm{eff}}$ | Learned $T_{\\mathcal H}/T_*$ | Theory $T_{\\mathcal H}^*/T_*$ | Diff | Learned $R_{L^2}$ | Theory $R_{L^2}^*$ | Mode MAE |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in biased_rows:
        lines.append(
            f"| {r['kappa_full']:.2f} | `{r['arm']}` | {r['kappa_eff']:.4f} "
            f"| {r['exact_t_h_over_t_star']:.4f} | {r['theory_t_h_over_t_star']:.4f} "
            f"| {r['diff_t_h_vs_theory']:+.4f} "
            f"| {r['exact_r_l2']:.4f} | {r['theory_r_l2']:.4f} | {r['mode_mae_vs_theory']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Control stability across $\\kappa_{\\mathrm{full}} \\in [0.05, 3.00]$ (`none` $T_{\\mathcal H}/T_* = "
            + f"{none_t_h:.4f}$)",
            "",
            "| $\\kappa_{\\mathrm{full}}$ | `unbiased_mean` $\\Delta T_{\\mathcal H}$ | `unbiased_mean` neg batch | `unbiased_mean` max grad | `observed_sample` $\\Delta T_{\\mathcal H}$ | `observed_sample` max grad |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    unb_map = {r["kappa_full"]: r for r in unb_rows}
    obs_map = {r["kappa_full"]: r for r in obs_rows}
    for kf in kappas:
        u = unb_map[kf]
        o = obs_map[kf]
        lines.append(
            f"| {kf:.2f} | {u['rel_t_h_vs_none']*100:+.4f}% | {u['train_neg_batch_frac']:.3f} | {u['max_grad_norm']:.2e} "
            f"| {o['rel_t_h_vs_none']*100:+.5f}% | {o['max_grad_norm']:.2e} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"Saved exploratory lambda sweep to {out} in {total_wall:.1f}s")


if __name__ == "__main__":
    main()
