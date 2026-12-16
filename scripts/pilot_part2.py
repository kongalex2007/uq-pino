#!/usr/bin/env python3
"""Stage 1 timed pilot for PINO-Research-Extension v3 (§4.2).

Runs three fast diagnostic pilots and writes a revised Stage 2 compute budget:
  1. Spread survival on fully observed Setting 1 Poisson (Part2FNO, K=12, M=16):
     reports initial vs final Band 1 & Band 2 predictive variance V_B and relative L^2 error.
  2. Unbiased mean physics estimator stability (`arm='unbiased_mean'`, unclamped):
     reports negative-batch fraction, gradient norm statistics, and finiteness.
  3. Timed 128^2 Regime B Darcy step (32^2 data + 128^2 physics with 192^2 3/2-rule
     de-aliased flux, M=16 draws, supporting `--chunk-draws`):
     measures wall time per step, peak CUDA/CPU memory (MiB), and projects Stage 2 GPU-hours.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

from uq_pino.darcy import (
    darcy_residual_hat,
    eval_coeffs_on_grid,
    make_fixed_darcy_cond_forcing,
    make_fixed_darcy_forcing,
    sample_log_permeability_coeffs,
)
from uq_pino.fourier import FourierGrid, rfft2_norm, spatial_l2_norm
from uq_pino.models import Part2FNO
from uq_pino.part2_data import (
    Part2PoissonConfig,
    build_part2_poisson_splits,
    part2_band_masks,
)
from uq_pino.part2_losses import (
    compute_part2_physics_loss,
    hilbert_energy_score_l2,
)
from uq_pino.part2_train import (
    Part2TrainConfig,
    _grad_norm,
    _peak_memory_mib,
    _pno_data_step_backward,
    _pno_physics_step_backward,
    _reset_peak_memory,
    build_cond_inputs,
    compute_channel_rms,
    dump_json,
    evaluate_pno_validation,
    next_attempt_dir,
    resolve_device,
    resolve_part2_physics_weights,
    train_part2_pno,
)


SPREAD_OVER_ERROR_MIN = 0.1
SPREAD_SURVIVAL_RATIO_MIN = 1e-3


def evaluate_spread_survival_gate(
    init_stats: dict[str, float],
    final_stats: dict[str, float],
    *,
    min_v_over_e: float = SPREAD_OVER_ERROR_MIN,
    min_survival_ratio: float = SPREAD_SURVIVAL_RATIO_MIN,
) -> dict[str, Any]:
    """Evaluate Stage 1 spread survival gate on Band 1 and Band 2.

    Requires positive spread on Band 1 (`V_band1 > 0.0`) and both meaningful
    spread-to-debiased-error ratio (`V_band2 / E_band2 >= min_v_over_e`, default 0.1)
    and survival relative to initialization (`V_band2_final / V_band2_init >= min_survival_ratio`,
    default 1e-3) on Band 2. Logs both Band 1 and Band 2 ratios for diagnostics.
    """
    v1_init, v2_init = float(init_stats["V_band1"]), float(init_stats["V_band2"])
    v1_fin, v2_fin = float(final_stats["V_band1"]), float(final_stats["V_band2"])
    e1_fin, e2_fin = float(final_stats["E_band1"]), float(final_stats["E_band2"])

    surv1 = (v1_fin / v1_init) if v1_init > 0.0 else None
    surv2 = (v2_fin / v2_init) if v2_init > 0.0 else None
    v_over_e1 = (v1_fin / e1_fin) if e1_fin > 0.0 else None
    v_over_e2 = (v2_fin / e2_fin) if e2_fin > 0.0 else None

    b1_ok = bool(v1_fin > 0.0)
    b2_ratio_ok = bool(
        (e2_fin <= 0.0 and v2_fin > 0.0)
        or (v_over_e2 is not None and v_over_e2 >= min_v_over_e)
    )
    b2_ok = bool(
        v2_fin > 0.0
        and surv2 is not None
        and surv2 >= min_survival_ratio
        and b2_ratio_ok
    )
    return {
        "survival_ratio_band1": surv1,
        "survival_ratio_band2": surv2,
        "V_over_E_band1": v_over_e1,
        "V_over_E_band2": v_over_e2,
        "gate_thresholds": {
            "min_v_over_e": float(min_v_over_e),
            "min_survival_ratio": float(min_survival_ratio),
        },
        "band1_passed": b1_ok,
        "band2_passed": b2_ok,
        "spread_survived": bool(b1_ok and b2_ok),
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


@torch.no_grad()
def measure_band_spread_and_error(
    model: Part2FNO,
    val_x: torch.Tensor,
    val_u: torch.Tensor,
    grid: FourierGrid,
    *,
    n_draws: int,
    seed: int,
    K: int = 12,
    chunk_draws: int | None = None,
    batch_size: int = 16,
) -> dict[str, float]:
    """Compute Band 1 & Band 2 predictive variance V_B, MC-debiased error E_B, raw error E_raw_B, and mean relative L^2 error."""
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=val_x.device).manual_seed(int(seed))

    n_val = int(val_x.shape[0])
    bs = max(1, min(int(batch_size), n_val))
    w = grid.hermitian_weights.to(device=val_x.device, dtype=torch.float64)
    masks = {
        bname: part2_band_masks(grid, K=K)[bname].to(device=val_x.device)
        for bname in ("band1", "band2")
    }

    rel_l2_sum = 0.0
    es_l2_sum = 0.0
    v_sums = {"band1": 0.0, "band2": 0.0}
    e_raw_sums = {"band1": 0.0, "band2": 0.0}
    e_deb_sums = {"band1": 0.0, "band2": 0.0}

    for start in range(0, n_val, bs):
        end = min(start + bs, n_val)
        xb = val_x[start:end]
        ub = val_u[start:end]

        if chunk_draws is not None and chunk_draws < n_draws:
            chunks = []
            rem = n_draws
            while rem > 0:
                c = min(chunk_draws, rem)
                chunks.append(model.sample(xb, c, generator=gen))
                rem -= c
            U = torch.cat(chunks, dim=1)
        else:
            U = model.sample(xb, n_draws, generator=gen)

        u_bar = U.mean(dim=1)
        rel_l2 = spatial_l2_norm(u_bar - ub) / spatial_l2_norm(ub).clamp_min(1e-30)
        rel_l2_sum += float(rel_l2.to(torch.float64).sum().item())
        es_l2_sum += float(hilbert_energy_score_l2(U, ub).to(torch.float64).sum().item())

        U_hat = rfft2_norm(U.to(torch.float64))
        u_true_hat = rfft2_norm(ub.to(torch.float64))
        u_bar_hat = U_hat.mean(dim=1)
        diff_c = U_hat - u_bar_hat.unsqueeze(1)
        v_hat_k = (diff_c.real.pow(2) + diff_c.imag.pow(2)).sum(dim=1) / float(max(n_draws - 1, 1))
        err_hat_k = (u_bar_hat - u_true_hat).real.pow(2) + (u_bar_hat - u_true_hat).imag.pow(2)
        deb_err_hat_k = (err_hat_k - v_hat_k / float(n_draws)) if n_draws >= 2 else err_hat_k

        for bname, mask in masks.items():
            v_sums[bname] += float((w[mask] * v_hat_k[:, mask]).sum(dim=-1).sum().item())
            e_raw_sums[bname] += float((w[mask] * err_hat_k[:, mask]).sum(dim=-1).sum().item())
            e_deb_sums[bname] += float((w[mask] * deb_err_hat_k[:, mask]).sum(dim=-1).sum().item())

    out: dict[str, float] = {
        "rel_l2_mean_error": rel_l2_sum / float(n_val),
        "es_l2": es_l2_sum / float(n_val),
    }
    for bname in ("band1", "band2"):
        v_b = v_sums[bname] / float(n_val)
        e_raw_b = e_raw_sums[bname] / float(n_val)
        e_b = max(0.0, e_deb_sums[bname] / float(n_val))
        out[f"V_{bname}"] = v_b
        out[f"E_{bname}"] = e_b
        out[f"E_raw_{bname}"] = e_raw_b
        out[f"r_{bname}"] = (e_b / v_b) if v_b > 0.0 else float("nan")

    if was_training:
        model.train()
    return out


def run_pilot_1_spread_survival(
    *,
    attempt_dir: Path,
    device: torch.device,
    seed: int,
    width: int,
    proj_width: int,
    epochs: int,
    batch_size: int,
    n_draws: int,
    n_val_draws: int | None = None,
    chunk_draws: int | None,
    smoke: bool,
) -> tuple[dict[str, Any], dict[str, Any], Part2FNO]:
    """Pilot 1: Spread survival on fully observed Setting 1 Poisson (Part2FNO, K=12)."""
    eval_draws = int(n_val_draws) if n_val_draws is not None else (4 if smoke else 64)
    ds_cfg = Part2PoissonConfig(
        n_train=16 if smoke else 1000,
        n_unlabeled=0,
        n_val=8 if smoke else 200,
        n_cal=4,
        n_test=4,
        n_test_fine=4,
        n_ref=64 if smoke else 128,
        grids=(32, 64),
        phys_grid_regime_b=64,
    )
    ds = build_part2_poisson_splits(ds_cfg, seed=seed, device="cpu")
    train_x = build_cond_inputs(ds["train"], "poisson", 32, device, torch.float32)
    train_u = ds["train"][32]["u"].to(device=device, dtype=torch.float32)
    val_x = build_cond_inputs(ds["val"], "poisson", 32, device, torch.float32)
    val_u = ds["val"][32]["u"].to(device=device, dtype=torch.float32)
    ch_rms = compute_channel_rms(train_x)
    grid32 = FourierGrid.create(n=32, dtype=torch.float32, device=device)

    torch.manual_seed(seed)
    model = Part2FNO(
        in_channels=1,
        width=width,
        n_layers=4,
        modes=12,
        proj_width=proj_width,
        use_latent=True,
        latent_rms=1.0,
        latent_mode="band_limited",
        latent_max_k=15,
        channel_rms=ch_rms,
        dtype=torch.float32,
        device=device,
    )

    init_stats = measure_band_spread_and_error(
        model,
        val_x,
        val_u,
        grid32,
        n_draws=eval_draws,
        seed=seed + 1001,
        chunk_draws=chunk_draws,
        batch_size=batch_size,
    )

    cfg = Part2TrainConfig(
        lr=1e-3,
        weight_decay=1e-4,
        epochs=epochs,
        batch_size=batch_size,
        phys_batch_size=batch_size,
        n_train_draws=n_draws,
        n_val_draws=eval_draws,
        chunk_draws=chunk_draws,
        seed=seed,
    )
    ckpt_dir = attempt_dir / "pilot_poisson_none"
    fit_rec = train_part2_pno(
        model,
        train_x=train_x,
        train_u=train_u,
        val_x=val_x,
        val_u=val_u,
        pde="poisson",
        arm="none",
        preconditioner="raw",
        residual_mode="exact",
        lambda_tilde=0.0,
        sigma_u=ds["sigma_u"],
        xi_ref=ds["xi_ref"],
        l_ref_sq=ds["l_ref_sq"],
        config=cfg,
        run_id="pilot_poisson_none",
        checkpoint_dir=ckpt_dir,
    )

    # Evaluate both best.pt (selected) and last.pt (last) checkpoints
    best_payload = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_payload["state_dict"], strict=True)
    selected_stats = measure_band_spread_and_error(
        model,
        val_x,
        val_u,
        grid32,
        n_draws=eval_draws,
        seed=seed + 1001,
        chunk_draws=chunk_draws,
        batch_size=batch_size,
    )
    selected_gate = evaluate_spread_survival_gate(init_stats, selected_stats)

    last_payload = torch.load(ckpt_dir / "last.pt", map_location=device, weights_only=False)
    model.load_state_dict(last_payload["state_dict"], strict=True)
    last_stats = measure_band_spread_and_error(
        model,
        val_x,
        val_u,
        grid32,
        n_draws=eval_draws,
        seed=seed + 1001,
        chunk_draws=chunk_draws,
        batch_size=batch_size,
    )
    last_gate = evaluate_spread_survival_gate(init_stats, last_stats)

    # Leave model restored to selected (best.pt) state
    model.load_state_dict(best_payload["state_dict"], strict=True)

    summary = {
        "n_train": ds_cfg.n_train,
        "n_val": ds_cfg.n_val,
        "epochs": epochs,
        "n_draws": n_draws,
        "n_train_draws": n_draws,
        "n_val_draws": eval_draws,
        "width": width,
        "best_epoch": fit_rec["best_epoch"],
        "best_step": fit_rec["best_step"],
        "initial": init_stats,
        "selected": selected_stats,
        "last": last_stats,
        "selected_gate": selected_gate,
        "last_gate": last_gate,
        "spread_survived_selected": selected_gate["spread_survived"],
        "spread_survived_last": last_gate["spread_survived"],
        "spread_survived": bool(
            selected_gate["spread_survived"] and last_gate["spread_survived"]
        ),
        "wall_seconds": fit_rec["wall_seconds"],
    }
    return summary, ds, model


def run_pilot_2_unbiased_mean_stability(
    *,
    ds: dict[str, Any],
    device: torch.device,
    seed: int,
    width: int,
    proj_width: int,
    batch_size: int,
    n_draws: int,
    chunk_draws: int | None,
    n_steps: int,
    lambda_tilde: float = 0.1,
) -> dict[str, Any]:
    """Pilot 2: Unclamped unbiased mean physics estimator stability."""
    train_x = build_cond_inputs(ds["train"], "poisson", 32, device, torch.float32)
    train_u = ds["train"][32]["u"].to(device=device, dtype=torch.float32)
    ch_rms = compute_channel_rms(train_x)
    grid32 = FourierGrid.create(n=32, dtype=torch.float32, device=device)

    torch.manual_seed(seed + 200)
    model = Part2FNO(
        in_channels=1,
        width=width,
        n_layers=4,
        modes=12,
        proj_width=proj_width,
        use_latent=True,
        latent_rms=1.0,
        latent_mode="band_limited",
        latent_max_k=15,
        channel_rms=ch_rms,
        dtype=torch.float32,
        device=device,
    )
    model.train()

    weights = resolve_part2_physics_weights(
        lambda_tilde=lambda_tilde,
        model_family="pno",
        arm="unbiased_mean",
        preconditioner="raw",
        sigma_u=ds["sigma_u"],
        xi_ref=ds["xi_ref"],
        l_ref_sq=ds["l_ref_sq"],
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    gen = torch.Generator(device=device).manual_seed(seed + 201)
    n_train = int(train_x.shape[0])

    grad_norms: list[float] = []
    phys_losses: list[float] = []
    neg_input_fracs: list[float] = []
    neg_batches = 0
    all_finite = True

    for step in range(n_steps):
        start = (step * batch_size) % n_train
        idx = torch.arange(start, start + batch_size) % n_train
        xb = train_x[idx]
        ub = train_u[idx]

        optimizer.zero_grad(set_to_none=True)
        es_val, phys_val, neg_in_frac, is_neg = _pno_data_step_backward(
            model=model,
            x_data=xb,
            u_data=ub,
            pde="poisson",
            residual_mode="exact",
            data_grid=grid32,
            include_same_input_physics=True,
            arm="unbiased_mean",
            sobolev_s=weights.sobolev_s,
            lambda_scaled=weights.lambda_scaled,
            n_draws=n_draws,
            chunk_draws=chunk_draws,
            chunk_pairs=None,
            generator=gen,
        )
        gn = _grad_norm(model)
        step_finite = math.isfinite(es_val) and math.isfinite(phys_val) and math.isfinite(gn)
        if not step_finite:
            all_finite = False
        grad_norms.append(gn)
        phys_losses.append(phys_val)
        neg_input_fracs.append(neg_in_frac)
        if is_neg:
            neg_batches += 1
        optimizer.step()

    finite_gn = [g for g in grad_norms if math.isfinite(g)]
    return {
        "n_steps": n_steps,
        "n_draws": n_draws,
        "lambda_tilde": lambda_tilde,
        "lambda_scaled": weights.lambda_scaled,
        "negative_batch_count": neg_batches,
        "negative_batch_fraction": float(neg_batches) / float(max(n_steps, 1)),
        "negative_input_fraction_mean": float(statistics.fmean(neg_input_fracs)) if neg_input_fracs else 0.0,
        "phys_loss_min": float(min(phys_losses)) if phys_losses else 0.0,
        "phys_loss_max": float(max(phys_losses)) if phys_losses else 0.0,
        "grad_norm_min": float(min(finite_gn)) if finite_gn else None,
        "grad_norm_median": float(statistics.median(finite_gn)) if finite_gn else None,
        "grad_norm_mean": float(statistics.fmean(finite_gn)) if finite_gn else None,
        "grad_norm_max": float(max(finite_gn)) if finite_gn else None,
        "all_finite": all_finite,
        "stable": bool(all_finite and (max(finite_gn) < 1e4 if finite_gn else False)),
    }


def run_pilot_3_darcy_regime_b_timing(
    *,
    device: torch.device,
    seed: int,
    width: int,
    proj_width: int,
    batch_size: int,
    phys_batch_size: int,
    n_draws: int,
    chunk_draws: int | None,
    n_timed_steps: int,
    n_val: int = 200,
    n_val_draws: int = 64,
    n_val_timed_passes: int = 2,
) -> dict[str, Any]:
    """Pilot 3: Timed 128^2 Regime B Darcy step, 32^2 Regime A Darcy step, and 64-draw validation pass."""
    gen = torch.Generator(device=device).manual_seed(seed + 300)

    # Construct synthetic 32^2 labeled data batch and 128^2 Darcy physics batch.
    # Conditioning inputs use grid-invariant f_15; PDE residuals use full f_31.
    g_data = sample_log_permeability_coeffs((batch_size,), max_k=8, dtype=torch.float32, device=device, generator=gen)
    a_32 = torch.exp(eval_coeffs_on_grid(g_data, 32))
    f_32_cond = make_fixed_darcy_cond_forcing(32, max_k_pde=31, max_k_cond=15, dtype=torch.float32, device=device)
    f_32_pde = make_fixed_darcy_forcing(32, max_k=31, dtype=torch.float32, device=device)
    x_data = torch.stack((a_32, f_32_cond.unsqueeze(0).expand(batch_size, 32, 32)), dim=1)
    u_data = torch.randn((batch_size, 32, 32), generator=gen, dtype=torch.float32, device=device)
    u_data = u_data - u_data.mean(dim=(-2, -1), keepdim=True)

    g_phys = sample_log_permeability_coeffs(
        (phys_batch_size,), max_k=8, dtype=torch.float32, device=device, generator=gen
    )
    a_128 = torch.exp(eval_coeffs_on_grid(g_phys, 128))
    f_128_cond = make_fixed_darcy_cond_forcing(128, max_k_pde=31, max_k_cond=15, dtype=torch.float32, device=device)
    f_128_pde = make_fixed_darcy_forcing(128, max_k=31, dtype=torch.float32, device=device)
    x_phys = torch.stack((a_128, f_128_cond.unsqueeze(0).expand(phys_batch_size, 128, 128)), dim=1)

    g_val = sample_log_permeability_coeffs((n_val,), max_k=8, dtype=torch.float32, device=device, generator=gen)
    a_val = torch.exp(eval_coeffs_on_grid(g_val, 32))
    val_x = torch.stack((a_val, f_32_cond.unsqueeze(0).expand(n_val, 32, 32)), dim=1)
    val_u = torch.randn((n_val, 32, 32), generator=gen, dtype=torch.float32, device=device)
    val_u = val_u - val_u.mean(dim=(-2, -1), keepdim=True)

    grid32 = FourierGrid.create(n=32, dtype=torch.float32, device=device)
    grid128 = FourierGrid.create(n=128, dtype=torch.float32, device=device)

    torch.manual_seed(seed + 301)
    model = Part2FNO(
        in_channels=2,
        width=width,
        n_layers=4,
        modes=12,
        proj_width=proj_width,
        use_latent=True,
        latent_rms=1.0,
        latent_mode="band_limited",
        latent_max_k=15,
        channel_rms=compute_channel_rms(x_data),
        dtype=torch.float32,
        device=device,
    )
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    def _one_regime_b_step() -> None:
        optimizer.zero_grad(set_to_none=True)
        _pno_data_step_backward(
            model=model,
            x_data=x_data,
            u_data=u_data,
            pde="darcy",
            residual_mode="darcy_dealiased",
            data_grid=grid32,
            include_same_input_physics=False,
            arm="sample",
            sobolev_s=2.0,
            lambda_scaled=1e-2,
            n_draws=n_draws,
            chunk_draws=chunk_draws,
            chunk_pairs=None,
            generator=gen,
        )
        _pno_physics_step_backward(
            model=model,
            x_phys=x_phys,
            pde="darcy",
            residual_mode="darcy_dealiased",
            phys_grid=grid128,
            arm="sample",
            sobolev_s=2.0,
            lambda_scaled=1e-2,
            n_draws=n_draws,
            chunk_draws=chunk_draws,
            generator=gen,
            phys_forcing=f_128_pde,
        )
        optimizer.step()

    def _one_regime_a_step() -> None:
        optimizer.zero_grad(set_to_none=True)
        _pno_data_step_backward(
            model=model,
            x_data=x_data,
            u_data=u_data,
            pde="darcy",
            residual_mode="darcy_dealiased",
            data_grid=grid32,
            include_same_input_physics=True,
            arm="sample",
            sobolev_s=2.0,
            lambda_scaled=1e-2,
            n_draws=n_draws,
            chunk_draws=chunk_draws,
            chunk_pairs=None,
            generator=gen,
            data_phys_forcing=f_32_pde,
        )
        optimizer.step()

    # 1. Regime B 128^2 Darcy step timing (warmup + timed)
    _one_regime_b_step()
    _sync(device)
    _reset_peak_memory(device)

    step_times_s: list[float] = []
    for _ in range(n_timed_steps):
        _sync(device)
        t0 = time.perf_counter()
        _one_regime_b_step()
        _sync(device)
        step_times_s.append(time.perf_counter() - t0)

    peak_mem_mib = _peak_memory_mib(device)
    mean_step_s = float(statistics.fmean(step_times_s))
    median_step_s = float(statistics.median(step_times_s))

    # 2. Regime A 32^2 Darcy step timing (warmup + timed)
    _one_regime_a_step()
    _sync(device)
    regime_a_times_s: list[float] = []
    for _ in range(n_timed_steps):
        _sync(device)
        t0 = time.perf_counter()
        _one_regime_a_step()
        _sync(device)
        regime_a_times_s.append(time.perf_counter() - t0)

    regime_a_mean_step_s = float(statistics.fmean(regime_a_times_s))
    regime_a_median_step_s = float(statistics.median(regime_a_times_s))

    # 3. 64-draw validation pass timing (warmup + timed)
    evaluate_pno_validation(
        model,
        val_x,
        val_u,
        grid32,
        n_val_draws=n_val_draws,
        batch_size=batch_size,
        val_seed=seed + 305,
        chunk_draws=chunk_draws,
    )
    _sync(device)
    val_times_s: list[float] = []
    for _ in range(max(1, int(n_val_timed_passes))):
        _sync(device)
        t0 = time.perf_counter()
        evaluate_pno_validation(
            model,
            val_x,
            val_u,
            grid32,
            n_val_draws=n_val_draws,
            batch_size=batch_size,
            val_seed=seed + 305,
            chunk_draws=chunk_draws,
        )
        _sync(device)
        val_times_s.append(time.perf_counter() - t0)

    val_pass_mean_s = float(statistics.fmean(val_times_s))

    # Stage 2 GPU-hour budget projection (N_train=1000, 40 epochs, batch_size=16 -> 2520 steps/fit).
    # Actual Stage 2 matrix (1-seed dev sweep on seed 0 with 4 lambdas + 3-seed replication on seeds 1-3):
    # - Regime B Darcy (darcy_regime_b):
    #     PNO: 1 none + 3 arms (sample, finite_mean, unbiased_mean) x 2 precond = 25 sweep + 21 (3-seed) = 46 fits
    #     DE (5 members, ~0.35x PNO step cost): 1 none + 1 arm x 2 precond = 9 sweep + 9 (3-seed) = 18 ensembles
    # - Regime B Poisson (poisson_regime_b, ~0.45x Darcy Regime B step cost):
    #     PNO: 25 sweep + 21 (3-seed) = 46 fits; DE: 9 sweep + 9 (3-seed) = 18 ensembles
    # - Regime A (32^2, using measured Regime A Darcy step time):
    #     poisson_mismatch:  PNO 37+30=67 fits, DE 13+12=25 ensembles
    #     poisson_unlabeled: PNO 25+21=46 fits, DE  9+ 9=18 ensembles
    #     darcy_core:        PNO 25+21=46 fits, DE  9+ 9=18 ensembles
    #     darcy_unlabeled:   PNO 25+21=46 fits, DE  9+ 9=18 ensembles
    #     ablations (dropout, latent, downsample; 1-seed): 30 PNO fits
    #     Total Regime A: 235 PNO fits + 79 DE ensembles
    # - Validation overhead: measured 64-draw validation pass x 40 epochs x total PNO fits (327)
    epochs_per_fit = 40
    steps_per_full_fit = epochs_per_fit * math.ceil(1000 / max(batch_size, 1))
    de_pno_cost_ratio = 0.35
    darcy_rb_pno_fits = 46
    darcy_rb_de_fits = 18
    poisson_rb_pno_fits = 46
    poisson_rb_de_fits = 18
    regime_a_pno_fits = 235
    regime_a_de_fits = 79
    total_pno_fits = darcy_rb_pno_fits + poisson_rb_pno_fits + regime_a_pno_fits

    darcy_rb_equiv = darcy_rb_pno_fits + de_pno_cost_ratio * darcy_rb_de_fits
    poisson_rb_equiv = poisson_rb_pno_fits + de_pno_cost_ratio * poisson_rb_de_fits
    regime_a_equiv = regime_a_pno_fits + de_pno_cost_ratio * regime_a_de_fits

    est_darcy_rb_hours = (darcy_rb_equiv * steps_per_full_fit * mean_step_s) / 3600.0
    est_poisson_rb_hours = (poisson_rb_equiv * steps_per_full_fit * mean_step_s * 0.45) / 3600.0
    est_regime_a_hours = (regime_a_equiv * steps_per_full_fit * regime_a_mean_step_s) / 3600.0
    est_validation_hours = (total_pno_fits * epochs_per_fit * val_pass_mean_s) / 3600.0
    total_projected_hours = (
        est_darcy_rb_hours + est_poisson_rb_hours + est_regime_a_hours + est_validation_hours
    )

    recommend_chunk = bool(peak_mem_mib is not None and device.type == "cuda" and peak_mem_mib > 12_000.0)

    return {
        "data_grid": 32,
        "phys_grid": 128,
        "dealiased_pad_grid": 192,
        "width": width,
        "batch_size": batch_size,
        "phys_batch_size": phys_batch_size,
        "n_draws": n_draws,
        "chunk_draws": chunk_draws,
        "n_timed_steps": n_timed_steps,
        "step_seconds_mean": mean_step_s,
        "step_seconds_median": median_step_s,
        "step_ms_mean": mean_step_s * 1000.0,
        "regime_a_step_seconds_mean": regime_a_mean_step_s,
        "regime_a_step_seconds_median": regime_a_median_step_s,
        "regime_a_step_ms_mean": regime_a_mean_step_s * 1000.0,
        "val_n_samples": int(n_val),
        "val_n_draws": int(n_val_draws),
        "val_pass_seconds_mean": val_pass_mean_s,
        "val_pass_ms_mean": val_pass_mean_s * 1000.0,
        "peak_memory_mib": peak_mem_mib,
        "recommend_chunk_draws": recommend_chunk,
        "stage2_budget_projection": {
            "assumed_steps_per_fit": steps_per_full_fit,
            "epochs_per_fit": epochs_per_fit,
            "total_pno_fits": total_pno_fits,
            "de_pno_cost_ratio": de_pno_cost_ratio,
            "measured_regime_a_to_regime_b_ratio": (
                (regime_a_mean_step_s / mean_step_s) if mean_step_s > 0.0 else None
            ),
            "fit_counts": {
                "darcy_regime_b_pno": darcy_rb_pno_fits,
                "darcy_regime_b_de": darcy_rb_de_fits,
                "poisson_regime_b_pno": poisson_rb_pno_fits,
                "poisson_regime_b_de": poisson_rb_de_fits,
                "regime_a_pno": regime_a_pno_fits,
                "regime_a_de": regime_a_de_fits,
            },
            "darcy_regime_b_hours": est_darcy_rb_hours,
            "poisson_regime_b_hours": est_poisson_rb_hours,
            "regime_a_and_ablations_hours": est_regime_a_hours,
            "validation_hours": est_validation_hours,
            "total_projected_hours": total_projected_hours,
            "device": str(device),
            "note": (
                "Measured under --smoke config (width/draws/n_val reduced); re-run without --smoke on target GPU for production budget."
                if (width < 64 or n_draws < 16 or n_val_draws < 64)
                else "Projected from measured width=64, M=16 128^2 Regime B Darcy step, 32^2 Regime A Darcy step, and 64-draw validation pass timings across full seed-0 sweep + 3-seed replication matrix."
            ),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk-draws", type=int, default=None, help="Optional draw chunk size over M.")
    parser.add_argument("--smoke", action="store_true", help="Fast tiny CPU smoke check.")
    parser.add_argument("--output-root", type=Path, default=Path("runs/part2/pilot"))
    parser.add_argument("--epochs", type=int, default=None, help="Override Pilot 1 epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override data batch size.")
    parser.add_argument("--phys-batch-size", type=int, default=None, help="Override physics batch size.")
    parser.add_argument("--n-draws", type=int, default=None, help="Override shared training draw count M.")
    parser.add_argument("--n-val-draws", type=int, default=None, help="Override validation draw count M_val.")
    parser.add_argument("--n-timed-steps", type=int, default=None, help="Timed steps for Pilot 3.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)

    width = 16 if args.smoke else 64
    proj_width = 32 if args.smoke else 128
    epochs = args.epochs if args.epochs is not None else (2 if args.smoke else 40)
    batch_size = args.batch_size if args.batch_size is not None else (4 if args.smoke else 16)
    phys_batch_size = (
        args.phys_batch_size if args.phys_batch_size is not None else (2 if args.smoke else 8)
    )
    n_draws = args.n_draws if args.n_draws is not None else (4 if args.smoke else 16)
    n_val_draws = args.n_val_draws if args.n_val_draws is not None else (4 if args.smoke else 64)
    val_n_samples = 8 if args.smoke else 200
    n_val_timed_passes = 1 if args.smoke else 2
    n_unbiased_steps = 4 if args.smoke else 16
    n_timed_steps = args.n_timed_steps if args.n_timed_steps is not None else (2 if args.smoke else 5)

    attempt_dir = next_attempt_dir(args.output_root)
    print("=" * 88)
    print(f"PINO-Research-Extension v3 · Stage 1 Timed Pilot | {attempt_dir} | device={device}")
    print("=" * 88)

    dump_json(
        attempt_dir / "arguments.json",
        {
            "device": str(device),
            "seed": args.seed,
            "chunk_draws": args.chunk_draws,
            "smoke": args.smoke,
            "width": width,
            "proj_width": proj_width,
            "epochs": epochs,
            "batch_size": batch_size,
            "phys_batch_size": phys_batch_size,
            "n_draws": n_draws,
            "n_val_draws": n_val_draws,
            "val_n_samples": val_n_samples,
            "n_unbiased_steps": n_unbiased_steps,
            "n_timed_steps": n_timed_steps,
        },
    )

    print("\n[Pilot 1] Spread survival on fully observed Setting 1 Poisson...")
    p1, ds, _ = run_pilot_1_spread_survival(
        attempt_dir=attempt_dir,
        device=device,
        seed=args.seed,
        width=width,
        proj_width=proj_width,
        epochs=epochs,
        batch_size=batch_size,
        n_draws=n_draws,
        n_val_draws=n_val_draws,
        chunk_draws=args.chunk_draws,
        smoke=args.smoke,
    )
    print(
        f"  [selected ep={p1['best_epoch']}] Band 1 V: {p1['initial']['V_band1']:.4e} -> {p1['selected']['V_band1']:.4e} | "
        f"Band 2 V/E: {p1['selected_gate']['V_over_E_band2']} | passed={p1['spread_survived_selected']}"
    )
    print(
        f"  [last     ep={p1['epochs']}] Band 1 V: {p1['initial']['V_band1']:.4e} -> {p1['last']['V_band1']:.4e} | "
        f"Band 2 V/E: {p1['last_gate']['V_over_E_band2']} | passed={p1['spread_survived_last']}"
    )

    print("\n[Pilot 2] Unbiased mean physics estimator stability (unclamped)...")
    p2 = run_pilot_2_unbiased_mean_stability(
        ds=ds,
        device=device,
        seed=args.seed,
        width=width,
        proj_width=proj_width,
        batch_size=batch_size,
        n_draws=n_draws,
        chunk_draws=args.chunk_draws,
        n_steps=n_unbiased_steps,
    )
    print(
        f"  neg_batch_frac={p2['negative_batch_fraction']:.3f}, "
        f"grad_norm(med/max)={p2['grad_norm_median']:.3e}/{p2['grad_norm_max']:.3e}, "
        f"all_finite={p2['all_finite']}"
    )

    print("\n[Pilot 3] Timed 128^2 Regime B Darcy step, 32^2 Regime A step, and validation pass...")
    p3 = run_pilot_3_darcy_regime_b_timing(
        device=device,
        seed=args.seed,
        width=width,
        proj_width=proj_width,
        batch_size=batch_size,
        phys_batch_size=phys_batch_size,
        n_draws=n_draws,
        chunk_draws=args.chunk_draws,
        n_timed_steps=n_timed_steps,
        n_val=val_n_samples,
        n_val_draws=n_val_draws,
        n_val_timed_passes=n_val_timed_passes,
    )
    mem_str = f"{p3['peak_memory_mib']:.1f} MiB" if p3["peak_memory_mib"] is not None else "n/a"
    print(
        f"  Regime B step={p3['step_ms_mean']:.1f} ms | "
        f"Regime A step={p3['regime_a_step_ms_mean']:.1f} ms | "
        f"val pass ({p3['val_n_samples']}x{p3['val_n_draws']})={p3['val_pass_ms_mean']:.1f} ms | "
        f"peak_mem={mem_str} | "
        f"projected Stage 2={p3['stage2_budget_projection']['total_projected_hours']:.2f} h"
    )

    summary = {
        "device": str(device),
        "seed": args.seed,
        "smoke": args.smoke,
        "chunk_draws": args.chunk_draws,
        "pilot_1_spread_survival": p1,
        "pilot_2_unbiased_mean_stability": p2,
        "pilot_3_darcy_regime_b_timing": p3,
    }
    dump_json(attempt_dir / "pilot_summary.json", summary)
    print(f"\nSaved pilot summary to {attempt_dir / 'pilot_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
