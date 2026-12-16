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
    next_attempt_dir,
    resolve_device,
    resolve_part2_physics_weights,
    train_part2_pno,
)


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
) -> dict[str, float]:
    """Compute Band 1 & Band 2 predictive variance V_B, error E_B, and mean relative L^2 error."""
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=val_x.device).manual_seed(int(seed))

    if chunk_draws is not None and chunk_draws < n_draws:
        chunks = []
        rem = n_draws
        while rem > 0:
            c = min(chunk_draws, rem)
            chunks.append(model.sample(val_x, c, generator=gen))
            rem -= c
        U = torch.cat(chunks, dim=1)
    else:
        U = model.sample(val_x, n_draws, generator=gen)

    u_bar = U.mean(dim=1)
    rel_l2 = (spatial_l2_norm(u_bar - val_u) / spatial_l2_norm(val_u).clamp_min(1e-30)).mean()
    es_l2 = hilbert_energy_score_l2(U, val_u).mean()

    U_hat = rfft2_norm(U.to(torch.float64))
    u_true_hat = rfft2_norm(val_u.to(torch.float64))
    u_bar_hat = U_hat.mean(dim=1)
    diff_c = U_hat - u_bar_hat.unsqueeze(1)
    v_hat_k = (diff_c.real.pow(2) + diff_c.imag.pow(2)).sum(dim=1) / float(max(n_draws - 1, 1))
    err_hat_k = (u_bar_hat - u_true_hat).real.pow(2) + (u_bar_hat - u_true_hat).imag.pow(2)

    w = grid.hermitian_weights.to(device=val_x.device, dtype=torch.float64)
    masks = part2_band_masks(grid, K=K)

    out: dict[str, float] = {
        "rel_l2_mean_error": float(rel_l2.item()),
        "es_l2": float(es_l2.item()),
    }
    for bname in ("band1", "band2"):
        mask = masks[bname].to(device=val_x.device)
        v_b = float((w[mask] * v_hat_k[:, mask]).sum(dim=-1).mean().item())
        e_b = float((w[mask] * err_hat_k[:, mask]).sum(dim=-1).mean().item())
        out[f"V_{bname}"] = v_b
        out[f"E_{bname}"] = e_b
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
    chunk_draws: int | None,
    smoke: bool,
) -> tuple[dict[str, Any], dict[str, Any], Part2FNO]:
    """Pilot 1: Spread survival on fully observed Setting 1 Poisson (Part2FNO, K=12)."""
    ds_cfg = Part2PoissonConfig(
        n_train=16 if smoke else 200,
        n_unlabeled=0,
        n_val=8 if smoke else 64,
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
        model, val_x, val_u, grid32, n_draws=n_draws, seed=seed + 1001, chunk_draws=chunk_draws
    )

    cfg = Part2TrainConfig(
        lr=1e-3,
        weight_decay=1e-4,
        epochs=epochs,
        batch_size=batch_size,
        phys_batch_size=batch_size,
        n_train_draws=n_draws,
        n_val_draws=n_draws,
        chunk_draws=chunk_draws,
        seed=seed,
    )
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
        checkpoint_dir=attempt_dir / "pilot_poisson_none",
    )

    final_stats = measure_band_spread_and_error(
        model, val_x, val_u, grid32, n_draws=n_draws, seed=seed + 1001, chunk_draws=chunk_draws
    )

    summary = {
        "n_train": ds_cfg.n_train,
        "n_val": ds_cfg.n_val,
        "epochs": epochs,
        "n_draws": n_draws,
        "width": width,
        "initial": init_stats,
        "final": final_stats,
        "survival_ratio_band1": (
            final_stats["V_band1"] / init_stats["V_band1"] if init_stats["V_band1"] > 0.0 else None
        ),
        "survival_ratio_band2": (
            final_stats["V_band2"] / init_stats["V_band2"] if init_stats["V_band2"] > 0.0 else None
        ),
        "spread_survived": bool(final_stats["V_band1"] > 0.0 and final_stats["V_band2"] > 0.0),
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
) -> dict[str, Any]:
    """Pilot 3: Timed 128^2 Regime B Darcy step (32^2 data + 128^2 physics w/ 192^2 dealiasing)."""
    gen = torch.Generator(device=device).manual_seed(seed + 300)

    # Construct synthetic 32^2 labeled data batch and 128^2 Darcy physics batch
    g_data = sample_log_permeability_coeffs((batch_size,), max_k=8, dtype=torch.float32, device=device, generator=gen)
    a_32 = torch.exp(eval_coeffs_on_grid(g_data, 32))
    f_32 = make_fixed_darcy_forcing(32, max_k=31, dtype=torch.float32, device=device)
    x_data = torch.stack((a_32, f_32.unsqueeze(0).expand(batch_size, 32, 32)), dim=1)
    u_data = torch.randn((batch_size, 32, 32), generator=gen, dtype=torch.float32, device=device)
    u_data = u_data - u_data.mean(dim=(-2, -1), keepdim=True)

    g_phys = sample_log_permeability_coeffs(
        (phys_batch_size,), max_k=8, dtype=torch.float32, device=device, generator=gen
    )
    a_128 = torch.exp(eval_coeffs_on_grid(g_phys, 128))
    f_128 = make_fixed_darcy_forcing(128, max_k=31, dtype=torch.float32, device=device)
    x_phys = torch.stack((a_128, f_128.unsqueeze(0).expand(phys_batch_size, 128, 128)), dim=1)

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

    def _one_step() -> None:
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
        )
        optimizer.step()

    # Warmup step
    _one_step()
    _sync(device)
    _reset_peak_memory(device)

    step_times_s: list[float] = []
    for _ in range(n_timed_steps):
        _sync(device)
        t0 = time.perf_counter()
        _one_step()
        _sync(device)
        step_times_s.append(time.perf_counter() - t0)

    peak_mem_mib = _peak_memory_mib(device)
    mean_step_s = float(statistics.fmean(step_times_s))
    median_step_s = float(statistics.median(step_times_s))

    # Stage 2 GPU-hour budget projection (N_train=1000, 40 epochs, batch_size=16 -> 2520 steps/fit)
    # Approximate Stage 2 matrix from §4.2:
    # - Regime B Darcy: 1-seed sweep (4 lambdas x 2 precond x 2 arms = 16 fits) + 3-seed (3 x 4 = 12 fits) = ~28 fits
    # - Regime B Poisson: ~20 fits (faster, ~0.45x Darcy cost since no 192^2 flux product)
    # - Regime A (32^2) Poisson + Darcy + Deep Ensemble + ablations: ~180 fits (~0.08x Regime B Darcy cost)
    steps_per_full_fit = 40 * math.ceil(1000 / max(batch_size, 1))
    est_darcy_rb_hours = (28 * steps_per_full_fit * mean_step_s) / 3600.0
    est_poisson_rb_hours = (20 * steps_per_full_fit * mean_step_s * 0.45) / 3600.0
    est_regime_a_hours = (180 * steps_per_full_fit * mean_step_s * 0.08) / 3600.0
    total_projected_hours = est_darcy_rb_hours + est_poisson_rb_hours + est_regime_a_hours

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
        "peak_memory_mib": peak_mem_mib,
        "recommend_chunk_draws": recommend_chunk,
        "stage2_budget_projection": {
            "assumed_steps_per_fit": steps_per_full_fit,
            "darcy_regime_b_hours": est_darcy_rb_hours,
            "poisson_regime_b_hours": est_poisson_rb_hours,
            "regime_a_and_ablations_hours": est_regime_a_hours,
            "total_projected_hours": total_projected_hours,
            "device": str(device),
            "note": (
                "Measured under --smoke config (width/draws reduced); re-run without --smoke on target GPU for production budget."
                if (width < 64 or n_draws < 16)
                else "Projected from full width=64, M=16 128^2 Regime B Darcy step timings."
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
    parser.add_argument("--n-draws", type=int, default=None, help="Override shared draw count M.")
    parser.add_argument("--n-timed-steps", type=int, default=None, help="Timed steps for Pilot 3.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)

    width = 16 if args.smoke else 64
    proj_width = 32 if args.smoke else 128
    epochs = args.epochs if args.epochs is not None else (2 if args.smoke else 10)
    batch_size = args.batch_size if args.batch_size is not None else (4 if args.smoke else 16)
    phys_batch_size = (
        args.phys_batch_size if args.phys_batch_size is not None else (2 if args.smoke else 8)
    )
    n_draws = args.n_draws if args.n_draws is not None else (4 if args.smoke else 16)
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
        chunk_draws=args.chunk_draws,
        smoke=args.smoke,
    )
    print(
        f"  Band 1 V: {p1['initial']['V_band1']:.4e} -> {p1['final']['V_band1']:.4e} | "
        f"Band 2 V: {p1['initial']['V_band2']:.4e} -> {p1['final']['V_band2']:.4e} | "
        f"rel L2 err: {p1['initial']['rel_l2_mean_error']:.4f} -> {p1['final']['rel_l2_mean_error']:.4f}"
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

    print("\n[Pilot 3] Timed 128^2 Regime B Darcy step (192^2 3/2-rule dealiased flux)...")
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
    )
    mem_str = f"{p3['peak_memory_mib']:.1f} MiB" if p3["peak_memory_mib"] is not None else "n/a"
    print(
        f"  step_ms={p3['step_ms_mean']:.1f} ms (median {p3['step_seconds_median']*1000:.1f} ms), "
        f"peak_mem={mem_str}, "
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
