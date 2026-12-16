r"""Part II dataset builders, multi-resolution splits, and Stage 0 band measurability gate.

Implements Sections 2.1-2.4 of PINO-Research-Extension v3:
- Realization-first splitting across train, unlabeled, val, cal, test, and test_fine so
  all grid copies of a realization stay together and streams never overlap across splits or seeds.
- Setting 1 Periodic Poisson (`build_part2_poisson_splits`):
    * Band-limited forcing on 0 < ||k||_inf <= 15 (train, unlabeled, val, cal, test) and
      fine-input forcing on 0 < ||k||_inf <= 31 (test_fine, Regime B unlabeled_fine),
      with shared modal power constant S_f(k) = c_0 |k|^p (default p = 1.0).
    * Exact spectral solves at N_ref = 256 in float64, anti-aliased projection (or point-subsample ablation).
    * Shared training-set RMS sigma_u (from 32^2 training targets) scaling f and u consistently.
- Setting 1 Periodic Darcy (`build_part2_darcy_splits`):
    * Compact canonical Matérn log-permeability g coefficients (||k||_inf <= 8 standard, <= 31 test_fine).
    * Same realization of g exponentiated as a = exp(g) on every grid; fixed deterministic multi-frequency f.
    * Batched float64 PCG reference solves at N_ref = 256; NO PDE solves on unlabeled splits.
    * Shared sigma_u on 32^2 training targets scaling u and f by 1/sigma_u (leaving a dimensionless).
    * Empirical xi_ref, mean training permeability a_bar, and Darcy constant-coefficient reference
      l_ref_sq = (a_bar * xi_ref^2)^2.
- Stage 0 band measurability gate (`check_band_measurability`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import torch

from uq_pino.darcy import (
    DEFAULT_FORCING_SEED,
    _compact_coeff_axes,
    eval_coeffs_on_grid,
    make_fixed_darcy_cond_forcing,
    make_fixed_darcy_forcing,
    permeability_diagnostics,
    point_subsample,
    sample_log_permeability_coeffs,
    solve_periodic_darcy,
    spectral_project_rfft2,
)
from uq_pino.fourier import FourierGrid, irfft2_norm, rfft2_norm

PART2_N_TRAIN = 1000
PART2_N_UNLABELED = 5000
PART2_N_VAL = 200
PART2_N_CAL = 300
PART2_N_TEST = 400
PART2_GRIDS: tuple[int, ...] = (32, 64, 128, 256)
PART2_N_REF = 256
PART2_FORMAT_VERSION = 1

DownsampleMode = Literal["spectral", "point_subsample"]

_SPLIT_SEED_OFFSETS: dict[str, int] = {
    "train": 1,
    "unlabeled": 2,
    "unlabeled_fine": 3,
    "val": 4,
    "cal": 5,
    "test": 6,
    "test_fine": 7,
}


def _split_seed(seed: int, split_name: str) -> int:
    return int(seed) * 100_000 + _SPLIT_SEED_OFFSETS[split_name]


@dataclass(frozen=True)
class Part2PoissonConfig:
    """Configuration for Part II Setting 1 Periodic Poisson multi-resolution splits."""

    n_train: int = PART2_N_TRAIN
    n_unlabeled: int = PART2_N_UNLABELED
    n_val: int = PART2_N_VAL
    n_cal: int = PART2_N_CAL
    n_test: int = PART2_N_TEST
    n_test_fine: int | None = None
    n_ref: int = PART2_N_REF
    grids: tuple[int, ...] = PART2_GRIDS
    train_grid: int = 32
    phys_grid_regime_b: int = 128
    max_k_bandlimited: int = 15
    max_k_fine: int = 31
    forcing_spectrum_power: float = 1.0
    downsample_mode: DownsampleMode = "spectral"
    dtype: torch.dtype = torch.float64
    storage_dtype: torch.dtype | None = None
    band_K: int = 12


@dataclass(frozen=True)
class Part2DarcyConfig:
    """Configuration for Part II Setting 1 Periodic Darcy multi-resolution splits."""

    n_train: int = PART2_N_TRAIN
    n_unlabeled: int = PART2_N_UNLABELED
    n_val: int = PART2_N_VAL
    n_cal: int = PART2_N_CAL
    n_test: int = PART2_N_TEST
    n_test_fine: int | None = None
    n_ref: int = PART2_N_REF
    grids: tuple[int, ...] = PART2_GRIDS
    train_grid: int = 32
    phys_grid_regime_b: int = 128
    max_k_g: int = 8
    max_k_g_fine: int = 31
    tau: float = 4.0 * math.pi
    alpha: float = 1.75
    sigma_g: float = 0.5
    max_k_f: int = 31
    max_k_f_cond: int = 15
    forcing_seed: int = DEFAULT_FORCING_SEED
    forcing_rms: float = 1.0
    solver_tol: float = 1e-10
    solver_max_iter: int = 1000
    solver_batch_size: int = 16
    downsample_mode: DownsampleMode = "spectral"
    dtype: torch.dtype = torch.float64
    storage_dtype: torch.dtype | None = None
    band_K: int = 12


def part2_band_masks(
    grid: FourierGrid,
    K: int = 12,
    exclude_boundaries: tuple[int, ...] = (16, 32, 64, 128, 256, 512),
) -> dict[str, torch.Tensor]:
    """Return Part II Section 2.4 spectral band masks (Band 1, Band 2, Band 3) on rfft2 layout."""
    if not (1 <= K < 15):
        raise ValueError(f"Expected 1 <= K < 15 so Band 2 is nonempty, got K={K}.")
    k_inf = grid.k_inf
    nyq_excl = k_inf == (grid.n // 2)
    for bnd in exclude_boundaries:
        nyq_excl = nyq_excl | (k_inf == bnd)
    return {
        "band1": (k_inf > 0) & (k_inf <= K),
        "band2": (k_inf > K) & (k_inf <= 15),
        "band3": (k_inf > 16) & (~nyq_excl),
    }


def empirical_xi_ref(u: torch.Tensor, grid: FourierGrid | None = None) -> float:
    """Compute spectral-energy-weighted RMS frequency xi_ref = sqrt(E[||grad u||^2] / E[||u||^2])."""
    n = int(u.shape[-1])
    if grid is None:
        grid = FourierGrid.create(n=n, dtype=torch.float64, device=u.device)
    u_hat = rfft2_norm(u.to(dtype=torch.float64))
    power = u_hat.real.pow(2) + u_hat.imag.pow(2)
    w = grid.hermitian_weights.to(device=u.device, dtype=torch.float64)
    xi_sq = grid.xi_sq.to(device=u.device, dtype=torch.float64)
    grad_energy = float((w * xi_sq * power).sum(dim=(-2, -1)).mean().item())
    l2_energy = float((w * power).sum(dim=(-2, -1)).mean().item())
    if l2_energy <= 0.0:
        raise ValueError("Cannot compute xi_ref for zero-energy field.")
    return math.sqrt(grad_energy / l2_energy)


def check_band_measurability(
    u_true: torch.Tensor,
    solver_floor_by_band: dict[str, float] | float | None = None,
    K: int = 12,
    grid: FourierGrid | None = None,
    floor_ratio_threshold: float = 1e4,
    l2_fraction_threshold: float = 0.005,
    h1_fraction_threshold: float = 0.05,
) -> dict[str, Any]:
    """Evaluate Stage 0 Band Measurability Gate (Section 2.2) across Bands 1, 2, and 3.

    A band passes iff it has resolved modes and:
      1. truth_l2 >= 1e4 * solver_floor_l2
      2. (l2_fraction >= 0.005) or (h1_fraction >= 0.05)

    Args:
        u_true: Ground-truth solution tensor of shape (..., N, N).
        solver_floor_by_band: Dict mapping 'band1'/'band2'/'band3' to solver L2 squared error
            floor, a single scalar floor, or None (defaults to 1e-28 for exact spectral solves).
        K: FNO Fourier cutoff defining Band 1 (0 < ||k||_inf <= K) vs Band 2 (K < ||k||_inf <= 15).
        grid: Optional FourierGrid matching N.

    Returns:
        Structured report with total energies, per-band metrics and pass/fail flags, and summary.
    """
    n = int(u_true.shape[-1])
    if u_true.ndim < 2 or int(u_true.shape[-2]) != n:
        raise ValueError(f"Expected u_true of shape (..., N, N), got {tuple(u_true.shape)}.")
    if grid is None:
        grid = FourierGrid.create(n=n, dtype=torch.float64, device=u_true.device)
    elif grid.n != n:
        raise ValueError(f"FourierGrid n={grid.n} does not match u_true n={n}.")

    u_hat = rfft2_norm(u_true.to(dtype=torch.float64))
    power = u_hat.real.pow(2) + u_hat.imag.pow(2)
    if power.ndim > 2:
        lead_dims = tuple(range(power.ndim - 2))
        mean_power = power.mean(dim=lead_dims)
    else:
        mean_power = power

    w = grid.hermitian_weights.to(device=u_true.device, dtype=torch.float64)
    xi_sq = grid.xi_sq.to(device=u_true.device, dtype=torch.float64)
    h1_weight = 1.0 + xi_sq

    total_l2 = float((w * mean_power).sum().item())
    total_h1 = float((w * h1_weight * mean_power).sum().item())

    masks = part2_band_masks(grid, K=K)
    bands_report: dict[str, dict[str, Any]] = {}
    passing_bands: list[str] = []

    for name in ("band1", "band2", "band3"):
        mask = masks[name]
        num_modes = int(w[mask].sum().item())
        available = num_modes > 0
        truth_l2 = float((w[mask] * mean_power[mask]).sum().item()) if available else 0.0
        truth_h1 = (
            float((w[mask] * h1_weight[mask] * mean_power[mask]).sum().item())
            if available
            else 0.0
        )
        l2_fraction = truth_l2 / total_l2 if (available and total_l2 > 0.0) else 0.0
        h1_fraction = truth_h1 / total_h1 if (available and total_h1 > 0.0) else 0.0

        if solver_floor_by_band is None:
            floor_l2 = 1e-28
        elif isinstance(solver_floor_by_band, (int, float)):
            floor_l2 = float(solver_floor_by_band)
        else:
            floor_l2 = float(solver_floor_by_band.get(name, 1e-28))

        if floor_l2 > 0.0:
            floor_ratio = truth_l2 / floor_l2
        else:
            floor_ratio = float("inf") if truth_l2 > 0.0 else 0.0

        passes_floor = available and (truth_l2 > 0.0) and (truth_l2 >= floor_ratio_threshold * floor_l2)
        passes_energy = available and (
            (l2_fraction >= l2_fraction_threshold) or (h1_fraction >= h1_fraction_threshold)
        )
        passes = passes_floor and passes_energy
        if passes:
            passing_bands.append(name)

        bands_report[name] = {
            "available": available,
            "num_modes": num_modes,
            "truth_l2": truth_l2,
            "truth_h1": truth_h1,
            "l2_fraction": l2_fraction,
            "h1_fraction": h1_fraction,
            "solver_floor_l2": floor_l2,
            "floor_ratio": floor_ratio,
            "passes_floor": passes_floor,
            "passes_energy": passes_energy,
            "passes": passes,
        }

    available_bands = [b for b, r in bands_report.items() if r["available"]]
    return {
        "n": n,
        "K": K,
        "total_l2": total_l2,
        "total_h1": total_h1,
        "bands": bands_report,
        "passing_bands": passing_bands,
        "all_available_pass": all(bands_report[b]["passes"] for b in available_bands),
    }


def _project_field(field: torch.Tensor, target_n: int, mode: DownsampleMode) -> torch.Tensor:
    n = int(field.shape[-1])
    if target_n == n:
        return field.clone()
    if mode == "spectral":
        return spectral_project_rfft2(field, target_n)
    if mode == "point_subsample":
        if target_n > n:
            raise ValueError(
                f"point_subsample requires target_n <= n_ref, got target_n={target_n}, n={n}."
            )
        return point_subsample(field, target_n, remove_mean=True)
    raise ValueError(f"Unsupported downsample_mode: {mode!r}.")


def _poisson_modal_scale(max_k_ref: int, power: float, device: torch.device) -> float:
    """Compute normalization constant c_0 so sum_{0 < ||k||_inf <= max_k_ref} w_k c_0 |k|^power = 1."""
    KX, KY, _, w, nonzero = _compact_coeff_axes(max_k_ref, dtype=torch.float64, device=device)
    k_mag = torch.sqrt(KX.to(torch.float64).pow(2) + KY.to(torch.float64).pow(2))
    raw = torch.zeros_like(k_mag)
    raw[nonzero] = k_mag[nonzero].pow(power)
    total = float((w * raw).sum().item())
    return 1.0 / total


def _poisson_analytical_xi_ref(max_k: int, power: float) -> float:
    """Analytical spectral-energy-weighted RMS frequency xi_ref for Poisson with S_f(k) propto |k|^power."""
    cpu = torch.device("cpu")
    KX, KY, xi_sq, w, nonzero = _compact_coeff_axes(max_k, dtype=torch.float64, device=cpu)
    k_mag = torch.sqrt(KX.to(torch.float64).pow(2) + KY.to(torch.float64).pow(2))
    v_k = torch.zeros_like(xi_sq)
    v_k[nonzero] = k_mag[nonzero].pow(power) / xi_sq[nonzero].pow(2)
    e_total = float((w * v_k).sum().item())
    xi_sq_energy = float((w * xi_sq * v_k).sum().item())
    return math.sqrt(xi_sq_energy / e_total)


def _sample_poisson_forcing_coeffs(
    batch_shape: tuple[int, ...],
    max_k: int,
    power: float,
    modal_scale: float,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor:
    """Sample compact canonical Fourier coefficients of mean-zero Poisson forcing with S_f(k) = c_0 |k|^p."""
    KX, KY, _, _, nonzero = _compact_coeff_axes(max_k, dtype=torch.float64, device=device)
    k_mag = torch.sqrt(KX.to(torch.float64).pow(2) + KY.to(torch.float64).pow(2))
    pos_mask = nonzero & ((KY > 0) | ((KY == 0) & (KX > 0)))
    ix, iy = torch.nonzero(pos_mask, as_tuple=True)

    s_k = modal_scale * k_mag[ix, iy].pow(power)
    std = torch.sqrt(s_k / 2.0)

    shape = (*batch_shape, int(ix.numel()))
    re = torch.randn(shape, generator=generator, dtype=torch.float64, device=device) * std
    im = torch.randn(shape, generator=generator, dtype=torch.float64, device=device) * std

    coeffs = torch.zeros((*batch_shape, 2 * max_k + 1, max_k + 1), dtype=torch.complex128, device=device)
    coeffs[..., ix, iy] = torch.complex(re, im)
    pos_kx_idx = torch.arange(1, max_k + 1, device=device)
    neg_kx_idx = (2 * max_k + 1) - pos_kx_idx
    coeffs[..., neg_kx_idx, 0] = torch.conj(coeffs[..., pos_kx_idx, 0])
    return coeffs


def _solve_poisson_exact(f: torch.Tensor, grid: FourierGrid) -> torch.Tensor:
    """Exact mean-zero spectral Poisson solve (-Delta) u = f on grid."""
    f_hat = rfft2_norm(f)
    inv_xi_sq = grid.inv_xi_sq.to(device=f.device, dtype=f.dtype)
    u_hat = inv_xi_sq * f_hat
    return irfft2_norm(u_hat, grid.n)


def _cast_real(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return t.to(dtype=dtype) if t.dtype != dtype else t


def _cast_complex(t: torch.Tensor, real_dtype: torch.dtype) -> torch.Tensor:
    cdtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
    return t.to(dtype=cdtype) if t.dtype != cdtype else t


def _summarize_perm_diagnostics(diag: dict[str, torch.Tensor]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key, tensor in diag.items():
        summary[f"{key}_mean"] = float(tensor.mean().item())
        summary[f"{key}_median"] = float(tensor.median().item())
        summary[f"{key}_min"] = float(tensor.min().item())
        summary[f"{key}_max"] = float(tensor.max().item())
    summary["per_sample"] = {k: v.cpu() for k, v in diag.items()}
    return summary


def build_part2_poisson_splits(
    config: Part2PoissonConfig | None = None,
    *,
    seed: int = 0,
    device: torch.device | str = "cpu",
    **overrides: Any,
) -> dict[str, Any]:
    """Build Part II Setting 1 Periodic Poisson multi-resolution splits.

    Realization-first splitting keeps all grid copies of each realization together across
    `grids`. Computes shared training-set RMS `sigma_u` on `train_grid` (32^2) training targets
    and scales all `f` and `u` fields by `1 / sigma_u`. Unlabeled splits (`unlabeled` at 32^2
    and `unlabeled_fine` at 128^2 for Regime B) do not perform PDE solves.
    """
    cfg = Part2PoissonConfig() if config is None else config
    if overrides:
        cfg = replace(cfg, **overrides)

    if min(cfg.n_train, cfg.n_val, cfg.n_cal, cfg.n_test) < 1:
        raise ValueError("Labeled split sizes must be positive.")
    if cfg.n_unlabeled < 0:
        raise ValueError(f"n_unlabeled must be non-negative, got {cfg.n_unlabeled}.")
    if cfg.n_ref < 2 * (cfg.max_k_fine + 1):
        raise ValueError(
            f"n_ref={cfg.n_ref} must strictly resolve max_k_fine={cfg.max_k_fine}."
        )

    dev = torch.empty(0, device=device).device
    out_dtype = cfg.dtype if cfg.storage_dtype is None else cfg.storage_dtype
    n_test_fine = cfg.n_test if cfg.n_test_fine is None else cfg.n_test_fine

    grid_ref = FourierGrid.create(n=cfg.n_ref, dtype=torch.float64, device=dev)
    grid_train = FourierGrid.create(n=cfg.train_grid, dtype=torch.float64, device=dev)
    modal_scale = _poisson_modal_scale(cfg.max_k_bandlimited, cfg.forcing_spectrum_power, device=dev)
    xi_ref_analytical = _poisson_analytical_xi_ref(cfg.max_k_bandlimited, cfg.forcing_spectrum_power)

    # 1. Training split (realization-first) -> determines shared sigma_u and empirical xi_ref
    train_gen = torch.Generator(device=dev).manual_seed(_split_seed(seed, "train"))
    train_coeffs = _sample_poisson_forcing_coeffs(
        (cfg.n_train,), cfg.max_k_bandlimited, cfg.forcing_spectrum_power, modal_scale, dev, train_gen
    )
    f_train_ref = eval_coeffs_on_grid(train_coeffs, cfg.n_ref)
    u_train_ref = _solve_poisson_exact(f_train_ref, grid_ref)
    f_train_32_raw = _project_field(f_train_ref, cfg.train_grid, cfg.downsample_mode)
    u_train_32_raw = _project_field(u_train_ref, cfg.train_grid, cfg.downsample_mode)

    sigma_u = float(u_train_32_raw.pow(2).mean().sqrt().item())
    inv_sigma = 1.0 / sigma_u
    xi_ref_emp = empirical_xi_ref(u_train_32_raw, grid=grid_train)
    l_ref_sq = xi_ref_emp ** 4

    train_split: dict[Any, Any] = {
        cfg.train_grid: {
            "f": _cast_real(f_train_32_raw * inv_sigma, out_dtype),
            "u": _cast_real(u_train_32_raw * inv_sigma, out_dtype),
        },
        "f_coeffs": _cast_complex(train_coeffs * inv_sigma, out_dtype),
    }

    # 2. Unlabeled splits (Regime A band-limited & Regime B fine-forcing) - NO solves!
    unlabeled_split: dict[Any, Any] = {}
    unlabeled_fine_split: dict[Any, Any] = {}
    if cfg.n_unlabeled > 0:
        u_gen = torch.Generator(device=dev).manual_seed(_split_seed(seed, "unlabeled"))
        unlab_coeffs = _sample_poisson_forcing_coeffs(
            (cfg.n_unlabeled,), cfg.max_k_bandlimited, cfg.forcing_spectrum_power, modal_scale, dev, u_gen
        )
        f_unlab_32 = eval_coeffs_on_grid(unlab_coeffs, cfg.train_grid) * inv_sigma
        unlabeled_split = {
            cfg.train_grid: {"f": _cast_real(f_unlab_32, out_dtype)},
            "f_coeffs": _cast_complex(unlab_coeffs * inv_sigma, out_dtype),
        }

        uf_gen = torch.Generator(device=dev).manual_seed(_split_seed(seed, "unlabeled_fine"))
        unlab_fine_coeffs = _sample_poisson_forcing_coeffs(
            (cfg.n_unlabeled,), cfg.max_k_fine, cfg.forcing_spectrum_power, modal_scale, dev, uf_gen
        )
        f_unlab_fine_phys = eval_coeffs_on_grid(unlab_fine_coeffs, cfg.phys_grid_regime_b) * inv_sigma
        unlabeled_fine_split = {
            cfg.phys_grid_regime_b: {"f": _cast_real(f_unlab_fine_phys, out_dtype)},
            "f_coeffs": _cast_complex(unlab_fine_coeffs * inv_sigma, out_dtype),
        }

    # 3. Evaluation splits (val, cal, test band-limited; test_fine fine-input) across all grids
    def _build_eval_split(split_name: str, count: int, max_k: int) -> tuple[dict[Any, Any], torch.Tensor]:
        gen = torch.Generator(device=dev).manual_seed(_split_seed(seed, split_name))
        coeffs = _sample_poisson_forcing_coeffs(
            (count,), max_k, cfg.forcing_spectrum_power, modal_scale, dev, gen
        )
        f_ref = eval_coeffs_on_grid(coeffs, cfg.n_ref)
        u_ref = _solve_poisson_exact(f_ref, grid_ref)
        entry: dict[Any, Any] = {
            "f_coeffs": _cast_complex(coeffs * inv_sigma, out_dtype),
        }
        for n in cfg.grids:
            f_n = _project_field(f_ref, n, cfg.downsample_mode) * inv_sigma
            u_n = _project_field(u_ref, n, cfg.downsample_mode) * inv_sigma
            entry[n] = {
                "f": _cast_real(f_n, out_dtype),
                "u": _cast_real(u_n, out_dtype),
            }
        return entry, u_ref * inv_sigma

    val_split, u_val_ref_scaled = _build_eval_split("val", cfg.n_val, cfg.max_k_bandlimited)
    cal_split, _ = _build_eval_split("cal", cfg.n_cal, cfg.max_k_bandlimited)
    test_split, _ = _build_eval_split("test", cfg.n_test, cfg.max_k_bandlimited)
    test_fine_split, u_test_fine_ref_scaled = _build_eval_split(
        "test_fine", n_test_fine, cfg.max_k_fine
    )

    measurability = {
        "bandlimited_val": check_band_measurability(
            u_val_ref_scaled, solver_floor_by_band=1e-28, K=cfg.band_K, grid=grid_ref
        ),
        "fine_test": check_band_measurability(
            u_test_fine_ref_scaled, solver_floor_by_band=1e-28, K=cfg.band_K, grid=grid_ref
        ),
    }

    cfg_dict = asdict(cfg)
    cfg_dict["dtype"] = str(cfg.dtype)
    cfg_dict["storage_dtype"] = None if cfg.storage_dtype is None else str(cfg.storage_dtype)

    return {
        "format": PART2_FORMAT_VERSION,
        "pde": "poisson",
        "seed": int(seed),
        "config": cfg_dict,
        "grids": tuple(cfg.grids),
        "n_ref": cfg.n_ref,
        "train_grid": cfg.train_grid,
        "phys_grid_regime_b": cfg.phys_grid_regime_b,
        "sigma_u": sigma_u,
        "xi_ref": xi_ref_emp,
        "xi_ref_analytical": xi_ref_analytical,
        "l_ref_sq": l_ref_sq,
        "modal_scale": modal_scale,
        "seeds": {name: _split_seed(seed, name) for name in _SPLIT_SEED_OFFSETS},
        "train": train_split,
        "unlabeled": unlabeled_split,
        "unlabeled_fine": unlabeled_fine_split,
        "val": val_split,
        "cal": cal_split,
        "test": test_split,
        "test_fine": test_fine_split,
        "measurability": measurability,
    }


def _solve_darcy_chunked(
    a: torch.Tensor,
    f: torch.Tensor,
    tol: float,
    max_iter: int,
    batch_size: int,
    grid: FourierGrid,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Solve periodic Darcy in chunks to bound peak memory while aggregating solver diagnostics."""
    n_total = int(a.shape[0])
    chunks: list[torch.Tensor] = []
    rel_max = 0.0
    rel_medians: list[float] = []
    abs_max = 0.0
    max_iters = 0
    weighted_iter_sum = 0.0
    all_converged = True

    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        u_chunk, info = solve_periodic_darcy(
            a[start:end], f, tol=tol, max_iter=max_iter, grid=grid
        )
        chunks.append(u_chunk)
        rel_max = max(rel_max, float(info["rel_residual_max"]))
        rel_medians.append(float(info["rel_residual_median"]))
        abs_max = max(abs_max, float(info["abs_residual_max"]))
        max_iters = max(max_iters, int(info["iterations"]))
        weighted_iter_sum += float(info["iterations_mean"]) * (end - start)
        all_converged = all_converged and bool(info["converged"])

    u_all = torch.cat(chunks, dim=0)
    agg_info = {
        "rel_residual_max": rel_max,
        "rel_residual_median_of_chunks": float(
            torch.tensor(rel_medians, dtype=torch.float64).median().item()
        ),
        "abs_residual_max": abs_max,
        "iterations_max": max_iters,
        "iterations_mean": weighted_iter_sum / n_total,
        "converged": all_converged,
    }
    return u_all, agg_info


def build_part2_darcy_splits(
    config: Part2DarcyConfig | None = None,
    *,
    seed: int = 0,
    device: torch.device | str = "cpu",
    **overrides: Any,
) -> dict[str, Any]:
    """Build Part II Setting 1 Periodic Darcy multi-resolution splits.

    Generates compact canonical Matérn log-permeability `g` coefficients per split (realization-first),
    evaluates `a = exp(g)` at `n_ref = 256` and at each target grid from the exact same `g`, solves
    periodic Darcy in float64 at `n_ref`, and projects `u` to each target grid.
    Scales `u` and fixed forcing `f` by `1 / sigma_u` (training 32^2 target RMS), leaving `a`
    dimensionless (unscaled). Unlabeled splits store `g_coeffs` and `a` without solving the PDE.
    """
    cfg = Part2DarcyConfig() if config is None else config
    if overrides:
        cfg = replace(cfg, **overrides)

    if min(cfg.n_train, cfg.n_val, cfg.n_cal, cfg.n_test) < 1:
        raise ValueError("Labeled split sizes must be positive.")
    if cfg.n_unlabeled < 0:
        raise ValueError(f"n_unlabeled must be non-negative, got {cfg.n_unlabeled}.")
    max_needed_k = max(cfg.max_k_g, cfg.max_k_g_fine, cfg.max_k_f)
    if cfg.n_ref < 2 * (max_needed_k + 1):
        raise ValueError(f"n_ref={cfg.n_ref} must strictly resolve max_k={max_needed_k}.")

    dev = torch.empty(0, device=device).device
    out_dtype = cfg.dtype if cfg.storage_dtype is None else cfg.storage_dtype
    n_test_fine = cfg.n_test if cfg.n_test_fine is None else cfg.n_test_fine

    grid_ref = FourierGrid.create(n=cfg.n_ref, dtype=torch.float64, device=dev)
    grid_train = FourierGrid.create(n=cfg.train_grid, dtype=torch.float64, device=dev)

    # Fixed deterministic multi-frequency PDE forcing f (max_k_f=31) for solves & residuals,
    # plus grid-invariant band-limited conditioning forcing f_15 (max_k_f_cond=15) for network inputs
    all_needed_grids = sorted(set(cfg.grids) | {cfg.train_grid, cfg.phys_grid_regime_b, cfg.n_ref})
    forcing_raw: dict[int, torch.Tensor] = {
        n: make_fixed_darcy_forcing(
            n,
            max_k=cfg.max_k_f,
            seed=cfg.forcing_seed,
            target_rms=cfg.forcing_rms,
            dtype=torch.float64,
            device=dev,
        )
        for n in all_needed_grids
    }
    cond_forcing_raw: dict[int, torch.Tensor] = {
        n: make_fixed_darcy_cond_forcing(
            n,
            max_k_pde=cfg.max_k_f,
            max_k_cond=cfg.max_k_f_cond,
            seed=cfg.forcing_seed,
            target_rms=cfg.forcing_rms,
            dtype=torch.float64,
            device=dev,
        )
        for n in all_needed_grids
    }

    # 1. Training split -> determines sigma_u, empirical xi_ref, a_bar, l_ref_sq
    train_gen = torch.Generator(device=dev).manual_seed(_split_seed(seed, "train"))
    g_train_coeffs = sample_log_permeability_coeffs(
        (cfg.n_train,),
        max_k=cfg.max_k_g,
        tau=cfg.tau,
        alpha=cfg.alpha,
        sigma_g=cfg.sigma_g,
        dtype=torch.float64,
        device=dev,
        generator=train_gen,
    )
    a_train_ref = torch.exp(eval_coeffs_on_grid(g_train_coeffs, cfg.n_ref))
    u_train_ref, train_solver_info = _solve_darcy_chunked(
        a_train_ref,
        forcing_raw[cfg.n_ref],
        tol=cfg.solver_tol,
        max_iter=cfg.solver_max_iter,
        batch_size=cfg.solver_batch_size,
        grid=grid_ref,
    )
    u_train_32_raw = _project_field(u_train_ref, cfg.train_grid, cfg.downsample_mode)
    a_train_32 = torch.exp(eval_coeffs_on_grid(g_train_coeffs, cfg.train_grid))

    sigma_u = float(u_train_32_raw.pow(2).mean().sqrt().item())
    inv_sigma = 1.0 / sigma_u
    xi_ref_emp = empirical_xi_ref(u_train_32_raw, grid=grid_train)
    xi_ref_ref_grid = empirical_xi_ref(u_train_ref, grid=grid_ref)
    a_bar = float(a_train_32.mean().item())
    l_ref = a_bar * (xi_ref_emp ** 2)
    l_ref_sq = l_ref ** 2

    forcing_scaled: dict[int, torch.Tensor] = {
        n: _cast_real(f_n * inv_sigma, out_dtype) for n, f_n in forcing_raw.items()
    }
    cond_forcing_scaled: dict[int, torch.Tensor] = {
        n: _cast_real(f_n * inv_sigma, out_dtype) for n, f_n in cond_forcing_raw.items()
    }

    train_split: dict[Any, Any] = {
        cfg.train_grid: {
            "a": _cast_real(a_train_32, out_dtype),
            "u": _cast_real(u_train_32_raw * inv_sigma, out_dtype),
        },
        "g_coeffs": _cast_complex(g_train_coeffs, out_dtype),
        "solver_info": train_solver_info,
        "diagnostics": _summarize_perm_diagnostics(permeability_diagnostics(a_train_ref)),
    }

    # 2. Unlabeled split (Regime A at 32^2 and Regime B at 128^2 share same realizations, NO solves!)
    unlabeled_split: dict[Any, Any] = {}
    if cfg.n_unlabeled > 0:
        u_gen = torch.Generator(device=dev).manual_seed(_split_seed(seed, "unlabeled"))
        g_unlab_coeffs = sample_log_permeability_coeffs(
            (cfg.n_unlabeled,),
            max_k=cfg.max_k_g,
            tau=cfg.tau,
            alpha=cfg.alpha,
            sigma_g=cfg.sigma_g,
            dtype=torch.float64,
            device=dev,
            generator=u_gen,
        )
        unlab_grids = sorted({cfg.train_grid, cfg.phys_grid_regime_b})
        unlabeled_split = {
            "g_coeffs": _cast_complex(g_unlab_coeffs, out_dtype),
        }
        a_for_diag: torch.Tensor | None = None
        for n in unlab_grids:
            a_n = torch.exp(eval_coeffs_on_grid(g_unlab_coeffs, n))
            unlabeled_split[n] = {"a": _cast_real(a_n, out_dtype)}
            if a_for_diag is None or n == cfg.phys_grid_regime_b:
                a_for_diag = a_n
        assert a_for_diag is not None
        unlabeled_split["diagnostics"] = _summarize_perm_diagnostics(
            permeability_diagnostics(a_for_diag)
        )

    # 3. Evaluation splits (val, cal, test with max_k_g; test_fine with max_k_g_fine)
    def _build_eval_split(
        split_name: str, count: int, max_k: int
    ) -> tuple[dict[Any, Any], torch.Tensor]:
        gen = torch.Generator(device=dev).manual_seed(_split_seed(seed, split_name))
        g_coeffs = sample_log_permeability_coeffs(
            (count,),
            max_k=max_k,
            tau=cfg.tau,
            alpha=cfg.alpha,
            sigma_g=cfg.sigma_g,
            dtype=torch.float64,
            device=dev,
            generator=gen,
        )
        a_ref = torch.exp(eval_coeffs_on_grid(g_coeffs, cfg.n_ref))
        u_ref, solver_info = _solve_darcy_chunked(
            a_ref,
            forcing_raw[cfg.n_ref],
            tol=cfg.solver_tol,
            max_iter=cfg.solver_max_iter,
            batch_size=cfg.solver_batch_size,
            grid=grid_ref,
        )
        entry: dict[Any, Any] = {
            "g_coeffs": _cast_complex(g_coeffs, out_dtype),
            "solver_info": solver_info,
            "diagnostics": _summarize_perm_diagnostics(permeability_diagnostics(a_ref)),
        }
        for n in cfg.grids:
            a_n = a_ref if n == cfg.n_ref else torch.exp(eval_coeffs_on_grid(g_coeffs, n))
            u_n = _project_field(u_ref, n, cfg.downsample_mode) * inv_sigma
            entry[n] = {
                "a": _cast_real(a_n, out_dtype),
                "u": _cast_real(u_n, out_dtype),
            }
        return entry, u_ref * inv_sigma

    val_split, u_val_ref_scaled = _build_eval_split("val", cfg.n_val, cfg.max_k_g)
    cal_split, _ = _build_eval_split("cal", cfg.n_cal, cfg.max_k_g)
    test_split, _ = _build_eval_split("test", cfg.n_test, cfg.max_k_g)
    test_fine_split, u_test_fine_ref_scaled = _build_eval_split(
        "test_fine", n_test_fine, cfg.max_k_g_fine
    )

    # Note: solver residual tol^2 gives conservative upper bound on solver floor when fine-grid check isn't supplied
    default_floor = max(cfg.solver_tol ** 2, 1e-24)
    measurability = {
        "standard_val": check_band_measurability(
            u_val_ref_scaled, solver_floor_by_band=default_floor, K=cfg.band_K, grid=grid_ref
        ),
        "fine_test": check_band_measurability(
            u_test_fine_ref_scaled, solver_floor_by_band=default_floor, K=cfg.band_K, grid=grid_ref
        ),
    }

    cfg_dict = asdict(cfg)
    cfg_dict["dtype"] = str(cfg.dtype)
    cfg_dict["storage_dtype"] = None if cfg.storage_dtype is None else str(cfg.storage_dtype)

    return {
        "format": PART2_FORMAT_VERSION,
        "pde": "darcy",
        "seed": int(seed),
        "config": cfg_dict,
        "grids": tuple(cfg.grids),
        "n_ref": cfg.n_ref,
        "train_grid": cfg.train_grid,
        "phys_grid_regime_b": cfg.phys_grid_regime_b,
        "sigma_u": sigma_u,
        "xi_ref": xi_ref_emp,
        "xi_ref_ref_grid": xi_ref_ref_grid,
        "a_bar": a_bar,
        "l_ref": l_ref,
        "l_ref_sq": l_ref_sq,
        "forcing": forcing_scaled,
        "cond_forcing": cond_forcing_scaled,
        "seeds": {name: _split_seed(seed, name) for name in _SPLIT_SEED_OFFSETS},
        "train": train_split,
        "unlabeled": unlabeled_split,
        "val": val_split,
        "cal": cal_split,
        "test": test_split,
        "test_fine": test_fine_split,
        "measurability": measurability,
    }


def save_part2_dataset(dataset: dict[str, Any], path: str | Path) -> None:
    """Save a Part II dataset dictionary to disk via torch.save."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dataset, target)


def load_part2_dataset(path: str | Path) -> dict[str, Any]:
    """Load a Part II dataset dictionary saved by `save_part2_dataset`."""
    return torch.load(Path(path), map_location="cpu", weights_only=False)
