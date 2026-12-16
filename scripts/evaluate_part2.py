#!/usr/bin/env python3
"""Part II cross-resolution evaluation, post-hoc LLLA, conformal transfer, and figure generation.

Implements evaluation for PINO-Research-Extension v3:
  - Standard run evaluation (`--run <train_attempt_dir>`): evaluates PNO and Deep Ensemble
    checkpoints across grids (32^2..256^2) with coupled latent fields, Stage 0 band
    measurability gating, whole-input-family paired bootstrap contrasts vs. matched no-physics
    baselines, post-hoc LLLA (raw L^2 & H^{-2} + Loewner & expressivity checks), Millard &
    adapted Stent-Boulle conformal transfer, reliability & modal coverage, and diagnostic figures.
  - Plot-only mode (`--plot-only <eval_attempt_dir>`): regenerates all figures from cached
    CSVs/JSONs locally without re-running inference.
  - Between-seed comparison (`--compare <eval_dir_1> <eval_dir_2> ...`): aggregates per-seed
    estimates and contrasts using descriptive mean & sample SD across independent training seeds
    (refusing to mix val/test splits or different PDEs/experiments).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from uq_pino.conformal import (
    compare_millard_transfer,
    compare_stent_boulle_transfer,
    evaluate_millard,
    fit_millard_resolution_regression,
)
from uq_pino.darcy import apply_darcy_operator_hat
from uq_pino.fourier import FourierGrid, rfft2_norm
from uq_pino.llla import (
    accumulate_data_stats,
    accumulate_physics_stats,
    check_expressivity,
    check_loewner_bound,
    fit_data_only_marginal_likelihood,
    fit_llla_posterior,
    make_fd5_poisson_operator,
    make_spectral_poisson_operator,
    make_target_shifted_poisson_forcing,
    predict_llla_moments,
    prop1_scalar_update,
    sweep_llla_variants,
)
from uq_pino.models import DeepEnsembleFNO, Part2FNO, sample_coupled_latents
from uq_pino.part2_data import check_band_measurability as check_data_band_measurability
from uq_pino.part2_data import load_part2_dataset
from uq_pino.part2_figures import generate_all_part2_figures
from uq_pino.part2_metrics import (
    check_band_measurability as check_metric_band_measurability,
    compute_per_input_band_metrics,
    modal_interval_coverage,
    paired_bootstrap_band_comparison,
    part2_band_masks,
    safe_band_ratio,
    spread_binned_reliability,
    summarize_across_seeds,
)

VALID_SPLITS = ("val", "test")
DEFAULT_EVAL_SEED = 202603
DEFAULT_BOOTSTRAP_SEED = 202604
DEFAULT_LLLA_Q_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)


# ---------------------------------------------------------------------------
# Self-contained utilities & checkpoint loader
# ---------------------------------------------------------------------------


def reserve_attempt(root: Path) -> Path:
    """Create and return the next non-overwriting attempt_NNN directory under `root`."""
    root.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        path = root / f"attempt_{number:03d}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            number += 1


def _parse_dtype(val: Any) -> torch.dtype:
    if isinstance(val, torch.dtype):
        return val
    s = str(val).strip().lower()
    if s in ("float32", "torch.float32", "fp32", "float"):
        return torch.float32
    if s in ("float64", "torch.float64", "fp64", "double"):
        return torch.float64
    raise ValueError(f"Unsupported serialized dtype: {val!r}")


def _load_part2_checkpoint(
    path: Path,
    device: torch.device,
) -> tuple[Part2FNO | DeepEnsembleFNO, dict[str, Any], dict[str, Any]]:
    """Load a Part II PNO or Deep Ensemble checkpoint directly from uq_pino.models."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    model_family = str(ckpt["model_family"]).strip().lower()
    model_kwargs = dict(ckpt.get("model_kwargs", {}))
    if "dtype" in model_kwargs and model_kwargs["dtype"] is not None:
        model_kwargs["dtype"] = _parse_dtype(model_kwargs["dtype"])
    model_kwargs["device"] = device

    if model_family == "pno":
        model: Part2FNO | DeepEnsembleFNO = Part2FNO(**model_kwargs)
        model.load_state_dict(ckpt["state_dict"])
    elif model_family == "deep_ensemble":
        model = DeepEnsembleFNO(**model_kwargs)
        member_sds = ckpt.get("member_state_dicts")
        if member_sds is not None:
            model.load_member_state_dicts(member_sds)
        else:
            model.load_state_dict(ckpt["state_dict"])
    else:
        raise ValueError(f"Unknown model_family in checkpoint {path}: {model_family!r}")

    model.to(device=device)
    model.eval()
    return model, dict(ckpt.get("meta", {})), ckpt


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _clean_json(obj: Any) -> Any:
    """Replace non-finite floats with None recursively so JSON never emits NaN/Infinity."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    return obj


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean_json(payload), indent=2, default=_json_default) + "\n")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        if fieldnames:
            with path.open("w", newline="") as f:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        return
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for r in rows:
            cleaned = {}
            for c in cols:
                v = r.get(c)
                if isinstance(v, float) and not math.isfinite(v):
                    v = ""
                elif v is None:
                    v = ""
                cleaned[c] = v
            writer.writerow(cleaned)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _get_grid_entry(split_dict: dict[Any, Any], grid_n: int) -> dict[str, Any]:
    if grid_n in split_dict:
        return split_dict[grid_n]
    if str(grid_n) in split_dict:
        return split_dict[str(grid_n)]
    raise KeyError(f"Grid {grid_n} not found in split (available keys: {list(split_dict.keys())}).")


def _build_cond_inputs(
    pde: str,
    dataset: dict[str, Any],
    split_dict: dict[Any, Any],
    grid_n: int,
) -> torch.Tensor:
    """Return CPU conditioning tensor (B, C, N, N) for Poisson ([f]) or Darcy ([a, f])."""
    entry = _get_grid_entry(split_dict, grid_n)
    if pde == "poisson":
        f = entry["f"]
        return f.unsqueeze(1)
    if pde == "darcy":
        a = entry["a"]
        forcing_map = dataset.get("cond_forcing", dataset["forcing"])
        f_fixed = forcing_map[grid_n] if grid_n in forcing_map else forcing_map[str(grid_n)]
        f_exp = f_fixed.to(dtype=a.dtype).unsqueeze(0).expand_as(a)
        return torch.stack((a, f_exp), dim=1)
    raise ValueError(f"Unsupported pde: {pde!r}")


def _available_grids_in_split(split_dict: dict[Any, Any]) -> list[int]:
    grids: list[int] = []
    for k in split_dict:
        if isinstance(k, int):
            grids.append(k)
        elif isinstance(k, str) and k.isdigit():
            grids.append(int(k))
    return sorted(grids)


def _solver_floor_for_dataset(pde: str, dataset: dict[str, Any]) -> float:
    if pde == "poisson":
        return 1e-28
    cfg = dataset.get("config", {})
    tol = float(cfg.get("solver_tol", 1e-10))
    return max(tol * tol, 1e-24)


def _compute_band_measurability_map(
    u_true: torch.Tensor,
    grid: FourierGrid,
    K: int,
    phys_grid_n: int | None,
    solver_floor: float,
) -> dict[str, dict[str, Any]]:
    """Evaluate Stage 0 band measurability on all Part II bands (including Regime B sub-bands)."""
    data_gate = check_data_band_measurability(
        u_true, solver_floor_by_band=solver_floor, K=K, grid=grid
    )
    u_hat = rfft2_norm(u_true.to(dtype=torch.float64))
    mean_power = (u_hat.real.pow(2) + u_hat.imag.pow(2)).mean(dim=0)
    w = grid.hermitian_weights.to(dtype=torch.float64, device=u_true.device)
    h1_w = 1.0 + grid.xi_sq.to(dtype=torch.float64, device=u_true.device)
    total_l2 = float((w * mean_power).sum().item())
    total_h1 = float((w * h1_w * mean_power).sum().item())

    masks = part2_band_masks(grid, K=K, phys_grid_n=phys_grid_n, exclude_dc=True)
    out: dict[str, dict[str, Any]] = {}
    for bname, mask in masks.items():
        n_modes = int(mask.sum().item())
        available = n_modes > 0
        if not available:
            out[bname] = {
                "available": False,
                "measurable": False,
                "truth_l2": 0.0,
                "truth_h1": 0.0,
                "l2_fraction": 0.0,
                "h1_fraction": 0.0,
                "solver_floor": solver_floor,
            }
            continue
        truth_l2 = float((w[mask] * mean_power[mask]).sum().item())
        truth_h1 = float((w[mask] * h1_w[mask] * mean_power[mask]).sum().item())
        gate = check_metric_band_measurability(
            truth_power_band=truth_l2,
            total_l2_power=total_l2,
            solver_floor=solver_floor,
            truth_h1_power_band=truth_h1,
            total_h1_power=total_h1,
        )
        # Keep consistency with part2_data.check_band_measurability on bands 1/2/3
        if bname in data_gate["bands"]:
            measurable = bool(data_gate["bands"][bname]["passes"])
        else:
            measurable = bool(gate["measurable"])
        out[bname] = {
            "available": True,
            "measurable": measurable,
            "truth_l2": truth_l2,
            "truth_h1": truth_h1,
            "l2_fraction": float(gate["l2_fraction"]),
            "h1_fraction": float(gate["h1_fraction"] or 0.0),
            "solver_floor": solver_floor,
        }
    return out


def _shell_average_spectrum(
    modal_map: torch.Tensor,
    grid: FourierGrid,
    max_shell: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Hermitian-weighted mean over integer Euclidean shells round(|k|) = 1..max_shell."""
    w = grid.hermitian_weights.to(device=modal_map.device, dtype=torch.float64)
    k_rad = torch.round(
        torch.sqrt(grid.KX.to(torch.float64).pow(2) + grid.KY.to(torch.float64).pow(2))
    ).to(torch.int64)
    limit = int(grid.n // 2 - 1) if max_shell is None else min(int(max_shell), int(grid.n // 2 - 1))
    shells: list[int] = []
    vals: list[float] = []
    val64 = modal_map.to(dtype=torch.float64)
    for s in range(1, limit + 1):
        mask = (k_rad == s) & (~grid.mask_dc) & (~grid.mask_nyquist)
        if not bool(mask.any().item()):
            continue
        w_sum = float(w[mask].sum().item())
        if w_sum <= 0.0:
            continue
        shells.append(s)
        vals.append(float((w[mask] * val64[mask]).sum().item() / w_sum))
    return np.asarray(shells, dtype=float), np.asarray(vals, dtype=float)


# ---------------------------------------------------------------------------
# Batched coupled-latent evaluation for a single checkpoint
# ---------------------------------------------------------------------------


@torch.no_grad()
def _evaluate_model_across_grids(
    model: Part2FNO | DeepEnsembleFNO,
    model_family: str,
    pde: str,
    dataset: dict[str, Any],
    split_dict: dict[Any, Any],
    eval_grids: list[int],
    K: int,
    phys_grid_for_bands: int | None,
    n_draws: int,
    batch_size: int,
    eval_seed: int,
    device: torch.device,
    measurability_by_grid: dict[int, dict[str, dict[str, Any]]],
    collect_shells_grid: int | None = None,
) -> dict[int, dict[str, Any]]:
    """Evaluate one checkpoint across all `eval_grids` with resolution-coupled latents."""
    model_dtype = model.dtype if isinstance(model, Part2FNO) else model.members[0].dtype
    cond_by_grid = {g: _build_cond_inputs(pde, dataset, split_dict, g) for g in eval_grids}
    u_true_by_grid = {g: _get_grid_entry(split_dict, g)["u"] for g in eval_grids}
    n_inputs = int(u_true_by_grid[eval_grids[0]].shape[0])
    grids_cpu = {g: FourierGrid.create(n=g, dtype=torch.float64, device="cpu") for g in eval_grids}

    # Accumulators per grid
    acc: dict[int, dict[str, Any]] = {}
    for g in eval_grids:
        masks = part2_band_masks(grids_cpu[g], K=K, phys_grid_n=phys_grid_for_bands, exclude_dc=True)
        acc[g] = {
            "bands": {
                b: {
                    "E_B_corr_chunks": [],
                    "E_B_raw_chunks": [],
                    "V_B_chunks": [],
                    "truth_chunks": [],
                    "truth_h1_chunks": [],
                    "spurious_chunks": [],
                    "nonpos_mode_count": 0,
                    "nonpos_band_count": 0,
                    "n_modes": int(masks[b].sum().item()),
                }
                for b in masks
            },
            "field": {
                "l2_sq_err_raw": [],
                "l2_sq_err_corr": [],
                "l2_var": [],
                "h1_sq_err_raw": [],
                "h1_sq_err_corr": [],
                "h1_var": [],
                "rel_l2_err_raw": [],
                "rel_h1_err_raw": [],
                "es_l2": [],
                "es_h1": [],
            },
            "u_mean_chunks": [],
            "u_std_chunks": [],
            "modal_cov": defaultdict(lambda: {"re": [], "im": [], "meta": None}),
            "v_hat_sum": None,
            "corr_err_sum": None,
            "raw_err_sum": None,
            "n_draws_actual": None,
        }

    use_mc_dropout = (
        isinstance(model, Part2FNO)
        and model.dropout_mode != "none"
        and model.dropout_p > 0.0
    )

    for start in range(0, n_inputs, batch_size):
        end = min(start + batch_size, n_inputs)
        bsz = end - start

        latents_by_grid: dict[int, torch.Tensor] | None = None
        if isinstance(model, Part2FNO) and model.use_latent:
            lat_gen = torch.Generator(device=device).manual_seed(int(eval_seed + start * 997))
            latents_by_grid = sample_coupled_latents(
                batch_shape=(bsz, n_draws),
                grid_sizes=eval_grids,
                latent_rms=model.latent_rms,
                latent_mode=model.latent_mode,
                latent_max_k=model.latent_max_k,
                dtype=model_dtype,
                device=device,
                generator=lat_gen,
            )

        for g in eval_grids:
            cond_chunk = cond_by_grid[g][start:end].to(device=device, dtype=model_dtype)
            u_true_chunk = u_true_by_grid[g][start:end].to(dtype=torch.float64)

            if isinstance(model, Part2FNO):
                drop_gen = (
                    torch.Generator(device=device).manual_seed(int(eval_seed + 13 + start * 997))
                    if (use_mc_dropout and not model.use_latent)
                    else None
                )
                draws_dev = model.sample(
                    cond_chunk,
                    n_draws=n_draws,
                    generator=drop_gen,
                    latent=latents_by_grid[g] if latents_by_grid is not None else None,
                    mc_dropout=use_mc_dropout,
                )
            else:
                draws_dev = model.sample_members(cond_chunk)

            draws_cpu64 = draws_dev.detach().cpu().to(dtype=torch.float64)
            actual_m = int(draws_cpu64.shape[1])
            acc[g]["n_draws_actual"] = actual_m
            acc[g]["u_mean_chunks"].append(draws_cpu64.mean(dim=1))
            acc[g]["u_std_chunks"].append(draws_cpu64.std(dim=1, unbiased=True))

            m_res = compute_per_input_band_metrics(
                draws_cpu64,
                u_true_chunk,
                grids_cpu[g],
                K=K,
                phys_grid_n=phys_grid_for_bands,
            )

            for bname, binfo in m_res["bands"].items():
                dst = acc[g]["bands"][bname]
                dst["E_B_corr_chunks"].append(binfo["E_B_corr_per_input"])
                dst["E_B_raw_chunks"].append(binfo["E_B_raw_per_input"])
                dst["V_B_chunks"].append(binfo["V_B_per_input"])
                dst["truth_chunks"].append(binfo["truth_power_B_per_input"])
                dst["truth_h1_chunks"].append(binfo["truth_h1_power_B_per_input"])
                dst["spurious_chunks"].append(binfo["spurious_power_B_per_input"])
                dst["nonpos_mode_count"] += int(binfo["nonpositive_corrected_mode_count"])
                dst["nonpos_band_count"] += int(binfo["nonpositive_corrected_band_count"])

            f_res = m_res["field"]
            acc[g]["field"]["l2_sq_err_raw"].append(f_res["l2_sq_err_raw_per_input"])
            acc[g]["field"]["l2_sq_err_corr"].append(f_res["l2_sq_err_corr_per_input"])
            acc[g]["field"]["l2_var"].append(f_res["l2_var_per_input"])
            acc[g]["field"]["h1_sq_err_raw"].append(f_res["h1_sq_err_raw_per_input"])
            acc[g]["field"]["h1_sq_err_corr"].append(f_res["h1_sq_err_corr_per_input"])
            acc[g]["field"]["h1_var"].append(f_res["h1_var_per_input"])
            acc[g]["field"]["rel_l2_err_raw"].append(f_res["rel_l2_err_raw_per_input"])
            acc[g]["field"]["rel_h1_err_raw"].append(f_res["rel_h1_err_raw_per_input"])
            acc[g]["field"]["es_l2"].append(f_res["es_l2_per_input"])
            acc[g]["field"]["es_h1"].append(f_res["es_h1_per_input"])

            if collect_shells_grid is not None and g == collect_shells_grid:
                v_sum = m_res["modal"]["v_hat_k"].sum(dim=0)
                c_sum = m_res["modal"]["corr_err_k"].sum(dim=0)
                r_sum = m_res["modal"]["raw_err_k"].sum(dim=0)
                acc[g]["v_hat_sum"] = v_sum if acc[g]["v_hat_sum"] is None else (acc[g]["v_hat_sum"] + v_sum)
                acc[g]["corr_err_sum"] = c_sum if acc[g]["corr_err_sum"] is None else (acc[g]["corr_err_sum"] + c_sum)
                acc[g]["raw_err_sum"] = r_sum if acc[g]["raw_err_sum"] is None else (acc[g]["raw_err_sum"] + r_sum)

            # Modal interval coverage on available measurable bands
            masks = part2_band_masks(grids_cpu[g], K=K, phys_grid_n=phys_grid_for_bands, exclude_dc=True)
            for bname, mask in masks.items():
                if not measurability_by_grid[g][bname]["measurable"]:
                    continue
                pos_check = (
                    mask
                    & ((grids_cpu[g].KY > 0) | ((grids_cpu[g].KY == 0) & (grids_cpu[g].KX > 0)))
                    & (~grids_cpu[g].mask_dc)
                    & (~grids_cpu[g].mask_nyquist)
                )
                if not bool(pos_check.any().item()):
                    continue
                cov_res = modal_interval_coverage(draws_cpu64, u_true_chunk, grids_cpu[g], mask)
                for lvl, ldict in cov_res["levels"].items():
                    slot = acc[g]["modal_cov"][(bname, lvl)]
                    slot["re"].append(ldict["coverage_real_per_input"])
                    slot["im"].append(ldict["coverage_imag_per_input"])
                    slot["meta"] = {
                        "nominal": ldict["nominal"],
                        "supported": ldict["supported"],
                        "max_supported_level": ldict["max_supported_level"],
                        "dof": ldict["dof"],
                        "note": ldict["note"],
                    }

    # Finalize per-grid structures
    results: dict[int, dict[str, Any]] = {}
    for g in eval_grids:
        bands_final: dict[str, dict[str, Any]] = {}
        for bname, dst in acc[g]["bands"].items():
            e_corr_pi = torch.cat(dst["E_B_corr_chunks"], dim=0)
            e_raw_pi = torch.cat(dst["E_B_raw_chunks"], dim=0)
            v_pi = torch.cat(dst["V_B_chunks"], dim=0)
            truth_pi = torch.cat(dst["truth_chunks"], dim=0)
            truth_h1_pi = torch.cat(dst["truth_h1_chunks"], dim=0)
            spurious_pi = torch.cat(dst["spurious_chunks"], dim=0)
            e_corr = float(e_corr_pi.mean().item())
            e_raw = float(e_raw_pi.mean().item())
            v_mean = float(v_pi.mean().item())
            bands_final[bname] = {
                "available": dst["n_modes"] > 0,
                "n_modes": dst["n_modes"],
                "E_B_corr_per_input": e_corr_pi,
                "E_B_raw_per_input": e_raw_pi,
                "V_B_per_input": v_pi,
                "E_B_corr": e_corr,
                "E_B_raw": e_raw,
                "V_B": v_mean,
                "truth_power_B": float(truth_pi.mean().item()),
                "truth_h1_power_B": float(truth_h1_pi.mean().item()),
                "spurious_power_B": float(spurious_pi.mean().item()),
                "ratio_corr": safe_band_ratio(e_corr, v_mean),
                "ratio_raw": safe_band_ratio(e_raw, v_mean),
                "nonpositive_corrected_mode_count": dst["nonpos_mode_count"],
                "nonpositive_corrected_band_count": dst["nonpos_band_count"],
            }

        f_cat = {k: torch.cat(v, dim=0) for k, v in acc[g]["field"].items()}
        cov_summary: dict[str, dict[str, Any]] = {}
        for (bname, lvl), slot in acc[g]["modal_cov"].items():
            re_all = torch.cat(slot["re"], dim=0)
            im_all = torch.cat(slot["im"], dim=0)
            cov_re = float(re_all.mean().item())
            cov_im = float(im_all.mean().item())
            cov_summary.setdefault(bname, {})[str(lvl)] = {
                **slot["meta"],
                "coverage_real": cov_re,
                "coverage_imag": cov_im,
                "coverage_combined": 0.5 * (cov_re + cov_im),
            }

        shell_info = None
        if acc[g]["v_hat_sum"] is not None:
            v_k_mean = acc[g]["v_hat_sum"] / float(n_inputs)
            e_corr_mean = acc[g]["corr_err_sum"] / float(n_inputs)
            e_raw_mean = acc[g]["raw_err_sum"] / float(n_inputs)
            sh, v_sh = _shell_average_spectrum(v_k_mean, grids_cpu[g])
            _, ec_sh = _shell_average_spectrum(e_corr_mean, grids_cpu[g])
            _, er_sh = _shell_average_spectrum(e_raw_mean, grids_cpu[g])
            shell_info = {
                "shells": sh.tolist(),
                "V_k": v_sh.tolist(),
                "E_k_corr": ec_sh.tolist(),
                "E_k_raw": er_sh.tolist(),
            }

        results[g] = {
            "n_inputs": n_inputs,
            "n_draws": acc[g]["n_draws_actual"],
            "bands": bands_final,
            "field": {
                "l2_sq_err_raw_per_input": f_cat["l2_sq_err_raw"],
                "l2_sq_err_corr_per_input": f_cat["l2_sq_err_corr"],
                "l2_var_per_input": f_cat["l2_var"],
                "mean_rel_l2_err_raw": float(f_cat["rel_l2_err_raw"].mean().item()),
                "mean_rel_h1_err_raw": float(f_cat["rel_h1_err_raw"].mean().item()),
                "mean_es_l2": float(f_cat["es_l2"].mean().item()),
                "mean_es_h1": float(f_cat["es_h1"].mean().item()),
            },
            "u_mean": torch.cat(acc[g]["u_mean_chunks"], dim=0),
            "u_std": torch.cat(acc[g]["u_std_chunks"], dim=0),
            "modal_coverage": cov_summary,
            "shells": shell_info,
        }
    return results


@torch.no_grad()
def _predict_mean_std_for_conformal(
    model: Part2FNO | DeepEnsembleFNO,
    pde: str,
    dataset: dict[str, Any],
    split_dict: dict[Any, Any],
    eval_grids: list[int],
    n_draws: int,
    batch_size: int,
    eval_seed: int,
    device: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute (u_mean, u_std, u_true) on `split_dict` across `eval_grids` with coupled latents."""
    model_dtype = model.dtype if isinstance(model, Part2FNO) else model.members[0].dtype
    cond_by_grid = {g: _build_cond_inputs(pde, dataset, split_dict, g) for g in eval_grids}
    u_true_by_grid = {g: _get_grid_entry(split_dict, g)["u"].to(dtype=torch.float64) for g in eval_grids}
    n_inputs = int(u_true_by_grid[eval_grids[0]].shape[0])
    means: dict[int, list[torch.Tensor]] = {g: [] for g in eval_grids}
    stds: dict[int, list[torch.Tensor]] = {g: [] for g in eval_grids}

    use_mc_dropout = (
        isinstance(model, Part2FNO)
        and model.dropout_mode != "none"
        and model.dropout_p > 0.0
    )

    for start in range(0, n_inputs, batch_size):
        end = min(start + batch_size, n_inputs)
        bsz = end - start
        latents_by_grid: dict[int, torch.Tensor] | None = None
        if isinstance(model, Part2FNO) and model.use_latent:
            lat_gen = torch.Generator(device=device).manual_seed(int(eval_seed + start * 997))
            latents_by_grid = sample_coupled_latents(
                batch_shape=(bsz, n_draws),
                grid_sizes=eval_grids,
                latent_rms=model.latent_rms,
                latent_mode=model.latent_mode,
                latent_max_k=model.latent_max_k,
                dtype=model_dtype,
                device=device,
                generator=lat_gen,
            )
        for g in eval_grids:
            cond_chunk = cond_by_grid[g][start:end].to(device=device, dtype=model_dtype)
            if isinstance(model, Part2FNO):
                drop_gen = (
                    torch.Generator(device=device).manual_seed(int(eval_seed + 13 + start * 997))
                    if (use_mc_dropout and not model.use_latent)
                    else None
                )
                draws = model.sample(
                    cond_chunk,
                    n_draws=n_draws,
                    generator=drop_gen,
                    latent=latents_by_grid[g] if latents_by_grid is not None else None,
                    mc_dropout=use_mc_dropout,
                )
            else:
                draws = model.sample_members(cond_chunk)
            draws64 = draws.detach().cpu().to(dtype=torch.float64)
            means[g].append(draws64.mean(dim=1))
            stds[g].append(draws64.std(dim=1, unbiased=True))

    return {
        g: (torch.cat(means[g], dim=0), torch.cat(stds[g], dim=0), u_true_by_grid[g])
        for g in eval_grids
    }


# ---------------------------------------------------------------------------
# Post-Hoc LLLA (Proposition 3)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _extract_features_batched(
    model: Part2FNO,
    cond_inputs: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Extract spatially centered frozen features on CPU float64 in memory-bounded chunks."""
    chunks: list[torch.Tensor] = []
    n = int(cond_inputs.shape[0])
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = cond_inputs[start:end].to(device=device, dtype=model.dtype)
        phi = model.extract_features(x, center_spatial_mean=True)
        chunks.append(phi.detach().cpu().to(dtype=torch.float64))
    return torch.cat(chunks, dim=0)


def _run_posthoc_llla(
    none_pno_ckpt_path: Path,
    pde: str,
    run_args: dict[str, Any],
    dataset: dict[str, Any],
    eval_families: dict[str, dict[Any, Any]],
    eval_grids: list[int],
    K: int,
    phys_grid_for_bands: int | None,
    measurability_map: dict[tuple[str, int], dict[str, dict[str, Any]]],
    lambdas_raw: list[float] | None,
    batch_size: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Run Proposition 3 LLLA on the frozen no-physics PNO backbone."""
    model, _, _ = _load_part2_checkpoint(none_pno_ckpt_path, device)
    assert isinstance(model, Part2FNO)

    train_grid = int(dataset.get("train_grid", 32))
    phys_grid = int(run_args.get("phys_grid_n", train_grid))
    use_unlabeled = bool(run_args.get("use_unlabeled_physics", False))
    xi_ref = float(run_args.get("xi_ref", dataset["xi_ref"]))
    l_ref_sq = float(run_args.get("l_ref_sq", dataset["l_ref_sq"]))

    # 1. Data-only stats on training split
    train_split = dataset["train"]
    cond_train = _build_cond_inputs(pde, dataset, train_split, train_grid)
    u_train = _get_grid_entry(train_split, train_grid)["u"].to(dtype=torch.float64)
    Phi_train = _extract_features_batched(model, cond_train, batch_size=batch_size, device=device)
    data_stats = accumulate_data_stats(Phi_train, u_train, center_spatial_mean=True, batch_size=batch_size)

    n_eff = float(data_stats.n_train) if data_stats.n_train > data_stats.d else None
    alpha, sigma_d, ml_info = fit_data_only_marginal_likelihood(
        data_stats.G_d, data_stats.h_d, data_stats.y_sq_mean, n_eff=n_eff
    )

    # 2. Physics inputs & operator
    phys_split_name = "train"
    if use_unlabeled:
        if pde == "poisson" and phys_grid != train_grid and dataset.get("unlabeled_fine"):
            phys_split = dataset["unlabeled_fine"]
            phys_split_name = "unlabeled_fine"
        elif dataset.get("unlabeled") and (
            phys_grid in dataset["unlabeled"] or str(phys_grid) in dataset["unlabeled"]
        ):
            phys_split = dataset["unlabeled"]
            phys_split_name = "unlabeled"
        else:
            phys_split = train_split
            phys_grid = train_grid
    else:
        phys_split = train_split
        phys_grid = train_grid

    grid_phys = FourierGrid.create(n=phys_grid, dtype=torch.float64, device="cpu")
    cond_phys = _build_cond_inputs(pde, dataset, phys_split, phys_grid)
    Phi_phys = _extract_features_batched(model, cond_phys, batch_size=batch_size, device=device)

    if pde == "poisson":
        f_phys = _get_grid_entry(phys_split, phys_grid)["f"].to(dtype=torch.float64)
        f_phys_hat = rfft2_norm(f_phys)
        op_hat = make_spectral_poisson_operator(grid_phys)
        meta_phys = None
    else:
        a_phys = _get_grid_entry(phys_split, phys_grid)["a"].to(dtype=torch.float64)
        f_map = dataset["forcing"]
        f_fixed = (f_map[phys_grid] if phys_grid in f_map else f_map[str(phys_grid)]).to(dtype=torch.float64)
        f_phys_hat = rfft2_norm(f_fixed).unsqueeze(0).expand(int(a_phys.shape[0]), -1, -1)

        def op_hat(phi_b: torch.Tensor, meta_b: Any) -> torch.Tensor:
            return apply_darcy_operator_hat(phi_b, meta_b, grid=grid_phys)

        meta_phys = a_phys

    phys_stats_raw = accumulate_physics_stats(
        Phi_phys, f_phys_hat, op_hat, grid_phys, sobolev_s=0.0, meta=meta_phys, center_spatial_mean=True, batch_size=batch_size
    )
    phys_stats_h2 = accumulate_physics_stats(
        Phi_phys, f_phys_hat, op_hat, grid_phys, sobolev_s=2.0, meta=meta_phys, center_spatial_mean=True, batch_size=batch_size
    )

    if lambdas_raw is None:
        lambdas_use = [q / max(l_ref_sq, 1e-12) for q in DEFAULT_LLLA_Q_GRID]
    else:
        lambdas_use = [float(v) for v in lambdas_raw]

    sweep = sweep_llla_variants(
        data_stats=data_stats,
        phys_stats_raw=phys_stats_raw,
        phys_stats_sobolev=phys_stats_h2,
        lambdas_raw=lambdas_use,
        xi_ref_sq=xi_ref * xi_ref,
        alpha=alpha,
        sigma_d=sigma_d,
    )

    # 3. Expressivity and Proposition 3 Loewner checks
    train_expr = check_expressivity(sweep["data_only"].w_post, Phi_train, u_train, center_spatial_mean=True)

    # Pre-extract eval features per (family, grid) once
    eval_features: dict[tuple[str, int], torch.Tensor] = {}
    for fam_name, split_dict in eval_families.items():
        for g in eval_grids:
            cond_ev = _build_cond_inputs(pde, dataset, split_dict, g)
            eval_features[(fam_name, g)] = _extract_features_batched(model, cond_ev, batch_size=batch_size, device=device)

    primary_fam = "fixed_bandlimited" if "fixed_bandlimited" in eval_families else next(iter(eval_families))
    sample_phi = eval_features[(primary_fam, eval_grids[0])][: min(8, int(eval_features[(primary_fam, eval_grids[0])].shape[0]))]
    sample_u = _get_grid_entry(eval_families[primary_fam], eval_grids[0])["u"].to(dtype=torch.float64)
    eval_expr = check_expressivity(
        sweep["data_only"].w_post,
        eval_features[(primary_fam, eval_grids[0])],
        sample_u,
        center_spatial_mean=True,
    )

    loewner_checks: dict[str, Any] = {}
    posteriors_to_eval: list[tuple[str, str, float, float, Any]] = [
        ("llla_none", "none", 0.0, 0.0, sweep["data_only"]),
    ]
    for lam_r in lambdas_use:
        lam_tilde_eq = lam_r * l_ref_sq
        p_raw = sweep["raw_l2"][float(lam_r)]
        p_h2 = sweep["sobolev"][float(lam_r)]
        tag_raw = f"llla_raw_l2_q{lam_tilde_eq:.4g}"
        tag_h2 = f"llla_h_minus_2_q{lam_tilde_eq:.4g}"
        loewner_checks[tag_raw] = check_loewner_bound(p_raw.A_d, p_raw.B, Phi_test=sample_phi)
        loewner_checks[tag_h2] = check_loewner_bound(p_h2.A_d, p_h2.B, Phi_test=sample_phi)
        posteriors_to_eval.append((tag_raw, "raw_l2", 0.0, lam_tilde_eq, p_raw))
        posteriors_to_eval.append((tag_h2, "h_minus_2", 2.0, lam_tilde_eq, p_h2))

    # 4. Evaluate analytic band metrics at every (family, grid)
    grids_cpu = {g: FourierGrid.create(n=g, dtype=torch.float64, device="cpu") for g in eval_grids}
    llla_rows: list[dict[str, Any]] = []
    fig1_llla: dict[str, Any] = {}

    # Also store data-only shell variance for Fig 1 mechanism plot
    base_shells_32: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    for run_id, precond, s_val, lam_q, posterior in posteriors_to_eval:
        for fam_name, split_dict in eval_families.items():
            for g in eval_grids:
                phi_ev = eval_features[(fam_name, g)]
                u_true = _get_grid_entry(split_dict, g)["u"].to(dtype=torch.float64)
                pred = predict_llla_moments(posterior, phi_ev, compute_fourier=True, batch_size=batch_size)
                assert pred.v_k is not None
                m_res = compute_per_input_band_metrics(
                    None,
                    u_true,
                    grids_cpu[g],
                    K=K,
                    phys_grid_n=phys_grid_for_bands,
                    analytic_mean=pred.mean_u,
                    analytic_v_k=pred.v_k,
                )

                # Capture Poisson mechanism shell stats at train_grid on primary family
                if pde == "poisson" and fam_name == primary_fam and g == train_grid:
                    v_k_mean = m_res["modal"]["v_hat_k"].mean(dim=0)
                    e_k_mean = m_res["modal"]["raw_err_k"].mean(dim=0)
                    sh, v_sh = _shell_average_spectrum(v_k_mean, grids_cpu[g])
                    _, e_sh = _shell_average_spectrum(e_k_mean, grids_cpu[g])
                    if run_id == "llla_none":
                        base_shells_32 = (sh, v_sh, e_sh)
                        fig1_llla["shells"] = sh.tolist()
                        fig1_llla.setdefault("three_way", {})["none"] = {
                            "shells": sh.tolist(),
                            "E_k": e_sh.tolist(),
                            "V_k": v_sh.tolist(),
                        }
                    elif base_shells_32 is not None and math.isclose(lam_q, lambdas_use[len(lambdas_use) // 2] * l_ref_sq, rel_tol=1e-6):
                        v0_sh = base_shells_32[1]
                        ratio = np.where(v0_sh > 1e-30, v_sh / np.where(v0_sh > 1e-30, v0_sh, 1.0), np.nan)
                        lbl = "LLLA raw $L^2$" if precond == "raw_l2" else "LLLA $H^{-2}$"
                        fig1_llla.setdefault("llla_ratios", []).append(
                            {"label": lbl, "shells": sh.tolist(), "ratio": ratio.tolist(), "preconditioner": precond}
                        )
                        if precond == "raw_l2":
                            # Prop 1 scalar reference at the exact same mid-sweep raw lambda
                            lk_sh = (2.0 * math.pi * sh) ** 2
                            prop1_res = prop1_scalar_update(
                                m0=np.zeros_like(sh),
                                v0=np.maximum(v0_sh, 1e-30),
                                L_k=lk_sh,
                                f_k=np.zeros_like(sh),
                                u_star=np.zeros_like(sh),
                                lam=float(posterior.lam),
                            )
                            prop1_ratio = prop1_res.v_lam / np.maximum(v0_sh, 1e-30)
                            fig1_llla["prop1_ref"] = {
                                "Prop. 1 $(1 + \\lambda v_0 |L_k|^2)^{-1}$": prop1_ratio.tolist()
                            }
                            fig1_llla.setdefault("three_way", {})["exact"] = {
                                "shells": sh.tolist(),
                                "E_k": e_sh.tolist(),
                                "V_k": v_sh.tolist(),
                            }

                for bname, binfo in m_res["bands"].items():
                    meas_info = measurability_map[(fam_name, g)][bname]
                    measurable = bool(meas_info["measurable"])
                    ratio_info = binfo["ratio_raw"]
                    llla_rows.append(
                        {
                            "run_id": run_id,
                            "model_family": "llla",
                            "arm": "none" if precond == "none" else "llla",
                            "preconditioner": precond,
                            "sobolev_s": s_val,
                            "lambda_raw": float(posterior.lam),
                            "lambda_tilde": float(lam_q),
                            "grid_n": g,
                            "input_family": fam_name,
                            "band": bname,
                            "error_mode": "analytic",
                            "available": bool(binfo["available"]),
                            "measurable": measurable,
                            "E_B": binfo["E_B_raw"],
                            "V_B": binfo["V_B"],
                            "r_B": ratio_info["r_B"] if measurable else None,
                            "log_r_B": ratio_info["log_r_B"] if measurable else None,
                            "abs_log_r_B": ratio_info["abs_log_r_B"] if measurable else None,
                            "ratio_status": ratio_info["status"] if measurable else "unmeasurable",
                            "truth_power_B": binfo["truth_power_B"],
                            "spurious_power_B": binfo["spurious_power_B"],
                            "rel_l2_err": m_res["field"]["mean_rel_l2_err_raw"],
                            "rel_h1_err": m_res["field"]["mean_rel_h1_err_raw"],
                            "es_l2": None,
                            "es_h1": None,
                        }
                    )

    # 5. For Poisson, also compute LLLA target_shifted and fd5 at mid-sweep lambda for Fig 1 Panel B
    if pde == "poisson" and base_shells_32 is not None:
        mid_lam = float(lambdas_use[len(lambdas_use) // 2])
        grid_tr = grids_cpu[train_grid]
        f_tr = _get_grid_entry(train_split, train_grid)["f"].to(dtype=torch.float64)
        f_tr_hat = rfft2_norm(f_tr)
        f_ts_hat = make_target_shifted_poisson_forcing(f_tr_hat, grid_tr)
        p_ts_stats = accumulate_physics_stats(
            Phi_train,
            f_ts_hat,
            make_spectral_poisson_operator(grid_tr),
            grid_tr,
            sobolev_s=0.0,
            center_spatial_mean=True,
            batch_size=batch_size,
        )
        p_fd_stats = accumulate_physics_stats(
            Phi_train,
            f_tr_hat,
            make_fd5_poisson_operator(grid_tr),
            grid_tr,
            sobolev_s=0.0,
            center_spatial_mean=True,
            batch_size=batch_size,
        )
        phi_eval_32 = eval_features[(primary_fam, train_grid)]
        u_eval_32 = _get_grid_entry(eval_families[primary_fam], train_grid)["u"].to(dtype=torch.float64)
        for mode_name, p_stats in (("target_shifted", p_ts_stats), ("fd5", p_fd_stats)):
            post_m = fit_llla_posterior(data_stats, alpha, sigma_d, phys_stats=p_stats, lam=mid_lam)
            pred_m = predict_llla_moments(post_m, phi_eval_32, compute_fourier=True, batch_size=batch_size)
            assert pred_m.v_k is not None
            m_m = compute_per_input_band_metrics(
                None, u_eval_32, grid_tr, K=K, analytic_mean=pred_m.mean_u, analytic_v_k=pred_m.v_k
            )
            sh_m, v_sh_m = _shell_average_spectrum(m_m["modal"]["v_hat_k"].mean(dim=0), grid_tr)
            _, e_sh_m = _shell_average_spectrum(m_m["modal"]["raw_err_k"].mean(dim=0), grid_tr)
            fig1_llla.setdefault("three_way", {})[mode_name] = {
                "shells": sh_m.tolist(),
                "E_k": e_sh_m.tolist(),
                "V_k": v_sh_m.tolist(),
            }

    diagnostics = {
        "backbone_checkpoint": str(none_pno_ckpt_path),
        "phys_split": phys_split_name,
        "phys_grid_n": phys_grid,
        "alpha": alpha,
        "sigma_d": sigma_d,
        "marginal_likelihood": ml_info,
        "expressivity_train": train_expr,
        "expressivity_eval": eval_expr,
        "loewner_checks": loewner_checks,
        "all_loewner_passed": all(bool(v["passed"]) for v in loewner_checks.values()),
        "lambdas_raw": lambdas_use,
    }
    return llla_rows, diagnostics, fig1_llla


# ---------------------------------------------------------------------------
# Summary writer & figure data assembly
# ---------------------------------------------------------------------------


def _build_fig2_rows(
    band_rows: list[dict[str, Any]],
    llla_rows: list[dict[str, Any]],
    target_grid: int,
) -> list[dict[str, Any]]:
    """Select clean fixed-bandlimited primary-band rows across lambda_tilde for Figure 2."""
    combined = [
        r
        for r in band_rows
        if int(float(r["grid_n"])) == target_grid
        and str(r.get("input_family", "fixed_bandlimited")) == "fixed_bandlimited"
        and str(r.get("error_mode", "corrected")) in ("corrected", "analytic")
    ]
    combined.extend(
        r
        for r in llla_rows
        if int(float(r["grid_n"])) == target_grid
        and str(r.get("input_family", "fixed_bandlimited")) == "fixed_bandlimited"
    )
    # Prefer band2 if measurable rows exist, else band1
    b2 = [r for r in combined if r.get("band") == "band2" and str(r.get("measurable")).lower() != "false"]
    if b2:
        return b2
    return [r for r in combined if r.get("band") == "band1"]


def _write_eval_summary(
    out_dir: Path,
    manifest: dict[str, Any],
    band_rows: list[dict[str, Any]],
    contrast_rows: list[dict[str, Any]],
    llla_diag: dict[str, Any] | None,
    conformal_rows: list[dict[str, Any]],
) -> None:
    lines = [
        f"# Part II Evaluation Summary ({manifest['pde']} / {manifest['experiment']} · seed {manifest['seed']} · {manifest['split']})",
        "",
        f"- Source run: `{manifest['run']}`",
        f"- Checkpoint: `{manifest['checkpoint']}`, draws: `{manifest['draws']}`, grids: `{manifest['eval_grids']}`",
        f"- Input families evaluated: `{manifest['input_families']}`",
        f"- Paired bootstrap resamples: `{manifest['n_boot']}`",
        "",
        "## Band Metrics (fixed_bandlimited, corrected / analytic)",
        "",
        "| Run | Family | Arm | Precond | Grid | Band | Measurable | E_B | V_B | log r_B | Rel L2 | ES L2 |",
        "|---|---|---|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in band_rows:
        if r["input_family"] != "fixed_bandlimited" or r["error_mode"] not in ("corrected", "analytic"):
            continue
        lr = "—" if r["log_r_B"] is None else f"{float(r['log_r_B']):+.3f}"
        es = "—" if r["es_l2"] is None else f"{float(r['es_l2']):.4f}"
        lines.append(
            f"| {r['run_id']} | {r['model_family']} | {r['arm']} | {r['preconditioner']} "
            f"| {r['grid_n']} | {r['band']} | {r['measurable']} "
            f"| {float(r['E_B']):.3e} | {float(r['V_B']):.3e} | {lr} | {float(r['rel_l2_err']):.4f} | {es} |"
        )

    if contrast_rows:
        lines.extend(
            [
                "",
                "## Paired Bootstrap Contrasts vs. Matched No-Physics Baseline",
                "",
                "| Run | Grid | Family | Band | Mode | dlog V [95% CI] | dlog E [95% CI] | dlog r [95% CI] | Decision |",
                "|---|---:|---|---|---|---|---|---|---|",
            ]
        )

        def _fmt_ci(est: Any, lo: Any, hi: Any) -> str:
            if est is None:
                return "—"
            if lo is None or hi is None:
                return f"{float(est):+.3f} [undef]"
            return f"{float(est):+.3f} [{float(lo):+.3f}, {float(hi):+.3f}]"

        for c in contrast_rows[:60]:
            lines.append(
                f"| {c['run_id']} | {c['grid_n']} | {c['input_family']} | {c['band']} | {c['error_mode']} "
                f"| {_fmt_ci(c['dlog_V'], c['dlog_V_low'], c['dlog_V_high'])} "
                f"| {_fmt_ci(c['dlog_E'], c['dlog_E_low'], c['dlog_E_high'])} "
                f"| {_fmt_ci(c['dlog_r'], c['dlog_r_low'], c['dlog_r_high'])} "
                f"| {c['decision']} |"
            )

    if llla_diag:
        lines.extend(
            [
                "",
                "## Post-Hoc LLLA Diagnostics (Proposition 3)",
                "",
                f"- Marginal likelihood hyperparameters: `alpha = {llla_diag['alpha']:.4e}`, `sigma_d = {llla_diag['sigma_d']:.4e}`",
                f"- Proposition 3 Loewner bound `(A_d + B)^(-1) <= A_d^(-1)`: `all_passed = {llla_diag['all_loewner_passed']}`",
                f"- Ridge expressivity (train rel L2 / R^2): `{llla_diag['expressivity_train']['rel_l2_mean']:.4f}` / `{llla_diag['expressivity_train']['r2_score']:.4f}`",
                f"- Ridge expressivity (eval rel L2 / R^2): `{llla_diag['expressivity_eval']['rel_l2_mean']:.4f}` / `{llla_diag['expressivity_eval']['r2_score']:.4f}`",
            ]
        )

    if conformal_rows:
        lines.extend(
            [
                "",
                "## Conformal Resolution Transfer (Frozen 32^2 vs. Target-Grid Recalibration)",
                "",
                "| Run | Method | Grid | Family | Target | Cov (frozen 32) | Cov (recal) | Width (frozen 32) | Width (recal) |",
                "|---|---|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for cr in conformal_rows[:40]:
            wf = "—" if cr["width_frozen"] is None else f"{float(cr['width_frozen']):.4f}"
            wr = "—" if cr["width_recal"] is None else f"{float(cr['width_recal']):.4f}"
            lines.append(
                f"| {cr['run_id']} | {cr['method']} | {cr['grid_n']} | {cr['input_family']} "
                f"| {float(cr['target_coverage']):.2f} | {float(cr['coverage_frozen']):.3f} "
                f"| {float(cr['coverage_recal']):.3f} | {wf} | {wr} |"
            )

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main modes: evaluate_run, plot_only, compare_seeds
# ---------------------------------------------------------------------------


def evaluate_run(args: argparse.Namespace) -> Path:
    run_dir = Path(args.run)
    run_args = json.loads((run_dir / "arguments.json").read_text())
    train_manifest = json.loads((run_dir / "manifest.json").read_text())

    pde = str(run_args["pde"]).strip().lower()
    experiment = str(run_args.get("experiment", "default"))
    seed = int(run_args["seed"])
    regime = str(run_args.get("regime", "A"))
    K = int(run_args.get("modes", 12))
    train_grid = int(run_args.get("train_grid", 32))
    phys_grid_n = int(run_args.get("phys_grid_n", train_grid))
    phys_grid_for_bands = phys_grid_n if (regime.upper() == "B" or phys_grid_n > train_grid) else None

    dataset_path = Path(args.data_path) if args.data_path else Path(run_args["dataset_path"])
    dataset = load_part2_dataset(dataset_path)
    solver_floor = _solver_floor_for_dataset(pde, dataset)

    split = args.split
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split: {split!r}")

    # Build input families strictly keeping val and test separate
    eval_families: dict[str, dict[Any, Any]] = {}
    if split == "val":
        eval_families["fixed_bandlimited"] = dataset["val"]
        if dataset.get("val_fine"):
            eval_families["newly_revealed_fine"] = dataset["val_fine"]
    else:
        eval_families["fixed_bandlimited"] = dataset["test"]
        if dataset.get("test_fine"):
            eval_families["newly_revealed_fine"] = dataset["test_fine"]

    available_grids = _available_grids_in_split(eval_families["fixed_bandlimited"])
    if args.grids:
        eval_grids = sorted(int(g) for g in args.grids)
        missing = [g for g in eval_grids if g not in available_grids]
        if missing:
            raise ValueError(f"Requested grids {missing} not present in dataset (available: {available_grids}).")
    else:
        eval_grids = available_grids

    device_str = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    device = torch.device(device_str)

    # Reserve non-overwriting output attempt directory
    eval_root = Path("runs/part2_test_evaluation") if split == "test" else Path("runs/part2_evaluation")
    parent = Path(args.out_dir) if args.out_dir else (eval_root / pde / experiment / f"seed{seed}")
    out_dir = reserve_attempt(parent)
    print(f"[evaluate_part2] Writing {split} evaluation to {out_dir}", flush=True)

    # 1. Stage 0 band measurability gate per (input_family, grid)
    measurability_map: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    grids_cpu = {g: FourierGrid.create(n=g, dtype=torch.float64, device="cpu") for g in eval_grids}
    for fam_name, split_dict in eval_families.items():
        for g in eval_grids:
            u_true = _get_grid_entry(split_dict, g)["u"].to(dtype=torch.float64)
            measurability_map[(fam_name, g)] = _compute_band_measurability_map(
                u_true, grids_cpu[g], K=K, phys_grid_n=phys_grid_for_bands, solver_floor=solver_floor
            )

    # 2. Evaluate every checkpoint in manifest.json across all grids & input families
    runs_list = list(train_manifest.get("runs", []))
    if not runs_list:
        raise ValueError(f"No runs listed in {run_dir / 'manifest.json'}.")

    eval_cache: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
    run_meta_by_id: dict[str, dict[str, Any]] = {}
    band_rows: list[dict[str, Any]] = []
    reliability_out: dict[str, Any] = {}
    modal_cov_out: dict[str, Any] = {}
    conformal_rows: list[dict[str, Any]] = []
    none_pno_ckpt: Path | None = None

    has_cal = bool(args.run_conformal and dataset.get("cal") and train_grid in eval_grids)

    for idx, r_entry in enumerate(runs_list, 1):
        run_id = str(r_entry["run_id"])
        model_family = str(r_entry.get("model_family", run_args.get("model_family", "pno"))).lower()
        arm = str(r_entry["arm"])
        precond = str(r_entry.get("preconditioner", "none" if arm == "none" else "raw_l2"))
        sobolev_s = float(r_entry.get("sobolev_s", 0.0))
        res_mode = str(r_entry.get("residual_mode", "exact"))
        lam_tilde = float(r_entry.get("lambda_tilde", 0.0))
        ckpt_key = "best_checkpoint" if args.checkpoint == "best" else "last_checkpoint"
        ckpt_path = Path(r_entry[ckpt_key])
        if not ckpt_path.is_file():
            # Try relative to run_dir
            alt = run_dir / ckpt_path
            if alt.is_file():
                ckpt_path = alt
            else:
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        if model_family == "pno" and arm == "none" and none_pno_ckpt is None:
            none_pno_ckpt = ckpt_path

        print(f"[{idx}/{len(runs_list)}] Evaluating {run_id} ({model_family}/{arm}/{precond})", flush=True)
        model, _, _ = _load_part2_checkpoint(ckpt_path, device)
        run_meta_by_id[run_id] = {
            "run_id": run_id,
            "model_family": model_family,
            "arm": arm,
            "preconditioner": precond,
            "sobolev_s": sobolev_s,
            "residual_mode": res_mode,
            "lambda_tilde": lam_tilde,
            "regime": regime,
            "checkpoint_path": str(ckpt_path),
        }

        for fam_idx, (fam_name, split_dict) in enumerate(eval_families.items()):
            meas_for_fam = {g: measurability_map[(fam_name, g)] for g in eval_grids}
            res_by_grid = _evaluate_model_across_grids(
                model=model,
                model_family=model_family,
                pde=pde,
                dataset=dataset,
                split_dict=split_dict,
                eval_grids=eval_grids,
                K=K,
                phys_grid_for_bands=phys_grid_for_bands,
                n_draws=args.draws,
                batch_size=args.batch_size,
                eval_seed=args.eval_seed + fam_idx * 100_000,
                device=device,
                measurability_by_grid=meas_for_fam,
                collect_shells_grid=train_grid if (pde == "poisson" and fam_name == "fixed_bandlimited") else None,
            )
            eval_cache[(run_id, fam_name)] = res_by_grid

            for g in eval_grids:
                gres = res_by_grid[g]
                modal_cov_out[f"{run_id}__{fam_name}__N{g}"] = gres["modal_coverage"]

                # Spread-binned reliability on full-field per-input L2 variance vs squared error
                var_pi = gres["field"]["l2_var_per_input"]
                err_pi = gres["field"]["l2_sq_err_raw_per_input"]
                if int(var_pi.numel()) >= 2:
                    n_bins = min(10, max(2, int(var_pi.numel()) // 4))
                    reliability_out[f"{run_id} ({fam_name}, N={g})"] = spread_binned_reliability(
                        var_pi, err_pi, n_bins=n_bins, binning="quantile"
                    )

                for bname, binfo in gres["bands"].items():
                    measurable = bool(meas_for_fam[g][bname]["measurable"])
                    for err_mode, e_key, r_key in (
                        ("corrected", "E_B_corr", "ratio_corr"),
                        ("raw", "E_B_raw", "ratio_raw"),
                    ):
                        rinfo = binfo[r_key]
                        band_rows.append(
                            {
                                "run_id": run_id,
                                "model_family": model_family,
                                "arm": arm,
                                "preconditioner": precond,
                                "sobolev_s": sobolev_s,
                                "residual_mode": res_mode,
                                "regime": regime,
                                "lambda_tilde": lam_tilde,
                                "grid_n": g,
                                "input_family": fam_name,
                                "band": bname,
                                "error_mode": err_mode,
                                "n_draws": gres["n_draws"],
                                "available": bool(binfo["available"]),
                                "measurable": measurable,
                                "E_B": binfo[e_key],
                                "V_B": binfo["V_B"],
                                "r_B": rinfo["r_B"] if measurable else None,
                                "log_r_B": rinfo["log_r_B"] if measurable else None,
                                "abs_log_r_B": rinfo["abs_log_r_B"] if measurable else None,
                                "ratio_status": rinfo["status"] if measurable else "unmeasurable",
                                "truth_power_B": binfo["truth_power_B"],
                                "spurious_power_B": binfo["spurious_power_B"],
                                "nonpos_mode_count": binfo["nonpositive_corrected_mode_count"],
                                "nonpos_band_count": binfo["nonpositive_corrected_band_count"],
                                "rel_l2_err": gres["field"]["mean_rel_l2_err_raw"],
                                "rel_h1_err": gres["field"]["mean_rel_h1_err_raw"],
                                "es_l2": gres["field"]["mean_es_l2"],
                                "es_h1": gres["field"]["mean_es_h1"],
                            }
                        )

        # Conformal resolution transfer on cal -> eval splits
        if has_cal:
            cal_preds = _predict_mean_std_for_conformal(
                model=model,
                pde=pde,
                dataset=dataset,
                split_dict=dataset["cal"],
                eval_grids=eval_grids,
                n_draws=args.draws,
                batch_size=args.batch_size,
                eval_seed=args.eval_seed + 500_000,
                device=device,
            )
            cal_mean_32, cal_std_32, cal_true_32 = cal_preds[train_grid]

            # Fit optional Millard log-linear resolution regression across cal grids
            millard_reg = None
            cal_qs: list[float] = []
            cal_res: list[int] = []
            for g in eval_grids:
                cm_g, _, ct_g = cal_preds[g]
                tmp = compare_millard_transfer(
                    (cal_mean_32, cal_true_32),
                    (cm_g, ct_g),
                    (cm_g, ct_g),
                    alpha=args.conformal_alpha,
                )
                qt = tmp["calibration_target"].q_hat
                if math.isfinite(qt) and qt > 0.0:
                    cal_res.append(g)
                    cal_qs.append(qt)
            if len(cal_res) >= 2:
                millard_reg = fit_millard_resolution_regression(cal_res, cal_qs)

            for fam_name, split_dict in eval_families.items():
                for g in eval_grids:
                    gres = eval_cache[(run_id, fam_name)][g]
                    u_true_ev = _get_grid_entry(split_dict, g)["u"].to(dtype=torch.float64)
                    cm_g, cs_g, ct_g = cal_preds[g]

                    mil = compare_millard_transfer(
                        cal_32=(cal_mean_32, cal_true_32),
                        cal_target=(cm_g, ct_g),
                        test_target=(gres["u_mean"], u_true_ev),
                        alpha=args.conformal_alpha,
                    )
                    reg_cov, reg_q, reg_width = None, None, None
                    if millard_reg is not None:
                        reg_q = millard_reg["predict_quantile"](g)
                        reg_ev = evaluate_millard(gres["u_mean"], u_true_ev, reg_q)
                        reg_cov = reg_ev["coverage"]
                        reg_width = reg_ev["mean_radius_abs"]

                    conformal_rows.append(
                        {
                            "run_id": run_id,
                            "model_family": model_family,
                            "arm": arm,
                            "preconditioner": precond,
                            "lambda_tilde": lam_tilde,
                            "method": "millard",
                            "grid_n": g,
                            "input_family": fam_name,
                            "alpha": args.conformal_alpha,
                            "gamma": None,
                            "target_coverage": mil["target_coverage"],
                            "q_hat_frozen": mil["calibration_frozen_32"].q_hat,
                            "q_hat_recal": mil["calibration_target"].q_hat,
                            "coverage_frozen": mil["eval_frozen_32"]["coverage"],
                            "coverage_recal": mil["eval_recalibrated"]["coverage"],
                            "width_frozen": mil["eval_frozen_32"]["mean_radius_abs"],
                            "width_recal": mil["eval_recalibrated"]["mean_radius_abs"],
                            "coverage_diff": mil["coverage_diff_frozen_minus_recal"],
                            "width_ratio": mil["mean_radius_abs_ratio_frozen_over_recal"],
                            "millard_reg_q_hat": reg_q,
                            "millard_reg_coverage": reg_cov,
                            "millard_reg_width": reg_width,
                            "millard_reg_slope": millard_reg["slope"] if millard_reg is not None else None,
                            "millard_reg_r2": millard_reg["r_squared"] if millard_reg is not None else None,
                        }
                    )

                    # Stent-Boulle in scaled units -> sigma_u_scaled = 1.0, floor = floor_rel * 1.0
                    sb = compare_stent_boulle_transfer(
                        cal_32=(cal_mean_32, cal_std_32, cal_true_32),
                        cal_target=(cm_g, cs_g, ct_g),
                        test_target=(gres["u_mean"], gres["u_std"], u_true_ev),
                        sigma_u=1.0,
                        alpha=args.conformal_alpha,
                        gamma=args.conformal_gamma,
                        floor_rel=args.conformal_floor_rel,
                    )
                    conformal_rows.append(
                        {
                            "run_id": run_id,
                            "model_family": model_family,
                            "arm": arm,
                            "preconditioner": precond,
                            "lambda_tilde": lam_tilde,
                            "method": "stent_boulle",
                            "grid_n": g,
                            "input_family": fam_name,
                            "alpha": args.conformal_alpha,
                            "gamma": args.conformal_gamma,
                            "target_coverage": sb["target_coverage"],
                            "q_hat_frozen": sb["calibration_frozen_32"].q_hat,
                            "q_hat_recal": sb["calibration_target"].q_hat,
                            "coverage_frozen": sb["eval_frozen_32"]["coverage"],
                            "coverage_recal": sb["eval_recalibrated"]["coverage"],
                            "width_frozen": sb["eval_frozen_32"]["mean_band_width"],
                            "width_recal": sb["eval_recalibrated"]["mean_band_width"],
                            "coverage_diff": sb["coverage_diff_frozen_minus_recal"],
                            "width_ratio": sb["band_width_ratio_frozen_over_recal"],
                            "millard_reg_q_hat": None,
                            "millard_reg_coverage": None,
                            "millard_reg_width": None,
                            "millard_reg_slope": None,
                            "millard_reg_r2": None,
                        }
                    )

    # 3. Paired bootstrap contrasts vs. matched no-physics baseline (per model_family)
    baseline_by_family: dict[str, str] = {}
    for run_id, rmeta in run_meta_by_id.items():
        if rmeta["arm"] == "none" and rmeta["model_family"] not in baseline_by_family:
            baseline_by_family[rmeta["model_family"]] = run_id

    contrast_rows: list[dict[str, Any]] = []
    for run_id, rmeta in run_meta_by_id.items():
        if rmeta["arm"] == "none":
            continue
        base_id = baseline_by_family.get(rmeta["model_family"])
        if base_id is None:
            continue
        error_modes = ("corrected", "raw") if rmeta["model_family"] == "deep_ensemble" else ("corrected",)
        for fam_idx, fam_name in enumerate(eval_families):
            boot_seed = DEFAULT_BOOTSTRAP_SEED + seed * 100 + fam_idx
            for g in eval_grids:
                base_g = eval_cache[(base_id, fam_name)][g]
                phys_g = eval_cache[(run_id, fam_name)][g]
                for bname in phys_g["bands"]:
                    if not phys_g["bands"][bname]["available"]:
                        continue
                    measurable = bool(measurability_map[(fam_name, g)][bname]["measurable"])
                    for err_mode in error_modes:
                        ekey = "E_B_corr_per_input" if err_mode == "corrected" else "E_B_raw_per_input"
                        base_pi = {"E": base_g["bands"][bname][ekey], "V": base_g["bands"][bname]["V_B_per_input"]}
                        phys_pi = {"E": phys_g["bands"][bname][ekey], "V": phys_g["bands"][bname]["V_B_per_input"]}
                        boot = paired_bootstrap_band_comparison(
                            base_pi,
                            phys_pi,
                            n_boot=args.n_boot,
                            seed=boot_seed,
                            measurable=measurable,
                        )
                        iv = boot["intervals"]
                        fr = boot["bootstrap_classification_fractions"]
                        contrast_rows.append(
                            {
                                "run_id": run_id,
                                "baseline_run_id": base_id,
                                "model_family": rmeta["model_family"],
                                "arm": rmeta["arm"],
                                "preconditioner": rmeta["preconditioner"],
                                "sobolev_s": rmeta["sobolev_s"],
                                "residual_mode": rmeta["residual_mode"],
                                "regime": rmeta["regime"],
                                "lambda_tilde": rmeta["lambda_tilde"],
                                "grid_n": g,
                                "input_family": fam_name,
                                "band": bname,
                                "error_mode": err_mode,
                                "measurable": measurable,
                                "r0": iv["r0"]["estimate"],
                                "r0_low": iv["r0"]["low"],
                                "r0_high": iv["r0"]["high"],
                                "r_lam": iv["r_lam"]["estimate"],
                                "r_lam_low": iv["r_lam"]["low"],
                                "r_lam_high": iv["r_lam"]["high"],
                                "dlog_E": iv["dlog_E"]["estimate"],
                                "dlog_E_low": iv["dlog_E"]["low"],
                                "dlog_E_high": iv["dlog_E"]["high"],
                                "dlog_V": iv["dlog_V"]["estimate"],
                                "dlog_V_low": iv["dlog_V"]["low"],
                                "dlog_V_high": iv["dlog_V"]["high"],
                                "dlog_r": iv["dlog_r"]["estimate"],
                                "dlog_r_low": iv["dlog_r"]["low"],
                                "dlog_r_high": iv["dlog_r"]["high"],
                                "delta_abs_log_r": iv["delta_abs_log_r"]["estimate"],
                                "delta_abs_log_r_low": iv["delta_abs_log_r"]["low"],
                                "delta_abs_log_r_high": iv["delta_abs_log_r"]["high"],
                                "point_classification": boot["point"]["classification"],
                                "decision": boot["decision"],
                                "frac_net_harmful": fr["net_harmful_overconfidence"],
                                "frac_overshoot_improving": fr["overshoot_improving"],
                                "frac_improved": fr["improved_calibration"],
                                "frac_other_worsened": fr["other_worsened"],
                                "frac_undefined": fr["undefined"],
                            }
                        )

    # 4. Post-hoc LLLA when requested and a `none` PNO checkpoint exists
    llla_rows: list[dict[str, Any]] = []
    llla_diag: dict[str, Any] | None = None
    fig1_data: dict[str, Any] = {}
    if args.run_llla and none_pno_ckpt is not None:
        print("[evaluate_part2] Running post-hoc Proposition 3 LLLA...", flush=True)
        llla_rows, llla_diag, fig1_llla = _run_posthoc_llla(
            none_pno_ckpt_path=none_pno_ckpt,
            pde=pde,
            run_args=run_args,
            dataset=dataset,
            eval_families=eval_families,
            eval_grids=eval_grids,
            K=K,
            phys_grid_for_bands=phys_grid_for_bands,
            measurability_map=measurability_map,
            lambdas_raw=args.llla_lambdas,
            batch_size=args.batch_size,
            device=device,
        )
        fig1_data.update(fig1_llla)

    # Add empirical PNO shell ratios and three-way Poisson runs (if present) to fig1_data
    if pde == "poisson" and "pno" in baseline_by_family:
        base_pno_id = baseline_by_family["pno"]
        base_shells = eval_cache[(base_pno_id, "fixed_bandlimited")][train_grid].get("shells")
        if base_shells is not None:
            v0 = np.asarray(base_shells["V_k"], dtype=float)
            sh = base_shells["shells"]
            fig1_data.setdefault("shells", sh)
            pno_ratios: list[dict[str, Any]] = []
            for rid, rmeta in run_meta_by_id.items():
                if rmeta["model_family"] != "pno" or rmeta["arm"] == "none":
                    continue
                sh_info = eval_cache[(rid, "fixed_bandlimited")][train_grid].get("shells")
                if sh_info is None:
                    continue
                v_l = np.asarray(sh_info["V_k"], dtype=float)
                rat = np.where(v0 > 1e-30, v_l / np.where(v0 > 1e-30, v0, 1.0), np.nan)
                pno_ratios.append(
                    {
                        "label": f"PNO {rmeta['arm']} ({rmeta['preconditioner']}, {rmeta['residual_mode']})",
                        "shells": sh,
                        "ratio": rat.tolist(),
                        "preconditioner": rmeta["preconditioner"],
                    }
                )
                if rmeta["residual_mode"] in ("exact", "target_shifted", "fd5"):
                    fig1_data.setdefault("three_way", {})[rmeta["residual_mode"]] = {
                        "shells": sh,
                        "E_k": sh_info["E_k_raw"],
                        "V_k": sh_info["V_k"],
                    }
            if pno_ratios:
                fig1_data["pno_ratios"] = pno_ratios
            fig1_data["title_suffix"] = f"seed {seed} · {split}"

    # 5. Write all artifacts
    manifest = {
        "pde": pde,
        "experiment": experiment,
        "seed": seed,
        "split": split,
        "regime": regime,
        "run": str(run_dir),
        "dataset_path": str(dataset_path),
        "checkpoint": args.checkpoint,
        "draws": int(args.draws),
        "eval_grids": eval_grids,
        "input_families": list(eval_families.keys()),
        "n_boot": int(args.n_boot),
        "eval_seed": int(args.eval_seed),
        "device": str(device),
        "llla_ran": bool(llla_diag is not None),
        "conformal_ran": bool(conformal_rows),
        "measurability": {f"{fam}__N{g}": val for (fam, g), val in measurability_map.items()},
    }

    _write_json(out_dir / "manifest.json", manifest)
    _write_csv(out_dir / "band_metrics.csv", band_rows)
    _write_csv(out_dir / "contrasts.csv", contrast_rows)
    if llla_rows:
        _write_csv(out_dir / "llla_metrics.csv", llla_rows)
    if llla_diag is not None:
        _write_json(out_dir / "llla_diagnostics.json", llla_diag)
    if conformal_rows:
        _write_csv(out_dir / "conformal.csv", conformal_rows)
    _write_json(out_dir / "reliability.json", reliability_out)
    _write_json(out_dir / "modal_coverage.json", modal_cov_out)
    if fig1_data:
        _write_json(out_dir / "fig1_data.json", fig1_data)

    _write_eval_summary(out_dir, manifest, band_rows, contrast_rows, llla_diag, conformal_rows)

    # 6. Generate figures
    report_data = {
        "fig1_data": fig1_data if fig1_data else None,
        "fig2_rows": _build_fig2_rows(band_rows, llla_rows, target_grid=train_grid),
        "band_rows": band_rows,
        "contrast_rows": contrast_rows,
        "reliability_data": reliability_out,
        "conformal_rows": conformal_rows,
        "title_suffix": f"{pde} · {experiment} · seed {seed} · {split}",
    }
    figs = generate_all_part2_figures(
        report_data,
        out_dir / "figures",
        part1_csv=Path(args.part1_csv) if args.part1_csv else None,
    )
    print(f"[evaluate_part2] Generated figures: {list(figs.keys())}", flush=True)
    return out_dir


def plot_only_mode(args: argparse.Namespace) -> Path:
    eval_dir = Path(args.plot_only)
    manifest = json.loads((eval_dir / "manifest.json").read_text())
    band_rows = _read_csv(eval_dir / "band_metrics.csv")
    contrast_rows = _read_csv(eval_dir / "contrasts.csv")
    llla_rows = _read_csv(eval_dir / "llla_metrics.csv")
    conformal_rows = _read_csv(eval_dir / "conformal.csv")
    reliability_path = eval_dir / "reliability.json"
    reliability_data = json.loads(reliability_path.read_text()) if reliability_path.is_file() else {}
    fig1_path = eval_dir / "fig1_data.json"
    fig1_data = json.loads(fig1_path.read_text()) if fig1_path.is_file() else None
    ctrl_path = eval_dir / "control_data.json"
    control_data = json.loads(ctrl_path.read_text()) if ctrl_path.is_file() else {}

    train_grid = int(manifest.get("eval_grids", [32])[0])
    report_data = {
        "fig1_data": fig1_data,
        "fig2_rows": _build_fig2_rows(band_rows, llla_rows, target_grid=train_grid),
        "band_rows": band_rows,
        "contrast_rows": contrast_rows,
        "reliability_data": reliability_data,
        "conformal_rows": conformal_rows,
        "control_data": control_data,
        "title_suffix": f"{manifest['pde']} · {manifest['experiment']} · seed {manifest['seed']} · {manifest['split']}",
    }
    fig_dir = Path(args.out_dir) if args.out_dir else (eval_dir / "figures")
    figs = generate_all_part2_figures(
        report_data,
        fig_dir,
        part1_csv=Path(args.part1_csv) if args.part1_csv else None,
    )
    print(f"[evaluate_part2] Regenerated figures in {fig_dir}: {list(figs.keys())}", flush=True)
    return fig_dir


def _aggregate_table_across_seeds(
    seed_dirs: dict[int, Path],
    filename: str,
    group_keys: tuple[str, ...],
    metric_keys: tuple[str, ...],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for seed, path in sorted(seed_dirs.items()):
        rows = _read_csv(path / filename)
        for r in rows:
            gkey = tuple(str(r.get(k, "")) for k in group_keys)
            rec: dict[str, Any] = {"_seed": seed}
            for mk in metric_keys:
                raw = r.get(mk, "")
                if raw not in ("", None):
                    try:
                        rec[mk] = float(raw)
                    except ValueError:
                        rec[mk] = None
                else:
                    rec[mk] = None
            grouped[gkey].append(rec)

    out_rows: list[dict[str, Any]] = []
    for gkey, recs in sorted(grouped.items()):
        summary = summarize_across_seeds(recs, keys=metric_keys)
        row: dict[str, Any] = dict(zip(group_keys, gkey, strict=True))
        row["n_seeds"] = summary["n_seeds"]
        for mk in metric_keys:
            ms = summary["metrics"][mk]
            row[f"{mk}_mean"] = ms["mean"]
            row[f"{mk}_sd"] = ms["sd"]
            row[f"{mk}_n_valid"] = ms["n_valid"]
        out_rows.append(row)
    return out_rows


def compare_seeds_mode(args: argparse.Namespace) -> Path:
    eval_dirs = [Path(p) for p in args.compare]
    if len(eval_dirs) < 2:
        raise ValueError("Between-seed comparison requires at least two evaluation directories.")

    seed_dirs: dict[int, Path] = {}
    ref_split: str | None = None
    ref_pde: str | None = None
    ref_exp: str | None = None

    for p in eval_dirs:
        manifest_path = p / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in {p}")
        m = json.loads(manifest_path.read_text())
        sp = str(m["split"])
        pde = str(m["pde"])
        exp = str(m["experiment"])
        seed = int(m["seed"])
        if sp not in VALID_SPLITS:
            raise ValueError(f"Unsupported split in {p}: {sp!r}")
        if ref_split is None:
            ref_split, ref_pde, ref_exp = sp, pde, exp
        else:
            if sp != ref_split:
                raise ValueError(f"Cannot mix val and test reports ({ref_split} vs {sp}).")
            if pde != ref_pde:
                raise ValueError(f"Cannot mix different PDEs ({ref_pde} vs {pde}).")
            if exp != ref_exp:
                raise ValueError(f"Cannot mix different experiments ({ref_exp} vs {exp}).")
        if seed in seed_dirs:
            raise ValueError(f"Duplicate training seed {seed} in --compare inputs.")
        seed_dirs[seed] = p

    assert ref_split is not None and ref_pde is not None and ref_exp is not None
    base_root = Path("runs/part2_test_evaluation") if ref_split == "test" else Path("runs/part2_evaluation")
    parent = Path(args.out_dir) if args.out_dir else (base_root / "between_seeds")
    out_dir = reserve_attempt(parent)

    band_agg = _aggregate_table_across_seeds(
        seed_dirs,
        "band_metrics.csv",
        ("model_family", "arm", "preconditioner", "residual_mode", "lambda_tilde", "grid_n", "input_family", "band", "error_mode"),
        ("E_B", "V_B", "r_B", "log_r_B", "abs_log_r_B", "rel_l2_err", "rel_h1_err", "es_l2", "es_h1"),
    )
    contrast_agg = _aggregate_table_across_seeds(
        seed_dirs,
        "contrasts.csv",
        ("model_family", "arm", "preconditioner", "residual_mode", "lambda_tilde", "grid_n", "input_family", "band", "error_mode"),
        ("dlog_E", "dlog_V", "dlog_r", "delta_abs_log_r", "r0", "r_lam"),
    )
    llla_agg = _aggregate_table_across_seeds(
        seed_dirs,
        "llla_metrics.csv",
        ("preconditioner", "sobolev_s", "lambda_tilde", "grid_n", "input_family", "band"),
        ("E_B", "V_B", "r_B", "log_r_B", "abs_log_r_B", "rel_l2_err", "rel_h1_err"),
    )
    conformal_agg = _aggregate_table_across_seeds(
        seed_dirs,
        "conformal.csv",
        ("model_family", "arm", "preconditioner", "lambda_tilde", "method", "grid_n", "input_family"),
        ("coverage_frozen", "coverage_recal", "width_frozen", "width_recal", "coverage_diff"),
    )

    _write_csv(out_dir / "between_seeds_band_metrics.csv", band_agg)
    _write_csv(out_dir / "between_seeds_contrasts.csv", contrast_agg)
    if llla_agg:
        _write_csv(out_dir / "between_seeds_llla.csv", llla_agg)
    if conformal_agg:
        _write_csv(out_dir / "between_seeds_conformal.csv", conformal_agg)

    _write_json(
        out_dir / "sources.json",
        {
            "pde": ref_pde,
            "experiment": ref_exp,
            "split": ref_split,
            "seeds": {str(s): str(p) for s, p in sorted(seed_dirs.items())},
            "note": "Between-seed mean and sample SD (ddof=1) across independent training seeds, separate from within-seed paired bootstrap intervals.",
        },
    )
    summary_lines = [
        f"# Part II Between-Seed Comparison ({ref_pde} / {ref_exp} · {ref_split})",
        "",
        f"Combined {len(seed_dirs)} independent seeds: `{sorted(seed_dirs.keys())}`.",
        "Reports descriptive mean and sample SD (`ddof=1`) across seeds (distinct from within-seed paired bootstrap intervals).",
        "",
        f"- Band metric groups: `{len(band_agg)}` (`between_seeds_band_metrics.csv`)",
        f"- Contrast groups: `{len(contrast_agg)}` (`between_seeds_contrasts.csv`)",
        f"- LLLA groups: `{len(llla_agg)}`",
        f"- Conformal groups: `{len(conformal_agg)}`",
    ]
    (out_dir / "summary.md").write_text("\n".join(summary_lines) + "\n")
    print(f"[evaluate_part2] Between-seed comparison saved in {out_dir}", flush=True)
    return out_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path, help="Part II training attempt directory containing arguments.json & manifest.json.")
    mode.add_argument("--plot-only", type=Path, help="Existing Part II evaluation attempt directory to regenerate figures from cached CSVs/JSONs.")
    mode.add_argument("--compare", type=Path, nargs="+", help="Two or more completed Part II evaluation attempt directories to aggregate across seeds.")

    parser.add_argument("--split", choices=VALID_SPLITS, default="val", help="Dataset split to evaluate (default: val; explicit --split test for held-out test).")
    parser.add_argument("--grids", type=int, nargs="+", default=None, help="Evaluation grid sizes (default: all grids present in the dataset).")
    parser.add_argument("--draws", type=int, default=64, help="Evaluation draw count M for PNO / MC-dropout (default: 64).")
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best", help="Which checkpoint to score (default: best).")
    parser.add_argument("--n-boot", type=int, default=2000, help="Paired bootstrap resamples over whole input families (default: 2000).")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for chunked inference (default: 8).")
    parser.add_argument("--eval-seed", type=int, default=DEFAULT_EVAL_SEED, help="RNG seed for coupled latent draws (default: 202603).")
    parser.add_argument("--data-path", type=Path, default=None, help="Override dataset path recorded in arguments.json.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Override output parent directory (or target figure directory for --plot-only).")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Inference device (default: auto).")

    llla_grp = parser.add_mutually_exclusive_group()
    llla_grp.add_argument("--run-llla", dest="run_llla", action="store_true", default=True, help="Enable post-hoc Proposition 3 LLLA when a none PNO checkpoint exists (default).")
    llla_grp.add_argument("--no-llla", dest="run_llla", action="store_false", help="Disable post-hoc LLLA.")
    parser.add_argument("--llla-lambdas", type=float, nargs="+", default=None, help="Optional raw lambda sweep values for LLLA.")

    conf_grp = parser.add_mutually_exclusive_group()
    conf_grp.add_argument("--run-conformal", dest="run_conformal", action="store_true", default=True, help="Enable Millard & Stent-Boulle conformal transfer when cal split exists (default).")
    conf_grp.add_argument("--no-conformal", dest="run_conformal", action="store_false", help="Disable post-hoc conformal transfer.")
    parser.add_argument("--conformal-alpha", type=float, default=0.10, help="Conformal miscoverage alpha (default: 0.10).")
    parser.add_argument("--conformal-gamma", type=float, default=0.10, help="Stent-Boulle spatial miscoverage gamma (default: 0.10).")
    parser.add_argument("--conformal-floor-rel", type=float, default=1e-3, help="Stent-Boulle relative variance floor eps / sigma_u (default: 1e-3).")

    parser.add_argument("--part1-csv", type=Path, default=None, help="Optional path to Part I between_seeds.csv for Figure 4 hidden-forcing panel.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("--draws must be >= 2")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.n_boot < 1:
        parser.error("--n-boot must be >= 1")

    if args.plot_only:
        plot_only_mode(args)
    elif args.compare:
        compare_seeds_mode(args)
    else:
        evaluate_run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
