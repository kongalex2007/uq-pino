"""Paired validation of Setting 2 checkpoints. One observation is an input family."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from uq_pino.data import batch_indices
from uq_pino.fourier import FourierGrid, project_hidden_pairs, rfft2_norm, spatial_l2_norm
from uq_pino.losses import combined_energy_score, compute_T_diagnostics
from uq_pino.models import LatentFNO, LinearFourierOperator
from uq_pino.poisson import PoissonSetting2


def family_scores(draws, labels, grid):
    """Score each completion, computing the unordered draw-pair sum just once."""
    first = combined_energy_score(draws, labels[:, 0], grid)
    # Only the forecast-to-label distances depend on the completion.
    field = spatial_l2_norm(draws[:, :, None] - labels[:, None]).mean(dim=1)
    pred_pairs = project_hidden_pairs(rfft2_norm(draws), grid)
    true_pairs = project_hidden_pairs(rfft2_norm(labels), grid)
    pair = torch.linalg.vector_norm(pred_pairs[:, :, None] - true_pairs[:, None], dim=-1)
    pair = pair.sum(dim=-1).mean(dim=1)
    return (first.field[:, None] + (field - field[:, :1]),
            first.pair_sum[:, None] + (pair - pair[:, :1]))


def family_metrics(draws, labels, mean, grid, v_star, t_star):
    """Keep the input dimension. All squared errors of MC means retain the signed correction."""
    field, pair = family_scores(draws, labels, grid)
    diag = compute_T_diagnostics(draws, grid)
    pred = rfft2_norm(draws).mean(dim=1)
    var = diag.v_hat_k
    correction = var / draws.shape[1]
    mean_sq = (pred - rfft2_norm(mean)).abs().square() - correction
    error = (pred[:, None] - rfft2_norm(labels)).abs().square().mean(dim=1) - correction
    w = grid.hermitian_weights
    h, o, pos = grid.mask_H, grid.mask_O, grid.mask_H_pos

    def power(x):
        return (x * w).sum(dim=(-2, -1))

    return {
        "t_h": diag.T_H / t_star,
        "t_hc": diag.T_H_comp / t_star,
        "t_observed": power(var * o * grid.xi_4) / t_star,
        "mean_residual_observed": power(mean_sq * o * grid.xi_4) / t_star,
        "mean_sq_observed": power(mean_sq * o),
        "mean_sq_hidden": power(mean_sq * h),
        "mean_sq_field": power(mean_sq),
        "error_hidden": power(error * h),
        "error_field": power(error),
        "spread_hidden": diag.hidden_l2_var,
        "spread_field": power(var),
        "r_l2": diag.hidden_l2_var / power(v_star * h),
        "field_score": field.mean(dim=1),
        "pair_score": pair.mean(dim=1),
        "scores_by_completion": field + pair,
        "mode_variance_ratio": var[:, pos] / v_star[pos],
        "mode_mean_sq": mean_sq[:, pos],
    }


@torch.inference_mode()
def evaluate_checkpoint(
    path: Path, val: dict, setting: PoissonSetting2, sigma: float,
    device: str, seed: int, draws: int, batch_size: int,
) -> dict[str, np.ndarray]:
    """Use common random numbers in dataset order across all arms of one architecture."""
    cfg = json.loads((path.parent / "config.json").read_text())
    grid = FourierGrid.create(n=setting.grid.n, dtype=torch.float32, device=device)
    if cfg["model_name"] == "linear":
        model = LinearFourierOperator(grid, setting.s_hid, sigma)
    elif cfg["model_name"] == "fno":
        model = LatentFNO(grid, **{key: cfg[key] for key in (
            "width", "n_layers", "modes", "proj_width", "latent_rms", "f_channel_rms"
        )})
    else:
        raise ValueError(f"Unknown model in {path}")
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
    model.eval()
    generator = torch.Generator(device=grid.device).manual_seed(seed)
    batches = []
    # Double precision diagnostics on CPU, regardless of the inference device.
    for idx in batch_indices(len(val["f_obs"]), batch_size):
        forcing = val["f_obs"][idx].to(device=device, dtype=grid.dtype)
        predictions = model.sample(forcing, draws, grid, generator)
        batch = family_metrics(
            predictions.cpu().double(), val["u"][idx], val["m_star"][idx], setting.grid,
            setting.V_hid_grid / sigma**2, setting.T_star_unscaled / sigma**2,
        )
        batches.append(batch)
    arrays = {k: torch.cat([b[k] for b in batches]).numpy() for k in batches[0]}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError(f"Non-finite predictions or metrics in {path}")
    return arrays


BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 81_001
PRIMARY_MARGIN = 0.02
SENSITIVITY_MARGINS = (0.01, 0.05)
CONTROLS = ("unbiased_mean", "observed_sample")
ORDER = ("full_sample", "mean_4", "mean_16", "unbiased_mean")


def bootstrap_weights(n: int, seed: int, repeats: int = BOOTSTRAPS) -> np.ndarray:
    """Row zero gives the point estimate. Other rows are family multiplicities / n."""
    if n < 2 or repeats < 1:
        raise ValueError("Need at least two families and one bootstrap resample.")
    indices = np.random.default_rng(seed).integers(n, size=(repeats, n))
    counts = np.ones((repeats + 1, n), dtype=np.float64)
    for row, sample in zip(counts[1:], indices, strict=True):
        row[:] = np.bincount(sample, minlength=n)
    return counts / n


def ratio(numerator, denominator):
    """Do not silently remove resamples with undefined ratios."""
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=float),
                     where=denominator > 0)


def interval(samples: np.ndarray) -> dict:
    """Keep the estimate but omit both endpoints if any resample is undefined."""
    point = float(samples[0]) if np.isfinite(samples[0]) else None
    low, high = (np.percentile(samples[1:], [2.5, 97.5]) if np.isfinite(samples).all()
                 else (None, None))
    return {"estimate": point, "low": low, "high": high}


def decision(low, high, margin=PRIMARY_MARGIN):
    if low is None or high is None or not np.isfinite([low, high]).all():
        return "inconclusive"
    if -margin < low <= high < margin:
        return "equivalent"
    if high < -margin:
        return "suppressed"
    if low > margin:
        return "inflated"
    return "inconclusive"


def arm_statistics(arrays, weights):
    """Bootstrap scalars together. Recompute nonlinear quantities for each resample."""
    names = [name for name, values in arrays.items() if values.ndim == 1]
    samples = weights @ np.column_stack([arrays[name] for name in names])
    stats = dict(zip(names, samples.T, strict=True))
    stats["t_total"] = stats["t_h"] + stats["t_hc"]
    stats["t_other"] = stats["t_hc"] - stats["t_observed"]
    stats["energy"] = stats["field_score"] + stats["pair_score"]
    for band in ("hidden", "field"):
        stats[f"error_to_spread_{band}"] = ratio(stats[f"error_{band}"], stats[f"spread_{band}"])
    return stats


def paired_statistics(arms, baseline_passed):
    """For one model, label policy and checkpoint, compare synchronized resamples."""
    contrasts, controls = [], []
    comparisons = [(name, "none") for name in arms if name != "none"]
    # Include the masked vs full comparison and both finite means vs unbiased.
    comparisons.extend(combinations((*ORDER, "observed_sample"), 2))
    for name, reference in comparisons:
        left, right = arms[name], arms[reference]
        for metric, samples in left.items():
            contrasts.append({"arm": name, "reference": reference, "metric": metric,
                              **interval(samples - right[metric])})
        relative = interval(ratio(left["t_h"] - right["t_h"], right["t_h"]))
        contrasts.append({"arm": name, "reference": reference, "metric": "relative_t_h", **relative})
        if name in CONTROLS and reference == "none":
            for margin in (PRIMARY_MARGIN, *SENSITIVITY_MARGINS):
                result = decision(relative["low"], relative["high"], margin)
                controls.append({"arm": name, **relative, "margin": margin,
                                 "primary_margin": margin == PRIMARY_MARGIN,
                                 "baseline_passed": baseline_passed,
                                 "decision": result if baseline_passed else "inconclusive"})
    return contrasts, controls


def modal_statistics(arrays, weights, setting, sigma):
    """Pointwise intervals for independent Fourier representatives in mask order."""
    grid = setting.grid
    mask = grid.mask_H_pos
    truth = setting.V_hid_grid[mask].numpy() / sigma**2
    kx = grid.KX[mask].numpy().astype(int)
    ky = grid.KY[mask].numpy().astype(int)
    columns = {"kx": kx, "ky": ky, "v_star": truth}
    for name in ("mode_variance_ratio", "mode_mean_sq"):
        samples = weights @ arrays[name]
        columns[name] = samples[0]
        columns[name + "_low"], columns[name + "_high"] = np.percentile(
            samples[1:], [2.5, 97.5], axis=0
        )
    columns["mode_mean_sq_over_truth"] = columns["mode_mean_sq"] / truth
    return [dict(zip(columns, row, strict=True)) for row in zip(*columns.values(), strict=True)]
