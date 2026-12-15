"""Validation recovery gates for the no-physics baseline.

Per hidden mode, |log(E v_hat_k / V_k^*)| <= 0.4 and the debiased conditional-mean
energy E|m_hat_k|^2 stays within 0.1 V_k^*. On the hidden band, |log(T_H / T_*)| <= 0.10
and the spurious complement stays within 0.05 T_*. Squared conditional means use
|U_bar_k|^2 - v_hat_k / D and keep negative values.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch

from uq_pino.data import batch_indices
from uq_pino.fourier import FourierGrid, rfft2_norm, spatial_l2_norm
from uq_pino.losses import (
    combined_energy_score,
    compute_T_diagnostics,
    physics_loss_full_sample,
    physics_loss_unbiased_mean,
    poisson_residual_hat,
)
from uq_pino.models import make_generator

PER_MODE_LOG_VAR = 0.4
PER_MODE_MEAN_SQ = 0.1
AGGREGATE_LOG_T = 0.10
SPURIOUS_CAP = 0.05


@dataclass
class EvalResult:
    n_inputs: int
    n_draws: int
    energy: float | None
    field: float | None
    pair_sum: float | None
    mean_rel_l2: float
    sample_physics: float
    unbiased_physics: float
    unbiased_neg_rate: float
    t_h: float
    t_hc: float
    t_total: float
    r_l2: float
    mean_v: torch.Tensor
    mean_sq: torch.Tensor
    t_h_per: torch.Tensor
    t_hc_per: torch.Tensor


@dataclass
class GateReport:
    per_mode_pass: bool
    aggregate_pass: bool
    passed: bool
    n_hidden_modes: int
    n_fail_log_var: int
    n_fail_mean: int
    n_fail_either: int
    max_abs_log_var_ratio: float
    max_mean_sq_over_v: float
    hidden_var_ratio_mean: float
    t_h_over_t_star: float
    log_t_h_ratio: float
    t_hc_over_t_star: float
    r_l2: float
    mean_rel_l2: float
    failing_modes: list[dict[str, Any]]


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    grid: FourierGrid,
    f_obs: torch.Tensor,
    m_star: torch.Tensor,
    y: torch.Tensor | None,
    v_star: torch.Tensor,
    t_star: float,
    n_draws: int,
    batch_size: int,
    seed: int,
) -> EvalResult:
    """Evaluate conditional moments on a fixed split. v_star is the scaled hidden variance grid."""
    if n_draws < 2:
        raise ValueError(f"Evaluation needs at least 2 draws, got {n_draws}.")
    if f_obs.shape[0] != m_star.shape[0]:
        raise ValueError("f_obs and m_star must have the same number of inputs.")
    model.check_grid(grid)
    model.eval()
    v_star = v_star.to(device=grid.device, dtype=grid.dtype)
    generator = make_generator(grid.device, seed)
    n_inputs = int(f_obs.shape[0])
    sum_v = torch.zeros((grid.n, grid.n // 2 + 1), dtype=grid.dtype, device=grid.device)
    sum_sq = torch.zeros_like(sum_v)
    t_h_per = torch.empty(n_inputs, dtype=torch.float64)
    t_hc_per = torch.empty(n_inputs, dtype=torch.float64)
    sum_rel = 0.0
    sum_energy = 0.0
    sum_field = 0.0
    sum_pair = 0.0
    sum_sample = 0.0
    sum_unbiased = 0.0
    neg_unbiased = 0.0
    saw_target = y is not None

    for index in batch_indices(n_inputs, batch_size, shuffle=False):
        f_batch = f_obs[index].to(device=grid.device, dtype=grid.dtype)
        m_batch = m_star[index].to(device=grid.device, dtype=grid.dtype)
        predictions = model.sample(f_batch, n_draws, grid, generator)
        diag = compute_T_diagnostics(predictions, grid)
        mean_hat = rfft2_norm(predictions).mean(dim=1)
        mean_hat = mean_hat - rfft2_norm(m_batch) * grid.mask_O
        debiased = mean_hat.real.pow(2) + mean_hat.imag.pow(2) - diag.v_hat_k / n_draws
        sum_v = sum_v + diag.v_hat_k.sum(dim=0)
        sum_sq = sum_sq + debiased.sum(dim=0)
        t_h_per[index] = diag.T_H.detach().double().cpu()
        t_hc_per[index] = diag.T_H_comp.detach().double().cpu()
        relative = spatial_l2_norm(predictions.mean(dim=1) - m_batch) / spatial_l2_norm(m_batch).clamp_min(1e-12)
        sum_rel += float(relative.sum().item())
        residual = poisson_residual_hat(predictions, f_batch, grid)
        sample_phys = physics_loss_full_sample(residual, grid)
        unbiased_phys = physics_loss_unbiased_mean(residual, grid)
        sum_sample += float(sample_phys.sum().item())
        sum_unbiased += float(unbiased_phys.sum().item())
        neg_unbiased += float((unbiased_phys < 0).sum().item())
        if y is not None:
            y_batch = y[index].to(device=grid.device, dtype=grid.dtype)
            score = combined_energy_score(predictions, y_batch, grid)
            sum_energy += float(score.total.sum().item())
            sum_field += float(score.field.sum().item())
            sum_pair += float(score.pair_sum.sum().item())

    mean_v = (sum_v / n_inputs).detach().cpu()
    mean_sq = (sum_sq / n_inputs).detach().cpu()
    weights = grid.hermitian_weights.detach().cpu().to(dtype=mean_v.dtype)
    # Aggregate variances use the full Hermitian-weighted spectrum.
    hidden = grid.mask_H.detach().cpu()
    v_cpu = v_star.detach().cpu().to(dtype=mean_v.dtype)
    hidden_var = float((weights * mean_v * hidden).sum().item())
    hidden_truth = float((weights * v_cpu * hidden).sum().item())
    xi4 = grid.xi_4.detach().cpu().to(dtype=mean_v.dtype)
    t_h = float((weights * xi4 * mean_v * hidden).sum().item())
    t_hc = float((weights * xi4 * mean_v * (~hidden)).sum().item())
    return EvalResult(
        n_inputs=n_inputs,
        n_draws=n_draws,
        energy=None if not saw_target else sum_energy / n_inputs,
        field=None if not saw_target else sum_field / n_inputs,
        pair_sum=None if not saw_target else sum_pair / n_inputs,
        mean_rel_l2=sum_rel / n_inputs,
        sample_physics=sum_sample / n_inputs,
        unbiased_physics=sum_unbiased / n_inputs,
        unbiased_neg_rate=neg_unbiased / n_inputs,
        t_h=t_h,
        t_hc=t_hc,
        t_total=t_h + t_hc,
        r_l2=hidden_var / hidden_truth,
        mean_v=mean_v,
        mean_sq=mean_sq,
        t_h_per=t_h_per,
        t_hc_per=t_hc_per,
    )


def apply_recovery_gates(
    result: EvalResult,
    grid: FourierGrid,
    v_star: torch.Tensor,
    t_star: float,
) -> GateReport:
    """Apply the two-tier hidden-band recovery gate to an evaluate_model result."""
    if t_star <= 0.0:
        raise ValueError(f"T_* must be positive, got {t_star}.")
    # Count each conjugate pair once, including pairs on the ky=0 axis.
    hidden = grid.mask_H_pos.detach().cpu()
    v_truth = v_star.detach().cpu().to(dtype=result.mean_v.dtype)
    if int(hidden.sum().item()) == 0:
        raise ValueError("Hidden mask is empty.")
    if float(v_truth[hidden].min().item()) <= 0.0:
        raise ValueError("Every hidden mode needs a positive variance target.")

    v_hat = result.mean_v[hidden]
    mean_sq = result.mean_sq[hidden]
    truth = v_truth[hidden]
    ratio = v_hat / truth
    log_abs = torch.where(ratio > 0, ratio.log().abs(), torch.full_like(ratio, math.inf))
    mean_ratio = mean_sq / truth
    log_ok = log_abs <= PER_MODE_LOG_VAR
    mean_ok = mean_sq <= PER_MODE_MEAN_SQ * truth
    ok = log_ok & mean_ok
    n_fail_log = int((~log_ok).sum().item())
    n_fail_mean = int((~mean_ok).sum().item())
    n_fail = int((~ok).sum().item())

    log_t = math.log(result.t_h / t_star) if result.t_h > 0.0 else -math.inf
    aggregate_log_ok = math.isfinite(log_t) and abs(log_t) <= AGGREGATE_LOG_T
    spurious_ok = result.t_hc <= SPURIOUS_CAP * t_star
    per_mode_pass = n_fail == 0
    aggregate_pass = aggregate_log_ok and spurious_ok

    ix, iy = torch.nonzero(hidden, as_tuple=True)
    failing: list[dict[str, Any]] = []
    for flat in torch.nonzero(~ok, as_tuple=False).view(-1)[:12].tolist():
        failing.append(
            {
                "kx": int(grid.KX[ix[flat], iy[flat]].item()),
                "ky": int(grid.KY[ix[flat], iy[flat]].item()),
                "abs_log_var_ratio": _finite(float(log_abs[flat].item())),
                "mean_sq_over_v": _finite(float(mean_ratio[flat].item())),
            }
        )

    return GateReport(
        per_mode_pass=per_mode_pass,
        aggregate_pass=aggregate_pass,
        passed=per_mode_pass and aggregate_pass,
        n_hidden_modes=int(hidden.sum().item()),
        n_fail_log_var=n_fail_log,
        n_fail_mean=n_fail_mean,
        n_fail_either=n_fail,
        max_abs_log_var_ratio=float(log_abs.max().item()),
        max_mean_sq_over_v=float(mean_ratio.max().item()),
        hidden_var_ratio_mean=float(ratio.mean().item()),
        t_h_over_t_star=result.t_h / t_star,
        log_t_h_ratio=log_t,
        t_hc_over_t_star=result.t_hc / t_star,
        r_l2=result.r_l2,
        mean_rel_l2=result.mean_rel_l2,
        failing_modes=failing,
    )


def _sanitize(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    return value


def gate_to_dict(report: GateReport) -> dict[str, Any]:
    return _sanitize(asdict(report))


def eval_to_dict(result: EvalResult) -> dict[str, Any]:
    return {
        "n_inputs": result.n_inputs,
        "n_draws": result.n_draws,
        "energy": result.energy,
        "field": result.field,
        "pair_sum": result.pair_sum,
        "mean_rel_l2": result.mean_rel_l2,
        "sample_physics": result.sample_physics,
        "unbiased_physics": result.unbiased_physics,
        "unbiased_neg_rate": result.unbiased_neg_rate,
        "t_h": result.t_h,
        "t_hc": result.t_hc,
        "t_total": result.t_total,
        "r_l2": result.r_l2,
    }


def paired_delta(baseline: EvalResult, sample: EvalResult) -> tuple[float, float]:
    """Mean and standard error of T_H(baseline) - T_H(sample), paired by input."""
    if baseline.t_h_per.shape != sample.t_h_per.shape:
        raise ValueError("Paired evaluations must cover the same inputs.")
    delta = baseline.t_h_per - sample.t_h_per
    se = float(delta.std(unbiased=True).item() / math.sqrt(delta.numel()))
    return float(delta.mean().item()), se
