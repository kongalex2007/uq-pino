"""Part II training loops, scale-matched physics weights, VRAM-safe draw chunking, and checkpointing.

Implements the training infrastructure for PINO-Research-Extension v3 (Stage 1 & Stage 2):
- Non-overwriting `attempt_NNN` directory reservation (`next_attempt_dir`).
- Conditioning input builders for Poisson ([f]) and Darcy ([a, f]) with training-set per-channel RMS.
- Scale-matched physics weight resolution across PNO and Deep Ensemble, raw L^2 and H^{-2} (§2.1, §4.1).
- VRAM-safe draw chunking over M for both `sample` (single-pass gradient accumulation) and
  `finite_mean`/`unbiased_mean` (exact two-pass real-valued chain rule).
- Matched AdamW + CosineAnnealingLR training loops for `Part2FNO` (unbiased L^2 Hilbert Energy Score
  + physics penalty) and `DeepEnsembleFNO` (squared-L^2 MSE + deterministic physics penalty).
- Validation checkpoint selection strictly by minimum validation relative L^2 mean error (§4.1 guardrail 3),
  plus sweep-selection and checkpoint reconstruction helpers shared with `evaluate_part2.py`.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from uq_pino.darcy import darcy_residual_hat
from uq_pino.fourier import FourierGrid, rfft2_norm, spatial_l2_norm
from uq_pino.models import (
    DEFAULT_LATENT_RMS,
    DEFAULT_LAYERS,
    DEFAULT_MODES,
    DEFAULT_PART2_MODES,
    DEFAULT_PROJ_WIDTH,
    DEFAULT_WIDTH,
    DeepEnsembleFNO,
    Part2FNO,
    eval_latent_on_grid,
    sample_latent_coefficients,
)
from uq_pino.part2_losses import (
    PART2_PHYSICS_ARMS,
    POISSON_RESIDUAL_MODES,
    compute_part2_physics_loss,
    de_lambda_from_tilde,
    deterministic_mse_loss,
    hilbert_energy_score_l2,
    pno_lambda_scaled_from_tilde,
    poisson_residual_hat_by_mode,
    sobolev_scale_match,
)

VALID_PDES = ("poisson", "darcy")
VALID_MODEL_FAMILIES = ("pno", "deep_ensemble")
VALID_PRECONDITIONERS = ("raw", "h_minus_2")
VALID_RESIDUAL_MODES = (*POISSON_RESIDUAL_MODES, "darcy_dealiased")

_ATTEMPT_RE = re.compile(r"^attempt_(\d+)$")


# ---------------------------------------------------------------------------
# Filesystem, JSON, dtype, and memory helpers
# ---------------------------------------------------------------------------


def next_attempt_dir(base_dir: Path | str) -> Path:
    """Create and return the next unused `attempt_NNN` directory under `base_dir`."""
    parent = Path(base_dir)
    parent.mkdir(parents=True, exist_ok=True)
    while True:
        max_idx = 0
        for child in parent.iterdir():
            if child.is_dir():
                m = _ATTEMPT_RE.match(child.name)
                if m is not None:
                    max_idx = max(max_idx, int(m.group(1)))
        candidate = parent / f"attempt_{max_idx + 1:03d}"
        try:
            candidate.mkdir(parents=False, exist_ok=False)
            return candidate
        except FileExistsError:
            continue


def sanitize_json(value: Any) -> Any:
    """Recursively convert values into strict RFC-8259 JSON-compatible Python objects."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return dtype_to_str(value)
    if isinstance(value, np.generic):
        return sanitize_json(value.item())
    if isinstance(value, dict):
        return {str(k): sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(v) for v in value]
    return value


def dump_json(path: Path | str, payload: Any) -> None:
    """Write a sanitized JSON file with trailing newline."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(sanitize_json(payload), indent=2) + "\n", encoding="utf-8")


def resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    """Parse 'float32'/'float64' or torch.dtype into torch.float32/torch.float64."""
    if isinstance(dtype, torch.dtype):
        if dtype in (torch.float32, torch.float64):
            return dtype
        raise ValueError(f"Unsupported torch.dtype {dtype}.")
    norm = str(dtype).strip().lower()
    if norm in ("float32", "torch.float32", "fp32", "f32"):
        return torch.float32
    if norm in ("float64", "torch.float64", "fp64", "f64"):
        return torch.float64
    raise ValueError(f"Unsupported dtype specification {dtype!r}.")


def dtype_to_str(dtype: str | torch.dtype) -> str:
    """Canonical string name ('float32' or 'float64') for checkpoint serialization."""
    dt = resolve_dtype(dtype)
    return "float32" if dt == torch.float32 else "float64"


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve 'auto', 'cpu', 'cuda', or torch.device into a concrete torch.device."""
    if isinstance(device, torch.device):
        return torch.empty(0, device=device).device
    if str(device).lower() == "auto":
        target = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        target = str(device)
    return torch.empty(0, device=target).device


def _peak_memory_mib(device: torch.device) -> float | None:
    """Return peak CUDA allocated memory (MiB) on GPU or peak process RSS (MiB) on CPU."""
    if device.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    try:
        import resource
    except ImportError:
        return None
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return float(peak) / (1024.0 * 1024.0)
    return float(peak) / 1024.0


def _reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _grad_norm(model: torch.nn.Module) -> float:
    sq_sum = 0.0
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.detach()
            if g.is_complex():
                sq_sum += float((g.real.pow(2) + g.imag.pow(2)).sum().item())
            else:
                sq_sum += float(g.pow(2).sum().item())
    return math.sqrt(sq_sum)


# ---------------------------------------------------------------------------
# Configuration, input formatting, and scale-matched physics weight resolution
# ---------------------------------------------------------------------------


@dataclass
class Part2TrainConfig:
    """Training hyperparameters for Part II PNO and Deep Ensemble fits."""

    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 40
    batch_size: int = 16
    phys_batch_size: int = 16
    n_train_draws: int = 16
    n_val_draws: int = 64
    chunk_draws: int | None = None
    chunk_pairs: int | None = None
    n_ensemble_members: int = 5
    grad_clip: float | None = None
    dtype: str = "float32"
    seed: int = 0
    val_seed_offset: int = 40_000


@dataclass(frozen=True)
class ResolvedPhysicsWeights:
    """Resolved Sobolev index and training/original-unit physics weights."""

    preconditioner: str
    sobolev_s: float
    lambda_tilde: float
    lambda_scaled_raw: float
    lambda_scaled: float
    lambda_orig: float


def format_lambda_token(lambda_tilde: float) -> str:
    """Filesystem-safe compact token for lambda_tilde (e.g., 0.1 -> '0p1', 0.0 -> '0')."""
    if lambda_tilde == 0.0:
        return "0"
    s = f"{float(lambda_tilde):g}"
    return s.replace(".", "p").replace("+", "")


def make_run_id(
    model_family: str,
    arm: str,
    preconditioner: str,
    residual_mode: str,
    lambda_tilde: float,
    tag: str | None = None,
) -> str:
    """Build a canonical unique run_id matching the shared manifest contract."""
    lt = 0.0 if arm == "none" else float(lambda_tilde)
    base = f"{model_family}__{arm}__{preconditioner}__{residual_mode}__lt{format_lambda_token(lt)}"
    if tag:
        return f"{base}__{tag}"
    return base


def group_key_for_run(
    model_family: str,
    arm: str,
    preconditioner: str,
    residual_mode: str,
) -> str:
    """Canonical string key grouping lambda sweeps per (model_family, arm, preconditioner, residual_mode)."""
    return f"{model_family}__{arm}__{preconditioner}__{residual_mode}"


def resolve_part2_physics_weights(
    *,
    lambda_tilde: float,
    model_family: str,
    arm: str,
    preconditioner: str,
    sigma_u: float,
    xi_ref: float,
    l_ref_sq: float,
) -> ResolvedPhysicsWeights:
    """Resolve raw/Sobolev scale-matched physics weights per §2.1 and §4.1 guardrail 3.

    1. Convert dimensionless `lambda_tilde` to raw-unit `lambda_scaled_raw`:
       - PNO:           `pno_lambda_scaled_from_tilde(lambda_tilde, sigma_u, l_ref_sq)`
       - Deep Ensemble: `de_lambda_from_tilde(lambda_tilde, l_ref_sq)`
    2. If `preconditioner == "h_minus_2"`, scale-match at `xi_ref` via
       `sobolev_scale_match(lambda_scaled_raw, xi_ref, s=2.0)`.
    3. Compute `lambda_orig` (`lambda_scaled / sigma_u` for PNO; `lambda_scaled` for Deep Ensemble).
    4. If `arm == "none"`, force all weights to 0.0.
    """
    if model_family not in VALID_MODEL_FAMILIES:
        raise ValueError(f"Unknown model_family {model_family!r}. Expected {VALID_MODEL_FAMILIES}.")
    if arm not in PART2_PHYSICS_ARMS:
        raise ValueError(f"Unknown arm {arm!r}. Expected {PART2_PHYSICS_ARMS}.")
    if preconditioner not in VALID_PRECONDITIONERS:
        raise ValueError(
            f"Unknown preconditioner {preconditioner!r}. Expected {VALID_PRECONDITIONERS}."
        )

    sobolev_s = 0.0 if preconditioner == "raw" else 2.0
    if arm == "none" or float(lambda_tilde) == 0.0:
        return ResolvedPhysicsWeights(
            preconditioner=preconditioner,
            sobolev_s=sobolev_s,
            lambda_tilde=0.0,
            lambda_scaled_raw=0.0,
            lambda_scaled=0.0,
            lambda_orig=0.0,
        )

    lt = float(lambda_tilde)
    if model_family == "pno":
        lam_raw = pno_lambda_scaled_from_tilde(lt, sigma_u, l_ref_sq)
    else:
        lam_raw = de_lambda_from_tilde(lt, l_ref_sq)

    lam_scaled = sobolev_scale_match(lam_raw, xi_ref, s=sobolev_s) if sobolev_s > 0.0 else lam_raw
    lam_orig = (lam_scaled / float(sigma_u)) if model_family == "pno" else lam_scaled

    return ResolvedPhysicsWeights(
        preconditioner=preconditioner,
        sobolev_s=sobolev_s,
        lambda_tilde=lt,
        lambda_scaled_raw=lam_raw,
        lambda_scaled=lam_scaled,
        lambda_orig=lam_orig,
    )


def build_cond_inputs(
    split_dict: dict[Any, Any],
    pde: str,
    grid_n: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    *,
    forcing: torch.Tensor | dict[int, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Format conditioning inputs at `grid_n` as `(N, C, grid_n, grid_n)`.

    - Poisson: `(N, 1, grid_n, grid_n)` containing `[f]`.
    - Darcy:   `(N, 2, grid_n, grid_n)` containing `[a, f]` where `f` is the fixed
      spectrally-projected (and `sigma_u`-scaled) forcing at `grid_n`.
    """
    if pde not in VALID_PDES:
        raise ValueError(f"Unknown pde {pde!r}. Expected {VALID_PDES}.")
    if grid_n not in split_dict:
        raise KeyError(f"Grid {grid_n} not found in split_dict (available keys: {list(split_dict.keys())}).")
    grid_entry = split_dict[grid_n]
    dev = resolve_device(device)
    dt = resolve_dtype(dtype)

    if pde == "poisson":
        f = grid_entry["f"].to(device=dev, dtype=dt)
        if f.ndim != 3:
            raise ValueError(f"Expected Poisson f of shape (N, H, W), got {tuple(f.shape)}.")
        return f.unsqueeze(1)

    # Darcy: stack (a, f)
    a = grid_entry["a"].to(device=dev, dtype=dt)
    if a.ndim != 3:
        raise ValueError(f"Expected Darcy a of shape (N, H, W), got {tuple(a.shape)}.")

    f_raw: torch.Tensor | None = None
    if forcing is not None:
        if isinstance(forcing, dict):
            if grid_n not in forcing:
                raise KeyError(f"Grid {grid_n} not found in Darcy forcing dict.")
            f_raw = forcing[grid_n]
        else:
            f_raw = forcing
    elif "f" in grid_entry:
        f_raw = grid_entry["f"]
    elif "forcing" in split_dict and isinstance(split_dict["forcing"], dict) and grid_n in split_dict["forcing"]:
        f_raw = split_dict["forcing"][grid_n]

    if f_raw is None:
        raise ValueError(
            "Darcy conditioning inputs require fixed forcing `f` via `forcing=...` or `split_dict[grid_n]['f']`."
        )

    f_t = f_raw.to(device=dev, dtype=dt)
    if f_t.ndim == 2:
        if tuple(f_t.shape) != (grid_n, grid_n):
            raise ValueError(f"Expected 2D forcing ({grid_n}, {grid_n}), got {tuple(f_t.shape)}.")
        f_t = f_t.unsqueeze(0).expand(a.shape[0], grid_n, grid_n)
    elif f_t.ndim == 3:
        if f_t.shape[0] != a.shape[0] or tuple(f_t.shape[-2:]) != (grid_n, grid_n):
            raise ValueError(f"Forcing shape {tuple(f_t.shape)} incompatible with a shape {tuple(a.shape)}.")
    else:
        raise ValueError(f"Expected 2D or 3D Darcy forcing, got shape {tuple(f_t.shape)}.")

    return torch.stack((a, f_t), dim=1)


def compute_channel_rms(cond_inputs: torch.Tensor) -> list[float]:
    """Compute fixed per-channel spatial RMS over training inputs `(N, C, H, W)`."""
    if cond_inputs.ndim != 4:
        raise ValueError(f"Expected 4D cond_inputs (N, C, H, W), got {tuple(cond_inputs.shape)}.")
    rms = cond_inputs.to(dtype=torch.float64).pow(2).mean(dim=(0, 2, 3)).sqrt()
    return [max(float(v), 1e-12) for v in rms.detach().cpu().tolist()]


def compute_residual_hat(
    u: torch.Tensor,
    cond_inputs: torch.Tensor,
    pde: str,
    residual_mode: str,
    grid: FourierGrid,
    *,
    phys_forcing: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute complex rfft2 PDE residual spectrum for Poisson (3-way) or Darcy (3/2-rule dealiased).

    For Darcy, `phys_forcing` (full `f_31` PDE forcing at `grid.n`) is required explicitly so that
    PDE residuals can never silently fall back to the band-limited conditioning channel
    `cond_inputs[:, 1]` (`f_15`).
    """
    if pde == "poisson":
        f = cond_inputs[:, 0]
        return poisson_residual_hat_by_mode(u, f, grid, residual_mode=residual_mode)
    if pde == "darcy":
        if residual_mode != "darcy_dealiased":
            raise ValueError(
                f"Expected residual_mode='darcy_dealiased' for Darcy, got {residual_mode!r}."
            )
        if phys_forcing is None:
            raise ValueError(
                "Darcy compute_residual_hat requires explicit `phys_forcing` (full f_31 at grid.n) "
                "to prevent silent mismatch with band-limited cond_inputs[:, 1]."
            )
        a = cond_inputs[:, 0]
        f_t = phys_forcing.to(device=a.device, dtype=a.dtype)
        if f_t.ndim == 2:
            f = f_t.unsqueeze(0).expand_as(a)
        elif f_t.ndim == 3 and tuple(f_t.shape) == tuple(a.shape):
            f = f_t
        else:
            raise ValueError(
                f"Darcy phys_forcing shape {tuple(f_t.shape)} incompatible with a shape {tuple(a.shape)}."
            )
        return darcy_residual_hat(u, a, f, grid=grid)
    raise ValueError(f"Unknown pde {pde!r}.")


# ---------------------------------------------------------------------------
# Checkpoint serialization and reconstruction
# ---------------------------------------------------------------------------


def extract_model_kwargs(model: Part2FNO | DeepEnsembleFNO) -> dict[str, Any]:
    """Extract plain-Python constructor kwargs matching `Part2FNO` or `DeepEnsembleFNO`."""
    if isinstance(model, Part2FNO):
        return {
            "in_channels": int(model.in_channels),
            "width": int(model.width),
            "n_layers": int(model.n_layers),
            "modes": int(model.modes),
            "proj_width": int(model.proj_width),
            "use_latent": bool(model.use_latent),
            "latent_rms": float(model.latent_rms),
            "latent_mode": str(model.latent_mode),
            "latent_max_k": int(model.latent_max_k),
            "dropout_mode": str(model.dropout_mode),
            "dropout_p": float(model.dropout_p),
            "channel_rms": [float(v) for v in model.channel_rms.detach().cpu().tolist()],
            "remove_mean": bool(model.remove_mean),
            "dtype": dtype_to_str(model.dtype),
        }
    if isinstance(model, DeepEnsembleFNO):
        m0 = model.members[0]
        return {
            "n_members": int(model.n_members),
            "in_channels": int(m0.in_channels),
            "width": int(m0.width),
            "n_layers": int(m0.n_layers),
            "modes": int(m0.modes),
            "proj_width": int(m0.proj_width),
            "dropout_mode": str(m0.dropout_mode),
            "dropout_p": float(m0.dropout_p),
            "channel_rms": [float(v) for v in m0.channel_rms.detach().cpu().tolist()],
            "remove_mean": bool(m0.remove_mean),
            "dtype": dtype_to_str(m0.dtype),
        }
    raise TypeError(f"Unsupported model type {type(model)!r}.")


def build_checkpoint_payload(
    *,
    model_family: str,
    model_kwargs: dict[str, Any],
    state_dict: dict[str, torch.Tensor],
    member_state_dicts: list[dict[str, torch.Tensor]] | None,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the exact shared checkpoint dictionary contract."""
    return {
        "model_family": model_family,
        "model_kwargs": sanitize_json(model_kwargs),
        "state_dict": state_dict,
        "member_state_dicts": member_state_dicts,
        "meta": sanitize_json(meta),
    }


def reconstruct_part2_model(
    ckpt: dict[str, Any] | Path | str,
    device: torch.device | str = "cpu",
) -> Part2FNO | DeepEnsembleFNO:
    """Reconstruct a `Part2FNO` or `DeepEnsembleFNO` from a checkpoint dict or path."""
    if isinstance(ckpt, (str, Path)):
        payload = torch.load(Path(ckpt), map_location="cpu", weights_only=False)
    else:
        payload = ckpt

    dev = resolve_device(device)
    model_family = payload["model_family"]
    raw_kwargs = dict(payload["model_kwargs"])
    if "dtype" in raw_kwargs:
        raw_kwargs["dtype"] = resolve_dtype(raw_kwargs["dtype"])
    raw_kwargs["device"] = dev

    if model_family == "pno":
        model: Part2FNO | DeepEnsembleFNO = Part2FNO(**raw_kwargs)
        model.load_state_dict(payload["state_dict"], strict=True)
    elif model_family == "deep_ensemble":
        model = DeepEnsembleFNO(**raw_kwargs)
        if payload.get("member_state_dicts") is not None:
            model.load_member_state_dicts(payload["member_state_dicts"], strict=True)
        else:
            model.load_state_dict(payload["state_dict"], strict=True)
    else:
        raise ValueError(f"Unknown checkpoint model_family {model_family!r}.")

    model.to(dev)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Validation evaluation helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_pno_validation(
    model: Part2FNO,
    val_x: torch.Tensor,
    val_u: torch.Tensor,
    grid: FourierGrid,
    *,
    n_val_draws: int,
    batch_size: int,
    val_seed: int,
    chunk_draws: int | None = None,
    chunk_pairs: int | None = None,
) -> dict[str, float]:
    """Evaluate Part2FNO on validation split with deterministic seed.

    Uses the MC-debiased squared error of the predictive mean
        ||u_bar - u_true||_{L2}^2 - v_hat / M
    (clamped safely at 0.0 per input before taking sqrt and dividing by ||u_true||_{L2})
    for `val_rel_l2_mean_error` so checkpoint and `lambda_tilde*` selection do not bias
    toward low-spread models. Also reports the raw (uncorrected) relative L^2 mean error
    and the fraction of inputs whose debiased squared error was nonpositive.

    Returns:
        val_rel_l2_mean_error:        mean_i (sqrt(max(||u_bar_i - u_true_i||_{L2}^2 - v_hat_i / M, 0)) / ||u_true_i||_{L2})
        val_rel_l2_raw_mean_error:    mean_i (||u_bar_i - u_true_i||_{L2} / ||u_true_i||_{L2})
        val_nonpositive_debiased_frac: fraction of validation inputs with ||u_bar - u_true||_{L2}^2 - v_hat / M <= 0
        val_es_l2:                    mean unbiased L^2 Hilbert Energy Score
        val_mean_var:                 mean unbiased spatial predictive variance (= summed modal variance)
        val_mean_modal_var:           mean Hermitian-weighted summed unbiased modal variance
    """
    was_training = model.training
    model.eval()
    n_val = int(val_x.shape[0])
    gen = torch.Generator(device=val_x.device).manual_seed(int(val_seed))
    mc_dropout = (not model.use_latent) and (model.dropout_mode != "none") and (model.dropout_p > 0.0)

    rel_l2_debiased_sum = 0.0
    rel_l2_raw_sum = 0.0
    nonpos_debiased_count = 0
    es_l2_sum = 0.0
    var_spatial_sum = 0.0
    var_modal_sum = 0.0
    w_herm = grid.hermitian_weights.to(device=val_x.device, dtype=torch.float64)

    for start in range(0, n_val, batch_size):
        end = min(start + batch_size, n_val)
        xb = val_x[start:end]
        ub = val_u[start:end]

        if chunk_draws is not None and chunk_draws < n_val_draws:
            draw_chunks: list[torch.Tensor] = []
            rem = n_val_draws
            while rem > 0:
                c = min(chunk_draws, rem)
                draw_chunks.append(model.sample(xb, c, generator=gen, mc_dropout=mc_dropout))
                rem -= c
            U_draws = torch.cat(draw_chunks, dim=1)
        else:
            U_draws = model.sample(xb, n_val_draws, generator=gen, mc_dropout=mc_dropout)

        U_draws64 = U_draws.to(torch.float64)
        ub64 = ub.to(torch.float64)
        u_bar64 = U_draws64.mean(dim=1)
        raw_sq_err = (u_bar64 - ub64).pow(2).mean(dim=(-2, -1))
        true_norm = ub64.pow(2).mean(dim=(-2, -1)).sqrt().clamp_min(1e-30)
        rel_l2_raw = raw_sq_err.sqrt() / true_norm
        rel_l2_raw_sum += float(rel_l2_raw.sum().item())

        if n_val_draws >= 2:
            es = hilbert_energy_score_l2(U_draws, ub, chunk_pairs=chunk_pairs)
            es_l2_sum += float(es.to(torch.float64).sum().item())
            v_sp = U_draws64.var(dim=1, unbiased=True).mean(dim=(-2, -1))
            var_spatial_sum += float(v_sp.sum().item())

            debiased_sq_err = raw_sq_err - v_sp / float(n_val_draws)
            nonpos_debiased_count += int((debiased_sq_err <= 0.0).sum().item())
            rel_l2_debiased = debiased_sq_err.clamp_min(0.0).sqrt() / true_norm
            rel_l2_debiased_sum += float(rel_l2_debiased.sum().item())

            U_hat = rfft2_norm(U_draws64)
            U_hat_centered = U_hat - U_hat.mean(dim=1, keepdim=True)
            v_hat_k = (
                U_hat_centered.real.pow(2) + U_hat_centered.imag.pow(2)
            ).sum(dim=1) / float(n_val_draws - 1)
            var_modal_sum += float((w_herm * v_hat_k).sum(dim=(-2, -1)).sum().item())
        else:
            rel_l2_debiased_sum += float(rel_l2_raw.sum().item())

    if was_training:
        model.train()

    return {
        "val_rel_l2_mean_error": rel_l2_debiased_sum / float(n_val),
        "val_rel_l2_raw_mean_error": rel_l2_raw_sum / float(n_val),
        "val_nonpositive_debiased_frac": (
            float(nonpos_debiased_count) / float(n_val) if n_val_draws >= 2 else 0.0
        ),
        "val_es_l2": (es_l2_sum / float(n_val)) if n_val_draws >= 2 else float("nan"),
        "val_mean_var": (var_spatial_sum / float(n_val)) if n_val_draws >= 2 else 0.0,
        "val_mean_modal_var": (var_modal_sum / float(n_val)) if n_val_draws >= 2 else 0.0,
    }


@torch.no_grad()
def evaluate_deterministic_validation(
    model: Part2FNO,
    val_x: torch.Tensor,
    val_u: torch.Tensor,
    *,
    batch_size: int,
) -> dict[str, float]:
    """Evaluate a single deterministic Part2FNO on validation split."""
    was_training = model.training
    model.eval()
    n_val = int(val_x.shape[0])
    rel_l2_sum = 0.0
    mse_sum = 0.0
    for start in range(0, n_val, batch_size):
        end = min(start + batch_size, n_val)
        xb = val_x[start:end]
        ub = val_u[start:end]
        pred = model.forward_deterministic(xb)
        rel_l2 = spatial_l2_norm(pred - ub) / spatial_l2_norm(ub).clamp_min(1e-30)
        rel_l2_sum += float(rel_l2.to(torch.float64).sum().item())
        mse_sum += float(deterministic_mse_loss(pred, ub, reduction="none").to(torch.float64).sum().item())
    if was_training:
        model.train()
    return {
        "val_rel_l2_mean_error": rel_l2_sum / float(n_val),
        "val_mse_l2": mse_sum / float(n_val),
    }


@torch.no_grad()
def evaluate_ensemble_validation(
    ensemble: DeepEnsembleFNO,
    val_x: torch.Tensor,
    val_u: torch.Tensor,
    grid: FourierGrid,
    *,
    batch_size: int,
) -> dict[str, float]:
    """Evaluate a DeepEnsembleFNO on validation split (ensemble mean error, ES, spread)."""
    was_training = ensemble.training
    ensemble.eval()
    n_val = int(val_x.shape[0])
    n_m = ensemble.n_members
    rel_l2_sum = 0.0
    es_l2_sum = 0.0
    var_spatial_sum = 0.0
    var_modal_sum = 0.0
    w_herm = grid.hermitian_weights.to(device=val_x.device, dtype=torch.float64)

    for start in range(0, n_val, batch_size):
        end = min(start + batch_size, n_val)
        xb = val_x[start:end]
        ub = val_u[start:end]
        U_members = ensemble.sample_members(xb)  # (B, M, H, W)
        u_bar = U_members.mean(dim=1)
        rel_l2 = spatial_l2_norm(u_bar - ub) / spatial_l2_norm(ub).clamp_min(1e-30)
        rel_l2_sum += float(rel_l2.to(torch.float64).sum().item())

        if n_m >= 2:
            es = hilbert_energy_score_l2(U_members, ub)
            es_l2_sum += float(es.to(torch.float64).sum().item())
            v_sp = U_members.to(torch.float64).var(dim=1, unbiased=True).mean(dim=(-2, -1))
            var_spatial_sum += float(v_sp.sum().item())

            U_hat = rfft2_norm(U_members.to(torch.float64))
            U_hat_c = U_hat - U_hat.mean(dim=1, keepdim=True)
            v_hat_k = (U_hat_c.real.pow(2) + U_hat_c.imag.pow(2)).sum(dim=1) / float(n_m - 1)
            var_modal_sum += float((w_herm * v_hat_k).sum(dim=(-2, -1)).sum().item())

    if was_training:
        ensemble.train()

    return {
        "val_rel_l2_mean_error": rel_l2_sum / float(n_val),
        "val_es_l2": (es_l2_sum / float(n_val)) if n_m >= 2 else None,
        "val_mean_var": (var_spatial_sum / float(n_val)) if n_m >= 2 else 0.0,
        "val_mean_modal_var": (var_modal_sum / float(n_val)) if n_m >= 2 else 0.0,
    }


# ---------------------------------------------------------------------------
# VRAM-safe chunked forward/backward helpers for PNO
# ---------------------------------------------------------------------------


def _chunk_sizes(total: int, chunk: int | None) -> list[int]:
    if chunk is None or chunk >= total:
        return [total]
    if chunk < 1:
        raise ValueError(f"chunk_draws must be positive when set, got {chunk}.")
    sizes: list[int] = []
    rem = total
    while rem > 0:
        c = min(chunk, rem)
        sizes.append(c)
        rem -= c
    return sizes


def _sample_latent_for_model(
    model: Part2FNO,
    batch_size: int,
    n_draws: int,
    h: int,
    w: int,
    generator: torch.Generator,
) -> torch.Tensor | None:
    if not model.use_latent:
        return None
    finest_n = max(h, w) if model.latent_mode == "full_grid_smooth" else None
    spec = sample_latent_coefficients(
        batch_shape=(batch_size, n_draws),
        max_k=model.latent_max_k,
        latent_rms=model.latent_rms,
        latent_mode=model.latent_mode,
        dtype=model.dtype,
        device=model.device,
        generator=generator,
        finest_n=finest_n,
    )
    return eval_latent_on_grid(spec, (h, w))


def _pno_physics_step_backward(
    *,
    model: Part2FNO,
    x_phys: torch.Tensor,
    pde: str,
    residual_mode: str,
    phys_grid: FourierGrid,
    arm: str,
    sobolev_s: float,
    lambda_scaled: float,
    n_draws: int,
    chunk_draws: int | None,
    generator: torch.Generator,
    phys_forcing: torch.Tensor | None = None,
) -> tuple[float, float, bool]:
    """Compute and backpropagate physics loss on `x_phys`, using VRAM-safe chunking if requested.

    Returns (phys_loss_mean_unscaled, negative_input_fraction, is_batch_negative).
    """
    if arm == "none" or lambda_scaled == 0.0:
        return 0.0, 0.0, False

    sizes = _chunk_sizes(n_draws, chunk_draws)
    b, _, h, w = x_phys.shape

    # Fast single-pass unchunked path
    if len(sizes) == 1:
        U_phys = model.sample(x_phys, n_draws, generator=generator)
        R_hat = compute_residual_hat(
            U_phys, x_phys, pde, residual_mode, phys_grid, phys_forcing=phys_forcing
        )
        res = compute_part2_physics_loss(R_hat, phys_grid, arm=arm, sobolev_s=sobolev_s)
        (lambda_scaled * res.mean).backward()
        return float(res.mean.detach().item()), res.negative_input_fraction, res.is_batch_negative

    # Exact single-pass gradient accumulation for linear-in-draws `sample` arm
    if arm == "sample":
        total_loss = 0.0
        for c in sizes:
            U_c = model.sample(x_phys, c, generator=generator)
            R_c = compute_residual_hat(
                U_c, x_phys, pde, residual_mode, phys_grid, phys_forcing=phys_forcing
            )
            res_c = compute_part2_physics_loss(R_c, phys_grid, arm="sample", sobolev_s=sobolev_s)
            weight = float(c) / float(n_draws)
            (lambda_scaled * weight * res_c.mean).backward()
            total_loss += weight * float(res_c.mean.detach().item())
        return total_loss, 0.0, bool(total_loss < 0.0)

    # Exact two-pass real-dot-product backward for nonlinear-in-draws arms (finite_mean, unbiased_mean)
    fork_devices = [x_phys.device] if x_phys.device.type == "cuda" else []
    saved_latents: list[torch.Tensor | None] = []
    saved_rng_states: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    R_chunks_detached: list[torch.Tensor] = []

    with torch.no_grad():
        for c in sizes:
            z_c = _sample_latent_for_model(model, b, c, h, w, generator)
            cpu_state = torch.random.get_rng_state()
            cuda_state = (
                torch.cuda.get_rng_state(x_phys.device)
                if x_phys.device.type == "cuda"
                else None
            )
            saved_latents.append(z_c)
            saved_rng_states.append((cpu_state, cuda_state))
            U_c = model.sample(x_phys, c, latent=z_c)
            R_c = compute_residual_hat(
                U_c, x_phys, pde, residual_mode, phys_grid, phys_forcing=phys_forcing
            )
            R_chunks_detached.append(R_c.detach())

    R_all_real = torch.view_as_real(torch.cat(R_chunks_detached, dim=1)).detach().requires_grad_(True)
    res_all = compute_part2_physics_loss(
        torch.view_as_complex(R_all_real), phys_grid, arm=arm, sobolev_s=sobolev_s
    )
    (lambda_scaled * res_all.mean).backward()
    assert R_all_real.grad is not None
    grad_real_all = R_all_real.grad.detach()

    offset = 0
    for c, z_c, (cpu_st, cuda_st) in zip(sizes, saved_latents, saved_rng_states, strict=True):
        with torch.random.fork_rng(devices=fork_devices):
            torch.random.set_rng_state(cpu_st)
            if cuda_st is not None:
                torch.cuda.set_rng_state(cuda_st, device=x_phys.device)
            U_c = model.sample(x_phys, c, latent=z_c)
            R_c = compute_residual_hat(
                U_c, x_phys, pde, residual_mode, phys_grid, phys_forcing=phys_forcing
            )
            g_c = grad_real_all[:, offset : offset + c]
            (torch.view_as_real(R_c) * g_c).sum().backward()
        offset += c

    return float(res_all.mean.detach().item()), res_all.negative_input_fraction, res_all.is_batch_negative


def _pno_data_step_backward(
    *,
    model: Part2FNO,
    x_data: torch.Tensor,
    u_data: torch.Tensor,
    pde: str,
    residual_mode: str,
    data_grid: FourierGrid,
    include_same_input_physics: bool,
    arm: str,
    sobolev_s: float,
    lambda_scaled: float,
    n_draws: int,
    chunk_draws: int | None,
    chunk_pairs: int | None,
    generator: torch.Generator,
    data_phys_forcing: torch.Tensor | None = None,
) -> tuple[float, float, float, bool]:
    """Compute and backpropagate data Energy Score (+ optional same-input physics).

    Returns (data_loss_mean, phys_loss_mean_unscaled, negative_input_fraction, is_batch_negative).
    """
    sizes = _chunk_sizes(n_draws, chunk_draws)
    b, _, h, w = x_data.shape

    if len(sizes) == 1:
        U_data = model.sample(x_data, n_draws, generator=generator)
        es = hilbert_energy_score_l2(U_data, u_data, chunk_pairs=chunk_pairs).mean()
        if include_same_input_physics and arm != "none" and lambda_scaled > 0.0:
            R_hat = compute_residual_hat(
                U_data, x_data, pde, residual_mode, data_grid, phys_forcing=data_phys_forcing
            )
            phys_res = compute_part2_physics_loss(R_hat, data_grid, arm=arm, sobolev_s=sobolev_s)
            total = es + lambda_scaled * phys_res.mean
            total.backward()
            return (
                float(es.detach().item()),
                float(phys_res.mean.detach().item()),
                phys_res.negative_input_fraction,
                phys_res.is_batch_negative,
            )
        es.backward()
        return float(es.detach().item()), 0.0, 0.0, False

    # Chunked two-pass exact backward over U_data (bounds activation memory to chunk_draws)
    fork_devices = [x_data.device] if x_data.device.type == "cuda" else []
    saved_latents: list[torch.Tensor | None] = []
    saved_rng_states: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    U_chunks_detached: list[torch.Tensor] = []

    with torch.no_grad():
        for c in sizes:
            z_c = _sample_latent_for_model(model, b, c, h, w, generator)
            cpu_state = torch.random.get_rng_state()
            cuda_state = (
                torch.cuda.get_rng_state(x_data.device)
                if x_data.device.type == "cuda"
                else None
            )
            saved_latents.append(z_c)
            saved_rng_states.append((cpu_state, cuda_state))
            U_chunks_detached.append(model.sample(x_data, c, latent=z_c).detach())

    U_leaf = torch.cat(U_chunks_detached, dim=1).detach().requires_grad_(True)
    es = hilbert_energy_score_l2(U_leaf, u_data, chunk_pairs=chunk_pairs).mean()
    phys_val = 0.0
    neg_frac = 0.0
    is_neg = False
    if include_same_input_physics and arm != "none" and lambda_scaled > 0.0:
        R_hat = compute_residual_hat(
            U_leaf, x_data, pde, residual_mode, data_grid, phys_forcing=data_phys_forcing
        )
        phys_res = compute_part2_physics_loss(R_hat, data_grid, arm=arm, sobolev_s=sobolev_s)
        total = es + lambda_scaled * phys_res.mean
        phys_val = float(phys_res.mean.detach().item())
        neg_frac = phys_res.negative_input_fraction
        is_neg = phys_res.is_batch_negative
    else:
        total = es
    total.backward()
    assert U_leaf.grad is not None
    grad_U_all = U_leaf.grad.detach()

    offset = 0
    for c, z_c, (cpu_st, cuda_st) in zip(sizes, saved_latents, saved_rng_states, strict=True):
        with torch.random.fork_rng(devices=fork_devices):
            torch.random.set_rng_state(cpu_st)
            if cuda_st is not None:
                torch.cuda.set_rng_state(cuda_st, device=x_data.device)
            U_c = model.sample(x_data, c, latent=z_c)
            g_c = grad_U_all[:, offset : offset + c]
            (U_c * g_c).sum().backward()
        offset += c

    return float(es.detach().item()), phys_val, neg_frac, is_neg


# ---------------------------------------------------------------------------
# Unlabeled physics batch sampler
# ---------------------------------------------------------------------------


class _PhysicsPoolSampler:
    """Deterministic cycling mini-batch sampler over an unlabeled physics tensor."""

    def __init__(self, n_total: int, batch_size: int, seed: int) -> None:
        if n_total < 1:
            raise ValueError("Unlabeled physics pool must be non-empty.")
        self.n_total = int(n_total)
        self.batch_size = min(int(batch_size), self.n_total)
        self._gen = torch.Generator(device="cpu").manual_seed(int(seed))
        self._perm = torch.randperm(self.n_total, generator=self._gen)
        self._cursor = 0

    def next_indices(self) -> torch.Tensor:
        if self._cursor + self.batch_size > self.n_total:
            self._perm = torch.randperm(self.n_total, generator=self._gen)
            self._cursor = 0
        idx = self._perm[self._cursor : self._cursor + self.batch_size]
        self._cursor += self.batch_size
        return idx


# ---------------------------------------------------------------------------
# Main training loops: PNO and Deep Ensemble
# ---------------------------------------------------------------------------


def train_part2_pno(
    model: Part2FNO,
    *,
    train_x: torch.Tensor,
    train_u: torch.Tensor,
    val_x: torch.Tensor,
    val_u: torch.Tensor,
    pde: str,
    arm: str,
    preconditioner: str,
    residual_mode: str,
    lambda_tilde: float,
    sigma_u: float,
    xi_ref: float,
    l_ref_sq: float,
    config: Part2TrainConfig,
    run_id: str,
    checkpoint_dir: Path | str,
    unlabeled_phys_x: torch.Tensor | None = None,
    data_phys_forcing: torch.Tensor | None = None,
    unlabeled_phys_forcing: torch.Tensor | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train a `Part2FNO` with unbiased L^2 Hilbert Energy Score + scale-matched physics loss.

    Selects `best.pt` strictly by minimum validation relative L^2 mean error (§4.1 guardrail 3),
    always saves `last.pt` and `history.json`, and returns a manifest-compatible run record.
    """
    if pde not in VALID_PDES:
        raise ValueError(f"Unknown pde {pde!r}.")
    if arm == "deterministic":
        raise ValueError("Use train_part2_deep_ensemble for arm='deterministic'.")

    dev = model.device
    dt = model.dtype
    train_x = train_x.to(device=dev, dtype=dt)
    train_u = train_u.to(device=dev, dtype=dt)
    val_x = val_x.to(device=dev, dtype=dt)
    val_u = val_u.to(device=dev, dtype=dt)

    data_n = int(train_x.shape[-1])
    data_grid = FourierGrid.create(n=data_n, dtype=dt, device=dev)
    data_phys_f = data_phys_forcing.to(device=dev, dtype=dt) if data_phys_forcing is not None else None
    unlab_phys_f = (
        unlabeled_phys_forcing.to(device=dev, dtype=dt) if unlabeled_phys_forcing is not None else None
    )

    use_separate_phys = unlabeled_phys_x is not None and arm != "none"
    if use_separate_phys:
        assert unlabeled_phys_x is not None
        phys_x_pool = unlabeled_phys_x.to(device=dev, dtype=dt)
        phys_n = int(phys_x_pool.shape[-1])
        phys_grid = (
            data_grid if phys_n == data_n else FourierGrid.create(n=phys_n, dtype=dt, device=dev)
        )
        phys_sampler: _PhysicsPoolSampler | None = _PhysicsPoolSampler(
            int(phys_x_pool.shape[0]), config.phys_batch_size, seed=config.seed + 77_000
        )
    else:
        phys_x_pool = None
        phys_grid = data_grid
        phys_sampler = None

    weights = resolve_part2_physics_weights(
        lambda_tilde=lambda_tilde,
        model_family="pno",
        arm=arm,
        preconditioner=preconditioner,
        sigma_u=sigma_u,
        xi_ref=xi_ref,
        l_ref_sq=l_ref_sq,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    n_train = int(train_x.shape[0])
    steps_per_epoch = max(1, math.ceil(n_train / config.batch_size))
    total_steps = max(1, config.epochs * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    shuffle_gen = torch.Generator(device="cpu").manual_seed(int(config.seed) + 10_000)
    draw_gen = torch.Generator(device=dev).manual_seed(int(config.seed) + 20_000)

    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_kwargs = extract_model_kwargs(model)

    _reset_peak_memory(dev)
    t0 = time.perf_counter()

    best_val_rel_l2 = float("inf")
    best_val_es_l2: float | None = None
    best_epoch = -1
    best_step = -1
    best_state: dict[str, torch.Tensor] | None = None

    global_step = 0
    total_phys_batches = 0
    neg_phys_batches = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=shuffle_gen)

        ep_data_loss = 0.0
        ep_phys_loss = 0.0
        ep_neg_input_frac = 0.0
        ep_neg_batches = 0
        ep_grad_norms: list[float] = []
        ep_batches = 0

        for start in range(0, n_train, config.batch_size):
            idx = perm[start : start + config.batch_size]
            xb = train_x[idx]
            ub = train_u[idx]

            optimizer.zero_grad(set_to_none=True)

            data_loss_val, phys_val_same, neg_frac_same, is_neg_same = _pno_data_step_backward(
                model=model,
                x_data=xb,
                u_data=ub,
                pde=pde,
                residual_mode=residual_mode,
                data_grid=data_grid,
                include_same_input_physics=(not use_separate_phys),
                arm=arm,
                sobolev_s=weights.sobolev_s,
                lambda_scaled=weights.lambda_scaled,
                n_draws=config.n_train_draws,
                chunk_draws=config.chunk_draws,
                chunk_pairs=config.chunk_pairs,
                generator=draw_gen,
                data_phys_forcing=data_phys_f,
            )

            if use_separate_phys and weights.lambda_scaled > 0.0:
                assert phys_x_pool is not None and phys_sampler is not None
                p_idx = phys_sampler.next_indices()
                xp = phys_x_pool[p_idx]
                phys_val, neg_frac, is_neg = _pno_physics_step_backward(
                    model=model,
                    x_phys=xp,
                    pde=pde,
                    residual_mode=residual_mode,
                    phys_grid=phys_grid,
                    arm=arm,
                    sobolev_s=weights.sobolev_s,
                    lambda_scaled=weights.lambda_scaled,
                    n_draws=config.n_train_draws,
                    chunk_draws=config.chunk_draws,
                    generator=draw_gen,
                    phys_forcing=unlab_phys_f,
                )
            else:
                phys_val, neg_frac, is_neg = phys_val_same, neg_frac_same, is_neg_same

            if config.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

            gnorm = _grad_norm(model)
            ep_grad_norms.append(gnorm)
            optimizer.step()
            scheduler.step()
            global_step += 1

            ep_data_loss += data_loss_val
            ep_phys_loss += phys_val
            ep_neg_input_frac += neg_frac
            ep_batches += 1
            if arm != "none" and weights.lambda_scaled > 0.0:
                total_phys_batches += 1
                if is_neg:
                    neg_phys_batches += 1
                    ep_neg_batches += 1

        val_metrics = evaluate_pno_validation(
            model,
            val_x,
            val_u,
            data_grid,
            n_val_draws=config.n_val_draws,
            batch_size=config.batch_size,
            val_seed=config.seed + config.val_seed_offset,
            chunk_draws=config.chunk_draws,
            chunk_pairs=config.chunk_pairs,
        )

        val_rel = val_metrics["val_rel_l2_mean_error"]
        if math.isfinite(val_rel) and val_rel < best_val_rel_l2:
            best_val_rel_l2 = val_rel
            best_val_es_l2 = (
                val_metrics["val_es_l2"] if math.isfinite(val_metrics["val_es_l2"]) else None
            )
            best_epoch = epoch
            best_step = global_step
            best_state = _cpu_state_dict(model)

        history.append(
            {
                "epoch": epoch,
                "step": global_step,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_es_l2": ep_data_loss / float(max(ep_batches, 1)),
                "train_phys_unscaled": ep_phys_loss / float(max(ep_batches, 1)),
                "train_phys_scaled": weights.lambda_scaled * (ep_phys_loss / float(max(ep_batches, 1))),
                "train_neg_input_fraction": ep_neg_input_frac / float(max(ep_batches, 1)),
                "train_neg_batch_count": ep_neg_batches,
                "grad_norm_mean": float(sum(ep_grad_norms) / max(len(ep_grad_norms), 1)),
                "grad_norm_max": float(max(ep_grad_norms)) if ep_grad_norms else 0.0,
                **val_metrics,
            }
        )

    wall_seconds = time.perf_counter() - t0
    peak_mem_mib = _peak_memory_mib(dev)
    last_state = _cpu_state_dict(model)
    if best_state is None:
        best_state = last_state
        best_epoch = config.epochs
        best_step = global_step
        best_val_rel_l2 = history[-1]["val_rel_l2_mean_error"]
        es_last = history[-1]["val_es_l2"]
        best_val_es_l2 = es_last if (es_last is not None and math.isfinite(es_last)) else None

    neg_batch_frac = (
        float(neg_phys_batches) / float(total_phys_batches) if total_phys_batches > 0 else 0.0
    )

    def _make_meta(epoch_val: int, step_val: int, val_rel_val: float) -> dict[str, Any]:
        m: dict[str, Any] = {
            "run_id": run_id,
            "arm": arm,
            "preconditioner": preconditioner,
            "sobolev_s": weights.sobolev_s,
            "residual_mode": residual_mode,
            "lambda_tilde": weights.lambda_tilde,
            "lambda_scaled": weights.lambda_scaled,
            "lambda_orig": weights.lambda_orig,
            "epoch": epoch_val,
            "step": step_val,
            "val_rel_l2_mean_error": val_rel_val,
            "sigma_u": float(sigma_u),
            "xi_ref": float(xi_ref),
            "l_ref_sq": float(l_ref_sq),
        }
        if extra_meta:
            m.update(extra_meta)
        return m

    best_ckpt = build_checkpoint_payload(
        model_family="pno",
        model_kwargs=model_kwargs,
        state_dict=best_state,
        member_state_dicts=None,
        meta=_make_meta(best_epoch, best_step, best_val_rel_l2),
    )
    last_ckpt = build_checkpoint_payload(
        model_family="pno",
        model_kwargs=model_kwargs,
        state_dict=last_state,
        member_state_dicts=None,
        meta=_make_meta(config.epochs, global_step, history[-1]["val_rel_l2_mean_error"]),
    )

    torch.save(best_ckpt, out_dir / "best.pt")
    torch.save(last_ckpt, out_dir / "last.pt")
    dump_json(
        out_dir / "history.json",
        {
            "run_id": run_id,
            "model_family": "pno",
            "config": asdict(config),
            "weights": asdict(weights),
            "negative_batch_fraction": neg_batch_frac,
            "wall_seconds": wall_seconds,
            "peak_memory_mib": peak_mem_mib,
            "epochs": history,
        },
    )

    # Restore best state on the passed model instance for convenience
    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()}, strict=True)

    return {
        "run_id": run_id,
        "model_family": "pno",
        "arm": arm,
        "preconditioner": preconditioner,
        "sobolev_s": weights.sobolev_s,
        "residual_mode": residual_mode,
        "lambda_tilde": weights.lambda_tilde,
        "lambda_scaled": weights.lambda_scaled,
        "lambda_orig": weights.lambda_orig,
        "checkpoint_dir": f"fits/{run_id}",
        "best_checkpoint": f"fits/{run_id}/best.pt",
        "last_checkpoint": f"fits/{run_id}/last.pt",
        "history_path": f"fits/{run_id}/history.json",
        "val_rel_l2_mean_error": best_val_rel_l2,
        "val_es_l2": best_val_es_l2,
        "best_epoch": best_epoch,
        "best_step": best_step,
        "negative_batch_fraction": neg_batch_frac,
        "wall_seconds": wall_seconds,
        "peak_memory_mib": peak_mem_mib,
    }


def train_part2_deep_ensemble(
    *,
    in_channels: int,
    width: int = DEFAULT_WIDTH,
    n_layers: int = DEFAULT_LAYERS,
    modes: int = DEFAULT_PART2_MODES,
    proj_width: int = DEFAULT_PROJ_WIDTH,
    dropout_mode: str = "none",
    dropout_p: float = 0.0,
    channel_rms: list[float] | tuple[float, ...],
    train_x: torch.Tensor,
    train_u: torch.Tensor,
    val_x: torch.Tensor,
    val_u: torch.Tensor,
    pde: str,
    arm: str,
    preconditioner: str,
    residual_mode: str,
    lambda_tilde: float,
    sigma_u: float,
    xi_ref: float,
    l_ref_sq: float,
    config: Part2TrainConfig,
    run_id: str,
    checkpoint_dir: Path | str,
    device: torch.device | str = "cpu",
    unlabeled_phys_x: torch.Tensor | None = None,
    data_phys_forcing: torch.Tensor | None = None,
    unlabeled_phys_forcing: torch.Tensor | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train a Deep Ensemble of independent deterministic `Part2FNO` members (default 5).

    Each member receives a distinct seed from `np.random.SeedSequence([config.seed, m_idx])`,
    trains with squared-L^2 MSE + deterministic physics penalty (`arm='deterministic'` or `'none'`),
    and selects its best checkpoint by validation relative L^2 error. The combined ensemble
    `best.pt` and `last.pt` are then scored on validation to report ensemble-mean relative L^2 error
    and L^2 Energy Score.
    """
    if pde not in VALID_PDES:
        raise ValueError(f"Unknown pde {pde!r}.")
    if arm not in ("none", "deterministic"):
        raise ValueError(
            f"Deep Ensemble supports arm in ('none', 'deterministic'), got {arm!r}."
        )

    dev = resolve_device(device)
    dt = resolve_dtype(config.dtype)
    train_x = train_x.to(device=dev, dtype=dt)
    train_u = train_u.to(device=dev, dtype=dt)
    val_x = val_x.to(device=dev, dtype=dt)
    val_u = val_u.to(device=dev, dtype=dt)

    data_n = int(train_x.shape[-1])
    data_grid = FourierGrid.create(n=data_n, dtype=dt, device=dev)
    data_phys_f = data_phys_forcing.to(device=dev, dtype=dt) if data_phys_forcing is not None else None
    unlab_phys_f = (
        unlabeled_phys_forcing.to(device=dev, dtype=dt) if unlabeled_phys_forcing is not None else None
    )

    use_separate_phys = unlabeled_phys_x is not None and arm != "none"
    if use_separate_phys:
        assert unlabeled_phys_x is not None
        phys_x_pool = unlabeled_phys_x.to(device=dev, dtype=dt)
        phys_n = int(phys_x_pool.shape[-1])
        phys_grid = (
            data_grid if phys_n == data_n else FourierGrid.create(n=phys_n, dtype=dt, device=dev)
        )
    else:
        phys_x_pool = None
        phys_grid = data_grid

    weights = resolve_part2_physics_weights(
        lambda_tilde=lambda_tilde,
        model_family="deep_ensemble",
        arm=arm,
        preconditioner=preconditioner,
        sigma_u=sigma_u,
        xi_ref=xi_ref,
        l_ref_sq=l_ref_sq,
    )

    n_members = int(config.n_ensemble_members)
    seed_seq = np.random.SeedSequence([int(config.seed), 90125])
    child_seqs = seed_seq.spawn(n_members)
    member_seeds = [int(cs.generate_state(1)[0]) for cs in child_seqs]

    ensemble = DeepEnsembleFNO(
        n_members=n_members,
        in_channels=in_channels,
        width=width,
        n_layers=n_layers,
        modes=modes,
        proj_width=proj_width,
        dropout_mode=dropout_mode,
        dropout_p=dropout_p,
        channel_rms=channel_rms,
        remove_mean=True,
        member_seeds=member_seeds,
        dtype=dt,
        device=dev,
    )

    n_train = int(train_x.shape[0])
    steps_per_epoch = max(1, math.ceil(n_train / config.batch_size))
    total_steps = max(1, config.epochs * steps_per_epoch)

    out_dir = Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_kwargs = extract_model_kwargs(ensemble)

    _reset_peak_memory(dev)
    t0 = time.perf_counter()

    best_member_states: list[dict[str, torch.Tensor]] = []
    last_member_states: list[dict[str, torch.Tensor]] = []
    member_best_epochs: list[int] = []
    member_best_steps: list[int] = []
    member_histories: list[list[dict[str, Any]]] = []

    for m_idx, (member, m_seed) in enumerate(zip(ensemble.members, member_seeds, strict=True)):
        optimizer = torch.optim.AdamW(
            member.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
        shuffle_gen = torch.Generator(device="cpu").manual_seed(m_seed + 10_000)
        phys_sampler = (
            _PhysicsPoolSampler(int(phys_x_pool.shape[0]), config.phys_batch_size, seed=m_seed + 77_000)
            if (use_separate_phys and phys_x_pool is not None)
            else None
        )

        m_best_rel = float("inf")
        m_best_epoch = config.epochs
        m_best_step = total_steps
        m_best_state: dict[str, torch.Tensor] | None = None
        m_step = 0
        m_hist: list[dict[str, Any]] = []

        for epoch in range(1, config.epochs + 1):
            member.train()
            perm = torch.randperm(n_train, generator=shuffle_gen)
            ep_mse = 0.0
            ep_phys = 0.0
            ep_batches = 0

            for start in range(0, n_train, config.batch_size):
                idx = perm[start : start + config.batch_size]
                xb = train_x[idx]
                ub = train_u[idx]

                optimizer.zero_grad(set_to_none=True)
                pred = member.forward_deterministic(xb)
                data_loss = deterministic_mse_loss(pred, ub, reduction="mean")

                phys_val = 0.0
                if arm == "deterministic" and weights.lambda_scaled > 0.0:
                    if use_separate_phys and phys_x_pool is not None and phys_sampler is not None:
                        data_loss.backward()
                        p_idx = phys_sampler.next_indices()
                        xp = phys_x_pool[p_idx]
                        pred_p = member.forward_deterministic(xp)
                        R_hat = compute_residual_hat(
                            pred_p, xp, pde, residual_mode, phys_grid, phys_forcing=unlab_phys_f
                        )
                        phys_res = compute_part2_physics_loss(
                            R_hat, phys_grid, arm="deterministic", sobolev_s=weights.sobolev_s
                        )
                        (weights.lambda_scaled * phys_res.mean).backward()
                        phys_val = float(phys_res.mean.detach().item())
                    else:
                        R_hat = compute_residual_hat(
                            pred, xb, pde, residual_mode, data_grid, phys_forcing=data_phys_f
                        )
                        phys_res = compute_part2_physics_loss(
                            R_hat, data_grid, arm="deterministic", sobolev_s=weights.sobolev_s
                        )
                        (data_loss + weights.lambda_scaled * phys_res.mean).backward()
                        phys_val = float(phys_res.mean.detach().item())
                else:
                    data_loss.backward()

                if config.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(member.parameters(), config.grad_clip)
                optimizer.step()
                scheduler.step()
                m_step += 1

                ep_mse += float(data_loss.detach().item())
                ep_phys += phys_val
                ep_batches += 1

            m_val = evaluate_deterministic_validation(
                member, val_x, val_u, batch_size=config.batch_size
            )
            if math.isfinite(m_val["val_rel_l2_mean_error"]) and m_val["val_rel_l2_mean_error"] < m_best_rel:
                m_best_rel = m_val["val_rel_l2_mean_error"]
                m_best_epoch = epoch
                m_best_step = m_step
                m_best_state = _cpu_state_dict(member)

            m_hist.append(
                {
                    "member": m_idx,
                    "epoch": epoch,
                    "step": m_step,
                    "train_mse_l2": ep_mse / float(max(ep_batches, 1)),
                    "train_phys_unscaled": ep_phys / float(max(ep_batches, 1)),
                    **m_val,
                }
            )

        m_last_state = _cpu_state_dict(member)
        if m_best_state is None:
            m_best_state = m_last_state
        best_member_states.append(m_best_state)
        last_member_states.append(m_last_state)
        member_best_epochs.append(m_best_epoch)
        member_best_steps.append(m_best_step)
        member_histories.append(m_hist)

    # Evaluate last ensemble on val, then best ensemble on val
    ensemble.load_member_state_dicts(
        [{k: v.to(dev) for k, v in sd.items()} for sd in last_member_states], strict=True
    )
    last_ens_val = evaluate_ensemble_validation(
        ensemble, val_x, val_u, data_grid, batch_size=config.batch_size
    )
    last_ens_state = _cpu_state_dict(ensemble)

    ensemble.load_member_state_dicts(
        [{k: v.to(dev) for k, v in sd.items()} for sd in best_member_states], strict=True
    )
    best_ens_val = evaluate_ensemble_validation(
        ensemble, val_x, val_u, data_grid, batch_size=config.batch_size
    )
    best_ens_state = _cpu_state_dict(ensemble)

    wall_seconds = time.perf_counter() - t0
    peak_mem_mib = _peak_memory_mib(dev)

    best_epoch_summary = int(round(sum(member_best_epochs) / float(n_members)))
    best_step_summary = int(round(sum(member_best_steps) / float(n_members)))

    def _make_meta(epoch_val: int, step_val: int, val_rel_val: float) -> dict[str, Any]:
        m: dict[str, Any] = {
            "run_id": run_id,
            "arm": arm,
            "preconditioner": preconditioner,
            "sobolev_s": weights.sobolev_s,
            "residual_mode": residual_mode,
            "lambda_tilde": weights.lambda_tilde,
            "lambda_scaled": weights.lambda_scaled,
            "lambda_orig": weights.lambda_orig,
            "epoch": epoch_val,
            "step": step_val,
            "val_rel_l2_mean_error": val_rel_val,
            "sigma_u": float(sigma_u),
            "xi_ref": float(xi_ref),
            "l_ref_sq": float(l_ref_sq),
            "member_seeds": member_seeds,
            "member_best_epochs": member_best_epochs,
            "member_best_steps": member_best_steps,
        }
        if extra_meta:
            m.update(extra_meta)
        return m

    best_ckpt = build_checkpoint_payload(
        model_family="deep_ensemble",
        model_kwargs=model_kwargs,
        state_dict=best_ens_state,
        member_state_dicts=best_member_states,
        meta=_make_meta(best_epoch_summary, best_step_summary, best_ens_val["val_rel_l2_mean_error"]),
    )
    last_ckpt = build_checkpoint_payload(
        model_family="deep_ensemble",
        model_kwargs=model_kwargs,
        state_dict=last_ens_state,
        member_state_dicts=last_member_states,
        meta=_make_meta(config.epochs, total_steps, last_ens_val["val_rel_l2_mean_error"]),
    )

    torch.save(best_ckpt, out_dir / "best.pt")
    torch.save(last_ckpt, out_dir / "last.pt")
    dump_json(
        out_dir / "history.json",
        {
            "run_id": run_id,
            "model_family": "deep_ensemble",
            "config": asdict(config),
            "weights": asdict(weights),
            "member_seeds": member_seeds,
            "member_best_epochs": member_best_epochs,
            "member_best_steps": member_best_steps,
            "ensemble_best_val": best_ens_val,
            "ensemble_last_val": last_ens_val,
            "wall_seconds": wall_seconds,
            "peak_memory_mib": peak_mem_mib,
            "member_histories": member_histories,
        },
    )

    return {
        "run_id": run_id,
        "model_family": "deep_ensemble",
        "arm": arm,
        "preconditioner": preconditioner,
        "sobolev_s": weights.sobolev_s,
        "residual_mode": residual_mode,
        "lambda_tilde": weights.lambda_tilde,
        "lambda_scaled": weights.lambda_scaled,
        "lambda_orig": weights.lambda_orig,
        "checkpoint_dir": f"fits/{run_id}",
        "best_checkpoint": f"fits/{run_id}/best.pt",
        "last_checkpoint": f"fits/{run_id}/last.pt",
        "history_path": f"fits/{run_id}/history.json",
        "val_rel_l2_mean_error": best_ens_val["val_rel_l2_mean_error"],
        "val_es_l2": best_ens_val["val_es_l2"],
        "best_epoch": best_epoch_summary,
        "best_step": best_step_summary,
        "negative_batch_fraction": 0.0,
        "wall_seconds": wall_seconds,
        "peak_memory_mib": peak_mem_mib,
    }


# ---------------------------------------------------------------------------
# Validation lambda selection from 1-seed sweep (§4.1 guardrail 3 & §4.3)
# ---------------------------------------------------------------------------

DEFAULT_BASE_LAMBDA_GRID: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0)
DEFAULT_EDGE_REL_TOL: float = 0.005


def _matches_grid_value(val: float, grid_val: float) -> bool:
    return math.isclose(val, grid_val, rel_tol=1e-9, abs_tol=1e-12)


def select_best_lambda_from_runs(
    runs: list[dict[str, Any]],
    *,
    base_grid: Sequence[float] = DEFAULT_BASE_LAMBDA_GRID,
    edge_rel_tol: float = DEFAULT_EDGE_REL_TOL,
) -> dict[str, dict[str, Any]]:
    """Select validation-optimal `lambda_tilde*` per `(model_family, arm, preconditioner, residual_mode)`.

    Uses minimum finite `val_rel_l2_mean_error` strictly per §4.1 guardrail 3, and applies the
    §4.3 edge-of-grid rule:
      1. Identify the best finite base-grid run (falling back to all runs if no base-grid runs
         exist for that group, e.g. smoke runs).
      2. If the best base-grid run sits at the lower or upper boundary of `base_grid`, set
         `boundary_hit=True`. If an extension run exists on the corresponding side (`< min(base_grid)`
         or `> max(base_grid)`), adopt the best extension run only if
         `ext_err < boundary_err * (1.0 - edge_rel_tol)` (strictly > 0.5% relative improvement);
         otherwise retain the boundary run and record `extension_adopted=False`.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        val_err = run.get("val_rel_l2_mean_error")
        if val_err is None or not math.isfinite(float(val_err)):
            continue
        gkey = group_key_for_run(
            run["model_family"],
            run["arm"],
            run["preconditioner"],
            run["residual_mode"],
        )
        grouped.setdefault(gkey, []).append(run)

    base_sorted = tuple(sorted(float(v) for v in base_grid))
    lower_bound = base_sorted[0] if base_sorted else None
    upper_bound = base_sorted[-1] if base_sorted else None

    best_by_group: dict[str, dict[str, Any]] = {}
    for gkey, group_runs in grouped.items():
        first_arm = group_runs[0]["arm"]
        if first_arm == "none":
            chosen = min(group_runs, key=lambda r: float(r["val_rel_l2_mean_error"]))
            boundary_hit = False
            boundary_side: str | None = None
            extension_evaluated = False
            extension_adopted = False
        else:
            base_runs = [
                r
                for r in group_runs
                if any(_matches_grid_value(float(r["lambda_tilde"]), g) for g in base_sorted)
            ]
            if base_runs and lower_bound is not None and upper_bound is not None:
                best_base = min(base_runs, key=lambda r: float(r["val_rel_l2_mean_error"]))
                best_base_lt = float(best_base["lambda_tilde"])
                best_base_err = float(best_base["val_rel_l2_mean_error"])
                at_lower = _matches_grid_value(best_base_lt, lower_bound)
                at_upper = _matches_grid_value(best_base_lt, upper_bound)
                boundary_hit = bool(at_lower or at_upper)
                boundary_side = "lower" if at_lower else ("upper" if at_upper else None)

                if at_lower:
                    ext_runs = [
                        r
                        for r in group_runs
                        if float(r["lambda_tilde"]) < lower_bound * (1.0 - 1e-9)
                    ]
                elif at_upper:
                    ext_runs = [
                        r
                        for r in group_runs
                        if float(r["lambda_tilde"]) > upper_bound * (1.0 + 1e-9)
                    ]
                else:
                    ext_runs = []

                extension_evaluated = len(ext_runs) > 0
                if extension_evaluated:
                    best_ext = min(ext_runs, key=lambda r: float(r["val_rel_l2_mean_error"]))
                    ext_err = float(best_ext["val_rel_l2_mean_error"])
                    if ext_err < best_base_err * (1.0 - float(edge_rel_tol)):
                        chosen = best_ext
                        extension_adopted = True
                    else:
                        chosen = best_base
                        extension_adopted = False
                else:
                    chosen = best_base
                    extension_adopted = False
            else:
                chosen = min(group_runs, key=lambda r: float(r["val_rel_l2_mean_error"]))
                boundary_hit = False
                boundary_side = None
                extension_evaluated = False
                extension_adopted = False

        best_by_group[gkey] = {
            "group_key": gkey,
            "model_family": chosen["model_family"],
            "arm": chosen["arm"],
            "preconditioner": chosen["preconditioner"],
            "sobolev_s": float(chosen["sobolev_s"]),
            "residual_mode": chosen["residual_mode"],
            "lambda_tilde": float(chosen["lambda_tilde"]),
            "lambda_scaled": float(chosen["lambda_scaled"]),
            "lambda_orig": float(chosen["lambda_orig"]),
            "run_id": chosen["run_id"],
            "val_rel_l2_mean_error": float(chosen["val_rel_l2_mean_error"]),
            "val_es_l2": chosen.get("val_es_l2"),
            "boundary_hit": boundary_hit,
            "boundary_side": boundary_side,
            "extension_evaluated": extension_evaluated,
            "extension_adopted": extension_adopted,
            "edge_rel_tol": float(edge_rel_tol),
        }
    return best_by_group


def select_best_lambda_from_sweeps(
    sweep_dirs: Path | str | Sequence[Path | str],
    *,
    base_grid: Sequence[float] = DEFAULT_BASE_LAMBDA_GRID,
    edge_rel_tol: float = DEFAULT_EDGE_REL_TOL,
) -> dict[str, dict[str, Any]]:
    """Read and merge `manifest.json` from one or more 1-seed sweep directories and select `lambda_tilde*`."""
    paths = [sweep_dirs] if isinstance(sweep_dirs, (Path, str)) else list(sweep_dirs)
    if not paths:
        raise ValueError("Expected at least one sweep directory.")

    merged_runs: list[dict[str, Any]] = []
    for sweep_dir in paths:
        p = Path(sweep_dir)
        manifest_path = p if p.is_file() else (p / "manifest.json")
        if not manifest_path.exists():
            raise FileNotFoundError(f"Sweep manifest not found at {manifest_path}.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        runs = manifest.get("runs", [])
        if not runs:
            raise ValueError(f"Sweep manifest {manifest_path} contains no runs.")
        merged_runs.extend(runs)

    return select_best_lambda_from_runs(
        merged_runs,
        base_grid=base_grid,
        edge_rel_tol=edge_rel_tol,
    )


def select_best_lambda_from_sweep(
    sweep_dir: Path | str | Sequence[Path | str],
    *,
    base_grid: Sequence[float] = DEFAULT_BASE_LAMBDA_GRID,
    edge_rel_tol: float = DEFAULT_EDGE_REL_TOL,
) -> dict[str, dict[str, Any]]:
    """Read `manifest.json` from one (or more) 1-seed sweep directories and return validation-optimal lambda_tilde* per group."""
    return select_best_lambda_from_sweeps(
        sweep_dir,
        base_grid=base_grid,
        edge_rel_tol=edge_rel_tol,
    )
