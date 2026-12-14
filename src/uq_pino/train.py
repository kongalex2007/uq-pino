"""Matched AdamW training for the six Setting 2 physics arms.

Every arm minimizes the combined energy score with D=16 draws. Physics, when present,
uses those same draws: all 16 for the sample, masked, and unbiased arms, and the first
4 or all 16 for the finite-mean arms. Lambda is never divided by M. The unbiased
estimator is not clamped.

Checkpoint rule: train for a fixed epoch budget. Keep the weights with the lowest
mean validation objective (energy score + lambda * physics) on completion 0, and
also keep the final epoch. There is no early stopping, so arms share an optimization
budget when they share this config.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from uq_pino.data import batch_indices
from uq_pino.fourier import FourierGrid
from uq_pino.losses import (
    combined_energy_score,
    compute_T_diagnostics,
    physics_loss_finite_mean,
    physics_loss_full_sample,
    physics_loss_observed_sample,
    physics_loss_unbiased_mean,
    poisson_residual_hat,
)

PHYSICS_ARMS: tuple[str, ...] = (
    "none",
    "full_sample",
    "mean_4",
    "mean_16",
    "unbiased_mean",
    "observed_sample",
)

CHECKPOINT_RULE = (
    "Fixed epoch budget shared by arms that use this config. "
    "Checkpoint the lowest mean validation objective, energy score plus lambda times physics, "
    "evaluated with the training draw count on validation completion 0. "
    "Also save the final epoch and any requested common steps. No early stopping."
)


@dataclass
class TrainConfig:
    arm: str
    lambda_scaled: float
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    train_draws: int = 16
    val_draws: int = 16
    seed: int = 0
    max_steps: int | None = None
    model_name: str = "model"
    run_validation: bool = True
    first_epoch_val_every: int = 0
    validation_seed: int | None = None
    save_steps: tuple[int, ...] = ()


def effective_lambda(arm: str, lambda_scaled: float) -> float:
    if arm not in PHYSICS_ARMS:
        raise ValueError(f"Unknown physics arm {arm!r}. Expected one of {PHYSICS_ARMS}.")
    if arm == "none":
        return 0.0
    if lambda_scaled < 0.0:
        raise ValueError(f"lambda_scaled must be non-negative, got {lambda_scaled}.")
    return float(lambda_scaled)


def physics_per_input(arm: str, residual_hat: torch.Tensor, grid: FourierGrid) -> torch.Tensor:
    """Physics penalty per input, before multiplication by lambda."""
    if arm not in PHYSICS_ARMS:
        raise ValueError(f"Unknown physics arm {arm!r}. Expected one of {PHYSICS_ARMS}.")
    draws = residual_hat.shape[-3]
    if arm == "none":
        return torch.zeros(residual_hat.shape[:-3], dtype=residual_hat.real.dtype, device=residual_hat.device)
    if arm == "full_sample":
        return physics_loss_full_sample(residual_hat, grid)
    if arm == "mean_4":
        if draws < 4:
            raise ValueError(f"Finite-mean physics of 4 draws requires at least 4 predictions, got {draws}.")
        return physics_loss_finite_mean(residual_hat, grid, n_mean=4)
    if arm == "mean_16":
        if draws < 16:
            raise ValueError(f"Finite-mean physics of 16 draws requires at least 16 predictions, got {draws}.")
        return physics_loss_finite_mean(residual_hat, grid, n_mean=16)
    if arm == "unbiased_mean":
        return physics_loss_unbiased_mean(residual_hat, grid)
    if arm == "observed_sample":
        return physics_loss_observed_sample(residual_hat, grid)
    raise ValueError(f"Unhandled physics arm {arm!r}.")


def _process_peak_bytes() -> int | None:
    """Peak resident set size of this process. Linux reports kilobytes; macOS reports bytes."""
    try:
        import resource
    except ImportError:
        return None
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return peak
    return peak * 1024


def _grad_norm(model: torch.nn.Module) -> float:
    total = 0.0
    for param in model.parameters():
        if param.grad is None:
            continue
        total += float(torch.linalg.vector_norm(param.grad.detach().reshape(-1)).item()) ** 2
    return math.sqrt(total)


def _move(batch: torch.Tensor, grid: FourierGrid) -> torch.Tensor:
    return batch.to(device=grid.device, dtype=grid.dtype)


def _objective(
    model: torch.nn.Module,
    f_obs: torch.Tensor,
    target: torch.Tensor,
    grid: FourierGrid,
    arm: str,
    lam: float,
    n_draws: int,
    with_predictions: bool = False,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    predictions = model.sample(f_obs, n_draws, grid, generator=generator)
    score = combined_energy_score(predictions, target, grid)
    if arm == "none":
        physics = torch.zeros(f_obs.shape[0], dtype=f_obs.dtype, device=f_obs.device)
    else:
        residual = poisson_residual_hat(predictions, f_obs, grid)
        physics = physics_per_input(arm, residual, grid)
    per_input = score.total + lam * physics
    parts = {
        "energy": score.total.detach(),
        "field": score.field.detach(),
        "pair": score.pair_sum.detach(),
        "physics": physics.detach(),
    }
    if with_predictions:
        parts["predictions"] = predictions.detach()
    return per_input, parts


def _means(store: dict[str, float], n_seen: int) -> dict[str, float]:
    if n_seen == 0:
        raise ValueError("Cannot average an empty split.")
    return {
        "energy": store["energy"] / n_seen,
        "field": store["field"] / n_seen,
        "pair": store["pair"] / n_seen,
        "physics": store["physics"] / n_seen,
        "neg_frac": store["neg"] / n_seen,
    }


@torch.no_grad()
def _validate(
    model: torch.nn.Module,
    f_obs: torch.Tensor,
    target: torch.Tensor,
    grid: FourierGrid,
    arm: str,
    lam: float,
    n_draws: int,
    batch_size: int,
    seed: int | None = None,
) -> dict[str, float]:
    model.eval()
    generator = None if seed is None else torch.Generator(device=grid.device).manual_seed(seed)
    store = {"energy": 0.0, "field": 0.0, "pair": 0.0, "physics": 0.0, "neg": 0.0}
    t_h = 0.0
    t_c = 0.0
    n_seen = 0
    for index in batch_indices(f_obs.shape[0], batch_size, shuffle=False):
        f_batch = _move(f_obs[index], grid)
        y_batch = _move(target[index], grid)
        _per_input, parts = _objective(
            model, f_batch, y_batch, grid, arm, lam, n_draws, with_predictions=True, generator=generator
        )
        weighted = parts["energy"] + lam * parts["physics"]
        store["energy"] += float(parts["energy"].sum().item())
        store["field"] += float(parts["field"].sum().item())
        store["pair"] += float(parts["pair"].sum().item())
        store["physics"] += float(parts["physics"].sum().item())
        store["neg"] += float((parts["physics"] < 0).sum().item())
        store_loss = float(weighted.sum().item())
        store["loss"] = store.get("loss", 0.0) + store_loss
        diag = compute_T_diagnostics(parts["predictions"], grid)
        t_h += float(diag.T_H.sum().item())
        t_c += float(diag.T_H_comp.sum().item())
        n_seen += int(index.numel())
    averaged = _means(store, n_seen)
    averaged["objective"] = store["loss"] / n_seen
    averaged["T_H"] = t_h / n_seen
    averaged["T_Hc"] = t_c / n_seen
    return averaged


def train_model(
    model: torch.nn.Module,
    grid: FourierGrid,
    f_train: torch.Tensor,
    y_train: torch.Tensor,
    f_val: torch.Tensor,
    y_val: torch.Tensor,
    config: TrainConfig,
    out_dir: Path | None = None,
    t_star: float | None = None,
    refresh_targets: Callable[[int], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Fit one arm and restore its best checkpoint. Optional redraws start at epoch index 1."""
    if config.arm not in PHYSICS_ARMS:
        raise ValueError(f"Unknown physics arm {config.arm!r}.")
    if config.epochs < 1:
        raise ValueError(f"epochs must be positive, got {config.epochs}.")
    if config.first_epoch_val_every < 0:
        raise ValueError("first_epoch_val_every must be non-negative.")
    if config.first_epoch_val_every and config.validation_seed is None:
        raise ValueError("Extra validation requires a separate validation_seed.")
    if f_train.shape[0] == 0 or f_val.shape[0] == 0:
        raise ValueError("Training and validation splits must be non-empty.")
    save_steps = set(config.save_steps)
    if any(step < 1 for step in save_steps):
        raise ValueError("save_steps must be positive optimizer step counts.")
    if save_steps and out_dir is None:
        raise ValueError("save_steps requires out_dir.")
    model.check_grid(grid)
    lam = effective_lambda(config.arm, config.lambda_scaled)

    torch.manual_seed(config.seed)
    shuffle = torch.Generator().manual_seed(config.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    use_cuda = grid.device.type == "cuda"
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(grid.device)

    history: list[dict[str, Any]] = []
    best_objective = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    best_step = -1
    validation: list[dict[str, Any]] = []
    saved_steps: list[int] = []
    steps = 0
    finite = True
    truncated = False
    started = time.perf_counter()

    def validate_checkpoint(epoch: int) -> dict[str, float]:
        nonlocal best_objective, best_state, best_epoch, best_step, finite
        metrics = _validate(
            model, f_val, y_val, grid, config.arm, lam, config.val_draws,
            config.batch_size, config.validation_seed,
        )
        validation.append({"epoch": epoch, "step": steps, **metrics})
        if not all(math.isfinite(x) for x in metrics.values()):
            finite = False
        elif metrics["objective"] < best_objective:
            best_objective = metrics["objective"]
            best_epoch, best_step = epoch, steps
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        return metrics

    for epoch in range(config.epochs):
        model.train()
        epoch_started = time.perf_counter()
        targets = refresh_targets(epoch) if epoch and refresh_targets is not None else y_train
        if targets.shape != y_train.shape:
            raise ValueError("Refreshed targets must retain the original training shape.")
        store = {"energy": 0.0, "field": 0.0, "pair": 0.0, "physics": 0.0, "neg": 0.0, "loss": 0.0}
        grad_norm = 0.0
        max_grad_norm = 0.0
        negative_batches = batches = 0
        n_seen = 0
        lr = float(optimizer.param_groups[0]["lr"])
        for index in batch_indices(f_train.shape[0], config.batch_size, generator=shuffle, shuffle=True):
            if config.max_steps is not None and steps >= config.max_steps:
                truncated = True
                break
            f_batch = _move(f_train[index], grid)
            y_batch = _move(targets[index], grid)
            optimizer.zero_grad(set_to_none=True)
            per_input, parts = _objective(model, f_batch, y_batch, grid, config.arm, lam, config.train_draws)
            loss = per_input.mean()
            if not torch.isfinite(loss):
                finite = False
                break
            loss.backward()
            grad_norm = _grad_norm(model)
            if not math.isfinite(grad_norm):
                finite = False
                break
            max_grad_norm = max(max_grad_norm, grad_norm)
            batches += 1
            negative_batches += int(parts["physics"].mean().item() < 0)
            optimizer.step()
            weighted = parts["energy"] + lam * parts["physics"]
            store["loss"] += float(weighted.sum().item())
            store["energy"] += float(parts["energy"].sum().item())
            store["field"] += float(parts["field"].sum().item())
            store["pair"] += float(parts["pair"].sum().item())
            store["physics"] += float(parts["physics"].sum().item())
            store["neg"] += float((parts["physics"] < 0).sum().item())
            n_seen += int(index.numel())
            steps += 1
            if steps in save_steps:
                out_dir.mkdir(parents=True, exist_ok=True)
                state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                torch.save({"model": state, "epoch": epoch, "step": steps}, out_dir / f"step_{steps:06d}.pt")
                saved_steps.append(steps)
            if (
                epoch == 0 and config.run_validation and config.first_epoch_val_every
                and steps % config.first_epoch_val_every == 0
                and n_seen < len(f_train)
                and (config.max_steps is None or steps < config.max_steps)
            ):
                check = validate_checkpoint(epoch)
                print(f"  step {steps}  val {check['objective']:.4f}  T_H={check['T_H']:.4e}")
                if not finite:
                    break
                model.train()
        if n_seen == 0 and not truncated:
            finite = False
        train_means = _means(store, n_seen) if n_seen else {
            "energy": math.nan,
            "field": math.nan,
            "pair": math.nan,
            "physics": math.nan,
            "neg_frac": math.nan,
        }
        train_loss = store["loss"] / n_seen if n_seen else math.nan
        val_means = validate_checkpoint(epoch) if config.run_validation and finite and n_seen else None
        scheduler.step()
        elapsed = time.perf_counter() - epoch_started
        row: dict[str, Any] = {
            "epoch": epoch,
            "lr": lr,
            "steps": steps,
            "train_loss": train_loss,
            "train_energy": train_means["energy"],
            "train_field": train_means["field"],
            "train_pair": train_means["pair"],
            "train_physics": train_means["physics"],
            "train_neg_frac": train_means["neg_frac"],
            "train_neg_batch_frac": negative_batches / batches if batches else math.nan,
            "max_grad_norm": max_grad_norm,
            "grad_norm": grad_norm,
            "seconds": elapsed,
            "finite": finite,
        }
        if val_means is not None:
            row["val_objective"] = val_means["objective"]
            row["val_energy"] = val_means["energy"]
            row["val_field"] = val_means["field"]
            row["val_pair"] = val_means["pair"]
            row["val_physics"] = val_means["physics"]
            row["val_neg_frac"] = val_means["neg_frac"]
            row["val_T_H"] = val_means["T_H"]
            row["val_T_Hc"] = val_means["T_Hc"]
        history.append(row)
        ratio = ""
        if val_means is not None and t_star:
            ratio = f"  T_H/T*={val_means['T_H'] / t_star:.3f}"
        if val_means is not None:
            val_text = f"{val_means['objective']:.4f}"
        elif config.run_validation:
            val_text = "nan"
        else:
            val_text = "skipped"
        neg_text = f"  neg={train_means['neg_frac']:.2f}" if config.arm == "unbiased_mean" else ""
        weighted_physics = train_means["physics"] * lam
        phys_text = f"phys {weighted_physics:.4f}"
        if lam != 0.0:
            phys_text += f", raw {train_means['physics']:.3e}"
        print(
            f"  [{config.model_name}/{config.arm}] epoch {epoch:03d}  lr={lr:.3e}  "
            f"train {train_loss:.4f} (field {train_means['field']:.4f}, pair {train_means['pair']:.4f}, "
            f"{phys_text}){neg_text}  val {val_text}{ratio}  "
            f"grad={grad_norm:.2e}  {elapsed:.1f}s"
        )
        if epoch == 0 and config.max_steps is None and not config.first_epoch_val_every:
            print(
                f"  first-epoch time {elapsed:.2f}s; "
                f"projected {elapsed * config.epochs:.1f}s for {config.epochs} epochs"
            )
        if not finite or truncated or (config.max_steps is not None and steps >= config.max_steps):
            break

    total_seconds = time.perf_counter() - started
    peak_cuda = int(torch.cuda.max_memory_allocated(grid.device)) if use_cuda else 0
    last_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict({key: value.to(grid.device) for key, value in best_state.items()})

    summary: dict[str, Any] = {
        "model_name": config.model_name,
        "arm": config.arm,
        "lambda_scaled": lam,
        "epochs_requested": config.epochs,
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "best_step": best_step,
        "best_val_objective": None if best_epoch < 0 else best_objective,
        "finite": finite,
        "truncated": truncated,
        "steps": steps,
        "saved_steps": saved_steps,
        "seconds": total_seconds,
        "seconds_first_epoch": history[0]["seconds"] if history else None,
        "peak_rss_bytes": _process_peak_bytes(),
        "peak_cuda_bytes": peak_cuda,
        "checkpoint_rule": CHECKPOINT_RULE,
        "history": history,
        "config": {
            "lr": config.lr,
            "weight_decay": config.weight_decay,
            "batch_size": config.batch_size,
            "train_draws": config.train_draws,
            "val_draws": config.val_draws,
            "seed": config.seed,
            "max_steps": config.max_steps,
            "run_validation": config.run_validation,
            "validation_seed": config.validation_seed,
            "first_epoch_val_every": config.first_epoch_val_every,
            "save_steps": sorted(save_steps),
            "refresh_after_first_epoch": refresh_targets is not None,
        },
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model": last_state, "summary": _disk_summary(summary)}, out_dir / "last.pt")
        if best_state is not None:
            torch.save({"model": best_state, "epoch": best_epoch, "step": best_step,
                        "val_objective": best_objective}, out_dir / "best.pt")
        if validation:
            (out_dir / "validation.json").write_text(_json(validation))
        (out_dir / "history.json").write_text(_json(history))
        (out_dir / "metrics.json").write_text(_json(_disk_summary(summary)))
    return summary


def _disk_summary(summary: dict[str, Any]) -> dict[str, Any]:
    kept = dict(summary)
    kept.pop("history", None)
    return kept


def _json(payload: Any) -> str:
    import json

    def sanitize(value: Any) -> Any:
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if isinstance(value, dict):
            return {key: sanitize(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [sanitize(item) for item in value]
        return value

    return json.dumps(sanitize(payload), indent=2) + "\n"
