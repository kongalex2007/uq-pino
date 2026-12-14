"""Setting 2 splits. Sigma_u is computed from the training solutions only.

Validation and test inputs keep a fixed family of hidden completions. Training uses
one completion per input, matching the energy-score label. Checkpointing later uses
completion 0 of each validation input.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from uq_pino.fourier import irfft2_norm
from uq_pino.poisson import PoissonSetting2

N_TRAIN = 1000
N_VAL = 200
N_TEST = 400
N_COMPLETIONS = 8
FORMAT_VERSION = 1


def primary_targets(solutions: torch.Tensor) -> torch.Tensor:
    """Return one label per input. Completion 0 is the label when a family is stored."""
    if solutions.ndim == 3:
        return solutions
    if solutions.ndim == 4:
        return solutions[:, 0]
    raise ValueError(f"Expected solutions of shape (n, n, n) or (n, draws, n, n), got {tuple(solutions.shape)}.")


def refresh_training_targets(
    setting: PoissonSetting2,
    train_mean: torch.Tensor,
    sigma_u: float,
    seed: int,
) -> torch.Tensor:
    """Redraw only the hidden solution, keeping the original scaled training means.

    Draw in dataset order before shuffling, so the same seed pairs labels across
    models, batch sizes and physics arms without consuming model randomness.
    """
    generator = torch.Generator(device=setting.grid.device).manual_seed(seed)
    _, hidden_hat = setting.sample_hidden_forcing((len(train_mean),), generator)
    hidden = irfft2_norm(setting.solve_hat(hidden_hat), setting.grid.n)
    return train_mean + hidden / sigma_u


def batch_indices(
    n_items: int,
    batch_size: int,
    generator: torch.Generator | None = None,
    shuffle: bool = False,
):
    """Yield index tensors covering 0..n_items-1."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if shuffle:
        order = torch.randperm(n_items, generator=generator)
    else:
        order = torch.arange(n_items)
    for start in range(0, n_items, batch_size):
        yield order[start : start + batch_size]


def _completion_split(
    setting: PoissonSetting2,
    n_inputs: int,
    n_completions: int,
    sigma_u: float,
    obs_seed: int,
    hidden_seed: int,
) -> dict[str, torch.Tensor]:
    obs_gen = torch.Generator(device=setting.grid.device).manual_seed(obs_seed)
    f_obs, _ = setting.sample_observed_forcing((n_inputs,), generator=obs_gen)
    hidden_gen = torch.Generator(device=setting.grid.device).manual_seed(hidden_seed)
    draws = setting.sample_oracle_completions(
        f_obs,
        n_draws=n_completions,
        generator=hidden_gen,
        sigma_u=sigma_u,
    )
    return {
        "f_obs": draws["f_obs"],
        "u": draws["u"],
        "m_star": draws["m_star"],
    }


def build_splits(
    setting: PoissonSetting2,
    n_train: int = N_TRAIN,
    n_val: int = N_VAL,
    n_test: int = N_TEST,
    n_completions: int = N_COMPLETIONS,
    seed: int = 0,
) -> dict[str, Any]:
    """Draw train, validation, and test data and scale every field by the training RMS."""
    if min(n_train, n_val, n_test, n_completions) < 1:
        raise ValueError("Split sizes and the completion count must be positive.")
    train = setting.sample_training_pairs(n_samples=n_train, seed=seed)
    sigma_u = float(train["sigma_u"])
    payload: dict[str, Any] = {
        "format": FORMAT_VERSION,
        "seed": seed,
        "sigma_u": sigma_u,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "n_completions": n_completions,
        "n": setting.grid.n,
        "obs_max_k": setting.grid.obs_max_k,
        "hid_max_k": setting.grid.hid_max_k,
        "hidden_energy_fraction": setting.hidden_energy_fraction,
        "seeds": {
            "train": seed,
            "val_obs": seed + 1000,
            "val_hidden": seed + 2000,
            "test_obs": seed + 3000,
            "test_hidden": seed + 4000,
        },
        "train": {
            "f_obs": train["f_obs"],
            "u": train["u"],
            "m_star": train["m_star"],
        },
        "val": _completion_split(
            setting,
            n_val,
            n_completions,
            sigma_u,
            obs_seed=seed + 1000,
            hidden_seed=seed + 2000,
        ),
        "test": _completion_split(
            setting,
            n_test,
            n_completions,
            sigma_u,
            obs_seed=seed + 3000,
            hidden_seed=seed + 4000,
        ),
    }
    return payload


def save_splits(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_splits(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu", weights_only=False)


def splits_match(payload: dict[str, Any], n_train: int, n_val: int, n_test: int, n_completions: int, seed: int) -> bool:
    return (
        payload.get("format") == FORMAT_VERSION
        and payload.get("seed") == seed
        and payload.get("n_train") == n_train
        and payload.get("n_val") == n_val
        and payload.get("n_test") == n_test
        and payload.get("n_completions") == n_completions
    )
