#!/usr/bin/env python3
"""Validation-only, paired diagnostic for hidden-label memorization in Setting 2.

Both runs see the stored pairs in epoch one. Then 'fixed' repeats those pairs
while 'fresh' redraws one independent hidden solution per training input per
epoch. Compare final weights as well as best weights: the latter may predate
the intervention. This ablation changes label exposure and the FNO learning
rate relative to attempt_004 and cannot replace the original project protocol.

Run from the repo root with uv run python scripts/train_recovery.py [--smoke].
Use --all-arms on seed 0 for exploratory physics comparisons at the frozen weight.
FNO weights are also saved and scored at common optimizer steps (default 250
and 375) so arms can be compared at matched steps as well as at selection.

Replication: --seed N --all-arms builds or loads data/setting2_seedN.pt with
the reference split sizes and trains under the frozen protocol without a new
lambda pilot. The reference weight is carried in original units, lambda_scaled =
lambda_orig * sigma_u of the new training split. Results go to
runs/section_5_2/seedN/.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from train_baselines import EVAL_SEED_OFFSET, cpu_state, dump_json, reserve_attempt
from uq_pino.data import (
    batch_indices, build_splits, load_splits, primary_targets, refresh_training_targets, save_splits,
    splits_match,
)
from uq_pino.fourier import FourierGrid
from uq_pino.gates import EvalResult, apply_recovery_gates, eval_to_dict, evaluate_model, gate_to_dict, paired_delta
from uq_pino.models import DEFAULT_WIDTH, LatentFNO, LinearFourierOperator
from uq_pino.poisson import PoissonSetting2
from uq_pino.train import PHYSICS_ARMS, TrainConfig, train_model

ROOT = Path("runs/section_5_2/seed0")
REFRESH_SEED = 100_000
VALIDATION_SEED = 40_000
PROBE_SEED = 60_000
# Frozen replication protocol (PINO-Class-Project v3.md, "Frozen protocol for replication").
FROZEN = {
    "lr_fno": 2e-4, "fno_epochs": 40, "linear_epochs": 80, "first_epoch_val_every": 25,
    "fno_save_steps": [250, 375], "width": DEFAULT_WIDTH, "weight_decay": 1e-4, "all_arms": True,
}
FROZEN_SIZES = {"n_train": 1000, "n_val": 200, "n_test": 400, "n_completions": 8}


def refresh_seed(seed: int, epoch: int) -> int:
    """Pair arms by epoch without shifting one replication's draws into the next."""
    if seed == 0:
        return REFRESH_SEED + epoch  # Preserve the historical development stream.
    sequence = np.random.SeedSequence([REFRESH_SEED, seed, epoch])
    return int(sequence.generate_state(1)[0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "attempt_004")
    parser.add_argument("--out-dir", type=Path, help="Parent for a new attempt_NNN directory.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--lr-fno", type=float, default=2e-4)
    parser.add_argument("--fno-epochs", type=int, default=40)
    parser.add_argument("--linear-epochs", type=int, default=80)
    parser.add_argument("--first-epoch-val-every", type=int, default=25, help="FNO optimizer steps.")
    parser.add_argument("--fno-save-steps", type=int, nargs="*", default=[250, 375],
                        help="FNO optimizer steps to save and score in every arm.")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="Optional FNO capacity ablation.")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--all-arms", action="store_true", help="Default is the two data-only controls per model.")
    parser.add_argument("--smoke", action="store_true", help="Tiny in-memory run without a reference.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Replication seed. Default: the reference seed and its stored splits.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Where replication splits live.")
    args = parser.parse_args()
    if args.smoke and args.seed is not None:
        parser.error("--smoke does not take --seed.")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be non-negative.")
    if args.smoke:
        args.width = 4
        args.linear_epochs = args.fno_epochs = 2
        args.first_epoch_val_every = 1
        args.fno_save_steps = [2, 3]
    args.fno_save_steps = sorted(set(args.fno_save_steps))
    if any(step < 1 for step in args.fno_save_steps):
        parser.error("--fno-save-steps must be positive.")
    if min(args.width, args.first_epoch_val_every) < 1 or min(args.fno_epochs, args.linear_epochs) < 2:
        parser.error("Use positive width and validation interval, and at least two epochs per model.")
    if not math.isfinite(args.lr_fno) or args.lr_fno <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("Use a positive finite learning rate and nonnegative finite weight decay.")
    args.frozen_protocol = (not args.smoke) and all(getattr(args, key) == value for key, value in FROZEN.items())
    return args


def load_frozen(path: Path, setting: PoissonSetting2) -> tuple[dict, dict]:
    """Read the reference run's arguments and validated frozen weight."""
    source = json.loads((path / "arguments.json").read_text())
    frozen = json.loads((path / "frozen_lambda.json").read_text())
    lam = frozen.get("lambda_scaled_frozen")
    if (not frozen.get("scientific_run") or frozen.get("status") != "validated"
            or lam is None or not math.isfinite(lam) or lam <= 0):
        raise ValueError(f"Expected a validated positive frozen lambda in {path}.")
    if not math.isclose(frozen["T_star_scaled"] * frozen["sigma_u"] ** 2, setting.T_star_unscaled, rel_tol=1e-9):
        raise ValueError("Frozen weight was calibrated on a different Setting 2 spectrum.")
    return source, frozen


def replication_lambda(frozen: dict, sigma_u: float) -> float:
    """Carry the frozen weight in original units to a split with training RMS sigma_u.

    The scaled objective is ES(u)/sigma_u + lambda_scaled/sigma_u^2 ||Lu - f||^2, proportional to
    ES(u) + lambda_orig ||Lu - f||^2 with lambda_orig = lambda_scaled / sigma_u. Holding lambda_orig
    fixed gives every seed the same original-units problem. At the reference sigma_u this returns
    lambda_scaled_frozen exactly.
    """
    lam_orig = frozen["lambda_orig"]
    if not math.isclose(lam_orig, frozen["lambda_scaled_frozen"] / frozen["sigma_u"], rel_tol=1e-9):
        raise ValueError("lambda_orig does not equal lambda_scaled_frozen / sigma_u in the reference.")
    if not (math.isfinite(sigma_u) and sigma_u > 0):
        raise ValueError(f"sigma_u must be positive and finite, got {sigma_u}.")
    return lam_orig * sigma_u


def seed_splits(setting: PoissonSetting2, source: dict, seed: int, data_dir: Path) -> dict:
    """Load or build replication splits with the reference sizes. Never overwrite a mismatch."""
    sizes = {key: source[key] for key in ("n_train", "n_val", "n_test", "n_completions")}
    path = data_dir / f"setting2_seed{seed}.pt"
    if path.exists():
        data = load_splits(path)
        if not splits_match(data, seed=seed, **sizes):
            raise ValueError(f"{path} exists with different sizes or seed. Move it aside to rebuild.")
        print(f"Loaded splits from {path}")
    else:
        data = build_splits(setting, seed=seed, **sizes)
        save_splits(data, path)
        print(f"Saved splits to {path}")
    if (data["n"], data["obs_max_k"], data["hid_max_k"], data["hidden_energy_fraction"]) != (
        setting.grid.n, setting.grid.obs_max_k, setting.grid.hid_max_k, setting.hidden_energy_fraction
    ):
        raise ValueError(f"{path} uses a different Setting 2 grid or spectrum.")
    return data


def load_reference(path: Path, setting: PoissonSetting2) -> tuple[dict, float]:
    """Reuse the pilot's data and scaled lambda. Never regenerate or recalibrate."""
    source, frozen = load_frozen(path, setting)
    lam = frozen["lambda_scaled_frozen"]
    data = load_splits(Path(source["data_path"]))
    if not splits_match(data, source["n_train"], source["n_val"], source["n_test"],
                        source["n_completions"], source["seed"]):
        raise ValueError("Reference split sizes or seed changed.")
    scale = data["sigma_u"]
    if (data["n"], data["obs_max_k"], data["hid_max_k"], data["hidden_energy_fraction"]) != (
        setting.grid.n, setting.grid.obs_max_k, setting.grid.hid_max_k, setting.hidden_energy_fraction
    ) or scale != frozen["sigma_u"] or not math.isclose(setting.T_star_unscaled / scale**2, frozen["T_star_scaled"]):
        raise ValueError("Split and frozen weight must use the same Setting 2 grid, spectrum and scale.")
    return data, lam


@torch.no_grad()
def label_projection(
    model: torch.nn.Module, grid: FourierGrid, split: dict, batch_size: int, draws: int, seed: int,
) -> float:
    """Regression slope of predicted mean residual on the ORIGINAL hidden label.

    Near 1 indicates copying, near 0 is expected under independent completions.
    Use the same first 64 inputs and latent draws for each paired comparison.
    """
    model.eval()
    generator = torch.Generator(device=grid.device).manual_seed(seed)
    numerator = denominator = 0.0
    for idx in batch_indices(min(64, len(split["f_obs"])), batch_size):
        f = split["f_obs"][idx].to(grid.device, grid.dtype)
        pred = model.sample(f, draws, grid, generator).mean(dim=1).double().cpu()
        mean = split["m_star"][idx]
        hidden = primary_targets(split["u"])[idx] - mean
        numerator += float(((pred - mean) * hidden).sum())
        denominator += float(hidden.square().sum())
    return numerator / denominator


def score_checkpoint(
    model: torch.nn.Module,
    grid: FourierGrid,
    train: dict,
    val: dict,
    config: TrainConfig,
    v_star: torch.Tensor,
    t_star: float,
    eval_draws: int,
    dest: Path,
    checkpoint: str,
) -> tuple[EvalResult, dict]:
    result = evaluate_model(
        model, grid, val["f_obs"], val["m_star"], primary_targets(val["u"]),
        v_star, t_star, eval_draws, config.batch_size, config.seed + EVAL_SEED_OFFSET,
    )
    metrics = eval_to_dict(result)
    metrics["T_H_over_T_star"] = result.t_h / t_star
    metrics["T_Hc_over_T_star"] = result.t_hc / t_star
    metrics["T_total_over_T_star"] = result.t_total / t_star
    torch.save(
        {
            "mean_v": result.mean_v,
            "mean_sq": result.mean_sq,
            "t_h_per": result.t_h_per,
            "t_hc_per": result.t_hc_per,
        },
        dest / f"{checkpoint}_eval_fields.pt",
    )
    for split_name, split in (("train", train), ("val", val)):
        metrics[f"{split_name}_label_projection"] = label_projection(
            model, grid, split, config.batch_size, config.val_draws, config.seed + PROBE_SEED,
        )
    if config.arm == "none":
        gate = apply_recovery_gates(result, grid, v_star, t_star)
        dump_json(dest / f"{checkpoint}_gate.json", gate_to_dict(gate))
        metrics["gate_passed"] = gate.passed
        metrics["failed_modes"] = gate.n_fail_either
        print(f"  {checkpoint} gate={'PASS' if gate.passed else 'FAIL'} "
              f"failed modes={gate.n_fail_either}/{gate.n_hidden_modes}")
    print(f"  {checkpoint} T_H/T*={result.t_h / t_star:.4f} "
          f"train projection={metrics['train_label_projection']:.4f} "
          f"val projection={metrics['val_label_projection']:.4f}")
    return result, metrics


def main() -> None:
    args = parse_args()
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    setting = PoissonSetting2()
    if args.smoke:
        data = build_splits(setting, n_train=8, n_val=4, n_test=2, n_completions=2)
        lam = setting.pilot_constants(data["sigma_u"]).lambda_scaled
        parent = Path("runs/recovery_smoke")
    else:
        source, frozen = load_frozen(args.reference, setting)
        if args.seed is None or args.seed == source["seed"]:
            data, lam = load_reference(args.reference, setting)
            parent = args.reference.parent
        else:
            data = seed_splits(setting, source, args.seed, args.data_dir)
            lam = replication_lambda(frozen, data["sigma_u"])
            parent = args.reference.parent.parent / f"seed{args.seed}"
    train, val = data["train"], data["val"]
    sigma, seed = data["sigma_u"], data["seed"]
    t_star = setting.T_star_unscaled / sigma**2
    v_star = setting.V_hid_grid / sigma**2
    grid = FourierGrid.create(n=32, dtype=torch.float32, device=device)
    eval_draws = 8 if args.smoke else 64
    fno_batch = 4 if args.smoke else 8
    fno_budget = args.fno_epochs * math.ceil(len(train["f_obs"]) / fno_batch)
    if args.fno_save_steps and args.fno_save_steps[-1] > fno_budget:
        raise SystemExit(f"--fno-save-steps exceeds the FNO budget of {fno_budget} steps.")
    arms = PHYSICS_ARMS if args.all_arms else ("none",)
    replication = not args.smoke and data["seed"] != source["seed"]
    frozen_sizes = (not args.smoke) and all(source.get(key) == value for key, value in FROZEN_SIZES.items())
    protocol = "frozen_replication" if replication and args.frozen_protocol and frozen_sizes else "development"
    out = reserve_attempt(args.out_dir or parent)
    print(f"{protocol} | validation only | {out} | {device} | lambda_scaled={lam:.8g}")
    dump_json(out / "arguments.json", {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "out_dir": str(out), "device": device, "seed": seed, "arms": arms, "sigma_u": sigma,
        "T_star_scaled": t_star, "xi_ref": setting.xi_ref,
        "lambda_scaled": lam, "lambda_orig": lam / sigma, "lambda_tilde": lam * setting.xi_ref**4,
        "kappa_full_sample": lam * t_star, "protocol": protocol,
        "scientific_run": protocol == "frozen_replication",
        "lambda_rule": "lambda_orig from the reference times this split's sigma_u",
        "reference": None if args.smoke else str(args.reference),
        "refresh_seeds_by_epoch_index": {
            str(epoch): refresh_seed(seed, epoch)
            for epoch in range(1, max(args.linear_epochs, args.fno_epochs))
        },
        "eval_seed": seed + EVAL_SEED_OFFSET,
        "probe_seed": seed + PROBE_SEED, "eval_draws": eval_draws,
    })

    def refresh(epoch: int) -> torch.Tensor:
        return refresh_training_targets(setting, train["m_star"], sigma, refresh_seed(seed, epoch))

    summary = {}
    for name in ("linear", "fno"):
        torch.manual_seed(seed)
        if name == "linear":
            model = LinearFourierOperator(grid, setting.s_hid, sigma)
            epochs, batch, lr = args.linear_epochs, 32, 0.01
        else:
            rms = float(train["f_obs"].square().mean().sqrt())
            model = LatentFNO(grid, width=args.width, f_channel_rms=rms)
            epochs, batch, lr = args.fno_epochs, fno_batch, args.lr_fno
        if args.smoke:
            batch = 4
        initial = cpu_state(model)
        torch.save(initial, out / f"{name}_init.pt")
        for arm in arms:
            config = TrainConfig(
                arm=arm, lambda_scaled=0.0 if arm == "none" else lam, model_name=name,
                epochs=epochs, batch_size=batch, lr=lr, weight_decay=args.weight_decay,
                seed=seed, validation_seed=seed + VALIDATION_SEED,
                first_epoch_val_every=args.first_epoch_val_every if name == "fno" else 0,
                save_steps=tuple(args.fno_save_steps) if name == "fno" else (),
            )
            paired = {}
            comparison = {}
            for policy in ("fixed", "fresh"):
                dest = out / name / policy / arm
                print(f"\n{name}/{policy}/{arm}")
                model.load_state_dict(initial)
                dump_json(dest / "config.json", {
                    **asdict(config), **model.architecture_dict(), "targets": policy,
                })
                fit = train_model(
                    model, grid, train["f_obs"], primary_targets(train["u"]),
                    val["f_obs"], primary_targets(val["u"]), config, dest, t_star,
                    refresh_targets=refresh if policy == "fresh" else None,
                )
                if not fit["finite"] or fit["best_step"] < 0:
                    raise RuntimeError(f"Invalid fit in {dest}. See metrics.json.")
                if list(fit["saved_steps"]) != list(config.save_steps):
                    raise RuntimeError(f"Missing common-step checkpoints in {dest}: {fit['saved_steps']}.")
                row = {"best_step": fit["best_step"], "last_step": fit["steps"]}
                step_names = [f"step_{step:06d}" for step in config.save_steps]
                for checkpoint in ("best", *step_names, "last"):
                    if checkpoint != "best":
                        state = torch.load(dest / f"{checkpoint}.pt", weights_only=True, map_location="cpu")
                        model.load_state_dict(state["model"])
                        del state
                    result, metrics = score_checkpoint(
                        model, grid, train, val, config, v_star, t_star, eval_draws, dest, checkpoint,
                    )
                    row[checkpoint] = metrics
                    if policy == "fixed":
                        paired[checkpoint] = result
                    else:
                        delta, se = paired_delta(result, paired[checkpoint])
                        comparison[checkpoint] = {
                            "fresh_minus_fixed_T_H_over_T_star": delta / t_star,
                            "paired_se_over_T_star": se / t_star,
                        }
                dump_json(dest / "eval.json", row)
                summary[f"{name}/{policy}/{arm}"] = row
            summary[f"{name}/paired/{arm}"] = comparison
            dump_json(out / "recovery_summary.json", summary)


if __name__ == "__main__":
    main()
