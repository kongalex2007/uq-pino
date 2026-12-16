#!/usr/bin/env python3
"""Stage 2 core experiments CLI for PINO-Research-Extension v3 (§4.2).

Supported `--experiment` presets:
  - poisson_mismatch:    3-way same-input Poisson control (exact, target_shifted, fd5)
  - poisson_unlabeled:   Unlabeled Regime A Poisson (32^2, raw L^2 vs H^{-2})
  - poisson_regime_b:    Regime B Poisson (32^2 labeled + 128^2 fine unlabeled forcing, raw vs H^{-2})
  - darcy_core:          Periodic Darcy Regime A (32^2, raw L^2 vs H^{-2}; PNO or --model-family deep_ensemble)
  - darcy_unlabeled:     Unlabeled Regime A Periodic Darcy (32^2, raw L^2 vs H^{-2})
  - darcy_regime_b:      Periodic Darcy Regime B (32^2 labeled + 128^2 unlabeled, raw vs H^{-2})
  - ablation_dropout:    dropout2d vs pointwise dropout (dropout_p=0.1)
  - ablation_latent:     band_limited vs full_grid_smooth latent fields
  - ablation_downsample: spectral (anti-aliased) vs point_subsample label projection

Writes a fresh, non-overwriting attempt directory under:
  <output_root>/<pde>/<experiment>/seed<N>/attempt_NNN/
containing `arguments.json`, `manifest.json`, `summary.json`, and `fits/<run_id>/{best.pt,last.pt,history.json}`.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from uq_pino.models import (
    DEFAULT_LATENT_RMS,
    DEFAULT_LAYERS,
    DEFAULT_MODES,
    DEFAULT_PART2_MODES,
    DEFAULT_PROJ_WIDTH,
    DEFAULT_WIDTH,
    Part2FNO,
)
from uq_pino.part2_data import (
    Part2DarcyConfig,
    Part2PoissonConfig,
    build_part2_darcy_splits,
    build_part2_poisson_splits,
    load_part2_dataset,
    save_part2_dataset,
)
from uq_pino.part2_train import (
    Part2TrainConfig,
    _cpu_state_dict,
    build_cond_inputs,
    compute_channel_rms,
    dump_json,
    group_key_for_run,
    make_run_id,
    next_attempt_dir,
    resolve_device,
    resolve_dtype,
    select_best_lambda_from_runs,
    select_best_lambda_from_sweeps,
    train_part2_deep_ensemble,
    train_part2_pno,
)

EXPERIMENTS = (
    "poisson_mismatch",
    "poisson_unlabeled",
    "poisson_regime_b",
    "darcy_core",
    "darcy_unlabeled",
    "darcy_regime_b",
    "ablation_dropout",
    "ablation_latent",
    "ablation_downsample",
)

DEFAULT_SWEEP_LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0)
SMOKE_SWEEP_LAMBDAS = (1e-2, 1e-1)


@dataclass(frozen=True)
class ExperimentPreset:
    pde: str
    regime: str
    phys_grid_n: int
    use_unlabeled_physics: bool
    preconditioners: tuple[str, ...]
    residual_modes: tuple[str, ...]
    pno_arms: tuple[str, ...]
    de_arms: tuple[str, ...]


def get_experiment_preset(experiment: str, pde_override: str | None) -> ExperimentPreset:
    if experiment == "poisson_mismatch":
        return ExperimentPreset(
            pde="poisson",
            regime="A",
            phys_grid_n=32,
            use_unlabeled_physics=False,
            preconditioners=("raw",),
            residual_modes=("exact", "target_shifted", "fd5"),
            pno_arms=("none", "sample", "finite_mean", "unbiased_mean"),
            de_arms=("none", "deterministic"),
        )
    if experiment == "poisson_unlabeled":
        return ExperimentPreset(
            pde="poisson",
            regime="A",
            phys_grid_n=32,
            use_unlabeled_physics=True,
            preconditioners=("raw", "h_minus_2"),
            residual_modes=("exact",),
            pno_arms=("none", "sample", "finite_mean", "unbiased_mean"),
            de_arms=("none", "deterministic"),
        )
    if experiment == "poisson_regime_b":
        return ExperimentPreset(
            pde="poisson",
            regime="B",
            phys_grid_n=128,
            use_unlabeled_physics=True,
            preconditioners=("raw", "h_minus_2"),
            residual_modes=("exact",),
            pno_arms=("none", "sample", "finite_mean", "unbiased_mean"),
            de_arms=("none", "deterministic"),
        )
    if experiment == "darcy_core":
        return ExperimentPreset(
            pde="darcy",
            regime="A",
            phys_grid_n=32,
            use_unlabeled_physics=False,
            preconditioners=("raw", "h_minus_2"),
            residual_modes=("darcy_dealiased",),
            pno_arms=("none", "sample", "finite_mean", "unbiased_mean"),
            de_arms=("none", "deterministic"),
        )
    if experiment == "darcy_unlabeled":
        return ExperimentPreset(
            pde="darcy",
            regime="A",
            phys_grid_n=32,
            use_unlabeled_physics=True,
            preconditioners=("raw", "h_minus_2"),
            residual_modes=("darcy_dealiased",),
            pno_arms=("none", "sample", "finite_mean", "unbiased_mean"),
            de_arms=("none", "deterministic"),
        )
    if experiment == "darcy_regime_b":
        return ExperimentPreset(
            pde="darcy",
            regime="B",
            phys_grid_n=128,
            use_unlabeled_physics=True,
            preconditioners=("raw", "h_minus_2"),
            residual_modes=("darcy_dealiased",),
            pno_arms=("none", "sample", "finite_mean", "unbiased_mean"),
            de_arms=("none", "deterministic"),
        )
    # Ablations default to Poisson unless --pde darcy is given
    pde = pde_override or "poisson"
    res_modes = ("exact",) if pde == "poisson" else ("darcy_dealiased",)
    if experiment in ("ablation_dropout", "ablation_latent", "ablation_downsample"):
        return ExperimentPreset(
            pde=pde,
            regime="A",
            phys_grid_n=32,
            use_unlabeled_physics=False,
            preconditioners=("raw",),
            residual_modes=res_modes,
            pno_arms=("none", "sample"),
            de_arms=("none", "deterministic"),
        )
    raise ValueError(f"Unknown experiment {experiment!r}.")


def _repo_relative_str(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def _load_or_build_dataset(
    *,
    pde: str,
    seed: int,
    downsample_mode: str,
    dataset_path: Path,
    smoke: bool,
    phys_grid_n: int,
) -> dict[str, Any]:
    if dataset_path.exists():
        print(f"Loading cached dataset from {dataset_path}")
        ds = load_part2_dataset(dataset_path)
        if ds.get("pde") != pde:
            raise ValueError(f"Dataset at {dataset_path} has pde={ds.get('pde')!r}, expected {pde!r}.")
        return ds

    print(f"Building {pde} dataset (seed={seed}, downsample={downsample_mode}, smoke={smoke}) -> {dataset_path}")
    phys_grid_rb = max(128, int(phys_grid_n))
    if pde == "poisson":
        cfg = (
            Part2PoissonConfig(
                n_train=16,
                n_unlabeled=16,
                n_val=8,
                n_cal=8,
                n_test=8,
                n_test_fine=8,
                n_ref=64,
                grids=(32, 64),
                phys_grid_regime_b=phys_grid_rb,
                downsample_mode=downsample_mode,  # type: ignore[arg-type]
                storage_dtype=torch.float32,
            )
            if smoke
            else Part2PoissonConfig(
                phys_grid_regime_b=phys_grid_rb,
                downsample_mode=downsample_mode,  # type: ignore[arg-type]
                storage_dtype=torch.float32,
            )
        )
        ds = build_part2_poisson_splits(cfg, seed=seed, device="cpu")
    else:
        cfg_d = (
            Part2DarcyConfig(
                n_train=16,
                n_unlabeled=16,
                n_val=8,
                n_cal=8,
                n_test=8,
                n_test_fine=8,
                n_ref=64,
                grids=(32, 64),
                phys_grid_regime_b=phys_grid_rb,
                solver_batch_size=8,
                downsample_mode=downsample_mode,  # type: ignore[arg-type]
                storage_dtype=torch.float32,
            )
            if smoke
            else Part2DarcyConfig(
                phys_grid_regime_b=phys_grid_rb,
                downsample_mode=downsample_mode,  # type: ignore[arg-type]
                storage_dtype=torch.float32,
            )
        )
        ds = build_part2_darcy_splits(cfg_d, seed=seed, device="cpu")

    save_part2_dataset(ds, dataset_path)
    return ds


def _get_unlabeled_phys_x(
    ds: dict[str, Any],
    pde: str,
    regime: str,
    phys_grid_n: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if pde == "poisson":
        split_key = "unlabeled_fine" if regime == "B" else "unlabeled"
        unlab = ds.get(split_key, {})
        if not unlab or phys_grid_n not in unlab:
            raise ValueError(
                f"Poisson dataset is missing {split_key}[{phys_grid_n}] for unlabeled physics."
            )
        return build_cond_inputs(unlab, "poisson", phys_grid_n, device, dtype)

    # Darcy: unlabeled has both 32 and 128 sharing identical realizations.
    # Use grid-invariant band-limited cond_forcing (f_15) as the network conditioning channel.
    unlab = ds.get("unlabeled", {})
    if not unlab or phys_grid_n not in unlab:
        raise ValueError(f"Darcy dataset is missing unlabeled[{phys_grid_n}] for unlabeled physics.")
    return build_cond_inputs(
        unlab, "darcy", phys_grid_n, device, dtype, forcing=ds.get("cond_forcing", ds["forcing"])
    )


@dataclass(frozen=True)
class FitSpec:
    arm: str
    preconditioner: str
    residual_mode: str
    lambda_tilde: float
    dropout_mode: str
    dropout_p: float
    latent_mode: str
    downsample_mode: str
    tag: str | None = None


def _build_fit_plan(
    *,
    experiment: str,
    model_family: str,
    arms: tuple[str, ...],
    preconditioners: tuple[str, ...],
    residual_modes: tuple[str, ...],
    lambda_tildes: tuple[float, ...],
    dropout_mode: str,
    dropout_p: float,
    latent_mode: str,
    downsample_mode: str,
    selected_by_group: dict[str, dict[str, Any]] | None,
) -> list[FitSpec]:
    """Expand experiment matrix into a deduplicated ordered list of FitSpec entries."""
    # Determine ablation variants
    if experiment == "ablation_dropout":
        p_eff = dropout_p if dropout_p > 0.0 else 0.1
        variants = [
            ("dropout2d", p_eff, latent_mode, downsample_mode, "dropout2d"),
            ("pointwise", p_eff, latent_mode, downsample_mode, "pointwise"),
        ]
    elif experiment == "ablation_latent":
        variants = [
            (dropout_mode, dropout_p, "band_limited", downsample_mode, "band_limited"),
            (dropout_mode, dropout_p, "full_grid_smooth", downsample_mode, "full_grid_smooth"),
        ]
    elif experiment == "ablation_downsample":
        variants = [
            (dropout_mode, dropout_p, latent_mode, "spectral", "spectral"),
            (dropout_mode, dropout_p, latent_mode, "point_subsample", "point_subsample"),
        ]
    else:
        variants = [(dropout_mode, dropout_p, latent_mode, downsample_mode, None)]

    plan: list[FitSpec] = []
    for d_mode, d_p, l_mode, ds_mode, tag in variants:
        if "none" in arms:
            plan.append(
                FitSpec(
                    arm="none",
                    preconditioner=preconditioners[0],
                    residual_mode=residual_modes[0],
                    lambda_tilde=0.0,
                    dropout_mode=d_mode,
                    dropout_p=d_p,
                    latent_mode=l_mode,
                    downsample_mode=ds_mode,
                    tag=tag,
                )
            )
        for arm in arms:
            if arm == "none":
                continue
            for precond in preconditioners:
                for rmode in residual_modes:
                    if selected_by_group is not None:
                        gkey = group_key_for_run(model_family, arm, precond, rmode)
                        if gkey not in selected_by_group:
                            raise KeyError(
                                f"Group {gkey!r} not found in --multi-seed-from sweep "
                                f"(available: {sorted(selected_by_group.keys())})."
                            )
                        own_lt = float(selected_by_group[gkey]["lambda_tilde"])
                        lt_list = [own_lt]
                        if experiment == "poisson_mismatch" and rmode != "exact":
                            exact_key = group_key_for_run(model_family, arm, precond, "exact")
                            if exact_key in selected_by_group:
                                exact_lt = float(selected_by_group[exact_key]["lambda_tilde"])
                                if not any(math.isclose(exact_lt, prev, rel_tol=1e-12, abs_tol=0.0) for prev in lt_list):
                                    lt_list.append(exact_lt)
                        lts = tuple(lt_list)
                    else:
                        lts = lambda_tildes
                    for lt in lts:
                        plan.append(
                            FitSpec(
                                arm=arm,
                                preconditioner=precond,
                                residual_mode=rmode,
                                lambda_tilde=float(lt),
                                dropout_mode=d_mode,
                                dropout_p=d_p,
                                latent_mode=l_mode,
                                downsample_mode=ds_mode,
                                tag=tag,
                            )
                        )
    return plan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    parser.add_argument("--pde", choices=("poisson", "darcy"), default=None,
                        help="Override PDE for ablation experiments (defaults to preset).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--model-family", choices=("pno", "deep_ensemble"), default="pno")

    # Paths
    parser.add_argument("--output-root", type=Path, default=Path("runs/part2"))
    parser.add_argument("--dataset", type=Path, default=None,
                        help="Path to cached .pt dataset (loads if exists, builds & saves otherwise).")
    parser.add_argument(
        "--multi-seed-from",
        type=Path,
        nargs="+",
        default=None,
        help="One or more 1-seed sweep attempt directories (e.g. base sweep + optional §4.3 extension) "
             "from which to load validation-selected lambda_tilde*.",
    )

    # Experiment overrides
    parser.add_argument("--arms", nargs="+", default=None,
                        help="Override physics arms (e.g. none sample finite_mean unbiased_mean).")
    parser.add_argument("--preconditioners", nargs="+", choices=("raw", "h_minus_2"), default=None)
    parser.add_argument("--residual-modes", nargs="+",
                        choices=("exact", "target_shifted", "fd5", "darcy_dealiased"), default=None)
    parser.add_argument("--lambda-tildes", type=float, nargs="+", default=None)
    parser.add_argument("--use-unlabeled-physics", action="store_true", default=None,
                        help="Force unlabeled physics pool even on Regime A presets.")
    parser.add_argument("--no-unlabeled-physics", dest="use_unlabeled_physics", action="store_false")

    # Architecture
    parser.add_argument("--modes", type=int, default=DEFAULT_PART2_MODES)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=DEFAULT_LAYERS)
    parser.add_argument("--proj-width", type=int, default=None)
    parser.add_argument("--dropout-mode", choices=("none", "dropout2d", "pointwise"), default="none")
    parser.add_argument("--dropout-p", type=float, default=0.0)
    parser.add_argument("--latent-mode", choices=("band_limited", "full_grid_smooth"), default="band_limited")
    parser.add_argument("--latent-rms", type=float, default=DEFAULT_LATENT_RMS)
    parser.add_argument("--latent-max-k", type=int, default=DEFAULT_MODES)
    parser.add_argument("--downsample-mode", choices=("spectral", "point_subsample"), default="spectral")

    # Optimization
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--phys-batch-size", type=int, default=None)
    parser.add_argument("--n-train-draws", type=int, default=None)
    parser.add_argument("--n-val-draws", type=int, default=None)
    parser.add_argument("--chunk-draws", type=int, default=None)
    parser.add_argument("--chunk-pairs", type=int, default=None)
    parser.add_argument("--n-ensemble-members", type=int, default=None)
    parser.add_argument("--grad-clip", type=float, default=None)

    parser.add_argument("--smoke", action="store_true",
                        help="Tiny fast CPU verification run (never writes to production data/).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    preset = get_experiment_preset(args.experiment, args.pde)
    device = resolve_device(args.device)
    dt = resolve_dtype(args.dtype)

    pde = preset.pde
    in_channels = 1 if pde == "poisson" else 2
    regime = preset.regime
    phys_grid_n = preset.phys_grid_n
    use_unlabeled = (
        preset.use_unlabeled_physics
        if args.use_unlabeled_physics is None
        else bool(args.use_unlabeled_physics)
    )

    # Resolve defaults with --smoke overrides
    width = args.width if args.width is not None else (16 if args.smoke else DEFAULT_WIDTH)
    proj_width = args.proj_width if args.proj_width is not None else (32 if args.smoke else DEFAULT_PROJ_WIDTH)
    epochs = args.epochs if args.epochs is not None else (2 if args.smoke else 40)
    batch_size = args.batch_size if args.batch_size is not None else (8 if args.smoke else 16)
    phys_batch_size = (
        args.phys_batch_size
        if args.phys_batch_size is not None
        else ((2 if regime == "B" else 8) if args.smoke else (8 if regime == "B" else 16))
    )
    n_train_draws = args.n_train_draws if args.n_train_draws is not None else (4 if args.smoke else 16)
    n_val_draws = args.n_val_draws if args.n_val_draws is not None else (4 if args.smoke else 64)
    n_ensemble_members = (
        args.n_ensemble_members if args.n_ensemble_members is not None else (2 if args.smoke else 5)
    )

    selected_by_group: dict[str, dict[str, Any]] | None = None
    if args.multi_seed_from is not None:
        selected_by_group = select_best_lambda_from_sweeps(args.multi_seed_from)
        print(
            "Loaded validation-selected lambda_tilde* from "
            + ", ".join(str(p) for p in args.multi_seed_from)
        )

    default_arms = preset.pno_arms if args.model_family == "pno" else preset.de_arms
    default_preconditioners = preset.preconditioners
    default_residual_modes = preset.residual_modes

    if selected_by_group is not None:
        matching_groups = [
            info for info in selected_by_group.values() if info["model_family"] == args.model_family
        ]
        if matching_groups:
            if args.arms is None:
                seen_arms: list[str] = []
                for info in matching_groups:
                    if info["arm"] not in seen_arms:
                        seen_arms.append(info["arm"])
                if "none" in seen_arms:
                    seen_arms = ["none", *[a for a in seen_arms if a != "none"]]
                default_arms = tuple(seen_arms)
            non_none = [info for info in matching_groups if info["arm"] != "none"] or matching_groups
            if args.preconditioners is None:
                seen_pre: list[str] = []
                for info in non_none:
                    if info["preconditioner"] not in seen_pre:
                        seen_pre.append(info["preconditioner"])
                default_preconditioners = tuple(seen_pre)
            if args.residual_modes is None:
                seen_rm: list[str] = []
                for info in non_none:
                    if info["residual_mode"] not in seen_rm:
                        seen_rm.append(info["residual_mode"])
                default_residual_modes = tuple(seen_rm)

    arms = tuple(args.arms) if args.arms is not None else default_arms
    preconditioners = (
        tuple(args.preconditioners) if args.preconditioners is not None else default_preconditioners
    )
    residual_modes = (
        tuple(args.residual_modes) if args.residual_modes is not None else default_residual_modes
    )
    lambda_tildes = (
        tuple(args.lambda_tildes)
        if args.lambda_tildes is not None
        else (SMOKE_SWEEP_LAMBDAS if args.smoke else DEFAULT_SWEEP_LAMBDAS)
    )

    # Reserve non-overwriting attempt directory
    base_dir = args.output_root / pde / args.experiment / f"seed{args.seed}"
    attempt_dir = next_attempt_dir(base_dir)
    fits_root = attempt_dir / "fits"
    fits_root.mkdir(parents=True, exist_ok=True)

    # Resolve dataset path (never write smoke datasets into production data/)
    if args.dataset is not None:
        primary_ds_path = args.dataset
    elif args.smoke:
        primary_ds_path = attempt_dir / f"smoke_part2_{pde}_seed{args.seed}.pt"
    else:
        suffix = "" if args.downsample_mode == "spectral" else f"_{args.downsample_mode}"
        primary_ds_path = Path("data") / f"part2_{pde}{suffix}_seed{args.seed}.pt"

    primary_ds = _load_or_build_dataset(
        pde=pde,
        seed=args.seed,
        downsample_mode=args.downsample_mode,
        dataset_path=primary_ds_path,
        smoke=args.smoke,
        phys_grid_n=phys_grid_n,
    )

    datasets_by_downsample: dict[str, dict[str, Any]] = {args.downsample_mode: primary_ds}
    if args.experiment == "ablation_downsample":
        for mode_needed in ("spectral", "point_subsample"):
            if mode_needed not in datasets_by_downsample:
                alt_path = primary_ds_path.with_name(
                    f"{primary_ds_path.stem}_{mode_needed}{primary_ds_path.suffix}"
                )
                datasets_by_downsample[mode_needed] = _load_or_build_dataset(
                    pde=pde,
                    seed=args.seed,
                    downsample_mode=mode_needed,
                    dataset_path=alt_path,
                    smoke=args.smoke,
                    phys_grid_n=phys_grid_n,
                )

    # Primary training inputs to record canonical channel_rms and metadata
    train_x_primary = build_cond_inputs(
        primary_ds["train"],
        pde,
        32,
        device="cpu",
        dtype=dt,
        forcing=primary_ds.get("cond_forcing", primary_ds.get("forcing")),
    )
    channel_rms_primary = compute_channel_rms(train_x_primary)

    sigma_u = float(primary_ds["sigma_u"])
    xi_ref = float(primary_ds["xi_ref"])
    l_ref_sq = float(primary_ds["l_ref_sq"])
    a_bar = float(primary_ds["a_bar"]) if "a_bar" in primary_ds else None
    ds_path_str = _repo_relative_str(primary_ds_path)

    fit_plan = _build_fit_plan(
        experiment=args.experiment,
        model_family=args.model_family,
        arms=arms,
        preconditioners=preconditioners,
        residual_modes=residual_modes,
        lambda_tildes=lambda_tildes,
        dropout_mode=args.dropout_mode,
        dropout_p=args.dropout_p,
        latent_mode=args.latent_mode,
        downsample_mode=args.downsample_mode,
        selected_by_group=selected_by_group,
    )

    arguments_payload = {
        "pde": pde,
        "experiment": args.experiment,
        "seed": int(args.seed),
        "dataset_path": ds_path_str,
        "model_family": args.model_family,
        "modes": int(args.modes),
        "width": int(width),
        "n_layers": int(args.n_layers),
        "proj_width": int(proj_width),
        "in_channels": int(in_channels),
        "dropout_mode": args.dropout_mode,
        "dropout_p": float(args.dropout_p),
        "latent_mode": args.latent_mode,
        "latent_rms": float(args.latent_rms),
        "latent_max_k": int(args.latent_max_k),
        "downsample_mode": args.downsample_mode,
        "regime": regime,
        "phys_grid_n": int(phys_grid_n),
        "use_unlabeled_physics": bool(use_unlabeled),
        "smoke": bool(args.smoke),
        "sigma_u": sigma_u,
        "xi_ref": xi_ref,
        "l_ref_sq": l_ref_sq,
        "a_bar": a_bar,
        "channel_rms": channel_rms_primary,
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "batch_size": int(batch_size),
        "phys_batch_size": int(phys_batch_size),
        "epochs": int(epochs),
        "n_train_draws": int(n_train_draws),
        "n_val_draws": int(n_val_draws),
        "n_ensemble_members": int(n_ensemble_members),
        "chunk_draws": args.chunk_draws,
        "chunk_pairs": args.chunk_pairs,
        "grad_clip": args.grad_clip,
        "dtype": args.dtype,
        "device": str(device),
        "arms": list(arms),
        "preconditioners": list(preconditioners),
        "residual_modes": list(residual_modes),
        "lambda_tildes": [float(v) for v in lambda_tildes],
        "multi_seed_from": (
            [str(p) for p in args.multi_seed_from] if args.multi_seed_from is not None else None
        ),
    }
    dump_json(attempt_dir / "arguments.json", arguments_payload)

    print("=" * 94)
    print(
        f"Part II Training | pde={pde} | exp={args.experiment} | family={args.model_family} | "
        f"seed={args.seed} | fits={len(fit_plan)} | {attempt_dir}"
    )
    print("=" * 94)

    train_cfg = Part2TrainConfig(
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=epochs,
        batch_size=batch_size,
        phys_batch_size=phys_batch_size,
        n_train_draws=n_train_draws,
        n_val_draws=n_val_draws,
        chunk_draws=args.chunk_draws,
        chunk_pairs=args.chunk_pairs,
        n_ensemble_members=n_ensemble_members,
        grad_clip=args.grad_clip,
        dtype=args.dtype,
        seed=args.seed,
    )

    # Cache paired initial weights per PNO architecture variant so paired arms share exact init
    init_states_cache: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}
    tensor_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[float], torch.Tensor | None]] = {}

    def _prepare_tensors(ds_mode: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[float], torch.Tensor | None]:
        if ds_mode not in tensor_cache:
            ds_m = datasets_by_downsample[ds_mode]
            cond_f = ds_m.get("cond_forcing", ds_m.get("forcing"))
            tx = build_cond_inputs(ds_m["train"], pde, 32, device, dt, forcing=cond_f)
            tu = ds_m["train"][32]["u"].to(device=device, dtype=dt)
            vx = build_cond_inputs(ds_m["val"], pde, 32, device, dt, forcing=cond_f)
            vu = ds_m["val"][32]["u"].to(device=device, dtype=dt)
            crms = compute_channel_rms(tx)
            ux = (
                _get_unlabeled_phys_x(ds_m, pde, regime, phys_grid_n, device, dt)
                if use_unlabeled
                else None
            )
            tensor_cache[ds_mode] = (tx, tu, vx, vu, crms, ux)
        return tensor_cache[ds_mode]

    runs_manifest: list[dict[str, Any]] = []
    t_start_all = time.perf_counter()

    for idx, spec in enumerate(fit_plan, start=1):
        ds_m = datasets_by_downsample[spec.downsample_mode]
        tx, tu, vx, vu, crms, ux = _prepare_tensors(spec.downsample_mode)
        run_id = make_run_id(
            args.model_family,
            spec.arm,
            spec.preconditioner,
            spec.residual_mode,
            spec.lambda_tilde,
            tag=spec.tag,
        )
        ckpt_dir = fits_root / run_id
        print(
            f"\n[{idx}/{len(fit_plan)}] {run_id} "
            f"(arm={spec.arm}, precond={spec.preconditioner}, res={spec.residual_mode}, lt={spec.lambda_tilde:g})"
        )

        extra_meta = {
            "pde": pde,
            "experiment": args.experiment,
            "seed": int(args.seed),
            "regime": regime,
            "phys_grid_n": int(phys_grid_n),
            "use_unlabeled_physics": bool(use_unlabeled),
            "dropout_mode": spec.dropout_mode,
            "dropout_p": float(spec.dropout_p),
            "latent_mode": spec.latent_mode,
            "downsample_mode": spec.downsample_mode,
        }

        data_phys_f = ds_m["forcing"][32] if pde == "darcy" else None
        unlab_phys_f = (ds_m["forcing"][phys_grid_n] if (pde == "darcy" and use_unlabeled) else None)

        if args.model_family == "pno":
            arch_key = (spec.dropout_mode, spec.dropout_p, spec.latent_mode, spec.downsample_mode)
            torch.manual_seed(int(args.seed))
            model = Part2FNO(
                in_channels=in_channels,
                width=width,
                n_layers=args.n_layers,
                modes=args.modes,
                proj_width=proj_width,
                use_latent=True,
                latent_rms=args.latent_rms,
                latent_mode=spec.latent_mode,
                latent_max_k=args.latent_max_k,
                dropout_mode=spec.dropout_mode,
                dropout_p=spec.dropout_p,
                channel_rms=crms,
                remove_mean=True,
                dtype=dt,
                device=device,
            )
            if arch_key not in init_states_cache:
                init_states_cache[arch_key] = _cpu_state_dict(model)
            else:
                model.load_state_dict(
                    {k: v.to(device) for k, v in init_states_cache[arch_key].items()}, strict=True
                )

            rec = train_part2_pno(
                model,
                train_x=tx,
                train_u=tu,
                val_x=vx,
                val_u=vu,
                pde=pde,
                arm=spec.arm,
                preconditioner=spec.preconditioner,
                residual_mode=spec.residual_mode,
                lambda_tilde=spec.lambda_tilde,
                sigma_u=float(ds_m["sigma_u"]),
                xi_ref=float(ds_m["xi_ref"]),
                l_ref_sq=float(ds_m["l_ref_sq"]),
                config=train_cfg,
                run_id=run_id,
                checkpoint_dir=ckpt_dir,
                unlabeled_phys_x=ux,
                data_phys_forcing=data_phys_f,
                unlabeled_phys_forcing=unlab_phys_f,
                extra_meta=extra_meta,
            )
        else:
            rec = train_part2_deep_ensemble(
                in_channels=in_channels,
                width=width,
                n_layers=args.n_layers,
                modes=args.modes,
                proj_width=proj_width,
                dropout_mode=spec.dropout_mode,
                dropout_p=spec.dropout_p,
                channel_rms=crms,
                train_x=tx,
                train_u=tu,
                val_x=vx,
                val_u=vu,
                pde=pde,
                arm=spec.arm,
                preconditioner=spec.preconditioner,
                residual_mode=spec.residual_mode,
                lambda_tilde=spec.lambda_tilde,
                sigma_u=float(ds_m["sigma_u"]),
                xi_ref=float(ds_m["xi_ref"]),
                l_ref_sq=float(ds_m["l_ref_sq"]),
                config=train_cfg,
                run_id=run_id,
                checkpoint_dir=ckpt_dir,
                device=device,
                unlabeled_phys_x=ux,
                data_phys_forcing=data_phys_f,
                unlabeled_phys_forcing=unlab_phys_f,
                extra_meta=extra_meta,
            )

        if spec.tag is not None:
            rec["ablation_variant"] = spec.tag
            rec["dropout_mode"] = spec.dropout_mode
            rec["latent_mode"] = spec.latent_mode
            rec["downsample_mode"] = spec.downsample_mode

        runs_manifest.append(rec)
        es_str = f"{rec['val_es_l2']:.4f}" if rec["val_es_l2"] is not None else "n/a"
        print(
            f"  -> best_ep={rec['best_epoch']} val_rel_L2={rec['val_rel_l2_mean_error']:.4f} "
            f"val_ES={es_str} neg_batch={rec['negative_batch_fraction']:.3f} "
            f"({rec['wall_seconds']:.2f}s)"
        )

        # Save manifest and summary incrementally after every fit
        manifest_payload = {
            "pde": pde,
            "experiment": args.experiment,
            "seed": int(args.seed),
            "dataset_path": ds_path_str,
            "smoke": bool(args.smoke),
            "sigma_u": sigma_u,
            "xi_ref": xi_ref,
            "l_ref_sq": l_ref_sq,
            "a_bar": a_bar,
            "runs": runs_manifest,
        }
        dump_json(attempt_dir / "manifest.json", manifest_payload)

        best_by_group = select_best_lambda_from_runs(runs_manifest)
        summary_payload = {
            "pde": pde,
            "experiment": args.experiment,
            "seed": int(args.seed),
            "smoke": bool(args.smoke),
            "n_runs": len(runs_manifest),
            "total_wall_seconds": time.perf_counter() - t_start_all,
            "best_lambda_tilde_by_group": best_by_group,
            "runs_summary": [
                {
                    "run_id": r["run_id"],
                    "model_family": r["model_family"],
                    "arm": r["arm"],
                    "preconditioner": r["preconditioner"],
                    "residual_mode": r["residual_mode"],
                    "lambda_tilde": r["lambda_tilde"],
                    "val_rel_l2_mean_error": r["val_rel_l2_mean_error"],
                    "val_es_l2": r["val_es_l2"],
                    "negative_batch_fraction": r["negative_batch_fraction"],
                    "wall_seconds": r["wall_seconds"],
                }
                for r in runs_manifest
            ],
        }
        dump_json(attempt_dir / "summary.json", summary_payload)

    total_wall = time.perf_counter() - t_start_all
    print("\n" + "=" * 94)
    print(f"Completed {len(runs_manifest)} fits in {total_wall:.2f}s -> {attempt_dir}")
    print("Validation-selected best lambda_tilde* by group (min val_rel_l2_mean_error):")
    for gkey, info in sorted(select_best_lambda_from_runs(runs_manifest).items()):
        print(
            f"  {gkey:<52s} lt*={info['lambda_tilde']:<8g} "
            f"val_rel_L2={info['val_rel_l2_mean_error']:.4f}"
        )
    print("=" * 94)
    return 0


if __name__ == "__main__":
    sys.exit(main())
