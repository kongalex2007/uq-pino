#!/usr/bin/env python3
"""Section 5.2: train both no-physics baselines, then freeze one physics weight.

Order, matching PINO-Class-Project v3:
  1. Verify the analytic linear gains a_k^* = |xi|^{-2} and b_k^* = sqrt(S_k)/|xi|^2.
  2. Fit the linear Fourier operator with no physics.
  3. Time and fit the latent FNO with no physics.
  4. Apply both hidden-band recovery gates on validation.
  5. Pilot the provisional weight lambda = 0.3 / T_* on the full-sample arm.
  6. Freeze one positive weight for every later arm and both architectures.

The test split is written and then left untouched. Gates and the pilot use validation
only. A failed FNO gate does not vote on lambda; the script records that its later
physics comparison is exploratory. One latent-RMS or epoch-budget change is allowed
if a baseline misses the gate, but it is a rerun (--latent-rms, --fno-epochs), not
an automatic search. Any adjustment is checked by repeating the pilot from the original initialization.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from uq_pino.data import build_splits, load_splits, primary_targets, save_splits, splits_match
from uq_pino.fourier import FourierGrid
from uq_pino.gates import apply_recovery_gates, eval_to_dict, evaluate_model, gate_to_dict, paired_delta
from uq_pino.models import (
    LatentFNO,
    LinearFourierOperator,
    compare_linear_gains,
    verify_linear_oracle_gains,
)
from uq_pino.pilot import ArmRecommendation, freeze_shared_lambda, propose_shared_lambda, recommend_lambda_factor
from uq_pino.poisson import PoissonSetting2
from uq_pino.train import CHECKPOINT_RULE, TrainConfig, train_model

EVAL_SEED_OFFSET = 50_000


def sanitize(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    return value


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sanitize(payload), indent=2) + "\n")


def cpu_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def load_cpu_state(model: torch.nn.Module, state: dict[str, torch.Tensor], device: torch.device) -> None:
    model.load_state_dict({key: value.to(device) for key, value in state.items()})


def kappa_table(lam: float, t_star: float) -> dict[str, float]:
    return {
        "full_sample": lam * t_star,
        "mean_4": lam * t_star / 4.0,
        "mean_16": lam * t_star / 16.0,
        "unbiased_mean": 0.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Setting 2 baselines and freeze the physics weight.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--rebuild-data", action="store_true")
    parser.add_argument("--n-train", type=int, default=1000)
    parser.add_argument("--n-val", type=int, default=200)
    parser.add_argument("--n-test", type=int, default=400)
    parser.add_argument("--n-completions", type=int, default=8)
    parser.add_argument("--linear-epochs", type=int, default=80)
    parser.add_argument("--fno-epochs", type=int, default=40)
    parser.add_argument("--pilot-epochs", type=int, default=None, help="Defaults to each model's baseline budget.")
    parser.add_argument("--batch-size-linear", type=int, default=32)
    parser.add_argument("--batch-size-fno", type=int, default=8)
    parser.add_argument("--lr-linear", type=float, default=1e-2)
    parser.add_argument("--lr-fno", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--train-draws", type=int, default=16)
    parser.add_argument("--eval-draws", type=int, default=64)
    parser.add_argument("--oracle-draws", type=int, default=2048)
    parser.add_argument("--probe-steps", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=None, help="Stop each fit after this many optimizer steps.")
    parser.add_argument("--latent-rms", type=float, default=1.0)
    parser.add_argument("--init-scale", type=float, default=0.5)
    parser.add_argument("--skip-fno", action="store_true")
    parser.add_argument("--skip-pilot", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Tiny pipeline check. Not a scientific run.")
    args = parser.parse_args()
    if args.probe_steps < 1:
        parser.error("--probe-steps must be positive")
    return args


def resolve_paths(args: argparse.Namespace) -> None:
    args.pilot_explicit = args.pilot_epochs is not None
    if args.smoke:
        args.n_train = 32
        args.n_val = 8
        args.n_test = 8
        args.n_completions = 2
        args.linear_epochs = 1
        args.fno_epochs = 1
        args.pilot_epochs = 1
        args.probe_steps = 1
        args.max_steps = 2
        args.train_draws = 4
        args.eval_draws = 8
        args.oracle_draws = 256
        args.batch_size_linear = 8
        args.batch_size_fno = 2
        args.pilot_explicit = True
    if args.out_dir is None:
        args.out_dir = Path("runs/section_5_2_smoke") if args.smoke else Path(f"runs/section_5_2/seed{args.seed}")
    if args.data_path is None:
        tag = "smoke" if args.smoke else f"seed{args.seed}"
        args.data_path = Path(f"data/setting2_{tag}.pt")
    if args.pilot_epochs is None:
        args.pilot_epochs = args.linear_epochs


def prepare_data(args: argparse.Namespace, setting: PoissonSetting2) -> dict[str, Any]:
    path = args.data_path
    if path.exists() and not args.rebuild_data:
        payload = load_splits(path)
        if splits_match(payload, args.n_train, args.n_val, args.n_test, args.n_completions, args.seed):
            print(f"Loaded splits from {path}")
            return payload
        print(f"Existing splits at {path} do not match this run; regenerating.")
    print(
        f"Generating {args.n_train} train / {args.n_val} val / {args.n_test} test inputs "
        f"with {args.n_completions} validation and test completions."
    )
    payload = build_splits(
        setting,
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        n_completions=args.n_completions,
        seed=args.seed,
    )
    save_splits(payload, path)
    print(f"Saved splits to {path}")
    return payload


def fit_arm(
    model: torch.nn.Module,
    grid: FourierGrid,
    data: dict[str, Any],
    *,
    name: str,
    arm: str,
    lam: float,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    train_draws: int,
    seed: int,
    max_steps: int | None,
    run_validation: bool,
    out_dir: Path,
    t_star: float,
    extra_config: dict[str, Any],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "model": name,
        "arm": arm,
        "lambda_scaled": 0.0 if arm == "none" else lam,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "train_draws": train_draws,
        "val_draws": train_draws,
        "seed": seed,
        "max_steps": max_steps,
        "checkpoint_rule": CHECKPOINT_RULE,
        **extra_config,
    }
    dump_json(out_dir / "config.json", config)
    return train_model(
        model,
        grid,
        data["train"]["f_obs"],
        primary_targets(data["train"]["u"]),
        data["val"]["f_obs"],
        primary_targets(data["val"]["u"]),
        TrainConfig(
            arm=arm,
            lambda_scaled=lam,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            train_draws=train_draws,
            val_draws=train_draws,
            seed=seed,
            max_steps=max_steps,
            model_name=name,
            run_validation=run_validation,
        ),
        out_dir=out_dir,
        t_star=t_star,
    )


def score_model(
    model: torch.nn.Module,
    grid: FourierGrid,
    data: dict[str, Any],
    v_star: torch.Tensor,
    t_star: float,
    n_draws: int,
    batch_size: int,
    seed: int,
    out_dir: Path,
) -> tuple[Any, Any]:
    result = evaluate_model(
        model,
        grid,
        data["val"]["f_obs"],
        data["val"]["m_star"],
        primary_targets(data["val"]["u"]),
        v_star,
        t_star,
        n_draws=n_draws,
        batch_size=batch_size,
        seed=seed,
    )
    report = apply_recovery_gates(result, grid, v_star, t_star)
    dump_json(out_dir / "eval.json", eval_to_dict(result))
    dump_json(out_dir / "gate.json", gate_to_dict(report))
    torch.save(
        {
            "mean_v": result.mean_v,
            "mean_sq": result.mean_sq,
            "t_h_per": result.t_h_per,
            "t_hc_per": result.t_hc_per,
        },
        out_dir / "eval_fields.pt",
    )
    return result, report


def pilot_one(
    model: torch.nn.Module,
    init_state: dict[str, torch.Tensor],
    grid: FourierGrid,
    data: dict[str, Any],
    device: torch.device,
    *,
    name: str,
    lam: float,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    train_draws: int,
    eval_draws: int,
    seed: int,
    eval_seed: int,
    max_steps: int | None,
    probe_steps: int,
    out_dir: Path,
    t_star: float,
    v_star: torch.Tensor,
    baseline_eval: Any,
    gate_passed: bool,
    extra_config: dict[str, Any],
) -> ArmRecommendation:
    load_cpu_state(model, init_state, device)
    print(f"\nPilot full-sample arm for {name} at lambda={lam:.6e} for {epochs} epochs.")
    sample_summary = fit_arm(
        model,
        grid,
        data,
        name=name,
        arm="full_sample",
        lam=lam,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        train_draws=train_draws,
        seed=seed,
        max_steps=max_steps,
        run_validation=True,
        out_dir=out_dir / "full_sample_pilot",
        t_star=t_star,
        extra_config=extra_config,
    )
    sample_eval, _ = score_model(
        model,
        grid,
        data,
        v_star,
        t_star,
        eval_draws,
        batch_size,
        eval_seed,
        out_dir / "full_sample_pilot",
    )
    delta, se = paired_delta(baseline_eval, sample_eval)
    factor, reason = recommend_lambda_factor(
        finite=bool(sample_summary["finite"]),
        baseline_rel=float(baseline_eval.mean_rel_l2),
        sample_rel=float(sample_eval.mean_rel_l2),
        delta_T=delta,
        se=se,
    )
    probes = []
    for size, rate in ((batch_size, lr), (max(1, batch_size // 2) if batch_size > 1 else 2, lr),
                       (batch_size, lr / 2)):
        load_cpu_state(model, init_state, device)
        probe = fit_arm(
            model, grid, data, name=name, arm="unbiased_mean", lam=lam,
            epochs=probe_steps, batch_size=size, lr=rate, weight_decay=weight_decay,
            train_draws=train_draws, seed=seed, max_steps=probe_steps, run_validation=True,
            out_dir=out_dir / f"unbiased_probe_{len(probes)}", t_star=t_star,
            extra_config=extra_config,
        )
        probes.append({
            "batch_size": size, "lr": rate, "finite": probe["finite"],
            "epochs": [{
                "steps": row["steps"], "negative_input_rate": row["train_neg_frac"],
                "negative_batch_rate": row["train_neg_batch_frac"],
                "max_grad_norm": row["max_grad_norm"],
                "T_H_over_T_star": row.get("val_T_H", math.nan) / t_star,
                "variance_inflated": row.get("val_T_H", math.nan) > t_star,
            } for row in probe["history"]],
        })
    stable = bool(sample_summary["finite"]) and all(probe["finite"] for probe in probes)
    if not stable and reason not in ("baseline_mean_not_fit", "variance_increase"):
        factor, reason = recommend_lambda_factor(
            finite=False, baseline_rel=baseline_eval.mean_rel_l2,
            sample_rel=sample_eval.mean_rel_l2, delta_T=delta, se=se,
        )
    recommendation = ArmRecommendation(
        model=name,
        factor=factor,
        reason=reason,
        finite=stable,
        baseline_rel=float(baseline_eval.mean_rel_l2),
        sample_rel=float(sample_eval.mean_rel_l2),
        delta_T=delta,
        se=se,
        gate_passed=gate_passed,
    )
    dump_json(
        out_dir / "pilot.json",
        {
            "recommendation": asdict(recommendation),
            "delta_T": delta,
            "se": se,
            "baseline_T_H": baseline_eval.t_h,
            "sample_T_H": sample_eval.t_h,
            "baseline_rel_l2": baseline_eval.mean_rel_l2,
            "sample_rel_l2": sample_eval.mean_rel_l2,
            "unbiased_probes": probes,
            "lambda_scaled": lam,
            "reusable_if_lambda_unchanged": bool(sample_summary["finite"]) and max_steps is None,
        },
    )
    print(
        f"  {name} pilot: factor {factor:.3g} ({reason}), "
        f"delta T_H={delta:.4e}, se={se:.4e}, mean rel {sample_eval.mean_rel_l2:.3f}"
    )
    return recommendation


def reserve_attempt(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        path = root / f"attempt_{number:03d}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            number += 1


def main() -> int:
    args = parse_args()
    resolve_paths(args)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    args.out_dir = reserve_attempt(args.out_dir)
    print(f"Run directory {args.out_dir}")
    dump_json(args.out_dir / "arguments.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})

    print("=" * 86)
    print("PINO-Class-Project v3 · Section 5.2 baselines and physics-weight pilot")
    if args.smoke:
        print("SMOKE RUN. Diagnostic only. No weight will be frozen.")
    print("=" * 86)
    print(f"Device: {device}")
    print(f"Checkpoint rule: {CHECKPOINT_RULE}")

    setting = PoissonSetting2(n=32, obs_max_k=8, hid_max_k=15, dtype=torch.float64, device="cpu")
    generator = torch.Generator(device="cpu").manual_seed(args.seed + 17)
    f_raw, _ = setting.sample_observed_forcing((8,), generator=generator)
    sigma_population = setting.theoretical_sigma_u
    m_raw = setting.solve(f_raw)
    print("\n[1] Verify linear oracle gains")
    try:
        oracle = verify_linear_oracle_gains(
            setting.grid,
            setting.s_hid,
            sigma_population,
            f_raw / sigma_population,
            m_raw / sigma_population,
            n_draws=args.oracle_draws,
            seed=args.seed,
        )
    except AssertionError as exc:
        print(f"ORACLE GAIN CHECK FAILED: {exc}")
        return 1
    dump_json(args.out_dir / "oracle_gains.json", oracle)
    print(
        f"  oracle gains match; MC variance median rel={oracle['mc_var_rel']['median']:.4f}, "
        f"T ratio={oracle['mc_T_over_b2']:.4f}, observed residual={oracle['observed_residual_max']:.3e}"
    )

    data = prepare_data(args, setting)
    sigma_u = float(data["sigma_u"])
    constants = setting.pilot_constants(sigma_u=sigma_u)
    t_star = constants.T_star_scaled
    lambda0 = constants.lambda_scaled
    v_star = setting.V_hid_grid / sigma_u**2
    f_rms = float(data["train"]["f_obs"].pow(2).mean().sqrt())
    grid = FourierGrid.create(n=32, obs_max_k=8, hid_max_k=15, dtype=torch.float32, device=device)
    print(
        f"\nTraining sigma_u={sigma_u:.6e}, T_*={t_star:.6e}, "
        f"provisional lambda={lambda0:.6e}, f_rms={f_rms:.4f}, xi_ref={constants.xi_ref:.4f}"
    )
    print("Test inputs are stored and held out of the gates and the pilot.")

    print("\n[2] Fit the linear model, no physics")
    linear = LinearFourierOperator(grid, setting.s_hid, sigma_u, init_scale=args.init_scale)
    init_check = compare_linear_gains(
        linear, grid, setting.s_hid, sigma_u, n_draws=512, n_inputs=4, seed=args.seed
    )
    dump_json(args.out_dir / "linear_init_variance.json", init_check)
    if init_check["mc_var_rel"]["median"] > 0.15 or abs(init_check["mc_T_over_b2"] - 1.0) > 0.08:
        print(f"LINEAR SAMPLER CHECK FAILED: {init_check['mc_var_rel']} T={init_check['mc_T_over_b2']}")
        return 1
    print(
        f"  init multipliers {args.init_scale:g}; "
        f"MC variance median rel={init_check['mc_var_rel']['median']:.4f}"
    )
    linear_init = cpu_state(linear)
    torch.save(linear_init, args.out_dir / "linear_init.pt")
    linear_dir = args.out_dir / "linear"
    linear_summary = fit_arm(
        linear,
        grid,
        data,
        name="linear",
        arm="none",
        lam=lambda0,
        epochs=args.linear_epochs,
        batch_size=args.batch_size_linear,
        lr=args.lr_linear,
        weight_decay=args.weight_decay,
        train_draws=args.train_draws,
        seed=args.seed,
        max_steps=args.max_steps,
        run_validation=True,
        out_dir=linear_dir / "none",
        t_star=t_star,
        extra_config=linear.architecture_dict(),
    )
    trained_gains = compare_linear_gains(
        linear, grid, setting.s_hid, sigma_u, n_draws=512, n_inputs=4, seed=args.seed + 1
    )
    dump_json(linear_dir / "none" / "learned_gains.json", trained_gains)
    print(
        f"  learned gain rel L2-style median a={trained_gains['a_rel']['median']:.3f}, "
        f"b={trained_gains['b_rel']['median']:.3f} "
        f"(0 is the analytic gain; init was {args.init_scale:g})"
    )
    linear_eval, linear_gate = score_model(
        linear,
        grid,
        data,
        v_star,
        t_star,
        args.eval_draws,
        args.batch_size_linear,
        args.seed + EVAL_SEED_OFFSET,
        linear_dir / "none",
    )
    print(
        f"  linear gate {'PASS' if linear_gate.passed else 'FAIL'}: "
        f"T_H/T*={linear_gate.t_h_over_t_star:.3f}, "
        f"T_Hc/T*={linear_gate.t_hc_over_t_star:.3f}, "
        f"failing modes={linear_gate.n_fail_either}/{linear_gate.n_hidden_modes}, "
        f"mean rel L2={linear_gate.mean_rel_l2:.3f}"
    )

    fno_summary = None
    fno_eval = None
    fno_gate = None
    fno_init = None
    if not args.skip_fno:
        print("\n[3] Time and fit the latent FNO, no physics")
        torch.manual_seed(args.seed)
        fno = LatentFNO(grid, latent_rms=args.latent_rms, f_channel_rms=f_rms)
        print(f"  parameters (real equivalent): {fno.architecture_dict()['parameters']['real_equivalent']}")
        fno_init = cpu_state(fno)
        torch.save(fno_init, args.out_dir / "fno_init.pt")
        fno_dir = args.out_dir / "fno"
        fno_summary = fit_arm(
            fno,
            grid,
            data,
            name="fno",
            arm="none",
            lam=lambda0,
            epochs=args.fno_epochs,
            batch_size=args.batch_size_fno,
            lr=args.lr_fno,
            weight_decay=args.weight_decay,
            train_draws=args.train_draws,
            seed=args.seed,
            max_steps=args.max_steps,
            run_validation=True,
            out_dir=fno_dir / "none",
            t_star=t_star,
            extra_config=fno.architecture_dict(),
        )
        print(
            f"  FNO timing: first epoch {fno_summary['seconds_first_epoch']:.2f}s, "
            f"total {fno_summary['seconds']:.1f}s, "
            f"process peak RSS "
            + (
                f"{fno_summary['peak_rss_bytes'] / 1024**2:.1f} MiB"
                if fno_summary["peak_rss_bytes"]
                else "unavailable"
            )
            + (
                f", peak CUDA {fno_summary['peak_cuda_bytes'] / 1024**2:.1f} MiB"
                if fno_summary["peak_cuda_bytes"]
                else ""
            )
        )
        fno_eval, fno_gate = score_model(
            fno,
            grid,
            data,
            v_star,
            t_star,
            args.eval_draws,
            args.batch_size_fno,
            args.seed + EVAL_SEED_OFFSET,
            fno_dir / "none",
        )
        print(
            f"  FNO gate {'PASS' if fno_gate.passed else 'FAIL'}: "
            f"T_H/T*={fno_gate.t_h_over_t_star:.3f}, "
            f"T_Hc/T*={fno_gate.t_hc_over_t_star:.3f}, "
            f"failing modes={fno_gate.n_fail_either}/{fno_gate.n_hidden_modes}, "
            f"mean rel L2={fno_gate.mean_rel_l2:.3f}"
        )
        if not fno_gate.passed:
            print(
                "  FNO baseline missed a recovery gate. One validation-only change of --latent-rms "
                "or --fno-epochs is allowed; rerun with that change for every later arm. "
                "Physics comparisons for this FNO stay exploratory unless a rerun passes."
            )

    def run_pilot(weight: float, stage: str) -> list[ArmRecommendation]:
        results = []
        jobs = [("linear", linear, linear_init, linear_eval, linear_gate, linear_summary,
                 args.pilot_epochs, args.batch_size_linear, args.lr_linear)]
        if fno_init is not None:
            jobs.append(("fno", fno, fno_init, fno_eval, fno_gate, fno_summary,
                         args.pilot_epochs if args.pilot_explicit else args.fno_epochs,
                         args.batch_size_fno, args.lr_fno))
        for name, model, init, evaluation, gate, summary, epochs, size, rate in jobs:
            results.append(pilot_one(
                model, init, grid, data, device, name=name, lam=weight, epochs=epochs,
                batch_size=size, lr=rate, weight_decay=args.weight_decay,
                train_draws=args.train_draws, eval_draws=args.eval_draws, seed=args.seed,
                eval_seed=args.seed + EVAL_SEED_OFFSET, max_steps=args.max_steps,
                probe_steps=args.probe_steps, out_dir=args.out_dir / name / stage,
                t_star=t_star, v_star=v_star, baseline_eval=evaluation,
                gate_passed=gate.passed and summary["finite"], extra_config=model.architecture_dict(),
            ))
        return results

    recommendations = [] if args.skip_pilot else run_pilot(lambda0, "initial")
    decision = propose_shared_lambda(lambda0, recommendations)
    adjusted = decision.factor != 1.0
    checks = run_pilot(decision.candidate, "adjusted") if adjusted else recommendations
    scientific = not args.smoke and args.max_steps is None and args.train_draws == 16 and args.eval_draws == 64
    weight = freeze_shared_lambda(decision, checks, checked_lambda=decision.candidate) if scientific else None
    status = "validated" if weight is not None else "inconclusive" if scientific else "diagnostic"
    frozen = {
        "scientific_run": scientific,
        "sigma_u": sigma_u,
        "T_star_scaled": t_star,
        "xi_ref": constants.xi_ref,
        "lambda_scaled_start": lambda0,
        "status": status,
        "lambda_scaled_candidate": decision.candidate,
        "lambda_scaled_frozen": weight,
        "final_checks": [asdict(item) for item in checks],
        "adjustment_factor": decision.factor,
        "reason": decision.reason,
        "models_used": list(decision.models_used),
        "lambda_orig": weight / sigma_u if weight else None,
        "lambda_tilde": weight * constants.xi_ref**4 if weight else None,
        "kappa_by_arm": kappa_table(weight, t_star) if weight else None,
        "observed_sample_uses_same_lambda": True,
        "retested_adjustment": adjusted,
        "recommendations": [asdict(item) for item in recommendations],
        "linear_gate_passed": linear_gate.passed,
        "fno_gate_passed": None if fno_gate is None else fno_gate.passed,
        "fno_comparison": (
            "not_run" if fno_gate is None else ("main" if fno_gate.passed else "exploratory")
        ),
    }
    if weight is not None:
        dump_json(args.out_dir / "frozen_lambda.json", frozen)
    dump_json(args.out_dir / "pilot_decision.json", frozen)
    summary = {
        "section": "5.2",
        "scientific_run": scientific,
        "seed": args.seed,
        "device": str(device),
        "checkpoint_rule": CHECKPOINT_RULE,
        "sigma_u": sigma_u,
        "f_channel_rms": f_rms,
        "latent_rms": args.latent_rms,
        "linear_seconds": linear_summary["seconds"],
        "linear_best_epoch": linear_summary["best_epoch"],
        "linear_finite": linear_summary["finite"],
        "fno_seconds": None if fno_summary is None else fno_summary["seconds"],
        "fno_first_epoch_seconds": None if fno_summary is None else fno_summary["seconds_first_epoch"],
        "fno_peak_rss_bytes": None if fno_summary is None else fno_summary["peak_rss_bytes"],
        "fno_peak_cuda_bytes": None if fno_summary is None else fno_summary["peak_cuda_bytes"],
        "fno_finite": None if fno_summary is None else fno_summary["finite"],
        "frozen_lambda": frozen,
    }
    dump_json(args.out_dir / "section_5_2_summary.json", summary)

    print("\n" + "=" * 86)
    if weight is None:
        print(f"Pilot {status} ({decision.reason}). No weight frozen. See {args.out_dir / 'pilot_decision.json'}")
    else:
        print(f"Validated lambda_scaled={weight:.6e}. Wrote {args.out_dir / 'frozen_lambda.json'}")
    if fno_gate is not None and not fno_gate.passed:
        print("FNO physics comparisons are exploratory until a baseline passes both gates.")
    print("=" * 86)
    return 0


if __name__ == "__main__":
    sys.exit(main())
