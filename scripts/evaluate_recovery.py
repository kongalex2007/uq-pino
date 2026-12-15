#!/usr/bin/env python3
"""Re-score all six paired arms on validation (default) or held-out test inputs and report paired intervals."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from train_baselines import reserve_attempt
from uq_pino.data import build_splits, load_splits, splits_match
from uq_pino.evaluation import (
    BOOTSTRAPS, BOOTSTRAP_SEED, ORDER, PRIMARY_MARGIN, SENSITIVITY_MARGINS, arm_statistics,
    bootstrap_weights, evaluate_checkpoint, interval, modal_statistics, paired_statistics,
)
from uq_pino.poisson import PoissonSetting2
from uq_pino.train import PHYSICS_ARMS

DEFAULT_RUN = Path("runs/section_5_2/seed0/attempt_006")
VALID_SPLITS = ("val", "test")
SPLIT_INPUTS = {"val": 200, "test": 400}


def collect(run, out, device, data_path=None, batch_size=4, *, split="val", resume=False):
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split: {split!r}")
    args = json.loads((run / "arguments.json").read_text())
    if tuple(args["arms"]) != PHYSICS_ARMS:
        raise ValueError("Paired evaluation requires an --all-arms run.")
    seed = args["seed"]
    if split == "test" and not args["smoke"] and (seed == 0 or args.get("protocol") != "frozen_replication"):
        raise ValueError("Held-out test evaluation requires a frozen replication run (seed != 0).")
    data_path = data_path or Path(args.get("data_dir", "data")) / f"setting2_seed{seed}.pt"
    setting = PoissonSetting2()
    if args["smoke"]:
        # The trainer's tiny pipeline check uses in-memory splits.
        data = build_splits(setting, n_train=8, n_val=4, n_test=2, n_completions=2)
        data_path = "in-memory smoke"
    else:
        data = load_splits(data_path)
    if data["seed"] != seed or data["sigma_u"] != args["sigma_u"]:
        raise ValueError("Split seed or scale does not match the run.")
    split_data = data[split]
    sigma = data["sigma_u"]
    if (not np.isclose(setting.T_star_unscaled / sigma**2, args["T_star_scaled"], rtol=1e-9)
            or data["hidden_energy_fraction"] != setting.hidden_energy_fraction
            or (data["n"], data["obs_max_k"], data["hid_max_k"]) != (32, 8, 15)):
        raise ValueError("The reference problem or spectral normalization differs from the run.")
    if not args["smoke"] and (not splits_match(data, 1000, 200, 400, 8, seed)
                              or split_data["u"].shape != (SPLIT_INPUTS[split], 8, 32, 32)
                              or args["eval_draws"] != 64):
        raise ValueError("Expected the v3 split sizes, eight completions and 64 evaluation draws.")
    steps = [f"step_{step:06d}" for step in args.get("fno_save_steps", [])]
    checkpoints = {"linear": ["best", "last"], "fno": ["best", *steps, "last"]}
    if args.get("protocol") == "frozen_replication" and steps != ["step_000250", "step_000375"]:
        raise ValueError("Frozen replication requires both common FNO steps.")
    jobs = []
    for name in ("fno", "linear"):
        for ck in checkpoints[name]:
            for policy in ("fixed", "fresh"):
                for arm in PHYSICS_ARMS:
                    key = Path(name, policy, ck, arm)
                    path = run / name / policy / arm / f"{ck}.pt"
                    required = [path]
                    if arm == "none":
                        required.append(path.with_name(f"{ck}_gate.json"))
                    for item in required:
                        if not item.is_file():
                            raise FileNotFoundError(item)
                    cfg = json.loads((path.parent / "config.json").read_text())
                    if (cfg["model_name"], cfg["targets"], cfg["arm"], cfg["seed"]) != (name, policy, arm, seed):
                        raise ValueError(f"Checkpoint configuration mismatch in {path.parent}")
                    if cfg["lambda_scaled"] != (0 if arm == "none" else args["lambda_scaled"]):
                        raise ValueError(f"Unexpected physics weight in {path.parent}")
                    jobs.append((key, path))
    meta = {
        "run": str(run), "split": split, "data_path": str(data_path), "seed": seed,
        "protocol": args.get("protocol", "development"), "device": device,
        "draws": args["eval_draws"], "eval_seed": args["eval_seed"], "batch_size": batch_size,
        "n_inputs": len(split_data["f_obs"]), "completions": split_data["u"].shape[1],
        "sigma_u": sigma, "checkpoints": checkpoints,
    }
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if resume:
        if meta != json.loads(manifest.read_text()):
            raise ValueError("Run or inference settings differ from the cached evaluation.")
    else:
        with manifest.open("x") as f:
            json.dump(meta, f, indent=2)
    for i, (key, path) in enumerate(jobs, 1):
        file = (out / key).with_suffix(".npz")
        if resume and file.exists():
            continue
        print(f"[{i}/{len(jobs)}] {key}", flush=True)
        arrays = evaluate_checkpoint(path, split_data, setting, sigma, device, meta["eval_seed"],
                                     meta["draws"], batch_size)
        file.parent.mkdir(parents=True, exist_ok=True)
        pending = file.with_suffix(".partial.npz")
        np.savez(pending, **arrays)
        pending.replace(file)
    return meta


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(fields, out, repeats=BOOTSTRAPS):
    """One synchronized bootstrap for a whole seed, including both label policies."""
    from uq_pino.figures import plot_recovery

    meta = json.loads((fields / "manifest.json").read_text())
    if meta["split"] not in VALID_SPLITS:
        raise ValueError(f"Unsupported split in manifest: {meta['split']!r}")
    run = Path(meta["run"])
    setting = PoissonSetting2()
    rng_seed = BOOTSTRAP_SEED + meta["seed"]
    weights = bootstrap_weights(meta["n_inputs"], rng_seed, repeats)
    estimates, differences, controls, modes = [], [], [], []
    for model, checkpoints in meta["checkpoints"].items():
        for policy in ("fixed", "fresh"):
            source = run / model / policy
            selected_pass = json.loads((source / "none/best_gate.json").read_text())["passed"]
            for ck in checkpoints:
                key = {"model": model, "policy": policy, "checkpoint": ck}
                checkpoint_pass = json.loads((source / "none" / f"{ck}_gate.json").read_text())["passed"]
                key.update(selected_gate_passed=selected_pass, checkpoint_gate_passed=checkpoint_pass)
                group = fields / model / policy / ck
                arms = {}
                for arm in PHYSICS_ARMS:
                    with np.load(group / f"{arm}.npz") as archive:
                        arrays = dict(archive)
                    if arrays["scores_by_completion"].shape != (meta["n_inputs"], meta["completions"]):
                        raise ValueError(f"Invalid completion layout for {group}/{arm}")
                    stats = arm_statistics(arrays, weights)
                    arms[arm] = stats
                    for metric, values in stats.items():
                        estimates.append({**key, "arm": arm, "metric": metric, **interval(values)})
                    for row in modal_statistics(arrays, weights, setting, meta["sigma_u"]):
                        modes.append({**key, "arm": arm, **row})
                paired, verdicts = paired_statistics(arms, selected_pass and checkpoint_pass)
                differences.extend({**key, **row} for row in paired)
                controls.extend({**key, **row} for row in verdicts)
    out.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("estimates", estimates), ("contrasts", differences),
                           ("controls", controls), ("modes", modes)):
        write_csv(out / f"{filename}.csv", rows)
    settings = {
        **meta, "fields": str(fields), "bootstrap_repeats": repeats, "bootstrap_seed": rng_seed,
        "interval": "paired family percentile 95%", "primary_margin": PRIMARY_MARGIN,
        "sensitivity_margins": SENSITIVITY_MARGINS,
    }
    (out / "analysis.json").write_text(json.dumps(settings, indent=2) + "\n")
    plot_recovery(out, meta, estimates, modes)
    write_summary(out, settings, estimates, differences, controls)


def write_summary(out, meta, estimates, contrasts, controls):
    def selected(rows):
        return {(r["model"], r["policy"], r["arm"]): r for r in rows if r["checkpoint"] == "best"}

    def bounds(r, percent=False):
        if r["low"] is None:
            return "undefined"
        fmt = "+.3%" if percent else ".5f"
        if percent and max(abs(r["low"]), abs(r["high"])) < 0.0001:
            fmt = "+.6%"
        return f"{r['estimate']:{fmt}} [{r['low']:{fmt}}, {r['high']:{fmt}}]"

    hidden = selected(r for r in estimates if r["metric"] == "t_h")
    total = selected(r for r in estimates if r["metric"] == "t_total")
    changes = selected(r for r in contrasts if r["metric"] == "relative_t_h" and r["reference"] == "none")
    decisions = selected(r for r in controls if r["primary_margin"])
    is_test = meta["split"] == "test"
    title = f"# Held-out test results for seed {meta['seed']}" if is_test else f"# Validation results for seed {meta['seed']}"
    scope_note = (
        f"The ±{PRIMARY_MARGIN:.0%} classification is confirmatory on held-out test for passing primary "
        "fixed-label baselines. Refreshed labels and common-step/final checkpoints are exploratory diagnostics. "
        if is_test else
        f"The ±{PRIMARY_MARGIN:.0%} classification is diagnostic on validation. Refreshed labels are exploratory. "
    )
    footer_note = (
        "Intervals condition on the fitted weights and held-out test inputs. "
        if is_test else
        "Intervals condition on the fitted weights and validation inputs used for selection. "
    )
    lines = [
        title, "",
        f"Source run `{meta['run']}` ({meta['protocol']}). Selected checkpoints, "
        f"{meta['n_inputs']} inputs, {meta['completions']} completions and {meta['draws']} draws per input.",
        "", "Changes use the matched data-only baseline. Intervals use "
        f"{meta['bootstrap_repeats']:,} paired family resamples. {scope_note}"
        "A failed baseline gate precludes an equivalence claim.",
        "", "| Model | Labels | Arm | Hidden / truth | Hidden change [95% interval] | Total / truth [95% interval] | Control decision |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for key, row in hidden.items():
        change, verdict = "—", "—"
        if key in changes:
            change = bounds(changes[key], percent=True)
        if key in decisions:
            verdict = decisions[key]["decision"]
        if not row["selected_gate_passed"]:
            verdict = "baseline gate failed"
        lines.append(f"| {' | '.join(key)} | {row['estimate']:.4f} | {change} | {bounds(total[key])} | {verdict} |")
    lines.extend(["", "## Adjacent comparisons in the predicted ordering", "",
                  "Negative differences agree with the predicted ordering of total variance. "
                  "Intervals touching zero are inconclusive for a strict difference.", "",
                  "| Model | Labels | Arm | Minus | Difference / truth [95% interval] | Direction |",
                  "|---|---|---|---|---:|---|"])
    adjacent = set(zip(ORDER, ORDER[1:]))
    for r in contrasts:
        if (r["checkpoint"] != "best" or r["metric"] != "t_total"
                or (r["arm"], r["reference"]) not in adjacent):
            continue
        direction = "inconclusive"
        if r["low"] is not None and r["selected_gate_passed"]:
            if r["high"] < 0:
                direction = "lower"
            elif r["low"] > 0:
                direction = "higher"
        lines.append(f"| {r['model']} | {r['policy']} | {r['arm']} | {r['reference']} | "
                     f"{bounds(r)} | {direction} |")
    steps = [ck for ck in meta["checkpoints"]["fno"] if ck.startswith("step_")]
    lines.extend(["", "The CSV tables include selected and final weights. " +
                  ("Common FNO checkpoints include " + ", ".join(steps) + "." if steps else
                   "The source run did not save common-step FNO checkpoints."),
                  "", footer_note +
                  "They do not measure variability between training seeds.", ""])
    (out / "summary.md").write_text("\n".join(lines))


def compare_seeds(reports, out):
    """Descriptive sample SD across independent replications, never across bootstrap draws."""
    seeds = {}
    split = None
    for path in reports:
        meta = json.loads((path / "analysis.json").read_text())
        seed = meta["seed"]
        if seed == 0 or meta["protocol"] != "frozen_replication" or meta["split"] not in VALID_SPLITS:
            raise ValueError("Only frozen replication validation or test reports may be combined.")
        if split is None:
            split = meta["split"]
        elif meta["split"] != split:
            raise ValueError("Cannot mix validation and test reports in between-seed comparison.")
        if seed in seeds:
            raise ValueError(f"Duplicate training seed {seed}")
        seeds[seed] = path
    if len(seeds) < 2:
        raise ValueError("Need at least two distinct replication seeds.")
    rows = []
    keys = ("model", "policy", "checkpoint", "arm", "reference", "metric")
    for table in ("estimates", "contrasts"):
        grouped = defaultdict(dict)
        for seed, path in sorted(seeds.items()):
            with (path / f"{table}.csv").open() as f:
                for r in csv.DictReader(f):
                    grouped[tuple(r.get(k, "") for k in keys)][seed] = r["estimate"]
        for key, values in grouped.items():
            if values.keys() != seeds.keys():
                raise ValueError(f"Missing per-seed comparison for {key}")
            numbers = np.array(list(values.values()), dtype=float) if all(values.values()) else None
            rows.append({**dict(zip(keys, key)), **{f"seed_{s}": v for s, v in values.items()},
                         "mean": None if numbers is None else numbers.mean(),
                         "sample_sd": None if numbers is None else numbers.std(ddof=1)})
    write_csv(out / "between_seeds.csv", rows)
    (out / "sources.json").write_text(json.dumps({k: str(p) for k, p in seeds.items()}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run", type=Path, default=DEFAULT_RUN, help="Complete --all-arms attempt.")
    source.add_argument("--fields", type=Path, help="Regenerate reports from an existing evaluation manifest directory.")
    source.add_argument("--resume", type=Path, help="Complete an interrupted evaluation with its saved settings.")
    source.add_argument("--compare", type=Path, nargs="+", help="Compare completed replication report directories.")
    parser.add_argument("--split", choices=VALID_SPLITS, default="val",
                        help="Dataset split to evaluate (default: val; use test only for the single frozen-protocol held-out pass).")
    parser.add_argument("--data-path", type=Path, help="Use a relocated split file.")
    parser.add_argument("--out-dir", type=Path, help="Parent for a new evaluation attempt.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if args.compare:
        first_split = json.loads((args.compare[0] / "analysis.json").read_text()).get("split", "val")
        default_parent = Path("runs/test_evaluation/between_seeds") if first_split == "test" else Path("runs/evaluation/between_seeds")
        out = reserve_attempt(args.out_dir or default_parent)
        compare_seeds(args.compare, out)
        print(f"Between-seed comparison saved in {out}")
        return
    if args.resume:
        fields = args.resume
        meta = json.loads((fields / "manifest.json").read_text())
        if meta.get("split") not in VALID_SPLITS or (fields / "report").exists():
            parser.error("Resume only incomplete validation or test collections. Use --fields to rebuild a report.")
        collect(Path(meta["run"]), fields, meta["device"], Path(meta["data_path"]),
                meta["batch_size"], split=meta["split"], resume=True)
        out = fields / "report"
    elif args.fields:
        fields = args.fields
        out = reserve_attempt(args.out_dir or fields / "reports")
    else:
        seed = json.loads((args.run / "arguments.json").read_text())["seed"]
        base = Path("runs/test_evaluation") if args.split == "test" else Path("runs/evaluation")
        fields = reserve_attempt(args.out_dir or base / f"seed{seed}")
        label = "held-out test" if args.split == "test" else "validation"
        print(f"Saving {label} fields in {fields}", flush=True)
        collect(args.run, fields, args.device, args.data_path, args.batch_size, split=args.split)
        out = fields / "report"
    report(fields, out)
    print(f"Report saved in {out}")


if __name__ == "__main__":
    main()
