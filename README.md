# `uq-pino`: Predictive Uncertainty Under Physics-Informed Neural Operator Training

`uq-pino` investigates how PDE residual supervision interacts with predictive uncertainty in probabilistic neural operators. The repository is organized into two connected research phases:

- **Part I (Completed):** *Does physics-informed training suppress predictive uncertainty?* — A controlled study on 2D periodic Poisson with hidden high-frequency forcing (**Setting 2**), where the true conditional distribution has known, nonzero variance.
- **Part II (In Progress):** *When does physics supervision make a neural operator overconfident?* — An extension to deterministic surrogate reliability (**Setting 1**), persistent operator/target mismatch, $H^{-2}$ Sobolev preconditioning, variable-coefficient periodic Darcy flow, and cross-resolution calibration ($32^2 \to 256^2$).

---

## Key Findings — Part I (Completed)

In Setting 2, a 2D periodic Poisson equation $-\Delta u = f_{\rm obs} + f_{\rm hidden}$ on a $32^2$ grid reveals forcing on observed modes ($\|k\|_\infty \le 8$) while hiding independent Gaussian forcing on 336 conjugate-symmetric Fourier pairs ($9 \le \|k\|_\infty \le 15$, accounting for $20\%$ of total solution $L^2$ energy). Both a **linear Fourier operator** and a **4-layer latent FNO** are trained with a combined energy score plus a frozen physics weight across six paired arms:

| Physics arm | Population variance weight $c$ | Held-out $\Delta T_{\mathcal H}$ vs. `none` (Exact theory) | Linear fixed (`best`, seeds 1–2) | FNO refreshed (`best`, seeds 1–2) |
| --- | :---: | ---: | ---: | ---: |
| `full_sample` (sample-wise residual) | $1$ | $-33.96\%$ | $-33.97\%$ | $-34.64\%$ |
| `mean_4` (mean of 4 draws) | $1/4$ | $-11.96\%$ | $-11.98\%$ | $-12.10\%$ |
| `mean_16` (mean of 16 draws) | $1/16$ | $-3.37\%$ | $-3.37\%$ | $-3.35\%$ |
| `unbiased_mean` (variance-corrected mean) | $0$ | $0.00\%$ | $-0.003\%$ | $-0.002\%$ |
| `observed_sample` (masked to $\mathcal O$) | $0$ on $\mathcal H$ | $0.00\%$ | $+0.000\%$ | $+0.403\%$ |

Main conclusions from confirmatory held-out test replication (seeds 1–2, 400 inputs/seed) and follow-up analyses:

1. **Sample-wise and finite-mean physics suppress genuine uncertainty in the predicted order** ($T_{\rm sample} < T_{\rm mean,4} < T_{\rm mean,16} < T_{\rm unbiased}$), with contraction growing monotonically with frequency (from $\sim 0.79\times$ true variance at shell 9 to $\sim 0.56\times$ at shell 15) and driving overconfidence (error-to-spread ratio rising from $1.00$ to $\sim 1.37$–$1.40$).
2. **Quantitative agreement with exact theory:** Both linear models (`<= 0.09` pp) and converged refreshed-label FNOs (`MAE = 0.0116`, Pearson $r = 0.9954$ across all 336 hidden modes) match the exact linear population optimum $J_c(b)$, and an exploratory $\lambda$ sweep confirms universal collapse onto $T_{\mathcal H}^*(\kappa_{\rm eff})/T_*$ across three orders of magnitude in $\kappa_{\rm eff} = c\lambda T_*$.
3. **Both corrections remove the direct penalty:** `unbiased_mean` and `observed_sample` meet strict $\pm 1\% / \pm 2\%$ equivalence to the data-only baseline across all passing baselines. On FNO, `observed_sample` additionally cuts spurious variance $T_{\mathcal H^c}/T_*$ by $38.7\%\text{–}50.2\%$ and observed-mode mean residuals by $33.5\%\text{–}48.4\%$.
4. **Memorization vs. physics suppression:** Single-completion fixed-label FNOs memorize stored labels by epoch 40 ($\sim 99.8\%$ variance collapse) unless early-stopped or trained with refreshed hidden completions, cleanly separating optimization-driven collapse from physics-induced contraction.

See [`PART-I-FINDINGS.md`](PART-I-FINDINGS.md) and [`paper/`](paper/) for the complete writeup and figures.

---

## Current Status & Future Objectives

### Completed Infrastructure & Early Part II Milestones

- **Part I:** Full implementation, Section 5.1 math checks, seed-0 development, frozen replication on seeds 1–2 (validation + single confirmatory held-out test pass), exact linear population solver, exploratory $\lambda$ sweep, and LaTeX manuscript in `paper/`.
- **Part II Stage 0 (Verification):** All Part II modules, dynamic-grid `Part2FNO` / `DeepEnsembleFNO`, Darcy spectral PCG solver ($256^2$ vs. $512^2$ verified to $3.07\times 10^{-12}$ relative $L^2$), Sobolev $H^{-2}$ preconditioning, LLLA Loewner checks, conformal wrappers, and band-measurability gates are implemented and pass `scripts/check_part2_math.py` and the 95-test `pytest` suite.
- **Part II Stage 1 (Timed GPU Pilot):** Passed all three production GPU checks (spread survival on Setting 1 Poisson without memorization collapse, unclamped `unbiased_mean` initial stability, and $128^2$ Regime B Darcy timing/VRAM budget projection of ~20–26 GPU-hours for Stage 2).
- **Part II Stage 2 (In Progress):** Completed the seed-0 validation sweep for `poisson_mismatch` (37 fits across `exact`, `target_shifted`, and 5-point `fd5` residuals), confirming boundary hits for 1-decade extensions and documenting negative-batch variance blow-up of unclamped `unbiased_mean` under strong mismatch.

### Future Objectives

1. **Complete Part II Stage 2 Seed-0 Validation Sweeps (Development):**
   - Run 1-decade §4.3 boundary extensions on `poisson_mismatch` (`finite_mean/exact` at $\tilde\lambda = 10.0$ and mismatched groups at $\tilde\lambda = 10^{-4}$), followed by seed-0 validation evaluation.
   - Complete the remaining seed-0 $\tilde\lambda$ sweeps across both **PNO** and **5-member Deep Ensemble** families:
     - `poisson_unlabeled` (Regime A, 5,000 unlabeled $32^2$ forcings, raw $L^2$ vs. $H^{-2}$).
     - `poisson_regime_b` ($128^2$ fine-forcing supervision through $\|k\|_\infty \le 31$, raw $L^2$ vs. $H^{-2}$).
     - `darcy_core` (Regime A periodic Darcy with natural coarse-grid subgrid mismatch, raw $L^2$ vs. $H^{-2}$).
     - `darcy_unlabeled` (Regime A with 5,000 unlabeled $32^2$ permeabilities, matched to Regime B sample count).
     - `darcy_regime_b` ($128^2$ physics residuals with 5,000 unlabeled permeabilities, resolving the subgrid flux $a\nabla u$).
   - Freeze validation-selected $\tilde\lambda^*$ independently per `(model_family, arm, preconditioner, residual_mode)` on seed 0 (leaving the seed-0 test split untouched).

2. **Frozen Multi-Seed Replication & Confirmatory Cross-Resolution Evaluation (Seeds 1–3):**
   - Replicate all primary Part II arms on seeds 1, 2, and 3 via `--multi-seed-from` without retuning, including both validation-selected $\tilde\lambda^*$ and matched-`exact` weight comparisons on `poisson_mismatch` (at both `best` and `last` checkpoints).
   - Run cross-resolution evaluation (`32^2`, `64^2`, `128^2`, `256^2`) on fixed band-limited inputs and newly revealed fine inputs (`--split val`, then a single confirmatory `--split test` pass per seed), aggregating across seeds 1–3 with `--compare`.
   - Test the pre-registered Band 2 frequency-dependent contraction prediction and classify net-harmful overconfidence ($\Delta\log V_B < 0$, $\Delta\log r_B > 0$, $r_{B,\lambda} > 1$, $|\log r_{B,\lambda}| > |\log r_{B,0}|$) across spectral bands and resolutions.

3. **Post-Hoc Uncertainty Quantification & Conformal Transfer:**
   - Fit **Last-Layer Laplace Approximation (LLLA)** Gaussian readouts (data-only, raw-$L^2$, and $H^{-2}$) on identical frozen no-physics FNO features to verify Proposition 3 covariance shrinkage and Sobolev preconditioning without retraining.
   - Benchmark **conformal prediction transfer** across resolutions—comparing frozen $32^2$ thresholds against target-grid recalibration for Millard et al.'s weighted $L^2$ ball and an adapted Stent–Boullé local-scale method.

4. **Longer-Term & Optional Extensions:**
   - **Stage 3 (Nonlinear PDE Extension):** Extend the framework to 1D/2D **viscous Burgers' equation** (with specified viscosity, initial spectrum, time-stepping, and dealiasing) to test how nonlinear high-frequency energy cascades interact with physics penalties—where linear-PDE shortcuts like `unbiased_mean` ($L\mathbb E[u] = \mathbb E[Lu]$) no longer apply directly.
   - **Physical-Space / Unknown-Subspace Scoring & Controls:** Generalize beyond known spectral hidden bands ($\mathcal H^+$) and known observed subspaces ($\mathcal O$) to practical proper scoring rules and physics-informed UQ methods for nonlinear or non-periodic PDEs.
   - **Optional Part I Seed 3:** Additional frozen replication seed for Part I if desired (currently low priority given $\sim 0.1$ pp cross-seed spread and sub-percent agreement with the exact population optimum).

---

## Installation & Quickstart

Requires **Python $\ge 3.11$** and [`uv`](https://docs.astral.sh/uv/) (dependencies are pinned in `pyproject.toml` and `uv.lock`).

```bash
# Sync the environment
uv sync

# Run the full test suite (95 tests across Part I and Part II)
uv run pytest

# Verify Part I and Part II mathematical & solver invariants
uv run python scripts/check_math.py
uv run python scripts/check_part2_math.py

# Fast local pipeline smoke checks (not scientific runs)
uv run python scripts/train_baselines.py --smoke
uv run python scripts/train_recovery.py --smoke
uv run python scripts/pilot_part2.py --smoke
uv run python scripts/train_part2.py --experiment poisson_mismatch --smoke
```

### GPU Training & Evaluation (Colab / Vast.ai)

Full training, timed GPU pilots, and full checkpoint scoring should be run on a GPU using `scripts/colab_train.sh` or `scripts/vast-train.sh` (both share the same CLI flags and pull new artifacts under `runs/` and `data/` back without overwriting):

```bash
# Part I: frozen replication & evaluation
scripts/colab_train.sh --recovery --seed 1 --all-arms
scripts/colab_train.sh --evaluate --run runs/section_5_2/seed1/attempt_001 --split val

# Part II: pilot, seed-0 sweeps, multi-seed replication, and cross-resolution evaluation
scripts/vast-train.sh --part2-pilot
scripts/vast-train.sh --part2-train --experiment darcy_core --seed 0
scripts/vast-train.sh --part2-train --experiment darcy_core --seed 1 \
  --multi-seed-from runs/part2/darcy/darcy_core/seed0/attempt_001
scripts/vast-train.sh --part2-evaluate \
  --run runs/part2/darcy/darcy_core/seed1/attempt_001 --split val

# Local plotting and between-seed aggregation from cached evaluation directories
uv run python scripts/evaluate_part2.py --plot-only runs/part2_evaluation/darcy/darcy_core/seed1/attempt_001
uv run python scripts/evaluate_part2.py --compare \
  runs/part2_evaluation/darcy/darcy_core/seed1/attempt_001 \
  runs/part2_evaluation/darcy/darcy_core/seed2/attempt_001 \
  runs/part2_evaluation/darcy/darcy_core/seed3/attempt_001
```

---

## Repository Structure

| Path | Description |
| --- | --- |
| `src/uq_pino/` | Core Python package: Part I (`poisson.py`, `fourier.py`, `losses.py`, `models.py`, `train.py`, `gates.py`, `pilot.py`, `evaluation.py`, `population.py`, `figures.py`) and Part II (`darcy.py`, `part2_data.py`, `part2_losses.py`, `part2_train.py`, `part2_metrics.py`, `part2_figures.py`, `llla.py`, `conformal.py`) |
| `scripts/` | CLI entry points for math verification, Part I & II training/pilots/evaluation, population optimum & $\lambda$ sweeps, paper figures, and Colab/Vast.ai GPU launchers |
| `tests/` | Pytest unit and end-to-end smoke tests covering both Part I and Part II |
| `paper/` | LaTeX source, sections, and generated figures for the Part I manuscript |
| `data/` | Generated dataset splits (`*.pt`); rebuilt by scripts, not hand-edited |
| `runs/` | Local checkpoints, logs, and evaluation reports organized in non-overwriting `attempt_NNN/` directories |

### Documentation Map

- [`PINO-Class-Project v3.md`](PINO-Class-Project%20v3.md) — Part I research plan, theory, and frozen replication protocol.
- [`PART-I-FINDINGS.md`](PART-I-FINDINGS.md) — Narrative summary and critical assessment of completed Part I results.
- [`PINO-Research-Extension v3.md`](PINO-Research-Extension%20v3.md) — Part II research plan, theory, and staged experimental design.
- [`PROJECT-STATUS.md`](PROJECT-STATUS.md) — Up-to-date validation record, seed-0 evidence, replication metrics, and remaining task checklist.
- [`AGENTS.md`](AGENTS.md) — Engineering workflow, commands, and protocol invariants for working in the codebase.
