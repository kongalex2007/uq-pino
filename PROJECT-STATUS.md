# Project Status & Validation Record

## 1. Document map

| Path | Role |
| --- | --- |
| [`PINO-Class-Project v3.md`](PINO-Class-Project%20v3.md) | Active Part I research plan (Setting 2 hidden-forcing Poisson, theory, frozen replication protocol) |
| [`PINO-Research-Extension v3.md`](PINO-Research-Extension%20v3.md) | Active Part II post-course plan (Setting 1 deterministic reliability, Darcy, $H^{-2}$ preconditioning, cross-resolution transfer) |
| [`PART-I-FINDINGS.md`](PART-I-FINDINGS.md) | Narrative summary of Part I held-out findings, exact linear population optimum comparison, exploratory $\lambda$ sweep, and critical assessment (numbers drawn from Section 4 below) |
| [`AGENTS.md`](AGENTS.md) | Code workflow, commands, working rules, handoff schema, and the rules for keeping these root documents consistent |
| [`PROJECT-STATUS.md`](PROJECT-STATUS.md) | This file: current progress, consolidated seed-0 development evidence, frozen replication results (seeds 1–2), and remaining tasks |
| `oldmd/` | Archived historical snapshots (`PINO-Class-Project v2.md`, `PINO-Research-Extension.md`, `attempt_006_summary.md`, `research-audit-1.md`, `research-audit-1-review.md`) |

## 2. Current state of Part I (`uq-pino`)

- **Section 5.1 mathematical verification:** Complete (`uv run python scripts/check_math.py` passes all 8 checks).
- **Test suite:** `uv run pytest` passes (`95 passed` across Part I tests `tests/test_math_checks.py`, `tests/test_population.py`, `tests/test_training.py`, `tests/test_recovery.py`, `tests/test_evaluation.py`, `tests/test_agent_log.py` and Part II tests `tests/test_part2_models_losses.py`, `tests/test_part2_data_solvers.py`, `tests/test_part2_uq_metrics.py`, `tests/test_part2_pipeline.py`). The recovery smoke test pins `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` to eliminate multithreaded float32 reduction drift across paired runs.
- **Seed 0 development (`attempt_001`–`attempt_006` + evaluation `attempt_002`):** Complete. Validation only; the held-out test split (`data/setting2_seed0.pt`) has never been evaluated.
- **Frozen replication protocol:** Implemented in [`scripts/train_recovery.py`](scripts/train_recovery.py) and documented in [`PINO-Class-Project v3.md`](PINO-Class-Project%20v3.md#frozen-protocol-for-replication). Replication seeds carry $\lambda_{\rm orig}=5.0757\times 10^{-7}$ from `attempt_004` and set $\lambda_{\rm scaled}=\lambda_{\rm orig}\sigma_u$ per split (giving $\kappa=0.297$ on seed 1 and $\kappa=0.299$ on seed 2).
- **Frozen replication (seeds 1 and 2 — validation and held-out test):** Complete. Both seeds trained under `frozen_replication` (`scientific_run: true`) and scored across all 72 checkpoints (`8` completions, `64` draws/input) on both validation (`200` families; [`runs/evaluation/between_seeds/attempt_001/between_seeds.csv`](runs/evaluation/between_seeds/attempt_001/between_seeds.csv)) and the single confirmatory held-out test pass (`400` families; [`runs/test_evaluation/between_seeds/attempt_001/between_seeds.csv`](runs/test_evaluation/between_seeds/attempt_001/between_seeds.csv)). The seed-0 development test split (`data/setting2_seed0.pt`) remains untouched.
- **Per-checkpoint diagnostics:** `scripts/train_recovery.py` saves `{checkpoint}_eval_fields.pt` (`mean_v`, `mean_sq`, `t_h_per`, `t_hc_per`), `T_total_over_T_star`, `xi_ref`, and `lambda_tilde` for every scored checkpoint.

## 3. Seed-0 development evidence (`attempt_004`–`attempt_006`)

All seed-0 runs are **development only** (`scientific_run: false` in `attempt_006`). They established the frozen physics weight, diagnosed late fixed-label FNO memorization, and motivated the frozen replication protocol.

### 3.1 Pilot and weight freeze (`attempt_004`)

- Linear baseline passed both recovery gates ($0/336$ failing representatives, $T_{\mathcal H}/T_*=1.0005$).
- FNO baseline (`lr=1e-3`) passed the aggregate gate ($T_{\mathcal H}/T_*=0.9689$ at epoch 0) but failed the per-mode variance gate on $15/336$ independent representatives (none on $k_y=0$) and collapsed by epoch 40 ($T_{\mathcal H}/T_*\approx 1.8\times 10^{-4}$).
- The linear model alone voted on the frozen weight in [`runs/section_5_2/seed0/attempt_004/frozen_lambda.json`](runs/section_5_2/seed0/attempt_004/frozen_lambda.json):
  - $\sigma_u = 0.068791$, $T_*^{\rm scaled} = 8.5920\times 10^6$, $\xi_{\rm ref} = 35.9275$
  - $\lambda_{\rm scaled} = 3.4916\times 10^{-8}$, $\lambda_{\rm orig} = 5.0757\times 10^{-7}$, $\tilde\lambda = 0.05818$, $\kappa_{\rm full} = 0.3000$.

### 3.2 Six-arm paired comparison (`attempt_006`, validation only)

All 24 fits (2 models $\times$ 2 label policies $\times$ 6 physics arms) completed with finite metrics in 91.8 minutes of summed fit time. Because `attempt_006` changed the FNO learning rate ($10^{-3}\to 2\times 10^{-4}$), added first-epoch checks every 25 steps, and isolated validation randomness, **the fixed-label linear model is the primary seed-0 comparison; refreshed linear is a robustness check; both FNO comparisons are exploratory.**

Selected-checkpoint point estimates on the 200 validation inputs (64 draws/input; from [`runs/section_5_2/seed0/attempt_006/recovery_summary.json`](runs/section_5_2/seed0/attempt_006/recovery_summary.json)):

#### Hidden physics-weighted variance ratio $T_{\mathcal H}/T_*$ (oracle $= 1$)

| Physics arm | Linear fixed (primary) | Linear fresh | FNO fixed (exploratory) | FNO fresh (exploratory) |
| --- | ---: | ---: | ---: | ---: |
| No physics | 0.9975 | 1.0006 | 1.0134 | 0.9990 |
| Full sample | 0.6586 | 0.6608 | 0.6648 | 0.6502 |
| Mean of 4 | 0.8784 | 0.8809 | 0.8882 | 0.8789 |
| Mean of 16 | 0.9640 | 0.9668 | 0.9776 | 0.9657 |
| Unbiased mean | 0.9975 | 1.0005 | 1.0097 | 0.9991 |
| Observed sample | 0.9975 | 1.0006 | 1.0094 | 1.0012 |

#### Total physics-weighted variance ratio $T/T_*$

| Physics arm | Linear fixed | Linear fresh | FNO fixed | FNO fresh |
| --- | ---: | ---: | ---: | ---: |
| No physics | 0.9975 | 1.0006 | 1.0302 | 1.0303 |
| Full sample | 0.6586 | 0.6608 | 0.6707 | 0.6522 |
| Mean of 4 | 0.8784 | 0.8809 | 0.8993 | 0.8858 |
| Mean of 16 | 0.9640 | 0.9668 | 0.9923 | 0.9819 |
| Unbiased mean | 0.9975 | 1.0005 | 1.0278 | 1.0302 |
| Observed sample | 0.9975 | 1.0006 | 1.0199 | 1.0184 |

The following observations use training-time point estimates. The [paired validation report](runs/evaluation/seed0/attempt_002/report/summary.md) adds intervals from a separate CUDA evaluation. Frozen cross-seed replication results (seeds 1–2) are recorded in Section 4 below.

- **Ordering:** Every architecture and label policy followed $T_{\rm sample} < T_{\rm mean,4} < T_{\rm mean,16} < T_{\rm unbiased}$ (contraction of ~34–35%, ~12%, and ~3.3–3.5% for full sample, mean-4, and mean-16; unbiased and observed-only controls within 0.4% of baseline).
- **Frequency dependence (linear exact gains):** All 336/336 independent hidden modes contracted under each biased arm for both policies. For fixed-label full-sample physics, shell-9 modal variance dropped to $0.7980$ of truth and shell-15 dropped to $0.5579$, matching the $|\xi_k|^4$ residual weighting. Exact learned mean relative $L^2$ error was $0.0152\%$ (no physics) vs. $0.0114\%$ (full sample); most of the 64-draw sampled-mean difference ($6.73\%$ vs. $5.76\%$) came from lower Monte Carlo spread.
- **Selected vs. final FNO checkpoints (memorization vs. suppression):** All six fixed-label FNO arms selected step 250 or 375 (epochs 2–3) and collapsed by epoch 40 ($T_{\mathcal H}/T_* \in [0.0017, 0.0025]$, training-label projections $0.984\text{–}0.993$, validation projections $\approx 0$). Refreshed-label FNO arms retained variance through epoch 40 ($T_{\mathcal H}/T_* \in [0.6502, 0.9975]$).
- **Control mean & spurious-variance effects (refreshed FNO diagnostic):** A targeted 16-draw paired validation check on the selected refreshed FNO weights found that both `observed_sample` and `unbiased_mean` reduced the debiased observed-mode mean residual relative to `none` ($5.867\times 10^{-5}\to 2.920\times 10^{-5}$ and $3.453\times 10^{-5}$, 95% paired bootstrap CIs excluding zero), and `observed_sample` reduced spurious variance $T_{\mathcal H^c}/T_*$ from $0.03136$ to $0.01724$ (roughly half on observed modes and half outside $\mathcal O\cup\mathcal H$).

## 4. Frozen replication evidence (seeds 1 and 2)

Both replication seeds ran under the frozen protocol (`scientific_run: true`, `24` fits and `72` checkpoints each, exact first-epoch pairing, independent `SeedSequence` refresh streams, zero missing or non-finite artifacts):

- **Seed 1:** [`runs/section_5_2/seed1/attempt_001`](runs/section_5_2/seed1/attempt_001) ($\sigma_u = 0.069430$, $\lambda_{\rm scaled} = 3.5241\times 10^{-8}$, $\kappa = 0.2972$); validation report in [`runs/evaluation/seed1/attempt_001/report/summary.md`](runs/evaluation/seed1/attempt_001/report/summary.md), held-out test report in [`runs/test_evaluation/seed1/attempt_001/report/summary.md`](runs/test_evaluation/seed1/attempt_001/report/summary.md).
- **Seed 2:** [`runs/section_5_2/seed2/attempt_001`](runs/section_5_2/seed2/attempt_001) ($\sigma_u = 0.068964$, $\lambda_{\rm scaled} = 3.5004\times 10^{-8}$, $\kappa = 0.2992$); validation report in [`runs/evaluation/seed2/attempt_001/report/summary.md`](runs/evaluation/seed2/attempt_001/report/summary.md), held-out test report in [`runs/test_evaluation/seed2/attempt_001/report/summary.md`](runs/test_evaluation/seed2/attempt_001/report/summary.md).

### 4.1 Validation evaluation (200 inputs/seed)

- **Between-seed validation aggregation:** [`runs/evaluation/between_seeds/attempt_001/between_seeds.csv`](runs/evaluation/between_seeds/attempt_001/between_seeds.csv) (`4,968` finite rows across seeds 1 and 2; seed 0 development excluded).

#### Cross-seed validation relative hidden variance change (`relative_t_h` vs. `none`, mean ± sample SD across seeds 1–2)

| Group | Checkpoint | `full_sample` | `mean_4` | `mean_16` | `unbiased_mean` | `observed_sample` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `linear/fixed` (primary) | `best` | -33.968% ± 0.071% | -11.976% ± 0.040% | -3.369% ± 0.011% | -0.003% ± 0.001% | +0.000% ± 0.000% |
| `linear/fresh` (exploratory) | `best` | -34.046% ± 0.106% | -11.967% ± 0.004% | -3.365% ± 0.003% | +0.001% ± 0.001% | -0.000% ± 0.000% |
| `fno/fixed` (primary\*) | `best` | -34.195% ± 0.048% | -11.943% ± 0.049% | -3.359% ± 0.027% | -0.004% ± 0.006% | +0.088% ± 0.104% |
| `fno/fixed` (common pass) | `step_000250` | -34.149% ± 0.018% | -11.834% ± 0.203% | -3.366% ± 0.017% | -0.039% ± 0.043% | +0.006% ± 0.011% |
| `fno/fresh` (exploratory) | `best` | -34.648% ± 0.061% | -12.087% ± 0.034% | -3.341% ± 0.014% | -0.004% ± 0.015% | +0.423% ± 0.309% |

- **\*Recovery gates and `fno/fixed` selection:** `linear/fixed`, `linear/fresh`, and `fno/fresh` passed all selected-checkpoint recovery gates on both seeds (`0/336` failed modes). For `fno/fixed`, all 6 arms selected `step_000250` on seed 1 (passed `0/336`; `step_000375` missed `1/336`) and `step_000375` on seed 2 (aggregate passed with $T_{\mathcal H}/T_*=0.992$, per-mode variance missed `1/336` modes at $k_x=4,k_y=10$, $|\log V|=0.4028>0.40$). At the pre-registered common checkpoint `step_000250`, `fno/fixed` passed all gates on both seeds (`0/336` failed modes). By `last` (epoch 40), `fno/fixed` collapsed via memorization on both seeds ($T_{\mathcal H}/T_*\in[0.0015,0.0023]$), whereas `fno/fresh` retained near-target variance.
- **Ordering, Corollary 2B.1, and spectral selectivity:** Across both seeds and all 12 checkpoint groups (`best`, `step_000250`, `step_000375`, `last`), every adjacent $T_{\rm total}/T_*$ 95% paired CI is strictly negative (`full_sample < mean_4 < mean_16 < unbiased_mean`), every biased arm strictly satisfies $T_{\rm total}/T_* < 1.0$, and `336/336` independent hidden modes contract below baseline at all selected and common-step checkpoints (`full_sample` shell 9 `~0.77–0.80` vs. shell 15 `~0.54–0.58`).
- **Control equivalence and FNO side benefits:** Every passing baseline (`linear/fixed`, `linear/fresh`, `fno/fresh` on both seeds; `fno/fixed/best` on seed 1) passed strict equivalence for both `unbiased_mean` and `observed_sample` at $\pm 2\%$ as well as $\pm 1\%$ and $\pm 5\%$. On seed 2, `fno/fixed` control verdicts and summary adjacent-ordering directions are properly gated as `inconclusive` due to the 1-mode baseline gate miss at step 375. On FNO, `observed_sample` reduced spurious variance $T_{\mathcal H^c}/T_*$ by 38.5–50.1% and observed-mode mean residuals by 33–48% while keeping hidden variance equivalent to baseline.

### 4.2 Confirmatory held-out test evaluation (400 inputs/seed)

- **Between-seed held-out test aggregation:** [`runs/test_evaluation/between_seeds/attempt_001/between_seeds.csv`](runs/test_evaluation/between_seeds/attempt_001/between_seeds.csv) (`4,968` finite rows across seeds 1 and 2; seed 0 development excluded).

#### Cross-seed held-out test relative hidden variance change (`relative_t_h` vs. `none`, mean ± sample SD across seeds 1–2)

| Group | Checkpoint | `full_sample` | `mean_4` | `mean_16` | `unbiased_mean` | `observed_sample` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `linear/fixed` (primary) | `best` | -33.967% ± 0.072% | -11.976% ± 0.041% | -3.368% ± 0.011% | -0.003% ± 0.001% | +0.000% ± 0.000% |
| `linear/fresh` (exploratory) | `best` | -34.046% ± 0.107% | -11.967% ± 0.004% | -3.365% ± 0.003% | +0.001% ± 0.001% | -0.000% ± 0.000% |
| `fno/fixed` (primary\*) | `best` | -34.203% ± 0.002% | -11.943% ± 0.065% | -3.360% ± 0.031% | -0.004% ± 0.004% | +0.084% ± 0.110% |
| `fno/fixed` (common pass) | `step_000250` | -34.156% ± 0.064% | -11.834% ± 0.219% | -3.366% ± 0.022% | -0.039% ± 0.045% | +0.006% ± 0.002% |
| `fno/fresh` (exploratory) | `best` | -34.644% ± 0.082% | -12.099% ± 0.006% | -3.350% ± 0.000% | -0.002% ± 0.012% | +0.403% ± 0.328% |

- **Confirmatory agreement with validation:** Across all 20 selected-checkpoint `relative_t_h` contrasts, held-out test point estimates agree with validation within `0.0398` percentage points on seed 1 and `0.0253` percentage points on seed 2 (`<= 0.001` pp on linear, `<= 0.040` pp on FNO).
- **Ordering, Corollary 2B.1, and spectral selectivity:** On both seeds, all `36/36` adjacent $T_{\rm total}/T_*$ contrasts across all 12 checkpoint groups are strictly negative (`full_sample < mean_4 < mean_16 < unbiased_mean`), all `36/36` biased arm estimates strictly satisfy $T_{\rm total}/T_* < 1.0$ (max selected upper 95% CI `0.98666` on seed 1 and `0.97333` on seed 2), and `336/336` independent hidden modes contract below baseline at every selected and common-step checkpoint (`full_sample` shell 9 `0.754–0.802` vs. shell 15 `0.542–0.578`).
- **Confirmatory control equivalence, gate-gating, and FNO side benefits:** Every passing baseline (`linear/fixed`, `linear/fresh`, `fno/fresh` on both seeds; `fno/fixed/best` on seed 1) confirms strict equivalence for both `unbiased_mean` and `observed_sample` at $\pm 2\%$ as well as $\pm 1\%$ and $\pm 5\%$. On seed 2, `fno/fixed` remains gated as `inconclusive` (`baseline_passed = False`) due to the 1-mode validation baseline gate miss at selected step 375, while its common-pass sensitivity checkpoint (`step_000250`) shows controls at `-0.071%` and `+0.004%`. On FNO, `observed_sample` cuts spurious variance $T_{\mathcal H^c}/T_*$ by 38.7–50.2% and observed-mode mean residuals by 33.5–48.4%, and improves combined energy score on `fno/fixed/best` (`d = -1.75e-4` on seed 1, `-1.25e-4` on seed 2; 95% CIs strictly `< 0`). By `last`, `fno/fixed` collapses via memorization ($T_{\mathcal H}/T_*\in[0.00152,0.00230]$) while `fno/fresh` retains variance ($T_{\mathcal H}/T_*\in[0.65029,0.99798]$).

### 4.3 Exploratory follow-up analyses (outside the frozen protocol)

- **Exact linear population optimum vs. held-out test (`src/uq_pino/population.py`, `scripts/population_optimum.py`):** Saved in [`runs/exploratory/population_optimum/attempt_001`](runs/exploratory/population_optimum/attempt_001/summary.md) (`scientific_run: false`, reads cached held-out test reports only). Exact population objective verified against unbiased Monte Carlo (`losses.py`, `50,000` inputs, `D=2`) to `< 5e-5` relative error (`total_rel_err = 1.88e-5`). Under fixed $\lambda_{\rm orig} = 5.0757\times 10^{-7}$, optimal variance ratios are scale-invariant across seeds 0–2 (`max diff <= 2.3e-7`) and predict $\Delta T_{\mathcal H} = -33.958\%$ (`full_sample`, $R_{L^2}=0.7314$), $-11.959\%$ (`mean_4`, $R_{L^2}=0.9119$), and $-3.366\%$ (`mean_16`, $R_{L^2}=0.9759$). Against 2-seed held-out test means, `linear/fixed/best` agrees within `0.017` pp (`full_sample` per-mode `MAE = 0.0123`, $r = 0.9863$), `linear/fresh/best` within `0.088` pp (`MAE = 0.0066`, $r = 0.9962$), `fno/fixed/best` within `0.245` pp (`MAE = 0.0391`, $r = 0.8647$), `fno/fixed/step_000250` within `0.198` pp (`MAE = 0.0393`, $r = 0.8704$), and converged `fno/fresh/best` within `0.686` pp (`MAE = 0.0116`, $r = 0.9954$).
- **Seed-0 validation-only exploratory $\lambda$ sweep (`scripts/exploratory_lambda_sweep.py`):** Saved in [`runs/exploratory/lambda_sweep/attempt_001`](runs/exploratory/lambda_sweep/attempt_001/summary.md) (`scientific_run: false`, `split_used: "val"`, `test_split_untouched: true`). Completed `36` paired 80-epoch `linear/fixed` fits across $\kappa_{\rm full}\in\{0.05,0.15,0.30,0.60,1.0,2.0,3.0\}$ (all finite). All 21 biased fits collapse onto the universal exact curve $T_{\mathcal H}^*(\kappa_{\rm eff})/T_*$ across $\kappa_{\rm eff}\in[0.0031,3.00]$ (`max |T_H/T* - theory| = 0.0026`, `max |rel diff| = 0.067` pp, `max |R_L2 - theory| = 0.0021`), with `full_sample` reaching $T_{\mathcal H}/T_*=0.1558$ (`-84.4%`) at $\kappa_{\rm full}=3.00$. Both controls remain stable up to $10\times$ the frozen weight: `observed_sample` drifts $\le 8.1\times 10^{-7}\%$, and unclamped `unbiased_mean` drifts `+0.065%` at $\kappa_{\rm full}=3.00$ with negative batch fraction steady at `0.491–0.493` and max grad norm `0.345` (matching `observed_sample` and below `full_sample`'s `0.588`).

## 5. Remaining work

### Part I (Class project — [`PINO-Class-Project v3.md`](PINO-Class-Project%20v3.md))

**Analysis protocol.** The [v3 decision rules](PINO-Class-Project%20v3.md#paired-analysis-and-equivalence) specify a ±2% margin for the relative change in hidden physics-weighted variance versus the paired data-only baseline. The ±1% and ±5% margins are sensitivity checks. Decisions use strictly contained 95% intervals and require baseline recovery. The primary comparison uses the selected fixed-label weights. Development and refreshed-label results remain separate. Across replication seeds, hidden training innovations use a separate key for each (seed, epoch) pair. Seed 0 retains the historical draws.

**Validation pipeline.** [evaluate_recovery.py](scripts/evaluate_recovery.py) scores all six arms, both models and both label policies, using every validation completion. The default source is attempt_006. Each invocation creates a fresh directory under `runs/evaluation/seed<N>/`. It leaves the source attempt intact. Run full checkpoint scoring on Colab (`scripts/colab_train.sh --evaluate ...`, where `--device` defaults to `cuda` on GPU); `--fields` and `--compare` may run locally. The device and evaluation batch size affect the random draws, so a re-evaluation can differ slightly from the original training-time diagnostics.

```bash
scripts/colab_train.sh --evaluate --run runs/section_5_2/seed0/attempt_006
```

- `manifest.json` and `<model>/<policy>/<checkpoint>/<arm>.npz` retain one row per validation family. The modal columns use the 336 independent representatives. Scores for all completions share the same predictions. All T terms use the full operator and are normalized by the oracle. The archived training gates determine baseline eligibility.
- `report/summary.md` gives selected-checkpoint estimates. `estimates.csv` and `contrasts.csv` cover all checkpoints. Differences use arm minus reference, except `relative_t_h`, which divides that difference by the reference mean. `controls.csv` contains the three margin decisions. `modes.csv` contains per-frequency variance ratios and signed debiased squared mean errors. The report includes scalar, variance and spectral figures in PDF and PNG.
- If inference is interrupted, resume with `scripts/colab_train.sh --evaluate --resume <eval_dir>` (or `uv run python scripts/evaluate_recovery.py --resume <eval_dir>` locally). It checks the manifest, skips completed checkpoint files and retries remaining checkpoints using the saved settings (including the recorded device).
- To regenerate the complete seed 0 report, run `uv run python scripts/evaluate_recovery.py --fields runs/evaluation/seed0/attempt_002`. This writes a new report under `reports/` using cached measurements and the source run's gate files. The source paths in the manifest are relative to the repo root unless given as absolute paths.
- Attempt_006 has selected and final checkpoints only. New frozen runs also supply steps 250 and 375 for every FNO arm. The evaluator rejects incomplete arm sets and missing scheduled checkpoints.

**Seed 0 development evaluation complete.** The [Colab T4 evaluation](runs/evaluation/seed0/attempt_002/report/summary.md) scored all 48 selected and final checkpoints on 200 validation families with eight completions and 64 draws per input. All 12 selected-checkpoint adjacent comparisons supported the predicted total-variance ordering. Both controls met the ±2% hidden-variance criterion in all four selected model and label combinations. The final fixed-label FNO baseline failed recovery, so its [control decisions](runs/evaluation/seed0/attempt_002/report/controls.csv) are inconclusive. The 10,000 paired bootstrap resamples measure variation across validation families conditional on the fitted weights. The [partial CPU evaluation](runs/evaluation/seed0/attempt_001/partial_fixed_fno_best/summary.md) remains separate.

**Part I (seeds 1–2 validation & held-out test) complete.** Seeds 1 and 2 are trained, evaluated, and aggregated on both validation ([`runs/evaluation/between_seeds/attempt_001`](runs/evaluation/between_seeds/attempt_001)) and the single confirmatory held-out test pass ([`runs/test_evaluation/between_seeds/attempt_001`](runs/test_evaluation/between_seeds/attempt_001)). The seed-0 development test split (`data/setting2_seed0.pt`) remains untouched.

- **Optional seed 3** (if additional replication compute is desired), keeping all results including failed baselines:

```bash
scripts/colab_train.sh --recovery --seed 3 --all-arms
scripts/colab_train.sh --evaluate --run runs/section_5_2/seed3/attempt_001
scripts/colab_train.sh --evaluate --run runs/section_5_2/seed3/attempt_001 --split test
uv run python scripts/evaluate_recovery.py --compare runs/evaluation/seed1/attempt_001/report runs/evaluation/seed2/attempt_001/report runs/evaluation/seed3/attempt_001/report
uv run python scripts/evaluate_recovery.py --compare runs/test_evaluation/seed1/attempt_001/report runs/test_evaluation/seed2/attempt_001/report runs/test_evaluation/seed3/attempt_001/report
```

The between-seed comparison writes individual estimates and descriptive sample standard deviations to `runs/evaluation/between_seeds/` (validation) or `runs/test_evaluation/between_seeds/` (test); a paired interval over inputs does not estimate variation across training seeds.

### Part II (Post-course extension — [`PINO-Research-Extension v3.md`](PINO-Research-Extension%20v3.md))

- **Code implementation, Stage 0 verification & pre-Stage-1 audit fixes complete:** All Part II library modules (`src/uq_pino/models.py`, `src/uq_pino/part2_losses.py`, `src/uq_pino/darcy.py`, `src/uq_pino/part2_data.py`, `src/uq_pino/llla.py`, `src/uq_pino/conformal.py`, `src/uq_pino/part2_metrics.py`, `src/uq_pino/part2_train.py`, `src/uq_pino/part2_figures.py`), CLIs ([`scripts/check_part2_math.py`](scripts/check_part2_math.py), [`scripts/pilot_part2.py`](scripts/pilot_part2.py), [`scripts/train_part2.py`](scripts/train_part2.py), [`scripts/evaluate_part2.py`](scripts/evaluate_part2.py)), GPU launcher hooks ([`scripts/colab_train.sh`](scripts/colab_train.sh), [`scripts/vast-train.sh`](scripts/vast-train.sh)), and Part II test suites (`tests/test_part2_models_losses.py`, `tests/test_part2_data_solvers.py`, `tests/test_part2_uq_metrics.py`, `tests/test_part2_pipeline.py`) are implemented and verified (including Option B Darcy forcing separation with full $f_{31}$ PDE solves/residuals and grid-invariant $f_{15}$ conditioning inputs, MC-debiased 64-draw PNO validation selection, matched Regime A `darcy_unlabeled` preset, and Stage 1 spread-to-error / survival gate & full-matrix budget projection):
  - **Stage 0 full verification (`uv run python scripts/check_part2_math.py`):** Passes all 6 checks, including Proposition 1 identities, dynamic-grid `SpectralConv2d`/`Part2FNO` discretization consistency across $32^2\text{–}256^2$, Poisson 3-way mismatch & $H^{-2}$ seminorm bound (`0.95120`), Proposition 3 LLLA feature match & Loewner bound, Darcy self-adjointness / 3/2-rule dealiasing / $256^2$ vs. $512^2$ PCG convergence (max relative $L^2$ error `3.07e-12`, coarse $32^2$ projected residual `0.253`), and the §2.2 band measurability gate (confirming that `max_k_f = 31` passes Band 3 whereas `max_k_f = 15` fails Band 3 at `0.045%` $L^2$ / `0.87%` $H^1$).
  - **Unit & end-to-end smoke pipeline tests:** `uv run pytest` passes all `95` tests (all `51` Part I tests + `44` Part II tests), exercising Stage 0 `--fast`, Stage 1 `--smoke`, Option B Darcy conditioning invariance, MC-debiased validation selection, `darcy_unlabeled` preset, Poisson train $\to$ evaluate (with LLLA Loewner check and Band-3 measurability gating) $\to$ `--plot-only`, and Darcy PNO + Deep Ensemble + `--multi-seed-from` (including `poisson_mismatch` matched-exact-weight pairing) + `--split test` (`newly_revealed_fine`) + `--compare` in isolated temporary directories. Repository `runs/` and `data/` remain untouched.
- **Stage 1 timed GPU pilot complete ([`runs/part2/pilot/attempt_001/pilot_summary.json`](runs/part2/pilot/attempt_001/pilot_summary.json)):** Non-smoke production pilot on `cuda:0` (`width=64`, `M=16`, `M_val=64`, `chunk_draws=null`) passed all three checks with zero non-finite values:
  - *Pilot 1 (Spread survival, Setting 1 Poisson PNO, 40 epochs, `98.71 s`, `1,842.5 MiB` peak VRAM):* Passed both `selected` and `last` gates (`best_epoch=40`, `best.pt == last.pt`). MC-debiased validation relative $L^2$ error reached `0.288%` (raw `0.310%`, `val_es_l2=0.00260`, `0%` nonpositive debiased fraction across all 40 epochs). Baseline PNO remained strongly underconfident on both bands (`Band 1`: $V=2.827\times 10^{-5}$, $E_{\rm deb}=3.350\times 10^{-6}$, $r_1=0.1185$; `Band 2`: $V=4.465\times 10^{-5}$, $E_{\rm deb}=4.188\times 10^{-6}$, $r_2=0.0938$), confirming spread survival without memorization collapse.
  - *Pilot 2 (Unclamped `unbiased_mean` stability, 16 steps from init at $\tilde\lambda=0.1$):* Passed (`all_finite=true`, `stable=true`, `negative_batch_fraction=0.0`, `grad_norm` median `0.987`, max `2.802`). Note: early-step residuals dominate $\hat v_R/M$, so late-epoch negative-batch behavior and $\tilde\lambda=1.0$ should still be monitored on seed-0 sweeps.
  - *Pilot 3 (Darcy timing, VRAM & Stage 2 budget):* `128^2` Regime B Darcy step (`phys_batch_size=8`, `192^2` de-aliased flux) took `229.3 ms` mean (`8,080.5 MiB` peak VRAM, `recommend_chunk_draws=false`); `32^2` Regime A Darcy step took `34.65 ms` mean; `200×64`-draw validation pass took `514.2 ms`. Projected Stage 2 training + validation budget is **`20.41` GPU-hours** (`8.40 h` Darcy Regime B, `3.78 h` Poisson Regime B, `6.37 h` Regime A + ablations, `1.87 h` validation), or ~23–26 GPU-hours end-to-end including unlabeled Regime A two-pass overhead, Darcy `256^2` dataset generation, cross-resolution evaluation, and any §4.3 edge-of-grid extensions.
- **Stage 2 seed-0 development sweeps (in progress; validation only, seed-0 test untouched):**
  - *`poisson_mismatch` PNO seed-0 sweep complete ([`runs/part2/poisson/poisson_mismatch/seed0/attempt_001/summary.json`](runs/part2/poisson/poisson_mismatch/seed0/attempt_001/summary.json)):* All `37` fits completed in `64.95 min` (`0` missing files, `0` non-finite entries, `~1.84 GiB` peak VRAM; `none` baseline reproduces Pilot 1 bit-for-bit at `0.288%` debiased rel-$L^2$ error, `val_mean_var = 7.38e-5`). On `exact` Poisson, `finite_mean` monotonically reduces error to `0.192%` at $\tilde\lambda=1.0$ (upper boundary hit), `unbiased_mean` hits an interior optimum at $\tilde\lambda=0.1$ (`0.204%`, `negB=1.9%`) before inflating variance $2.5\times$ at $\tilde\lambda=1.0$ (`negB=18.3%`), and `sample` worsens error at every $\tilde\lambda$ (`0.422%` best at $\tilde\lambda=0.01$; at $\tilde\lambda=1.0$, error jumps $5.4\times$ to `1.543%` while variance drops $39\%$). Under mismatch, `target_shifted` (`2.76–3.33%` at $\tilde\lambda=0.01$) is consistently harsher than `fd5` (`0.50–1.30%`), and unclamped `unbiased_mean` exhibits negative-batch variance blow-up for `target_shifted` at $\tilde\lambda\ge 0.01$ and for `fd5` at $\tilde\lambda\ge 0.1$ (`fd5` at $\tilde\lambda=0.01$ stays clean with `negB=0.0`, `var=9.12e-5`; overall `negB` up to `37.7%`, `last_var` up to `0.708`, `max_gn = 4,455.7` on `target_shifted` $\tilde\lambda=1.0$). Seven groups hit §4.3 grid boundaries (`finite_mean/exact` at `1.0`; all 6 mismatched groups at `1e-3`) and are ready for 1-decade seed-0 validation extensions (`10.0` and `1e-4`), followed by seed-0 validation evaluation and the remaining sweeps.
  - *Remaining Stage 2 sweeps and frozen replication (seeds 1–3) not yet started.* Ready-to-run commands under the Frozen Protocol for Part II:

```bash
# Stage 1 timed GPU pilot (spread survival, unbiased_mean stability, 128^2 Regime B Darcy timing)
scripts/vast-train.sh --part2-pilot
# (or on Colab: COLAB_GPU=A100 scripts/colab_train.sh --part2-pilot)

# Stage 2 development 1-seed validation sweeps (seed 0 only; test split untouched)
scripts/vast-train.sh --part2-train --experiment poisson_mismatch --seed 0
scripts/vast-train.sh --part2-train --experiment poisson_unlabeled --seed 0
scripts/vast-train.sh --part2-train --experiment poisson_regime_b --seed 0
scripts/vast-train.sh --part2-train --experiment darcy_core --seed 0
scripts/vast-train.sh --part2-train --experiment darcy_core --model-family deep_ensemble --seed 0
scripts/vast-train.sh --part2-train --experiment darcy_unlabeled --seed 0
scripts/vast-train.sh --part2-train --experiment darcy_unlabeled --model-family deep_ensemble --seed 0
scripts/vast-train.sh --part2-train --experiment darcy_regime_b --seed 0

# Frozen multi-seed replication (seeds 1, 2, 3) carrying validation-selected lambda_tilde* from seed 0:
scripts/vast-train.sh --part2-train --experiment darcy_core --seed 1 --multi-seed-from runs/part2/darcy/darcy_core/seed0/attempt_001
scripts/vast-train.sh --part2-train --experiment darcy_core --seed 2 --multi-seed-from runs/part2/darcy/darcy_core/seed0/attempt_001
scripts/vast-train.sh --part2-train --experiment darcy_core --seed 3 --multi-seed-from runs/part2/darcy/darcy_core/seed0/attempt_001

# Cross-resolution evaluation (validation default; single --split test pass on frozen replication seeds 1-3)
scripts/vast-train.sh --part2-evaluate --run runs/part2/darcy/darcy_core/seed1/attempt_001 --split val
scripts/vast-train.sh --part2-evaluate --run runs/part2/darcy/darcy_core/seed1/attempt_001 --split test
# Local re-plotting and between-seed aggregation from cached replication evaluation directories:
uv run python scripts/evaluate_part2.py --plot-only runs/part2_evaluation/darcy/darcy_core/seed1/attempt_001
uv run python scripts/evaluate_part2.py --compare runs/part2_evaluation/darcy/darcy_core/seed1/attempt_001 runs/part2_evaluation/darcy/darcy_core/seed2/attempt_001 runs/part2_evaluation/darcy/darcy_core/seed3/attempt_001
```
