# Independent review of research audit 1

14 December 2026 · [Audit with corrections](research-audit-1.md) · [Attempt 006 summary](attempt_006_summary.md) · [Project plan](PINO-Class-Project%20v2.md)

> **Phase 1 update.** This review describes the original audit and summary. Both documents now incorporate the corrections below. The CPU comparison and independent-mode counts have been fixed. The measurements and original run files remain unchanged.

**Preserve attempt_006 and revise the strength of the claims.** The audit correctly identifies departures from the planned FNO protocol and limits on statistical inference. The measured ordering of variance suppression survives those criticisms. Two claims in the audit go beyond the evidence. Fixed labels create an incentive to memorize, but collapse is not inevitable. A separate validation check also found measurable improvements in the refreshed FNO's observed-mode mean residual under both control penalties.

The audit found no arithmetic or Fourier-convention error that invalidates the fitted models. The most important work before a final report is to distinguish exploratory results from protocol evidence, quantify uncertainty, and replicate across training seeds.

## Assessment at a glance

| Audit finding | Assessment | Severity for the research conclusions |
|---|---|---|
| 1. FNO protocol status | Valid. Passing a recovery gate and following the planned protocol are separate questions. | Major |
| 2. Fixed-label FNO collapse | Collapse and copying were observed. The claimed guarantee is too strong. | Major |
| 3. CPU regression test | Reproduced. The test requires exact floating-point equality. | Minor |
| 4. Point estimates and selection | Valid. The summary overstates how far the results generalize. | Major |
| 5. No effect on the mean | Supported for the nearly exact linear control. Contradicted for one measured aspect of refreshed FNO mean fit. | Minor for the main variance result |
| 6. Hidden-mode counts | Valid reporting issue. The original gate decision is unchanged. | Minor |
| 7. Different checkpoint epochs | Valid observation under a common selection rule. | Low |

## 1. FNO recovery and protocol status

The [fallback rule](PINO-Class-Project%20v2.md#baseline-validation) allows one validation-only adjustment of latent scaling or training budget. In attempt_004 the FNO failed the variance gate on 15 modes. Only the linear model contributed to the [frozen weight decision](runs/section_5_2/seed0/attempt_004/frozen_lambda.json).

Attempts 005 and 006 lowered the FNO learning rate from 0.001 to 0.0002, added validation every 25 steps during the first epoch, and separated validation randomness from training. Only the fresh branch also changed the training labels. It draws a new hidden completion for each training input after the shared first epoch. Over 40 epochs the fresh FNO sees 40 distinct completions per input while the fixed FNO repeats one. The two branches receive equal numbers of optimizer steps.

All four data-only models passed the recovery gates at their best checkpoints in attempt_006. That is a valid descriptive result. The [run configuration](runs/section_5_2/seed0/attempt_006/arguments.json) also explicitly sets `scientific_run` to `false`. The summary should retain the gate results and qualify their interpretation.

| Experiment | Recommended role |
|---|---|
| Linear, fixed labels | Primary comparison, closest to the original protocol |
| Linear, refreshed labels | Exploratory robustness check |
| FNO, fixed labels | Exploratory finite-dataset comparison under revised optimization |
| FNO, refreshed labels | Exploratory conditional-distribution experiment with additional supervision |

Document any revised Model B protocol before further confirmatory runs. Keep attempts 004–006 in the development record.

## 2. Why the fixed FNO collapsed

All six fixed-label FNO arms selected checkpoints at step 250 or 375 of 5,000. At the final step, hidden physics-weighted variance was only 0.0017–0.0025 of its target. Training-label projections were 0.984–0.993, while validation projections stayed near zero. This is strong evidence of copying in these fits. The best checkpoints describe behavior early in training. Each fit still ran its full budget.

For a training input with a single target $y_i$, the expected empirical energy score for independent draws $U,U'$ from the forecast is

$$
\widehat{\mathrm{ES}}(Q_i,y_i)
=\mathbb E\lVert U-y_i\rVert
-\tfrac12\mathbb E\lVert U-U'\rVert
\ge 0.
$$

The triangle inequality gives the lower bound. A point mass at $y_i$ attains zero. The same reasoning applies to each projected pair score. An expressive model that can fit each input independently therefore has an incentive to memorize the stored targets.

That argument establishes an attainable optimum for the unrestricted data-only problem. It does not guarantee that a shared FNO reaches it, or that the same predictor minimizes the objective after adding physics. Model capacity, regularization, optimization and training duration matter. The linear operator retained uncertainty on the same fixed-label data. Its structure restricts how it can represent individual training realizations.

The comparison is consistent with two distinct mechanisms, memorization and physics-induced variance suppression. Report the selected and final checkpoints together. Claims about how reliably these mechanisms separate across training runs need additional seeds.

## 3. CPU regression test

Before the fix, I reproduced the exact-equality failure in [tests/test_recovery.py](tests/test_recovery.py) under default CPU threading. The same test passed with one OpenMP thread. Earlier implementation checks used constrained threading.

| First-epoch quantity | Fixed | Fresh |
|---|---:|---:|
| Field score | 0.69949591 | 0.69949597 |
| Hidden variance | 5,269,792.0 | 5,269,792.5 |

The relative discrepancy in hidden variance was about $9.5\times10^{-8}$, consistent with float32 reduction differences. The CPU test compares entire validation records for exact equality. Use appropriate relative and absolute tolerances for continuous metrics, including near-zero quantities. Keep exact checks for seeds, input identity, epoch and step indices.

The following commands now verify the fix from the repository root under default and single-thread settings.

```bash
.venv/bin/python -m pytest -q tests/test_recovery.py::test_recovery_smoke_pairs_first_epoch_and_preserves_attempts
OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_recovery.py::test_recovery_smoke_pairs_first_epoch_and_preserves_attempts
```

Both configurations passed after the tolerance change. No retraining was needed.

## 4. What the point estimates establish

The [saved results](runs/section_5_2/seed0/attempt_006/recovery_summary.json) show the same ordering of weighted variance in all four comparisons. Full sample physics produced the most suppression, followed by mean-of-4, mean-of-16 and unbiased mean physics. The population theory predicts a weak ordering at global optima. The observed strict ordering describes these fitted checkpoints.

| Arm | Approximate hidden variance reduction from its data-only baseline | Interpretation |
|---|---:|---|
| Full sample | 34–35% | Large, consistent within this seed |
| Mean of 4 | 12% | Clear descriptive separation |
| Mean of 16 | 3.3–3.5% | Smaller effect requiring closer uncertainty checks |
| Unbiased mean | Within 0.4% of baseline | Equivalence remains untested |
| Observed sample | Within 0.4% of baseline | Equivalence remains untested |

The direct linear gain calculation is particularly informative. All 336 independent hidden modes contracted under each biased penalty for both label policies. This is a property of the saved linear weights. Its reproducibility across training seeds remains open.

Three limitations affect inference.

- **Checkpoint selection.** The validation inputs used for selection also supplied the reported gates and comparisons. Reserve the untouched test split for evaluation after freezing the protocol.
- **Input and draw uncertainty.** The saved paired standard errors compare fresh against fixed labels. For comparisons between physics arms, resample whole input families with the arms, modes and completions paired. Check Monte Carlo sensitivity with independent prediction draws.
- **Training variability.** Input bootstraps condition on the fitted weights. Replicate with independent training seeds and report between-seed variability separately.

For example, the fixed FNO mean-of-16 total variance ratio of 0.9923 is below unity as a point estimate. Whether the interval excludes unity is unresolved. For preservation claims, define a scientifically meaningful equivalence margin before confirmatory evaluation. An interval containing zero alone cannot establish equivalence.

## 5. Do the control penalties affect the mean?

The audit correctly notes that the estimated mean-residual penalty is small compared with the energy score at selected checkpoints. A small loss value alone cannot establish that the term had negligible influence during optimization. The update depends on $\nabla_\theta F+\lambda\nabla_\theta P$, and a penalty that is small at convergence can have larger gradients earlier in training.

### Independent check of the refreshed FNO

I re-evaluated the [best refreshed FNO checkpoints](runs/section_5_2/seed0/attempt_006/fno/fresh) for the data-only, observed-sample and unbiased-mean arms. The outcome was the squared residual of the conditional mean on observed modes, divided by $T_*$. Lower values indicate better observed-equation fit.

For input $i$, let $R_{id}=LU_{id}-f_{\mathrm{obs},i}$ and let $\hat v_{R,i,k}$ be the unbiased sample variance of the complex residual coefficient across $D$ predictions. I averaged the following quantity over validation inputs, retaining negative corrected estimates.

$$
\widehat M_{\mathcal O,i}
=\frac{1}{T_*}\sum_{k\in\mathcal O}w_k
\left(\left|\overline{\widehat R}_{i,k}\right|^2-
\frac{\hat v_{R,i,k}}{D}\right),
$$

where $w_k$ are the Hermitian weights for the normalized real FFT.

| Arm | Normalized mean residual | Reduction from baseline | Paired 95% interval for arm minus baseline |
|---|---:|---:|---:|
| No physics | 5.867 × 10⁻⁵ | — | — |
| Observed sample | 2.920 × 10⁻⁵ | 50.2% | [−4.01, −1.86] × 10⁻⁵ |
| Unbiased mean | 3.453 × 10⁻⁵ | 41.1% | [−2.61, −2.22] × 10⁻⁵ |

Both intervals exclude zero. The reductions are substantial relative to a very small baseline. Their practical importance is uncertain. This result challenges the blanket claim that the controls do not affect mean fit. It concerns the observed equations for these particular refreshed FNO checkpoints.

**Scope and reproducibility.** I used all 200 validation inputs, CPU batches of eight, and 16 common prediction draws per input with the PyTorch generator reset to seed 81001 for each arm. I computed the spectral diagnostics in double precision. I used 10,000 paired bootstrap resamples of 200 inputs with replacement, NumPy `default_rng(81001)`, and the 2.5th and 97.5th percentiles of the mean paired differences. These exploratory intervals condition on one training seed and the selected checkpoints. They do not account for checkpoint selection or replace the planned 64-draw evaluation.

### The linear negative control

For the fixed linear model, the observed gains give the conditional mean directly. The exact weighted mean-residual penalty on validation inputs was already negligible.

| Arm | Exact $\lambda P_{\rm mean}$ |
|---|---:|
| No physics, evaluated at the shared weight | 1.1491 × 10⁻¹² |
| Unbiased mean | 1.1497 × 10⁻¹² |
| Observed sample | 1.1511 × 10⁻¹² |

This supports the audit's practical conclusion for the linear model and agrees with the [planned negative control](PINO-Class-Project%20v2.md#L97). The negative corrected estimates in the audit reflect estimation noise around a nearly zero squared residual.

### Where spurious variance decreased

The same independent FNO evaluation separated the observed band from the remaining frequencies outside the hidden band. Each entry is physics-weighted variance divided by $T_*$.

| Component | No physics | Observed sample |
|---|---:|---:|
| Observed modes | 0.00813 | 0.00093 |
| Modes outside both observed and hidden bands | 0.02324 | 0.01631 |
| Total outside the hidden band | 0.03136 | 0.01724 |

About half the decrease occurred outside the directly penalized observed modes. This is consistent with an indirect effect through shared FNO parameters. The decomposition alone cannot identify the causal pathway. Retain the observed-only arm and report mean fit separately from variance suppression.

## 6. Counting independent Fourier modes

The gate counts 343 stored hidden entries. Seven conjugate pairs on the zero column contribute duplicate entries, leaving 336 independent representatives. I checked the [attempt_004 evaluation fields](runs/section_5_2/seed0/attempt_004/fno/none/eval_fields.pt). All 15 failed variance entries were distinct representatives and none were on the zero column.

New gate reports count 336 representatives and preserve Hermitian weights in full spectral sums. The count discrepancy did not change the attempt_004 gate decision.

## 7. Different best-checkpoint epochs

All arms within an architecture received equal optimization budgets and used a common selection rule. Different validation minima are compatible with that design. For the fixed FNO, the difference between steps 250 and 375 merits a matched-step sensitivity analysis because performance deteriorates rapidly. Use the saved validation histories for available aggregate metrics. Detailed matched-step diagnostics would require weights from those steps if they were not retained.

## Recommended next steps

1. **Phase 1 completed.** The revised summary and audit distinguish the label policies and qualify claims about collapse and mean effects. The regression test and mode counts are corrected.
2. **Complete checkpoint evaluation.** Save per-input and per-mode diagnostics, compare physics arms with paired intervals, and report debiased mean errors, error-to-spread ratios and the spectral decomposition. The existing best and final checkpoints support these analyses without retraining.
3. **Freeze the next protocol.** Specify the Model B label policy, allowed adjustments, checkpoint rule, primary outcomes and equivalence margins before further confirmatory runs.
4. **Replicate and evaluate.** Add two independent paired training seeds, report seed variability separately, and evaluate the frozen models on the held-out test split last.

The review and independent measurements are recorded in the local agent event log under `research-audit-1-review`.
