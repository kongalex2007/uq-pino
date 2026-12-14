# Research audit 1 — Attempts 004–006 and the training code

14 December 2026 · Original event `research-audit-1` · [Independent review](research-audit-1-review.md) · [Corrected summary](attempt_006_summary.md)

## Verdict and correction history

The audit found no arithmetic or Fourier-convention error that invalidates the fits. The original summary overstated the status of the FNO comparison and the certainty of several single-seed estimates. It also exposed a regression test that required exact floating-point equality.

**Phase 1 correction.** The original audit overstated two conclusions. It described fixed-label collapse as guaranteed and inferred that the control penalties had no effect on the mean. Findings 2 and 5 below incorporate the independent review. The original audit and review events remain in the append-only handoff log. The saved runs, checkpoints and historical gate counts are unchanged.

## Evidence checked

- Section 5.1 mathematical checks passed. The Fourier conventions, combined energy score, physics losses and calibration agreed with the [project plan](PINO-Class-Project%20v2.md). The frozen weight satisfies $\lambda T_*=0.300$.
- At the original audit, 27 tests passed and one failed under default CPU threading. After the phase 1 correction, all 28 passed under default threading. All three recovery tests also passed with one OpenMP thread.
- The [attempt_006 results](runs/section_5_2/seed0/attempt_006/recovery_summary.json) support the hidden and total variance tables. Summed fit time was 91.8 minutes. The training and evaluation paths used no held-out test inputs for scoring or selection.
- The selected linear gains confirm contraction of all 336 independent hidden pairs under each biased arm for both label policies. For fixed labels and full-sample physics, shell 9 and shell 15 variance ratios were 0.798 and 0.558. Exact relative mean errors were approximately $1.5\times10^{-4}$ for data only and $1.1\times10^{-4}$ for full sample.

## Findings and disposition

### 1. FNO comparisons remain exploratory

**Major reporting issue, corrected in the summary.** The attempt_004 FNO failed the variance gate on 15 independent modes. Only the linear model contributed to the [weight decision](runs/section_5_2/seed0/attempt_004/frozen_lambda.json). The original fallback allowance covered a change to latent scaling or training budget. Attempts 005 and 006 changed the FNO learning rate, added first-epoch validation checks and isolated validation randomness.

The fixed branch retained its original labels. Only the refreshed branch changed supervision, giving the FNO 40 distinct hidden completions per input over 40 epochs. The [run configuration](runs/section_5_2/seed0/attempt_006/arguments.json) declares the experiment exploratory. All four selected data-only checkpoints passed the numerical gates. The fixed-label linear model is the primary comparison. The refreshed linear model provides a robustness check, and both FNO comparisons are exploratory.

### 2. The fixed FNO selected early weights and collapsed later

**Major interpretation issue.** The six fixed FNO arms selected steps 250 or 375 and all completed 5,000 steps. Final hidden variance ratios ranged from 0.0017 to 0.0025. Training-label projections ranged from 0.984 to 0.993 while validation projections stayed near zero.

With one label per input, a predictor that can interpolate every stored target attains zero empirical data-only energy score by putting all probability on each target. This incentive does not guarantee collapse under finite training, shared parameters or a combined physics objective. The linear model retained substantial variance with the same fixed labels. The FNO trajectories are consistent with late memorization and earlier physics-induced suppression. Their repeatability across seeds remains open.

The [prospective label policy](PINO-Class-Project%20v2.md#training-labels-for-future-runs) separates the fixed-pair protocol from the refreshed-label ablation. The summary now reports both selected and final FNO checkpoints.

### 3. CPU regression test used exact equality

**Minor scientific impact, fixed.** The original [recovery test](tests/test_recovery.py) failed under default threading and passed with `OMP_NUM_THREADS=1`. Float32 reductions varied in the seventh significant digit. On the GPU, the largest first-epoch validation objective difference was about $9.5\times10^{-8}$.

The test now checks discrete metadata exactly and compares shared first-epoch metrics with relative tolerance $10^{-6}$ and absolute tolerance $10^{-7}$. The absolute tolerance accommodates near-zero off-band variance. No training rerun was needed.

### 4. Single-seed validation estimates limit inference

**Major limitation, still open.** The same validation families informed checkpoint selection and estimation. The stored paired standard errors compare refreshed and fixed labels. They do not estimate uncertainty between physics arms. In particular, the fixed FNO mean-of-16 total ratio of 0.9923 is below unity as a point estimate. An interval is needed to assess the threshold crossing.

The revised summary distinguishes these observations from population claims. The full paired analysis, independent training seeds and held-out evaluation remain pending. Define an equivalence margin before using small differences to claim preservation.

### 5. Small penalties alone do not establish an absence of mean effects

**Corrected after an independent measurement.** The original audit compared weighted penalties to an energy score of about 5.1. These are reference values evaluated at the shared weight, including estimates for data-only checkpoints whose training objective omitted physics.

| Quantity | Approximate weighted value |
|---|---:|
| Variance penalty at truth | 0.30 |
| Estimated mean-residual penalty, linear data only | −0.000007 |
| Estimated mean-residual penalty, fresh FNO data only | 0.00005 |
| Estimated mean-residual penalty, fixed FNO data only | 0.0003 |

The negative linear estimate reflects sampling noise. The exact weighted mean-residual penalty from the linear gains was about $1.15\times10^{-12}$ for data only and both controls. The linear mean was already close to exact. For the FNO, the size of the loss at a checkpoint cannot determine the gradients earlier in training.

The [independent review](research-audit-1-review.md) measured a different quantity, the debiased squared observed-mode mean residual divided by $T_*$. With 16 new paired draws on 200 validation inputs, this fell from $5.867\times10^{-5}$ for data only to $2.920\times10^{-5}$ for observed-only physics and $3.453\times10^{-5}$ for unbiased-mean physics. Both paired 95% intervals for the change excluded zero. These exploratory estimates condition on the selected refreshed FNO weights and one training seed. Absolute differences were small.

Observed-only physics penalizes both the observed mean residual and variance on observed modes. About half of the measured reduction in spurious variance occurred outside both the observed and hidden bands. The causal pathway remains unresolved.

### 6. Independent Fourier counts

**Minor reporting issue, fixed for future reports.** Earlier gate files counted 343 stored entries, including seven redundant partners on the zero column. The [gate implementation](src/uq_pino/gates.py) now counts 336 independent representatives while retaining Hermitian weights in aggregate sums. None of the 15 attempt_004 failures was on the zero column. Its gate decision stands.

### 7. Different selected epochs

**Low concern.** All arms within each architecture received equal budgets and the same selection rule. Different validation minima are compatible with that design. Compare common steps in the saved histories as a sensitivity check, especially for the fixed FNO.

## Remaining work

The [summary's remaining evidence section](attempt_006_summary.md#8-remaining-evidence) lists the paired evaluation, spectral diagnostics, protocol freeze, additional seeds and held-out test evaluation. Phase 1 corrected the record and the two implementation issues. It did not complete the confirmatory study.
