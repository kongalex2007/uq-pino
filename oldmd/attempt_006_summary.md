# Attempt 006 — Six physics arms on validation data

**The fixed-label linear model is the primary comparison.** At seed 0, full-sample physics reduced physics-weighted hidden variance by 33.98% relative to its data-only baseline. The reduction fell to 11.94% for a mean of four draws and 3.37% for a mean of sixteen. The unbiased-mean and observed-only estimates were within 0.01% of baseline. Equivalence and generalization across seeds remain open.

This is a development run. The [configuration](runs/section_5_2/seed0/attempt_006/arguments.json) records `scientific_run: false`. The refreshed linear fit is a robustness check. **Both FNO comparisons are exploratory.** See the [audit](research-audit-1.md) and [independent review](research-audit-1-review.md).

## 1. Run integrity and scope

All 24 fits completed with finite training metrics in 91.8 minutes of summed fit time. Initial weights matched attempt_005. Fixed and refreshed validation objectives during their shared first epoch agreed within $10^{-7}$. The test split remained untouched.

- **Weight selection.** In attempt_004 the FNO failed the variance gate on 15 independent modes. The linear model alone informed the [frozen weight](runs/section_5_2/seed0/attempt_004/frozen_lambda.json), with $\lambda T_*=0.30$. All physics arms retained that weight.
- **Protocol changes.** Attempts 005 and 006 lowered the FNO learning rate from 0.001 to 0.0002, added first-epoch checks every 25 FNO steps and separated validation randomness from training. These changes exceeded the [original fallback allowance](PINO-Class-Project%20v2.md#baseline-validation).
- **Label exposure.** Fixed runs reused one completion per training input. Refreshed runs used the same labels in epoch one, then drew a new completion each epoch. That gave the refreshed FNO 40 completions per input and the refreshed linear model 80.
- **Selection.** Each arm completed its full budget. The lowest validation objective with 16 draws selected its checkpoint. All four data-only models passed the numerical recovery gates at selection. The final fixed FNO failed. Gate results describe recovery at those weights and do not change protocol status.

Unless indicated otherwise, the tables report [selected-checkpoint point estimates](runs/section_5_2/seed0/attempt_006/recovery_summary.json) with 64 draws per input on the same 200 validation inputs used for selection.

## 2. Hidden variance relative to the oracle

The oracle reference for $T_{\mathcal H}/T_*$ is 1. Only the first numeric column uses the primary fixed-label linear comparison.

| Physics arm | Linear fixed | Linear fresh | FNO fixed | FNO fresh |
| --- | ---: | ---: | ---: | ---: |
| No physics | 0.9975 | 1.0006 | 1.0134 | 0.9990 |
| Full sample | 0.6586 | 0.6608 | 0.6648 | 0.6502 |
| Mean of 4 | 0.8784 | 0.8809 | 0.8882 | 0.8789 |
| Mean of 16 | 0.9640 | 0.9668 | 0.9776 | 0.9657 |
| Unbiased mean | 0.9975 | 1.0005 | 1.0097 | 0.9991 |
| Observed sample | 0.9975 | 1.0006 | 1.0094 | 1.0012 |

### Reduction relative to the corresponding data-only baseline

Negative values indicate a small increase. Extra digits distinguish the direction of near-zero estimates and do not indicate statistical precision.

| Physics arm | Linear fixed | Linear fresh | FNO fixed | FNO fresh |
| --- | ---: | ---: | ---: | ---: |
| Full sample | 33.98% | 33.96% | 34.39% | 34.92% |
| Mean of 4 | 11.94% | 11.96% | 12.35% | 12.02% |
| Mean of 16 | 3.37% | 3.37% | 3.53% | 3.34% |
| Unbiased mean | 0.00092% | 0.00507% | 0.36% | -0.00645% |
| Observed sample | 0.00001% | -0.00030% | 0.39% | -0.22% |

## 3. Total variance and the theoretical predictions

The full-operator ratio $T/T_*$ includes both hidden variance and variance outside the hidden band. The observed-only arm uses the same full operator here for comparison.

| Physics arm | Linear fixed | Linear fresh | FNO fixed | FNO fresh |
| --- | ---: | ---: | ---: | ---: |
| No physics | 0.9975 | 1.0006 | 1.0302 | 1.0303 |
| Full sample | 0.6586 | 0.6608 | 0.6707 | 0.6522 |
| Mean of 4 | 0.8784 | 0.8809 | 0.8993 | 0.8858 |
| Mean of 16 | 0.9640 | 0.9668 | 0.9923 | 0.9819 |
| Unbiased mean | 0.9975 | 1.0005 | 1.0278 | 1.0302 |
| Observed sample | 0.9975 | 1.0006 | 1.0199 | 1.0184 |

For every model and label policy, the point estimates for both hidden and total variance followed the same ordering.

$$
T_{\rm sample}<T_{\rm mean,4}<T_{\rm mean,16}<T_{\rm unbiased}.
$$

Corollary 2B.2 predicts a weak ordering of total variance at global population optima. These trained checkpoints show a strict ordering in this seed. The full-sample and both finite-mean total ratios were below unity, consistent with Corollary 2B.1. The fixed FNO mean-of-16 estimate of 0.9923 is particularly close to unity. Its threshold crossing remains inconclusive pending intervals.

## 4. Frequency dependence in the linear model

The learned gains give exact modal variances for each fitted linear model. The table averages the modal ratios to truth on two shells of the fixed-label model.

| Arm | Shell 9 | Shell 15 |
|---|---:|---:|
| No physics | 1.0033 | 0.9981 |
| Full sample | 0.7980 | 0.5579 |
| Mean of 4 | 0.9413 | 0.8303 |
| Mean of 16 | 0.9869 | 0.9492 |
| Unbiased mean | 1.0033 | 0.9981 |

For both label policies, all 336 independent hidden pairs had lower variance than their data-only counterparts under full-sample, mean-of-4 and mean-of-16 physics. With fixed labels, full-sample variance was about 20% below truth on shell 9 and 44% below on shell 15. This frequency dependence is consistent with the Poisson residual's $|\xi_k|^4$ weighting. It motivates the Sobolev preconditioning experiments in the [research extension](PINO-Research-Extension.md).

## 5. Exploratory FNO results with refreshed labels

Hidden and spurious variances are normalized by $T_*$. The hidden solution variance ratio $R_{L^2}$ omits the physics weighting. Lower energy scores are better.

| Arm | Hidden variance | Spurious variance | $R_{L^2}$ | Energy score |
| --- | ---: | ---: | ---: | ---: |
| No physics | 0.9990 | 0.0313 | 0.9996 | 5.11573 |
| Full sample | 0.6502 | 0.0020 | 0.7160 | 5.16173 |
| Mean of 4 | 0.8789 | 0.0069 | 0.9102 | 5.12035 |
| Mean of 16 | 0.9657 | 0.0162 | 0.9761 | 5.11603 |
| Unbiased mean | 0.9991 | 0.0311 | 0.9997 | 5.11561 |
| Observed sample | 1.0012 | 0.0172 | 1.0025 | 5.11558 |

Unbiased-mean and observed-only physics gave hidden variance close to baseline. Observed-only physics penalizes the observed mean residual and observed sample variance directly. Its total spurious variance was about 45% lower than baseline. A separate [16-draw diagnostic](research-audit-1-review.md) attributed about half of the decrease to frequencies outside both the observed and hidden bands. Shared weights could contribute to this indirect change. The small energy-score differences among the controls and baseline remain inconclusive.

## 6. Mean accuracy and sampling variability

| Linear fixed | Relative error of 64-draw mean | Exact learned mean relative error |
|---|---:|---:|
| No physics | 6.730% | 0.0152% |
| Full sample | 5.755% | 0.0114% |

The linear gains show that most of the apparent improvement in the sampled mean comes from lower Monte Carlo variability. The learned mean was already close to the oracle.

The independent review also found smaller debiased observed-mode mean residuals for both controls in the refreshed FNO. That targeted check used 16 new draws and paired input intervals conditional on the selected weights. The absolute differences were small. Its results are separate from the 64-draw comparisons above.

## 7. Selected and final FNO checkpoints

The fixed FNO selected early checkpoints and continued training through epoch 40. The table compares $T_{\mathcal H}/T_*$ at the selected and final weights. Epochs are numbered from one.

| Arm | Fixed epoch | Fixed selected | Fixed final | Fresh epoch | Fresh selected | Fresh final |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No physics | 2 | 1.01336 | 0.00183 | 37 | 0.99903 | 0.99560 |
| Full sample | 2 | 0.66483 | 0.00227 | 40 | 0.65022 | 0.65022 |
| Mean of 4 | 2 | 0.88824 | 0.00216 | 37 | 0.87891 | 0.87512 |
| Mean of 16 | 2 | 0.97761 | 0.00235 | 37 | 0.96570 | 0.96200 |
| Unbiased mean | 3 | 1.00971 | 0.00248 | 37 | 0.99909 | 0.99554 |
| Observed sample | 3 | 1.00943 | 0.00170 | 37 | 1.00124 | 0.99750 |

Final fixed-label training projections ranged from 0.984 to 0.993, while validation projections stayed near zero. All six fixed arms collapsed, including the data-only baseline. The fresh arms retained substantial variance at epoch 40. This is consistent with memorization contributing to late collapse separately from physics-induced suppression. A single stored completion rewards interpolation in the empirical data objective, but it does not guarantee collapse in a shared network.

## 8. Remaining evidence

1. Re-evaluate the saved checkpoints and retain per-input and per-frequency diagnostics, including debiased mean errors and error-to-spread ratios.
2. Bootstrap whole validation input families across paired physics arms. The saved standard errors compare label policies. Compare common optimizer steps where histories allow, alongside selected and final checkpoints.
3. Plot spectral recovery and normalized total, hidden and spurious variance. Include uncertainty intervals where available.
4. Before further confirmatory runs, freeze the label policy, optimization and selection rules, and a meaningful equivalence margin for preservation claims.
5. Replicate with two additional paired training seeds and report between-seed variability separately. Evaluate the held-out test split last.

The fixed linear comparison supports the predicted suppression pattern in these fitted weights. The FNO comparisons are exploratory, and variance equivalence and cross-seed generalization remain unresolved.
