
# Attempt 006 — Full physics comparison

The experiment produced strong evidence for the project's central hypothesis. Sample-wise physics enforcement suppresses predictive uncertainty, finite-ensemble averaging progressively weakens that suppression, and unbiased mean enforcement preserves uncertainty remarkably well.

The pattern holds across both architectures and both training-label regimes.

## 1. Run integrity

| Check | Result |
|---|---|
| Completed training runs | ✅ 24/24 |
| Numerical stability | ✅ All finite |
| Baseline recovery gates | ✅ 4/4 best checkpoints |
| Initialization matched attempt_005 | ✅ |
| Paired first-epoch objectives | ✅ Within 10⁻⁷ |
| Frozen λ preserved | ✅ |
| Total training time | 91.8 minutes |
| Test set | Untouched |

## 2. Primary result — Hidden uncertainty recovery

The following table reports physics-weighted hidden variance T_{ℋ}/T_{*} at the best validation checkpoints. The ideal value is 1.0.

| Physics arm | Linear fixed | Linear fresh | FNO fixed | FNO fresh |
|---|---:|---:|---:|---:|
| No physics | 0.9975 | 1.0006 | 1.0134 | 0.9990 |
| Full sample | 0.6586 | 0.6608 | 0.6648 | 0.6502 |
| Mean of 4 | 0.8784 | 0.8809 | 0.8882 | 0.8789 |
| Mean of 16 | 0.9640 | 0.9668 | 0.9776 | 0.9657 |
| Unbiased mean | 0.9975 | 1.0005 | 1.0097 | 0.9991 |
| Observed sample | 0.9975 | 1.0006 | 1.0094 | 1.0012 |

### Variance suppression relative to each data-only baseline

| Physics arm | Linear fixed | Linear fresh | FNO fixed | FNO fresh |
|---|---:|---:|---:|---:|
| Full sample | 33.98% | 33.96% | 34.39% | 34.92% |
| Mean of 4 | 11.94% | 11.96% | 12.35% | 12.02% |
| Mean of 16 | 3.37% | 3.37% | 3.53% | 3.34% |
| Unbiased mean | <0.01% | 0.01% | 0.36% | −0.01% |
| Observed sample | <0.01% | <0.01% | 0.39% | −0.22% |

Negative suppression denotes a small variance increase.

The predicted ordering holds in all four comparisons:

\[
\boxed{
T_{\rm sample}
<
T_{\rm mean,4}
<
T_{\rm mean,16}
<
T_{\rm unbiased}
}
\]

The agreement between the linear operator and nonlinear FNO is particularly encouraging.

## 3. Does the theoretical bound hold?

The project also requires checking total physics-weighted variance, including spurious variance outside the hidden band.

| Arm | Linear fixed | FNO fixed | FNO fresh |
|---|---:|---:|---:|
| No physics | 0.9975 | 1.0302 | 1.0303 |
| Full sample | 0.6586 | 0.6707 | 0.6522 |
| Mean of 4 | 0.8784 | 0.8993 | 0.8858 |
| Mean of 16 | 0.9640 | 0.9923 | 0.9819 |
| Unbiased mean | 0.9975 | 1.0278 | 1.0302 |
| Observed sample | 0.9975 | 1.0199 | 1.0184 |

All sample-wise and finite-mean arms satisfy the observed inequality

T(Q_{λ})<T(Q_{*}).

This is consistent with Corollary 2B.1. Statistical confidence intervals are still needed, particularly for FNO fixed mean-16, which is close to unity.

## 4. New finding — Suppression is frequency dependent

I independently inspected the learned linear Fourier gains directly from the saved checkpoints.

For the fixed-label linear model:

| Arm | Shell k_{∞}=9 | Shell k_{∞}=15 |
|---|---:|---:|
| No physics | 1.0033 | 0.9981 |
| Full sample | 0.7980 | 0.5579 |
| Mean of 4 | 0.9413 | 0.8303 |
| Mean of 16 | 0.9869 | 0.9492 |
| Unbiased mean | 1.0033 | 0.9981 |

All 336 independent hidden Fourier modes contracted under each of the three biased physics penalties, under both label policies.

The full-sample penalty suppresses approximately:

- 20% of variance at shell 9.
- 44% of variance at shell 15.

This provides direct evidence of preferential high-frequency suppression, consistent with the Poisson residual's |ξₖ|⁴ weighting.

It also creates a natural motivation for the Sobolev-preconditioned physics experiments in the research extension.

## 5. FNO fresh — The cleanest nonlinear experiment

| Arm | Hidden variance | Spurious variance | R_{L²} | Energy score ↓ |
|---|---:|---:|---:|---:|
| No physics | 0.9990 | 0.0313 | 0.9996 | 5.11573 |
| Full sample | 0.6502 | 0.0020 | 0.7160 | 5.16173 |
| Mean of 4 | 0.8789 | 0.0069 | 0.9102 | 5.12035 |
| Mean of 16 | 0.9657 | 0.0162 | 0.9762 | 5.11603 |
| Unbiased mean | 0.9991 | 0.0311 | 0.9997 | 5.11561 |
| Observed sample | 1.0012 | 0.0172 | 1.0025 | 5.11558 |

Two observations stand out.

Unbiased mean enforcement preserves essentially the entire hidden distribution's variance.

Observed-only enforcement preserves hidden variance while reducing spurious variance by approximately 45%. This makes it a particularly interesting candidate for practical uncertainty-aware physics training.

The small energy-score differences among the baseline, unbiased, and observed-only arms remain inconclusive without paired intervals.

## 6. Important correction concerning mean accuracy

The reported relative L2 errors initially suggest that full-sample physics substantially improves mean prediction.

I checked the exact conditional means using the learned linear gains.

| Linear fixed | Reported 64-draw error | Exact learned mean error |
|---|---:|---:|
| No physics | 6.730% | 0.0152% |
| Full sample | 5.755% | 0.0114% |

Most of the apparent improvement comes from reduced Monte Carlo variability when estimating the mean.

A narrower predictive distribution can make the sampled mean look more accurate. The report should distinguish this effect from genuine improvement in conditional mean learning.

## 7. Memorization remains a separate mechanism

The fixed-label FNO eventually collapses under every physics configuration.

| Arm | Best epoch | Final T_{H}/T_{*} |
|---|---:|---:|
| No physics | 2 | 0.00183 |
| Full sample | 2 | 0.00227 |
| Mean of 4 | 2 | 0.00216 |
| Mean of 16 | 2 | 0.00235 |
| Unbiased mean | 3 | 0.00248 |
| Observed sample | 3 | 0.00170 |

Final training-label projections range from 0.984 to 0.993.

The refreshed FNO remains stable across all six configurations. This supports our earlier interpretation that empirical memorization and physics-induced variance suppression are separate phenomena.

## 8. What remains before the scientific report

I would stop hyperparameter tuning and move into statistical evaluation.

| Priority | Task |
|---|---|
| 1 | Re-evaluate saved checkpoints and retain per-input, per-frequency diagnostics |
| 2 | Compute paired bootstrap confidence intervals across physics arms |
| 3 | Calculate debiased conditional mean errors and error-to-spread ratios |
| 4 | Generate the publication-quality variance and spectral figures |
| 5 | Replicate with two additional paired seeds |
| 6 | Perform the final held-out test evaluation |

One limitation of the current recovery script is that its saved paired standard errors compare fresh versus fixed labels. They do not provide the physics-arm comparisons required for the final report. Those can be recovered from the existing checkpoints without retraining.

## Overall verdict

| Research objective | Status |
|---|---|
| Linear baseline recovery | ✅ |
| Nonlinear FNO recovery | ✅ |
| Sample-wise variance suppression | ✅ |
| Finite-ensemble ordering | ✅ |
| Unbiased variance preservation | ✅ |
| Observed-only variance preservation | ✅ |
| Frequency-dependent suppression | ✅ Linear model verified |
| Separation of memorization and physics effects | ✅ Strong evidence |
| Statistical uncertainty quantification | Pending |
| Multi-seed generalization | Pending |

Attempt_006 is the strongest experimental result so far. It establishes a coherent single-seed result across architecture, supervision regime, physics formulation, and Fourier frequency.

The next script should focus on evaluation and statistical analysis of these checkpoints. I would preserve attempt_006 unchanged.

Review recorded in agent/events.jsonl under attempt-006-all-arms-review.