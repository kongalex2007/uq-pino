# Part I findings and assessment

Summary of the completed Part I (Setting 2, hidden-forcing periodic Poisson) and a critical assessment of the project. Numbers come from the frozen replication seeds 1–2 and the single held-out test pass (400 inputs per seed, 8 completions, 64 draws per input). Detailed records and artifact paths are in [`PROJECT-STATUS.md`](PROJECT-STATUS.md). The design and theory are in [`PINO-Class-Project v3.md`](PINO-Class-Project%20v3.md).

## 1. Setup in one paragraph

Periodic Poisson on a $32^2$ grid. The forcing on modes $9\le\|k\|_\infty\le15$ is hidden from the model, so the true conditional law has real variance there. Both a linear Fourier operator and a latent FNO are trained with a combined energy score plus one frozen physics weight ($\lambda_{\rm orig}=5.0757\times10^{-7}$, full-sample $\kappa\approx0.30$). Six physics arms are compared against a matched data-only baseline: none, full-sample ($c=1$), mean of 4 ($c=1/4$), mean of 16 ($c=1/16$), unbiased mean ($c=0$), and observed-mode-only sample physics.

## 2. Findings

### 2.1 Physics on samples suppresses hidden uncertainty, in the predicted order

Relative change in hidden physics-weighted variance $T_{\mathcal H}$ versus the data-only arm. Selected checkpoints, held-out test, mean across seeds 1–2 ([`runs/test_evaluation/between_seeds/attempt_001/between_seeds.csv`](runs/test_evaluation/between_seeds/attempt_001/between_seeds.csv)):

| Physics arm | Linear, fixed labels (primary) | FNO, fixed labels\* | FNO, refreshed labels (exploratory) |
| --- | ---: | ---: | ---: |
| Full sample ($c=1$) | −33.97% | −34.20% | −34.64% |
| Mean of 4 ($c=1/4$) | −11.98% | −11.94% | −12.10% |
| Mean of 16 ($c=1/16$) | −3.37% | −3.36% | −3.35% |
| Unbiased mean ($c=0$) | −0.003% | −0.004% | −0.002% |
| Observed-mode sample | +0.000% | +0.084% | +0.403% |

\*Only seed 1 has an eligible fixed-label FNO baseline. On seed 2 the selected checkpoint (step 375) missed the per-mode variance gate on 1 of 336 modes ($k=(4,10)$, $|\log V|=0.4028>0.40$), so seed 2's fixed-label FNO comparison is inconclusive under the pre-registered rules. The two-seed FNO average is descriptive.

- **Ordering.** On both seeds, all 36/36 adjacent total-variance contrasts are strictly negative ($T_{\rm sample}<T_{\rm mean,4}<T_{\rm mean,16}<T_{\rm unbiased}$) across all 12 checkpoint groups.
- **Corollary 2B.1.** Every biased arm has $T_{\rm total}/T_*<1$ with the whole 95% interval below one.
- **Spectral shape.** All 336/336 independent hidden modes contract at every selected and common-step checkpoint. Contraction grows with frequency, consistent with the $|\xi_k|^4$ residual weighting: full-sample physics keeps about 0.75–0.80 of the true variance at shell 9 and 0.54–0.58 at shell 15.
- **Stability.** Held-out test agrees with validation within 0.04 percentage points on every selected-checkpoint contrast. Between-seed standard deviations are at most about 0.1 percentage points for the biased arms.

### 2.2 Both corrections remove the direct penalty

- The unbiased mean residual and observed-mode-only physics meet strict equivalence to the data-only baseline at ±2% (and at ±1% and ±5%) for every baseline that passed its gates: linear fixed and refreshed on both seeds, refreshed FNO on both seeds, and fixed FNO on seed 1.
- For the linear model this is close to built in: masked physics touches only the observed gains, and the hidden variance changes by about $10^{-6}\%$.
- On the FNO, observed-mode physics also helps: spurious variance $T_{\mathcal H^c}/T_*$ falls 38.7–50.2%, observed-mode mean residual falls 33.5–48.4%, and the combined energy score improves on fixed-label FNO ($d=-1.75\times10^{-4}$ on seed 1 and $-1.25\times10^{-4}$ on seed 2, 95% intervals below zero).

### 2.3 Suppression causes overconfidence

The lost spread is not replaced by lower error. On seed 1 held-out test, linear fixed labels:

| Arm | Hidden $L^2$ variance ratio $R_{L^2}$ | Hidden error-to-spread |
| --- | ---: | ---: |
| None | 1.003 | 0.999 |
| Mean of 16 | 0.979 | 1.023 |
| Mean of 4 | 0.914 | 1.095 |
| Full sample | 0.733 | 1.365 |

The FNO shows the same pattern (full sample: 1.378 fixed, 1.397 refreshed).

### 2.4 Fixed-label FNOs memorize (side finding)

With one stored completion per training input, every fixed-label FNO arm selects an early checkpoint (step 250 or 375 of 5,000) and collapses by epoch 40 to $T_{\mathcal H}/T_*\in[0.0015,0.0023]$. It reproduces the stored training completions instead of the conditional law. Refreshed labels keep the variance near target through epoch 40 ($T_{\mathcal H}/T_*\in[0.650,0.998]$, depending on arm). This collapse (about 99.8% of hidden variance lost) is much larger than the physics-induced contraction. It needs either early stopping or several hidden completions per input.

## 3. Assessment

### Strengths

- **The test matches the theory.** Setting 2 provides exact targets ($V_k^*$, $T_*$, $m_*$), so Corollaries 2B.1 and 2B.2 are checked against analytic values instead of simulated estimates.
- **The protocol is disciplined.** It separates development and replication seeds, freezes the physics weight and equivalence margins in advance, uses the test split once, pairs arms by data, initialization and draws, and enforces gate rules even when that costs a result (seed 2 fixed FNO). Evaluation tables reproduce from cached fields to about $10^{-12}$.
- **The controls isolate the mechanisms.** Full versus observed-mode physics separates which equations are enforced. Finite-mean versus unbiased-mean separates the $1/M$ averaging penalty.
- **The memorization finding** is useful in practice for anyone training generative neural operators on one label per input.

### Weaknesses and limits (most important first)

1. **Direction is tested, size is not.** No code predicts how much variance each arm should lose. For the linear model, the population minimizer of $J_c$ over the gains $b_k$ can be computed numerically (for example, Monte Carlo optimization of the population objective). Comparing the learned −34.0% / −12.0% / −3.4% and the per-mode ratios against that prediction would make the evidence quantitative. This is the cheapest high-value addition.
2. **The linear result is close to guaranteed.** The operator is Fourier-diagonal, the hidden law is Gaussian and the truth lies in the model class, so Proposition 2B nearly forces the outcome. The linear experiment mainly shows that the optimizer reaches it. The more informative test is the FNO, which has one eligible fixed-label replication seed.
3. **The fixed-label FNO evidence comes from an early checkpoint.** Selection stops at step 250 or 375 of 5,000 (epochs 2–3), so "what survives nonlinear parameterization" is measured on a briefly trained network. The refreshed-label FNO (selected at step 4,750) is arguably stronger FNO evidence, although the protocol labels it exploratory. The report should state this.
4. **There is one physics weight.** The −34% depends on the chosen $\kappa\approx0.30$. Varying $c$ gives a dose response in the penalty coefficient, but $\lambda$ is never varied. The general claims are the sign, the ordering in $c$ and the spectral shape, not the magnitude.
5. **The statistics are heavier than the effect needs.** Paired bootstrap intervals of about ±0.007 percentage points on a 34% effect add little. Effect size against theory and agreement across seeds carry the argument better.
6. **The scope is narrow.** One constant-coefficient operator, Gaussian hidden forcing, and an exactly compatible conditional mean. Generalization (Darcy, non-diagonal operators, transfer) is deferred to Part II.
7. **Minor:** checkpoint selection minimizes energy score plus $\lambda\cdot$physics on validation, which could in principle favor contracted checkpoints. In these runs it is moot, because every arm in a model and label group selected the same step.

### Verdict

As a class project, Part I is excellent: rigorous, reproducible and honest about its null result. As research, the theory (a bias-plus-trace decomposition) is elementary. The contribution is showing that this penalty appears in probabilistic physics-informed operator training, measuring its frequency dependence, and showing that two cheap corrections remove it. Suggested additions before the final report:

1. Compute the linear population optimum for each arm and compare learned per-mode variances against it.
2. Run a small $\lambda$ sweep for the linear model (cheap, seconds per fit). Treat it as a separate exploratory analysis outside the frozen protocol.
3. Present the refreshed-label FNO alongside the fixed-label FNO, and state the early-checkpoint caveat.

An optional seed 3 is low priority. Seeds 1–2 already agree to within about 0.1 percentage points.
