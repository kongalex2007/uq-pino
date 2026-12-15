# Does physics-informed training suppress predictive uncertainty?

**Part I · Class research plan (v3) · Hidden forcing in periodic Poisson**

## 1. Research question

If the correct conditional mean solves a PDE, is it safe to enforce that PDE on the average of a finite number of predictions? Derive the variance penalty, test whether trained operators exhibit it, and compare two ways to remove the direct penalty on hidden fluctuations.

**Both models are part of the class project.** Train a linear Fourier operator first to establish a controlled comparison with a representable truth. Then train a full latent Fourier neural operator (FNO) to see what survives shared nonlinear parameterization. If the FNO fails to recover the data-only distribution, the linear experiment remains the primary test of the mechanism. Include the FNO implementation and its measured limitations in the report either way.

Use one PDE, one grid and one nonzero physics weight. The companion plan, [`PINO-Research-Extension v3.md`](PINO-Research-Extension%20v3.md), covers deterministic prediction, preconditioning and transfer. Proposition and reference numbers follow the original v9 plan. Current seed-0 development evidence and open tasks live in [`PROJECT-STATUS.md`](PROJECT-STATUS.md).

## 2. Controlled experiment

### Setting 2 · Data and exact solution

Use a periodic unit square with $N=32$, $\xi_k=2\pi k$ and zero spatial mean. Solve $-\Delta u=f_{\rm obs}+f_{\rm hidden}$ by dividing each nonzero forcing coefficient by $|\xi_k|^2$. Set the DC coefficient to zero. Only the label generator sees the hidden forcing.

* **Observations and labels.** Reveal $f_{\rm obs}$ on $\mathcal O=\{k:\|k\|_\infty\le8\}$. Hide independent zero-mean circular complex Gaussian coefficients on $\mathcal H=\{k:9\le\|k\|_\infty\le15\}$, with exact conjugate symmetry for real fields—explicitly enforcing $f_{(-k_x, 0)} = \overline{f_{(k_x, 0)}}$ on the $k_y=0$ axis in `rfft2` layout so `irfft2` does not silently halve variance on $k_y=0$. Specify positive $S_k=\mathbb E|f_k|^2$ before training, with variance $S_k/2$ per real component, scaled so that the hidden solution variance $\sum_{k\in\mathcal H} V_k^* = \sum_{k\in\mathcal H} S_k/|\xi_k|^4$ accounts for **$15\%\text{–}25\%$ of total $L^2$ solution energy** (preventing hidden-mode $L^2$ energy-score gradients from being drowned out by $u_{\rm obs}$). Set all other forcing modes to zero. Retain the **solution labels** through mode 15 on $32^2$. Hidden modes beyond this grid could not be learned from these projected Poisson labels alone.

* **Conditional law.** Write $L=-\Delta$ and $Lm_*=f_{\rm obs}$ with zero spatial mean, extending $f_{\rm obs}$ by zero outside $\mathcal O$. On $\mathcal H$ the true conditional mean is zero and $V_k^*=S_k/|\xi_k|^4$. Observed solution modes are deterministic. Each true sample solves the PDE with its own hidden forcing. Imposing the same zero-filled right-hand side on every sample (or on the finite-ensemble mean $\bar u_M$) therefore penalizes real conditional variation.

**Proposed reproducible default.** Use constant forcing power within each band. Choose the hidden amplitude so the expected solution energy is 20% hidden. For unit observed forcing power, set $S_{\mathcal H}=0.25\sum_{k\in\mathcal O\setminus\{0\}}|\xi_k|^{-4}/\sum_{k\in\mathcal H}|\xi_k|^{-4}$. Sample the nonzero observed modes as independent Gaussian pairs subject to conjugate symmetry. Verify this balance empirically.

Use 1,000 training pairs, 200 validation inputs and 400 test inputs. Generate repeated independent hidden completions ($N_{\rm completions}=8$) for validation and test, keeping each observed input and all its completions in one split. Use a single training-set solution RMS $\sigma_u$ to divide both solution and forcing, and divide variance targets by $\sigma_u^2$. Use $\hat u=\operatorname{FFT}(u)/N^2$ and cell area $1/N^2$ once in squared spatial norms.

Because `torch.fft.rfft2` drops negative frequencies only on the last axis, weight interior columns ($1 \dots N/2 - 1$) by $2$ and the DC ($0$) and Nyquist ($N/2$) columns by $1$ when summing power, ensuring isotropic cosines have identical power along both axes.

### Model A · Learned linear Fourier operator

For each independent Fourier coordinate learn real gains $a_k,b_k$ and tie conjugate partners. Use independent standard circular Gaussian $Z_k$ with $\mathbb E|Z_k|^2=1$ and impose conjugate symmetry.

$$
\widehat U_k=
\begin{cases}
a_k\widehat f_{{\rm obs},k} & k\in\mathcal O\setminus\{0\},\\
b_k Z_k & k\in\mathcal H,\\
0 & \text{otherwise}.
\end{cases}
$$

Fit the gains by gradient descent on the same sampled loss as the FNO. Initialize hidden gains away from zero. Reserve the analytic gains $a_k^*=|\xi_k|^{-2}$ and $b_k^*=\sqrt{S_k}/|\xi_k|^2$ for verification, using the spectrum in the chosen units. Compare the exact learned variance $b_k^2$ with its Monte Carlo estimate. The complement has zero variance by construction. Observed-mode physics acts only on the observed gains, though the field energy score still couples modes.

### Model B · Full latent FNO

* **Latent predictor.** Concatenate an independent Fourier Gaussian random field $z$ (flat spectrum on $0<\|k\|_\infty\le K$ with spatial RMS `latent_rms` $=1.0$) with $f_{\rm obs}$ and use $K=15$ on the $32^2$ grid so every hidden mode is retained. The latent field supplies direct stochastic excitation. Draw it independently of the hidden forcing used to generate each label.

Divide the `f_obs` input channel by the fixed training-set forcing RMS (`f_channel_rms`) before the lift so both input channels enter at unit scale; this is a single dataset constant (not grid-dependent normalization), and the physics loss and energy score still receive $\sigma_u$-scaled $f_{\rm obs}$ and $u$. Lift the two input channels pointwise to width 64. Use four blocks with learned spectral convolution over the symmetric retained mask, a parallel pointwise linear map and GELU activations. Project to width 128 with GELU, then to a scalar solution field and remove its spatial mean. Avoid grid-dependent normalization. Leave the remaining output frequencies visible for the spurious-variance check. Train with AdamW and cosine annealing. Record the learning rate, batch size, epochs, checkpoint rule, peak memory and runtime.

#### Training labels for future runs

**Fixed labels are the primary policy.** For both models, reuse the same 1,000 observed input and solution pairs every epoch. Each input has one stored hidden completion. Draw fresh predictor latents independently of that completion. Retain all six physics arms with matched initializations, training data, optimizer budgets and checkpoint rules within each model.

**Refreshed labels are a separate exploratory comparison.** Use the same pairs for epoch one. Starting in epoch two, draw one independent hidden completion per training input per epoch. Keep the observed forcing, conditional mean, training RMS and validation families fixed. Pair the redraws by input and epoch across arms and models. At $E$ epochs the refreshed policy has seen $E$ completions per input and the fixed policy has seen one, despite equal optimization budgets. Report the two policies separately.

To keep refreshed innovations independent across replications, generate the CPU hidden-forcing seed from `numpy.random.SeedSequence([100000, seed, epoch]).generate_state(1)[0]` for each zero-based epoch index from 1 onward. Use the same key across architectures and arms and record the keys in `arguments.json`. Seed 0 retains its development sequence `100000 + epoch`.

Record the policy, learning rate, validation schedule and checkpoint rule before training. Report the validation-selected checkpoint and the final checkpoint to show any late collapse. Attempts 004–006 remain development evidence. Passing a recovery gate under a revised training procedure does not retroactively qualify an exploratory seed-0 FNO comparison.

**Several stored completions per training input are deferred.** Run them later as a separate ablation, not as part of this protocol.

#### Frozen protocol for replication

Seed 0 (attempts 001–006) is development only. These settings were chosen on seed-0 validation data and are now frozen. **Do not tune further before or during the replication seeds.** If a replication FNO baseline misses a recovery gate under these frozen settings, do not adjust latent scaling or epoch budget—report the failed criteria and keep that seed's FNO physics comparison exploratory (see §4).

| Setting | Linear operator | Latent FNO |
| --- | --- | --- |
| Split sizes | 1,000 train / 200 val / 400 test ($N_{\rm completions}=8$ for val and test) | Same |
| Label policies | Fixed (primary), refreshed (separate exploratory comparison) | Fixed (primary), refreshed (separate exploratory comparison) |
| Optimizer | AdamW, lr $10^{-2}$, batch 32, 80 epochs, cosine annealing, weight decay $10^{-4}$ | AdamW, lr $2\times10^{-4}$, batch 8, 40 epochs, cosine annealing, weight decay $10^{-4}$ |
| Physics weight | $\lambda_{\rm orig}=5.076\times10^{-7}$ from attempt_004, held fixed in original units. Each seed uses $\lambda_{\rm scaled}=\lambda_{\rm orig}\sigma_u$ from its own training split. No new pilot | Same |
| Validation | End of each epoch (completion 0, isolated validation seed) | End of each epoch, plus every 25 steps during epoch one (completion 0, isolated validation seed) |
| Checkpoints reported | Selected (lowest validation objective) and final | Selected, steps 250 and 375, and final |

The step-250 and step-375 checkpoints give every FNO arm a common-step comparison. They match the steps selected by the fixed-label FNO arms in attempt_006. `scripts/train_recovery.py` implements these defaults and saves per-checkpoint `eval_fields.pt` (`mean_v`, `mean_sq`, `t_h_per`, `t_hc_per`), $\xi_{\rm ref}$, and $\tilde\lambda$.

Holding $\lambda_{\rm orig}$ fixed gives every seed the same objective in original units, because the scaled objective is proportional to $\operatorname{ES}+\lambda_{\rm orig}\lVert Lu-f\rVert^2$. The full-sample $\kappa$ then varies slightly with $\sigma_u$: seed 1 has $\kappa=0.297$ and seed 2 has $\kappa=0.299$. Each replication seed draws new splits and a new initialization and leaves its test split untouched. Its run records `protocol: frozen_replication` and `scientific_run: true` only when every frozen setting above (including split sizes) is unchanged and all six arms run.

### Matched training objectives

Use the same **combined energy score** in both architectures and all six configurations. The full-field score can recover total solution variance while assigning too little variance to high frequencies. The additional scores directly measure each hidden conjugate pair, where the Poisson residual weights variance by $|\xi_k|^4$.

Let $\mathcal H^+$ contain the 336 hidden representatives with $k_y>0$ or with $k_y=0$ and $k_x>0$. Define $P_k u=\sqrt{2}(\operatorname{Re}\hat u_k,\operatorname{Im}\hat u_k)$. Then $\|P_k u\|_2^2=2|\hat u_k|^2$ includes both conjugates. On the zero column select only the positive representative. Apply no further Hermitian weights to these pair distances.

For any Euclidean or grid $L^2$ norm, use the unsquared energy score
$$
\operatorname{ES}(Q,y)=\mathbb E\|U-y\|-\tfrac12\mathbb E\|U-U'\|,
\qquad U,U'\overset{\rm iid}{\sim}Q.
$$

Write $Q_k$ for the law of $P_k U$. Minimize the following score plus $\lambda$ times the selected physics loss.
$$
\boxed{S(Q,y)=\operatorname{ES}_{L^2}(Q,y)
+\sum_{k\in\mathcal H^+}\operatorname{ES}_{2}(Q_k,P_k y).}
$$

Use coefficient one for the field and for each pair. **Sum all 336 pair scores without averaging.** The field term covers the entire $32^2$ output, including observed and Nyquist modes. Each marginal score is proper, and the field score is strictly proper [5]. Thus the expected combined score uniquely identifies the joint law when attainable. Marginals alone would leave cross-mode dependence unidentified.

**Estimator.** Set $d(u,v)=\|u-v\|_{L^2}+\sum_{k\in\mathcal H^+}\|P_k(u-v)\|_2$. For $D$ independent predictions at a fixed input, reuse the same draws for every term in training and evaluation.
$$
\widehat S_D=\frac1D\sum_{i=1}^D d(U_i,y)
-\frac{1}{D(D-1)}\sum_{i<j}d(U_i,U_j).
$$
The unordered-pair sum already incorporates the factor $1/2$. A denominator of $D^2$ would underweight predictive spread. Log the field term and summed pair term separately. Use $D=16$ in training and $D=64$ for evaluation. Reserve $M$ for the number of draws in the physics mean.

For the physics term define $R_i=LU_i-f_{\rm obs}$ for independent draws at a fixed input. No arm receives the hidden forcing as input. Use common data, paired initializations, equal optimization budgets and the same strength on retained modes. Keep the quadrature normalization fixed when masking.

| Arm | Physics term before multiplying by $\lambda$ | Population interpretation |
| --- | --- | --- |
| No physics | $0$ | Establish whether the predictor recovers the hidden law. |
| Full sample physics | $M^{-1}\sum_i\lVert R_i\rVert^2$ | Penalizes the full residual variance ($c=1$). |
| Finite-mean physics | $\lVert\bar R\rVert^2$ | Retains $1/M$ of the full variance penalty in expectation ($c=1/M$). |
| Unbiased mean physics | $\lVert\bar R\rVert^2-\hat v_R/M$ | Targets squared mean residual in expectation ($c=0$). |
| Observed-mode sample physics | $M^{-1}\sum_i\lVert\Pi_{\mathcal O}R_i\rVert^2$ | Enforces each observed equation and leaves hidden fluctuations unpenalized directly. |

Compare **full versus observed-mode sample physics** to isolate which equations are enforced. Compare **finite-mean versus unbiased mean physics** to isolate the variance penalty from averaging a finite ensemble.

**Linear negative control.** Masked physics acts only on $a_k$. At the true observed gains it vanishes for every draw, so the masked and data-only population optima coincide in distribution. Learning $a_k$ can still change the trajectory of $b_k$ through the field score. In the FNO, shared weights can transmit the masked penalty to hidden predictions. Measure this indirect effect separately.

**Six configurations per model.** Use 16 independent predictions in the energy score for every run. For finite-mean physics only, average either the first 4 or all 16 residuals. Use all 16 for the sample, masked and unbiased arms. Use the unbiased sample variance with denominator 15 in the correction. Keep negative corrected losses and log their frequency and gradient stability.

### Physics weight pilot

In RMS-scaled units write $T_*=\sum_{k\in\mathcal H}S_k/\sigma_u^2$ using the original forcing powers and both conjugates. Start with $\lambda_{\rm scaled}=0.3/T_*$. The effective variance penalty at the true law is $\kappa=\lambda_{\rm scaled}cT_*$ for full residuals.

| Physics arm | $c$ | Initial $\kappa$ |
| --- | ---: | ---: |
| Full sample | 1 | 0.30000 |
| Mean of 4 | 1/4 | 0.07500 |
| Mean of 16 | 1/16 | 0.01875 |
| Unbiased mean | 0 | 0 |

The masked residual has zero variance at truth. Use the same positive weight there. Keep the no-physics coefficient at zero. Never rescale $\lambda$ by $M$.

Use validation data on the development seed to check stability, mean fit and whether the sample-arm change is measurable above Monte Carlo noise. Record any adjustment and freeze one positive weight across both architectures and all physics arms before replication and testing. Report $\lambda_{\rm orig}=\lambda_{\rm scaled}/\sigma_u$ and $\tilde\lambda=\lambda_{\rm orig}\sigma_u|\xi_{\rm ref}|^4$, where $\xi_{\rm ref}$ is the exact solution-energy-weighted RMS frequency of Setting 2 ($\xi_{\rm ref}\approx 35.928$).

## 3. Theory and predictions

### Proposition 2A · The variance penalty in stochastic physics losses

For any linear operator $L$ and stochastic predictor $u$ with mean $m$ and covariance $C$ (finite residual second moments), and an empirical mean $\bar{u}_M$ of $M$ independent draws at a fixed input, the two expected losses are

$$
\mathbb{E}\|L u - f\|^2 = \|L m - f\|^2 + \operatorname{tr}(L C L^*), \qquad \mathbb{E}\|L \bar{u}_M - f\|^2 = \|L m - f\|^2 + \frac{1}{M}\operatorname{tr}(L C L^*)
$$

* The general trace $\operatorname{tr}(L C L^*)$ holds even when $L$ couples frequencies (e.g., variable-coefficient Darcy).
* With $R_i=Lu_i-f$, an unbiased $O(M)$ estimator of $\|Lm - f\|^2$ is $\frac{1}{M(M-1)}\sum_{i\neq j}\operatorname{Re}\langle R_i, R_j\rangle = \|\bar{R}\|^2 - \hat{v}_R / M$, where $\hat{v}_R$ is the unbiased total residual variance. *(Optimization note: near zero mean residual, this U-statistic is right-skewed and can frequently take negative batch values depending on residual dimension and distribution; because Adam normalizes gradients by running RMS, monitor $T_{\mathcal H}(Q)/T(Q_*)$ for values $>1$, negative batch rates, and optimizer/batch-size sensitivity during the pilot without clamping the estimator.)*

### Proposition 2B · Local contraction under the combined energy score

Fix an observed input on a finite grid. Let $Q_*$ be its non-atomic true conditional law with finite second moments and mean $m_*$. Assume each scored pair marginal is non-atomic or deterministic. The hidden Gaussian pairs satisfy this condition. Let $X,Y,X'$ be independent draws from $Q_*$. For a candidate forecast law $Q$ with mean $m_Q$ and covariance $C_Q$, write

$$
F(Q)=\mathbb E_{Y\sim Q_*}S(Q,Y),\qquad
T(Q)=\mathbb E_{U\sim Q}\|A(U-m_Q)\|^2=\operatorname{tr}(AC_QA^*).
$$

Here $A$ and $b$ are fixed given the observed input (e.g., $A=L, b=f_{\rm obs}$ for full residual or $A=PL, b=Pf_{\rm obs}$ for preconditioned residual in Setting 2, or more generally any linear PDE operator $A$ whose nullspace does not contain the support of $Q_* - m_*$). Proposition 2A gives a common population objective

$$
J_c(Q)=F(Q)+\lambda\big(\|Am_Q-b\|^2+cT(Q)\big).
$$

The coefficient $c$ is $1$ for sample physics, $1/M$ for physics on the mean of $M$ independent draws (finite-ensemble mean physics), and $0$ for an exact mean or the unbiased pair loss in expectation.

**Claim.** Suppose $\lambda>0$, $c>0$ and $T(Q_*)>0$. Let $Q_t$ be the law of $X_t=m_*+t(X-m_*)$. Every sufficiently small contraction from $t=1$ strictly lowers $J_c$.

**Proof.** Take $P=I$ for the field or $P=P_k$ for one hidden pair, and let $F_P$ be that term in the expected score. For a non-atomic projected law,
$$
\left.\frac{d}{dt}F_P(Q_t)\right|_{t=1}
=\mathbb E\frac{\operatorname{Re}\langle P(X-Y),P(X-m_*)\rangle}{\|P(X-Y)\|}
-\tfrac12\mathbb E\|P(X-X')\|=0.
$$
The first difference quotient is bounded by $\|P(X-m_*)\|$, which is integrable. Non-atomicity excludes ties almost surely. Swapping $X$ and $Y$ and averaging turns the first term into $\tfrac12\mathbb E\|P(X-Y)\|$, cancelling the second. A deterministic projection stays fixed along the contraction and contributes zero derivative. Summing the finitely many terms gives $\left.\frac{d}{dt}F(Q_t)\right|_{t=1}=0$ along this path. The mean stays fixed and $T(Q_t)=t^2T(Q_*)$, so
$$
\left.\frac{d}{dt}J_c(Q_t)\right|_{t=1}=2\lambda cT(Q_*)>0.
$$

It follows that $J_c(Q_t)<J_c(Q_*)$ for every $t<1$ sufficiently close to 1. This is a direction in distribution space. Whether a particular network can implement that direction is a separate question.

### Corollary 2B.1 · Strict contraction at the population optimum

**Claim.** Retain the assumptions of Proposition 2B and assume that the true conditional mean satisfies $Am_*=b$. Suppose the forecast class contains $Q_*$ and permits contractions $Q_t$ arbitrarily close to $t=1$ from below. If a global population minimizer $Q_\lambda$ of $J_c$ exists in that class, then every such minimizer satisfies

$$
\boxed{\operatorname{tr}(AC_{Q_\lambda}A^*)<\operatorname{tr}(AC_{Q_*}A^*).}
$$

**Proof.** Proposition 2B provides an admissible $Q_t$ with a smaller objective than the true law. Therefore

$$
J_c(Q_\lambda)\le J_c(Q_t)<J_c(Q_*).
$$

Propriety of the combined score gives $F(Q_\lambda)\ge F(Q_*)$. Expanding the preceding inequality and using $Am_*=b$ yields

$$
\lambda c\big[T(Q_*)-T(Q_\lambda)\big]
>
F(Q_\lambda)-F(Q_*)+\lambda\|Am_{Q_\lambda}-b\|^2
\ge0.
$$

Dividing by $\lambda c>0$ proves the claim. The same argument applies to **any** candidate with strictly smaller population objective than $Q_*$, even if an optimizer has not been found.

**What the bound measures.** For full periodic Poisson in Setting 2, $A=-\Delta$ and $b=f_{\rm obs}$. With full Fourier sums or equivalent Hermitian weights,

$$
T(Q)=\sum_k|\xi_k|^4\operatorname{Var}_Q(\hat U_k),
\qquad T(Q_*)=\sum_{k\in\mathcal H}S_k.
$$

Thus the model can be tested against a known reference without estimating the true covariance from simulations. For a preconditioner with symbol $P_k$, multiply each summand on both sides by $|P_k|^2$. The inequality concerns a weighted sum. Individual frequencies may gain variance. It gives no universal contraction rate. Corollary 2B.2 orders population minimizers, not necessarily the fitted sample and finite-mean networks.

**Why the controls matter.** At $c=0$ the true law has zero mean penalty. For observed-mode sample physics, $A=\Pi_{\mathcal O}L$ and $b=\Pi_{\mathcal O}f_{\rm obs}$, so $T(Q_*)=0$ and the true law has zero sample penalty. In either case, strict propriety makes the true law the unique minimizing distribution when it is attainable. The pair estimator can be negative on individual batches. Its guarantee concerns the expectation.

**Scope for shared networks.** The proof fixes an observed input. For a model trained across inputs, an analogous strict inequality holds for the input-averaged $T$ if the true conditional predictor and a common improving contraction are attainable, the expectations are finite, and mean compatibility holds almost surely. The averaged result does not imply contraction at every input. If the true mean violates the residual, improvement can also come from better mean fit. Neither result establishes contraction for a finite training run, a deterministic point mass or a draw paired with its own latent forcing.

### Corollary 2B.2 · Variance ordering in the penalty coefficient

**Claim.** Fix $A$, $b$, $\lambda>0$, the observed input and the forecast class. For $0\le c_1<c_2$, let $Q_1$ and $Q_2$ be any global population minimizers of $J_{c_1}$ and $J_{c_2}$ with finite objective values. Then

$$
\boxed{T(Q_2)\le T(Q_1).}
$$

**Proof.** Write $G(Q)=F(Q)+\lambda\|Am_Q-b\|^2$, so $J_c=G+\lambda cT$. Optimality gives $J_{c_1}(Q_1)\le J_{c_1}(Q_2)$ and $J_{c_2}(Q_2)\le J_{c_2}(Q_1)$. Adding the two inequalities cancels $G$ and leaves $\lambda(c_2-c_1)\big[T(Q_2)-T(Q_1)\big]\le0$.

This does not require $Q_*$ to belong to the class or $Am_*=b$. It predicts that population optima satisfy $T(Q_{c=1})\le T(Q_{c=1/M})\le T(Q_{c=0})$, with $c=0$ the unbiased-mean objective (not the no-physics baseline). The inequality is not strict in general, and a violation between finitely trained networks can reflect optimization or estimation error.

#### One-coordinate numerical check

Take independent $Y\sim N(0,1)$ and forecast $X\sim N(0,\sigma^2)$ with mean fixed at zero and unit squared-residual weight. The population loss is

$$
J_c(\sigma)=\sqrt{2/\pi}\sqrt{1+\sigma^2}-\sigma/\sqrt{\pi}+c\sigma^2.
$$

| Physics term | $c$ | Optimal variance | Error-to-spread ratio |
| --- | ---: | ---: | ---: |
| None or unbiased mean in expectation | 0 | 1.000 | 1.00 |
| Mean of 16 | 1/16 | 0.540 | 1.85 |
| Mean of 4 | 1/4 | 0.212 | 4.71 |
| Individual samples | 1 | 0.041 | 24.31 |

These numbers check the scalar objective. This example uses a single score term. Its numerical values do not predict the combined-score experiment.

## 4. Evaluation and fallback

### Baseline validation

Apply the recovery gates to the data-only arm. Physics arms may deliberately fall below the variance threshold. For each arm also report the hidden solution variance ratio
$$
R_{L^2}=\frac{\sum_{k\in\mathcal H}\mathbb E\hat v_k}{\sum_{k\in\mathcal H}V_k^*}.
$$
A value near one alongside a falling $T_{\mathcal H}/T_*$ indicates redistribution toward lower frequencies. Compute $\hat v_k$ from the complex coefficient itself, before the $\sqrt 2$ pair scaling used for scoring.

Evaluate each architecture separately with 64 independent draws per input. For hidden modes estimate squared conditional mean error by $|\bar U_k|^2-\hat v_k/64$ before averaging over inputs. For observed modes subtract the known conditional mean inside the modulus. Preserve negative corrected estimates when aggregating. Recovery gates compare against exact analytic targets ($V_k^*$, $T_*$, $m_*$). Checkpointing and standard per-run energy-score logging use completion 0 of each validation input; final multi-completion energy-score evaluation and paired bootstraps retain all $N_{\rm completions}=8$ completions together per input family.

* **Two-tier recovery gate (hidden-band isolated).** Decompose total physics-weighted variance into hidden-band and spurious complement terms: $T(Q) = T_{\mathcal H}(Q) + T_{\mathcal H^c}(Q)$. On validation inputs, require the no-physics predictor $Q_0$ to pass:

  1. **Per-mode gate:** $|\log(\mathbb E\hat v_k/V_k^*)|\le0.4$ and $\mathbb E|\hat m_k|^2\le0.1V_k^*$ for each independent representative $k\in\mathcal H^+$. Count each conjugate pair once (336 representatives), including on $k_y=0$. Retain the full Hermitian-weighted sums for aggregate quantities.
  2. **Hidden-band aggregate gate:** $|\log(T_{\mathcal H}(Q_0)/T(Q_*))|\le0.10$, paired with a **spurious-variance cap** $T_{\mathcal H^c}(Q_0) \le 0.05\,T(Q_*)$, preventing spurious variance on observed or Nyquist modes (where $|\xi_k|^4$ is large) from masking systematic underdispersion in $\mathcal H$.

**Development fallback vs. frozen replication.** During initial pilot development (seed 0), if a baseline misses a threshold, verify the generator, FFT convention and estimator against oracle draws, and allow one validation-only adjustment of latent scaling or training budget repeated consistently across arms. Under the frozen replication protocol in §2, do not tune further: if a replication FNO misses a recovery gate, report its failed criteria and treat its physics comparisons as exploratory, using the passing linear model for the main comparison. If both fail, separate the analytic results from the inconclusive training evidence.

### Primary outcomes

**Direct test of Corollary 2B.1.** In Setting 2 report total $T(Q)$, hidden-band $T_{\mathcal H}(Q)$, and spurious complement $T_{\mathcal H^c}(Q)$ for each arm, along with their ratios to $T(Q_*)$. Test both the exact Corollary 2B.1 bound $T(Q_\lambda) < T(Q_*)$ (which is conservative for $\mathcal H$ since $T_{\mathcal H}(Q_\lambda) \le T(Q_\lambda)$) and hidden-band contraction relative to the no-physics baseline, $T_{\mathcal H}(Q_\lambda) < T_{\mathcal H}(Q_0)$ (preventing spurious-variance cleanup on $\mathcal H^c$ from masquerading as hidden-band contraction). Use the same full operator to evaluate the masked arm as an external diagnostic. The true law has zero variance after the masked operator is applied, so its own ratio would be undefined. Also report $\mathbb E\hat v_k/V_k^*$ and conditional mean error for each hidden mode. A reduction in weighted variance and a rise in the error-to-spread ratio are distinct outcomes.

### Paired analysis and equivalence

**Primary comparison.** For each replication seed and architecture, use the validation-selected fixed-label checkpoints. Compare each control ($a$ = unbiased mean or observed sample) against its matched data-only baseline, using the same inputs and latent draws. The estimand is a relative change in input-averaged hidden physics-weighted variance.

$$
\Delta_{\mathcal H,a} =
\frac{\overline{T}_{\mathcal H,a}-\overline{T}_{\mathcal H,0}}
     {\overline{T}_{\mathcal H,0}} .
$$

**Prespecified practical tolerance.** Use **±2%** ($\delta=0.02$) for both controls. This allows roughly 1% change in physics-weighted RMS spread ($\sqrt{1\pm0.02}$), chosen as a practical tolerance after development and before replication. This claim covers only the hidden weighted variance relative to the baseline. Oracle recovery, spectral shape and total variance remain separate outcomes. Report ±1% and ±5% as sensitivity analyses only.

**Intervals and decisions.** For each seed, use 10,000 paired nonparametric bootstrap resamples of whole input families with replacement (NumPy default_rng, seed $81001+$ training seed). Keep all eight completions, arms, checkpoints and modes together. Recompute ratios of means on each resample. Use two-sided percentile 95% intervals, pointwise for each contrast. A control is practically equivalent when its entire interval lies strictly within $(-\delta,\delta)$, suppressed if the upper endpoint is below $-\delta$, and inflated if the lower endpoint exceeds $\delta$. Boundary contact, overlap with either boundary or an undefined ratio is inconclusive. Do not make equivalence claims when the selected baseline misses a recovery gate. Report each control and seed separately. Do not pool seed 0 with replications or infer training-seed uncertainty from input resampling. Treat validation results, refreshed labels and common-step/final results as diagnostics. Reserve confirmatory conclusions for the frozen held-out analysis. Report all failures and reversals.

Report paired differences versus data only and adjacent differences in the predicted ordering. Measure total variance against unity and hidden contraction against baseline. Mark uncertain signs or threshold crossings as inconclusive. Average energy scores over all completions within each input. For the field and hidden band, report error-to-spread as the ratio of mean squared error against the realized completions (subtract predictive variance divided by $D$ for finite-draw bias) to mean predictive variance. Separately report signed debiased conditional mean errors against the known $m_*$. Retain negative corrections. Save all per-input diagnostics and report per-seed estimates and between-seed variability separately.

At population optima for the same model class and fixed positive weight, expect

$$
T_{\rm sample}\le T_{\rm mean,4}\le T_{\rm mean,16}\le T_{\rm unbiased}.
$$

Compare the data-only and masked arms separately with the oracle. The factor $1/M$ multiplies every residual variance penalty. Learned variance ratios may vary across frequencies and need not scale as $1/M$. Report any reversals across seeds.

## 5. Run order and report

1. **Check the mathematics.** Reproduce the scalar table. Confirm exactly 336 representatives and verify $\sum_{k\in\mathcal H^+}\|P_k u\|^2=\sum_{k\in\mathcal H}|\hat u_k|^2$. Compare the distance estimator against separately computed field and pair scores. Check Parseval normalization, axis symmetry, hidden energy, zero observed residual on oracle samples and $T(Q_t)=t^2T(Q_*)$.
2. **Train both baselines and calibrate weight (seed 0 development).** Verify the linear oracle gains first, fit the linear model, then time the full FNO. Apply both validation gates, complete the weight pilot and freeze $\lambda_{\rm orig}$ before replication.
3. **Complete the replication comparisons.** Seed 0 is development only. Run independent replication seeds under the frozen protocol in §2 (`scripts/train_recovery.py --seed N --all-arms`). Each replication seed trains both models across all six physics arms under both label policies (12 primary fixed-label fits + 12 separate exploratory refreshed-label fits = **24 fits per seed**). Target at least two replication seeds (seeds 1 and 2, 48 fits total) and a third if compute permits (72 fits total). Prioritize completing both architectures over extra seeds. Evaluate the held-out test split once, last, after all checkpoint and analysis scripts are frozen.
4. **Produce three figures.** Show the scalar objective and minimizers, normalized total and hidden variance by arm with the complement separate (with paired uncertainty intervals), and per-frequency variance recovery alongside conditional mean error. Display both architectures and a reference line at unity wherever applicable.
5. **Archive the handoff.** Save the generator, splits, Fourier conventions, model code, seeds, checkpoints, timing and per-input/per-mode diagnostics (`eval_fields.pt`). Carry the implementation into Part II ([`PINO-Research-Extension v3.md`](PINO-Research-Extension%20v3.md)) and retrain on its fully observed tasks.

## 6. Selected references from v9

\[5\] **Bülte, C., Scholl, P., & Kutyniok, G. (2025).** *Probabilistic neural operators for functional uncertainty quantification.* [arXiv:2502.12902](https://arxiv.org/abs/2502.12902)

\[7\] **Li, Z., et al. (2021/2024).** *Physics-Informed Neural Operator for Learning Partial Differential Equations (PINO).* [arXiv:2111.03794](https://arxiv.org/abs/2111.03794)

\[11\] **Li, Z., et al. (ICLR 2021).** [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/pdf/2010.08895). The architecture discussion explains how nonlinear layers and the decoder can recover high-frequency content beyond the truncated Fourier representation.
