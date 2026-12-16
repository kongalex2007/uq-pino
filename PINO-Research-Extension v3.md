   # When does physics supervision make a neural operator overconfident?

**Part II · Post-course research plan (v3) · Error, variance and cross-resolution calibration**

## 1. Research question

When a neural operator learns from both data and PDE residuals, how do squared prediction error and predictive variance change across frequencies and grid resolutions?

### Connection to the class study

Part I ([`PINO-Class-Project v3.md`](PINO-Class-Project%20v3.md)) studies hidden forcing with known conditional variance. For independent draws, a linear residual evaluated on a finite mean adds $\operatorname{tr}(LCL^*)/M$ to the squared mean residual in expectation. The strict contraction result needs genuine physics-weighted variance. With complete information a deterministic solution has zero conditional variance. Here we ask whether the spread that trained models actually report tracks their out-of-sample error.

Reuse the full FNO code, sampling losses, spectral tests and paired evaluation from Part I. Train fresh baselines with fully observed inputs and $K=12$. Note that Part I's `SpectralConv2d` and `LatentFNO.check_grid` currently fix $N=32$ and must be generalized to dynamic spatial dimensions `(H, W)` before multi-resolution evaluation at $64^2\text{–}256^2$. The linear Fourier control from Part I learns diagonal gains; the Gaussian readout below instead fits uncertainty in weights on frozen features. Keep their results separate. Retain v9 proposition numbers for combining both studies.

### Experimental sequence

1. **Exact and mismatched physics.** In a scalar Gaussian update, exact physics can reduce squared error faster than variance. Persistent mismatch can reverse the ordering. We test how well these examples describe trained networks.
2. **Where physics enters the loss.** Compare sample-wise ($c=1$), finite-ensemble mean ($c=1/M$), and unbiased mean ($c=0$ in expectation) penalties. Use a five-member deep ensemble and a fitted Gaussian last layer as additional deterministic-surrogate baselines. Because Deep Ensemble spread (independent member disagreement) and PNO latent spread measure different sources of uncertainty, compare their $r_B$ values side-by-side rather than as a single ranking.
3. **Preconditioning.** For periodic Fourier multipliers of order $p$, the $H^{-p}$ residual bounds the added high-frequency weight by $O(\lambda)$. Test whether this improves accuracy and calibration together on variable-coefficient Darcy flow (and on unlabeled/Regime B Poisson as a linear control).

## 2. Problem Setup & Discretization-Consistent Evaluation Protocol

### 2.1 Notation and scaling

* **Grid & Discretization.** Grid size $N \times N$, $N_{\text{pts}} = N^2$, stencil spacing $h = 1/N$, cell area $\Delta A = 1/N_{\text{pts}}$.
* **Draw count notation.** Part I reserved $D$ for energy-score draws and $M$ for physics-mean draws when those differed (e.g., $M=4$ vs. $D=16$). In Part II, where energy score and physics share the same draw count, $M$ denotes that shared draw count ($M=16$ in training, $M=64$ in evaluation).
* **Sobolev & Uncertainty Symbols.** Sobolev preconditioning index $s$, scalar standard deviation $\sigma$, empirical modal variance $\hat{v}_k$, empirical total residual variance $\hat{v}_R$.
* **Dimensional scaling.** The unsquared energy score scales linearly with amplitude while the squared physics penalty scales quadratically. Use one training-set RMS scale $\sigma_u$ per dataset, shared across grids, to rescale the solution and PDE consistently. Keep analytic variance targets in the same units.
  * For the **energy-score PNO**, report the dimensionless weight $\tilde\lambda = \lambda \sigma_u |\hat L_{\rm ref}|^2$ in original units, using the effective residual symbol at a prespecified reference frequency $\xi_{\rm ref}$ defined as the spectral-energy-weighted RMS frequency of $u^*$ (computed analytically from the exact spectrum when known as in Part I Setting 2, and empirically on the training set otherwise; for Darcy, use a stated constant-coefficient reference $\bar a |\xi_{\rm ref}|^2$).
  * For the **squared-$L^2$ Deep Ensemble**, both data and physics terms scale quadratically, so the dimensionless weight is $\tilde\lambda_{\rm DE} = \lambda |\hat L_{\rm ref}|^2$ (no $\sigma_u$ factor). Because the PNO's data-to-physics gradient ratio varies with error magnitude while the Deep Ensemble's remains constant, select $\tilde\lambda$ sweeps and validation-optimal $\tilde\lambda^*$ **independently per model family**.
  * Gaussian precision coefficients are defined separately in §3 and are not directly comparable to $\tilde\lambda$ in trained models.

### 2.2 Prediction settings

A well-posed deterministic PDE with complete input has a point-mass conditional law. Observing only part of the forcing can leave genuine conditional variance ($T(Q_*) > 0$).

#### Setting 1 · Deterministic surrogate reliability

* Evaluate whether reported spread tracks out-of-sample surrogate error at $N_{\rm eval}\in\{32,64,128,256\}$. The unrestricted energy-score optimum is a point mass. Finite data, model restrictions and optimization can all leave nonzero spread. Treat these comparisons as descriptive. Include five independently trained deterministic FNOs with squared $L^2$ data loss and the specified physics penalty; because Deep Ensemble spread (member disagreement) and PNO latent spread measure different quantities, report and compare their $r_B$ values side-by-side rather than as a single ranking. Proposition 2B does not apply to a deterministic point mass.
  * **Pre-registered Band 2 prediction (Setting 1):** Under a $K=12$ FNO Fourier cutoff, irreducible truncation error on Band 2 ($12 < \|k\|_\infty \le 15$) acts like hidden forcing under the energy score, so sample-wise physics ($c=1$) should produce monotonically stronger contraction at higher $|\xi_k|$, binned by $|\xi|$ rather than $\|k\|_\infty$ shell index (noting Part I's steady drop from $0.80$ at shell 9 to $0.56$ at shell 15 versus a $7.7\times$ growth in $|\xi|^4$, and that $\|k\|_\infty \in \{13, 14, 15\}$ spans $|\xi|/(2\pi) \in [13, \sim 21]$; attenuated under finite-mean physics and absent under unbiased-mean physics). Two caveats can modify this baseline prediction and are tracked explicitly: (i) local-path / GELU nonlinear bypasses can partially represent Band 2 modes beyond the Fourier mask, and (ii) late-epoch memorization on fixed training labels can collapse spread across all arms independently of physics.
* Compare **fixed band-limited inputs** represented on all grids with **newly revealed fine inputs**. The first tests grid dependence at fixed information; the second also changes the information available to the predictor. For band-limited Poisson, Band 3 has zero true power, so report spurious output power rather than $r_B$ on Band 3.
* **Poisson.** Sample mean-zero forcing $f$ on $\|k\|_\infty \le 15$ for the fixed band-limited test (so Band 2, $12 < \|k\|_\infty \le 15$, retains nonzero truth power under the $K=12$ FNO mask) and $\|k\|_\infty \le 31$ for the newly revealed fine-input test / Regime B. For exact periodic Poisson, $\lambda\|Lu-f\|^2=\lambda\sum_k |\xi_k|^4|u_k-u_k^*|^2$; because $(-\Delta)^{-1}$ is trivially invertible in one FFT, exact Poisson physics is mathematically equivalent to an $H^2$-seminorm reweighting control on labeled inputs and to extra $H^2$-weighted labels on unlabeled inputs (including Regime B). Include unlabeled and Regime B Poisson as analytically transparent linear controls rather than claims of practical data efficiency.
* **Periodic Darcy.** Sample a mean-zero log-permeability field $g$ with $\|k\|_\infty\le8$, Matérn-like power spectrum proportional to $(\tau^2 + |\xi_k|^2)^{-\alpha}$ with $\tau = 4\pi$ and $\alpha = 1.75$, scaled to $\sigma_g=0.5$. The pointwise $\pm 2\sigma$ range is $\exp(4\sigma_g)\approx 7.4$ (grid-wide max/min contrast is typically higher, e.g., $10\text{–}20$, and is recorded per realization along with realized gradients). Use a **fixed deterministic multi-frequency mean-zero PDE forcing $f_{31}$** rich through $\|k\|_\infty \le 31$ with initial spectrum $S_f(k) \propto |k|$ for all reference solves, labels, and PDE residuals (including $128^2$ Regime B residuals and LLLA) so that $(-\Delta)^{-1}$ damping does not starve Bands 2 and 3 of truth power—band-limiting the PDE forcing to $\|k\|_\infty \le 15$ fails the Stage 0 Band 3 energy gate (`0.045%` $L^2$, `0.87%` $H^1$)—while keeping the learned operator as the standard $a \mapsto u$ Darcy map. Because the forcing stays fixed when the permeability is translated, this map is generally not translation-equivariant, whereas an FNO without positional information is. Supply a **grid-invariant band-limited copy $f_{15}$** ($\|k\|_\infty \le 15$, identical RMS and Fourier spectrum across all grids $32^2\text{–}256^2$) as the network's second input conditioning channel alongside $a$, cleanly separated from the full $f_{31}$ PDE forcing used in residuals; this eliminates `channel_rms` jumps and unseen forcing modes during zero-shot super-resolution and Regime B physics steps. Use the same realization of $g$ to compute $a=\exp(g)$ at every resolution. For the "newly revealed fine inputs" test on Darcy, evaluate on a separate test split where $g$ extends to $\|k\|_\infty \le 31$. Exponentiation and the flux $a\nabla u$ generate unresolved modes on $32^2$. The 3/2 rule controls aliasing of the grid-level product only. Consequently, **Darcy Regime A (`darcy_core`, `darcy_unlabeled`) exhibits natural coarse-grid subgrid mismatch** ($\sim 3\%$ relative $L^2$ error on projected truth, $\sim 23\%$ in Band 2, coarse projected residual `coarse32_res ~ 0.253`)—the natural Darcy counterpart to target-shifted Poisson—contrasted with **Regime B** ($128^2$ physics, where subgrid mismatch is negligible). On Regime A Darcy, comparing raw $L^2$ vs. $H^{-2}$ therefore tests how the two preconditioners weight that Band 2 subgrid mismatch. In Stage 0, verify both the coarse-grid projected residual and the **band measurability gate**: only interpret calibration on Band $B$ if its truth power is $\ge 10^4\times$ the numerical/solver floor and $\ge 0.5\%$ of total $L^2$ energy (or $\ge 5\%$ of total $H^1$ energy).

### Physics objectives for probabilistic neural operators

At a fixed input draw $M$ independent fields and form $R_i=LU_i-f$. Use the same unbiased energy score in each arm. Compare data only, sample physics $M^{-1}\sum_i\|R_i\|^2$, finite-mean physics $\|\bar R\|^2$, and, where stable, unbiased mean physics $\|\bar R\|^2-\hat v_R/M$, where $\hat v_R=\sum_i\|R_i-\bar R\|^2/(M-1)$. Monitor negative corrected batches without clamping. With full observation the observed-mode mask adds no distinct comparison.

### 2.3 Data, architecture defaults, and training grids

* **Dataset splits.** Use $N_{\rm train} = 1000$ labeled pairs (plus $5000$ unlabeled forcings in the unlabeled-input PINO and Regime B arms, matching unlabeled counts across Regimes A and B whenever both use unlabeled physics), $N_{\rm val} = 200$, $N_{\rm cal} = 300$ (ensuring tight conformal coverage intervals), and $N_{\rm test} = 400$. Split realizations into training, validation, conformal calibration and test sets before forming grid copies. Keep all grids of a realization together.
* **Reference solves.** Use exact mean-zero spectral Poisson solves and periodic Darcy reference solves at $N_{\max}=256$ with a finer-grid ($512^2$) convergence check. Both problems require $\int f=\int u=0$. Project labels to $32^2$ with an anti-aliased low-pass filter. Use point-subsampling as an ablation.
* **Latent field $z$.** Sample $z$ on $\|k\|_\infty\le15$ using common Fourier coefficients across grids. Check sensitivity to a full-grid smooth field with $S_z(k)\propto(1+|\xi_k|^2)^{-2}$.
* **Backbone defaults.** Standard 4-layer FNO (width $64$, **smooth GELU activations**—avoiding ReLU kinks under spectral differentiation $Lu$—and no grid-dependent normalization). Use $K=12$ in Setting 1 (so Band 2 is nonempty and isolates within-grid truncation). Generalize Part I's `SpectralConv2d` and `LatentFNO` grid checks to accept arbitrary even evaluation grids $N\ge 32$. For Darcy, the network input channels are $[a, f_{15}]$ using the grid-invariant band-limited conditioning forcing $f_{15}$ ($\|k\|_\infty \le 15$, constant RMS and spectrum on $32^2\text{–}256^2$), while PDE solves and residuals always use the full $f_{31}$ forcing (§2.2). Train with AdamW + cosine annealing; log learning rate, batch size, and early-stopping/checkpointing criteria in Stage 1.
* **Regime A.** Use data and physics at $32^2$ and evaluate at $32^2$, $64^2$, $128^2$ and $256^2$. Include matched **unlabeled Regime A** presets (`poisson_unlabeled`, `darcy_unlabeled`, using $5000$ unlabeled inputs at $32^2$) alongside same-input labeled physics (`poisson_mismatch`, `darcy_core`) so unlabeled sample count is matched directly to Regime B. On Darcy, Regime A carries natural $32^2$ subgrid mismatch (`coarse32_res ~ 0.253`), whereas Regime B resolves the flux at $128^2$. Furthermore, $\sim 2.2\%$ of $64^2$ Darcy truth energy sits in Band 3 from the response to $f_{31}$'s modes 17–31, which Regime A never observes—so expect $E_{\rm Band\,3} \approx$ truth power under Regime A, with only Regime B able to reduce it. The training residual does not directly constrain modes above the training grid. Local paths and nonlinearities can produce high-frequency output and spread beyond the Fourier mask \[11\]. Measure the direction and size of any baseline miscalibration before comparing physics arms.
* **Regime B.** Use $32^2$ labeled inputs/targets on the data batch and $128^2$ unlabeled inputs/residuals on the physics batch (standard multi-resolution PINO), matching unlabeled sample counts to the unlabeled Regime A arm so sample count is never confounded. Frame the two PDEs distinctly: **Darcy** (with $g$ fixed at $\|k\|_\infty \le 8$ and fixed deterministic multi-frequency $f$) is the clean *physics-grid resolution* comparison because no new input modes are introduced; **Poisson Regime B** (with forcing through $\|k\|_\infty \le 31$, strictly inside the $64^2$ Nyquist boundary) is explicitly a *multi-resolution fine-forcing supervision* test rather than a pure resolution ablation. Record exactly which forcing or coefficient information the model and residual receive. Keep this transfer experiment separate from the resolved hidden-band control.

### 2.4 Spectral bands and Hermitian weighting

Use the implemented symmetric Fourier mask $k_x\in[-K,K]$, $k_y\in[0,K]$, with $K\le15$, to define the bands.

1. **Band 1** contains the retained Fourier mask ($\|k\|_\infty \le K$).
2. **Band 2** contains the remaining interior modes with $K < \|k\|_\infty \le 15$. It is nonempty in Setting 1 ($K=12$). Report empty bands as unavailable.
3. **Band 3** contains modes with $\|k\|_\infty > 16$ on grids that resolve them. Split this band by physics-grid availability in Regime B.

Exclude $\|k\|_\infty=16$ from comparisons across the training-grid boundary. Apply the same Nyquist convention at each additional grid boundary, including 32 (for $64^2$) and 64 (for $128^2$). Compare identical mode sets across grids and report newly resolved modes separately.

Because `torch.fft.rfft2` drops negative frequencies only on the last axis, weight interior columns ($1 \dots N/2 - 1$) by $2$ and the DC ($0$) and Nyquist ($N/2$) columns by $1$ when summing power, ensuring isotropic cosines have identical power along both axes.

### 2.5 Metrics and decision rules

Use quadrature-normalized transforms $\hat u_k=\operatorname{FFT}(u)_k/N_{\rm pts}$ of whole-function draws. Evaluate a PNO with $M=64$ independent draws per input and couple the same latent or mask across grids. Use the five actual members for deep ensembles and analytic moments where available for Gaussian readouts.

**Band diagnostics.** Let $E_B$ and $V_B$ be the summed squared prediction error and predictive variance in band $B$, averaged over held-out inputs with matching Hermitian weights. Plot both alongside truth power. For independent draws, estimate squared error of the predictive mean with $|\bar u_{M,k}-u_k^*|^2-\hat v_k/M$ before aggregation using the actual draw count. Note that for the 5-member Deep Ensemble, subtracting $\hat v_k/5$ estimates the *infinite-ensemble* mean error (and $\hat v_k$ has 4 degrees of freedom, supporting empirical quantile coverage only up to $\sim 60\%\text{–}67\%$); report both raw and MC-corrected Deep Ensemble errors. Report positive error with zero spread separately from $0/0$. Count nonpositive corrected estimates and leave undefined logarithms uncomputed.

**Decision rule for increasing overconfidence.** Define $r_B=E_B/V_B$ and $\Delta$ as physics minus the matched no-physics baseline on identical test functions and modes. For positive powers,

$$
\Delta\log r_B=\Delta\log E_B-\Delta\log V_B.
$$

Classify a shift as **net-harmful increasing overconfidence through contraction** when all four conditions hold:

$$
\boxed{\Delta\log V_B<0,\qquad \Delta\log r_B>0,\qquad r_{B,\lambda}>1,\qquad |\log r_{B,\lambda}| > |\log r_{B,0}|.}
$$

Separately flag cases where the first three conditions hold but $|\log r_{B,\lambda}| \le |\log r_{B,0}|$ (an overshoot from underconfidence $r_{B,0}<1$ across $1$ that still improves absolute agreement). Distinguish crossing 1 from worsening pre-existing overconfidence. For example, $(E_B,V_B)=(4,1)\to(1,0.5)$ reduces variance but moves $r_B$ from 4 to 2 (an improvement). Use $|\log r_B|$ to measure distance from agreement and signed $\log r_B$ to show direction. Only interpret calibration on bands passing the Stage 0 measurability gate.

**Distributional diagnostics.** Plot squared error against variance within spread bins, with counts. Evaluate interval coverage for real and imaginary parts at nominal levels supported by the draw count. Use the unsquared Hilbert energy score \[5\] in $L^2$ and $H^1$ (defining the $H^1$ norm via $\|u\|_{H^1}^2 = \|u\|_{L^2}^2 + \|\nabla u\|_{L^2}^2$), with $M(M-1)$ ordered distinct pairs in the second term (equivalently, unordered pairs $i<j$ with factor $1/(M(M-1))$) for both training and evaluation:

$$
\operatorname{ES}(Q,y)=\mathbb E_{U\sim Q}\|U-y\|-\tfrac12\mathbb E_{U,U'\ {\rm iid}\sim Q}\|U-U'\|.
$$

**Conformal transfer.** Compare frozen $32^2$ thresholds with target-grid recalibration and report both width and coverage. Use Millard et al.’s weighted $L^2$ ball \[1\] with its relative quadrature-weighted score, $s_i=\lVert\hat u_i-u_i\rVert_{w,2}/\lVert\hat u_i\rVert_{w,2}$ (predicted solution norm in the denominator). Their optional regression requires multiple calibration resolutions. Adapt Stent and Boullé \[2\] with a prespecified positive local scale based on ensemble spread with a variance floor, $\sqrt{\hat\sigma(x)^2 + \epsilon^2}$ ($\epsilon = 10^{-3}\sigma_u$), to prevent division by zero. Measure the probability of covering at least a $1-\gamma$ fraction of space against target $1-\alpha$. Fixed-grid guarantees do not automatically transfer.

**Uncertainty in the comparisons.** Bootstrap whole input families, retaining modes, paired arms, grids and completions together. Report paired intervals for the decision quantities and the weighted variance comparison. Report seed variability separately. Mark uncertain signs or threshold crossings as inconclusive.

---

## 3. Theoretical framework

### Proposition 1 · Scalar Gaussian illustration

For a single real nonzero Fourier coordinate with data-only Gaussian posterior $(m_0, v_0)$ ($v_0 > 0$), operator symbol $L_k$, residual precision $\lambda$ (corresponding to NLL term $\frac{\lambda}{2}|L_k u_k - f_k|^2$), target $t_k = f_k / L_k$, $q = \lambda v_0 |L_k|^2$, initial error $e_0 = m_0 - u_k^*$, and target mismatch $\delta_k = t_k - u_k^*$, completing the square gives

$$
v_\lambda = \frac{v_0}{1+q}, \qquad m_\lambda = \frac{m_0 + q t_k}{1+q}, \qquad \frac{|m_\lambda - u_k^*|^2}{v_\lambda} = \frac{|e_0 + q \delta_k|^2}{v_0(1+q)}
$$

* **Exact Physics ($\delta_k = 0$).** Squared error contracts as $(1+q)^{-2}$ while variance contracts as $(1+q)^{-1}$, driving the ratio *down* toward underconfidence.
* **Persistent Mismatch ($\delta_k \neq 0$).** At fixed $k$, as $\lambda \to \infty$, the ratio grows as $\lambda |L_k|^2 |\delta_k|^2 \to \infty$. Across modes, if RMS error once physics dominates ($q_k \gg 1$) decays as $|k|^{-\beta}$, $r_k \sim \lambda |k|^{2p - 2\beta}$ rather than universally $|k|^{2p}$. *(Verification note: whether $q_k = \lambda v_0(k)|L_k|^2 \gg 1$ holds across high frequencies depends on whether $v_0(k)$ decays slower than $|k|^{-2p}$; check empirically on the data-only baseline.)*
* **Scope.** For correlated Gaussian modes the covariance is $C_\lambda=(C_0^{-1}+\lambda L^*L)^{-1}$ on the modeled subspace. These calculations illustrate a Bayesian update. They do not predict the learned variance of an energy-score network.

### Proposition 3 · Fitted Gaussian last layer and Sobolev preconditioning

* **Last-layer covariance.** Here $A_{\rm d}$ denotes data precision in weight space. Freeze the **same no-physics FNO** feature maps across all three readout variants (data-only, raw-$L^2$ physics, and $H^{-2}$ physics), disable latent noise and dropout, and hold the prior and data scales $\alpha,\sigma_d>0$ fixed (selected via marginal likelihood on the data-only ridge problem under the same averaged model). Reserve $W = \Delta A_{\rm data} I$ and $W_p = \Delta A_{\rm phys} I$ strictly for per-grid spatial quadrature, and let $J_n \in \mathbb{R}^{N_{\rm pts, data} \times d}$ and $J_{p,m} \in \mathbb{R}^{N_{\rm pts, phys} \times d}$ denote the frozen feature matrices for individual training function $n$ and physics function $m=1,\dots,N_{\rm func,phys}$. Form per-function averaged precision matrices

  $$
  A_{\rm d} = \alpha I + \frac{1}{\sigma_d^2 N_{\rm train}} \sum_{n=1}^{N_{\rm train}} J_n^* W J_n, \qquad B = \frac{\lambda}{N_{\rm func,phys}} \sum_{m=1}^{N_{\rm func,phys}} J_{p,m}^* L_m^* P^* W_p P L_m J_{p,m},
  $$

  with $\lambda$ a Gaussian residual precision (dividing by $N_{\rm train}$ is a reparameterization of $\sigma_d$ and decouples $B$ from $N_{\rm func,phys}$; note that $\lambda$ here is not directly comparable to $\tilde\lambda$ in trained models). The mean changes and $(A_{\rm d}+B)^{-1}\preceq A_{\rm d}^{-1}$ guarantees non-increasing projected variance at any fixed feature map. On labeled Poisson, where the physics residual repeats information already present in the exact labels, Proposition 3 guarantees variance shrinkage mathematically; treat labeled-Poisson LLLA as a known analytical verification and reference rather than an empirical discovery. The low-rank covariance couples modes, so changes in inverse marginal variance need not equal $\lambda |L_k|^2$. *(Verification note: check whether the low-rank last-layer feature map has sufficient expressivity to fit the PDE residual without severe ridge-mean misspecification.)*
* **Sobolev weights.** Use $P=(I-\Delta)^{-s/2}$ with $s=2$ for the elliptic experiments. For periodic Fourier multipliers, $\xi_k=2\pi k/L_{\rm box}$ and $w_k=\lambda |L_k|^2(1+|\xi_k|^2)^{-s}$. Set $s=p$ for asymptotically flat weights on elliptic symbols of order $p$. On mean-zero unit-torus Poisson, $\|(-\Delta)^{-1}(Lu-f)\|_2^2=\|u-u^*\|_2^2$. The inhomogeneous squared weight relative to this identity is at least $(4\pi^2/(1+4\pi^2))^2\approx0.9512$ for every nonzero mode.
* **Darcy.** For a fixed smooth coefficient $a$, $\|(I-\Delta)^{-1}L_a u\|_2\le C(a)\|u\|_2$, with a constant controlled by the coefficient and its derivatives. Frequency coupling remains. Test the effect of filtering empirically.

---

## 4. Staged Experimental Design & Single-GPU Budget

### 4.1 Mandatory Implementation Guardrails

1. **Backbone and stochasticity.** Use a standard FNO with smooth GELU activations and without grid-dependent normalization (Gao et al., 2025 and Kim et al., 2026). The primary backbone is a **latent-noise PNO** ($M = 16$ training draws, $M = 64$ evaluation draws, unbiased $M(M-1)$ energy score). The epistemic baseline in Setting 1 is a **5-member Deep Ensemble** of deterministic FNOs. A second Setting 1 ablation uses resolution-coupled structured channel dropout (`Dropout2d`).
2. **Quadrature & De-Aliasing.** Apply cell-area weights $\Delta A = 1/N_{\text{pts}}$ inside norms/GGNs exactly once. Use 3/2-rule zero-padding to de-alias the grid-level spectral Darcy flux product $a\nabla u$.
3. **Scale matching and MC-debiased validation selection.** Match raw $L^2$ and $H^{-2}$ strengths at the energy-weighted RMS frequency $\xi_{\text{ref}}$ via $\lambda_H = \lambda_{\rm raw}(1 + \|\xi_{\text{ref}}\|^2)^2$. For PNO checkpoint (`best.pt`) and $\tilde{\lambda}^*$ selection, evaluate with $M_{\rm val} = 64$ draws and use the **MC-debiased validation relative $L^2$ mean error** $\sqrt{\max(\|\bar u - u^*\|_{L^2}^2 - \hat v / M_{\rm val}, 0)} / \|u^*\|_{L^2}$ (logging the raw relative $L^2$ error and nonpositive-debiased fraction alongside it) so selection does not bias toward low-spread models. Select $\tilde{\lambda}^*$ independently per model family and preconditioner on seed 0 validation, and plot full 4-point log-spaced $\tilde{\lambda}$ sweeps on Pareto frontiers so neither preconditioner misses its Pareto knee.
4. **Poisson mismatch test.** Because a 5-point FD stencil shifts *both* the target ($L_k/D_h - 1 = +62.6\%$ at $k=(12,0)$ on $32^2$) and the weight ($(D_h/L_k)^2 = 0.378$), run a **three-way Poisson residual comparison** on identical data. With $D_h(k)=4h^{-2}\sum_j\sin^2(\pi k_jh)$, compare (1) exact spectral residual ($\delta_k = 0$), (2) pure target mismatch (spectral squared weight $|L_k|^2$, shifted target $t_k = f_k / D_h(k)$), and (3) natural 5-point FD residual ($D_h u - f$).

### 4.2 Execution plan and estimated budget

* **Stage 0 · Verification.** Check Proposition 1, Fourier power, the Poisson seminorm identity and fixed-feature matrix bound. Verify Darcy convergence, coarse projected residual and the band measurability conditions in §2.2. Reuse the class tests for stochastic draws and residual estimators.
* **Stage 1 · Timed pilot.** Check spread survival on fully observed Poisson and stability of the unbiased mean estimator. Measure wall time and peak memory for a representative $128^2$ Regime B Darcy step with 16 draws and $192^2$ de-aliased flux. Revise the provisional v9 budget using the measured costs.
* **Stage 2 · Core experiments (budget set from Stage 1 measured timings, including Regime A steps and 64-draw validation passes; prune run matrix or chunk over $M$ if Stage 1 timings exceed single-GPU VRAM or budget).** Retain no-physics baselines for each architecture and seed.
  * *Poisson ($32^2 \to 256^2$).* 1-seed sweep on seed 0 (4 $\tilde{\lambda}$ values, matching §4.3) + 3-seed runs at validation-selected $\tilde{\lambda}^*$ across (a) same-input reweighting control (exact vs. target-shifted vs. FD), (b) unlabeled-input PINO ($5\times$ unlabeled forcings, raw $L^2$ vs. $H^{-2}$), (c) Regime B ($N_{\rm grid,phys} = 128$, matched unlabeled count, fine forcing through $\|k\|_\infty \le 31$, raw $L^2$ vs. $H^{-2}$), and (d) 5-member Deep Ensemble.
  * *Periodic Darcy ($32^2 \to 256^2$, smooth $a = \exp(g)$ with fixed multi-frequency PDE forcing $f_{31}$ and grid-invariant conditioning channel $f_{15}$).* 1-seed sweep on seed 0 (4 $\tilde{\lambda}$ values, raw $L^2$ vs. $H^{-2}$) + 3-seed replication (seeds 1–3) at validation-selected $\tilde{\lambda}^*$ across (a) same-input Regime A (`darcy_core`, natural coarse-grid subgrid mismatch), (b) matched unlabeled Regime A (`darcy_unlabeled`, 5,000 unlabeled $32^2$ permeabilities), (c) Regime B (`darcy_regime_b`, $N_{\rm grid,phys} = 128$, matched 5,000 unlabeled count), and (d) 5-member Deep Ensemble, covering Sample-Physics, Finite-Mean Physics, and Unbiased-Mean Physics (if stable in Stage 1).
  * **Post-hoc comparisons.** Fit the three Gaussian readouts (data-only, raw-$L^2$, and $H^{-2}$) on identical frozen no-physics features. Apply the Millard and adapted Stent–Boullé conformal baselines to matched checkpoints. Neither requires retraining the backbone.
* **Stage 3 — Optional Extension (Time Permitting).** 1D/2D Viscous Burgers' equation (specifying viscosity, initial spectrum, time-stepping, and dealiasing) to test nonlinear high-frequency cascades.

### 4.3 Frozen Protocol for Part II

- **Development vs. replication seeds.** **Seed 0 is development only.** Run all 1-seed $\tilde{\lambda}$ sweeps ($\tilde{\lambda} \in \{10^{-3}, 10^{-2}, 10^{-1}, 1.0\}$) and ablation checks on seed 0 using the validation split (`--split val`) exclusively; leave the seed-0 test split untouched.
- **Edge-of-grid rule for $\tilde{\lambda}^*$.** If validation-selected $\tilde{\lambda}^*$ for a `(model_family, arm, preconditioner, residual_mode)` group lands on a grid boundary (`1e-3` or `1.0`) on seed 0, extend that group by **one decade** (`1e-4` below `1e-3`, or `10.0` above `1.0`) on seed-0 validation only and check whether MC-debiased validation relative $L^2$ mean error improves by more than $0.5\%$ relative (otherwise keep the boundary value and record the boundary hit in the sweep summary; do not run unbounded searches).
- **Matched-weight mismatch comparison & checkpoint pairing (`poisson_mismatch`).** Because per-group validation selection drives persistently mismatched residuals (`target_shifted`, `fd5`) to the smallest grid weight (nearly data-only), `poisson_mismatch` multi-seed replication (seeds 1–3) pre-registers **two** comparisons for each mismatched group: (i) its own validation-selected $\tilde{\lambda}^*$ (showing validation-tuned behavior under mismatch) and (ii) the **matched `exact` weight** $\tilde{\lambda}^*_{\rm exact}$ of the same `(model_family, arm, preconditioner)` group (directly testing Proposition 1's mismatch reversal at equal physics strength; deduplicated if equal). Because high-weight mismatched runs can early-stop at epochs 2–6, evaluate `poisson_mismatch` at both `--checkpoint best` (primary) and `--checkpoint last` (converged-mismatch diagnostic) to separate early-stopping spread from converged physics-induced spread.
- **Frozen multi-seed replication.** Once $\tilde{\lambda}^*$ is frozen from seed-0 validation, replicate all primary arms on **seeds 1, 2, and 3** via `--multi-seed-from <seed0_sweep_dir>` without retuning hyperparameters or $\tilde{\lambda}^*$.
- **Single held-out test pass.** Run `scripts/evaluate_part2.py --split test` **once** per frozen replication seed (seeds 1–3) after validation evaluation is complete, and aggregate across seeds 1–3 with `--compare` (never mixing `val` and `test` splits and excluding seed 0 from replication summaries).

---

## 5. Planned Diagnostic Figures

1. **Poisson mechanism and discretization mismatch.** Plot fixed-feature Gaussian and empirical PNO variance changes alongside the scalar added-precision reference. Report MSE, variance and $r_k$ under exact, target-shifted and finite-difference residuals.
2. **Accuracy and calibration on Poisson and Darcy.** $|\log r|$ (annotated with signed direction) and $L^2$/$H^1$ Energy Score vs. relative $L^2$/$H^1$ mean error across the scale-matched $\tilde{\lambda}$ sweeps for Sample-Physics, Mean-Physics, Deep Ensemble, and Fitted Linear-Gaussian LLLA (raw $L^2$ vs. $H^{-2}$ on unlabeled/Regime B Poisson and Darcy, showing both accuracy gains and losses).
3. **Cross-resolution transfer.** Compare Regimes A and B on $32^2$, $64^2$, $128^2$ and $256^2$. Show the no-physics baseline first, then changes in variance, error and $r_B$ on nonempty bands passing the measurability gate. Separate fixed inputs from newly revealed frequencies. On Darcy, note that $\sim 2.2\%$ of $64^2$ truth energy sits in Band 3 from the response to $f_{31}$'s modes 17–31, which Regime A never observes—so expect $E_{\rm Band\,3} \approx$ truth power under Regime A, with only Regime B able to reduce it. Include binned reliability, conformal widths and coverage.
4. **Implementation controls.** Compare pointwise and structured dropout, anti-aliased projection and point subsampling, and full-grid and band-limited latent fields. Include the Part I comparison of 4 and 16 draws with the unbiased correction as a separate hidden-forcing panel.

## 6. Sources and literature positioning

### Conformal Resolution Transfer & Physics-Informed Conformal Baselines

1. **Millard, D., Lindemann, L., & Baheri, A. (2025 / ICLR 2026 AI & PDE Workshop).** *Split Conformal Prediction in the Function Space with Neural Operators* (workshop title *Split Conformal Prediction in the Function Space via Neural Operator Learning*). [arXiv:2509.04623](https://arxiv.org/abs/2509.04623)
   * Weighted-$L^2$ conformal ball and heuristic log-linear resolution transfer regression. Used as a post-hoc baseline.
2. **Stent, T., & Boullé, N. (2026).** *Conformal Uncertainty Quantification Guarantees for Neural Operators.* [arXiv:2608.28515](https://arxiv.org/abs/2608.28515)
   * Fixed-grid $(1-\gamma)$ spatial-fraction coverage guarantees at probability $1-\alpha$ and empirical resolution transfer tests. Used as an adapted post-hoc baseline (using ensemble spread with a positive floor as the local error scale).
3. **Gopakumar, V., et al. (2025).** *Calibrated Physics-Informed Uncertainty Quantification.* [ICML 2025, PMLR v267](https://proceedings.mlr.press/v267/gopakumar25a.html)
   * Post-hoc physics-residual conformal scoring (distinguished from our focus on training-time physics supervision of predictive distributions).
4. **Ma, Z., et al. (2024).** *Calibrated Uncertainty Quantification for Operator Learning via Conformal Prediction (UQNO).* [arXiv:2402.01960](https://arxiv.org/abs/2402.01960)
   * Quantile-based conformal operator learning ("UQNO"), cited to distinguish its coverage target from functional/spectral UQ targets.

### Probabilistic Neural Operators & Function-Space UQ

5. **Bülte, C., Scholl, P., & Kutyniok, G. (2025).** *Probabilistic neural operators for functional uncertainty quantification.* [arXiv:2502.12902](https://arxiv.org/abs/2502.12902)
   * Hilbert-space Energy Score and sample estimator. Forms our primary Latent-Noise PNO backbone.
6. **Magnani, E., et al. (2024).** *Linearization Turns Neural Operators into Function-Valued Gaussian Processes (LUNO).* [arXiv:2406.05072](https://arxiv.org/abs/2406.05072)
   * Linearized weight/last-layer Gaussian process uncertainty for neural operators. Motivates our Fitted Linear-Gaussian Last Layer arm.

### Physics-Informed Neural Operators, Preconditioning & Discretization Mismatch

7. **Li, Z., et al. (2021/2024).** *Physics-Informed Neural Operator for Learning Partial Differential Equations (PINO).* [arXiv:2111.03794](https://arxiv.org/abs/2111.03794)
   * Foundational multi-resolution PINO framework (Regime B).
8. **Wen, S., Mishra, S., & Zeinhofer, M. (2026).** *Preconditioned Physics-Informed Neural Operator Training.* [arXiv:2609.36216](https://arxiv.org/abs/2609.36216)
   * Motivates mesh-dependent ill-conditioning of elliptic physics-informed losses (addressed via multigrid preconditioning). Our Fourier Sobolev filter $(I - \Delta)^{-s/2}$ is presented as our proposed experimental intervention motivated by this conditioning analysis.
9. **Gao, W., et al. (ICLR 2025).** *Discretization-invariance? On the Discretization Mismatch Errors in Neural Operators.* [ICLR 2025 Proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/file/313829757739365201b5adb3a1cbd9bd-Paper-Conference.pdf)
   * Documents discretization mismatch and aliasing accumulation across layers during zero-shot super-resolution.
10. **Kim, B. J., Kawano, M., Iwasawa, Y., & Matsuo, Y. (2026).** *QuadNorm: Resolution-Robust Normalization for Neural Operators.* [arXiv:2605.07375](https://arxiv.org/abs/2605.07375)
    * Studies grid-dependent normalization drift, motivating our clean normalization-free FNO baseline.
11. **Li, Z., et al. (ICLR 2021).** [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/pdf/2010.08895). The architecture discussion explains how nonlinear layers and the decoder can recover high-frequency content beyond the truncated Fourier representation.

---

## 7. Open empirical questions

1. **Deterministic reliability.** In each matched Setting 1 comparison, does predictive variance fall, does squared error fall more slowly or increase, and does the resulting ratio exceed 1 with worsening $|\log r_B|$? Report all quantities and uncertainty intervals, including null and contrary findings.
2. **Transfer above the training grid.** Is Band 3 initially overconfident, underconfident or consistent with second-moment agreement where truth power passes the measurability gate? How does coarse-grid physics change this baseline, and how does the effect differ between modes covered by fine-grid physics and those beyond it?
3. **Preconditioning beyond Poisson.** Does $H^{-2}$ improve calibration at comparable mean error on variable-coefficient Darcy flow? Does the answer change with resolution, coefficient contrast or the location of the physics penalty?
