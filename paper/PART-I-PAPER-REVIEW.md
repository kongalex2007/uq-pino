# Review: Part I paper (`paper/main.tex`)

Reviewed 2026-12-17. Scope: `paper/main.tex`, `paper/sections/*.tex`, `paper/figures/*`, `paper/refs.bib` (17-page PDF). Read-only review; no paper files were changed.

## Verdict

The paper is in good shape. The math is correct, the numbers are internally consistent, and the protocol reporting (frozen replication, the seed-2 `fno/fixed` gate miss, exploratory labels) is unusually honest. The main weaknesses are framing and presentation, not correctness.

## What was checked

- **Proofs:** Prop 2A, Prop 2B and Corollaries 2B.1–2B.2 (`sections/appendix.tex`) read line by line. They are correct, including the dominated-convergence bound and the X/Y swap that makes the energy-score derivative vanish at t = 1.
- **Scalar example:** recomputed independently from J_c(σ) = √(2/π)√(1+σ²) − σ/√π + cσ². Optimal σ² = 0.540 / 0.212 / 0.041 and E/S = 1.85 / 4.71 / 24.31, an exact match to `sections/03_theory.tex:77`.
- **Table 1:** every 2-seed mean ± SD recomputed from the per-seed values in the appendix table (`tab:per_seed`). All cells match.
- **λ-sweep table:** matched-κ_eff pairs agree as claimed (0.7888 = 0.7888; 0.9332 vs 0.9333). The max deviation from theory (0.0026) equals the baseline's own offset (`none` = 0.9974).
- **Build:** no undefined references or citations. There is one 9pt overfull hbox and some hyperref "Token not allowed" warnings, both harmless.

## Main issues

### 1. The linear-model match to theory is a consistency check, not a prediction

The "exact population optimum" (§3.3) minimizes J_c over the 336 hidden gains b_k of a linear-Gaussian model with observed gains fixed at the oracle. Model A is that same class, trained on that same objective. Agreement to 0.017 pp therefore confirms the optimizer and estimators, not an independent prediction. Yet the abstract and contribution 2 lead with it as the headline evidence.

The FNO is the real test. It shows small but statistically significant extra contraction: `fno/fresh` gives −34.64% against −33.96% for theory, with bootstrap CIs around ±0.03 pp, concentrated on shells 9–11.

Suggested framing:
- Model A shows the implementation reproduces the analytic optimum.
- Model B shows the mechanism survives a nonlinear operator that isn't restricted to Gaussian laws, with about 0.7 pp of extra contraction that is not yet explained.

Also, the linear-Gaussian-class optimum is not necessarily the optimum over all forecast laws Q. Call it the "linear-Gaussian-class optimum" rather than "exact population theory". The class mismatch may be what explains the FNO gap.

### 2. The −34% is a chosen dose, not a practitioner's λ

The plan (`PINO-Class-Project v3.md:124`) sets λ by fiat so that κ = 0.30. In Setting 2 the physics term also has no upside: the conditional mean is exactly learnable from 1,000 pairs, so a validation-tuned λ would be about 0. A reviewer will ask whether the effect matters at a λ anyone would actually use. The λ-sweep shows dose–response but doesn't answer that.

At minimum, add to Limitations that:
- the size of the effect was set by the design, and
- Setting 2 has no accuracy-versus-uncertainty trade-off.

Point to Part II as the place where that trade-off is tested.

### 3. κ is not the true dimensionless control parameter

The paper reports two things that conflict:
- optimal variance ratios are scale-invariant across seeds, to 2.3e-7 (`sections/03_theory.tex:101`);
- κ_full differs per seed (0.2972, 0.2992, 0.3000), and T*_H(κ_eff)/T_* is called a "universal curve".

The objective in scaled units is proportional to ES + λ_orig‖Lu − f‖², so it depends only on λ_orig. But κ = λ_scaled T_* = λ_orig T_raw / σ_u depends on σ_u. The curve is therefore universal in κ only at fixed σ_u, which is fine for the seed-0-only sweep. The same issue affects the gradient argument in §3.3: the physics gradient 2κ_eff s_k/336 and the energy-score restoring gradient both scale as 1/σ_u, so only their ratio is invariant.

Fix: either put the curve's axis in units of λ_orig·c (or κ·σ_u), or add the one-sentence explanation the plan already has (`PINO-Class-Project v3.md:77`).

### 4. Counting error in the results (`sections/05_results.tex:12`)

The text says "Across both seeds and all 12 checkpoint groups … all 36/36". There are 12 checkpoint groups per seed:
- `linear/fixed` best, last
- `linear/fresh` best, last
- `fno/fixed` best, s250, s375, last
- `fno/fresh` best, s250, s375, last

With 3 biased arms or contrasts per group, that gives 36/36 per seed, or 72/72 across both seeds.

The list also includes the collapsed `fno/fixed/last` checkpoints (T_H/T_* ≈ 0.002). Contraction there is trivially true and carries no information about the physics penalty. Either exclude them from this claim or flag them.

### 5. Define E/S

The E/S used here is a ratio of variances (σ⁻² in the scalar check; 1/0.731 ≈ 1.368 in Table 3a). The common spread–skill convention is RMSE/spread, a ratio of standard deviations, under which 1.37 would read as about 1.17. Define it explicitly, together with the debiasing.

Also, because the predicted mean is near-exact, E/S ≈ 1/R_L² and Table 3a reports the same information twice. Consider replacing one column with the error of the mean prediction against m_*. That would directly support the claim that suppression happens "without reducing irreducible error".

## Smaller correctness and consistency issues

- **Intro framing contradicts §3.3 (`sections/01_intro.tex:8`).** The intro says the penalty "weights Fourier mode k by |ξ_k|⁴, selectively crushing high-frequency uncertainty". §3.3 shows that in normalized coordinates the physics penalty is uniform across modes, and the selectivity comes from a weaker energy-score restoring force at high k (∝ b*_k ∝ |ξ_k|⁻²). Use the §3.3 explanation in the intro and drop "crushing": the ratios only go from 0.80 to 0.56.
- **"Strictly" in §3.3 is unproven.** "Producing strictly stronger contraction at larger ‖k‖∞" is a heuristic argument backed by numerics, not a proof, because the full-field energy score couples the modes. Say "heuristically, and verified numerically".
- **Unexplained √2 (`sections/03_theory.tex:93`).** "√2 Φ(v + V*) − Φ(v)" is correct under the convention that Φ uses (1 + w_k t) while each conjugate pair contributes two real coordinates of variance w_k (so E‖X‖ = Φ(2w) = √2 Φ(w)). As written it looks like an error. Add one line stating the convention.
- **Observed gains fixed at oracle.** The 336-mode optimum fixes a_k = a*_k without justification. Give a one-line argument for why the observed gains stay at the oracle for every c (at a*_k the observed part of U − Y is zero and the mean residual is zero), or state it as an assumption.
- **Corollary 2B.2 gives only weak ordering (≤).** The heading "Strict Corollary 2B.1 contraction and Corollary 2B.2 ordering" (`sections/05_results.tex:12`) overstates it. The strict ordering is an empirical result, not the corollary.
- **Table 2 notation (`sections/04_design.tex:39,43`).** "M⁻¹ Σ_{i=1}^{16}" for `full_sample` and `observed_sample` should be 1/16 (or D⁻¹). M means the mean-arm ensemble size elsewhere.
- **Gated checkpoint quoted in headline numbers.** The ΔES improvements claimed for `fno/fixed/best`, and the "39–50%" and "34–48%" ranges in the abstract and discussion, include seed 2's `fno/fixed/best`, which the paper gates as inconclusive. Either exclude it or footnote it.
- **Undefined term (`sections/06_dynamics_lambda.tex:7`).** "Training-label projections reach 0.984–0.993 while validation projections remain near zero" uses a term that is never defined.
- **"Within 0.09 pp" in the abstract** covers both linear policies (0.017 and 0.088). Name the models it applies to, or quote the primary 0.017.

## Related work is thin

`sections/02_related.tex` has three short paragraphs and ten references in total. Several directly relevant lines of work are missing. These are cited from memory, so verify each before adding it:

- Zhu, Zabaras, Koutsourelakis & Perdikaris (2019, JCP), on physics-constrained deep learning for surrogate modeling and UQ without labeled data. It is a probabilistic surrogate trained with physics losses.
- Yang & Perdikaris (2019, JCP), on adversarial uncertainty quantification in physics-informed neural networks.
- Bastek, Sun & Kochmann, "Physics-Informed Diffusion Models" (ICLR 2025). It puts residual losses on generative samples, which is the same mechanism this paper analyzes.
- Classical U-statistics (Hoeffding) for the unbiased mean-residual estimator.
- Strict propriety of the energy score on Hilbert spaces (e.g., Székely & Rizzo; Lyons 2013, on distance covariance in metric spaces) rather than only Bülte et al.

Without the generative and diffusion work, the paper reads as if no one has put physics residuals on stochastic samples before.

## Presentation

- **Abstract:** about 300 words with about 25 numbers. Cut it to the mechanism, one headline number per claim, the two fixes, and the memorization finding.
- **Internal identifiers:** names like `attempt_004`, `step_000250`, `linear/fixed`, `s250` and `observed_sample` belong in the appendix. In the main text use names like "early-stopped (step 250)", "observed-band physics" and "unbiased mean physics".
- **Wording:** cut back "strict", "exact", "Remarkably", "Crucially", "genuine" and "convincingly". The results don't need them, and they invite pushback.
- **Placeholders:** the author line ("Alex / uq-pino Project (Part I)") still needs a full name and affiliation.
- **Seeds:** n = 2 replication seeds makes "between-seed SD" a weak statistic. The paper already says the bootstrap and theory carry the evidence (Limitation 5), which is the right framing. Keep "SD" claims modest.

## Figures

- **Fig 2 (`fig2_variance_arms`):** the panel titles overlap each other ("(a) Linear operator (fixed, prim(b) Latent FNO …") and the x tick labels collide ("MeanUnbiasedObserved"). This is the most visible defect in the PDF. The theory tick marks are also almost invisible against the bar tops, and the caption doesn't say which checkpoints are shown (panel b is s250, panel c is fresh/best).
- **Fig 3b (`fig3_spectral_theory`):** points are clipped at 0.9, and Linear fresh is missing even though the text quotes its MAE (0.0066). The caption says "MAE = 0.012, r ≥ 0.986" while the legend also shows FNO fixed s250 at MAE 0.039, r = 0.870. Make the caption say which series it refers to.
- **Fig 1b (`fig1_scalar`):** the "c = 1 (0.041)" label sits on top of its point.
- **Fig 4 (`fig4_fno_memorization`):** the "Memorization collapse" arrow points at the M = 16 bar specifically rather than at the whole group of red bars.

## Suggested priority

1. Reframe the linear-versus-FNO evidence (issue 1) and add the λ/no-upside limitation (issue 2). These are what a reviewer would raise.
2. Fix the counting error, define E/S, and settle the κ axis (issues 3–5).
3. Fix Fig 2's layout and trim the abstract.
4. Expand related work.
