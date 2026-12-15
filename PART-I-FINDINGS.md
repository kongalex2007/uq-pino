# Part I findings and assessment

Summary of the completed Part I (Setting 2, hidden-forcing periodic Poisson), quantitative comparison against the exact linear population optimum, exploratory $\lambda$-sweep validation diagnostics, and a critical assessment of what is resolved versus what remains open. Confirmatory numbers come from the frozen replication seeds 1–2 and the single held-out test pass (400 inputs per seed, 8 completions, 64 draws per input). Detailed records and artifact paths are in [`PROJECT-STATUS.md`](PROJECT-STATUS.md). The design and theory are in [`PINO-Class-Project v3.md`](PINO-Class-Project%20v3.md).

## 1. Setup in one paragraph

Periodic Poisson on a $32^2$ grid. The forcing on modes $9\le\|k\|_\infty\le15$ (336 independent conjugate pairs in $\mathcal{H}^+$) is hidden from the model, so the true conditional law has real variance there ($20\%$ of total solution $L^2$ energy). Both a linear Fourier operator and a 4-layer latent FNO are trained with a combined energy score plus one frozen physics weight ($\lambda_{\rm orig}=5.0757\times10^{-7}$, full-sample $\kappa\approx0.30$). Six physics arms are compared against a matched data-only baseline: `none`, `full_sample` ($c=1$), `mean_4` ($c=1/4$), `mean_16` ($c=1/16$), `unbiased_mean` ($c=0$), and `observed_sample` ($c=0$ on $\mathcal{H}$).

## 2. Confirmatory held-out findings (seeds 1–2)

### 2.1 Physics on samples suppresses hidden uncertainty, in the predicted order

Relative change in hidden physics-weighted variance $T_{\mathcal H}$ versus the paired data-only arm on held-out test, mean across seeds 1–2 ([`runs/test_evaluation/between_seeds/attempt_001/between_seeds.csv`](runs/test_evaluation/between_seeds/attempt_001/between_seeds.csv)), alongside the exact linear population prediction ([Section 3](#3-quantitative-match-to-the-exact-linear-population-optimum)):

| Physics arm | Exact theory ($J_c$) | Linear, fixed (`best`, primary) | Linear, refreshed (`best`, expl.) | FNO, fixed (`best`\* / `step_000250`) | FNO, refreshed (`best`, expl.) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full sample ($c=1$) | −33.96% | −33.97% | −34.05% | −34.20% / −34.16% | −34.64% |
| Mean of 4 ($c=1/4$) | −11.96% | −11.98% | −11.97% | −11.94% / −11.83% | −12.10% |
| Mean of 16 ($c=1/16$) | −3.37% | −3.37% | −3.37% | −3.36% / −3.37% | −3.35% |
| Unbiased mean ($c=0$) | 0.00% | −0.003% | +0.001% | −0.004% / −0.039% | −0.002% |
| Observed-mode sample | 0.00% | +0.000% | −0.000% | +0.084% / +0.006% | +0.403% |

\*Under the frozen protocol, only seed 1 has an eligible primary fixed-label FNO baseline (`best` = `step_000250`, passing `0/336` failed modes). On seed 2, all six fixed-label FNO arms selected `step_000375`, where the baseline missed the per-mode variance gate on 1 of 336 modes ($k=(4,10)$, $|\log V|=0.4028>0.40$), gating seed 2's primary fixed-label FNO comparison as `inconclusive`. At the pre-registered common-step sensitivity checkpoint `step_000250`, `fno/fixed` passes all recovery gates on both seeds (`0/336` failed modes) and gives virtually identical contrasts (−34.16%, −11.83%, −3.37%).

- **Ordering.** On both seeds, all 36/36 adjacent total-variance contrasts are strictly negative ($T_{\rm sample}<T_{\rm mean,4}<T_{\rm mean,16}<T_{\rm unbiased}$) across all 12 checkpoint groups (`best`, `step_000250`, `step_000375`, `last`).
- **Corollary 2B.1.** Every biased arm has $T_{\rm total}/T_*<1$ with the entire 95% paired interval below one (max selected upper CI `0.9867` on seed 1, `0.9733` on seed 2).
- **Spectral shape.** All 336/336 independent hidden modes contract at every selected and common-step checkpoint. Contraction grows monotonically with frequency: full-sample physics retains about 0.78–0.80 of true variance at shell 9 and 0.56–0.57 at shell 15.
- **Validation-to-test and cross-seed stability.** Held-out test agrees with validation within 0.04 percentage points on every selected-checkpoint contrast (`<= 0.001` pp linear, `<= 0.040` pp FNO). Between-seed sample SDs are at most ~0.1 percentage points for all biased arms.

### 2.2 Fixed-label vs. refreshed-label FNO: early stopping, memorization, and converged nonlinear evidence

Presenting **fixed-label and refreshed-label FNO side by side** clarifies an essential optimization distinction:

- **Why fixed-label FNO stops early (memorization side finding).** With a single stored hidden completion per training input, every fixed-label FNO arm reaches its lowest validation objective at epoch 2–3 (`step_000250` on seed 1, `step_000375` on seed 2, out of 5,000 total steps). Trained through epoch 40 (`last`), fixed-label FNO memorizes the stored training labels (training projection $\approx 0.99$, validation projection $\approx 0$) and collapses hidden variance to $T_{\mathcal H}/T_*\in[0.0015,0.0023]$ (~99.8% variance loss — far larger than the 34% physics penalty). Consequently, fixed-label FNO measures physics suppression on a briefly trained network whose per-mode variance ratios still exhibit noticeable early-training scatter (`MAE = 0.039` vs. exact theory).
- **What refreshed-label FNO adds.** Redrawing one fresh independent hidden completion per training input after epoch 1 removes memorization without altering the conditional target law. Refreshed-label FNO trains to full convergence — selecting epoch 38 (`step_004750` across all 6 arms) on seed 1 and epoch 37 (`step_004625`, with `observed_sample` at epoch 39 / `step_004875`) on seed 2 — passes all recovery gates (`0/336` failed baseline modes on both seeds), retains near-target variance through epoch 40 ($T_{\mathcal H}/T_*\in[0.650,0.998]$), and still exhibits the exact same physics-induced contraction (−34.64%, −12.10%, −3.35%) with **3.4× tighter per-mode agreement with theory** (`MAE = 0.0116`, Pearson $r = 0.9954$) than early-stopped fixed-label FNO. Although labeled exploratory under the frozen protocol, refreshed-label FNO is the cleanest nonlinear confirmation that the suppression persists in a fully converged neural operator.

### 2.3 Both corrections remove the direct penalty

- **Strict equivalence.** Both `unbiased_mean` and `observed_sample` meet strict equivalence to the data-only baseline at ±2% (and at ±1% and ±5%) for every baseline that passed its recovery gates: linear fixed and refreshed on both seeds, refreshed FNO on both seeds, and fixed FNO on seed 1.
- **Linear vs. nonlinear controls.** On the linear operator, `observed_sample` touches only observed gains so hidden variance changes by $<10^{-5}\%$. On the FNO, both corrections also improve the learned physics without suppressing hidden spread: `observed_sample` cuts spurious variance $T_{\mathcal H^c}/T_*$ by 38.7–50.2%, cuts observed-mode mean residuals by 33.5–48.4%, and strictly improves combined energy score on `fno/fixed/best` ($d=-1.75\times10^{-4}$ on seed 1, $-1.25\times10^{-4}$ on seed 2; 95% intervals strictly below zero).

### 2.4 Suppression causes overconfidence

The lost spread is not offset by lower error. Held-out test 2-seed means (`R_L2` = hidden $L^2$ variance ratio; `E/S` = hidden error-to-spread ratio, oracle $= 1$):

| Arm | Exact theory ($R_{L^2}$ / E/S) | Linear fixed ($R_{L^2}$ / E/S) | FNO fixed `best`\* ($R_{L^2}$ / E/S) | FNO fixed `step_000250` ($R_{L^2}$ / E/S) | FNO refreshed `best` ($R_{L^2}$ / E/S) |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 1.000 / 1.000 | 1.000 / 1.001 | 0.995 / 1.007 | 1.005 / 0.997 | 0.994 / 1.007 |
| Mean of 16 | 0.976 / 1.025 | 0.976 / 1.025 | 0.971 / 1.032 | 0.981 / 1.021 | 0.971 / 1.032 |
| Mean of 4 | 0.912 / 1.097 | 0.912 / 1.098 | 0.907 / 1.105 | 0.917 / 1.092 | 0.905 / 1.107 |
| Full sample | 0.731 / 1.367 | 0.731 / 1.369 | 0.723 / 1.386 | 0.731 / 1.370 | 0.716 / 1.398 |

## 3. Quantitative match to the exact linear population optimum

To move beyond directional tests, [`src/uq_pino/population.py`](src/uq_pino/population.py) and [`scripts/population_optimum.py`](scripts/population_optimum.py) evaluate and globally minimize the exact Setting 2 population objective $J_c(b)$ over the 336 independent hidden gains $b_k$ (assuming exact observed gains $a_k = a_k^* = 1/|\xi_k|^2$):

- **Exact objective and verification.** Each of the 336 hidden-pair energy scores has a closed-form Rayleigh mean $\sqrt{\pi/2}\sqrt{v_k + V_k^*} - \frac{\sqrt{\pi}}{2}\sqrt{v_k}$ ($v_k = b_k^2$), and the full-field $L^2$ energy score $\sqrt{2}\,\Phi(v + V^*) - \Phi(v)$ uses the exact 1D Laplace integral $\Phi(w) = \frac{1}{2\sqrt{\pi}}\int_0^\infty t^{-3/2}\bigl(1 - \prod_{k\in\mathcal{H}^+}(1 + w_k t)^{-1}\bigr)\,dt$ integrated to float64 precision via smooth Gauss–Legendre quadrature ($u = \tan^2\theta$). Unbiased Monte Carlo verification against `src/uq_pino/losses.py` (`50,000` inputs at the $c=1$ optimum) matches every component to $< 5\times 10^{-5}$ relative error (field `8.4e-6`, pair sum `2.2e-5`, physics `4.8e-5`, total `1.9e-5`).
- **Exact invariance and symmetry.** Because the frozen replication rule carries $\lambda_{\rm orig} = \lambda_{\rm scaled}/\sigma_u$ fixed across splits, $\sigma_u J_c$ in original units is identical across seeds 0, 1, and 2, yielding identical optimal variance ratios $v_k^*/V_k^*$ (`max diff <= 2.3e-7`). Optimizing all 336 gains freely agrees with frequency-grouped optimization over the 80 distinct $|\xi_k|^2$ orbits to `<= 1.3e-7` (`max_group_asymmetry = 0.0`).
- **Why higher frequencies contract more.** In normalized gain coordinates $s_k = b_k / b_k^*$, the physics penalty gradient $\frac{2\kappa_{\rm eff}}{336} s_k$ is uniform across all 336 modes, whereas the energy-score restoring gradient scales with $b_k^* \propto |\xi_k|^{-2}$. High-frequency modes therefore experience a weaker statistical restoring force relative to the same physics penalty, driving monotonic contraction across shells 9–15.

### 3.1 Aggregate, per-shell, and per-mode agreement (held-out test seeds 1–2 mean)

Artifacts and full tables live in [`runs/exploratory/population_optimum/attempt_001/`](runs/exploratory/population_optimum/attempt_001/summary.md):

| Group | `full_sample` $\Delta T_{\mathcal H}$ diff vs. theory | `mean_4` diff vs. theory | `mean_16` diff vs. theory | `full_sample` per-mode MAE (336 modes) | `full_sample` per-mode Pearson $r$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `linear/fixed/best` | −0.010 pp | −0.017 pp | −0.003 pp | 0.0123 | 0.9863 |
| `linear/fresh/best` | −0.088 pp | −0.008 pp | +0.001 pp | 0.0066 | 0.9962 |
| `fno/fixed/best`\* | −0.245 pp | +0.016 pp | +0.006 pp | 0.0391 | 0.8647 |
| `fno/fixed/step_000250` | −0.198 pp | +0.125 pp | −0.000 pp | 0.0393 | 0.8704 |
| `fno/fresh/best` | −0.686 pp | −0.140 pp | +0.016 pp | 0.0116 | 0.9954 |

Per-shell mean variance ratios $V_k / V_k^*$ under `full_sample` (2-seed held-out test mean):

| Shell $\|k\|_\infty$ | Exact theory | `linear/fixed/best` | `linear/fresh/best` | `fno/fixed/best`\* | `fno/fixed/step_000250` | `fno/fresh/best` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 0.7956 | 0.7954 | 0.7958 | 0.7756 | 0.7909 | 0.7750 |
| 10 | 0.7516 | 0.7472 | 0.7507 | 0.7330 | 0.7353 | 0.7342 |
| 11 | 0.7096 | 0.7114 | 0.7072 | 0.7133 | 0.7192 | 0.6972 |
| 12 | 0.6697 | 0.6710 | 0.6684 | 0.6779 | 0.6791 | 0.6591 |
| 13 | 0.6316 | 0.6323 | 0.6329 | 0.6310 | 0.6390 | 0.6239 |
| 14 | 0.5953 | 0.5988 | 0.5946 | 0.6006 | 0.6052 | 0.5894 |
| 15 | 0.5608 | 0.5609 | 0.5603 | 0.5581 | 0.5700 | 0.5567 |

![Aggregate and per-shell population optimum comparison](runs/exploratory/population_optimum/attempt_001/aggregate_and_shells.png)

![Per-mode 336-representative population optimum comparison](runs/exploratory/population_optimum/attempt_001/per_mode_theory_vs_learned.png)

**Takeaway:** The linear models track the exact population minimizer to `< 0.09` pp in aggregate and `0.007–0.012` MAE across all 336 modes. Remarkably, the converged nonlinear **refreshed-label FNO** also tracks the exact 336-mode linear population curve to `MAE = 0.0116` ($r = 0.9954$), with only a small ~0.7 pp extra contraction concentrated on shells 9–11 (residual $\approx -0.02$ at shells 9–10, shrinking to $-0.004$ at shell 15).

## 4. Exploratory $\lambda$ sweep (validation-only, outside the frozen protocol)

> **Protocol boundary:** This analysis is **exploratory** (`scientific_run: false`, `protocol: "exploratory_lambda_sweep"`), run on the seed-0 development **validation** split only (`data/setting2_seed0.pt`; test split untouched). It is strictly separate from the frozen replication protocol.

Using [`scripts/exploratory_lambda_sweep.py`](scripts/exploratory_lambda_sweep.py), we fitted all six paired `linear/fixed` arms across $\kappa_{\rm full} = \lambda_{\rm scaled} T_* \in \{0.05, 0.15, 0.30, 0.60, 1.0, 2.0, 3.0\}$ (36 full 80-epoch fits, all finite; outputs in [`runs/exploratory/lambda_sweep/attempt_001/`](runs/exploratory/lambda_sweep/attempt_001/summary.md)):

| $\kappa_{\rm full}$ | `full_sample` $T_{\mathcal H}/T_*$ (theory) | `mean_4` $T_{\mathcal H}/T_*$ (theory) | `mean_16` $T_{\mathcal H}/T_*$ (theory) | `unbiased_mean` $\Delta T_{\mathcal H}$ vs. `none` | `unbiased_mean` neg. batch / max grad | `observed_sample` $\Delta T_{\mathcal H}$ vs. `none` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 0.9140 (0.9162) | 0.9747 (0.9772) | 0.9916 (0.9942) | +0.0011% | 0.493 / 0.136 | −0.00000% |
| 0.15 | 0.7888 (0.7904) | 0.9332 (0.9354) | 0.9803 (0.9828) | +0.0032% | 0.493 / 0.139 | −0.00000% |
| 0.30 (frozen) | 0.6592 (0.6604) | 0.8785 (0.8804) | 0.9640 (0.9663) | +0.0064% | 0.493 / 0.145 | +0.00000% |
| 0.60 | 0.4991 (0.4999) | 0.7888 (0.7904) | 0.9333 (0.9354) | +0.0128% | 0.493 / 0.159 | +0.00000% |
| 1.00 | 0.3756 (0.3764) | 0.6970 (0.6983) | 0.8959 (0.8979) | +0.0214% | 0.491 / 0.184 | +0.00000% |
| 2.00 | 0.2258 (0.2262) | 0.5430 (0.5438) | 0.8164 (0.8180) | +0.0432% | 0.491 / 0.260 | +0.00000% |
| 3.00 | 0.1558 (0.1559) | 0.4450 (0.4456) | 0.7515 (0.7529) | +0.0651% | 0.491 / 0.345 | +0.00000% |

(`none` baseline on seed 0 validation: $T_{\mathcal H}/T_* = 0.9974$.)

- **Universal collapse onto $T_{\mathcal H}^*(\kappa_{\rm eff})/T_*$.** Across all 21 biased fits spanning three orders of magnitude in effective penalty $\kappa_{\rm eff} = c \cdot \kappa_{\rm full} \in [0.0031, 3.00]$, `full_sample`, `mean_4`, and `mean_16` collapse onto the single exact theoretical curve with `max |T_H/T* - theory| = 0.0026` (`mean = 0.0016`, `max |rel ΔT_H - theory| = 0.067` pp) and `max |R_L2 - theory| = 0.0021`. Matched-$\kappa_{\rm eff}$ arms agree to four decimal places (`full_sample` at $\kappa_{\rm full}=0.15$ gives `0.7888`, identical to `mean_4` at $\kappa_{\rm full}=0.60$; `mean_4` at `0.15` gives `0.9332`, matching `mean_16` at `0.60` at `0.9333`). At $10\times$ the frozen weight ($\kappa_{\rm full}=3.00$), `full_sample` loses **84.4%** of hidden physics-weighted variance ($R_{L^2} = 0.215$, error-to-spread $= 4.65$).
- **High-$\lambda$ control stability.** Both controls remain flat and well-behaved across a $10\times$ increase in $\lambda$. `observed_sample` drifts by at most $8.1\times 10^{-7}\%$. Unclamped `unbiased_mean` stays completely finite and stable with negative mini-batch fraction steady at `0.491–0.493` (as expected for a zero-mean U-statistic), max gradient norm rising modestly from `0.136` to `0.345` (matching `observed_sample`'s `0.345` and well below `full_sample`'s `0.588`), and relative $T_{\mathcal H}$ drift reaching only `+0.065%` at $\kappa_{\rm full}=3.00$.

![Universal collapse and dose-response across lambda](runs/exploratory/lambda_sweep/attempt_001/universal_curve_and_dose_response.png)

![Control stability and gradient diagnostics across lambda](runs/exploratory/lambda_sweep/attempt_001/control_stability_diagnostics.png)

## 5. Assessment

### Strengths

- **Quantitative, not just directional, match to theory.** Setting 2 provides exact analytic targets ($V_k^*$, $T_*$, $m_*$), and the new population solver predicts not only the sign and ordering in $c$ but the exact aggregate (−33.96% / −11.96% / −3.37%), per-shell, and 336-mode variance ratios — confirmed both on linear fits (`<= 0.09` pp) and on fully converged refreshed-label FNOs (`MAE = 0.0116`, $r = 0.9954$).
- **Disciplined confirmatory protocol.** Development (seed 0) and replication (seeds 1–2) are cleanly separated, $\lambda_{\rm orig}$ and equivalence margins are frozen in advance, held-out test splits are evaluated once, arms are paired by data/initialization/draws, gate failures are honored (seed 2 fixed FNO), and evaluation tables reproduce from cached fields to $\sim 10^{-12}$.
- **Mechanistic separation and dose–response.** Full vs. observed-mode physics isolates which equations are enforced; finite-mean vs. unbiased-mean isolates the $1/M$ averaging trace; and the exploratory $\lambda$ sweep confirms universal collapse in $\kappa_{\rm eff} = c\lambda T_*$ plus high-$\lambda$ stability of both controls.
- **Practical memorization finding.** Single-completion fixed-label training causes ~99.8% hidden-variance collapse in latent FNOs by epoch 40 unless stopped early or trained with multiple/refreshed completions per input.

### What the follow-ups resolved vs. what genuinely remains

The three post-test additions resolved the three main gaps identified in the earlier draft: (i) exact quantitative magnitude predictions across all 336 modes, (ii) side-by-side reporting of converged refreshed-label FNO alongside early-stopped fixed-label FNO, and (iii) an exploratory $\lambda$ dose–response sweep confirming universal $\kappa_{\rm eff}$ collapse and $10\times$-$\lambda$ control stability. The remaining genuine limits are:

1. **Linear PDE assumption for `unbiased_mean`.** The unbiased mean residual relies on $L\mathbb{E}[u] = \mathbb{E}[Lu]$ so that $\mathbb{E}[\|L\bar U - f\|^2 - \hat v_R/M] = \|L\mathbb{E}[U] - f\|^2$. For nonlinear PDEs, $\mathbb{E}[N(u)] \ne N(\mathbb{E}[u])$, so the unbiased mean correction does not directly carry over and observed-subspace or likelihood-based alternatives are required.
2. **Practical trade-off between the two corrections.** `observed_sample` also reduces spurious variance and observed-mode mean residuals on FNO, but it requires knowing the observed operator subspace $\mathcal{O}$ in advance. `unbiased_mean` needs only linearity of $L$ and $M \ge 2$ draws without knowing $\mathcal{O}$, at the cost of ~50% negative unclamped batch values (stable up to $10\times\lambda$ in the linear sweep, though nonlinear high-$\lambda$ training still merits monitoring).
3. **Single-completion fixed-label FNO early stopping and one eligible primary seed.** Because fixed-label FNO stops at step 250–375 before memorization and seed 2 missed 1/336 baseline modes at step 375 (`0.4028 > 0.40`), only seed 1 is primary-eligible for `fno/fixed`. The passing common-step `step_000250` checkpoint and the fully converged `fno/fresh` fits close the scientific gap convincingly, but both remain exploratory/sensitivity analyses under the frozen protocol.
4. **Combined energy score assumes knowledge of $\mathcal{H}^+$.** Training and evaluation sum 336 pair energy scores directly over the known hidden Fourier band $\mathcal{H}^+$. When hidden degrees of freedom are unknown or non-spectral, practical proper scoring rules must operate in physical space or learned multiscale bases.
5. **Narrow Setting 2 scope.** Part I studies one constant-coefficient diagonal operator (periodic Poisson), Gaussian hidden forcing, and an exactly compatible conditional mean. Variable-coefficient non-diagonal operators (Darcy), $H^{-2}$ preconditioning, and cross-resolution transfer are deferred to Part II ([`PINO-Research-Extension v3.md`](PINO-Research-Extension%20v3.md)).
6. **Role of paired bootstrap statistics.** On the 34% full-sample suppression itself, ±0.007 pp input-resampling CIs are much narrower than needed — quantitative match to the population optimum and cross-seed agreement carry the main argument. Where paired bootstrap does genuine work is establishing **strict control equivalence** at $\pm 1\% / \pm 2\%$ and detecting **small FNO control side effects** (`observed_sample` energy-score gains of $-1.75\times 10^{-4}$ / $-1.25\times 10^{-4}$ and 39–50% spurious-variance reductions).
7. **Minor (checkpoint selection):** Validation selection minimizes energy score plus $\lambda\cdot$physics, which could in principle favor contracted checkpoints. Here its impact is negligible: on seed 1 every arm within each model/policy group selected the exact same step, and on seed 2 arms within a group selected identical steps (`fno/fixed`) or adjacent late cosine-decay steps 1–2 epochs apart (`linear/fixed`, `linear/fresh`, `fno/fresh` `observed_sample`).

### Verdict

Part I is complete and self-contained: theory, exact population predictions, confirmatory held-out replication on linear and nonlinear operators, and exploratory $\lambda$ scaling all align quantitatively. An optional seed 3 remains low priority given the ~0.1 pp cross-seed spread and sub-percent agreement with the exact population optimum.
