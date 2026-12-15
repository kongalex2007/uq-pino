# Linear population optimum vs. held-out test results (seeds 1–2)

Exact population minimizer of $J_c(b)$ for Setting 2 at frozen $\lambda_{\mathrm{orig}} = 5.0757 \times 10^{-7}$ (strictly scale-invariant across seeds 0, 1, and 2 under $\lambda_{\mathrm{scaled}} = \lambda_{\mathrm{orig}} \sigma_u$).

## Monte Carlo verification (`src/uq_pino/losses.py`, `c=1` optimum)

- Inputs: `50000`, unbiased `D=2` draws/input
- Field ES: exact `0.320254`, MC `0.320256 ± 8.09e-05` (rel `8.39e-06`)
- Pair ES sum: exact `4.826600`, MC `4.826708 ± 1.02e-03` (rel `2.22e-05`)
- Physics term: exact `0.198127`, MC `0.198117 ± 3.46e-05` (rel `4.79e-05`)
- Total $J_1(b^*)$: exact `5.344981`, MC `5.345081 ± 1.09e-03` (rel `1.88e-05`)

## Aggregate comparison (2-seed held-out test mean vs. exact theory)

| Group | Arm | Theory rel $\Delta T_{\mathcal H}$ | Learned rel $\Delta T_{\mathcal H}$ | Diff (pp) | Theory $R_{L^2}$ | Learned $R_{L^2}$ | Theory E/S | Learned E/S |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `linear/fixed/best` | `full_sample` | -33.958% | -33.967% | -0.010 | 0.7314 | 0.7314 | 1.3672 | 1.3685 |
| `linear/fixed/best` | `mean_4` | -11.959% | -11.976% | -0.017 | 0.9119 | 0.9119 | 1.0966 | 1.0976 |
| `linear/fixed/best` | `mean_16` | -3.366% | -3.368% | -0.003 | 0.9759 | 0.9761 | 1.0247 | 1.0254 |
| `linear/fresh/best` | `full_sample` | -33.958% | -34.046% | -0.088 | 0.7314 | 0.7307 | 1.3672 | 1.3696 |
| `linear/fresh/best` | `mean_4` | -11.959% | -11.967% | -0.008 | 0.9119 | 0.9123 | 1.0966 | 1.0970 |
| `linear/fresh/best` | `mean_16` | -3.366% | -3.365% | +0.001 | 0.9759 | 0.9764 | 1.0247 | 1.0250 |
| `fno/fixed/best` | `full_sample` | -33.958% | -34.203% | -0.245 | 0.7314 | 0.7230 | 1.3672 | 1.3863 |
| `fno/fixed/best` | `mean_4` | -11.959% | -11.943% | +0.016 | 0.9119 | 0.9073 | 1.0966 | 1.1048 |
| `fno/fixed/best` | `mean_16` | -3.366% | -3.360% | +0.006 | 0.9759 | 0.9713 | 1.0247 | 1.0319 |
| `fno/fixed/step_000250` | `full_sample` | -33.958% | -34.156% | -0.198 | 0.7314 | 0.7314 | 1.3672 | 1.3699 |
| `fno/fixed/step_000250` | `mean_4` | -11.959% | -11.834% | +0.125 | 0.9119 | 0.9174 | 1.0966 | 1.0922 |
| `fno/fixed/step_000250` | `mean_16` | -3.366% | -3.366% | -0.000 | 0.9759 | 0.9811 | 1.0247 | 1.0213 |
| `fno/fresh/best` | `full_sample` | -33.958% | -34.644% | -0.686 | 0.7314 | 0.7159 | 1.3672 | 1.3982 |
| `fno/fresh/best` | `mean_4` | -11.959% | -12.099% | -0.140 | 0.9119 | 0.9045 | 1.0966 | 1.1068 |
| `fno/fresh/best` | `mean_16` | -3.366% | -3.350% | +0.016 | 0.9759 | 0.9705 | 1.0247 | 1.0315 |

## Per-shell variance ratios (`full_sample`, 2-seed held-out test mean)

| Shell | Theory | Linear fixed | Linear fresh | FNO fixed (best*) | FNO fixed (step 250) | FNO fresh (best) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 0.7956 | 0.7954 | 0.7958 | 0.7756 | 0.7909 | 0.7750 |
| 10 | 0.7516 | 0.7472 | 0.7507 | 0.7330 | 0.7353 | 0.7342 |
| 11 | 0.7096 | 0.7114 | 0.7072 | 0.7133 | 0.7192 | 0.6972 |
| 12 | 0.6697 | 0.6710 | 0.6684 | 0.6779 | 0.6791 | 0.6591 |
| 13 | 0.6316 | 0.6323 | 0.6329 | 0.6310 | 0.6390 | 0.6239 |
| 14 | 0.5953 | 0.5988 | 0.5946 | 0.6006 | 0.6052 | 0.5894 |
| 15 | 0.5608 | 0.5609 | 0.5603 | 0.5581 | 0.5700 | 0.5567 |
