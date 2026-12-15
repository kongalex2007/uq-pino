# Held-out test results for seed 1

Source run `runs/section_5_2/seed1/attempt_001` (frozen_replication). Selected checkpoints, 400 inputs, 8 completions and 64 draws per input.

Changes use the matched data-only baseline. Intervals use 10,000 paired family resamples. The ±2% classification is confirmatory on held-out test for passing primary fixed-label baselines. Refreshed labels and common-step/final checkpoints are exploratory diagnostics. A failed baseline gate precludes an equivalence claim.

| Model | Labels | Arm | Hidden / truth | Hidden change [95% interval] | Total / truth [95% interval] | Control decision |
|---|---|---|---:|---:|---:|---|
| linear | fixed | none | 1.0014 | — | 1.00145 [1.00075, 1.00215] | — |
| linear | fixed | full_sample | 0.6618 | -33.916% [-33.923%, -33.910%] | 0.66179 [0.66133, 0.66226] | — |
| linear | fixed | mean_4 | 0.8818 | -11.947% [-11.950%, -11.944%] | 0.88181 [0.88119, 0.88242] | — |
| linear | fixed | mean_16 | 0.9678 | -3.361% [-3.362%, -3.360%] | 0.96779 [0.96712, 0.96847] | — |
| linear | fixed | unbiased_mean | 1.0014 | -0.002301% [-0.002371%, -0.002232%] | 1.00143 [1.00073, 1.00213] | equivalent |
| linear | fixed | observed_sample | 1.0014 | +0.000001% [+0.000001%, +0.000001%] | 1.00145 [1.00075, 1.00215] | equivalent |
| linear | fresh | none | 0.9996 | — | 0.99961 [0.99891, 1.00031] | — |
| linear | fresh | full_sample | 0.6600 | -33.970% [-33.977%, -33.964%] | 0.66004 [0.65957, 0.66050] | — |
| linear | fresh | mean_4 | 0.8800 | -11.969% [-11.972%, -11.966%] | 0.87996 [0.87935, 0.88057] | — |
| linear | fresh | mean_16 | 0.9660 | -3.367% [-3.368%, -3.366%] | 0.96595 [0.96528, 0.96663] | — |
| linear | fresh | unbiased_mean | 0.9996 | +0.000471% [+0.000446%, +0.000496%] | 0.99961 [0.99892, 1.00031] | equivalent |
| linear | fresh | observed_sample | 0.9996 | +0.000000% [+0.000000%, +0.000000%] | 0.99961 [0.99891, 1.00031] | equivalent |
| fno | fixed | none | 1.0083 | — | 1.02019 [1.01812, 1.02230] | — |
| fno | fixed | full_sample | 0.6634 | -34.201% [-34.260%, -34.143%] | 0.66834 [0.66745, 0.66922] | — |
| fno | fixed | mean_4 | 0.8874 | -11.989% [-12.018%, -11.959%] | 0.89594 [0.89437, 0.89753] | — |
| fno | fixed | mean_16 | 0.9742 | -3.382% [-3.391%, -3.373%] | 0.98471 [0.98280, 0.98666] | — |
| fno | fixed | unbiased_mean | 1.0082 | -0.007127% [-0.009916%, -0.004402%] | 1.01966 [1.01760, 1.02176] | equivalent |
| fno | fixed | observed_sample | 1.0083 | +0.007% [-0.002%, +0.015%] | 1.01565 [1.01366, 1.01768] | equivalent |
| fno | fresh | none | 0.9967 | — | 1.01631 [1.01546, 1.01717] | — |
| fno | fresh | full_sample | 0.6508 | -34.702% [-34.726%, -34.679%] | 0.65281 [0.65232, 0.65331] | — |
| fno | fresh | mean_4 | 0.8762 | -12.095% [-12.118%, -12.073%] | 0.88271 [0.88203, 0.88340] | — |
| fno | fresh | mean_16 | 0.9633 | -3.350% [-3.363%, -3.337%] | 0.97665 [0.97587, 0.97743] | — |
| fno | fresh | unbiased_mean | 0.9966 | -0.010% [-0.015%, -0.006%] | 1.01610 [1.01524, 1.01696] | equivalent |
| fno | fresh | observed_sample | 0.9984 | +0.171% [+0.150%, +0.192%] | 1.00936 [1.00854, 1.01018] | equivalent |

## Adjacent comparisons in the predicted ordering

Negative differences agree with the predicted ordering of total variance. Intervals touching zero are inconclusive for a strict difference.

| Model | Labels | Arm | Minus | Difference / truth [95% interval] | Direction |
|---|---|---|---|---:|---|
| linear | fixed | full_sample | mean_4 | -0.22001 [-0.22017, -0.21986] | lower |
| linear | fixed | mean_4 | mean_16 | -0.08599 [-0.08605, -0.08592] | lower |
| linear | fixed | mean_16 | unbiased_mean | -0.03363 [-0.03366, -0.03361] | lower |
| linear | fresh | full_sample | mean_4 | -0.21992 [-0.22008, -0.21977] | lower |
| linear | fresh | mean_4 | mean_16 | -0.08599 [-0.08606, -0.08593] | lower |
| linear | fresh | mean_16 | unbiased_mean | -0.03366 [-0.03369, -0.03364] | lower |
| fno | fixed | full_sample | mean_4 | -0.22760 [-0.22835, -0.22686] | lower |
| fno | fixed | mean_4 | mean_16 | -0.08877 [-0.08914, -0.08840] | lower |
| fno | fixed | mean_16 | unbiased_mean | -0.03495 [-0.03510, -0.03479] | lower |
| fno | fresh | full_sample | mean_4 | -0.22990 [-0.23015, -0.22966] | lower |
| fno | fresh | mean_4 | mean_16 | -0.09393 [-0.09411, -0.09375] | lower |
| fno | fresh | mean_16 | unbiased_mean | -0.03945 [-0.03961, -0.03930] | lower |

The CSV tables include selected and final weights. Common FNO checkpoints include step_000250, step_000375.

Intervals condition on the fitted weights and held-out test inputs. They do not measure variability between training seeds.
