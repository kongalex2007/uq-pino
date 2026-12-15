# Validation results for seed 1

Source run `runs/section_5_2/seed1/attempt_001` (frozen_replication). Selected checkpoints, 200 inputs, 8 completions and 64 draws per input.

Changes use the matched data-only baseline. Intervals use 10,000 paired family resamples. The ±2% classification is diagnostic on validation. Refreshed labels are exploratory. A failed baseline gate precludes an equivalence claim.

| Model | Labels | Arm | Hidden / truth | Hidden change [95% interval] | Total / truth [95% interval] | Control decision |
|---|---|---|---:|---:|---:|---|
| linear | fixed | none | 1.0017 | — | 1.00171 [1.00074, 1.00267] | — |
| linear | fixed | full_sample | 0.6620 | -33.917% [-33.926%, -33.909%] | 0.66196 [0.66130, 0.66260] | — |
| linear | fixed | mean_4 | 0.8820 | -11.947% [-11.951%, -11.943%] | 0.88204 [0.88118, 0.88289] | — |
| linear | fixed | mean_16 | 0.9680 | -3.361% [-3.362%, -3.360%] | 0.96805 [0.96711, 0.96898] | — |
| linear | fixed | unbiased_mean | 1.0017 | -0.002300% [-0.002402%, -0.002197%] | 1.00169 [1.00072, 1.00265] | equivalent |
| linear | fixed | observed_sample | 1.0017 | +0.000001% [+0.000001%, +0.000001%] | 1.00171 [1.00074, 1.00267] | equivalent |
| linear | fresh | none | 0.9998 | — | 0.99984 [0.99888, 1.00080] | — |
| linear | fresh | full_sample | 0.6602 | -33.971% [-33.979%, -33.963%] | 0.66018 [0.65953, 0.66082] | — |
| linear | fresh | mean_4 | 0.8802 | -11.970% [-11.974%, -11.966%] | 0.88016 [0.87931, 0.88101] | — |
| linear | fresh | mean_16 | 0.9662 | -3.367% [-3.368%, -3.366%] | 0.96618 [0.96524, 0.96710] | — |
| linear | fresh | unbiased_mean | 0.9998 | +0.000463% [+0.000430%, +0.000497%] | 0.99985 [0.99888, 1.00080] | equivalent |
| linear | fresh | observed_sample | 0.9998 | +0.000000% [+0.000000%, +0.000000%] | 0.99984 [0.99888, 1.00080] | equivalent |
| fno | fixed | none | 1.0075 | — | 1.01949 [1.01649, 1.02244] | — |
| fno | fixed | full_sample | 0.6633 | -34.161% [-34.248%, -34.072%] | 0.66826 [0.66701, 0.66949] | — |
| fno | fixed | mean_4 | 0.8868 | -11.977% [-12.019%, -11.934%] | 0.89543 [0.89318, 0.89766] | — |
| fno | fixed | mean_16 | 0.9735 | -3.378% [-3.392%, -3.363%] | 0.98407 [0.98130, 0.98681] | — |
| fno | fixed | unbiased_mean | 1.0074 | -0.008% [-0.012%, -0.004%] | 1.01894 [1.01596, 1.02189] | equivalent |
| fno | fixed | observed_sample | 1.0077 | +0.014% [+0.002%, +0.027%] | 1.01503 [1.01214, 1.01787] | equivalent |
| fno | fresh | none | 0.9969 | — | 1.01648 [1.01534, 1.01765] | — |
| fno | fresh | full_sample | 0.6511 | -34.691% [-34.724%, -34.658%] | 0.65303 [0.65232, 0.65374] | — |
| fno | fresh | mean_4 | 0.8766 | -12.062% [-12.094%, -12.031%] | 0.88318 [0.88221, 0.88418] | — |
| fno | fresh | mean_16 | 0.9637 | -3.331% [-3.349%, -3.313%] | 0.97699 [0.97591, 0.97808] | — |
| fno | fresh | unbiased_mean | 0.9967 | -0.015% [-0.021%, -0.009%] | 1.01622 [1.01507, 1.01740] | equivalent |
| fno | fresh | observed_sample | 0.9989 | +0.205% [+0.175%, +0.236%] | 1.00987 [1.00871, 1.01104] | equivalent |

## Adjacent comparisons in the predicted ordering

Negative differences agree with the predicted ordering of total variance. Intervals touching zero are inconclusive for a strict difference.

| Model | Labels | Arm | Minus | Difference / truth [95% interval] | Direction |
|---|---|---|---|---:|---|
| linear | fixed | full_sample | mean_4 | -0.22008 [-0.22030, -0.21986] | lower |
| linear | fixed | mean_4 | mean_16 | -0.08601 [-0.08610, -0.08592] | lower |
| linear | fixed | mean_16 | unbiased_mean | -0.03364 [-0.03368, -0.03361] | lower |
| linear | fresh | full_sample | mean_4 | -0.21998 [-0.22019, -0.21976] | lower |
| linear | fresh | mean_4 | mean_16 | -0.08601 [-0.08610, -0.08593] | lower |
| linear | fresh | mean_16 | unbiased_mean | -0.03367 [-0.03370, -0.03363] | lower |
| fno | fixed | full_sample | mean_4 | -0.22717 [-0.22823, -0.22607] | lower |
| fno | fixed | mean_4 | mean_16 | -0.08864 [-0.08917, -0.08810] | lower |
| fno | fixed | mean_16 | unbiased_mean | -0.03487 [-0.03510, -0.03464] | lower |
| fno | fresh | full_sample | mean_4 | -0.23016 [-0.23049, -0.22982] | lower |
| fno | fresh | mean_4 | mean_16 | -0.09381 [-0.09406, -0.09356] | lower |
| fno | fresh | mean_16 | unbiased_mean | -0.03923 [-0.03944, -0.03902] | lower |

The CSV tables include selected and final weights. Common FNO checkpoints include step_000250, step_000375.

Intervals condition on the fitted weights and validation inputs used for selection. They do not measure variability between training seeds.
