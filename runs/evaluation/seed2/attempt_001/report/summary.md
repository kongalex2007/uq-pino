# Validation results for seed 2

Source run `runs/section_5_2/seed2/attempt_001` (frozen_replication). Selected checkpoints, 200 inputs, 8 completions and 64 draws per input.

Changes use the matched data-only baseline. Intervals use 10,000 paired family resamples. The ±2% classification is diagnostic on validation. Refreshed labels are exploratory. A failed baseline gate precludes an equivalence claim.

| Model | Labels | Arm | Hidden / truth | Hidden change [95% interval] | Total / truth [95% interval] | Control decision |
|---|---|---|---:|---:|---:|---|
| linear | fixed | none | 1.0002 | — | 1.00021 [0.99923, 1.00115] | — |
| linear | fixed | full_sample | 0.6600 | -34.018% [-34.026%, -34.009%] | 0.65996 [0.65933, 0.66057] | — |
| linear | fixed | mean_4 | 0.8801 | -12.005% [-12.009%, -12.000%] | 0.88014 [0.87929, 0.88096] | — |
| linear | fixed | mean_16 | 0.9664 | -3.376% [-3.378%, -3.375%] | 0.96644 [0.96550, 0.96734] | — |
| linear | fixed | unbiased_mean | 1.0002 | -0.004219% [-0.004290%, -0.004147%] | 1.00017 [0.99919, 1.00111] | equivalent |
| linear | fixed | observed_sample | 1.0002 | +0.000000% [+0.000000%, +0.000000%] | 1.00021 [0.99923, 1.00115] | equivalent |
| linear | fresh | none | 1.0009 | — | 1.00091 [0.99994, 1.00184] | — |
| linear | fresh | full_sample | 0.6594 | -34.121% [-34.130%, -34.112%] | 0.65939 [0.65876, 0.66000] | — |
| linear | fresh | mean_4 | 0.8812 | -11.964% [-11.968%, -11.960%] | 0.88116 [0.88032, 0.88198] | — |
| linear | fresh | mean_16 | 0.9673 | -3.363% [-3.364%, -3.361%] | 0.96725 [0.96632, 0.96815] | — |
| linear | fresh | unbiased_mean | 1.0009 | +0.001873% [+0.001833%, +0.001914%] | 1.00093 [0.99995, 1.00186] | equivalent |
| linear | fresh | observed_sample | 1.0009 | -0.000000% [-0.000000%, -0.000000%] | 1.00091 [0.99994, 1.00184] | equivalent |
| fno | fixed | none | 0.9919 | — | 1.00549 [1.00347, 1.00753] | baseline gate failed |
| fno | fixed | full_sample | 0.6524 | -34.230% [-34.295%, -34.163%] | 0.65633 [0.65532, 0.65733] | baseline gate failed |
| fno | fixed | mean_4 | 0.8738 | -11.909% [-11.941%, -11.876%] | 0.88182 [0.88023, 0.88341] | baseline gate failed |
| fno | fixed | mean_16 | 0.9588 | -3.340% [-3.349%, -3.330%] | 0.96961 [0.96772, 0.97151] | baseline gate failed |
| fno | fixed | unbiased_mean | 0.9919 | +0.000058% [-0.004112%, +0.004053%] | 1.00424 [1.00221, 1.00628] | baseline gate failed |
| fno | fixed | observed_sample | 0.9935 | +0.161% [+0.143%, +0.180%] | 1.00029 [0.99838, 1.00220] | baseline gate failed |
| fno | fresh | none | 0.9924 | — | 1.01334 [1.01211, 1.01460] | — |
| fno | fresh | full_sample | 0.6490 | -34.605% [-34.652%, -34.557%] | 0.65092 [0.65019, 0.65165] | — |
| fno | fresh | mean_4 | 0.8722 | -12.111% [-12.152%, -12.069%] | 0.87853 [0.87754, 0.87954] | — |
| fno | fresh | mean_16 | 0.9592 | -3.351% [-3.367%, -3.334%] | 0.97228 [0.97114, 0.97344] | — |
| fno | fresh | unbiased_mean | 0.9925 | +0.006% [-0.001%, +0.013%] | 1.01325 [1.01203, 1.01449] | equivalent |
| fno | fresh | observed_sample | 0.9988 | +0.642% [+0.607%, +0.679%] | 1.00946 [1.00828, 1.01066] | equivalent |

## Adjacent comparisons in the predicted ordering

Negative differences agree with the predicted ordering of total variance. Intervals touching zero are inconclusive for a strict difference.

| Model | Labels | Arm | Minus | Difference / truth [95% interval] | Direction |
|---|---|---|---|---:|---|
| linear | fixed | full_sample | mean_4 | -0.22018 [-0.22040, -0.21995] | lower |
| linear | fixed | mean_4 | mean_16 | -0.08630 [-0.08639, -0.08621] | lower |
| linear | fixed | mean_16 | unbiased_mean | -0.03373 [-0.03376, -0.03369] | lower |
| linear | fresh | full_sample | mean_4 | -0.22178 [-0.22200, -0.22155] | lower |
| linear | fresh | mean_4 | mean_16 | -0.08609 [-0.08618, -0.08600] | lower |
| linear | fresh | mean_16 | unbiased_mean | -0.03368 [-0.03371, -0.03364] | lower |
| fno | fixed | full_sample | mean_4 | -0.22549 [-0.22622, -0.22476] | inconclusive |
| fno | fixed | mean_4 | mean_16 | -0.08779 [-0.08817, -0.08742] | inconclusive |
| fno | fixed | mean_16 | unbiased_mean | -0.03463 [-0.03478, -0.03447] | inconclusive |
| fno | fresh | full_sample | mean_4 | -0.22761 [-0.22798, -0.22725] | lower |
| fno | fresh | mean_4 | mean_16 | -0.09375 [-0.09407, -0.09342] | lower |
| fno | fresh | mean_16 | unbiased_mean | -0.04097 [-0.04114, -0.04080] | lower |

The CSV tables include selected and final weights. Common FNO checkpoints include step_000250, step_000375.

Intervals condition on the fitted weights and validation inputs used for selection. They do not measure variability between training seeds.
