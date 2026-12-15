# Validation results for seed 0

Source run `runs/section_5_2/seed0/attempt_006` (development). Selected checkpoints, 200 inputs, 8 completions and 64 draws per input.

Changes use the matched data-only baseline. Intervals use 10,000 paired family resamples. The ±2% classification is diagnostic on validation. Refreshed labels are exploratory. A failed baseline gate precludes an equivalence claim.

| Model | Labels | Arm | Hidden / truth | Hidden change [95% interval] | Total / truth [95% interval] | Control decision |
|---|---|---|---:|---:|---:|---|
| linear | fixed | none | 0.9970 | — | 0.99699 [0.99603, 0.99796] | — |
| linear | fixed | full_sample | 0.6582 | -33.977% [-33.986%, -33.968%] | 0.65825 [0.65761, 0.65889] | — |
| linear | fixed | mean_4 | 0.8779 | -11.941% [-11.945%, -11.937%] | 0.87794 [0.87709, 0.87879] | — |
| linear | fixed | mean_16 | 0.9634 | -3.366% [-3.367%, -3.364%] | 0.96344 [0.96251, 0.96437] | — |
| linear | fixed | unbiased_mean | 0.9970 | -0.000897% [-0.000956%, -0.000839%] | 0.99698 [0.99602, 0.99795] | equivalent |
| linear | fixed | observed_sample | 0.9970 | +0.000000% [+0.000000%, +0.000000%] | 0.99699 [0.99603, 0.99796] | equivalent |
| linear | fresh | none | 1.0000 | — | 1.00003 [0.99906, 1.00100] | — |
| linear | fresh | full_sample | 0.6605 | -33.954% [-33.963%, -33.945%] | 0.66048 [0.65984, 0.66112] | — |
| linear | fresh | mean_4 | 0.8804 | -11.960% [-11.964%, -11.956%] | 0.88043 [0.87958, 0.88128] | — |
| linear | fresh | mean_16 | 0.9663 | -3.371% [-3.372%, -3.370%] | 0.96632 [0.96539, 0.96726] | — |
| linear | fresh | unbiased_mean | 1.0000 | -0.005052% [-0.005086%, -0.005016%] | 0.99998 [0.99901, 1.00095] | equivalent |
| linear | fresh | observed_sample | 1.0000 | +0.000290% [+0.000285%, +0.000296%] | 1.00003 [0.99907, 1.00101] | equivalent |
| fno | fixed | none | 1.0128 | — | 1.02969 [1.02667, 1.03263] | — |
| fno | fixed | full_sample | 0.6645 | -34.390% [-34.452%, -34.329%] | 0.67035 [0.66888, 0.67176] | — |
| fno | fixed | mean_4 | 0.8878 | -12.345% [-12.372%, -12.318%] | 0.89886 [0.89641, 0.90124] | — |
| fno | fixed | mean_16 | 0.9771 | -3.527% [-3.535%, -3.517%] | 0.99179 [0.98893, 0.99456] | — |
| fno | fixed | unbiased_mean | 1.0092 | -0.358% [-0.525%, -0.192%] | 1.02733 [1.02514, 1.02943] | equivalent |
| fno | fixed | observed_sample | 1.0089 | -0.384% [-0.554%, -0.212%] | 1.01941 [1.01736, 1.02139] | equivalent |
| fno | fresh | none | 0.9990 | — | 1.03021 [1.02856, 1.03191] | — |
| fno | fresh | full_sample | 0.6499 | -34.947% [-35.015%, -34.880%] | 0.65183 [0.65108, 0.65259] | — |
| fno | fresh | mean_4 | 0.8785 | -12.064% [-12.148%, -11.982%] | 0.88536 [0.88433, 0.88640] | — |
| fno | fresh | mean_16 | 0.9655 | -3.356% [-3.409%, -3.304%] | 0.98167 [0.98038, 0.98299] | — |
| fno | fresh | unbiased_mean | 0.9990 | +0.002376% [-0.002677%, +0.007480%] | 1.03007 [1.02841, 1.03178] | equivalent |
| fno | fresh | observed_sample | 1.0011 | +0.211% [+0.179%, +0.244%] | 1.01826 [1.01674, 1.01984] | equivalent |

## Adjacent comparisons in the predicted ordering

Negative differences agree with the predicted ordering of total variance. Intervals touching zero are inconclusive for a strict difference.

| Model | Labels | Arm | Minus | Difference / truth [95% interval] | Direction |
|---|---|---|---|---:|---|
| linear | fixed | full_sample | mean_4 | -0.21970 [-0.21991, -0.21948] | lower |
| linear | fixed | mean_4 | mean_16 | -0.08550 [-0.08558, -0.08541] | lower |
| linear | fixed | mean_16 | unbiased_mean | -0.03355 [-0.03358, -0.03351] | lower |
| linear | fresh | full_sample | mean_4 | -0.21995 [-0.22016, -0.21973] | lower |
| linear | fresh | mean_4 | mean_16 | -0.08589 [-0.08598, -0.08580] | lower |
| linear | fresh | mean_16 | unbiased_mean | -0.03366 [-0.03370, -0.03362] | lower |
| fno | fixed | full_sample | mean_4 | -0.22851 [-0.22952, -0.22749] | lower |
| fno | fixed | mean_4 | mean_16 | -0.09293 [-0.09335, -0.09250] | lower |
| fno | fixed | mean_16 | unbiased_mean | -0.03554 [-0.03713, -0.03393] | lower |
| fno | fresh | full_sample | mean_4 | -0.23353 [-0.23389, -0.23317] | lower |
| fno | fresh | mean_4 | mean_16 | -0.09631 [-0.09677, -0.09585] | lower |
| fno | fresh | mean_16 | unbiased_mean | -0.04840 [-0.04900, -0.04783] | lower |

The CSV tables include selected and final weights. The source run did not save common-step FNO checkpoints.

Intervals condition on the fitted weights and validation inputs used for selection. They do not measure variability between training seeds.
