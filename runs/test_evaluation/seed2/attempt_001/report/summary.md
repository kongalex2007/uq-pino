# Held-out test results for seed 2

Source run `runs/section_5_2/seed2/attempt_001` (frozen_replication). Selected checkpoints, 400 inputs, 8 completions and 64 draws per input.

Changes use the matched data-only baseline. Intervals use 10,000 paired family resamples. The ±2% classification is confirmatory on held-out test for passing primary fixed-label baselines. Refreshed labels and common-step/final checkpoints are exploratory diagnostics. A failed baseline gate precludes an equivalence claim.

| Model | Labels | Arm | Hidden / truth | Hidden change [95% interval] | Total / truth [95% interval] | Control decision |
|---|---|---|---:|---:|---:|---|
| linear | fixed | none | 1.0006 | — | 1.00056 [0.99989, 1.00125] | — |
| linear | fixed | full_sample | 0.6602 | -34.018% [-34.024%, -34.012%] | 0.66019 [0.65974, 0.66064] | — |
| linear | fixed | mean_4 | 0.8804 | -12.005% [-12.008%, -12.002%] | 0.88045 [0.87986, 0.88105] | — |
| linear | fixed | mean_16 | 0.9668 | -3.376% [-3.377%, -3.375%] | 0.96678 [0.96613, 0.96744] | — |
| linear | fixed | unbiased_mean | 1.0005 | -0.004232% [-0.004283%, -0.004183%] | 1.00052 [0.99985, 1.00120] | equivalent |
| linear | fixed | observed_sample | 1.0006 | +0.000000% [+0.000000%, +0.000000%] | 1.00056 [0.99989, 1.00125] | equivalent |
| linear | fresh | none | 1.0013 | — | 1.00126 [1.00059, 1.00194] | — |
| linear | fresh | full_sample | 0.6596 | -34.122% [-34.128%, -34.116%] | 0.65961 [0.65917, 0.66006] | — |
| linear | fresh | mean_4 | 0.8815 | -11.964% [-11.967%, -11.961%] | 0.88147 [0.88088, 0.88207] | — |
| linear | fresh | mean_16 | 0.9676 | -3.363% [-3.364%, -3.362%] | 0.96759 [0.96695, 0.96824] | — |
| linear | fresh | unbiased_mean | 1.0013 | +0.001863% [+0.001834%, +0.001891%] | 1.00127 [1.00061, 1.00195] | equivalent |
| linear | fresh | observed_sample | 1.0013 | -0.000000% [-0.000001%, -0.000000%] | 1.00126 [1.00059, 1.00194] | equivalent |
| fno | fixed | none | 0.9919 | — | 1.00541 [1.00407, 1.00675] | baseline gate failed |
| fno | fixed | full_sample | 0.6526 | -34.204% [-34.251%, -34.157%] | 0.65653 [0.65593, 0.65715] | baseline gate failed |
| fno | fixed | mean_4 | 0.8739 | -11.897% [-11.920%, -11.873%] | 0.88188 [0.88086, 0.88291] | baseline gate failed |
| fno | fixed | mean_16 | 0.9588 | -3.338% [-3.345%, -3.331%] | 0.96956 [0.96832, 0.97081] | baseline gate failed |
| fno | fixed | unbiased_mean | 0.9919 | -0.001674% [-0.004448%, +0.001014%] | 1.00415 [1.00281, 1.00549] | baseline gate failed |
| fno | fixed | observed_sample | 0.9935 | +0.162% [+0.149%, +0.175%] | 1.00023 [0.99899, 1.00148] | baseline gate failed |
| fno | fresh | none | 0.9927 | — | 1.01364 [1.01283, 1.01446] | — |
| fno | fresh | full_sample | 0.6494 | -34.586% [-34.618%, -34.555%] | 0.65128 [0.65080, 0.65177] | — |
| fno | fresh | mean_4 | 0.8726 | -12.103% [-12.131%, -12.075%] | 0.87885 [0.87818, 0.87952] | — |
| fno | fresh | mean_16 | 0.9594 | -3.350% [-3.362%, -3.338%] | 0.97256 [0.97179, 0.97333] | — |
| fno | fresh | unbiased_mean | 0.9928 | +0.007% [+0.003%, +0.011%] | 1.01355 [1.01273, 1.01437] | equivalent |
| fno | fresh | observed_sample | 0.9990 | +0.635% [+0.610%, +0.660%] | 1.00968 [1.00887, 1.01048] | equivalent |

## Adjacent comparisons in the predicted ordering

Negative differences agree with the predicted ordering of total variance. Intervals touching zero are inconclusive for a strict difference.

| Model | Labels | Arm | Minus | Difference / truth [95% interval] | Direction |
|---|---|---|---|---:|---|
| linear | fixed | full_sample | mean_4 | -0.22026 [-0.22041, -0.22010] | lower |
| linear | fixed | mean_4 | mean_16 | -0.08633 [-0.08639, -0.08627] | lower |
| linear | fixed | mean_16 | unbiased_mean | -0.03374 [-0.03376, -0.03371] | lower |
| linear | fresh | full_sample | mean_4 | -0.22186 [-0.22201, -0.22170] | lower |
| linear | fresh | mean_4 | mean_16 | -0.08612 [-0.08618, -0.08606] | lower |
| linear | fresh | mean_16 | unbiased_mean | -0.03369 [-0.03371, -0.03366] | lower |
| fno | fixed | full_sample | mean_4 | -0.22534 [-0.22585, -0.22483] | inconclusive |
| fno | fixed | mean_4 | mean_16 | -0.08769 [-0.08795, -0.08742] | inconclusive |
| fno | fixed | mean_16 | unbiased_mean | -0.03458 [-0.03469, -0.03447] | inconclusive |
| fno | fresh | full_sample | mean_4 | -0.22756 [-0.22781, -0.22731] | lower |
| fno | fresh | mean_4 | mean_16 | -0.09371 [-0.09393, -0.09350] | lower |
| fno | fresh | mean_16 | unbiased_mean | -0.04100 [-0.04111, -0.04088] | lower |

The CSV tables include selected and final weights. Common FNO checkpoints include step_000250, step_000375.

Intervals condition on the fitted weights and held-out test inputs. They do not measure variability between training seeds.
