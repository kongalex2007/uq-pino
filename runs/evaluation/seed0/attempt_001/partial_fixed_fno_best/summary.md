# Partial validation results for attempt_006

Only the six selected fixed-label FNO checkpoints are included. Seed 0 is development only. The CPU re-evaluation used 64 common predictions and eight completions per family. These pointwise 95% intervals use 10,000 paired bootstrap resamples of 200 validation families with seed 81001. The control labels use the ±2% primary margin and the archived baseline gate. Results condition on the selected weights. They do not establish cross-seed equivalence.

| Arm | Total / oracle [95% interval] | Change in hidden variance vs data only [95% interval] | Control diagnostic |
|---|---:|---:|---|
| none | 1.02997 [1.02698, 1.03299] | — | — |
| full_sample | 0.67038 [0.66894, 0.67183] | -34.406% [-34.469%, -34.344%] | — |
| mean_4 | 0.89904 [0.89662, 0.90147] | -12.352% [-12.379%, -12.325%] | — |
| mean_16 | 0.99205 [0.98922, 0.99488] | -3.528% [-3.537%, -3.519%] | — |
| unbiased_mean | 1.02774 [1.02558, 1.02981] | -0.345% [-0.514%, -0.177%] | equivalent |
| observed_sample | 1.01985 [1.01784, 1.02180] | -0.369% [-0.544%, -0.195%] | equivalent |
