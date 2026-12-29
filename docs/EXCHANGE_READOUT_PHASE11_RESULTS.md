# Exchange Rate readout study: phase 11

The validation-selected full model does not beat the fixed reference on both test mean metrics.

| Variant | MSE mean | MSE sample SD | MAE mean | MAE sample SD |
|---|---:|---:|---:|---:|
| full | 0.008914644352 | 6.21793241e-06 | 0.058765971932 | 1.17637674e-05 |
| reference | 0.008916876087 | 0 | 0.058733119783 | 0 |
| instant | 0.008915641136 | 2.2084858e-06 | 0.058753898303 | 1.42296912e-05 |

| Comparator | MSE reduction | MAE reduction | Both lower? |
|---|---:|---:|---|
| Fixed-reference | +0.025028% | -0.055935% | False |
| DLinear-historical | +3.390596% | +1.265011% | True |
| DLinear-fresh | +4.454668% | +2.447268% | True |
| Unchanged-parent-full | +0.066125% | -0.022781% | False |

Selected candidate: 120; settings: `{'kind': 'ridge_refit', 'structure': 'directional', 'recency_half_life': 512.0, 'ridge': 1.0, 'gain': 0.3}`.

The mean is the arithmetic mean of three independently trained parent encoders, each with its own refitted head; it is not a prediction ensemble. All references, preprocessing, clipping, memory update rules and encoder parameters are unchanged. Fixed-reference test predictions are byte-identical as arrays to phase ten. All 1,514 test origins and eight channels are scored.

These are supervised training/validation refinements on a previously observed historical test, with a fixed single-vector t+4 forecasting task. Neither a small mean improvement nor the descriptive conditional bootstrap establishes statistical significance, general SOTA, zero-shot transfer, or the original adaptive-controller theorem.

Verification covers 390 seed/candidate validation artifacts and nine saved-checkpoint test evaluations. Every intervention is retained, including instant-memory. Raw selected weights are preserved; sealed checkpoints move stale optimizer metadata into explicitly labeled parent provenance without altering any parameter.

Reproduce with [the readout commands](EXCHANGE_READOUT_REPRODUCTION.md). Full numeric tables and all choices are in [the report directory](../reports/exchange_readout_phase11).

![Three-seed metric means. Historical and fresh DLinear retain their previously frozen checkpoints.](assets/phase11/01_all_metrics.png)

Three-seed metric means. Historical and fresh DLinear retain their previously frozen checkpoints.

![Positive values favor full readout refinement; negative values retain every unfavorable comparison.](assets/phase11/02_complete_comparisons.png)

Positive values favor full readout refinement; negative values retain every unfavorable comparison.

![All candidates, including controls and worse configurations. No test metric enters the selection score.](assets/phase11/03_all_validation_candidates.png)

All candidates, including controls and worse configurations. No test metric enters the selection score.

![All test origins contribute. Negative values favor full over the byte-identical fixed reference.](assets/phase11/04_cumulative_excess_error.png)

All test origins contribute. Negative values favor full over the byte-identical fixed reference.

![The eight original currencies are all retained; aggregate improvement need not hold for each currency.](assets/phase11/05_all_channel_effects.png)

The eight original currencies are all retained; aggregate improvement need not hold for each currency.

![Full and instant share the selected weights. Removing memory can change performance; no universal memory benefit is presumed.](assets/phase11/06_seed_and_memory_interventions.png)

Full and instant share the selected weights. Removing memory can change performance; no universal memory benefit is presumed.

![Circular-block bootstrap sensitivity at lengths 32 and 64. These intervals do not account for research-selection bias or training uncertainty.](assets/phase11/07_time_block_uncertainty.png)

Circular-block bootstrap sensitivity at lengths 32 and 64. These intervals do not account for research-selection bias or training uncertainty.

![First predeclared seed and channel zero at four fixed quarter-start locations; these traces are not selected for visual superiority.](assets/phase11/08_fixed_location_forecasts.png)

First predeclared seed and channel zero at four fixed quarter-start locations; these traces are not selected for visual superiority.
