# Exchange Rate readout study: phase 12

The validation-selected full model does not beat the fixed reference on both test mean metrics.

| Variant | MSE mean | MSE sample SD | MAE mean | MAE sample SD |
|---|---:|---:|---:|---:|
| full | 0.008937963221 | 8.84375397e-06 | 0.058921680229 | 2.49532808e-05 |
| reference | 0.008916876087 | 0 | 0.058733119783 | 0 |
| instant | 0.008938261769 | 2.96890643e-06 | 0.058897221742 | 2.98122886e-05 |

| Comparator | MSE reduction | MAE reduction | Both lower? |
|---|---:|---:|---|
| Fixed-reference | -0.236486% | -0.321046% | False |
| DLinear-historical | +3.137885% | +1.003399% | True |
| DLinear-fresh | +4.204741% | +2.188789% | True |
| Unchanged-parent-full | -0.195282% | -0.287804% | False |

Selected candidate: 143; settings: `{'kind': 'robust_refit', 'structure': 'directional', 'recency_half_life': 512.0, 'absolute_weight': 1.0, 'smooth_fraction': 0.5, 'ridge': 1.0, 'gain': 1.0}`.

The mean is the arithmetic mean of three independently trained parent encoders, each with its own refitted head; it is not a prediction ensemble. All references, preprocessing, clipping, memory update rules and encoder parameters are unchanged. Fixed-reference test predictions are byte-identical as arrays to phase ten. All 1,514 test origins and eight channels are scored.

These are supervised training/validation refinements on a previously observed historical test, with a fixed single-vector t+4 forecasting task. Neither a small mean improvement nor the descriptive conditional bootstrap establishes statistical significance, general SOTA, zero-shot transfer, or the original adaptive-controller theorem.

Verification covers 441 seed/candidate validation artifacts and nine saved-checkpoint test evaluations. Every intervention is retained, including instant-memory. Raw selected weights are preserved; sealed checkpoints move stale optimizer metadata into explicitly labeled parent provenance without altering any parameter.

Reproduce with [the readout commands](EXCHANGE_READOUT_REPRODUCTION.md). Full numeric tables and all choices are in [the report directory](../reports/exchange_readout_phase12).

![Three-seed metric means. Historical and fresh DLinear retain their previously frozen checkpoints.](assets/phase12/01_all_metrics.png)

Three-seed metric means. Historical and fresh DLinear retain their previously frozen checkpoints.

![Positive values favor full readout refinement; negative values retain every unfavorable comparison.](assets/phase12/02_complete_comparisons.png)

Positive values favor full readout refinement; negative values retain every unfavorable comparison.

![All candidates, including controls and worse configurations. No test metric enters the selection score.](assets/phase12/03_all_validation_candidates.png)

All candidates, including controls and worse configurations. No test metric enters the selection score.

![All test origins contribute. Negative values favor full over the byte-identical fixed reference.](assets/phase12/04_cumulative_excess_error.png)

All test origins contribute. Negative values favor full over the byte-identical fixed reference.

![The eight original currencies are all retained; aggregate improvement need not hold for each currency.](assets/phase12/05_all_channel_effects.png)

The eight original currencies are all retained; aggregate improvement need not hold for each currency.

![Full and instant share the selected weights. Removing memory can change performance; no universal memory benefit is presumed.](assets/phase12/06_seed_and_memory_interventions.png)

Full and instant share the selected weights. Removing memory can change performance; no universal memory benefit is presumed.

![Circular-block bootstrap sensitivity at lengths 32 and 64. These intervals do not account for research-selection bias or training uncertainty.](assets/phase12/07_time_block_uncertainty.png)

Circular-block bootstrap sensitivity at lengths 32 and 64. These intervals do not account for research-selection bias or training uncertainty.

![First predeclared seed and channel zero at four fixed quarter-start locations; these traces are not selected for visual superiority.](assets/phase12/08_fixed_location_forecasts.png)

First predeclared seed and channel zero at four fixed quarter-start locations; these traces are not selected for visual superiority.

![Strong-convexity certificate applies to the linear surrogate, not the deployed nonlinear model or generalization.](assets/phase12/09_surrogate_convergence.png)

Strong-convexity certificate applies to the linear surrogate, not the deployed nonlinear model or generalization.
