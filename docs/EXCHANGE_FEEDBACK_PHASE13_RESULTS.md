# Exchange Rate feedback study: phase 13

The validation-selected full model does not beat the fixed reference on both test mean metrics.

| Variant | MSE mean | MSE sample SD | MAE mean | MAE sample SD |
|---|---:|---:|---:|---:|
| full | 0.008937963221 | 8.84375397e-06 | 0.058921680229 | 2.49532808e-05 |
| reference | 0.008916876087 | 0 | 0.058733119783 | 0 |
| no_feedback | 0.008937963221 | 8.84375397e-06 | 0.058921680229 | 2.49532808e-05 |
| instant_feedback | 0.008937963221 | 8.84375397e-06 | 0.058921680229 | 2.49532808e-05 |

| Comparator | MSE reduction | MAE reduction | Both lower? |
|---|---:|---:|---|
| Fixed-reference | -0.236486% | -0.321046% | False |
| DLinear-historical | +3.137885% | +1.003399% | True |
| DLinear-fresh | +4.204741% | +2.188789% | True |
| Unchanged-parent-full | -0.195282% | -0.287804% | False |

Selected candidate: 3; settings: `{'kind': 'phase12', 'half_lives': [1.0, 4.0, 16.0, 64.0]}`.

The mean is the arithmetic mean of three independently trained parent encoders with their saved correction providers; it is not a prediction ensemble. All references, preprocessing, clipping and provider neural parameters are unchanged. The new causal state mechanism is identified separately in its protocol. Fixed-reference test predictions are byte-identical as arrays to phase ten. All 1,514 test origins and eight channels are scored.

These are supervised training/validation refinements on a previously observed historical test, with a fixed single-vector t+4 forecasting task. Neither a small mean improvement nor the descriptive conditional bootstrap establishes statistical significance, general SOTA, zero-shot transfer, or the original adaptive-controller theorem.

Verification covers 228 seed/candidate validation artifacts and 12 saved-checkpoint test evaluations. Every predefined intervention is retained. Provider neural weights remain frozen. The original artifact retains every failed candidate and all delayed-feedback interventions.

Reproduce with [the readout commands](EXCHANGE_FEEDBACK_REPRODUCTION.md). Full numeric tables and all choices are in [the report directory](../reports/exchange_feedback_phase13).

| Seed | Full MSE | Full MAE |
|---|---:|---:|
| 20261130 | 0.008939449215 | 0.058950216716 |
| 20261201 | 0.008928470603 | 0.058910864222 |
| 20261202 | 0.008945969843 | 0.058903959751 |

A lower three-seed mean does not imply every seed or channel improves. The full conditional uncertainty diagnostics and all seed values remain visible.

The selected configuration is the phase-twelve static control, so the newly added innovation features did not win this validation search. The initial v1 checkpoint export contained unsupported NumPy scalar metadata. It was regenerated from unchanged selected fit arrays with JSON-native metadata; the failed export and repair receipt are preserved. New training uses the corrected v2 exporter.

![Three-seed metric means. Historical and fresh DLinear retain their previously frozen checkpoints.](assets/phase13/01_all_metrics.png)

Three-seed metric means. Historical and fresh DLinear retain their previously frozen checkpoints.

![Positive values favor full readout refinement; negative values retain every unfavorable comparison.](assets/phase13/02_complete_comparisons.png)

Positive values favor full readout refinement; negative values retain every unfavorable comparison.

![All candidates, including controls and worse configurations. No test metric enters the selection score.](assets/phase13/03_all_validation_candidates.png)

All candidates, including controls and worse configurations. No test metric enters the selection score.

![All test origins contribute. Negative values favor full over the byte-identical fixed reference.](assets/phase13/04_cumulative_excess_error.png)

All test origins contribute. Negative values favor full over the byte-identical fixed reference.

![The eight original currencies are all retained; aggregate improvement need not hold for each currency.](assets/phase13/05_all_channel_effects.png)

The eight original currencies are all retained; aggregate improvement need not hold for each currency.

![All interventions share the selected checkpoint. The secondary intervention removes new feedback in phase 13 or fixes the parent correction in phase 15.](assets/phase13/06_seed_and_memory_interventions.png)

All interventions share the selected checkpoint. The secondary intervention removes new feedback in phase 13 or fixes the parent correction in phase 15.

![Circular-block bootstrap sensitivity at lengths 32 and 64. These intervals do not account for research-selection bias or training uncertainty.](assets/phase13/07_time_block_uncertainty.png)

Circular-block bootstrap sensitivity at lengths 32 and 64. These intervals do not account for research-selection bias or training uncertainty.

![First predeclared seed and channel zero at four fixed quarter-start locations; these traces are not selected for visual superiority.](assets/phase13/08_fixed_location_forecasts.png)

First predeclared seed and channel zero at four fixed quarter-start locations; these traces are not selected for visual superiority.
