# Exchange Rate feedback study: phase 15

The validation-selected full model has lower test mean MSE and MAE than the fixed reference.

| Variant | MSE mean | MSE sample SD | MAE mean | MAE sample SD |
|---|---:|---:|---:|---:|
| full | 0.008915853527 | 9.97475735e-06 | 0.058707096021 | 2.37906398e-05 |
| reference | 0.008916876087 | 0 | 0.058733119783 | 0 |
| static_parent | 0.008914644352 | 6.21793241e-06 | 0.058765971932 | 1.17637674e-05 |

| Comparator | MSE reduction | MAE reduction | Both lower? |
|---|---:|---:|---|
| Fixed-reference | +0.011468% | +0.044308% | True |
| DLinear-historical | +3.377492% | +1.363930% | True |
| DLinear-fresh | +4.441708% | +2.545003% | True |
| Unchanged-parent-full | +0.052570% | +0.077429% | True |

Selected candidate: 75; settings: `{'kind': 'gate', 'provider': 1, 'half_life': 64.0, 'learning_rate': 10.0, 'mse_weight': 1.0, 'scope': 'channel'}`.

The mean is the arithmetic mean of three independently trained parent encoders with their saved correction providers; it is not a prediction ensemble. All references, preprocessing, clipping and provider neural parameters are unchanged. The new causal state mechanism is identified separately in its protocol. Fixed-reference test predictions are byte-identical as arrays to phase ten. All 1,514 test origins and eight channels are scored.

These are supervised training/validation refinements on a previously observed historical test, with a fixed single-vector t+4 forecasting task. Neither a small mean improvement nor the descriptive conditional bootstrap establishes statistical significance, general SOTA, zero-shot transfer, or the original adaptive-controller theorem.

Verification covers 444 seed/candidate validation artifacts and 9 saved-checkpoint test evaluations. Every predefined intervention is retained. Provider neural weights remain frozen. The original artifact retains every failed candidate and all delayed-feedback interventions.

Reproduce with [the readout commands](EXCHANGE_FEEDBACK_REPRODUCTION.md). Full numeric tables and all choices are in [the report directory](../reports/exchange_feedback_phase15).

| Seed | Full MSE | Full MAE |
|---|---:|---:|
| 20261130 | 0.008907125799 | 0.058706395889 |
| 20261201 | 0.008913708485 | 0.058683663175 |
| 20261202 | 0.008926726297 | 0.058731228999 |

A lower three-seed mean does not imply every seed or channel improves. The full conditional uncertainty diagnostics and all seed values remain visible.

The selected gate uses the phase-eleven correction, per-channel discounted scores, half-life 64, learning rate 10 and squared-error feedback. It improves mean MAE relative to its static provider while its mean MSE is slightly higher than that static provider. Both mean metrics remain below the fixed reference. This is a task-specific causal gate extension; it does not establish the original adaptive-controller resource theorem.

![Three-seed metric means. Historical and fresh DLinear retain their previously frozen checkpoints.](assets/phase15/01_all_metrics.png)

Three-seed metric means. Historical and fresh DLinear retain their previously frozen checkpoints.

![Positive values favor full readout refinement; negative values retain every unfavorable comparison.](assets/phase15/02_complete_comparisons.png)

Positive values favor full readout refinement; negative values retain every unfavorable comparison.

![All candidates, including controls and worse configurations. No test metric enters the selection score.](assets/phase15/03_all_validation_candidates.png)

All candidates, including controls and worse configurations. No test metric enters the selection score.

![All test origins contribute. Negative values favor full over the byte-identical fixed reference.](assets/phase15/04_cumulative_excess_error.png)

All test origins contribute. Negative values favor full over the byte-identical fixed reference.

![The eight original currencies are all retained; aggregate improvement need not hold for each currency.](assets/phase15/05_all_channel_effects.png)

The eight original currencies are all retained; aggregate improvement need not hold for each currency.

![All interventions share the selected checkpoint. The secondary intervention removes new feedback in phase 13 or fixes the parent correction in phase 15.](assets/phase15/06_seed_and_memory_interventions.png)

All interventions share the selected checkpoint. The secondary intervention removes new feedback in phase 13 or fixes the parent correction in phase 15.

![Circular-block bootstrap sensitivity at lengths 32 and 64. These intervals do not account for research-selection bias or training uncertainty.](assets/phase15/07_time_block_uncertainty.png)

Circular-block bootstrap sensitivity at lengths 32 and 64. These intervals do not account for research-selection bias or training uncertainty.

![First predeclared seed and channel zero at four fixed quarter-start locations; these traces are not selected for visual superiority.](assets/phase15/08_fixed_location_forecasts.png)

First predeclared seed and channel zero at four fixed quarter-start locations; these traces are not selected for visual superiority.

![First prespecified seed. Before the first matured label the multiplier is zero. Negative weights reverse the frozen correction; all multipliers remain in [-1,1].](assets/phase15/09_signed_gate_timeline.png)

First prespecified seed. Before the first matured label the multiplier is zero. Negative weights reverse the frozen correction; all multipliers remain in [-1,1].

![Weights use only predictions whose labels have arrived. These are algorithm weights, not calibrated probabilities of forecast correctness.](assets/phase15/10_feedback_weight_evolution.png)

Weights use only predictions whose labels have arrived. These are algorithm weights, not calibrated probabilities of forecast correctness.
