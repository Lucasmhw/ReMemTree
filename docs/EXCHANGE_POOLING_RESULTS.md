# Exchange Rate refinement results

The pooled physical-reference Spectrum configuration has lower three-seed mean MSE and MAE than both the historical DLinear comparator and the fresh matched-lookback DLinear search in this completed study.

| Method | MSE | MAE |
|---|---:|---:|
| Previous Spectrum | 0.009426292 | 0.059888598 |
| Refined Spectrum | 0.008920543 | 0.058752588 |
| Historical DLinear | 0.009227512 | 0.059518892 |
| Fresh DLinear | 0.009330277 | 0.060240211 |
| Raw persistence (fixed rule) | 0.009243677 | 0.058801354 |

| Comparator | MSE reduction | MAE reduction | Both lower? |
|---|---:|---:|---|
| DLinear-historical | +3.327% | +1.287% | True |
| DLinear-fresh | +4.391% | +2.469% | True |
| Spectrum-previous | +5.365% | +1.897% | True |

Positive reductions favor the refined model. This is continued development on an already-observed test, not an independent confirmation or significance claim. The target is the single vector at t+4 under the existing chronological split, not the standard long-horizon benchmark.

The change fits the reference in standardized physical error units and shrinks the lag coefficients. Rolling validation selected strong regularization. The full model retains the same Spectrum memory and correction architecture; the reference-only intervention is slightly better on this task, so the gains must not be attributed to memory. Ridge minimizes the documented unprojected linear objective; the existing radius projection is subsequently applied for prediction.

Raw persistence repeats the last unclipped observed vector and requires no learned weights. It is retained as a separate fixed-rule diagnostic; outperforming the compared learned baselines does not imply outperforming this simple financial forecasting rule.

Independent verification checked 256 reference candidates, 23 training runs, all 17 refitted sampled references and 12 test evaluations (18,168 forecast vectors). Every selected test checkpoint was independently loaded twice. Every candidate, unfavorable intervention and training log remains in the artifact archive.

DLinear was retrained from pinned official source with the selected 64-step lookback, four learning rates, 800 steps and three final seeds. The historical 32-step DLinear result remains the harder comparator. Objectives, reference fitting, parameter counts and total search budgets differ; this does not isolate an architectural causal effect.

Follow [the fixed protocol](EXCHANGE_POOLING_PROTOCOL.md) and [reproduction commands](EXCHANGE_POOLING_REPRODUCTION.md). Exact seed scores and decisions are in [the report directory](../reports/exchange_pooling).

![Both the harder historical DLinear result and the fresh matched-lookback search are retained.](assets/phase10/01_all_comparisons.png)

Both the harder historical DLinear result and the fresh matched-lookback search are retained.

![Every reference candidate is retained. Each fold uses its own preceding training prefix and scaler.](assets/phase10/02_rolling_validation.png)

Every reference candidate is retained. Each fold uses its own preceding training prefix and scaler.

![All selected seed trajectories, including step-zero reference eligibility and later overfitting.](assets/phase10/03_learning_curves.png)

All selected seed trajectories, including step-zero reference eligibility and later overfitting.

![The reference-only intervention is slightly better here. The measured improvement is not evidence of a memory-specific gain.](assets/phase10/04_memory_interventions.png)

The reference-only intervention is slightly better here. The measured improvement is not evidence of a memory-specific gain.

![Negative values favor refined Spectrum relative to fresh DLinear. No test interval is omitted.](assets/phase10/05_temporal_errors.png)

Negative values favor refined Spectrum relative to fresh DLinear. No test interval is omitted.

![All eight exchange-rate channels in their original order, using every test origin and all three seeds.](assets/phase10/06_all_channels.png)

All eight exchange-rate channels in their original order, using every test origin and all three seeds.

