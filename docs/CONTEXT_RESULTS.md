# Phase-five context forecasting results

The completed study contains **40 own-model trainings, 120 official-baseline trainings, 252 reference diagnostics, and 96 test model evaluations**. Each optimizer training runs all 600 steps. Four persistence scores are also retained. Every test model is loaded twice from disk to verify identical same-host predictions.

This is continued development on previously observed historical tests, not independent confirmation or a SOTA claim. The direct label is the multivariate vector at t+4, using chronological 70/10/20 splits. Main MSE and MAE use unclipped, train-standardized truth and every eligible test origin/channel. Means and sample SDs use all three predeclared seeds; predictions are not ensembled.

See the [reproduction guide](CONTEXT_REPRODUCTION.md), [frozen protocol](CONTEXT_PROTOCOL.md), [model definition and theorem limits](CONTEXT_MODEL.md), and [complete per-seed table](../reports/context_results/per_seed.csv). ECB FX8 and ETTh2 were not retrained in this targeted round; their previous results remain in the [phase-four report](CALIBRATION_RESULTS.md).

## Main results against newly trained, input-matched baselines

| Dataset | Our MSE (mean ± SD) | Best baseline MSE | MSE reduction | Our MAE (mean ± SD) | Best baseline MAE | MAE reduction |
|---|---:|---|---:|---:|---|---:|
| ILI | 1.267419 ± 0.0189 | PatchTST: 1.188552 | -6.64% | 0.687272 ± 0.00621 | PatchTST: 0.632481 | -8.66% |
| Weather-clean | 0.076057 ± 0.000127 | TimeMixer: 0.076367 | +0.41% | 0.095069 ± 0.000207 | TimeMixer: 0.099046 | +4.02% |
| ETTh1 | 0.309466 ± 0.00131 | TimeMixer: 0.281109 | -10.09% | 0.362151 ± 0.00166 | TimeMixer: 0.346918 | -4.39% |
| Exchange Rate | 0.009442 ± 5.65e-06 | DLinear: 0.009228 | -2.32% | 0.059922 ± 3.91e-05 | DLinear: 0.059519 | -0.68% |

Both mean metrics are lower than every newly trained baseline on **1/4** tasks. Best-baseline columns are metricwise descriptive minima and need not represent the same model. A positive reduction favors our method; negative reductions are retained. Three seeds do not establish statistical significance.

![All model means and SDs](assets/phase5/01_metric_comparison.png)

## PatchTST and TimeMixer, including stronger historical results

For each metric, the next table compares against the smaller error from that baseline's phase-four and phase-five means. This prevents a weaker retrained baseline from being counted as a new advance. The envelope can combine different versions across metrics; it is a conservative descriptive comparison, not one deployable model or a selection rule. Clipping and training budgets differ between phases.

| Dataset | Comparator | MSE reduction vs stronger old/new mean | MAE reduction vs stronger old/new mean |
|---|---|---:|---:|
| ILI | PatchTST | -6.64% | -8.66% |
| ILI | TimeMixer | -0.63% | -3.10% |
| Weather-clean | PatchTST | +5.40% | +6.01% |
| Weather-clean | TimeMixer | +0.41% | +4.02% |
| ETTh1 | PatchTST | -9.06% | -3.96% |
| ETTh1 | TimeMixer | -10.09% | -4.39% |
| Exchange Rate | PatchTST | +1.47% | +1.61% |
| Exchange Rate | TimeMixer | +4.23% | +3.42% |

All five current comparisons are in [comparisons.csv](../reports/context_results/comparisons.csv); exact cross-phase values are in [historical_comparison.csv](../reports/context_results/historical_comparison.csv).

## Change from the previous own model

| Dataset | Previous MSE | Current MSE | MSE reduction | Previous MAE | Current MAE | MAE reduction |
|---|---:|---:|---:|---:|---:|---:|
| ILI | 1.881600 | 1.267419 | +32.64% | 0.826157 | 0.687272 | +16.81% |
| Weather-clean | 0.077478 | 0.076057 | +1.83% | 0.115651 | 0.095069 | +17.80% |
| ETTh1 | 0.296590 | 0.309466 | -4.34% | 0.364468 | 0.362151 | +0.64% |
| Exchange Rate | 0.009985 | 0.009442 | +5.44% | 0.062761 | 0.059922 | +4.52% |

This comparison measures the complete new training/model recipe. It does not isolate the causal effect of any single architectural change.

## Validation-selected configurations

| Dataset | History | Context | Reference | Ridge | Feature width | Loss | Selected steps by seed |
|---|---:|---|---|---:|---:|---|---|
| ILI | 16 | identity | full / mse | 0.1 | 64 | balanced | 200, 150, 300 |
| Weather-clean | 32 | revin | diagonal / huber | 0.1 | 16 | balanced | 500, 550, 600 |
| ETTh1 | 64 | revin | diagonal / huber | 0.1 | 64 | balanced | 600, 350, 350 |
| Exchange Rate | 32 | revin | full / mse | 10 | 16 | balanced | 50, 1, 350 |

The model is selected once per task using first-seed validation, then repeated with seeds 20261201 and 20261202. Checkpoints within each seed also use validation. Identity context means local normalization was not used for that task. References are fitted on training only. The 81 missing Weather training values remain excluded as labels.

## What the ablations show

| Dataset | Full vs reference: MSE reduction | Full vs reference: MAE reduction | Full vs reset-state: MSE reduction | Full vs reset-state: MAE reduction |
|---|---:|---:|---:|---:|
| ILI | +6.52% | +7.83% | +0.77% | +2.23% |
| Weather-clean | +2.67% | +0.80% | +0.39% | -0.32% |
| ETTh1 | -0.95% | -2.42% | +0.74% | +0.13% |
| Exchange Rate | +0.01% | +0.05% | +0.08% | +0.07% |

The reference-only ablation removes the entire learned correction, including its direct feature readout. Resetting the state at each origin tests recurrent-state use with the same learned weights; it still sees the complete input window. It is not a separately retrained memoryless model, and these ablations do not by themselves prove that recurrence is universally beneficial.

![Same-checkpoint ablations](assets/phase5/09_memory_ablation.png)

The [boundary diagnostic](../reports/context_results/boundary_diagnostics.csv) separates padded initial windows from later origins without changing primary scores or selecting a favorable subset.

## Reproduction and limits

- The official baseline source remains pinned to `4e938a1767106324dd753b2a44832bf870a0252e`. All five receive the same selected history, input cap, data split and target definition. Their four-rate search and our reference/neural search have different budgets, disclosed in the protocol.
- This round uses full memory retention. It is not an adaptive-controller cost experiment. Channelwise restoration changes directional loss geometry, so the old additive controller theorem is not inherited unchanged. The contracting state bound remains valid for equal transformed features.
- Local normalization is established prior work; see [RevIN](https://openreview.net/pdf?id=cGDAkQo1C0p). It is not presented as our new core contribution.
- Training runs concurrently on the server; their wall times are not isolated hardware efficiency measurements. [Windows/server validation](../reports/phase5_portability.json) and [test reload checks](../reports/phase5_test_portability.json) separately verify portability.
- The [independent verification receipt](../reports/context_results/independent_verification.json) checks original CSV labels/dates, training-only scalers, all checkpoint hashes/logs and all 96 prediction records. Raw checkpoints, prediction arrays and logs are retained in the experiment artifacts.

The [540 validation replay checks](../reports/context_results/recovery/complete.json) also test the restored-coordinate prediction-difference bound using the actual selected weights. They confirm finite numerical examples, not a new controller theorem or an accuracy advantage over baselines.

## Thirteen figure families

- Test error: mean and sample SD across three seeds (lower is better): [PNG](assets/phase5/01_metric_comparison.png) / [PDF](assets/phase5/01_metric_comparison.pdf)
- Relative error reduction vs each baseline; positive favors ReMemTree-Context: [PNG](assets/phase5/02_baseline_improvement.png) / [PDF](assets/phase5/02_baseline_improvement.pdf)
- Every predeclared seed; no seed is removed: [PNG](assets/phase5/03_seed_variability.png) / [PDF](assets/phase5/03_seed_variability.pdf)
- Eight neural candidates; circle marks the validation-selected first seed: [PNG](assets/phase5/04_candidate_tradeoffs.png) / [PDF](assets/phase5/04_candidate_tradeoffs.pdf)
- Validation histories of the selected configuration, including reference-only step zero: [PNG](assets/phase5/05_learning_curves.png) / [PDF](assets/phase5/05_learning_curves.pdf)
- Per-channel baseline error minus full-model error; positive favors full model: [PNG](assets/phase5/06_channel_differences.png) / [PDF](assets/phase5/06_channel_differences.pdf)
- Chronological error, averaged across seeds and trailing windows: [PNG](assets/phase5/07_error_over_time.png) / [PDF](assets/phase5/07_error_over_time.pdf)
- Fixed examples: no channel, period or seed chosen by test performance: [PNG](assets/phase5/08_forecast_examples.png) / [PDF](assets/phase5/08_forecast_examples.pdf)
- Full model error reduction vs same-checkpoint ablations; negative results retained: [PNG](assets/phase5/09_memory_ablation.png) / [PDF](assets/phase5/09_memory_ablation.pdf)
- Recorded candidate budget and best-so-far validation score (lower is better): [PNG](assets/phase5/10_search_progress.png) / [PDF](assets/phase5/10_search_progress.pdf)
- Validation grid: F=full MSE, D=diagonal MSE, H=diagonal Huber; suffix=ridge: [PNG](assets/phase5/11_reference_diagnostic.png) / [PDF](assets/phase5/11_reference_diagnostic.pdf)
- MSE/MAE tradeoff with three-seed sample SD; lower-left is better: [PNG](assets/phase5/12_joint_metrics.png) / [PDF](assets/phase5/12_joint_metrics.pdf)
- Validation replay checks: maxima across seeds/origins; exact zeros shown at 1e-16: [PNG](assets/phase5/13_replay_sensitivity.png) / [PDF](assets/phase5/13_replay_sensitivity.pdf)
