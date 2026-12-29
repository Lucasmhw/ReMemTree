# Solar Energy forecasting results

The completed study contains 46 training jobs and 24 saved-checkpoint test evaluations. Spectrum has lower three-seed mean MSE and MAE than 4 of the five official baseline configurations in this experiment.

The data contain 52,560 ordered observations and all 137 plants. Every zero-power cell is retained. The target is the single vector at t+4 (40 minutes on the stated ten-minute grid), with a 64-step window, the 70/10/20 chronological split, and training-only scaling. Each test contains 10,508 origins and every channel. This is not the standard long-horizon benchmark.

## Primary outcomes

| Model | MSE mean ± seed SD | MAE mean ± seed SD |
|---|---:|---:|
| Spectrum | 0.040927956 ± 0.000511888 | 0.100260189 ± 0.001187670 |
| DLinear | 0.060796524 ± 0.000263050 | 0.160240865 ± 0.003212280 |
| PatchTST | 0.051206490 ± 0.002190059 | 0.127236335 ± 0.005517842 |
| iTransformer | 0.043667320 ± 0.001608136 | 0.111803469 ± 0.003485026 |
| TSMixer | 0.038312289 ± 0.001288080 | 0.105200761 ± 0.005045172 |
| TimeMixer | 0.056284918 ± 0.005247944 | 0.122590024 ± 0.006725138 |

| Comparator | MSE reduction | MAE reduction | Both lower? |
|---|---:|---:|---|
| DLinear | +32.680% | +37.432% | True |
| PatchTST | +20.073% | +21.202% | True |
| iTransformer | +6.273% | +10.325% | True |
| TSMixer | -6.827% | +4.696% | False |
| TimeMixer | +27.284% | +18.215% | True |

Positive reductions favor Spectrum. These are means over three trained seeds, not ensemble metrics or a statistical-significance claim. No comparison is dropped from this report.

## What the comparison controls

Each official baseline was freshly trained from pinned source with four learning rates and two additional seeds for its validation winner. The own method used nine small-sample candidates, two medium-stage survivors on two sample draws, and three full-data winner seeds. All final trainings used 800 optimizer steps and batch 128. Every hyperparameter and checkpoint choice used validation, and the test plan was frozen after all 46 jobs completed.

The methods share observations, nominal input-window length, target alignment and scoring. They do not share effective memory length: Spectrum retains exponential state beyond the window. Objectives, fitted reference predictors, parameter counts, devices and total search budgets also differ. Baseline MSE training uses the existing standardized/sqrt(channel-count) adapter; Spectrum uses its documented local-coordinate balanced loss. These results compare configured forecasting packages, not an isolated causal effect of one module or a general SOTA percentage.

## Memory interventions

| Variant | MSE | MAE |
|---|---:|---:|
| full | 0.040927956 | 0.100260189 |
| reference | 0.064770894 | 0.140392468 |
| instant | 0.045138790 | 0.109506545 |

The interventions use the same selected checkpoints. Reference-only suppresses the learned correction; instant memory replaces the exponential states with current observations while keeping the complete input window. They are not separately retrained ablations. The model is a full-retention Spectrum extension and does not inherit a sparse-controller resource theorem.

The independent verifier checked 252,192 forecast vectors against the real CSV labels, dates and training-only scaler. Every test checkpoint was loaded twice. The recovery diagnostic passed 135 float64 examples on validation inputs; these are finite checks of a conditional mathematical bound, not theorem proofs or guarantees of forecast superiority.

## Reproduction and complete figures

Follow [SOLAR_REPRODUCTION.md](SOLAR_REPRODUCTION.md) and the frozen [SOLAR_PROTOCOL.md](SOLAR_PROTOCOL.md). Exact configurations, seeds, all candidates and verification evidence are in [the report directory](../reports/solar_results).

![All six primary methods, complete test split and all channels; seed SD is not a confidence interval.](assets/phase9/01_primary_scores.png)

All six primary methods, complete test split and all channels; seed SD is not a confidence interval.

![Every selected full-data seed, including late-step behavior and validation minima.](assets/phase9/02_validation_learning.png)

Every selected full-data seed, including late-step behavior and validation minima.

![Negative values favor Spectrum; all five comparators are shown over the complete test timeline.](assets/phase9/03_temporal_excess_error.png)

Negative values favor Spectrum; all five comparators are shown over the complete test timeline.

![All 137 channels in original order, no channel selection; each metric uses its full color range.](assets/phase9/04_all_channel_comparisons.png)

All 137 channels in original order, no channel selection; each metric uses its full color range.

![Descriptive strata use actual future power for evaluation only; zero-power cells are retained in the primary metrics.](assets/phase9/05_power_regimes.png)

Descriptive strata use actual future power for evaluation only; zero-power cells are retained in the primary metrics.

![Fixed-checkpoint interventions; instant memory retains the 64-step input window. These are not retrained ablations.](assets/phase9/06_memory_interventions.png)

Fixed-checkpoint interventions; instant memory retains the 64-step input window. These are not retrained ablations.

![Joint error objectives without hiding tradeoffs; no significance interpretation of marker separation.](assets/phase9/07_metric_tradeoffs.png)

Joint error objectives without hiding tradeoffs; no significance interpretation of marker separation.

![Relative 144-sample phase at the stated ten-minute frequency; not asserted civil time or timezone.](assets/phase9/08_cycle_phase_error.png)

Relative 144-sample phase at the stated ten-minute frequency; not asserted civil time or timezone.

![Fixed plant indices 0, 68, 136 and first 720 test origins; displayed seed-average predictions are not used for primary scoring.](assets/phase9/09_prediction_examples.png)

Fixed plant indices 0, 68, 136 and first 720 test origins; displayed seed-average predictions are not used for primary scoring.

![Complete early grid, both survivors and all full-data seeds; full-data performance of pruned candidates is unknown.](assets/phase9/10_screening_decisions.png)

Complete early grid, both survivors and all full-data seeds; full-data performance of pruned candidates is unknown.

![Distribution over every test origin/channel; seed-average absolute losses, not errors of averaged predictions.](assets/phase9/11_error_tails.png)

Distribution over every test origin/channel; seed-average absolute losses, not errors of averaged predictions.

![Own jobs use CPU, baselines CUDA. Checkpoint sizes include frozen reference and optimizer state; parameter counts exclude frozen buffers.](assets/phase9/12_execution_accounting.png)

Own jobs use CPU, baselines CUDA. Checkpoint sizes include frozen reference and optimizer state; parameter counts exclude frozen buffers.

![The deterministic memory identity and forecast perturbation bound are checked on validation inputs; zeros use a 1e-14 display floor.](assets/phase9/13_replay_diagnostics.png)

The deterministic memory identity and forecast perturbation bound are checked on validation inputs; zeros use a 1e-14 display floor.

