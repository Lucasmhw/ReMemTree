# Stage 3 Results: Dataset-Specific Post-Test Exploration

The fixed full-memory model has lower mean MSE than all five historical supervised baselines on **5 of 6 tasks**, and lower mean MAE on **3 of 6**. Both metrics improve together on **ETTh1, Exchange Rate, and ECB FX8**. This does **not** meet the goal of improving both metrics on every dataset: ILI is worse on both, while Weather and ETTh2 improve MSE but not MAE relative to the strongest baseline for each metric.

These are **post-test exploratory results**. All six task test sets had already been examined in earlier stages. Stage 3 fixed its four candidates and validation rule before new training, then froze all selections before its test runs, but that does not restore independent confirmation. This is not an equal-budget architecture comparison or a SOTA claim. Negative results are retained.

## Completed scope and metric definition

- **36 new training runs:** six tasks × (four first-seed candidates + two additional seeds for the validation-selected candidate).
- **54 new test evaluations:** six tasks × three seed labels × `full_retain`, `base`, and `persistence_raw`.
- **150 comparison records:** 54 new evaluations + 90 historical supervised-baseline evaluations + 6 fixed Chronos-2 evaluations.
- The comparison manifest records actual source-target verification and exact independent checkpoint-reload checks for all 150 evaluations. This overview separately recomputes the CSV statistics; it does not represent another execution of training or all archived predictions.

All scores below use coordinate MSE/MAE against **training-standardized, unclipped ground truth**, not bounded training targets. Lower is better. The task is a direct multivariate target at `t+D`, with `D=4`, rather than a loss over a four-step trajectory. The main method was fixed as `DatasetRefined/full_retain`; the report does not choose the best test-time execution policy.

## Comparison with the five supervised baselines

The fixed official TSLib adapter baselines are DLinear, PatchTST, iTransformer, TSMixer, and TimeMixer; these are not claims to reproduce each paper's complete benchmark protocol. Improvement is `100 × (1 − new mean / reference mean)`: positive means lower error; negative means higher error. The lowest-MSE and lowest-MAE baseline are descriptive metric-wise references and may differ. They do not form a deployable model chosen on test data.

| Task, D=4 | Full memory MSE ± SD | Full memory MAE ± SD | Lowest baseline MSE | MSE improvement | Lowest baseline MAE | MAE improvement |
|---|---|---|---|---|---|---|
| etth1 | 0.298456471 ± 0.001943093 | 0.366507303 ± 0.001668969 | PatchTST | +8.161131% | PatchTST | +2.445894% |
| exchange_rate | 0.010308465 ± 0.000394237 | 0.064575617 ± 0.002066090 | TimeMixer | +42.613642% | PatchTST | +18.986302% |
| illness | 1.758816802 ± 0.009558255 | 0.794105494 ± 0.002959357 | TimeMixer | -31.747915% | TimeMixer | -16.467154% |
| ecb_fx8 | 0.012833065 ± 0.000088151 | 0.079202645 ± 0.000650407 | TimeMixer | +97.450742% | TimeMixer | +74.598088% |
| weather_clean | 0.076116295 ± 0.000517863 | 0.116823498 ± 0.001956754 | PatchTST | +3.447166% | PatchTST | -15.385159% |
| etth2 | 0.083155262 ± 0.000890405 | 0.198290462 ± 0.001541314 | PatchTST | +2.364045% | PatchTST | -0.224096% |

The displayed SD is sample standard deviation across three neural training seeds, not a confidence interval or a significance result. The first seed also participated in validation selection, unlike the two later repetitions; the three results do not have identical selection histories. Matching numerical seed labels across different methods does not establish paired randomization or justify a paired-method significance claim.

## What the memory correction itself contributes

`base` disables the correction branch of the **same selected checkpoint**. It is not a separately test-selected model. Base and raw-persistence predictions are identical across the three recorded seed labels, so they have no estimated independent-training SD. Chronos uses one fixed pretrained run and likewise has no seed SD.

Each cell below is **MSE improvement / MAE improvement** of full memory against the named reference. All six tasks and all negative values remain visible.

| Task | Vs reference only: MSE / MAE | Vs raw persistence: MSE / MAE | Vs Chronos-2 native512: MSE / MAE |
|---|---|---|---|
| etth1 | +0.201427% / -0.162759% | +71.644003% / +44.430227% | -25.426990% / -24.409294% |
| exchange_rate | -2.112878% / -1.898277% | -11.519089% / -9.819948% | -15.460578% / -7.333120% |
| illness | +0.287298% / +0.516569% | -13.137524% / -9.007315% | -66.762402% / -43.562995% |
| ecb_fx8 | -0.789615% / -0.654596% | -5.883311% / -5.137456% | -0.856615% / -2.424157% |
| weather_clean | -0.748716% / -1.974491% | +20.379458% / -15.063701% | +9.988590% / -31.857208% |
| etth2 | +0.129622% / +0.282233% | +40.098167% / +22.917615% | -12.908207% / -13.525376% |

Full memory improves both mean metrics over its own reference only on **ILI and ETTh2**, with small gains. It worsens both means on Exchange Rate, ECB FX8, and Weather; ETTh1's small MSE improvement accompanies a small MAE deterioration. Only **6 of 18** same-checkpoint, per-seed full/base comparisons improve both metrics. In Weather, adding the correction worsens both metrics for all three seeds. The large historical-baseline margins therefore cannot be attributed to the tree-memory correction alone.

Raw persistence remains better on both metrics for Exchange Rate, ILI, and ECB FX8. Full memory does not improve both metrics over Chronos-2 on any task: Chronos is lower on both for five tasks; Weather has lower full-memory MSE but higher full-memory MAE.

## Protocol and attribution limits

For the original five tasks, historical supervised baselines use lookback 32, clip 3, two learning-rate candidates, 300 steps per run, and bounded-scale validation selection. The new selected models use lookback 64/clip 6 on four of those tasks; ILI retains 32/3. Stage 3 searches four reference/loss combinations and uses a two-metric validation rule. Historical configuration searches and the additional development already spent are not erased by comparing the same final target. ECB FX8's very large baseline margin is especially not an isolated architecture effect: the input/clip protocol differs, and its reference alone is better than its full-memory model.

ETTh2 is closer in lookback 64, clip 6, 1000 steps, and four candidates per search. However, baseline candidates vary learning rate and select by validation MSE; the new candidates vary reference/loss and select by normalized maximum MSE/MAE, with additional prior development. Equal step counts do not establish equal total compute or equal selection procedures.

The official Chronos-2 `native_raw512` comparison has external pretraining, up to 512 raw historical observations, and a fixed median point forecast. Its pretraining-data overlap is unresolved. It is an informative separate protocol, not an equal-information or equal-training-budget opponent.

**Controller resource efficiency was not remeasured in this stage.** The three evaluated policies do not include adaptive structure selection or uniform replay. These prediction scores cannot establish a new adaptive-controller cost advantage, nor do they overturn earlier complete-ledger negative results. The current interpretation does not rank bounded total objectives across different input clips.

## Evidence and reproduction

See [the frozen stage-3 protocol](docs/DATASET_REFINEMENT_PROTOCOL.md), [the reproduction guide](docs/DATASET_REFINEMENT_REPRODUCTION.md), and [the detailed interpretation](reports/DATASET_INTERPRETATION.md). The archived `reports/dataset_comparison/` directory contains `run_metrics.csv`, `aggregate_metrics.csv`, `improvement_percentages.csv`, `best_supervised_by_metric.csv`, and their source/output hash manifest. All 150 records contribute; none are excluded by result quality. `reports/local_dataset_delivery_verification.json` additionally records successful local checks of all 36 training jobs and all 150 evaluation artifacts against source data and saved reload evidence; it is not a new local prediction run.

The outcome is a useful but limited exploratory result: several task-level margins over the fixed historical supervised baselines, incomplete dual-metric coverage, weak and inconsistent added benefit from memory correction, and strong unresolved simple/foundation-model competitors. An untouched task or future period is required for new independent confirmation; these tests must not be relabeled as independent after further tuning.
