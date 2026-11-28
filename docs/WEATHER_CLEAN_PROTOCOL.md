# Weather Cleaning Extension: Separate Data Version, Supervision Masks, and Comparison Boundaries

This extension follows the user's explicit request to ignore 81 values exactly equal to `-9999` in Weather. It is based on a read-only data-quality audit, **not on forecasting test scores used to decide whether to clean data or select a model**. Original `weather` data, configurations, checkpoints, logs, and predictions are retained. The new version is consistently named `weather_clean`; it neither overwrites original files nor relabels old scores as cleaned results.

All 81 values found by the audit occur in the training segment; neither validation nor test contains them. The original snapshot also contains duplicate training timestamps and irregular time intervals. We have not obtained primary documentation sufficient to establish the official meaning of `-9999` in this mirror. The precise statement is therefore “treat these values as missing observations under the user-specified rule,” not that they have all been confirmed as the weather station's official missing-value code. See the original [data_quality_audit.json](../reports/data_quality_audit.json).

## 1. Identity of the original and cleaned versions

| Item | Original snapshot `weather` | New derived version `weather_clean` |
|---|---|---|
| Data file | `data/weather.csv`, preserved unchanged | `data/weather_clean.csv`, generated separately |
| Exact value -9999 | Retained in original numeric records | Treated as missing; excluded from training-scale estimation and supervised labels |
| Time rows/variable order | Original order | Same order; all rows, duplicate timestamps, and time intervals retained |
| Normalization | Statistics of the original snapshot's training segment | Recomputed per variable using only genuinely observed training values |
| Training labels | Original protocol | Original observation-availability mask applied |
| Validation/test labels in original units | Original ground truth | Identical to the original snapshot; this evaluation protocol rejects missing labels |
| Result identity | Original-snapshot results retained as historical records | Separate cleaning extension; no reuse of old trained weights or scores |

Matching is exactly `value == -9999`, not “all negative values” or a threshold selected after the fact. The program does not remove entire rows containing this value, because doing so would alter time intervals, split boundaries, and forecast labels. This extension also does not repair duplicate timestamps, insert missing times, resample frequency, sort, or deduplicate. It applies only the explicitly declared missing-value rule.

`weather_clean.source.json` records the original Weather content hash, derived-data hash, and missing-value statistics. Training/evaluation `data_manifest.json` separately records `missing_label_policy=mask_original_missing`, missing/observed coordinate counts by segment, and `mask_sha256`. An identical filename does not establish an identical version: original data, derived data, observation masks, and scales must all be checked.

The generated snapshot retains all 52,696 rows. Its derived SHA256 is `76d3d74b2ab2c213681b078182d8699cb5cb0dc44ddf13760496dc86bc4f9731`; the original-data SHA256 is `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`. The 81 missing coordinates comprise 1 in `wv`, 30 in `max. PAR`, and 50 in `OT`, all in training. Split boundaries remain `[0, 36887, 42156, 52696]`, with each right endpoint excluded from its segment. These are data-derivation checks, not a claim that model experiments are complete.

## 2. Input imputation and true labels must remain separate

An “observation mask” is a Boolean array: `true` means that a genuine supervised observation is available for that time row and variable; `false` means that the position is considered missing under the rule. In code it is accessible as `Segment.label_mask`, with shape `[number of time rows, number of variables]`; `observed_mask` is an alias. The mask is determined before input imputation. Imputation must not turn `false` back into `true`.

Processing order:

1. In the original row order, mark exact `-9999` values as missing and construct the observation mask. Preserve time rows and columns.
2. Preserve the existing training/validation/test row boundaries. Estimate each variable's mean and standard deviation using only training values whose mask is true. Do not include -9999, forward-filled values, or validation/test values in these statistics.
3. Apply causal forward filling for model inputs: each missing position uses only the most recent valid observation before it. If none has ever appeared, use a fixed 0 in original units. The current real snapshot has no such initial missing positions, so this fixed-0 branch is not exercised. Do not use a later valid value, bidirectional interpolation, or any backward fill from the future.
4. Standardize inputs with the training scales from step 2, then apply the chosen model protocol's clip and scaling. A fixed 0 in original units need not become 0 after standardization. Do not confuse a missing-value initial constant with left zero-padding of a standardized input window.
5. The model still predicts the label `D` rows after origin `t`, where `D` is the lead. Training supervision must read `label_mask[t+D]`, not incorrectly use `label_mask[t]`. Model states and windows still reset under the original segment rules.

`Segment.raw` and `Segment.y` contain imputed carrier values to keep numeric inputs complete. **A numeric entry in an array does not establish that a true training label exists there.** Carrier values at false-mask positions may help construct causal inputs, but must not enter reference-regression fitting or supervised error.

The real snapshot has no missing validation/test labels, so evaluation still uses complete multivariate target vectors. The loader explicitly rejects missing validation or test labels for `weather_clean`. This extension introduces no rule redefining main metrics under arbitrarily missing test labels.

## 3. How the three training computations use masks

The following formulas describe training only. Complete-target evaluation after freezing the model retains its original definition. Symbols are defined first:

- `p` is the number of target variables.
- `S` is the set of segment/time positions actually scored in the current batch; warmup positions do not belong to this set.
- `s` denotes one target vector in `S`, and `j` denotes its `j`-th variable.
- `m[s,j]` is the true-label mask: 1 for an observed label and 0 for a missing label.
- `q[s]` is the number of observed coordinates in that target vector, the sum of `m[s,j]` over all `j`.
- `y[s,j]` is the true label at an observed position on the training scale, and `prediction[s,j]` is the prediction on the same scale. The training scale retains the convention of standardization, the selected clip, and division by `sqrt(p)`.
- `A` is the set of scored vectors satisfying `q[s] > 0`, and `|A|` is its size.
- `theta` denotes free network parameters, `lambda2` is the explicit L2 regularization coefficient, and `||theta||²` is the sum of their squares.

### ReMemTree and FullBasis

For each vector with observed labels, sum errors only over observed coordinates, multiply by `p/q[s]`, and then average over valid vectors:

```text
supervised_loss = sum over s in A [
    (p / q[s]) * sum over j with m[s,j]=1 [(prediction[s,j] - y[s,j])²]
] / max(1, |A|)

total_training_loss = supervised_loss + lambda2 * ||theta||²
```

`p/q[s]` scales each vector's loss to the magnitude of the original sum of squared errors across all variables, preventing a vector from automatically receiving less weight merely because fewer coordinates are observed. When all coordinates are observed, `q[s]=p` and the formula reduces to the original supervised objective. It still uses only observed coordinates: **it does not reconstruct true labels or guarantee an unbiased estimate of complete-target risk when the missingness mechanism is unknown**.

Vectors with no observed coordinates are excluded from the averaging denominator. If an entire batch has no valid labels, the supervised term is a differentiable 0; the batch is not resampled and the optimizer step is not skipped. Nonzero L2 regularization can still act, and Adam's historical momentum can also change parameters. Such steps therefore cannot be described as “using true labels” or as guaranteed to leave parameters unchanged. Training summaries explicitly count these vectors and batches.

### Upstream supervised baselines

DLinear, PatchTST, iTransformer, TSMixer, and TimeMixer retain their network architectures, with the supervised term defined as MSE over valid coordinates:

```text
baseline_supervised_loss = sum over s,j with m[s,j]=1 [
    (prediction[s,j] - y[s,j])²
] / max(1, sum over s,j [m[s,j]])
```

The denominator is the total number of observed coordinates, not the number of valid vectors. Its normalization and numerical scale differ from the vector-squared-error objective above; both still have squared-error units, and loss values in the two types of training log must not be directly compared. This supervised term reduces exactly to the original coordinate MSE only when every coordinate is observed. Explicit `baseline_l2` handling retains the original convention.

### Reference ridge regression

Ridge regression for output `j` uses only training rows where that output's true label is observed. A missing label in another output does not discard this output's valid supervision. Outputs with identical missingness patterns can share one Gram-matrix computation and be solved with multiple right-hand sides. This reduces redundant computation without changing the valid rows, targets, or regularization definition for any output.

The `missing_label_training` object in checkpoints and training summaries records `missing_target_coordinates`, `all_missing_target_vectors`, `loss_normalization`, `all_missing_batch`, and `mask_alignment`; ReMemTree also records `ridge_normalization`. Training summaries additionally record the actually sampled `sampled_missing_target_coordinates`, `sampled_all_missing_target_vectors`, and `sampled_all_missing_batches`, distinguishing dataset-level missingness from missingness encountered in random training batches. `clipped_fraction_by_split` counts only observed values; `input_clipped_fraction_by_split` separately records the clipped fraction of imputed inputs.

## 4. Implications for theoretical claims

A training error with only some coordinates observed introduces a weighted inner product that varies with observation positions in output space. It generally does not automatically remain free of cross terms in the original fixed orthogonal basis. The complete-vector orthogonal loss decomposition must therefore not be directly applied to the masked training formulas.

Current online control and test evaluation still use fully observed targets, and the network remains frozen before deployment. If the execution-layer analysis depends only on bounded outputs of the frozen model, contractive updates, and complete-target squared error, its corresponding conclusions may be used after checking those assumptions. Adding a training mask does not establish a new system theorem for arbitrarily missing feedback. The `weather_clean` loader rejects missing validation/test labels precisely to keep this extension within a clearly defined training-preprocessing scope.

## 5. Separate reproduction commands

`weather_clean` is a distinct loader dataset name that automatically selects the observation-mask rules above; it needs no hidden switch. First derive the new file from the pinned original data:

```bash
python -m rememtree.data --datasets weather_clean --root data
```

This entry point reuses or obtains the pinned `weather` source before creating the new version. Original `weather.csv` must remain unchanged; its SHA256 must match before and after execution.

Four configurations preserve the original methods' searches and budgets under a separate cleaned-data identity. Original ReMemTree and the neural baselines are split into two suites executable by the existing runner so that appropriate devices can be selected separately. No new general-purpose model-override interface is introduced:

| Configuration | Methods and devices | Budget fixed in advance |
|---|---|---|
| [weather_clean_suite.yaml](../configs/weather_clean_suite.yaml) | Original ReMemTree; CPU | D=4, three training seeds, two learning rates for the first seed, 300 steps per run; original execution controls and three separate sensitivity settings retained |
| [weather_clean_baselines_suite.yaml](../configs/weather_clean_baselines_suite.yaml) | DLinear, PatchTST, iTransformer, TSMixer, TimeMixer; GPU | D=4, three training seeds, two learning rates for the first seed, 300 steps per run; no additional resource-sensitivity runs |
| [weather_clean_full_basis_suite.yaml](../configs/weather_clean_full_basis_suite.yaml) | FullBasis; CPU | Original four bundled candidates, D=4, three training seeds, 300 steps per run, selection by unclipped standardized validation MSE |
| [weather_clean_foundation_suite.yaml](../configs/weather_clean_foundation_suite.yaml) | Official Chronos-2; GPU | D=4, one inference seed, both fixed matched32/native_raw512 protocols retained, 0 task-training runs |

```bash
python scripts/run_suite.py --config configs/weather_clean_suite.yaml --output results/weather_clean/main
python scripts/run_suite.py --config configs/weather_clean_baselines_suite.yaml --output results/weather_clean/baselines
python scripts/run_suite.py --config configs/weather_clean_full_basis_suite.yaml --output results/weather_clean/full_basis
python scripts/run_foundation_suite.py --config configs/weather_clean_foundation_suite.yaml --output results/weather_clean/foundation --dependency-root third_party/foundation-deps-linux
```

The two supervised suites with two learning rates still total 24 training runs: 4 for original ReMemTree and 4 for each of five baselines, totaling 20. Each method first runs two first-seed candidates, reuses the winner, and then trains the other two seeds. Splitting by device does not add searches. The four-candidate FullBasis design requires another 6 training runs; Chronos performs no task training.

Cleaned-data original ReMemTree uses CPU, whereas the original version on the old snapshot used GPU. This change was based on prior debug-throughput observations, not test error. Hardware, numerical optimization paths, and measured time may also change. Old/new error differences therefore cannot be interpreted as the isolated causal effect of cleaning, and wall-clock differences cannot be directly attributed to algorithmic acceleration. The primary comparison is among all methods on the same explicitly defined cleaned-data task.

These are execution entry points, not completed results. Do not reuse old Weather checkpoints as new training results: training statistics, valid supervision positions, and numerical model-selection targets have changed. Chronos external weights remain fixed, but its matched-scale protocol must also be reevaluated using the new training statistics. The raw-context protocol cannot obtain complete evidence for the new version merely by copying an old directory.

Once all specified tasks are actually complete, summaries and execution-cost reports within the cleaned version can be generated separately:

```bash
python scripts/summarize_results.py --results results/weather_clean --output reports/weather_clean --comparison-scope forecast_task
python scripts/compare_execution_costs.py --results results/weather_clean --output reports/weather_clean/execution_costs
```

`forecast_task` permits the methods here to differ in input/clip settings, but still requires matching true labels, dates, training means/standard deviations, and data identity for the same `weather_clean` task. It does not permit mixing in old `weather`.

## 6. How to interpret old and new scores

Cleaning changes the recomputed mean and standard deviation. Even though validation/test ground truth in original units is entirely unchanged, the units of **standardized MSE** have changed. Do not directly compute percentage improvements between old Weather standardized MSE and weather_clean standardized MSE. Do not combine them as seeds of one task, entries in one ranking, or two independent pieces of cross-domain evidence.

If the versions are compared, create a separate **paired `raw_mse` table using the same dates, target indices, and per-variable ground truth in original units**, first verifying exact elementwise agreement of the raw targets. Raw MSE across variables is also affected by differing physical units, so display per-variable results. The difference describes a “pipeline change after the specified cleaning, refitting scales, retraining, and renewed validation selection,” not the causal effect of one isolated outlier-removal parameter.

The cleaned-version main performance table compares only methods fully trained/evaluated under its protocol. Original Weather scores are separately labeled historical original-snapshot records, retaining all failures and results. Do not selectively show whichever version is better or delete old data to hide differences. Duplicate training timestamps and irregular intervals still exist, so this version must not be described as having fully repaired all weather-data quality issues.

If the summary root contains all original and new tasks, the three presentation entry points `summarize_results.py`, `compare_execution_costs.py`, and `rememtree.plots` use explicit `--exclude-datasets weather` to remove the original snapshot from final main tables/figures while retaining `weather_clean`. Excluded dataset names, run counts, source-metric paths, hashes, and reasons are written to their respective manifests; `--exclusion-reason` can identify the current user-requested cleaning protocol. By default no data is excluded, and unknown exclusion names fail. Filtering does not rewrite `suite_role` or delete archives. Both tabular reports still verify excluded benchmark records file by file; `verify_artifacts.py` continues to check the complete archive. Plotting itself does not replace this verification. Section 5 uses `results/weather_clean`, which contains only the cleaned version, so those commands need no exclusion option.

## 7. Completion criteria

- The original-data content hash is unchanged, with separate provenance for the new data and mask; row count, timestamp order, column order, and split boundaries are unchanged.
- In the current snapshot, the 81 specified values are excluded only in training; validation/test has no new missingness, and only observed training values determine the scales.
- Causal filling does not alter the historical missingness mask; both training targets and masks align with `t+D`, and reference regression does not fit imputed pseudo-labels.
- Results enter a table only after training, validation selection, checkpoint saving, whole-test prediction, independent reload checks, and log archiving are complete.
- Old and new results are displayed separately without mixing standardized scales; any raw-MSE comparison separately verifies original-unit target and time alignment.

These conditions verify implementation of the protocol. They do not predict that cleaning must improve forecast error, or provide guarantees of clinical benefit, investment returns, or a conference publication tier.


## 7. Separate before/after cleaning report: compare per-variable original-unit errors only

After all evaluations are complete, run against the complete result root that retains the original archive:

```bash
python scripts/compare_weather_cleaning.py --results results --output reports/weather_cleaning
```

This entry point reads saved `weather` and `weather_clean` benchmark artifacts only. It does not train, predict, or alter existing artifacts, and it **does not exclude old Weather**, because the old archive is essential to this separate comparison. Each record first passes `verify_evaluation`; then the same loader and verified source CSV reconstruct forecast-origin dates. All origin/target indices, both types of dates, column order, and unclipped ground truth in original units must match elementwise. If an existing NPZ contains only target dates, origin dates are not guessed from them. Source data must be available; migrated paths continue to use `REMEMTREE_ARTIFACT_PATH_MAP`.

Expected seeds default to `20261127 20261128 20261129`. For every method, per-variable MSE, MAE, and “new minus old” differences are retained for all common seeds, without dropping seeds based on their error. **Method-level averages are reported only when both sides contain exactly the complete expected seed set.** Missing or extra seeds leave only per-seed records with explicit missing/extra lists; no partial-seed average is produced. Use `--expected-seeds` only for a separately predeclared set, not to select favorable seeds after the fact merely to obtain an average. A separate single-seed report for a zero-shot method must state that it is fixed-weight inference with no new independent training repetitions.

Outputs include:

- `weather_cleaning_per_variable.csv`: original/new MSE and MAE for each method, seed, and variable, and their differences.
- `weather_cleaning_aggregate.csv`: per-variable means and standard deviations of paired differences only for complete expected-seed groups; standard deviation is not a confidence interval.
- `weather_cleaning_pairs.csv`: all paired and unpaired entries, original/new checkpoints, protocol differences, and overall `raw_mse/raw_mae` retained for auditing only.
- `weather_cleaning_report.json` and `WEATHER_CLEANING.md`: complete provenance and hashes, missing coverage for every method, differences in training device/window/clip/selection metric, original/new training scales, and interpretation limits.

MSE has units equal to the square of that variable's original units; MAE uses its original units. Different variables may have different physical units, so overall `raw_mse/raw_mae` is retained only as a mixed-unit audit value. Do not compute a universal overall improvement percentage or aggregate variables into a benefit with a supposedly common physical meaning. Old/new standardized MSE and bounded total objectives are not used to compare changes in this report. If original TimeMixer, FullBasis, or other methods have no completed original-Weather evaluation, the report explicitly marks them unpairable; old scores must not be copied or inferred.

This report describes the end-to-end pipeline change jointly produced by missing-value handling, refitting training scales, retraining, renewed validation selection, and possibly different devices/configurations. Even a reduction in one variable's error does not establish the isolated causal effect of cleaning or universal generalization. Synthetic-fixture tests for the new script verify audit and statistical logic; they are not actual Weather results.
