# Phase-four results: completed evidence and limitations

The frozen primary method has lower three-seed mean MSE than all five supervised baselines on **3 of 6 tasks**, lower MAE on **2 of 6**, and lower values for both metrics on **ECB FX8 and ETTh2**. It does not meet the goal of improving every dataset and metric. Weather improves MSE by 0.451% against TimeMixer but worsens MAE by 14.556%. ETTh1, ExchangeRate and ILI lose both metrics to the respective strongest baseline means.

Calibration often helps its own trained parent, but this does not establish a general memory benefit. Across the fixed primary arms, calibration improves both metrics against the same full parent in 13/18 seed records; calibrated memory improves both metrics over its own reference-only prediction in only 7/18. The complete negative results remain reported below.

This report uses the frozen first-seed primary selection and every declared completed record. It preserves earlier phase-three results under their original identities. No result below caused retraining, new hyperparameter selection or a different test execution policy.

## 1. Completion, identity and evidence scope

| Completed artifact category | Count |
|---|---|
| Own-model optimizer trainings | 36 |
| Baseline optimizer trainings | 180 |
| Total optimizer trainings | 216 |
| Derived calibrated checkpoints (separate validation fits/transfers) | 36 |
| Own-model / attribution test records | 126 |
| Selected baseline test records | 90 |
| Total new test records | 216 |
| Distinct dataset/method aggregates | 72 |
| Primary aliases of existing records (no additional evaluations) | 18 |
| New figure types, each in PNG and PDF | 6 |

The 126 own/attribution evaluations are six datasets × three seeds × seven records: Control/full, Control/calibrated, Control/base, Refined/full, Refined/calibrated, Refined/base and raw persistence. The 90 baseline evaluations are six datasets × five methods × three seeds. The six primary aggregate rows alias existing calibrated rows and do not add evaluations. Historical Chronos results are outside these counts.

The evaluation completion binds the native source/prediction-array verification report. The native delivery audit additionally verifies all 216 training-artifact sets by hash, all 36 parent/child relationships and the complete six-figure manifest. It performs no new inference or training attestation: the separate evaluation records carry the saved-checkpoint reload evidence. The publication aggregation authenticated all 287 files in the review subset and independently recomputed 72 means/sample SD from the 216 metric JSONs; that subset contains no weights or raw inference arrays. These are complementary checks with different scopes.

The restored Windows copy also passed the [portable delivery audit](../reports/local_calibration_delivery_verification.json): all 216 training artifact sets, 36 derived checkpoints, 216 test records and six figure types matched their frozen identities, with 740,664 held-out prediction records checked against the source data. All 121 frozen implementation/configuration/test files and the protocol match the server bytes. This audit verifies existing evidence; it is not another local inference run. The [software validation report](../reports/calibration_software_validation.json) records 592 passing Windows tests, three explicitly documented skips and 24 passing subtests, plus the server checks.

| Immutable identity | SHA256 |
|---|---|
| Frozen `docs/CALIBRATION_PROTOCOL.md` | `3f8c231a18197aba3d62317e9315e2ab7669dad40bcb6e48cd25b20d625ba6b8` |
| `results/calibration_evaluation/pretest_freeze.json` | `5e2b2a5e8cbdebc9881074ef1b4da230c748bebbd248f4d9c7a4bababc4c87a9` |
| `results/calibration_evaluation/calibration_evaluation_complete.json` | `8a5f34ebc9a8ed1b3e996e762cfb1b00befb5ec7c800aee4460e226b1fad17d1` |
| Completion-bound `artifact_verification.json` | `3b447ac0d29636de3d948891544831e0e8bbb5d79144f748bcdf5b42351076ea` |
| Native `reports/server_calibration_delivery_verification.json` | `220cd284ac7fb5789cc2066757e81e723deaae7caa0b56cc0c8f6bedbf72f19c` |
| `figures/calibration/figure_manifest.json` | `50e1faf3b38d28dcb0ab17f246cdb95174ee750e82b42e97c903ff4ecd69a953` |

The complete result archive is `ReMemTree-calibration-artifacts.tar.gz`, **773,558,668 bytes**, SHA256 `03772bfd1f4d3a7682647e07408c33f48201a7291263ebccecd5c7c1146a7d5e`. It is retained under local `work/server_ops/` and server `/root/autodl-tmp/`, with archived content extracted into the restored `ReMemTree-calibration` project. This archive precedes the final publication interpretation and local delivery audit; those are separate Git/source-snapshot supplements, not retrospectively claimed contents of that archive. The final `phase4_source_exact.tar.gz` and its `.manifest.json` have their separately captured identity in the [archive guide](EXPERIMENT_ARCHIVES.md).

## 2. Frozen primary policy and actual input matching

The primary method is the calibrated arm fixed by first-seed validation: Refined on ETTh1, ExchangeRate, ILI, ECB FX8 and Weather; Control on ETTh2. The rule selects Refined only when its first-seed validation MSE and MAE are both no worse than Control and at least one is strictly better. One choice applies to all three seeds and both metrics. It is never reselected from test performance. Seeds are 20261130, 20261201 and 20261202.

Control inherits the selected phase-three configuration. Refined changes the ridge reference's penalty strength and persistence-prior center, plus the history length where selected. The history window feeds both the reference and shared nonlinear encoder, so those cases are not reference-only interventions. Both arms are retrained. Each arm's first seed fits gains in [0,1] on validation after selecting its trained parent; its other two seeds copy that exact vector without refitting or a validation-dependent fallback.

| Dataset | Primary arm | Primary lookback / clip | Control lookback / ridge / prior | Refined lookback / ridge / prior | Own loss | Steps / validation interval |
|---|---|---|---|---|---|---|
| ETTh1 | Refined | 64 / 6 | 64 / 1.0 / 0 | 64 / 1.0 / 0.5 | mse | 300 / 25 |
| ExchangeRate | Refined | 32 / 6 | 64 / 1.0 / 1 | 32 / 10.0 / 1 | mixed_mse_mae | 300 / 25 |
| ILI | Refined | 16 / 3 | 32 / 0.1 / 1 | 16 / 0.01 / 0.5 | mse | 300 / 25 |
| ECB FX8 | Refined | 128 / 6 | 64 / 1.0 / 1 | 128 / 100.0 / 1 | mse | 300 / 25 |
| Weather (clean) | Refined | 32 / 6 | 64 / 1.0 / 1 | 32 / 10.0 / 1 | mse | 300 / 25 |
| ETTh2 | Control | 64 / 6 | 64 / 1.0 / 1 | 64 / 0.1 / 1 | mixed_mse_mae | 1000 / 50 |

Here lookback is the number of currently supplied observations, clip is the standardized-value clipping threshold, ridge is the positive reference penalty strength, and prior is the scale of the persistence-centered penalty. A folded prior changes the penalty center within the same linear hypothesis class and deployment matrix multiplication. Each comparison is trained from its own declared configuration; it is not an after-the-fact interpolation of test predictions.

The five pinned-source adapters are DLinear, PatchTST, iTransformer, TSMixer and TimeMixer. Each receives the primary arm's current history window, training-only scaler, clipping threshold, dataset snapshot, variable order, targets, horizon and missing-label mask. Each method/dataset has four first-seed learning rates (0.0001, 0.0003, 0.001, 0.003), then two repeats at the validation-selected rate. Checkpoints and learning rates use the same fixed-source minimax validation selector as the own model; earliest exact ties remain selected.

Input matching does not mean equal effective historical context. ReMemTree's retained recurrent state can carry information from older observed windows within the current split; the feedforward baseline adapters use the finite input window. State is reset at split boundaries. The ridge reference also fits the full training-label segment. Matched optimizer steps and 256 scored vectors per step therefore do not equalize total data use, historical search, capacity, objectives or computation. Baselines train with MSE; the own-model configurations retain the mixed MSE/MAE objective on ExchangeRate and ETTh2. This is the declared direct-vector protocol, not every original paper's training recipe.

The fixed minimax checkpoint score is `max(validation_MSE / a, validation_MAE / b)`, where `a > 0` and `b > 0` are the archived source-validation MSE and MAE normalizers for that dataset. Every scheduled checkpoint is scored on the same unclipped standardized scale. This balances normalized errors for selection; it does not guarantee simultaneous test improvement. Baselines use batch size 256; the own model scores 16 sequences × 16 target vectors per optimizer step. Exact configurations, validation trials and selected checkpoints remain archived.

Both `full` and `calibrated` accuracy variants execute `full_retain`: all directional states remain resident. This phase contains no new adaptive-controller or uniform-replay experiment. Zero gains suppress readout contributions without deleting state or establishing a storage/runtime saving.

All six test sets were already observed in earlier phases. Validation guided reference/window development, checkpoints, gains and primary-arm selection. The global freeze precedes the new fourth-phase test predictions, which prevents within-phase test selection but does not make this independent confirmation. These are development results, not a SOTA claim.

## 3. Exact error and aggregation definitions

Let `d` identify a dataset, `p_d` its number of target variables, and `n_d` its scored test origins. The lead is `D = 4`. Let `i` identify one origin and `j` one variable. Let `y_raw[d,i,j]` be the observed raw target at that origin plus D. Let `mu[d,j]` and `sigma[d,j]` be the training-only mean and standard deviation. The unclipped standardized truth is `z[d,i,j] = (y_raw[d,i,j] - mu[d,j]) / sigma[d,j]`.

Let `m` denote a method or fixed variant and `s` a seed. Its prediction on that scale is `z_hat[d,m,s,i,j]`. The saved primary errors are:

```text
MSE[d,m,s] = sum over i,j of (z_hat[d,m,s,i,j] - z[d,i,j])^2 / (n_d * p_d)
MAE[d,m,s] = sum over i,j of abs(z_hat[d,m,s,i,j] - z[d,i,j]) / (n_d * p_d)
```

They are neither clipped-target training errors nor raw-unit errors nor the controller's bounded objective. The source audit checks dates, indices, column order, true labels and standardized scales. All held-out target cells are observed. Weather's 81 training sentinels are handled by its missing-label mask rather than fitted as values. Split beginnings use the declared zero-padding/state-reset policy; scored test origins number the test-row count minus D, independent of the chosen lookback.

| Dataset | Target variables | Scored test origins per record |
|---|---|---|
| ETTh1 | 7 | 3480 |
| ExchangeRate | 8 | 1514 |
| ILI | 7 | 190 |
| ECB FX8 | 8 | 1374 |
| Weather (clean) | 21 | 10536 |
| ETTh2 | 7 | 3480 |

For either metric let `E_s` be its value for seed `s` on a fixed dataset/method. The displayed mean is `(E_1 + E_2 + E_3) / 3`, and sample SD is `sqrt(sum_s (E_s - mean)^2 / 2)`. The first seed also participates in hyperparameter/gain/arm selection, so the three seeds have different selection histories. All reuse validation for checkpoint selection. Equal seed numbers across methods do not imply paired randomization, and forecast origins are not independent trials. This report does not pool errors across differently scaled datasets or assert significance from three seeds.

## 4. Primary supervised comparison

Errors are for the single multivariate observation at time `t + 4`, given observed inputs through `t`; this is not a four-step output trajectory. MSE and MAE use unclipped truths standardized with training-only means and standard deviations. Means use all three fixed seed records; SD is the sample standard deviation over those records. It is not a confidence interval over future periods.

For candidate error `P` and comparison error `B > 0`, signed improvement is `100 × (1 − P/B)`. Positive means lower error; negative means deterioration. Tables use the ratio of three-seed means, not a mean of seed percentages. The strongest baseline is the smallest three-seed mean among the five methods, separately for MSE and MAE. This post-hoc descriptive lower envelope is not a deployable method selected on test labels. Counts use full stored precision, not printed rounding. There is no pooled cross-dataset error or significance claim.

| Dataset, D=4 | Frozen primary | Primary MSE ± SD | Primary MAE ± SD | Lowest baseline MSE | MSE gain % | Lowest baseline MAE | MAE gain % |
|---|---|---|---|---|---|---|---|
| ETTh1 | Refined | 0.296590221 ± 0.000877563 | 0.364467890 ± 0.001082403 | TimeMixer: 0.286407880 | -3.555 | PatchTST: 0.350154829 | -4.088 |
| ExchangeRate | Refined | 0.009985208 ± 0.000176578 | 0.062761097 ± 0.000561275 | DLinear: 0.009400365 | -6.221 | DLinear: 0.060245863 | -4.175 |
| ILI | Refined | 1.881600141 ± 0.012823486 | 0.826157432 ± 0.002254224 | iTransformer: 1.590051535 | -18.336 | iTransformer: 0.715472003 | -15.470 |
| ECB FX8 | Refined | 0.012222016 ± 0.000045060 | 0.076263907 ± 0.000231661 | DLinear: 0.012716636 | +3.890 | DLinear: 0.077390127 | +1.455 |
| Weather (clean) | Refined | 0.077477531 ± 0.000064654 | 0.115650874 ± 0.000326246 | TimeMixer: 0.077828507 | +0.451 | TimeMixer: 0.100955811 | -14.556 |
| ETTh2 | Control | 0.083482001 ± 0.000267938 | 0.198815238 ± 0.000418013 | PatchTST: 0.085600492 | +2.475 | PatchTST: 0.199170000 | +0.178 |

| Mean-level descriptive comparison | Count / denominator |
|---|---|
| Primary MSE strictly below every baseline | 3 / 6 datasets |
| Primary MAE strictly below every baseline | 2 / 6 datasets |
| Both conditions on the same dataset | 2 / 6 datasets |
| Primary beats a fixed baseline on both metrics | 17 / 30 dataset/baseline pairs |
| Primary loses to a fixed baseline on both metrics | 9 / 30 dataset/baseline pairs |
| One metric improves and the other worsens | 4 / 30 dataset/baseline pairs |
| Any exact-tie category | 0 / 30 dataset/baseline pairs |

There are 30 dataset/baseline mean pairs and 60 individual metric cells. Primary improves 21/30 MSE cells and 17/30 MAE cells. These are descriptive counts, not 30 or 60 independent datasets. All 30 pairs follow, with negative entries retained. All sample SDs use three seeds and all counts precede rounding.

| Dataset | Baseline | Baseline MSE ± SD | Baseline MAE ± SD | Primary MSE / MAE gain % | Pair outcome |
|---|---|---|---|---|---|
| ETTh1 | DLinear | 0.312574066 ± 0.000469192 | 0.367485218 ± 0.000325983 | +5.11362 / +0.82107 | both better |
| ETTh1 | PatchTST | 0.286819270 ± 0.004703804 | 0.350154829 ± 0.004779980 | -3.40666 / -4.08764 | both worse |
| ETTh1 | iTransformer | 0.293568732 ± 0.003484380 | 0.358629375 ± 0.002764825 | -1.02923 / -1.62801 | both worse |
| ETTh1 | TSMixer | 0.288006552 ± 0.009750513 | 0.360704914 ± 0.009972516 | -2.98037 / -1.04323 | both worse |
| ETTh1 | TimeMixer | 0.286407880 ± 0.001751998 | 0.351582643 ± 0.003354442 | -3.55519 / -3.66493 | both worse |
| ExchangeRate | DLinear | 0.009400365 ± 0.000111045 | 0.060245863 ± 0.000319497 | -6.22149 / -4.17495 | both worse |
| ExchangeRate | PatchTST | 0.009602342 ± 0.000224773 | 0.060903527 ± 0.000489095 | -3.98721 / -3.05002 | both worse |
| ExchangeRate | iTransformer | 0.010280099 ± 0.000080842 | 0.062906672 ± 0.000233165 | +2.86857 / +0.23141 | both better |
| ExchangeRate | TSMixer | 0.055892678 ± 0.015515952 | 0.175806829 ± 0.030716152 | +82.13503 / +64.30110 | both better |
| ExchangeRate | TimeMixer | 0.010112259 ± 0.000430677 | 0.062581365 ± 0.000975450 | +1.25640 / -0.28720 | tradeoff |
| ILI | DLinear | 2.129015473 ± 0.034306421 | 0.885462363 ± 0.010375641 | +11.62111 / +6.69762 | both better |
| ILI | PatchTST | 1.630103278 ± 0.073630454 | 0.723462143 ± 0.019580468 | -15.42828 / -14.19498 | both worse |
| ILI | iTransformer | 1.590051535 ± 0.088453305 | 0.715472003 ± 0.008335865 | -18.33580 / -15.47027 | both worse |
| ILI | TSMixer | 2.684305668 ± 0.328021160 | 1.006733771 ± 0.092002213 | +29.90366 / +17.93685 | both better |
| ILI | TimeMixer | 1.680098769 ± 0.029988488 | 0.748949458 ± 0.007523272 | -11.99342 / -10.30884 | both worse |
| ECB FX8 | DLinear | 0.012716636 ± 0.000332698 | 0.077390127 ± 0.000916634 | +3.88955 / +1.45525 | both better |
| ECB FX8 | PatchTST | 0.014036185 ± 0.000520342 | 0.080224027 ± 0.001822539 | +12.92494 / +4.93633 | both better |
| ECB FX8 | iTransformer | 0.016346571 ± 0.000216805 | 0.085213273 ± 0.000427265 | +25.23193 / +10.50231 | both better |
| ECB FX8 | TSMixer | 0.073571349 ± 0.011946384 | 0.216533346 ± 0.020134225 | +83.38753 / +64.77960 | both better |
| ECB FX8 | TimeMixer | 0.013014840 ± 0.000256857 | 0.078778037 ± 0.000494778 | +6.09169 / +3.19141 | both better |
| Weather (clean) | DLinear | 0.084394166 ± 0.000310665 | 0.117517340 ± 0.003645231 | +8.19563 / +1.58825 | both better |
| Weather (clean) | PatchTST | 0.080401106 ± 0.001770864 | 0.102217555 ± 0.000494237 | +3.63624 / -13.14189 | tradeoff |
| Weather (clean) | iTransformer | 0.080941019 ± 0.000544387 | 0.101608189 ± 0.000502755 | +4.27903 / -13.82043 | tradeoff |
| Weather (clean) | TSMixer | 0.078236772 ± 0.000878924 | 0.122446839 ± 0.003542442 | +0.97044 / +5.55014 | both better |
| Weather (clean) | TimeMixer | 0.077828507 ± 0.000499182 | 0.100955811 ± 0.000615982 | +0.45096 / -14.55594 | tradeoff |
| ETTh2 | DLinear | 0.089576781 ± 0.000177983 | 0.205363694 ± 0.000144824 | +6.80397 / +3.18871 | both better |
| ETTh2 | PatchTST | 0.085600492 ± 0.000264091 | 0.199170000 ± 0.000503339 | +2.47486 / +0.17812 | both better |
| ETTh2 | iTransformer | 0.088635478 ± 0.000642503 | 0.203537550 ± 0.001086507 | +5.81424 / +2.32012 | both better |
| ETTh2 | TSMixer | 0.089352140 ± 0.000575307 | 0.206477558 ± 0.000512966 | +6.56967 / +3.71097 | both better |
| ETTh2 | TimeMixer | 0.087744073 ± 0.000700475 | 0.201924797 ± 0.000877252 | +4.85739 / +1.53996 | both better |

The [72-row aggregate table](../reports/calibration_results/all_method_summary.csv) also includes all own variants and persistence. The [216-row seed table](../reports/calibration_results/seed_metrics.csv) retains every individual error. No older, weaker baseline is substituted for the declared fourth-phase comparator.

## 5. Same-parent attribution and every calibration regression

Here `full` is the selected uncalibrated parent under full retention, `calibrated` is the same parent plus frozen post-readout gains, and `base` disables that parent's complete correction branch. Same-parent comparisons hold the trained parent fixed. They isolate attenuation of its output correction, not a retraining intervention.

At the three-seed mean level, calibration improves both metrics over full on five primary tasks; ILI slightly worsens both. Calibrated memory improves both means over base on ETTh1 and ILI, worsens both on ExchangeRate and ECB FX8, and trades off MSE against MAE on Weather and ETTh2. In particular, ECB FX8's supervised-baseline win cannot be attributed to memory: its reference alone has lower errors than the complete calibrated predictor. On ETTh2, the correction slightly improves MAE but worsens MSE relative to its reference.

Raw persistence predicts the last observed value. It beats the primary predictor on both metrics on ExchangeRate, ILI and ECB FX8, and on MAE on Weather. Primary prediction beats persistence on both metrics only on ETTh1 and ETTh2. Reference-only and persistence metric records repeat exactly across seed labels (zero empirical SD); they are not three independently fitted reference models.

| Dataset | Calibrated vs full: MSE / MAE gain % | Calibrated vs base: MSE / MAE gain % | Full vs base: MSE / MAE gain % | Calibrated vs raw persistence: MSE / MAE gain % |
|---|---|---|---|---|
| ETTh1 | +0.01072 / +0.02644 | +0.81616 / +0.31529 | +0.80553 / +0.28893 | +71.82131 / +44.73944 |
| ExchangeRate | +2.81167 / +2.04190 | -3.47435 / -2.90028 | -6.46787 / -5.04520 | -8.02203 / -6.73410 |
| ILI | -0.00444 / -0.00892 | +0.64888 / +0.81465 | +0.65329 / +0.82349 | -21.03568 / -13.40710 |
| ECB FX8 | +1.12464 / +1.00460 | -0.43338 / -0.55235 | -1.57574 / -1.57275 | -0.84166 / -1.23643 |
| Weather (clean) | +0.58270 / +1.81173 | +0.06456 / -0.24684 | -0.52117 / -2.09655 | +18.95555 / -13.90874 |
| ETTh2 | +0.19728 / +0.09028 | -0.26279 / +0.01833 | -0.46099 / -0.07202 | +39.86280 / +22.71362 |

The following table includes both arms rather than only the frozen primary. Each cell is a three-seed mean MSE / mean MAE; full sample SDs are in the aggregate CSV. A printed zero reference SD reflects repeated deterministic reference provenance, not three independent fitted reference estimators.

| Dataset | Arm | Full mean MSE / MAE | Calibrated mean MSE / MAE | Base mean MSE / MAE |
|---|---|---|---|---|
| ETTh1 | Control | 0.296893156 / 0.365467579 | 0.296710694 / 0.365174632 | 0.299058856 / 0.365911750 |
| ETTh1 | Refined (primary) | 0.296622024 / 0.364564266 | 0.296590221 / 0.364467890 | 0.299030803 / 0.365620657 |
| ExchangeRate | Control | 0.010569674 / 0.065928685 | 0.010226186 / 0.064638014 | 0.010095166 / 0.063372629 |
| ExchangeRate | Refined (primary) | 0.010274081 / 0.064069329 | 0.009985208 / 0.062761097 | 0.009649935 / 0.060992152 |
| ILI | Control | 1.776248594 / 0.797688012 | 1.778096387 / 0.798981401 | 1.763884400 / 0.798228895 |
| ILI | Refined (primary) | 1.881516692 / 0.826083751 | 1.881600141 / 0.826157432 | 1.893889258 / 0.832942972 |
| ECB FX8 | Control | 0.012863412 / 0.079441401 | 0.012738787 / 0.078939839 | 0.012732527 / 0.078687559 |
| ECB FX8 | Refined (primary) | 0.012361033 / 0.077037832 | 0.012222016 / 0.076263907 | 0.012169277 / 0.075844977 |
| Weather (clean) | Control | 0.075670637 / 0.115180619 | 0.075382694 / 0.114060870 | 0.075550636 / 0.114561491 |
| Weather (clean) | Refined (primary) | 0.077931637 / 0.117784820 | 0.077477531 / 0.115650874 | 0.077527585 / 0.115366109 |
| ETTh2 | Control (primary) | 0.083647022 / 0.198994900 | 0.083482001 / 0.198815238 | 0.083263190 / 0.198851686 |
| ETTh2 | Refined | 0.082041357 / 0.197470584 | 0.081993275 / 0.197383326 | 0.082004945 / 0.197864620 |

The 36 same-parent cases consist of six datasets × two arms × three seeds: 12 first-seed cases fit gains on validation and 24 transfer those gains unchanged. The fixed primary subset has 18 cases, including six fitted-seed and 12 transferred-seed records. Calibration is not fit on any test labels.

| Test comparison | Both improve | Both worsen | Tradeoff | Any ties | Denominator |
|---|---|---|---|---|---|
| Calibrated vs full, first seed, both arms | 10 | 1 | 1 | 0 | 12 |
| Calibrated vs full, transferred seeds, both arms | 16 | 5 | 3 | 0 | 24 |
| Calibrated vs full, all arms/seeds | 26 | 6 | 4 | 0 | 36 |
| Primary calibrated vs full | 13 | 3 | 2 | 0 | 18 |
| Calibrated vs base, all arms/seeds | 16 | 14 | 6 | 0 | 36 |
| Full vs base, all arms/seeds | 9 | 19 | 8 | 0 | 36 |
| Primary calibrated vs base | 7 | 9 | 2 | 0 | 18 |
| Primary full vs base | 4 | 10 | 4 | 0 | 18 |
| Primary calibrated vs raw persistence | 6 | 9 | 3 | 0 | 18 |

The next table lists **all 10** calibrated-versus-full test cases that fail joint strict improvement. It contains six joint losses and four tradeoffs; there are no ties. In the primary subset the corresponding count is five cases: three joint losses and two tradeoffs. Full same-parent contributions, including every unfavorable calibrated-versus-base and full-versus-base seed result, remain in [own_contributions.csv](../reports/calibration_results/own_contributions.csv).

| Dataset | Arm | Seed | Gain provenance | MSE / MAE gain % vs full | Outcome |
|---|---|---|---|---|---|
| ETTh1 | Refined | 20261201 | Transferred unchanged | -0.01133 / -0.00320 | both worse |
| ExchangeRate | Control | 20261130 | Fitted on validation | -0.83336 / -0.22331 | both worse |
| ILI | Control | 20261130 | Fitted on validation | +0.12180 / -0.05377 | tradeoff |
| ILI | Control | 20261201 | Transferred unchanged | -0.10265 / -0.03815 | both worse |
| ILI | Control | 20261202 | Transferred unchanged | -0.32997 / -0.39736 | both worse |
| ILI | Refined | 20261201 | Transferred unchanged | -0.01392 / -0.02931 | both worse |
| ILI | Refined | 20261202 | Transferred unchanged | -0.02152 / -0.01062 | both worse |
| Weather (clean) | Refined | 20261202 | Transferred unchanged | -0.00958 / +0.39873 | tradeoff |
| ETTh2 | Control | 20261201 | Transferred unchanged | +0.06100 / -0.03367 | tradeoff |
| ETTh2 | Refined | 20261201 | Transferred unchanged | +0.01514 / -0.10027 | tradeoff |

These regressions show that a validation-feasible attenuation need not be test-feasible. An improvement over full alone can mean that calibration removes harmful correction; it need not establish that the remaining correction is beneficial relative to the reference.

## 6. Validation behavior and failures of arm transfer

Validation fitting jointly improved MSE/MAE for all 12 first-seed vectors. Fixed-gain validation transfer jointly improved 18/24 repeated-seed cases; four worsened both and two traded off metrics. All 24 SLSQP starts reported success and eligibility, with no all-ones fallback. The 12 unique fitted vectors contain 116 coefficients: 10 are exactly zero, 30 are at most 1e-8 (including the zeros), and none of the vectors is all-zero or all-one.

The 12/12 fitted-validation result is optimistic because fitting and the feasibility guard use the same labels. Repeated seeds do not refit gains, but they still reuse that validation period for checkpoint selection and assessment. Their transfer is across initialization, not to an unseen time period. Test outcomes are weaker: calibrated-vs-full joint improvement occurs in 10/12 first-seed cases and 16/24 transferred cases. Regressions do not trigger a new gain fit, arm change or fallback.

The [validation-only interpretation](../reports/CALIBRATION_VALIDATION_INTERPRETATION.md) preserves the pre-test analysis. On validation, 10/12 dataset/arm three-seed means improve both metrics against their parent. Exceptions were ILI/Refined (MSE deterioration 0.00316%, MAE 0.02349%) and ECB FX8/Control (MSE deterioration 0.04006%, MAE improvement 0.15757%). They were not removed or used to refit gains.

Comparing the test means of Refined/calibrated with Control/calibrated yields:

| Dataset | Refined vs Control/calibrated MSE / MAE gain % | Frozen primary |
|---|---|---|
| ETTh1 | +0.04060 / +0.19354 | Refined |
| ExchangeRate | +2.35648 / +2.90373 | Refined |
| ILI | -5.82104 / -3.40133 | Refined |
| ECB FX8 | +4.05667 / +3.38984 | Refined |
| Weather (clean) | -2.77894 / -1.39400 | Refined |
| ETTh2 | +1.78329 / +0.72022 | Control |

ILI and Weather are validation-selected Refined arms that perform worse than their corresponding Control arms on both test metrics. ETTh2 stays Control even though Refined's test means improve by 1.78329% MSE and 0.72022% MAE. Switching these choices now would be test selection and is not part of this report. Between-arm differences combine changed priors/history, retraining and checkpoint selection; they cannot isolate the memory mechanism.

## 7. All selected baseline learning rates and checkpoints

Every dataset/method retains all four first-seed rates before the two selected-rate repeats. These are 120 first-seed runs plus 60 repeats, totaling 180 baseline trainings. Best-step triples below follow seed order 20261130 / 20261201 / 20261202. A best step below the full budget is checkpoint selection, not early termination; each required optimizer run completes its declared budget.

| Dataset | Baseline | Selected LR | Best steps: seeds 20261130 / 20261201 / 20261202 |
|---|---|---|---|
| ETTh1 | DLinear | 0.003 | 300 / 275 / 300 |
| ETTh1 | PatchTST | 0.001 | 275 / 300 / 225 |
| ETTh1 | iTransformer | 0.001 | 300 / 300 / 250 |
| ETTh1 | TSMixer | 0.003 | 300 / 300 / 275 |
| ETTh1 | TimeMixer | 0.003 | 300 / 300 / 225 |
| ExchangeRate | DLinear | 0.003 | 250 / 275 / 250 |
| ExchangeRate | PatchTST | 0.001 | 250 / 200 / 200 |
| ExchangeRate | iTransformer | 0.0003 | 250 / 275 / 300 |
| ExchangeRate | TSMixer | 0.001 | 100 / 225 / 275 |
| ExchangeRate | TimeMixer | 0.003 | 125 / 125 / 250 |
| ILI | DLinear | 0.003 | 225 / 300 / 300 |
| ILI | PatchTST | 0.003 | 300 / 300 / 300 |
| ILI | iTransformer | 0.003 | 300 / 300 / 300 |
| ILI | TSMixer | 0.003 | 100 / 75 / 125 |
| ILI | TimeMixer | 0.003 | 300 / 275 / 300 |
| ECB FX8 | DLinear | 0.003 | 250 / 250 / 175 |
| ECB FX8 | PatchTST | 0.003 | 250 / 300 / 250 |
| ECB FX8 | iTransformer | 0.001 | 150 / 200 / 275 |
| ECB FX8 | TSMixer | 0.003 | 300 / 275 / 225 |
| ECB FX8 | TimeMixer | 0.001 | 200 / 250 / 200 |
| Weather (clean) | DLinear | 0.003 | 175 / 225 / 275 |
| Weather (clean) | PatchTST | 0.003 | 200 / 125 / 250 |
| Weather (clean) | iTransformer | 0.003 | 150 / 300 / 275 |
| Weather (clean) | TSMixer | 0.003 | 300 / 225 / 175 |
| Weather (clean) | TimeMixer | 0.001 | 300 / 225 / 275 |
| ETTh2 | DLinear | 0.0003 | 750 / 950 / 800 |
| ETTh2 | PatchTST | 0.0003 | 800 / 850 / 800 |
| ETTh2 | iTransformer | 0.0003 | 800 / 850 / 400 |
| ETTh2 | TSMixer | 0.003 | 600 / 850 / 400 |
| ETTh2 | TimeMixer | 0.001 | 700 / 550 / 750 |

The [full validation-trial table](../reports/calibration_results/baseline_validation_trials.csv) retains the candidates and scores, and the freeze/checkpoint metadata retain the exact common normalizers. All own training and baseline selection uses the declared finite protocol; no extra learning-rate trials were inserted after test evaluation.

## 8. Six complete diagnostic figures

Each figure is available as PNG in this repository and as PNG/PDF in the full result archive's `figures/calibration/` directory. These six new types supplement earlier figures; they are not 28 newly generated figure types. The [publication copy manifest](../reports/calibration_results/publication_copies.json) binds exact copies of the nine CSVs and six PNGs. The [visual/numeric figure audit](../reports/PHASE4_FIGURE_QA.txt) records the independent inspection.

### T01: primary versus the strongest supervised baseline

![T01: primary versus the strongest supervised baseline](assets/phase4/T01_primary_baseline_heatmap.png)

Signed mean-error improvements for both metrics. Negative entries are retained. The baseline is the post-hoc smallest method mean, independently per metric; this is a diagnostic comparison, not test-based deployment selection. [Exact plotting data](../reports/calibration_results/primary_table.csv).

### T02: same-parent memory attribution

![T02: same-parent memory attribution](assets/phase4/T02_paired_memory_contribution.png)

All seeds are shown for calibrated versus full and calibrated versus base. The same trained parent is held fixed. Improvement over full does not imply improvement over base. [Exact plotting data](../reports/calibration_results/own_contributions.csv).

### T03: validation fit and gain transfer

![T03: validation fit and gain transfer](assets/phase4/T03_gain_transfer_scatter.png)

First-seed fitting, repeated-seed validation and test outcomes are distinguished. Arm opacity applies to test markers; hollow circles denote repeated-seed validation, with exact arm/seed values in gain_transfer.csv. Overlapping points near the origin remain separate records in that table. [Exact plotting data](../reports/calibration_results/gain_transfer.csv).

### T04: all directional gains

![T04: all directional gains](assets/phase4/T04_direction_gain_depth.png)

Both arms and all fixed directions are included. A gain of zero suppresses a correction but does not remove its retained state. This is a coefficient diagnostic, not a measured sparsity or runtime advantage. [Exact plotting data](../reports/calibration_results/direction_gains.csv).

### T05: every baseline learning-rate candidate

![T05: every baseline learning-rate candidate](assets/phase4/T05_baseline_validation_landscape.png)

All 120 first-seed candidates appear, including inferior choices. The common normalized minimax selector uses fixed source scales. Selected repeats are evaluated at the frozen first-seed choice. [Exact plotting data](../reports/calibration_results/baseline_validation_trials.csv).

### T06: complete chronological loss differences

![T06: complete chronological loss differences](assets/phase4/T06_full_temporal_loss_difference.png)

Cumulative loss differences span every scored origin, without selecting favorable episodes. The reference is the post-hoc smallest mean-MSE baseline. Cumulative curves are descriptive and do not establish a confidence band or stationary effect. [Exact plotting data](../reports/calibration_results/temporal_loss_difference.csv).

The remaining plotting tables are [seed_metrics.csv](../reports/calibration_results/seed_metrics.csv), [all_method_summary.csv](../reports/calibration_results/all_method_summary.csv), and [cost_gain_stats.csv](../reports/calibration_results/cost_gain_stats.csv). The last records available costs and explicit unavailable fields; it is not a controller-cost comparison. These complete the nine CSVs.

## 9. Historical results, mathematical scope and reproducibility

Earlier phase-three tables remain unchanged in [RESULTS.md](../RESULTS.md). Different seed sets, shared history/prior choices, validation selectors and training histories prevent treating a phase-three/phase-four difference as a clean memory ablation. ILI and Weather's between-arm failures above remain visible rather than being replaced by historical alternatives. Historical Chronos-2 `native_raw512`, if consulted, is a separate fixed supplement with external pretraining and different context; it is not one of this phase's 216 evaluations or an equal-budget baseline.

Accuracy, mathematical validity, runtime efficiency and architectural novelty are separate claims. Bounded gains applied after readout leave the state update and fixed orthogonal directions unchanged and preserve the original conservative amplitude/contraction bounds. They supply no new system theorem or statistical generalization guarantee. SLSQP returns numerical candidates, not a certificate of exact global optimization. The theoretical bounded loss and reported unclipped standardized MSE are different quantities.

Own training used CPU processes and baseline training used CUDA; the bounded launcher ran concurrent jobs. These elapsed times are not an isolated CPU-versus-GPU efficiency benchmark. Offline reference/calibration fitting and deployment arithmetic/storage are different quantities; null unpriced solver arithmetic must not be read as zero cost. Full-retention accuracy does not establish that the adaptive controller beats full retention or uniform replay on total cost.

Separate training on multiple domains demonstrates applicability, not zero-shot transfer or universal generalization. ILI is population-level surveillance, not patient-level clinical validation. ETTh1 and ETTh2 share a benchmark family. Independent confirmation requires a previously unused task or future period.

Reproduction follows the frozen [protocol](CALIBRATION_PROTOCOL.md) and [phase-four guide](CALIBRATION_REPRODUCTION.md), with actual server/local dependency locks. The full artifact archive preserves weights, logs, selections, calibration records, prediction arrays, reload evidence and bound manifests. Exact source snapshots preserve raw bytes, including line endings. Numerical agreement after a fresh run and byte-level verification of an archived run are different checks.

Use the six exact fourth-phase metadata sidecars under `reports/phase4_source_sidecars/*.source.json`; preserve the older `reports/source_sidecars/` files. Equal parsed JSON can still have different bytes or SHA256 because of line endings. The explicit fourth-phase path map changes only read locations for the three restored roots and six exact sidecar paths; it does not rewrite evidence, relax hashes or refit scalers. The [archive guide](EXPERIMENT_ARCHIVES.md) records portable verification and companion NPZ extraction requirements.

The [independent statistical audit](../reports/CALIBRATION_STATISTICAL_AUDIT.md) and native delivery audit have different scopes. New local reports must be separate from the immutable completion-bound report. Publication interpretation/local audit files were created after the full result archive and are supplied as Git/source-snapshot supplements. All negative outcomes above remain part of the reproducible result.
