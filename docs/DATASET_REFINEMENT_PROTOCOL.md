# Phase 3 preregistration: per-dataset validation optimization for two metrics

Prepared on 2026-11-29 (Beijing time). This is follow-up exploration after viewing the phase-1 test results on five tasks and the phase-2 ETTh2 test results; it cannot be called independent confirmation. This protocol was prepared before training any candidate in this phase. Failed results are retained in every comparison. The aim is to improve MSE and MAE together on each dataset, without guaranteeing that every dataset or future period will benefit.

## 1. Restricted question and sources

Only two factors with explicit roles change: the regularization center of the reference predictor and the offline supervised loss. Tree directions, shared encoding, contractive state updates, memory recovery, directional-readout amplitude constraints, and the online squared-error controller retain their existing definitions. The negative results from phase 2 are retained. Improvements to the reference predictor in this phase must not be interpreted as evidence supporting the tree mechanism.

The six fixed datasets are etth1, exchange_rate, illness, ecb_fx8, weather_clean, and etth2, with D=4 and all existing variables. The source for each of the first five tasks is fixed to candidate3 of the phase-2 representation study, namely unit_norm/directional, rather than the mechanism with the best test result on each dataset. The ETTh2 source is fixed to the first-seed selection in the phase-2 Refined validation registry. The existing head selection will not be switched to shared in response to worse ETTh2 test results.

Each dataset inherits its source training configuration, learning rate, window, dimensions, clip, ridge, r_b/r_c, and optimization budget. The five older tasks use 300 steps; ETTh2 uses 1000 steps. The four candidates for each dataset use the same budget, CPU device, debug enabled, one thread, and first seed 20261127, and are all trained from scratch. Source weights are used only to calculate the validation-score scales in advance, not to resume training. Source CSVs, checkpoints, training records, and configurations must be verified and bound by hashes.

## 2. Four candidates and mathematical definitions

The candidate order is fixed:

| Index | base_mode | training_loss |
|---|---|---|
| 0 | level | mse |
| 1 | persistence_delta | mse |
| 2 | level | mixed_mse_mae |
| 3 | persistence_delta | mixed_mse_mae |

The original reference predictor fits the bounded future target. The anchored reference instead fits the future bounded target minus the current bounded observation, then folds the fixed last-value map into the existing reference weight matrix. Under the original feature normalization, sqrt(L) times the identity matrix is added to the current-observation block, where L is the input history length. The original intercept and missing-target handling remain the same.

This is equivalent to moving the ridge regularization center from the zero matrix to a fixed persistence matrix. It adds no deployment branch or state, does not mistake invalid left-padding observations for relative differences, and does not expand the linear reference function class; it changes the learning prior. Inference still uses the same matrix multiplication and r_b norm projection, with no increase in deployment storage or inference operations. Additional training operations are disclosed separately. No input-translation equivariance or new tree-structure theorem is claimed here.

Let e denote one prediction error in bounded model units. The mixed term is 0.8 e² + 0.2 (sqrt(e² + 0.01²) − 0.01), aggregated using the original supervised coordinate mask and normalization rules. The smoothing parameter 0.01 is fixed; 0.8/0.2 is not the ratio of the two gradient contributions. MSE-loss candidates retain the old numerical path, and regularization retains the source settings. The mixed loss is used only for offline training. The online controller continues to use the original squared error; changing it to MAE would invalidate the orthogonal squared-loss decomposition.

## 3. Validation selection and repeated training

Each source checkpoint first generates predictions with frozen weights over the complete validation segment and passes an independent reload check. Validation MSE and MAE are calculated against unclipped standardized true targets. These two strictly positive, finite values are fixed as the selection scales for that dataset. The existing loader may read the complete CSV and construct the splits. Training and selection in this phase do not perform test forward passes, calculate test metrics, or select parameters using test results. A data-byte hash is not a claim that no test-file bytes were accessed.

Both metrics are calculated at every scheduled validation point of each candidate. The checkpoint minimizing max(current MSE/source MSE, current MAE/source MAE) is selected, with exact ties resolved in favor of the earliest step. The new score has its own name; this maximum ratio must not be called MSE. Completing the full training budget cannot be replaced by stopping at the best step.

After all four candidates finish, the two validation metrics of candidate0 in this round become the denominators for candidate selection. Only candidates whose two metrics are both no higher than candidate0 may win. The one with the smallest maximum ratio is selected, with exact ties resolved by the smallest index. Thus candidate0 is retained when there is no evidence of joint improvement, and improvements, regressions, and the Pareto frontier are all listed. The Pareto frontier is the set of candidates for which no other candidate is no worse on both metrics and strictly better on at least one.

After choosing a candidate, its configuration is fixed and seeds 20261128 and 20261129 are trained from scratch. They still use the previously fixed source scales to select their own checkpoints. Neither test results nor the results of these later two seeds may be used to reselect the candidate. The total is six datasets × (four candidates + two repeats) = 36 training runs.

This two-metric rule guarantees only that the first-seed candidate selection in this round is no worse than its control on validation. It does not guarantee joint improvement for other seeds, test sets, or future data. Distribution changes between training, validation, and test may produce negative results.

## 4. Freeze, testing, and reporting

After all six datasets, 36 training runs, and candidate selections are complete, freeze the source code, protocol, configurations, selected weights, and data identities before performing the scheduled tests. For each dataset and each of three seeds, the fixed variants are full_retain, base, and persistence_raw, totaling 54 evaluations. The primary prediction method is full_retain. The base variant checks the attribution of gains; persistence_raw is a fixed rule, not three independent training runs. Different source labels must not be presented as distinct fixed baselines either.

This phase does not search controller parameters again or repeatedly attempt to create a cost advantage. The complete existing controller-policy comparisons remain in phase 2. The folded reference path must be checked for Torch/NumPy agreement, save/reload agreement, and complete cost accounting.

Comparisons against established supervised baselines report both metrics and every dataset. The five older tasks use the verified phase-1 baselines, explicitly noting that windows, clipping, and candidate budgets may differ. ETTh2 uses the baselines with aligned settings from phase 2. Externally pretrained Chronos is listed separately. Additional development budgets do not constitute full reproduction of the baselines' original papers, and unequal budgets must not be described as equal-budget rankings. All test results in this phase are follow-up exploration on known tasks. Further independent confirmation requires a new, unused task or period.

Negative results do not justify changing the test scope, deleting datasets, selecting the best execution policy on test, or adding candidates indefinitely. Once this round's fixed candidates are complete, report the actual improvements and unresolved problems.
