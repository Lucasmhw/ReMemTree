# Phase 2: representation diagnosis and a confirmation task with unseen test results

This protocol was prepared on 2026-11-28 and frozen before phase-2 candidate training and ETTh2 test prediction. The test results of five phase-1 tasks had already been viewed. Follow-up development motivated by those results is exploration; those tasks cannot again be claimed never to have informed research decisions. The original code and all results are retained. Phase 2 uses separate directories, configurations, and model names.

## 1. Testable mechanism questions

Phase-1 training/validation diagnostics found very little temporal variation in the shared features. Temporal changes in node corrections were highly correlated, close to a common pattern. This observation does not establish a cause; the following comparisons test two specific possible causes.

1. Inputs are already normalized by dimension, while the encoder's initial weights are scaled down by input dimension again. This may keep the initial nonlinearity close to linear. `encoder_init=unit_norm` multiplies initial encoder weights by the square root of the input dimension; the old setting is `legacy`. This changes only initialization, not the input data or prediction targets.
2. A shared readout function across directions may limit differences between directions. `readout_mode=directional` gives each fixed orthogonal direction its own bounded state-readout weights and feature readout; the old setting is `shared`. State updates remain shared and contractive, and coefficient-amplitude constraints and orthogonal reconstruction are retained. The additional weight bytes, initialization, and inference operations must be included in the ledger.

These are structural diagnoses and improvement candidates, not yet a new theoretical breakthrough, SOTA, or established universal superiority.

## 2. A 2×2 validation study on five exploratory tasks

The declared candidate order is legacy/shared, unit_norm/shared, legacy/directional, unit_norm/directional. Ties select the earliest candidate in this order.

The datasets are ETTh1, ExchangeRate, ILI, ECB_FX8, and Weather_clean. Each task inherits the first-seed training configuration selected by validation for phase-1 FullBasis and trains again from scratch; checkpoint weights are not loaded to continue training. Only the two mechanisms above, separate output identity, and portable data paths change. The seed is fixed to 20261127, with 300 steps, CPU, debug enabled, and one thread. All candidates retain complete training, validation, saving, and independent reload records.

All four unclipped standardized validation MSEs are listed for each task. One common mechanism is selected across tasks: divide each candidate's MSE by that task's legacy/shared control MSE, then take an equally weighted mean of the five ratios. Select the smallest mean ratio, using the declared order for ties. Every control MSE must be strictly positive, and all tasks and candidates must be complete before a common selection can be produced. If the original version is selected, retain that result rather than adding favorable candidates. No test predictions are run at this stage.

The existing loader reads the complete CSV and constructs splits/checks masks. In this study, "not using test" specifically means no test forward prediction, no test-loss calculation, and no test-based parameter selection. It must not be described as reading no test-file bytes. The separate diagnostic probe reads only training and validation rows.

## 3. ETTh2 confirmation task

ETTh2 is a confirmation task for which this project has not yet generated or viewed test prediction results. It uses the existing fixed-source download rule, all 7 variables, chronological 70%/10%/20% splits, state reset within each split, and left-zero-padded inputs. The horizon is D=4, predicting one observation vector at t+D. This differs from the common paper task of outputting a complete 96/192/336/720-step trajectory, so published table values cannot be imported directly and leaderboard SOTA cannot be claimed.

The common input window is 64 and clip=6. Training means/standard deviations are fitted only on the training segment. All supervised methods select checkpoints using the same unclipped standardized validation MSE and report test MSE and MAE. Each method retains its own explicitly stated training loss, and this difference is recorded.

Supervised comparisons include the common representation mechanism selected on the five tasks above, the legacy/shared control, DLinear, PatchTST, iTransformer, TSMixer, and TimeMixer. The proposed models use a complete basis, feature_dim=16, state_dim=32, r_b=6, r_c=2, ridge=1, zero-readout initialization, burn_in=32, score_length=16, and batch_size=16. The five baselines use batch_size=256, so both categories supervise 256 future target vectors per optimization step. This does not imply equal context access, parameter counts, or total computation.

Every model has four declared learning-rate candidates: 0.0001, 0.0003, 0.001, and 0.003. Each candidate runs for 1000 steps with validation every 50 steps, retaining the original first-step and final-step validation rules. The first seed, 20261127, selects the learning rate using validation alone. Once fixed, seeds 20261128 and 20261129 are trained from scratch, each completing 1000 steps. The supervised backbones continue to use the repository's pinned official implementations and their declared adaptation parameters. "1000 steps" must not be presented as the original papers' complete training recipes.

Once every model's selection records, checkpoint registry, and source hashes are frozen, run the scheduled tests once. Each proposed model reports full_retain, adaptive, uniform_4, uniform_16, base, and persistence_raw. Tree-controller parameters retain the fixed phase-1 FullBasis defaults and are not retuned against ETTh2 test. The primary prediction comparison uses full_retain. Controller-policy costs are compared separately; the best test policy must not be substituted for the preselected primary model. If the common representation selection is legacy/shared, train and report the same method only once and explicitly disclose that it reduces to the original control.

The fixed official Chronos-2 native_raw512 may also be reported as a supplementary externally pretrained reference. It does not enter the supervised-budget ranking above; its inputs, pretraining, and data-overlap risks must be listed separately. Raw-value persistence is a fixed rule; seeds and source labels do not count as independent retraining.

## 4. Interpretation and stopping rule

Report every candidate's validation results, the selected configurations, and all declared test methods. Three-seed standard deviations are not confidence intervals based on temporally independent observations. The confirmation task supplies evidence from just one additional dataset, not proof of universal generalization across domains.

If the improvement fails validation or confirmation, retain the negative results. Do not delete difficult datasets, hide MAE, change test intervals, or repeatedly tune against confirmation test results. A subsequent research round requires a separate protocol and a clear statement of which test results are already visible.

The current controller-cost diagnosis indicates that persistent statistics and other overhead under the phase-1 defaults and pricing can make pure resource cost necessarily higher than full retention. Representation improvements do not solve this separate problem, and prediction improvements must not be interpreted as validation of the resource mechanism. Any later compression of controller statistics or policy change requires separate accounting and validation.
