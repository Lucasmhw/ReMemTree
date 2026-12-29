# Current results: ReMemTree-Spectrum and identified extensions

See [the current six-task table](docs/CURRENT_RESULTS.md) for exact scope.
Weather-clean, ETTh1, ETTh2, ECB FX8 and Exchange Rate have both three-seed mean
errors below all five historical baseline configurations. Exchange's signed
feedback extension now also improves both means over its fixed reference:
**MSE 0.008915853527, MAE 0.058707096021**. The reference improvements are small
(0.0115% / 0.0443%), not present in every seed, and not statistically established.

The completed Solar refinement scores **MSE 0.037849996305, MAE 0.091753240285**.
It beats all five compared baseline means on both metrics, including TSMixer
with the same nonnegative-output constraint (0.5331% / 7.4610% reductions).
The original constrained parent still has lower MAE than the refinement;
that tradeoff and the original unconstrained study are retained.

Complete reports retain all candidates and interventions:
[Solar refinement](docs/SOLAR_REFINEMENT_RESULTS.md),
[original Solar](docs/SOLAR_RESULTS.md),
[Exchange squared readout](docs/EXCHANGE_READOUT_PHASE11_RESULTS.md),
[robust readout](docs/EXCHANGE_READOUT_PHASE12_RESULTS.md),
[innovation](docs/EXCHANGE_FEEDBACK_PHASE13_RESULTS.md), and
[signed feedback](docs/EXCHANGE_FEEDBACK_PHASE15_RESULTS.md).
Use [the restoration guide](docs/ARTIFACT_RESTORE_GUIDE.md) and
[verified archive inventory](docs/RECENT_ARTIFACTS.md) to reload results locally.
These are continued-development results on previously observed tests, for the
single vector at `t+4`; total search budgets differ. Original completed studies
follow below without rewriting their outcomes.

# Phase 5: causal context forecasting

The completed round contains 40 own-model trainings, 120 official-baseline
trainings, 252 reference diagnostics, and 96 test model evaluations. All optimizer
jobs completed 600 steps. Each test configuration was loaded twice from its saved
checkpoint; independent verification recomputed the metrics from the saved arrays
and checked the real CSV labels, dates, masks and training-only scalers.

The table reports three-seed means for the single future vector at `t + 4`, in
training-standardized units. It is not a four-step output trajectory. All test
origins are included, including initial padded windows.

| Dataset | ReMemTree-Context MSE | ReMemTree-Context MAE | Result against PatchTST and TimeMixer |
|---|---:|---:|---|
| ILI | 1.267418599 | 0.687271942 | Both metrics remain behind both comparators |
| Weather-clean | 0.076056741 | 0.095068930 | Both metrics improve over both comparators |
| ETTh1 | 0.309466346 | 0.362151031 | Both metrics remain behind both comparators |
| Exchange Rate | 0.009441929 | 0.059921980 | Both metrics improve over both comparators |

Weather also has lower mean MSE and MAE than all five newly trained baselines.
Exchange Rate still loses to DLinear. ILI improves over our phase-four primary by
32.64% MSE and 16.81% MAE, but the newly trained PatchTST and TimeMixer also improve.
ETTh1 MSE worsens by 4.34% relative to our previous primary; its MAE improves by
0.64%. The full report retains every comparison, seed, and unsuccessful candidate.

Follow the [complete results](docs/CONTEXT_RESULTS.md), [reproduction commands](docs/CONTEXT_REPRODUCTION.md),
[frozen protocol](docs/CONTEXT_PROTOCOL.md), and [model/theorem limits](docs/CONTEXT_MODEL.md).
The report includes the stronger of old/new baseline means as an additional
descriptive check, 13 figure families, reference-only and reset-state ablations,
and 540 finite validation replay checks. Baseline wins do not establish that the
recurrent component caused every gain; the ablations expose that distinction.

This is continued development on previously observed tests. It does not establish
independent generalization or state-of-the-art performance. Phase five uses full
memory retention, so it supplies no new sparse-controller cost comparison.
Historical experiments and their original scores are retained below.

# Phase 4: reference refinement, bounded calibration and input-matched baselines

**Completed:** 216 optimizer trainings, 36 derived calibrated checkpoints and 216 saved-checkpoint test evaluations. Native source/array/delivery verification and the six-figure manifest passed. An independent publication pass authenticated 287 review files and recomputed all 72 aggregate means/sample SD from the 216 metric JSONs; this pass did not rerun inference.

The frozen primary method has lower three-seed mean MSE than all five supervised baselines on **3 of 6 tasks**, lower MAE on **2 of 6**, and lower values for both metrics on **ECB FX8 and ETTh2**. It does not meet the goal of improving every dataset and metric. Weather improves MSE by 0.451% against TimeMixer but worsens MAE by 14.556%. ETTh1, ExchangeRate and ILI lose both metrics to the respective strongest baseline means.

Calibration often helps its own trained parent, but this does not establish a general memory benefit. Across the fixed primary arms, calibration improves both metrics against the same full parent in 13/18 seed records; calibrated memory improves both metrics over its own reference-only prediction in only 7/18. The complete negative results remain reported below.

Both `full` and `calibrated` accuracy variants execute `full_retain`: all directional states remain resident. This phase contains no new adaptive-controller or uniform-replay experiment. Zero gains suppress readout contributions without deleting state or establishing a storage/runtime saving.

All six test sets were already observed in earlier phases. Validation guided reference/window development, checkpoints, gains and primary-arm selection. The global freeze precedes the new fourth-phase test predictions, which prevents within-phase test selection but does not make this independent confirmation. These are development results, not a SOTA claim.

## Frozen choices and comparison scope

The primary method is the calibrated arm fixed by first-seed validation: Refined on ETTh1, ExchangeRate, ILI, ECB FX8 and Weather; Control on ETTh2. The rule selects Refined only when its first-seed validation MSE and MAE are both no worse than Control and at least one is strictly better. One choice applies to all three seeds and both metrics. It is never reselected from test performance. Seeds are 20261130, 20261201 and 20261202.

Control inherits the selected phase-three configuration. Refined changes the ridge reference's penalty strength and persistence-prior center, plus the history length where selected. The history window feeds both the reference and shared nonlinear encoder, so those cases are not reference-only interventions. Both arms are retrained. Each arm's first seed fits gains in [0,1] on validation after selecting its trained parent; its other two seeds copy that exact vector without refitting or a validation-dependent fallback.

The five pinned-source adapters are DLinear, PatchTST, iTransformer, TSMixer and TimeMixer. Each receives the primary arm's current history window, training-only scaler, clipping threshold, dataset snapshot, variable order, targets, horizon and missing-label mask. Each method/dataset has four first-seed learning rates (0.0001, 0.0003, 0.001, 0.003), then two repeats at the validation-selected rate. Checkpoints and learning rates use the same fixed-source minimax validation selector as the own model; earliest exact ties remain selected.

Input matching does not mean equal effective historical context. ReMemTree's retained recurrent state can carry information from older observed windows within the current split; the feedforward baseline adapters use the finite input window. State is reset at split boundaries. The ridge reference also fits the full training-label segment. Matched optimizer steps and 256 scored vectors per step therefore do not equalize total data use, historical search, capacity, objectives or computation. Baselines train with MSE; the own-model configurations retain the mixed MSE/MAE objective on ExchangeRate and ETTh2. This is the declared direct-vector protocol, not every original paper's training recipe.

## Test accuracy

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

All five methods and all seeds are retained in the [aggregate table](reports/calibration_results/all_method_summary.csv) and [seed table](reports/calibration_results/seed_metrics.csv). The [detailed phase-four report](docs/CALIBRATION_RESULTS.md) includes the complete 30-pair comparison, selected baseline learning rates, both own arms, and calibration regressions. Small positive differences, including ETTh2's 0.178% MAE margin, are descriptive rather than evidence of statistical significance.

## Same-parent memory contribution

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

Across both arms and all seeds, calibration improves both errors over the same full parent in 26/36 test records, worsens both in 6/36 and trades off metrics in 4/36. For primary calibrated prediction versus its own base, the partition is 7 joint improvements, 9 joint deteriorations and 2 tradeoffs out of 18. These outcomes distinguish useful attenuation from evidence that the underlying correction is itself helpful.

## Selection failures, validation transfer and limitations

The validation-selected Refined arm performs worse than Control/calibrated on test for ILI (MSE +5.821%, MAE +3.401%) and Weather (MSE +2.779%, MAE +1.394%). They remain primary because the choice was frozen. ETTh2 keeps Control even though Refined later achieves better test means. The report does not replace the frozen method with the best arm on each test set.

Validation fitting jointly improved MSE/MAE for all 12 first-seed vectors. Fixed-gain validation transfer jointly improved 18/24 repeated-seed cases; four worsened both and two traded off metrics. All 24 SLSQP starts reported success and eligibility, with no all-ones fallback. The 12 unique fitted vectors contain 116 coefficients: 10 are exactly zero, 30 are at most 1e-8 (including the zeros), and none of the vectors is all-zero or all-one.

The 12/12 fitted-validation result is optimistic because fitting and the feasibility guard use the same labels. Repeated seeds do not refit gains, but they still reuse that validation period for checkpoint selection and assessment. Their transfer is across initialization, not to an unseen time period. Test outcomes are weaker: calibrated-vs-full joint improvement occurs in 10/12 first-seed cases and 16/24 transferred cases. Regressions do not trigger a new gain fit, arm change or fallback.

Accuracy, mathematical validity, runtime efficiency and architectural novelty are separate claims. Bounded gains applied after readout leave the state update and fixed orthogonal directions unchanged and preserve the original conservative amplitude/contraction bounds. They supply no new system theorem or statistical generalization guarantee. SLSQP returns numerical candidates, not a certificate of exact global optimization. The theoretical bounded loss and reported unclipped standardized MSE are different quantities.

Own training used CPU processes and baseline training used CUDA; the bounded launcher ran concurrent jobs. These elapsed times are not an isolated CPU-versus-GPU efficiency benchmark. Offline reference/calibration fitting and deployment arithmetic/storage are different quantities; null unpriced solver arithmetic must not be read as zero cost. Full-retention accuracy does not establish that the adaptive controller beats full retention or uniform replay on total cost.

Separate training on multiple domains demonstrates applicability, not zero-shot transfer or universal generalization. ILI is population-level surveillance, not patient-level clinical validation. ETTh1 and ETTh2 share a benchmark family. Independent confirmation requires a genuinely untouched task or future period.

The [protocol](docs/CALIBRATION_PROTOCOL.md), [reproduction guide](docs/CALIBRATION_REPRODUCTION.md), [validation-only interpretation](reports/CALIBRATION_VALIDATION_INTERPRETATION.md), [independent statistical audit](reports/CALIBRATION_STATISTICAL_AUDIT.md), [figure audit](reports/PHASE4_FIGURE_QA.txt), and [archive inventory](docs/EXPERIMENT_ARCHIVES.md) separate procedures, evidence and interpretation. The exact source data sidecars for this phase are under `reports/phase4_source_sidecars/`. The six new figures and their nine source CSVs are indexed in the detailed report.

Earlier phase-three results follow unchanged. They retain their original methods, selection histories and archive identities; phase-four comparisons do not replace their historical evidence.

---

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
