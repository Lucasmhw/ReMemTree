# Independent Numerical Interpretation of Stage 3

This report recalculates the exported run-level statistics in Python using the standard-library CSV reader, full-precision binary floats, `math.fsum`, and sample standard deviation. It does not infer numbers from the rounded Markdown results table, retrain models, select new settings, or modify the original artifacts.

## Scope and audit boundaries

The supplied comparison manifest contains 36 distinct phase-3 training checkpoint paths and 36 training-summary paths, 54 new test evaluations, 90 historical supervised-baseline evaluations, and 6 foundation-model evaluations: 150 records in total. All 150 recorded audits report source-target verification and test-only exact reload agreement, with verification counts matching the run-level origin counts. The local review rechecks the hashes of the four CSV files and original RESULTS.md against that manifest, recomputes all statistics, and checks same-checkpoint full/base identities and deterministic prediction hashes. It has not independently reread every large checkpoint, raw NPZ, or training log from the server archive; those are covered by the recorded upstream audits, not newly claimed local execution.

The 150 audit entries cover 514,350 prediction vectors, including repeated deterministic-control records; this is not that many statistically independent observations. Six tasks and horizon D=4 are fixed. There are 18 selected learned full-memory models. Base and raw-persistence records carry three seed labels but identical numerical forecasts within each task; they are not three independently trained baselines. Chronos has one fixed-weight inference run per task.

All six test tasks had already been observed before this phase. The protocol was fixed before these candidate runs, but this remains post-test exploration, not independent confirmation. Targets match across methods; preprocessing, historical context, objectives, selection rules, external pretraining, and accumulated development budgets need not match. No SOTA, equal-compute, or statistical-significance conclusion is drawn.

## Recalculation

For method m and task d, each reported neural mean is the arithmetic mean of the three recorded training-seed metrics. SD is the sample SD with denominator n−1. Deterministic reference/persistence and single-run Chronos SD are not estimated. Relative improvement is 100 × (1 − mean(new)/mean(reference)); it is a ratio of means, not the mean of arbitrarily paired cross-method seed ratios. Both metrics are per-coordinate training-standardized errors against unclipped truth. No cross-dataset pooled MSE is computed.

| Check against exported table | Maximum absolute discrepancy |
|---|---|
| aggregate_means | 0 |
| aggregate_sample_sd | 0 |
| improvement_percentages | 0 |
| best_baseline_metrics | 0 |
| best_baseline_improvements | 0 |

All discrepancies are at or below 1e-12. Headline signs and counts are determined from unrounded values. The lowest supervised MSE/MAE are chosen only as descriptive summaries of the five predeclared reference methods, never as a proposed deployable test-selected predictor.

## Selected settings and what was learned

| Task | Selected reference | Selected offline loss | Lookback | Clip | Steps per training run |
|---|---|---|---|---|---|
| etth1 | level | mse | 64 | 6.0 | 300 |
| exchange_rate | persistence_delta | mixed_mse_mae | 64 | 6.0 | 300 |
| illness | persistence_delta | mse | 32 | 3.0 | 300 |
| ecb_fx8 | persistence_delta | mse | 64 | 6.0 | 300 |
| weather_clean | persistence_delta | mse | 64 | 6.0 | 300 |
| etth2 | persistence_delta | mixed_mse_mae | 64 | 6.0 | 1000 |

Candidate order is fixed: 0 = level/MSE, 1 = persistence_delta/MSE, 2 = level/mixed_mse_mae, 3 = persistence_delta/mixed_mse_mae. Thus the selected indices are 0, 3, 1, 1, 1, 3 in the dataset order shown. No task selects candidate 2. These are validation selections, not evidence that either changed factor causes a general test benefit.

The persistence-delta reference shifts the ridge penalty's center to the fixed last-value linear map while retaining the same deployed linear function class and projection. The mixed loss is 0.8 e² + 0.2 (sqrt(e² + 0.01²) − 0.01), used only offline; the online control objective remains squared error. The four candidates also share source-dependent configurations. Their checkpoints minimize a fixed-source-normalized maximum of validation MSE and MAE. Candidate selection allows only candidates nonworse than candidate 0 in both first-seed validation metrics, then minimizes the maximum ratio. This guarantees a property of that specific first-seed validation choice, not test or later-seed dual improvement.

The 36 training runs include all four first-seed candidates and two additional repetitions per task. All selections precede this phase's test evaluations. This disciplined within-phase timing limits direct leakage but does not erase prior inspection of the same test tasks.

## Six-task overview

| Task, D=4 | Full memory MSE ± SD | Full memory MAE ± SD | Lowest baseline MSE | MSE improvement | Lowest baseline MAE | MAE improvement |
|---|---|---|---|---|---|---|
| etth1 | 0.298456471 ± 0.001943093 | 0.366507303 ± 0.001668969 | PatchTST | +8.161131% | PatchTST | +2.445894% |
| exchange_rate | 0.010308465 ± 0.000394237 | 0.064575617 ± 0.002066090 | TimeMixer | +42.613642% | PatchTST | +18.986302% |
| illness | 1.758816802 ± 0.009558255 | 0.794105494 ± 0.002959357 | TimeMixer | -31.747915% | TimeMixer | -16.467154% |
| ecb_fx8 | 0.012833065 ± 0.000088151 | 0.079202645 ± 0.000650407 | TimeMixer | +97.450742% | TimeMixer | +74.598088% |
| weather_clean | 0.076116295 ± 0.000517863 | 0.116823498 ± 0.001956754 | PatchTST | +3.447166% | PatchTST | -15.385159% |
| etth2 | 0.083155262 ± 0.000890405 | 0.198290462 ± 0.001541314 | PatchTST | +2.364045% | PatchTST | -0.224096% |

| Task | Vs reference only: MSE / MAE | Vs raw persistence: MSE / MAE | Vs Chronos-2 native512: MSE / MAE |
|---|---|---|---|
| etth1 | +0.201427% / -0.162759% | +71.644003% / +44.430227% | -25.426990% / -24.409294% |
| exchange_rate | -2.112878% / -1.898277% | -11.519089% / -9.819948% | -15.460578% / -7.333120% |
| illness | +0.287298% / +0.516569% | -13.137524% / -9.007315% | -66.762402% / -43.562995% |
| ecb_fx8 | -0.789615% / -0.654596% | -5.883311% / -5.137456% | -0.856615% / -2.424157% |
| weather_clean | -0.748716% / -1.974491% | +20.379458% / -15.063701% | +9.988590% / -31.857208% |
| etth2 | +0.129622% / +0.282233% | +40.098167% / +22.917615% | -12.908207% / -13.525376% |

Summary counts: full memory is lower than all five supervised baselines in mean MSE on 5/6 tasks, in mean MAE on 3/6, and in both on 3/6. It improves both mean metrics over its own base on 2/6, over raw persistence on 2/6, and over Chronos on 0/6. These are descriptive task counts, not independent Bernoulli trials or probabilities of success in new domains.

## etth1: all fixed methods and negative results

| Method | Mean MSE | Sample SD | Mean MAE | Sample SD |
|---|---|---|---|---|
| Full memory | 0.298456471 | 0.001943093 | 0.366507303 | 0.001668969 |
| Reference only | 0.299058856 | — | 0.365911750 | — |
| Raw persistence | 1.052533847 | — | 0.659544358 | — |
| DLinear | 0.352743557 | 0.002114375 | 0.398457708 | 0.001495485 |
| PatchTST | 0.324978380 | 0.000256616 | 0.375696440 | 0.001649420 |
| iTransformer | 0.326378438 | 0.008141209 | 0.381729499 | 0.007427490 |
| TSMixer | 0.343005499 | 0.007148862 | 0.397138736 | 0.005636110 |
| TimeMixer | 0.334865209 | 0.004228739 | 0.384874017 | 0.003007831 |
| Chronos-2 native512 | 0.237952351 | — | 0.294598008 | — |

| Reference | Full-memory MSE improvement | Full-memory MAE improvement | Both strictly improve |
|---|---|---|---|
| Reference only | +0.201427% | -0.162759% | No |
| Raw persistence | +71.644003% | +44.430227% | Yes |
| DLinear | +15.389958% | +8.018518% | Yes |
| PatchTST | +8.161131% | +2.445894% | Yes |
| iTransformer | +8.555089% | +3.987692% | Yes |
| TSMixer | +12.987847% | +7.713031% | Yes |
| TimeMixer | +10.872655% | +4.772137% | Yes |
| Chronos-2 native512 | -25.426990% | -24.409294% | No |

### Same-checkpoint full-memory versus reference-only contributions

| Training seed | Full MSE | Reference MSE | MSE improvement | Full MAE | Reference MAE | MAE improvement |
|---|---|---|---|---|---|---|
| 20261127 | 0.297931792 | 0.299058856 | +0.376870% | 0.366828121 | 0.365911750 | -0.250435% |
| 20261128 | 0.296829591 | 0.299058856 | +0.745427% | 0.364701214 | 0.365911750 | +0.330827% |
| 20261129 | 0.300608028 | 0.299058856 | -0.518016% | 0.367992575 | 0.365911750 | -0.568669% |

The full-memory model beats all five supervised baselines on both mean metrics, but its reference alone already retains most of this margin. The correction gives a small mean MSE gain and a mean MAE loss. Per-seed correction behavior is mixed: one seed improves both, one trades better MSE for worse MAE, and one worsens both. Chronos is lower on both metrics. This supports task-level competitiveness against the recorded supervised protocols, not a uniformly helpful memory correction.

## exchange_rate: all fixed methods and negative results

| Method | Mean MSE | Sample SD | Mean MAE | Sample SD |
|---|---|---|---|---|
| Full memory | 0.010308465 | 0.000394237 | 0.064575617 | 0.002066090 |
| Reference only | 0.010095166 | — | 0.063372629 | — |
| Raw persistence | 0.009243677 | — | 0.058801354 | — |
| DLinear | 0.019864960 | 0.001283538 | 0.083023844 | 0.002009136 |
| PatchTST | 0.018172151 | 0.000114650 | 0.079709504 | 0.000123413 |
| iTransformer | 0.018358404 | 0.000245750 | 0.080875276 | 0.000805430 |
| TSMixer | 0.060219101 | 0.010372761 | 0.173089033 | 0.023745565 |
| TimeMixer | 0.017963267 | 0.000233679 | 0.080333743 | 0.000790490 |
| Chronos-2 native512 | 0.008928125 | — | 0.060163738 | — |

| Reference | Full-memory MSE improvement | Full-memory MAE improvement | Both strictly improve |
|---|---|---|---|
| Reference only | -2.112878% | -1.898277% | No |
| Raw persistence | -11.519089% | -9.819948% | No |
| DLinear | +48.107296% | +22.220397% | Yes |
| PatchTST | +43.273282% | +18.986302% | Yes |
| iTransformer | +43.848798% | +20.154069% | Yes |
| TSMixer | +82.881736% | +62.692254% | Yes |
| TimeMixer | +42.613642% | +19.615825% | Yes |
| Chronos-2 native512 | -15.460578% | -7.333120% | No |

### Same-checkpoint full-memory versus reference-only contributions

| Training seed | Full MSE | Reference MSE | MSE improvement | Full MAE | Reference MAE | MAE improvement |
|---|---|---|---|---|---|---|
| 20261127 | 0.010763684 | 0.010095166 | -6.622159% | 0.066961062 | 0.063372629 | -5.662433% |
| 20261128 | 0.010082834 | 0.010095166 | +0.122161% | 0.063413982 | 0.063372629 | -0.065254% |
| 20261129 | 0.010078876 | 0.010095166 | +0.161364% | 0.063351807 | 0.063372629 | +0.032856% |

The new full-memory model beats every historical supervised baseline on both means, yet raw persistence, Chronos, and its own reference are all lower on both means. The first training seed's correction is particularly harmful; the two later seeds have much smaller changes. A headline supervised-baseline win would conceal the strongest simple competitor and overstate the role of memory. Do not drop the first seed or replace full memory by a test-chosen base policy.

## illness: all fixed methods and negative results

| Method | Mean MSE | Sample SD | Mean MAE | Sample SD |
|---|---|---|---|---|
| Full memory | 1.758816802 | 0.009558255 | 0.794105494 | 0.002959357 |
| Reference only | 1.763884400 | — | 0.798228895 | — |
| Raw persistence | 1.554583082 | — | 0.728488263 | — |
| DLinear | 2.064331914 | 0.025461008 | 0.863251792 | 0.007645003 |
| PatchTST | 1.461127753 | 0.118182771 | 0.694538992 | 0.016256726 |
| iTransformer | 1.528133840 | 0.154640967 | 0.725611056 | 0.043095663 |
| TSMixer | 2.519728102 | 0.089135805 | 0.986188455 | 0.017873409 |
| TimeMixer | 1.334986443 | 0.047663608 | 0.681827850 | 0.024783802 |
| Chronos-2 native512 | 1.054684259 | — | 0.553140797 | — |

| Reference | Full-memory MSE improvement | Full-memory MAE improvement | Both strictly improve |
|---|---|---|---|
| Reference only | +0.287298% | +0.516569% | Yes |
| Raw persistence | -13.137524% | -9.007315% | No |
| DLinear | +14.799709% | +8.009980% | Yes |
| PatchTST | -20.373923% | -14.335625% | No |
| iTransformer | -15.095730% | -9.439553% | No |
| TSMixer | +30.198151% | +19.477308% | Yes |
| TimeMixer | -31.747915% | -16.467154% | No |
| Chronos-2 native512 | -66.762402% | -43.562995% | No |

### Same-checkpoint full-memory versus reference-only contributions

| Training seed | Full MSE | Reference MSE | MSE improvement | Full MAE | Reference MAE | MAE improvement |
|---|---|---|---|---|---|---|
| 20261127 | 1.769525822 | 1.763884400 | -0.319829% | 0.792190934 | 0.798228895 | +0.756420% |
| 20261128 | 1.755774849 | 1.763884400 | +0.459755% | 0.797514027 | 0.798228895 | +0.089557% |
| 20261129 | 1.751149736 | 1.763884400 | +0.721967% | 0.792611521 | 0.798228895 | +0.703730% |

The correction improves both mean metrics over its own reference, but by less than one percent. Full memory remains worse than TimeMixer, PatchTST, iTransformer, raw persistence, and Chronos on both mean metrics. DLinear and TSMixer are the only supervised methods it beats in both. Thus a small same-checkpoint correction gain does not satisfy the task's competitive-prediction objective. ILI is population surveillance, not patient-level clinical validation.

## ecb_fx8: all fixed methods and negative results

| Method | Mean MSE | Sample SD | Mean MAE | Sample SD |
|---|---|---|---|---|
| Full memory | 0.012833065 | 0.000088151 | 0.079202645 | 0.000650407 |
| Reference only | 0.012732527 | — | 0.078687559 | — |
| Raw persistence | 0.012120007 | — | 0.075332472 | — |
| DLinear | 0.512460132 | 0.007812644 | 0.316524498 | 0.004572552 |
| PatchTST | 0.504891885 | 0.000906230 | 0.312204905 | 0.000630458 |
| iTransformer | 0.505703832 | 0.000578493 | 0.313190892 | 0.000417792 |
| TSMixer | 0.513675834 | 0.052705152 | 0.385209480 | 0.007557595 |
| TimeMixer | 0.503403859 | 0.000299445 | 0.311797972 | 0.000165149 |
| Chronos-2 native512 | 0.012724069 | — | 0.077328091 | — |

| Reference | Full-memory MSE improvement | Full-memory MAE improvement | Both strictly improve |
|---|---|---|---|
| Reference only | -0.789615% | -0.654596% | No |
| Raw persistence | -5.883311% | -5.137456% | No |
| DLinear | +97.495793% | +74.977404% | Yes |
| PatchTST | +97.458255% | +74.631198% | Yes |
| iTransformer | +97.462336% | +74.711064% | Yes |
| TSMixer | +97.501719% | +79.439072% | Yes |
| TimeMixer | +97.450742% | +74.598088% | Yes |
| Chronos-2 native512 | -0.856615% | -2.424157% | No |

### Same-checkpoint full-memory versus reference-only contributions

| Training seed | Full MSE | Reference MSE | MSE improvement | Full MAE | Reference MAE | MAE improvement |
|---|---|---|---|---|---|---|
| 20261127 | 0.012919354 | 0.012732527 | -1.467325% | 0.079892095 | 0.078687559 | -1.530783% |
| 20261128 | 0.012836676 | 0.012732527 | -0.817980% | 0.079115843 | 0.078687559 | -0.544284% |
| 20261129 | 0.012743164 | 0.012732527 | -0.083540% | 0.078599998 | 0.078687559 | +0.111278% |

The very large margins over all five historical supervised baselines coexist with losses to raw persistence, Chronos, and the model's own reference on both means. MSE worsens with the correction for every seed; only the third seed shows a small MAE gain. Historical baselines use clip 3/lookback 32 while this model uses clip 6/lookback 64. These observations do not identify how much of the gap is caused by preprocessing, reference fitting, or architecture; a matched intervention would be needed. The current gap is not evidence that adaptive tree control is efficient or that the memory correction drives the improvement.

## weather_clean: all fixed methods and negative results

| Method | Mean MSE | Sample SD | Mean MAE | Sample SD |
|---|---|---|---|---|
| Full memory | 0.076116295 | 0.000517863 | 0.116823498 | 0.001956754 |
| Reference only | 0.075550636 | — | 0.114561491 | — |
| Raw persistence | 0.095598815 | — | 0.101529411 | — |
| DLinear | 0.082743844 | 0.000413125 | 0.124377449 | 0.001873555 |
| PatchTST | 0.078833828 | 0.000482740 | 0.101246554 | 0.000568206 |
| iTransformer | 0.079443246 | 0.000230003 | 0.101901217 | 0.000145908 |
| TSMixer | 0.082083757 | 0.001565816 | 0.127056166 | 0.004744950 |
| TimeMixer | 0.079004857 | 0.000577286 | 0.101737811 | 0.000927843 |
| Chronos-2 native512 | 0.084562941 | — | 0.088598492 | — |

| Reference | Full-memory MSE improvement | Full-memory MAE improvement | Both strictly improve |
|---|---|---|---|
| Reference only | -0.748716% | -1.974491% | No |
| Raw persistence | +20.379458% | -15.063701% | No |
| DLinear | +8.009718% | +6.073409% | Yes |
| PatchTST | +3.447166% | -15.385159% | No |
| iTransformer | +4.187834% | -14.643869% | No |
| TSMixer | +7.269966% | +8.053657% | Yes |
| TimeMixer | +3.656183% | -14.828003% | No |
| Chronos-2 native512 | +9.988590% | -31.857208% | No |

### Same-checkpoint full-memory versus reference-only contributions

| Training seed | Full MSE | Reference MSE | MSE improvement | Full MAE | Reference MAE | MAE improvement |
|---|---|---|---|---|---|---|
| 20261127 | 0.075827420 | 0.075550636 | -0.366356% | 0.115024510 | 0.114561491 | -0.404167% |
| 20261128 | 0.076714159 | 0.075550636 | -1.540058% | 0.118906892 | 0.114561491 | -3.793073% |
| 20261129 | 0.075807307 | 0.075550636 | -0.339734% | 0.116539090 | 0.114561491 | -1.726234% |

The model improves mean MSE over all five supervised baselines and Chronos, but loses mean MAE to PatchTST, iTransformer, TimeMixer, raw persistence, and Chronos. Its correction worsens both MSE and MAE relative to the same-checkpoint base for all three seeds. This is a clear negative result for the added correction under the frozen setting, despite the favorable MSE ranking. The goal of simultaneous dual-metric gains remains unmet; do not describe MSE-only progress as a dual improvement. This comparison uses the cleaned data identity throughout, without comparing incompatible old/raw standardized scales.

## etth2: all fixed methods and negative results

| Method | Mean MSE | Sample SD | Mean MAE | Sample SD |
|---|---|---|---|---|
| Full memory | 0.083155262 | 0.000890405 | 0.198290462 | 0.001541314 |
| Reference only | 0.083263190 | — | 0.198851686 | — |
| Raw persistence | 0.138819228 | — | 0.257244845 | — |
| DLinear | 0.089833361 | 0.000318976 | 0.205695343 | 0.000184679 |
| PatchTST | 0.085168689 | 0.000211009 | 0.197847095 | 0.000484841 |
| iTransformer | 0.087909111 | 0.001547657 | 0.202257491 | 0.002019775 |
| TSMixer | 0.089972463 | 0.001422994 | 0.206552667 | 0.002417828 |
| TimeMixer | 0.086689786 | 0.000820483 | 0.200275479 | 0.000509641 |
| Chronos-2 native512 | 0.073648554 | — | 0.174666202 | — |

| Reference | Full-memory MSE improvement | Full-memory MAE improvement | Both strictly improve |
|---|---|---|---|
| Reference only | +0.129622% | +0.282233% | Yes |
| Raw persistence | +40.098167% | +22.917615% | Yes |
| DLinear | +7.433874% | +3.599927% | Yes |
| PatchTST | +2.364045% | -0.224096% | No |
| iTransformer | +5.407685% | +1.961375% | Yes |
| TSMixer | +7.576985% | +4.000048% | Yes |
| TimeMixer | +4.077209% | +0.991144% | Yes |
| Chronos-2 native512 | -12.908207% | -13.525376% | No |

### Same-checkpoint full-memory versus reference-only contributions

| Training seed | Full MSE | Reference MSE | MSE improvement | Full MAE | Reference MAE | MAE improvement |
|---|---|---|---|---|---|---|
| 20261127 | 0.084073299 | 0.083263190 | -0.972950% | 0.200050060 | 0.198851686 | -0.602647% |
| 20261128 | 0.082295335 | 0.083263190 | +1.162405% | 0.197179343 | 0.198851686 | +0.841000% |
| 20261129 | 0.083097153 | 0.083263190 | +0.199412% | 0.197641982 | 0.198851686 | +0.608345% |

The mean MSE is below all five supervised baselines; mean MAE is slightly above PatchTST, so the small negative MAE percentage must remain visible. The correction improves both means over its own reference, but only two of three seeds improve both individually; the first seed worsens both. Full memory beats raw persistence on both means and loses to Chronos on both. Context and nominal training steps are closer to the historical phase-2 supervised protocols, but the new loss/selection procedures and additional development differ. ETTh2 is no longer untouched confirmation at this stage.

## Mechanistic and statistical interpretation

The 18 full/base comparisons are legitimate within-checkpoint execution comparisons: each pair uses the identical checkpoint hash, data task, and origin count, with the correction branch present or absent. Six pairs improve both metrics, and no dataset improves both in every seed. This measures the realized contribution of the learned correction at those frozen weights; it does not isolate a tree topology, prove a contraction theorem empirically, or estimate the performance of a separately optimized base-only model. The deterministic base across three labels contributes no additional independent base-training samples.

Across different neural methods, numerical seed equality does not create matched stochastic realizations or an experimental paired-randomization design. We report means, sample SD, and differences of means without paired-method tests, p-values, or confidence claims. The first seed's participation in configuration selection also differs from the two later seeds. Three runs do not reliably characterize tuning, time-series dependence, or cross-domain uncertainty. The two finance datasets are related; six task counts are not six independent domain draws.

## Budgets, preprocessing, and the external foundation model

For the original five tasks the historical supervised baselines use 32-step bounded contexts, clip 3, two learning-rate candidates, 300 optimizer steps per trial, and bounded-model-scale validation MSE. Four new selected tasks use context 64/clip 6; ILI retains 32/3. Stage 3 uses four reference/loss candidates and a two-metric checkpoint-selection score. The candidate-budget difference and prior representation/HPO work are real development expenditures, not erased by identical test targets. Parameter counts, recurrent warmup work, ridge fitting, and optimizer costs are not equalized here.

ETTh2 supervised baselines use context 64/clip 6, four learning-rate candidates, 1000 steps, and unclipped standardized validation MSE. The new model uses four different reference/loss candidates, normalized minimax MSE/MAE selection, and additional development after its test was seen. Even in this closer setting, matching nominal steps or scored targets does not prove equal total compute or objective parity.

Chronos uses the predeclared native_raw512 protocol: up to 512 observed raw values, external pretrained weights, no task-specific fitting, and a fixed median forecast. The pretraining data's overlap with these series remains unresolved. Zero task-training steps do not mean zero training budget. Its median is naturally associated with absolute error, whereas conditional-mean estimates minimize squared error; this does not invalidate either recorded metric, but the point-prediction rule must remain fixed rather than being tuned on test results.

## Resource-efficiency conclusion

No new adaptive-controller versus full-retain or uniform-replay cost experiment was performed in this stage. Only full_retain, base, and persistence_raw were evaluated for the new selected checkpoints. Accordingly this report makes no new controller-efficiency, speed, memory-saving, or total-objective superiority claim. Earlier complete-ledger cost conclusions remain separate and are not invalidated by a forecasting MSE reduction. Do not transfer a cost margin between different checkpoints or compare bounded total objectives across different clipping targets.

## What this phase resolves and leaves open

The finite protocol executed completely and exposed a clear distinction: the overall predictor can beat several fixed supervised-adapter protocols while its learned memory correction adds little or causes harm. Dual-metric gains over all five supervised baselines occur on only three of six tasks; financial persistence, ILI performance, Weather MAE, ETTh2 MAE against PatchTST, and the foundation-model gap remain unresolved. No result is discarded. Validation's dual-nonworse rule did not imply a universal test improvement.

Further independent evidence would require a genuinely unused task or future time segment and a new frozen protocol. These six tests must not become a repeatedly optimized selection signal presented afterward as independent confirmation. The present results do not by themselves establish novelty, universal generalization, theoretical completeness, or a publication tier.

## Provenance of this independent review

Original source files remained byte-identical throughout the review. The source hashes below identify precisely which lightweight exports and protocol were read; the original manifest retains the deeper experiment-file hashes and recorded source/reload audits.

| Input file relative to workspace | SHA256 |
|---|---|
| work\dataset_review\reports\dataset_comparison\run_metrics.csv | 697e346743967ce2ad78c75bca019fce77f88a4714ff6a123e3194fed02c0db4 |
| work\dataset_review\reports\dataset_comparison\aggregate_metrics.csv | e6620fc1ea87d661823c81b824695f7b7dd450850da90ea53bae19a6d5931eb2 |
| work\dataset_review\reports\dataset_comparison\improvement_percentages.csv | 471ba1adb806a324eeffd52e98c10a2fc04a597d7f3a0d8b81a899f4054f537f |
| work\dataset_review\reports\dataset_comparison\best_supervised_by_metric.csv | 3b7693b0f8dc37864556eb3dd5add91b883e3136d0afc56ccc4dc522e6929c33 |
| work\dataset_review\reports\dataset_comparison\RESULTS.md | 63dae11f9ddd589b95e5e9a0984cd131af5ca614336bcaf0e3a1af87dda3c881 |
| work\dataset_review\reports\dataset_comparison\manifest.json | 7419d31a600eeb457401d2ba5e9c1ce2759384c7d96783fa5448b75c0c40d5dd |
| ReMemTree-dataset\docs\DATASET_REFINEMENT_PROTOCOL.md | af6cf8dc3c70be25204c519be4175976c61d37d7e2bc00daddac2b3407e294c3 |
| ReMemTree-dataset\reports\local_dataset_delivery_verification.json | 93b5b5e2bab628d0712079d9a07687f6233406b8e02d7926f678200a93a50873 |
| ReMemTree-dataset\results\dataset_refinement\etth1\etth1\selection.json | d6e71b9084cc35a2ad1a8a9a7864812a4ce5159a8cb8d29d9fd8cc06890794be |
| ReMemTree-dataset\results\dataset_refinement\exchange_rate\exchange_rate\selection.json | 28341f099f7d2eebbc4c1af2cb5c4ec7d38c1e4abba36431e6bfcb170c680d9d |
| ReMemTree-dataset\results\dataset_refinement\illness\illness\selection.json | 6003e8fcfc91dd6f390fc5c00726dbc2df68fcf8c8632b047f2e3991605ea490 |
| ReMemTree-dataset\results\dataset_refinement\ecb_fx8\ecb_fx8\selection.json | 21c7dbf0e85e7d241a07ef8cecf9b8d518a88c5e154acb05b88e04280d744f0d |
| ReMemTree-dataset\results\dataset_refinement\weather_clean\weather_clean\selection.json | 76d0368f4815beca918d19a46d02455be3addb65952d2521cb8509a1ae9eea57 |
| ReMemTree-dataset\results\dataset_refinement\etth2\etth2\selection.json | 5d986762fcc7f236874be3c4442c44e0ca681874c03c15ada1cb6f8bf0fdf482 |

The calculation helper remains at `work/dataset_review/recompute_interpretation.py` in the local workspace; it is not included in the Git repository. The accompanying `interpretation_recalculation.json` preserves unrounded reconstructed values, all 18 same-checkpoint pairs, exact count checks, and maximum table discrepancies. These are new review artifacts, not replacements for the sealed original manifest or results.
