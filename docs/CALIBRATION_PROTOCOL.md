# Phase 4: matched reference refinement and bounded directional calibration

Declared before this phase's neural training on 2026-11-29 (Asia/Shanghai). This is continued development on six previously observed test sets, not independent confirmation. The aim is to improve MSE and MAE together without hiding regressions or weakening the comparison. No improvement on future data is guaranteed.

## 1. Completed development evidence

The training/validation-only reference probe compared 270 fixed configurations: for each of six datasets, half/original/double history length, ridge strengths {0.01,0.1,1,10,100}, and persistence-prior strengths {0,0.5,1}. Its 72 shared configurations reuse the original 72-candidate diagnostic exactly; they are not extra independent experiments. All candidates and negative outcomes are retained in `reports/phase4_diagnosis`. Selection requires both validation metrics to be no worse than the actual old reference, then minimizes the maximum relative error. The control's actual ILI ridge is 0.1, not 1.

A separate diagnosis replayed validation for 18 existing phase-three checkpoints. It tested five fixed global memory gains and two fixed-start directional calibration optimizations per checkpoint. These are reused-validation fits, not test evidence. The new study retrains memory after changing its reference; it never places an old tree on a newly fitted reference.

| Dataset | Refined history length | Ridge strength | Persistence-prior strength |
|---|---:|---:|---:|
| etth1 | 64 | 1 | 0.5 |
| exchange_rate | 32 | 10 | 1 |
| illness | 16 | 0.01 | 0.5 |
| ecb_fx8 | 128 | 100 | 1 |
| weather_clean | 32 | 10 | 1 |
| etth2 | 64 | 0.1 | 1 |

The exact selection file is `configs/calibration_reference_selection.json`, bound to its original probe design, completion record and per-task evidence hashes. No additional reference/window search is permitted after this neural study starts.

## 2. Task, control and neural training

All tasks retain their actual CSV, columns, masks, training-only scaler, chronological split, and single multivariate target at lead D=4. Weather's 81 training sentinels remain missing labels, with causal past-only input filling. No rain events or unfavorable test rows are removed.

Each task has two arms. **Control** uses the actual first-seed, validation-selected phase-three configuration. **Refined** changes only the reference history length, ridge strength and prior strength in the table. All other settings, including clip, bounds, neural dimensions, learning rate, loss, burn-in, scoring length and step budget, inherit Control. The five older tasks train 300 steps and ETTh2 trains 1000 steps. Three new seeds are fixed as 20261130, 20261201 and 20261202. Both arms train from scratch for every seed: 6 tasks x 2 arms x 3 seeds = **36 complete neural trainings**. CPU, debug mode and one numerical thread are used. Changing history length changes input shapes; matching seed integers does not establish identical initial arrays or a paired randomization experiment.

Before new training, independently reload each task's phase-three source checkpoint twice and predict its complete validation segment. Save its positive unclipped-standardized MSE and MAE as fixed denominators. Every new checkpoint is selected by the minimum of the maximum relative MSE and MAE, with strict ties retaining the earliest step. Complete the whole declared training budget and all scheduled validation checks; do not stop training at a retrospectively best step.

Reference fitting minimizes the sum of observed per-output squared residuals plus ridge strength times the squared distance from a times the fixed current-value persistence matrix. The intercept is penalized around zero. The final matrix folds the prior into its current-input columns before the existing radial projection. The midpoint a=0.5 is explicit `base_mode=persistence_prior` with `reference_prior_strength=0.5`; legacy level and persistence_delta retain their old numeric paths. This changes the fitting prior, not the linear hypothesis class or the deployment matrix-multiplication cost. Additional offline fitting work is recorded.

## 3. Bounded directional calibration

For each first-seed arm, finish neural training and fix its selected checkpoint before fitting calibration. Keep the reference, encoder, state updater, Haar directions and all learned weights frozen. Multiply direction j's scalar correction outside tanh by a fixed gain g_j in [0,1]. Do not rescale output variables directly: that would generally destroy orthogonality.

Calibration minimizes the larger of validation MSE/full-model MSE and validation MAE/full-model MAE over the gain box. The solver is SciPy SLSQP with an epigraph scalar q in [0,1], maximum 300 iterations and ftol=1e-10. Two starts are fixed: all gains equal to one, and the best eligible global gain in {0,0.25,0.5,0.75,1}. MSE gradients and deterministic sign-residual MAE subgradients use the fixed validation arrays. Record every attempt, status, message, iterations and actual costs. Numerical success is not a proof of a globally exact optimizer.

Candidate gains must pass bounds/finiteness and raw, nonsmoothed MSE/MAE nonworsening after conversion to the actual checkpoint dtype. The numerical epigraph-constraint residual tolerance is 1e-8; it is not permission to worsen either actual metric. Successful feasible candidates are ordered by exact minimax score, squared distance to all-ones, then start index. If none passes, use all-ones. Gains of zero suppress corresponding corrections; an all-zero winner is explicitly reference-only, not evidence that memory works.

Save a separate derived checkpoint and provenance linking it to its unchanged trained parent. Reload the derived checkpoint twice and verify validation predictions. This is a deployment calibration step, not another optimizer training run. The other two seeds in each arm apply that arm's first-seed gain vector unchanged. They do not refit gains, select gains from their own validation, or fall back according to their validation scores. Report any resulting deterioration.

For each task, the primary arm is Refined/calibrated only if both first-seed validation metrics are no worse than Control/calibrated and at least one is strictly better; otherwise it is Control/calibrated. This selection is fixed before additional-seed test results and is not repeated per seed or metric. Both arms and all ablations remain in the final report.

Fixed gains preserve direction orthogonality, the original amplitude upper bound and the state contraction. Original larger recovery constants remain conservative; any tighter reported constants must include the actual gains consistently. Gain-array bytes, gathers, multiplications and calibration fitting work are charged explicitly. This phase does not establish a new theorem or a new adaptive-controller resource advantage.

## 4. Stronger input-matched supervised baselines

Run all five pinned official adapters: DLinear, PatchTST, iTransformer, TSMixer and TimeMixer. For each task, use the primary arm's validation-selected history length, the same clip, CSV, columns, scaler, target indices, horizon and mask. Baseline architecture defaults match the previous explicit confirmation setup: d_model=64, d_ff=128, two encoder layers, four heads, dropout=0.1; TimeMixer uses moving-average decomposition and three average-pooling scales of width two. The minimum allowed window is 16, so the coarsest TimeMixer scale has at least two points.

Each method gets all four learning rates {0.0001,0.0003,0.001,0.003} on the first seed, followed by the chosen rate on the other two seeds: 6 tasks x 5 methods x (4 candidates + 2 repetitions) = **180 new baseline trainings**. Strict trial-index ties select the earliest listed rate. Baselines use the same fixed-denominator validation minimax criterion as the own models, with strict earliest-step checkpoint ties. Their original masked coordinatewise MSE training objective and zero baseline L2 are retained. They use CUDA, debug mode, one numerical thread, batch size 256, and the same per-task step budget/validation frequency as the own-model task. The own model scores 16 windows x 16 positions = 256 future vectors per step; this is a count match, not equal compute, training objectives or prior development budget.

All historical baseline outcomes remain available; the new input-matched protocol is the prespecified main comparison, not whichever old/new score is favorable. No baseline loses the previously available learning rate 0.003. Original-paper long-horizon recipes, pretraining budgets, and a claim of SOTA are outside this finite direct-vector protocol. Official Chronos-2 native_raw512 remains a separately labeled fixed historical supplement with external pretraining and different context; no test-based switch between its protocols is allowed.

## 5. Freeze, evaluations and reporting

Before any new test forward pass, verify all 36 own-model trainings, 36 derived calibration checkpoints, 180 baseline trainings, all learning-rate and arm selections, masks/scalers/CSV identities, all source files and this protocol. Freeze the complete registry. Failed or partial directories are retained and block completion; they are never silently overwritten or counted as finished.

Per task and seed, evaluate Control/full, Control/calibrated, Control/base, Refined/full, Refined/calibrated, Refined/base, and one raw-persistence record. This is **126 own-model/attribution evaluations**, including explicitly deterministic duplicated seed provenance for base/persistence. Evaluate the five selected supervised methods on all three seeds and six tasks: **90 baseline evaluations**. There are 216 new test evaluations in total. The primary-model summary references the frozen arm selection; it does not generate additional independent prediction records. All saved checkpoints are independently reloaded for test prediction verification against the real source labels, dates and origins.

Report both metrics, every task, all seeds, both uncalibrated arms, reference-only controls, calibrated arms and full baseline tables. Standard deviation across training seeds is not a time-series confidence interval. Include calibration success/fallback counts, nonzero gain counts, first-seed versus fixed-gain repetitions, and phase-three/current comparisons with their different selection histories. The main improvements must not be attributed to memory when the reference-only model accounts for them. Price-proxy results cannot be transferred between different clips or checkpoints. A future untouched task or time period is required for new independent confirmation.
