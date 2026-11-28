# Figure Catalog and Evidence Conventions

This module contains 50 distinct, question-driven figure types. All read data from saved experiment artifacts. Missing evidence is explicitly marked `skipped`; curves are never fabricated. Each successful figure produces PNG and PDF files and records input-file SHA256 hashes. Figures support empirical checks of theoretical assumptions and execution mechanisms; they do not replace theorem proofs.

## Running the plots

```bash
python -m rememtree.plots --results results --output figures --strict
python -m rememtree.plots --results results --output figures_selected --only F11 F21 F37 F38 F39
```

Inspect `generated/skipped/error` statuses and notes in `figure_manifest.json`, then read `INDEX.md`. `--strict` fails on unexpected plotting errors; missing optional experimental data still receives an explicit skip record. The default representative trajectory first prioritizes the main-comparison role, then ReMemTree (`adaptive`), and finally directory-name order. It does not select the best case by test score. F01–F06 aggregate only `benchmark` when `suite_role` is present and reject duplicate task/method/seed entries. Legacy artifacts without roles explicitly require manual review. F41 intentionally displays the worst event and says so in its title.

## 50 figure types

| ID | Figure | Question | Required actual records |
|---|---|---|---|
| F01 | Forecast error across tasks | Which methods perform well on matched tasks? | metrics.json: mse |
| F02 | Skill relative to the saved reference | Does the correction improve its own reference prediction? | predictions.npz: baseline |
| F03 | Matched-task rank map | Are results consistent across tasks? | metrics.json: >=2 models on common tasks |
| F04 | Seed sensitivity | How much does initialization affect results? | metrics.json: >=2 seeds per group |
| F05 | Horizon response | How does difficulty change with prediction lead? | metrics.json: >=2 horizons |
| F06 | Error-cost tradeoff | Is lower error worth its complete accounted cost? | metrics.json: resource_cost,mse |
| F07 | Training and validation trajectories | Did optimization stabilize before selection? | train_log.csv: train_loss,val_mse |
| F08 | Optimization-validation phase portrait | Does fitting training data continue to improve validation? | train_log.csv: train_loss,val_mse |
| F09 | Gradient norm trace | Were gradients finite and stable? | train_log.csv: grad_norm |
| F10 | Learning-rate schedule | Which optimization schedule was actually used? | train_log.csv: lr |
| F11 | Prediction and truth overlay | What does a fixed unselected test interval look like? | predictions.npz |
| F12 | Signed residual timeline | When are predictions systematically high or low? | predictions.npz |
| F13 | Residual distribution | Are errors asymmetric or heavy-tailed? | predictions.npz |
| F14 | Prediction-truth joint density | Are scale and extreme values represented correctly? | predictions.npz |
| F15 | Binned regression reliability | Do predicted levels correspond to observed average levels? | predictions.npz |
| F16 | Per-variable error | Which variables benefit or suffer? | predictions.npz |
| F17 | Residual dependence map | Does unexplained cross-variable structure remain? | predictions.npz: >=2 variables |
| F18 | Residual autocorrelation | Is temporal dependence left in prediction errors? | predictions.npz |
| F19 | Residual frequency spectrum | Which error timescales remain? | predictions.npz |
| F20 | Absolute-error ECDF | How frequent are large point errors? | predictions.npz |
| F21 | Cumulative gain ledger | When does the model accumulate improvement over reference? | predictions.npz: baseline |
| F22 | Rolling prediction error | How does performance change across the stream? | predictions.npz |
| F23 | Error by target-change magnitude | Are abrupt changes associated with forecast failures? | predictions.npz |
| F24 | Latency tail distribution | What do typical and tail prediction costs look like? | trace.csv: wall_ms |
| F25 | Latency versus actual updates | Does work count explain runtime? | trace.csv: update_calls,wall_ms |
| F26 | Memory component ledger | Do controller and archive dominate node storage? | trace.csv: memory_bytes,controller_bytes,archive_bytes |
| F27 | Controller overhead share | How much runtime is spent choosing structures? | trace.csv: controller_ms,wall_ms |
| F28 | Active versus resident nodes | How much selected computation is kept in memory? | trace.csv: active_nodes,resident_nodes |
| F29 | Replay work ledger | When is computation spent reconstructing memory? | trace.csv: update_calls,replayed_steps |
| F30 | Selected-node activity raster | Which output tasks receive resources over time? | selected.csv: block,node; trace.csv: block |
| F31 | Replay precision map | Does the controller allocate different recovery lengths? | selected.csv: block,node,w; trace.csv: block |
| F32 | Selection-probability distribution | Are rare sampled choices producing large inverse weights? | selected.csv: pi |
| F33 | Correction-coefficient raster | How do selected tasks modify predictions? | selected.csv: node,coefficient,origin or block |
| F34 | Node duty-cycle profile | Which residual directions are used most often? | selected.csv: block,node; trace.csv: block |
| F35 | Resident/replay mode composition | How does execution policy change over blocks? | selected.csv: block,node,mode; trace.csv: block |
| F36 | Memory-age distribution | Are old summaries actually retained? | selected.csv: age,mode |
| F37 | Recovery certificate audit | Do measured state errors stay below the claimed bound? | theory_checks.csv: state_error,state_bound,w |
| F38 | Recovery-length response | How tight is the exponential restoration bound? | theory_checks.csv: w,state_error,state_bound |
| F39 | Prediction sensitivity audit | Does restoration error propagate to outputs as bounded? | theory_checks.csv: coefficient_error,coefficient_bound,w |
| F40 | Paired temporal bootstrap gain | Is the observed gain stable to resampling time blocks? | predictions.npz: baseline; sufficiently long test stream |
| F41 | Worst-error event profile | Which failures dominate aggregate error? | predictions.npz |
| F42 | Configuration sensitivity | Does a conclusion survive different resource budgets? | metrics.json: varying config K or W, same task/model |
| F43 | Paired execution ablation | Which implemented execution changes alter performance for the same trained predictor? | metrics.json: ablation,seed,checkpoint_sha256,data_sha256 |
| F44 | Artifact evidence coverage | Which claimed experiments have auditable evidence? | metrics.json run directories |
| F45 | Train-validation MSE gap | Does supervised fitting generalize to the held-out validation period? | train_log.csv: train_mse,val_mse |
| F46 | Node mode-switch transitions | How often does structure actually split, close or change execution? | selected.csv: block,node,mode; trace.csv: block |
| F47 | One-step contraction audit | Do two initial states move closer under the same new input? | contraction_checks.csv: before_distance,after_distance,contraction_bound,node |
| F48 | Recovery-to-loss bound audit | Does the one-direction forecast-loss change fit the propagated bound? | theory_checks.csv: loss_difference,loss_bound,w |
| F49 | Uncorrectable common-direction floor | How much common-direction error cannot be removed by a fixed zero-sum correction? | graph_zero_sum=true; predictions.npz: y_true,y_pred,baseline; zero-sum checks pass at all origins |
| F50 | Frozen-trajectory break-even regions | At which positive prices does the saved adaptive action trajectory have lower total cost than full residency or uniform replay? | benchmark adaptive/full_retain/uniform_16; same checkpoint/data/task/seed/prediction indices; complete cost ledger |

## Input conventions and interpretation limits

- `metrics.json`: `dataset/model/seed/horizon/suite_role/mse/mae/resource_cost/config`. Main-result MSE compares against standardized but unclipped labels. Scalars such as K, W, H, and kappa in `config` support sensitivity plots. Different methods, leads, and data subsets cannot be merged into the same task. Upstream methods with `resource_cost=null` are excluded only from cost plots, with the reason recorded; they are not assigned zero cost.
- `predictions.npz`: at least `y_true/y_pred`, two-dimensional `[number of forecast origins, number of variables]`; preferably also `baseline/persistence/origin/target_index`. These main arrays use the standardized scale, `model_*` the bounded theoretical scale, and `raw_*` original units. Invalid shapes or nonfinite values are errors, not observations to silently delete to improve results.
- `train_log.csv`: `step/epoch/train_loss/train_mse/val_mse/lr/grad_norm/seconds`. `val_mse` may be empty between validation steps. When training loss includes regularization and uses vector SSE, F07 uses separate vertical axes; F45 compares only like-for-like coordinate MSE.
- `trace.csv`: `origin/block/loss/active_nodes/resident_nodes/update_calls/replayed_steps/memory_bytes/controller_bytes/archive_bytes/wall_ms/controller_ms`. `memory_bytes` is a total that may already include the controller/archive; F26 does not stack them again. `wall_ms` should include controller time, otherwise F27's ratio is uninterpretable.
- `selected.csv`: `block/node/mode/w/coefficient/pi/age`, preferably with `origin`. It should include every selected node in every block; otherwise absence from the table cannot mean “not selected” in F30/F34. Empty-configuration blocks must remain in `trace.csv`; denominators cannot count only nonempty blocks.
- `theory_checks.csv`: at least `node/w/state_error/state_bound/coefficient_error/coefficient_bound`. Values must come from computations using actual frozen models and reference trajectories with identical inputs. Do not plot only theoretical formulas and label them measured recovery errors.
- `contraction_checks.csv`: `node/before_distance/after_distance/contraction_bound`; both initial states must receive the same current input. F48 additionally needs `loss_difference/loss_bound/w` from `theory_checks.csv`, corresponding to a loss check that changes just one node while keeping other coefficients at their full-history values.
- `reload_check.json`: a reload-verification report, possibly including `max_abs_diff/atol/rtol/passed/checkpoint_sha256`. F44 checks only file presence; presence is not treated as proof of passing verification.

Figures use English labels to avoid missing Chinese fonts on the server; the accompanying original documentation is in Chinese. PNG files support browsing, while PDF preserves text and lines for paper layout. Long heatmaps reduce displayed axis labels only, without removing the data used for coloring.

## Claims these figures do not support

1. F15 checks binned mean consistency for point predictions; it is not probabilistic calibration or clinical diagnostic accuracy.
2. F21's cumulative error difference is an actual comparison, not a worst-case regret upper bound from the system theorem.
3. F23 uses realized target changes for retrospective diagnosis; it does not provide future change magnitudes to the online model.
4. F37–F39 and F47–F48 are finite numerical audits. They neither replace proofs nor turn floating-point experiments into formal certification for all real-valued inputs.
5. F40's temporal-block bootstrap fixes the trained model. It does not encompass all training-seed uncertainty or automatically guarantee coverage for arbitrary nonstationary sequences.
6. F42's observed-range bands show sample minima/maxima, not confidence intervals. The program matches other recorded execution/capacity parameters; unrecorded confounders still need examination. F43 interprets execution ablations only when seed, checkpoint hash, and data hash match. Different trained backbones cannot masquerade as such a pair.
7. F44 shows audit-material coverage, not accuracy or resource superiority, and must not count as one of “50 pieces of evidence for performance improvement.” Above 32 runs it displays file-availability proportions by role and method. Complete per-run presence records remain in the manifest's `evidence_records`; reducing the figure does not lose the inventory.

## F49: Architectural error floor in the common direction

`p` is the variable count, `t` the forecast origin, `Y_t` the standardized but unclipped true target, `b_t` the reference prediction already issued, and `ŷ_t` the final prediction. Define the correction `r_t = ŷ_t - b_t` and common residual `μ_t = mean(Y_t - b_t)`, where `mean` averages over variables only. Fixed zero-sum directions imply `sum(r_t)=0`. Consequently the mean of the error vector must be `-μ_t`.

Let `1_p` be the length-`p` vector of ones. The error with its common mean removed is `v_t = ŷ_t - Y_t + μ_t 1_p`, which is orthogonal to `1_p`. Coordinate mean squared error at each origin satisfies:

\[
\mathrm{MSE}_t=\frac1p\|\hat y_t-Y_t\|_2^2
=\mu_t^2+\frac1p\|v_t\|_2^2\ge\mu_t^2.
\]

The program checks at every origin that the saved prediction correction sums approximately to zero and that MSE does not fall below the bound beyond numerical tolerance. The upper panel shows actual MSE and the floor; the lower panel shows `cumulative μ_t² / cumulative MSE_t`, undefined when the denominator is zero. Every origin participates in verification. Long trajectories are plotted with fixed-stride thinning only, without choosing low-error intervals.

Only runs explicitly recording `graph_zero_sum=true` are selected. A complete basis containing the common-mean direction does not satisfy this figure's assumptions; skip it or use retained original contrast-basis runs. Inapplicability is not model failure. Candidate new versions may appear in formal results only after actual training, validation selection, and testing.

This is an expressiveness restriction of a **fixed reference prediction with a zero-sum correction architecture**, not an irreducible data-noise lower bound or a guarantee of forecasting success. Other architectures that can modify the common-mean direction are not subject to the same restriction. The bound does not require clipped labels, but it cannot substitute for the assumptions of other bounded system theorems. Finite floating-point checks are not interval-arithmetic certification.

The common mean here averages training-standardized coordinates; it is not a physical average of variables with different original units. This distinction is particularly important for mixed financial, meteorological, or physiological variables.

## F50: Cost break-even regions for fixed realized trajectories

This figure uses the first main-comparison task ordered by dataset, lead, and seed; it does not switch to a more favorable task based on test error. It requires `adaptive`, `full_retain`, and `uniform_16` runs with the same checkpoint, data, task, seed, and forecast/label time indices. Missing paired evidence causes a skip; inconsistent ledgers cause an error.

For any completed run, `L` is total squared error from saved predictions on the bounded model scale, `M` is cumulative numeric payload in “8-byte words × prediction/waiting time,” and `C` is the declared cumulative scalar-work proxy. The program uses:

\[
M=\sum_t\frac{\texttt{memory\_bytes}_t}{8}
+\texttt{cleanup\_retained\_payload\_word\_steps},\qquad
C=\texttt{total\_operation\_units}.
\]

Total work includes declared initialization and tail settlement. The program rechecks that actual `model_sse_sum` matches saved predictions and verifies the original `resource_cost = λ_M M + λ_C C`. `λ_M` and `λ_C` are nonnegative prices per word-time and work-proxy unit, respectively. The three paired runs must have identical original prices.

Let `ΔL`, `ΔM`, and `ΔC` be these quantities for the adaptive run minus those for the comparison run. For two fixed trajectories that have already occurred, the exact algebraic condition for a lower adaptive total objective in the positive-price plane is:

\[
\Delta L+\lambda_M\Delta M+\lambda_C\Delta C<0.
\]

Two panels compare against full residency and uniform 16-step replay, showing break-even regions, any equality boundaries, and the original price point. Display ranges are fixed in advance at three orders of magnitude above and below the original positive prices. If an original price is zero, a fixed positive anchor of `10^-6` for storage or `10^-8` for work is used only for display, without selecting a range by score. Numeric differences and ledger-verification errors are saved in the manifest.

**This only reprices already realized action trajectories.** New prices usually change the nodes, modes, and replay lengths selected by the controller. This figure is therefore not an experiment that retrains or reruns policies at new prices, nor a universal superiority proof over all trajectories or expected costs. Unpriced disk I/O, physical RAM, GPU FLOPs, and wall-clock time must not be substituted for these numeric proxies.

Each plotting function addresses a distinct diagnostic question. Figure count does not replace experimental quality. A formal paper should choose a small set of main figures that best explain its conclusions, put the rest in supplementary material, and retain failure cases and complete source data.

## Additional completed stages: R01-R06 and S01-S04

The original 50 types above belong to phase 1. Phase 2 adds six types through `scripts/plot_refinement.py`: all 20 representation candidates (R01), per-task validation gains and regressions (R02), fixed-method test metrics and seed variation (R03), same-checkpoint prediction/resource costs (R04), all learning-rate validation curves (R05), and seven-variable MAE (R06). See [REFINEMENT_REPRODUCTION.md](REFINEMENT_REPRODUCTION.md).

Phase 3 adds four types through `scripts/plot_dataset_refinement.py`: all four candidates' MSE/MAE validation ratios for six tasks (S01), all six tasks' full/reference/persistence test metrics (S02), memory corrections relative to the same checkpoint's reference (S03), and every scheduled validation point for all 24 candidate trainings (S04). See [DATASET_REFINEMENT_REPRODUCTION.md](DATASET_REFINEMENT_REPRODUCTION.md). All four retain regressions and unselected candidates; sample standard deviations are not confidence intervals.

There are 60 distinct completed figure types across the three separate stages, each saved as PNG and PDF. No single default command generates all 60. Historical source identity and artifact requirements are described in [EXPERIMENT_ARCHIVES.md](EXPERIMENT_ARCHIVES.md). These empirical diagnostics do not prove theorems or establish universal superiority.
