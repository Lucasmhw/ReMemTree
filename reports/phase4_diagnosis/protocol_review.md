# Phase-four protocol review: reference fitting, memory calibration, and matched baselines

Status: a recommendation for the parent agent, **not an already frozen experiment protocol**. No new training, test prediction, or model selection was performed by this review. It reads saved training configurations, validation selections and complete training logs. All six historical test sets have already influenced the research direction, so a subsequent experiment remains post-test exploration even if its new candidate selection uses validation only.

## 1. What the actual artifacts establish

`protocol_training_audit.py` checked 36 selected first-seed training records: six own-model records and five supervised baselines for each of six tasks. It read 144 configuration/selection/training-summary/log files, recorded their SHA256 identities in `protocol_training_audit.json`, and verified that the strict earliest minimum of the logged native selection metric agrees with each stored best step. It did not read test metrics or prediction arrays. Native validation scores are not compared across incompatible scales.

| Task | Own phase-three input | Actual reference/loss | Own best step / completed steps | Historical supervised input / selection |
|---|---|---|---|---|
| ETTh1 | L=64, clip=6 | ridge=1, level, MSE | 50 / 300 | L=32, clip=3; bounded validation MSE |
| Exchange Rate | L=64, clip=6 | ridge=1, persistence prior, mixed | 200 / 300 | L=32, clip=3; bounded validation MSE |
| ILI | L=32, clip=3 | **ridge=0.1**, persistence prior, MSE | 275 / 300 | L=32, clip=3; bounded validation MSE |
| ECB FX8 | L=64, clip=6 | ridge=1, persistence prior, MSE | 50 / 300 | L=32, clip=3; bounded validation MSE |
| Weather clean | L=64, clip=6 | ridge=1, persistence prior, MSE | 100 / 300 | L=32, clip=3; bounded validation MSE |
| ETTh2 | L=64, clip=6 | ridge=1, persistence prior, mixed | 450 / 1000 | L=64, clip=6; unclipped standardized validation MSE |

Here L is the observed history-window length. “clip” is the coordinate truncation threshold before bounded-model scaling. “Mixed” means the already defined offline loss `0.8 e^2 + 0.2 (sqrt(e^2+0.01^2)-0.01)`, with bounded-model residual e. The phase-three own-model checkpoint score is the maximum of normalized validation MSE and MAE. This differs from both historical baseline selectors.

For the three currently targeted tasks, the selected historical baseline best steps are:

| Task | DLinear | PatchTST | iTransformer | TSMixer | TimeMixer |
|---|---:|---:|---:|---:|---:|
| ILI, 300 steps | 300 | 200 | 100 | 200 | 200 |
| Weather clean, 300 steps | 300 | 300 | 200 | 300 | 300 |
| ETTh2, 1000 steps | 300 | 750 | 750 | 850 | 650 |

The own-model final-to-best validation-score ratios are 1.042160 for ILI, 1.000215 for Weather and 1.014090 for ETTh2. These are within-method diagnostics, not cross-method error comparisons. The evidence does not justify a blanket claim that more training must improve every model. Several Weather baselines select the last scheduled step, which is a reason to disclose the limited budget, not evidence that their optimum has been reached.

## 2. The reference-prior interpolation is mathematically valid within a precise scope

Let p be the number of output variables, L the history length, q=pL the number of history features, and T the number of training prediction origins. Let X have shape T by (q+1), including the final intercept column. The first p columns represent the current bounded input divided by sqrt(L). Let Y have shape T by p and contain future targets at the declared lead time. Let w_j be the column vector of q+1 regression coefficients for output coordinate j. Let I_j contain exactly the origins with genuinely observed labels for coordinate j; X_j and y_j restrict X and that target column to I_j. Let w0_j have sqrt(L) in the current-input coordinate j and zero elsewhere, including the intercept.

For positive ridge strength lambda and fixed persistence-prior strength a, the proposed objective for coordinate j is

```text
minimize over w_j:
    ||X_j w_j - y_j||_2^2 + lambda ||w_j - a w0_j||_2^2.
```

The first term is a sum, not an average. The intercept remains penalized around zero. Positive lambda makes the normal-equation matrix invertible, giving the unique solution

```text
w_j(a) = (X_j^T X_j + lambda I)^(-1)
         (X_j^T y_j + lambda a w0_j).
```

I is the (q+1)-dimensional identity matrix, and the superscript T denotes transpose. Holding lambda, X, Y and I_j fixed yields

```text
w_j(a) = (1-a) w_j(0) + a w_j(1).
```

This remains true with different missing-label sets for different outputs because it holds for each coordinate separately. It does **not** justify interpolating solutions fitted with different lambda values, masks or feature matrices. With finite-precision arithmetic, equivalent formulas need numerical checks rather than a bitwise-equality claim.

The deployment reference is a radial projection into a Euclidean ball of radius r_b, where r_b is the existing reference-output norm bound. That projection is nonlinear. Interpolating the unprojected coefficient matrices is equivalent to the prior objective; interpolating already projected predictions generally is not. The fixed current input can be causally forward-filled, but a filled future target must never enter I_j as an observed label. Input left-padding and the existing training/validation boundary policy must remain unchanged during this probe.

This adjustment changes a regularization preference within the same linear function class. It is not a new nonlinear expert or a new system theorem. Its main strength is that it is cheap to isolate, its endpoints include existing modes, and its effect is testable.

## 3. Fixed memory gain preserves the bound but can remove the memory mechanism

Let b_t be the reference prediction at origin t; let c_n be the fixed unit, mutually orthogonal output direction associated with node n; let h_n,t be that node's existing scalar correction; and let N be the number of directions. The current correction is r_t = sum_n h_n,t c_n. The proposed fixed gain g in [0,1] gives

```text
yhat_t(g) = b_t + g r_t.
```

If each original coefficient satisfies |h_n,t| <= r_c/sqrt(N), where r_c is the original correction norm budget, then |g h_n,t| obeys the same bound and ||g r_t||_2 <= g r_c <= r_c. The state update is unchanged, so its contraction factor is unchanged. The readout's state-Lipschitz bound scales by g, or the original larger bound can be retained conservatively. Orthogonal squared-error decomposition still holds because g is a fixed scalar and does not mix directions.

The gain belongs **outside** tanh. Multiplying all weights inside the nonlinear readout by g does not implement g times the original output. A precomputed effective amplitude `g * amplitude` can avoid a new per-step multiplication relative to the existing amplitude multiplication, but stored metadata and any actual initialization/readout changes must be counted. If a new scalar buffer is stored, its bytes must be included. Do not silently change the cost ledger, state updater or controller loss.

The value g=0 is exactly reference-only prediction. It is a legitimate validation-selected fallback, but a winning g=0 result is **not evidence that learned memory improves prediction**. The current configuration rejects r_c=0, so forcing g=0 through that field would also bypass a validation contract. Represent gain explicitly, or label the fallback as the existing base variant; do not patch the validation rules merely to mislabel a reference-only model as a successful memory system.

A useful exact diagnostic requires no new fitting. Let e_t=b_t-y_t be the reference residual on a fixed evaluation segment, with y_t the true target on that same scale. Define A=mean_t(||e_t||_2^2)/p, B=mean_t(e_t^T r_t)/p and C=mean_t(||r_t||_2^2)/p. Then

```text
MSE(g) = A + 2 g B + g^2 C.
```

For positive g, the correction strictly improves reference MSE if and only if `2 B + g C < 0`. This distinguishes helpful residual alignment from the correction's own energy. If C=0, the correction cannot change predictions. MAE along the same g is convex but generally favors a different value. Neither the quadratic identity nor convexity supplies a future/test improvement guarantee.

Crucially, the gain diagnosed from an old checkpoint is valid only for that checkpoint's original reference and memory correction. Changing the reference prior or ridge strength changes the residual target that trained the memory. Adding the old correction to a newly fitted reference is a different hybrid, not a correctly trained instance of the same new reference-plus-memory model. Retrain the correction after changing the reference, or label the hybrid as an additional exploratory model and account for it explicitly.

## 4. Are the proposed probes sufficient?

The 4-by-3 reference grid (lambda in {0.01,0.1,1,10}; a in {0,0.5,1}) includes the actual current reference settings for every dataset, including ILI's lambda=0.1. The five-gain grid {0,0.25,0.5,0.75,1} includes both reference-only and unchanged full correction. These are adequate **first diagnostic probes**, not a guarantee that the decisive factors or best architecture have been found.

The reference-only optimum need not be the optimum of a subsequently trained reference-plus-memory model. Separately selecting a reference and a gain from an old checkpoint does not optimize their interaction. Keep the first grid finite, report all outcomes, and carry at most one non-control reference configuration per task into the next neural stage. There is no need to expand lookback, clipping, width, learning rate and loss simultaneously before seeing whether this isolated mechanism helps validation.

Repeated use of the same validation set is an additional development budget. Twelve reference candidates, five gain candidates, checkpoint selection and earlier phases are not “two neural models only.” Source-normalizer ratios fix units; they do not remove selection bias. A first-seed winner can be lucky. Requiring both validation metrics not to worsen guarantees only that observed comparison on that segment, not the other seeds or future times.

As a stability diagnostic, report errors on two fixed chronological halves of validation while preserving a single causal state trajectory through the whole validation segment. Do not reset memory at the midpoint just to change the task. If blockwise nonworsening becomes a selection requirement, declare it before examining those block scores and use it for every task. It remains reused-validation robustness, not fresh confirmation; ILI's short validation segment makes such a gate especially noisy.

## 5. Minimal decisive neural experiment

Recommended scope: the same six datasets, direct D=4 task, original columns/masks/scalers/splits and each dataset's phase-three L, clip, r_b, r_c, neural dimensions, learning rate, loss and step budget. Keep 300 steps for the five older tasks and 1000 for ETTh2 for this mechanism test. Do not selectively add training only where the observed test gap is unfavorable.

1. Complete and seal all reference/gain diagnostic outputs. Select at most one reference refinement per task using a fixed validation rule against that task's **actual existing reference**, retaining the existing setting if no eligible improvement exists. Prefer a single joint MSE/MAE rule rather than separately selecting an MSE model and an MAE model.
2. Freeze a control arm with the actual phase-three selected configuration and a refinement arm differing only in reference lambda and prior a. Train both arms from scratch on the same three newly declared seed identifiers. Six tasks times two arms times three seeds gives 36 neural trainings. If the refinement equals control, deduplicate it and disclose the lower real run count; do not count copied forecasts as independent trainings.
3. For each arm, use the same fixed source MSE/MAE denominators to select checkpoints by the declared minimax score. Denominators must be positive, stored before new training and never recomputed from tests. Complete the entire step budget, retain every scheduled validation row and reload the saved best checkpoint.
4. Diagnose gain on the selected first-seed checkpoint, after that checkpoint has been fixed. Choose one gain per task by a declared rule, then hold it fixed for both later seed repetitions. Avoid optimizing gain separately for every seed while calling all three runs identical selected configurations. Preserve the g=1 outputs and the base outputs as attribution controls. If the claim concerns pure reference change, compare g=1 against g=1 first; any gain-calibrated method is a separately named combined change.
5. A conservative gate can require the combined first-seed candidate to be no worse than the matched first-seed control on both validation metrics; otherwise the declared deployed candidate remains control. Report both arms regardless of this gate. Do not choose the arm again from mean test error or drop a failed second/third seed.
6. Freeze all source, masks, data identities, configurations, selections and checkpoints before any new test forward pass. Evaluate the fixed main method and all declared attribution controls. Keep one set of forecasts for both primary MSE and MAE; no per-metric test-selected ensemble.

The minimal attribution report needs control/full, control/base, refined/full with g=1, refined/calibrated with the fixed selected g, refined/base and raw persistence. Identical variants may share a saved array with explicit provenance, but must not become extra statistical samples. All complete runs remain visible. No new adaptive-controller cost advantage follows from this prediction-focused stage; those policies require their own paired complete-ledger experiment.

Matched numerical seed labels alone do not establish paired training randomness. If a paired-mechanism analysis is desired, verify identical neural initialization and minibatch-sampling substreams across control/refined before their differing reference losses affect updates. Across different external architectures, matching seed integers does not create a paired randomization experiment.

This design can test whether the reference refinement survives new initialization and whether calibration merely suppresses a harmful correction. It still cannot establish independent confirmation on already observed tests. An untouched task or genuinely later period is required for that claim.

## 6. Matching external baselines without weakening them

The five actual supervised baselines are DLinear, PatchTST, iTransformer, TSMixer and TimeMixer. Use all five; do not retain only the currently easy opponents. Match L, clipping, source CSV, columns, scaler, target dates, origin counts and observed-label masks to the own-model task. Use their pinned official implementations and disclose the direct single-future-vector adapter, rather than claiming to reproduce their full original long-horizon paper recipes.

The first five historical tasks are not all input-matched: four own-model tasks use L64/clip6, whereas their old neural baselines use L32/clip3. ETTh2 already has L64/clip6 and a four-learning-rate search. ILI already shares L32/clip3 but differs in model selection and historical search budget. Therefore the old task-performance table remains informative, but it is not an isolated architecture comparison.

Two feasible additions are:

- **100 new baseline trainings:** rerun all five methods on the five older tasks with matched task inputs, two fixed learning rates and two extra repetitions of the validation-selected rate. Retain the full historical ETTh2 four-rate protocol as the predefined ETTh2 baseline source. This improves input matching without discarding a stronger existing validation search. Clearly state the different per-task candidate budgets and own-model additional development.
- **180 new baseline trainings:** all six tasks, all five methods, the existing four-rate grid {0.0001,0.0003,0.001,0.003}, plus two repetitions of each selected rate. This standardizes the baseline search family and includes every historical rate. It is more expensive, and still does not make linear-grid search, neural training time or model classes equal.

If choosing 120 new trainings with two rates for all six tasks, retain the historical ETTh2 four-rate comparison as a separate fixed reference. In particular, its saved validation winners include lr=0.003 for PatchTST and TSMixer. A new grid {0.0003,0.001} removes known validation-winning configurations; it must not replace the old comparison merely because the resulting baseline is easier to beat. Never choose between old and new baseline sources by test performance.

Baselines currently support bounded-model or unclipped-standardized MSE selection, but not the own-model minimax selector. Using unclipped-standardized MSE consistently is already an improvement over old bounded selection, but disclose that the own model uses two metrics. Adding exactly the same fixed-denominator minimax rule to baselines would be a separate implementation change needing regression, logging and checkpoint tests. Do not pretend it exists by relabeling saved MSE scores. Retain the baseline's original MSE training criterion unless a separate loss comparison is prespecified.

Own training uses 16 windows times 16 scored positions = 256 supervised future vectors per step; baseline batches use 256 future vectors per step. This aligns a count, not total compute, history accesses, parameter count, per-coordinate loss normalization or the amount of duplicated/overlapping supervision. Runtime and peak memory must be measured separately, and historical CPU/GPU speed findings must not be extended to these new shapes without measurement.

## 7. Recorded baseline training-time budget

The following estimates use the saved `training_seconds` of each selected first-seed baseline training, then multiply each task's five-method sum by four runs per method. The evidence is in `protocol_baseline_budget.json`. These are historical wall times, sometimes under concurrent execution, and exclude orchestration, additional audits, transfer, output rendering and any increase from L32 to L64. They are **not a promised ETA or a hardware benchmark**.

| Task | Historical five-method first-seed sum, seconds | Four-run-per-method sum, hours |
|---|---:|---:|
| ETTh1 | 296.6 | 0.330 |
| Exchange Rate | 216.6 | 0.241 |
| ILI | 86.7 | 0.096 |
| ECB FX8 | 151.3 | 0.168 |
| Weather clean | 108.4 | 0.120 |
| ETTh2 | 315.7 | 0.351 |

The naive serialized total for 120 baseline runs is 1.306 hours of recorded training time; the analogous 180-run scaling is approximately 1.959 hours. The 100-run option excluding new ETTh2 training is approximately 0.955 hours before changed contexts and overhead. TimeMixer dominates several historical task totals. Keep GPU scheduling bounded and record actual wall time; overlapping runs cannot be treated as isolated method speed measurements.

## 8. Required checks before execution

- Same-design normal-equation equivalence for prior a=0, 0.5 and 1, including differing per-output masks and the penalized intercept.
- Endpoint/default regression: a=0 and a=1 preserve the old semantic solutions; no new default may silently alter old checkpoints. Explicit tolerances must distinguish mathematical equivalence from floating-point order.
- The reference is cast to the checkpoint dtype and radially projected exactly as deployment does before validating probe-to-deployment agreement.
- Fixed gain scales coefficients outside tanh; Torch and NumPy outputs and reload predictions agree. g=1 preserves the original behavior; g=0 is correctly labeled reference-only. State trajectories remain unchanged for a fixed feature/update checkpoint.
- Complete logging of all reference candidates, all gain candidates, checkpoint-selection scores and source denominators; no overwritten historical JSON or CSV.
- Cost accounting includes any added stored scalar or operation. Retaining the old contraction/output bound is valid and conservative; claiming a tighter bound requires consistent executor/archive use.
- Fresh output roots and complete source/config/data/checkpoint freezes; original saved predictions are used for delayed feedback, never retrospectively regenerated after a model update.

The correct interpretation of a successful next round is an incremental, transparently budgeted forecasting improvement. It is not proof of a universally better predictor, a newly established memory benefit when gain is zero, or a top-conference-level novelty result.
