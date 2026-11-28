# Rationale and implementation boundaries for the limited phase-3 validation study

In this document, MSE is mean squared error, MAE is mean absolute error, and ridge means linear regression with a squared-weight penalty. L denotes history-window length, p the number of prediction variables, I the p-dimensional identity matrix, and sqrt the square root. r_b is the upper bound on the Euclidean length of the reference prediction vector. Unless stated otherwise, error metrics are calculated against true targets standardized using training statistics but not clipped.

This note uses only saved training/validation evidence: `forecast_objective_diagnosis.json`, `representation_diagnosis.json`, and phase-2 `representation_global_candidates.csv`. The auxiliary script `probe_forecast_objectives.py` fitted no new models; it only recalculated training/validation errors for existing checkpoints and the fixed persistence rule. Phase-1 and phase-2 test results are now visible, so subsequent work is exploratory development. The same old tests must not again be called independent confirmation.

## 1. Why change the reference regularization prior first

| Validation task | Original reference MSE | Original reference MAE | Current-value persistence MSE | Current-value persistence MAE |
|---|---:|---:|---:|---:|
| ExchangeRate | 0.02835056 | 0.11068435 | 0.01214114 | 0.07666007 |
| ECB FX8 | 0.03011648 | 0.10559519 | 0.01324873 | 0.07113638 |
| ILI | 0.14184651 | 0.27285976 | 0.33542194 | 0.42343841 |

On both financial tasks, current-value persistence is better not only on validation but also on the original reference's unclipped training metrics. The reference radial-projection activation rate is zero on the probe's training and validation segments for all five tasks, so the current gap cannot be explained by radial truncation at `r_b`. The training/validation target mean vectors differ by approximately 6.59 standardized Euclidean units for Exchange and 4.32 for ECB. Cross-segment level shifts do exist, but this alone does not establish them as the causal source of the gap.

The original inputs are already divided by the square root of history length. Expressing current-value persistence with ordinary linear weights requires `sqrt(L) I` in the current-input block; the original ridge penalizes those weights themselves. Making persistence an unpenalized prior and instead penalizing deviations from it directly tests the hypothesis that the original regularization center is unsuitable for short-term financial prediction. This targets a specific issue instead of increasing hidden dimensions without a clear purpose.

Persistence is clearly worse on ILI, so anchoring cannot be declared effective in advance. The limited comparison must retain the original reference and decide whether to adopt anchoring using each dataset's validation results.

## 2. Exact definition of the folded matrix

Here T is the number of valid prediction origins in the current training segment. X has shape T×(pL), X̃ after appending an intercept has shape T×(pL+1), and the future-target matrix Y has shape T×p. W, W₀, and the increment Δ all have shape p×(pL+1). Superscript ᵀ denotes transpose, a star denotes an optimization solution, argmin denotes the parameter minimizing the objective, and λ is the fixed regularization strength. A squared matrix norm is the sum of squares of all entries. When targets are missing, data residuals are summed only at the genuinely observed locations for that output.

Let `X` be the existing causal-history feature matrix and `X̃` the result of appending a final column of ones. Each row's current-observation block is the current vector in bounded model units divided by `sqrt(L)`. Let `Y` be the future-target matrix at the specified horizon within the same training segment. Define the fixed matrix `W₀` to contain `sqrt(L) I` in the current-value block and zeros in all other history blocks and the intercept. Then `X̃ W₀ᵀ` is exactly current-value persistence, subject only to ordinary multiplication/division rounding in the floating-point implementation.

The new reference first solves:

```text
Δ* = argmin_Δ  ||X̃ Δᵀ − (Y − X̃ W₀ᵀ)||² + λ ||Δ||²,
W* = W₀ + Δ*.
```

For missing targets, residuals are calculated only where each output is genuinely observed, retaining the original per-output observation sets. Substituting `W = W₀ + Δ` gives:

```text
W* = argmin_W ||X̃ Wᵀ − Y||² + λ ||W − W₀||².
```

Thus the regularization center changes, while the class of linear output functions does not. Inference continues to use `Proj_rb(X̃ W*ᵀ)`, with no additional runtime skip connection, parameter table, state, or history. The original reference norm bound, fixed orthogonal corrections, and state-contraction conditions remain unchanged. Implementation tests independently verify equivalence by solving the normal equations with a `λ W₀` term on the right-hand side.

Here Proj_rb is row-wise Euclidean-ball projection: for a row vector u, retain u if its Euclidean length does not exceed r_b; otherwise multiply it by r_b divided by its length. The zero vector remains zero. This keeps reference predictions within the length bound.

This round does not use new history-minus-current features, introduce position age or valid-lag masks, or claim translation equivariance for the new reference. Existing causal forward filling and left-zero padding remain unchanged. A missing current input may legitimately use a past-filled value as the input anchor, but future supervised targets still strictly use `mask[t+D]`; filled values cannot be treated as true labels.

Here t is the current prediction origin, D=4 is the horizon, and mask[t+D] is the per-variable Boolean indicator of genuine observation at the target time. A lag is the historical interval relative to the current origin. Causal forward filling uses only previously observed values to fill a currently missing input.

Additional folding operations occur only before and after offline ridge fitting. Training artifacts record reference-fitting time and upper-bound proxies for additional arithmetic and array payload. Deployment parameter bytes and operation counts are the same as for the original model with the same dimensions. This does not mean that the whole model incurs no training cost, nor does it prove that the tree controller is cheaper than full retention.

## 3. Why a two-metric objective is also needed

For the original full ECB model, validation MSE falls from the reference's 0.03011648 to 0.02976898, while MAE rises from 0.10559519 to 0.10601404. Weather-clean also shows a slight MSE decrease and MAE increase. This tradeoff already exists in validation and can be identified without reading test results.

There are only two fixed training-loss candidates:

```text
mse:                 ℓ(e) = e²
mixed_mse_mae:       ℓ(e) = 0.8 e² + 0.2 [sqrt(e² + 0.01²) − 0.01].
```

`e` is an error in bounded model units. Coordinates are still summed as in the original scheme. Missing targets use `p/number of valid coordinates` normalization, and a vector with no valid targets is excluded from the average. `train_mse` always records actual squared error, not the mixed loss divided by the number of variables.

The numbers 0.8 and 0.2 are function weights, not gradient-contribution ratios. Near very small errors, the smooth term is approximately `e²/(2×0.01)`, changing local curvature and the effective gradient scale. This round keeps the learning rate fixed and treats that effect as part of the loss candidate itself. It affects only offline parameter training; the online controller still receives the original bounded squared-loss increments. Directly replacing online feedback with MAE would generally invalidate the orthogonal squared-loss decomposition, so the old proof could not be reused.

The conditional optimum of MSE is generally the conditional mean, whereas that of MAE is generally the conditional median. They need not coincide. No model can therefore guarantee in advance that it will strictly improve both metrics for every distribution and every dataset.

## 4. Fixed validation selection and limited scope

The study contains only a 2×2 combination of two reference modes and two offline losses. The six datasets are the original five tasks plus ETTh2. Every task uses the `unit_norm/directional` readout preselected by phase-2 validation; it is not switched to shared after seeing confirmation results. Other per-task settings, step counts, and data protocols inherit the declared sources: 300 steps for the original five tasks and 1000 for ETTh2, with no additional search over learning rate, clip, dimension, window, or ridge strength.

For each dataset, complete validation predictions from the fixed source checkpoint first supply two strictly positive normalization constants, `M₀` and `A₀`. Each training checkpoint is selected using validation alone:

```text
S = max(validation MSE / M₀, validation MAE / A₀).
```

Select the checkpoint with the smallest `S`, breaking exact ties in favor of the earlier training step. `val_selection_score` stores this dimensionless value. `val_standardized_mse` and `val_standardized_mae` store the actual unclipped standardized metrics; `S` must not be named MSE. In this mode, the old field `best_val_selection_mse` still means the selected checkpoint's actual MSE, not the separate minimum MSE over all steps.

Final candidates are compared again relative to the new control candidate's validation MSE/MAE in this round, using the declared jointly-nonworse filter and worst-relative-ratio rule. If there is no improvement that is nonworse on both metrics, retain the control. Normalization constants come from the source checkpoint fixed before training; they must not be redefined using the candidate itself or test results.

The main conclusions must separately report the reference predictor alone and the full tree model. Even if final accuracy improves substantially, gains from the anchored reference can be attributed only to the reference prior. They cannot be claimed to establish an independent contribution from the memory tree, structural adaptation, or resource controller.

## 5. Directions not expanded in this round

For ILI at clip=3, approximately 1.28% of training labels and 1.24% of validation labels are clipped. However, the old clip=6 configuration also changed the window, ridge, dimensions, and correction budget, so the effect of clip alone cannot be attributed from that bundled candidate. On Weather-clean, a very small number of clipped labels correspond to large squared errors; the largest 5% of validation errors account for approximately 90.5% of squared error. This also suggests MSE/MAE disagreement, but does not justify removing difficult samples or tuning thresholds against test-tail errors.

This round first retains clip, input, and target definitions and completes the four interpretable candidates. Further candidates require a separate statement of motivation, validation budget, and which existing test results have been viewed. They must not be quietly added to the same preregistered experiment after this round fails.
