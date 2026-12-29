# Validation-only diagnosis of the memory correction

This diagnostic reloads the 18 phase-three validation-selected checkpoints and predicts their complete validation segments only. It performs no training, no test prediction, no reading of test metrics, and no checkpoint mutation. Its fixed five-point gain grid and selection rule were recorded in `memory_plan.json` before these predictions. All 90 candidate rows, including rejected gains, are retained in `memory_gain_grid.csv`; `memory_results.json` retains channel-level errors, bias, state coefficients, training-log summaries and source hashes. The corresponding `memory_validation_*.npz` files contain validation origins only.

The reloaded full predictions agree with each archived validation score within the predeclared cross-platform tolerance (relative 1e-8, absolute 1e-10). This small tolerance compares Windows and original Linux arithmetic; it is not used to grant a candidate an artificial improvement. Candidate acceptance compares its actual local scores directly against the same locally reloaded full prediction.

## What the validation evidence actually says

Here MSE is coordinate-mean squared error and MAE is coordinate-mean absolute error, both against targets standardized by training statistics without clipping. A gain is one fixed multiplier applied to the entire memory correction, after the nonlinear readout. Gain 1 is the original full checkpoint; gain 0 is the reference-only control, not evidence of a beneficial memory mechanism. The fixed candidates are 0, 0.25, 0.5, 0.75 and 1. The diagnostic allows only candidates whose two validation metrics are both no worse than gain 1, then minimizes the larger relative metric. Exact ties retain the larger gain.

The following means describe the three existing checkpoints. Selecting a gain separately on each already-used validation segment introduces additional adaptation; the table is a diagnostic, not a new independent evaluation.

| Task | Reference MSE / MAE | Full-memory MSE / MAE | Selected global gains by seed | Gain-grid reduction in MSE / MAE versus full |
|---|---|---|---|---|
| ETTh1 | 0.227256793 / 0.322215191 | 0.224310501 / 0.319535374 | 1 / 1 / 1 | 0 / 0% |
| ExchangeRate | 0.012325447 / 0.077417759 | 0.012384985 / 0.077484085 | 0.25 / 0 / 0.5 | 0.797077 / 0.373383% |
| ILI | 0.136799326 / 0.266451749 | 0.134586310 / 0.263079515 | 1 / 1 / 1 | 0 / 0% |
| ECB FX8 | 0.013710316 / 0.073080763 | 0.013625175 / 0.072962854 | 1 / 0.75 / 0.75 | 0.065165 / 0.114984% |
| Weather clean | 0.206142810 / 0.144959183 | 0.205653456 / 0.147619964 | 1 / 0.5 / 1 | 0.041537 / 0.687602% |
| ETTh2 | 0.100013146 / 0.217769050 | 0.098204480 / 0.214623393 | 1 / 0.75 / 1 | 0.014107 / 0.007016% |

Simple global shrinkage has little leverage on the three currently targeted shortcomings. Validation retains full memory for all ILI checkpoints, two of three Weather checkpoints, and two of three ETTh2 checkpoints. It is more useful for ExchangeRate. A method cannot be chosen to remove memory merely because a previous test result was worse: the actual validation evidence above must remain the selection source.

The readout is not numerically saturating: across these validation predictions, the fraction with absolute readout tanh value above 0.99 is zero. None of the six first-seed references activates its radial output projection on validation. Increasing the correction amplitude or the reference radius therefore has no direct support from a demonstrated saturation bottleneck.

## Why a stable memory can still worsen prediction

Let n be the number of validation prediction origins and p the output dimension. At origin t, let y_t be the standardized true future vector, b_t the standardized reference forecast, and c_t the standardized full memory correction. Define the remaining reference residual e_t = y_t - b_t. For a fixed global gain g, the prediction is b_t + g c_t. Define the three scalar quantities

```text
E0 = (1 / (n p)) sum_t ||e_t||_2^2,
A  = (1 / (n p)) sum_t e_t^T c_t,
B  = (1 / (n p)) sum_t ||c_t||_2^2.
```

The superscript T denotes the inner product, and the squared Euclidean norm is the sum of squared coordinate values. Expanding each square gives the exact identity

```text
MSE(g) = E0 - 2 g A + g^2 B.
```

For g > 0, improvement over the reference occurs exactly when `2 A > g B`. Full memory improves MSE exactly when `2 A > B`. The first term measures useful alignment with the residual; the second is the energy introduced by the correction. A stable but weakly aligned correction can add more energy than it removes. If B > 0, the best MSE gain restricted to [0,1] is `clip(A / B, 0, 1)`; when B=0, every gain produces the same prediction. The script stores A and B and independently verifies this identity for every checkpoint.

MAE is instead `(1/(np)) sum_{t,k} |e_tk - g c_tk|`, where k indexes output coordinates. Its subgradient in g is `-(1/(np)) sum_{t,k} c_tk sign(e_tk - g c_tk)`; at a zero residual, zero is one valid choice from the subgradient interval. It is therefore not determined by the MSE-optimal gain. An MSE gain can worsen MAE without a programming error. The fixed dual-nonworse rule explicitly retains such tradeoffs rather than describing them as universal success.

State contraction bounds how much a reconstructed state differs from its full-history state under the same frozen update and input sequence. It does not guarantee that either state's forecast is closer to the true future observation than the reference predictor. The original system theorem cannot turn a recovery guarantee into a generalization guarantee. Dense full-memory predictions in this diagnostic have no structural-selection randomness, so their differences from the reference cannot be blamed on an adaptive controller dropping useful nodes.

## Concrete task-level findings

For Weather's first checkpoint, adding memory changes validation `raining (s)` MAE by +0.017124 but MSE by -0.010074. For `rain (mm)`, MAE changes by +0.003816 while MSE changes by -0.013189. The mean standardized correction to `raining (s)` is +0.044990. Its original reference bias is -0.000657, so a broadly positive correction can reduce a few large residuals while worsening many small ones. This is evidence of an error-distribution tradeoff, not a reason to delete precipitation events.

Weather validation's largest absolute standardized target is 67.504716; only about 0.000425 of target coordinates exceed the training clip of 6. Rare large precipitation values can therefore strongly affect unclipped MSE while much smaller errors dominate MAE. The current training objective uses bounded targets whereas selection uses unclipped targets; this mismatch must be disclosed and examined before assuming that a larger neural network will resolve it. No validation or test target is removed in this diagnostic.

ILI uses lookback 32, feature dimension 8 and state dimension 32. Its 300 training steps correspond to roughly 114 scored-data passes under the logged sampling formula, so describing it as simply undertrained because it has only 300 steps is misleading. The first selected checkpoint is step 275; the other seeds select steps 50 and 125. All three improve both validation metrics over the reference and prefer gain 1. The correct next question is whether the historical training/validation period represents later regimes, whether the reference specification is appropriate, and whether the shared feature bottleneck misses relevant structure. This probe does not identify a causal answer to those questions.

ETTh2 uses lookback 64 and feature dimension 16. Its 1,000 steps correspond to roughly 21 scored-data passes; selected steps are 450, 950 and 800. Memory improves both validation metrics over the reference for all three checkpoints. Only the middle seed benefits slightly from global shrinkage. Reducing memory uniformly is therefore not supported as the main proposed solution for ETTh2.

The actual largest state contraction factors are approximately 0.863-0.888. For a zero-reset training window with burn-in 32, the first scored state has received 33 updates. Existing mathematical recovery bounds give standardized output discrepancy upper bounds of roughly 0.0042-0.0664 across the checkpoints. These are conservative upper bounds, not measured reset errors and not explanations of the observed forecast errors. A longer burn-in can tighten them, but this probe has not established that reset mismatch causes the main gap.

## Safe implementation option and its boundaries

A small compatible extension is a fixed post-readout correction gain. Add an explicit `correction_gain` configuration value in [0,1], default 1, selected only through a declared validation procedure. Compute the effective amplitude as `old_amplitude * correction_gain`; do not multiply parameters inside tanh, because `g tanh(z)` is generally not `tanh(g z)`. Preserve the default numerical path exactly. The gain is an offline-selected hyperparameter, not an online trainable weight or a test-selected execution policy. Gain zero must be reported as the reference-only endpoint.

More generally, let u_j be fixed pairwise orthonormal output directions, h_tj the existing bounded coefficients, and g_j fixed gains in [0,1]. If there are N directions and `|h_tj| <= r_c/sqrt(N)`, then

```text
||sum_j u_j g_j h_tj||_2^2 = sum_j g_j^2 h_tj^2 <= r_c^2.
```

Here r_c is the original correction-norm bound. The state transition does not change. If L_j is the original readout Lipschitz bound and rho_j its state contraction factor, a w-step recovery discrepancy is at most `g_j L_j * 2 sqrt(d_s) rho_j^w`, where d_s is state dimension and w is the replay length. Existing bounds remain conservative, and tighter bounds can use the scaled coefficients. Fixed direction gains preserve orthogonal squared-loss additivity. In contrast, scaling original output variables by a diagonal matrix generally makes the transformed directions nonorthogonal and is not a drop-in change to the controller proof.

A global gain can be folded into the cached amplitude during initialization, with its initialization multiply and configuration storage explicitly accounted for. A direction-specific gain requires an N-entry array and either per-node multiplication or precomputed per-node amplitudes; parameter bytes, normalization/initialization, readout and gathering costs must be charged. No hardware-cost saving follows merely from obtaining a lower validation error.

Necessary implementation checks would include default checkpoint numerical equivalence, gain endpoints, intermediate-gain Torch/FrozenModel agreement, arbitrary active subsets, amplitude and recovery bounds, exact source/reload provenance, and complete gain-array accounting. These checks belong to a separately named new implementation; none has been added to a frozen experiment here.

If the reference regularization or prior changes, the residual-learning problem changes. Retrain the memory with that new reference and recalibrate only under a newly frozen protocol. Do not attach gains estimated from the old reference/checkpoint pair to a different reference and call them the same model. The present global-gain study provides a safe optional mechanism and an explicit negative diagnostic: it is insufficient on its own to resolve the three targeted task/metric gaps.
