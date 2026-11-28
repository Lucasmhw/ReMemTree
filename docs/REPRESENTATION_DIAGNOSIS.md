# Training/validation diagnosis and independent mechanism comparisons

This document uses five already selected phase-1 FullBasis checkpoints to explain the motivation for a new validation study. Test scores are not used to propose candidates. Exact values, model configurations, and checkpoint SHA-256 hashes are stored in the [numerical evidence](../reports/phase1_representation_diagnosis.json). The [repository diagnostic script](../scripts/probe_phase1_representations.py) can recompute them directly from the original phase-1 repository without temporary workspace copies. The script verifies the five first-seed checkpoints in two registries, file hashes, data sources, and column order. It then parses only rows through the end of validation from the original CSV, applies the existing training scaler, and runs the training and validation segments separately from zero state. Complete CSV bytes, including test-period bytes, are used only for snapshot hash verification. Test rows are not parsed as diagnostic inputs; there are no test predictions, test errors, or test-based model selection. Checkpoint metadata itself contains the complete data protocol, but fields such as test clipping fractions are not used by the script.

Run from the `ReMemTree-next` repository root, pointing `--phase1-root` to the repository containing phase-1 `results/` and `data/`:

```powershell
python scripts/probe_phase1_representations.py --phase1-root ../ReMemTree --output reports/phase1_representation_diagnosis.json
```

## 1. Recalculation first verifies that diagnostics correspond to the trained models

All values below are validation mean squared errors restored to the unclipped standardized scale defined by training means and standard deviations. `full` means every node is continuously updated from the segment's beginning. `base` means the reference predictor from the same checkpoint. The other columns temporarily zero one readout term under **the same trained model and state trajectory**. They are neither separately trained models nor additional formal baselines.

| Data | Full readout | Reference predictor only | Memory readout removed | Current-feature readout removed | Static readout only |
|---|---:|---:|---:|---:|---:|
| ETTh1 | 0.225124785 | 0.227256793 | 0.226284254 | 0.225434814 | 0.226714877 |
| ExchangeRate | 0.028231156 | 0.028350555 | 0.028275042 | 0.028276763 | 0.028307014 |
| ILI | 0.141461344 | 0.141846511 | 0.141705360 | 0.141632090 | 0.141834327 |
| Weather-clean | 0.211571453 | 0.211702227 | 0.211642467 | 0.211589439 | 0.211665966 |
| ECB FX8 | 0.029768975 | 0.030116477 | 0.030062972 | 0.029764140 | 0.030072147 |

The repository report was regenerated on the actual local phase-1 artifacts, not by rewriting paths in temporary copies. All five recalculated full-readout values equal the saved validation-selection values, with zero numerical difference. The JSON retains each checkpoint's actual path relative to the phase-1 root and its hash. The memory term has a measurable contribution for all five fixed checkpoints. Removing the current-feature term slightly improves ECB, so not every term can be assumed effective in advance. Overall contributions are small. These point diagnostics do not establish statistical significance, causal contributions, the performance of independently optimized models, or advantages on unseen data.

## 2. Main observation: node-coefficient changes are highly similar

Each node represents a fixed orthogonal direction, for which the model outputs a time-varying coefficient. The table analyzes the coefficients' **demeaned temporal variation**, not correlations among raw input variables.

"First singular-direction energy fraction" is the largest singular value squared divided by the sum of all squared singular values after column-centering the coefficient time matrix. A value close to 1 means that temporal changes across nodes can almost be explained by one common curve. "Mean absolute inter-node correlation" excludes the correlation-matrix diagonal.

| Data | Training coefficient first singular-direction energy fraction | Training mean absolute inter-node correlation | Median training correlation of node coefficient with its corresponding residual direction |
|---|---:|---:|---:|
| ETTh1 | 0.999798871 | 0.999765640 | 0.000380563 |
| ExchangeRate | 0.988797825 | 0.987455287 | 0.013093293 |
| ILI | 0.998539061 | 0.998258536 | 0.008804705 |
| Weather-clean | 0.999922844 | 0.999918997 | 0.000221570 |
| ECB FX8 | 0.996539709 | 0.996093829 | 0.000130032 |

These Weather-clean correlation/singular-value diagnostics exclude 80 target vectors with at least one missing label, covering the original 81 missing cells. Actual model training still uses coordinate-wise target masks rather than discarding entire rows. The fully observed diagnostic subset cannot substitute for the actual training objective.

The phase-1 readout shares a state-weight vector, a current-feature weight vector, and a scalar bias. Node differences mainly come from the fixed two-dimensional position codes supplied to the state and the depth-specific update rates. In the current trained models, this sharing has not learned rich differences across directions, suggesting a representational bottleneck worth testing. The table is evidence for that hypothesis, not proof that all datasets require independent readouts or that shared weights are inherently wrong.

## 3. Initialization is small in scale, but gradients do not remain completely absent

Inputs are already square-root normalized by variable count and history length. Write input dimension as `d_x = p × L`, where `p` is the number of variables and `L` is history length. For a fixed input vector `x`, coordinates of one row of the old encoder's random initial weights are independently normally distributed with zero mean and variance `1/d_x`. The initial linear output's variance over random weights is therefore exactly:

```text
Var_w(wᵀx) = ||x||₂² / d_x.
```

When the input norm is already of order 1, this introduces another amplitude reduction of approximately `1/sqrt(d_x)`. An input norm of order 1 is a scale interpretation of the normalization; actual time series, clipping, and zero padding cause variation. The fixed-input variance identity above does not require that approximation.

The reproducible script's initialization probe uses the first 512 training inputs of each dataset, measured before optimization. The table averages each feature's temporal standard deviation over this segment. The static term is the root-mean-square amplitude of the node-position-code mapping.

| Data | Pre-activation linear-output temporal SD | Dynamic state-drive temporal SD | Static position-drive RMS |
|---|---:|---:|---:|
| ETTh1 | 0.0270591 | 0.0264266 | 0.690367 |
| ExchangeRate | 0.0216509 | 0.0202709 | 0.662338 |
| ILI | 0.0642265 | 0.0650816 | 0.692151 |
| Weather-clean | 0.0139927 | 0.0141465 | 0.817805 |
| ECB FX8 | 0.0215498 | 0.0228658 | 0.590182 |

Temporal standard deviation is not variance over random weights; these are distinct quantities used for theoretical interpretation and empirical observation. The initial tanh output differs from the linear output by approximately 0.12%–0.64% in relative Euclidean norm, indicating that the encoder is close to its linear region under this probe rather than saturated. Earlier temporary outputs sampled at other training positions would have different standard deviations. This document and its JSON consistently use the first 512 inputs explicitly specified by the reproducible script.

For the selected models, `||v||₂` is approximately 0.00285–0.01577, the state matrix's operator norm is approximately 0.0307–0.0628, and depth-specific update rates remain around 0.271–0.275. Across 16 fixed, equally spaced training windows, the encoder, state drive, state-matrix parameters, and depth-specific update rates all have nonzero supervised gradients. Zero-readout initialization makes the first-step supervised gradient into the state branch zero, but the path opens after the readout parameters update. The model therefore cannot be described as permanently having "dead gradients."

In the same window probe, ECB's state-drive matrix has supervised-gradient norm approximately `1.12e-5`, versus explicit L2-gradient norm approximately `1.59e-4`. The corresponding values for the raw state-matrix parameters are approximately `7.45e-6` and `1.52e-4`. ExchangeRate shows a similar pattern. This suggests that weak residual signals and regularization may jointly affect learning, but it is not a gradient conclusion over the whole training distribution or sufficient independent justification for changing L2. This round's 2×2 comparison retains the original L2 rather than adding that tuning dimension.

## 4. Training warm-up length is not the most apparent current source of error

The diagnostic samples at most 512 equally spaced validation prediction positions from full-history states. At each position it reconstructs state from zero using a feature segment ending at and including the current position. The root-mean-square error of reconstructed coefficients relative to full-history coefficients is:

| Data | 1 step | 4 steps | 16 steps | 32 steps |
|---|---:|---:|---:|---:|
| ETTh1 | 0.00430929 | 0.00164541 | 0.0000350027 | 0.000000206613 |
| ExchangeRate | 0.00230725 | 0.000882149 | 0.0000188650 | 0.000000112193 |
| ILI | 0.00249041 | 0.000954362 | 0.0000207206 | 0.000000120757 |
| Weather-clean | 0.00168633 | 0.000643889 | 0.0000136824 | 0.0000000805742 |
| ECB FX8 | 0.00314960 | 0.00120254 | 0.0000255606 | 0.000000150621 |

After 32 warm-up steps, coefficient differences for these five trained models are small. One- or four-step recovery errors can instead be comparable to the coefficients' own dynamic amplitude. This supports distinguishing sufficient training-window warm-up from accurate deployment with very short replay. It does not establish that every trained model needs only 32 steps, and old-model observed errors must not be directly transferred to new per-node readouts.

Orthogonal outputs also mean that, with complete targets, a fixed reference prediction, and a fixed state trajectory, directional squared-loss increments add exactly. Simply dropping nodes at random may therefore provide no new cross-node learning signal. Future work on deployment-matched training should explicitly use reconstructed states rather than treating sparse node selection itself as a cross-node cancellation problem. This round does not introduce that training-protocol change.

## 5. The two fixed mechanism switches in this round

The independent worktree `ReMemTree-next` still defaults to `encoder_init=legacy` and `readout_mode=shared`. The two alternatives are:

1. `encoder_init=unit_norm`: after random initialization, multiply encoder weights `W_f` by `sqrt(p × L)` only. It does not change the forward formula or add random-number calls. It adapts initialization to inputs already normalized by input dimension, rather than enforcing a unit norm on inputs or weights.
2. `readout_mode=directional`: each fixed direction uses its own state-readout vector `v_i`, current-feature weights `a_i`, and bias `β_i`, while the fixed-position term remains shared. These weights are constant over time for a given direction and trained only offline. This is neither test-time training nor a new routing mechanism.

For node `i`, let `s_i` be its state vector, `f` the current shared features, `ξ_i` its fixed position code, `a_ξ` the shared position-readout vector, `N` the total number of nodes, `r_c` the original correction budget, and `v_max` the original state-readout norm bound. The new readout is exactly:

```text
v_i = v_max × bar_v_i / sqrt(1 + ||bar_v_i||₂²)
h_i(s_i, f) = (r_c / sqrt(N)) × tanh(v_iᵀs_i + a_iᵀf + a_ξᵀξ_i + β_i).
```

Here `bar_v_i` is a learnable free parameter, `v_i` its bounded transformation used in the forward pass, and `h_i` the node's prediction-correction coefficient. The original model shares `v_i`, `a_i`, and `β_i` across all nodes. Per-node readout adds parameters. If results improve, the effect must not be described as zero-cost or independent of capacity.

These two factors, each with two levels, produce four predetermined combinations. They retain the same first seed, reference-predictor fitting, data protocol, hyperparameters, 300-step training budget, zero-readout initialization, and validation-selection scale. Only validation results select the mechanism in this round. ETTh2 is reserved for subsequent independent confirmation, with selection rules and training configurations frozen before its test results are viewed.

## 6. Mathematical conditions retained, and new guarantees not obtained

Let `B = r_c/sqrt(N)`. The normalization gives `||v_i||₂ < v_max` for every node; the tanh amplitude bound gives `|h_i| ≤ B`. Fixed output directions are pairwise orthogonal unit vectors, so every selected set `S` satisfies:

```text
|| Σ_(i in S) h_i q_i ||₂² = Σ_(i in S) h_i² ≤ |S| B² ≤ r_c².
```

Here `q_i` is node `i`'s fixed output direction. Both the complete basis and contrast-only basis have the row orthogonality needed here; the complete basis additionally includes the mean direction.

For fixed current features `f`, tanh's 1-Lipschitz property and the Cauchy–Schwarz inequality imply, for any two states `s_i` and `s'_i`:

```text
|h_i(s_i,f) - h_i(s'_i,f)| ≤ B ||v_i||₂ ||s_i-s'_i||₂.
```

The state recurrence itself is unchanged. If a node has per-step contraction factor `ρ_i` and state dimension `d_s`, and full-history processing and zero-initialized suffix reconstruction share the same `w` features, the earlier state bound remains `sqrt(d_s) × ρ_i^w`. Substitution gives the node's coefficient-recovery bound `B ||v_i||₂ sqrt(d_s) ρ_i^w`. Reconstructing the complete prefix from zero still agrees with full-history state. The existing executor uses the largest `B ||v_i||₂` across all nodes as a uniform safe constant, avoiding application of one small-norm node's constant to other nodes.

Changing encoder initialization does not alter the boundedness of tanh-transformed features. Per-node readout also leaves the state recurrence and its contraction proof unchanged. Orthogonal directional squared-loss decomposition is retained. Thus, under all other assumptions of the original system analysis, the readout constant can be replaced while retaining recovery-error and controller analysis. **This is not a stronger regret bound, an accuracy-improvement guarantee, or a theorem that all hardware costs decrease.** Phase-1 limitations concerning delayed feedback, fixed-period control, frozen parameters, valid labels, and resource proxies remain.

Compared with shared readout, the additional free-parameter count is `(N−1) × (d_s+d_f+1)`, where `d_f` is shared-feature dimension. Frozen float64 deployment adds that number times 8 bytes of actual array payload. Readout tables for every node remain shared constants and are charged even when nodes are not resident. Dot-product lengths per evaluated node are unchanged, but feature-readout projections can no longer be shared across different nodes. The existing serial arithmetic proxy already charges this projection per node, so no discount is taken. The current evaluator additionally charges `d_s+d_f+1` scalars for each advanced-indexing copy of `v_i`, `a_i`, and `β_i`. Its serial temporary-array upper bound is `max(2d_s,d_f+2,4)+1` numeric words; the existing `5d_s` workspace is reused and only the excess is charged. The initialization-normalization proxy changes from `7 d_s` to `7 N d_s`. Loading I/O, framework initialization, and Python overhead remain separately disclosed under the original protocol.

## 7. Implementation-verification boundaries

Targeted tests for the new options cover PyTorch/NumPy agreement across all four combinations, random-number consumption, old-checkpoint loading, exact zero-readout initialization, actual gradients for different directions, norm/amplitude constraints, actual replay-recovery bounds, additional parameter cost, real small training runs, validation-selected checkpoint reload, and delayed-executor operation. One core-related group passed 52 tests. Supplementary evaluation/missing-data tests passed 37, with 5 skipped because real data had not been downloaded separately into the new worktree. The root task handles the complete test suite separately.

In addition, directly loading the original repository's `model.py` and comparing it with the new worktree's default model showed elementwise identity for parameters, random-number state, window predictions, frozen weights, the Lipschitz scalar, and original cost fields for both contrast and complete bases. The new mechanism resides on an independent research branch. This core implementation did not modify the original repository or phase-1 artifacts.

The repository diagnostic has another 14 targeted tests covering path-traversal rejection, prior hash verification, mechanism identity, parsing only the training/validation prefix, unique registry entries for the five cleaned primary datasets, and prohibition on writing into phase-1 directories. These checks establish implementation conformity to the current definition, not better real prediction performance. Whether to retain a mechanism must be decided by the declared validation comparison and independent confirmation results.
