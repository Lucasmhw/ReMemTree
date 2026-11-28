# Correspondence between the original model, code, and scope of the theory

This document explains how the current code implements chapters 2–9 of the original Chinese manual, distinguishing the mathematical specification, finite-precision program, and experimental accounting. Original `.tex` files are copied byte for byte into [theory_source](theory_source/README.md); file hashes appear in [SOURCE_MANIFEST.json](theory_source/SOURCE_MANIFEST.json). This document does not rewrite the original theorems or treat passing unit tests as new proofs.

Version scope: the formulas below map the original `basis=contrast`, `legacy/shared` model to code. In particular, `N=p-1`, zero-sum-only corrections and the unchanged common-direction restriction describe that original basis. The optional `basis=complete` includes the common direction; see [FULL_BASIS_EXTENSION.md](FULL_BASIS_EXTENSION.md). Optional per-direction readout weights are described in [REPRESENTATION_DIAGNOSIS.md](REPRESENTATION_DIAGNOSIS.md). These extensions must not be evaluated using the original restricted-basis conclusion.

Phase-three `persistence_delta` reference fitting and `mixed_mse_mae` offline loss are defined separately in [REFERENCE_OBJECTIVE_RATIONALE.md](REFERENCE_OBJECTIVE_RATIONALE.md); they are not silently substituted into the historical formulas below.

## 1. Task, indices, and data scales

`p` is the number of simultaneously predicted variables, at least 2; `D` is the forecast horizon; `L_x` is the input history length. Code uses a zero-based local prediction origin `i`, whose label is `raw[i + D]` within the same segment. The mathematical manual's memory clock starts at 1, so the executor receives `t = i + 1`. Logged `origin` is the global row number after data cleaning, with `target_index = origin + D`. Dates are saved separately in `predictions.npz`; row distances after removing non-observation days must not be mislabeled as calendar-day intervals.

`y_t` is an observation in bounded model units, `Y_t = y_{t+D}` is the future label for that origin, `b_t` is the reference prediction, and `r_t` is the tree-memory correction. The issued prediction is `Ŷ_t = b_t + r_t`. Input concatenates `L_x` current/past observations and divides by `sqrt(L_x)`. Incomplete windows at the start of each segment are zero-padded.

| Original manual equation label | Code location | Verification point |
|---|---|---|
| `eq:task` | [data.py](../src/rememtree/data.py) `Segment.n_origins`; [evaluate.py](../src/rememtree/evaluate.py) | Each origin predicts one future vector; the final `D` rows supply the last true labels |
| `eq:normalize` | `Scaler.transform`, `load_dataset` | Means/standard deviations use training only; clip coordinate-wise, then divide by `sqrt(p)` |
| `eq:input` | `Segment.inputs` | Order is current, previous, through oldest; zero-padding; no future inputs |
| `eq:baseline` | [model.py](../src/rememtree/model.py) `ReMemTree.base`, `FrozenModel.base` | Project linear reference outputs onto a vector ball rather than clipping reference coordinates individually |
| `eq:ridge` | [train.py](../src/rememtree/train.py) `fit_ridge` | Solve linear equations; the intercept is also regularized; fit the pre-projection ridge objective |

Current classic datasets use chronological 70%/10%/20% splits. The fixed ETT split can be selected explicitly, but results must not mix split protocols. Training targets remain within training and validation targets within validation. States, feature buffers, and controller statistics are reset separately in every segment. "Separate resets" do not imply statistical independence of temporal samples. Missing inputs are handled by causal forward filling, which may inherit values already known from an earlier segment; future values are never used for backward filling.

The theory analyzes only bounded model units. Main experiments nevertheless report `mse/mae` against standardized but **unclipped** true targets, and `raw_mse/raw_mae` against raw targets. These metrics do not automatically inherit the bounded-loss theorem. `trace.loss` and `model_sse_sum` use the bounded vector squared error corresponding to the theory.

## 2. What a node is, and how the tree projects and reconstructs

`N = p - 1` is the total number of prediction nodes. A node represents a fixed zero-sum contrast direction `c_ν`, where `ν` is its index. Zero-sum means all coordinates of that vector sum to zero. The direction applies opposite corrections to the left and right halves of a contiguous group of variables. `ξ_ν` is a fixed two-dimensional node code containing relative depth and relative interval center. It is not a large learnable vector table per node.

The current `HaarTree` uses breadth-first, zero-based node indices. For power-of-two dimensions, code indices equal manual indices minus one. For non-power-of-two dimensions, actual `children`, `parent`, and intervals are stored; child indices cannot be calculated directly using `2ν/2ν+1`.

| Original equation/requirement | Implementation | Verification point |
|---|---|---|
| `eq:haar` and the non-power-of-two extension | [tree.py](../src/rememtree/tree.py) `HaarTree.__init__` | Use appropriate normalized weights for unequal left/right group sizes; do not pad with artificial zero variables |
| `eq:orthogonal` | `HaarTree.project`, `reconstruct`, `reconstruct_sparse` | Directions are orthogonal; production uses prefix sums/interval differences with linear scaling |
| `eq:nodecode` | `tree.node_codes` | Normalized actual depth and interval center; no test labels |
| `eq:actionset` | `HaarTree.validate_config`, `SpatialTreeDP.validate` | At most one mode per node; ancestor closure; activation count within budget |

`K` is the maximum number of nodes active at once. Activating a child requires all of its ancestors to be active. The empty configuration is allowed. A node state has `d_s` coordinates, where `d_s` corresponds to `state_dim`; shared features have `d_f` coordinates, where `d_f` corresponds to `feature_dim`. State is a numeric summary of the node's past information, not an input variable itself.

Production code does not permanently retain a dense `p × N` direction matrix. `tree.directions` is explicitly constructed only for offline diagnostics/tests, and its memory is listed separately in the diagnostic ledger. Differentiable reconstruction during training uses scatter-add at interval boundaries rather than substituting a dense matrix for the production cost.

All correction directions are zero-sum. The tree can therefore adjust only contrasts among variables, leaving the common-mean direction to the reference predictor. The main model does not bypass this restriction through a hidden mean head, global fusion matrix, or extra expert network. The input encoder reads the whole window. Partitioning output directions does not mean independent processing of input features, much less discovery of physically independent subsystems.

## 3. Shared network, supervised objective, and freezing

`Θ` is the set of free parameters trained offline. `W_f,b_f` are input-encoding weights and bias; `W_e,V_e,b_e` are state-write parameters; `U` is the free parameter for the recurrent matrix; `v̄,a_f,a_ξ,β_h` are readout parameters; and `γ_ℓ` is the free update-rate parameter at depth `ℓ`. `Θ_b` is the reference matrix first fitted by ridge regression on training and then frozen.

The constrained quantities `A_s`, `v`, and `α_ℓ` are the actual recurrent matrix, readout vector, and update-rate coefficient. They are transformations of free parameters and must not be optimized directly as unconstrained variables. Fixed `κ` satisfies `0 < κ < 1` and limits amplification by `A_s`; `V_max` bounds the readout-vector length. `B_ν` is a single node's coefficient-amplitude budget. In the main version, every node uses the total correction budget divided by `sqrt(N)`.

| Original equation label | Corresponding implementation | Required semantics |
|---|---|---|
| `eq:feature` | `ReMemTree.encode`, `FrozenModel.encode` | Apply coordinate-wise tanh to shared affine encoding |
| `eq:psd` | `ReMemTree.effective_parameters` | `A_s = κ U Uᵀ / (1 + ||U||_F²)` retains symmetry and positive semidefiniteness |
| `eq:alpha` | `effective_parameters`, `FrozenModel.rho` | Depth coefficients stay in a fixed interval; `ρ_ν = 1 - α_ℓ(1 - κ)` bounds contraction |
| `eq:state` | `ReMemTree._update`, `FrozenModel.update` | Convex combination of old state and new candidate; weights shared across all nodes |
| `eq:readout` | `ReMemTree.readout`, `FrozenModel.readout` | State, current features, and node code jointly produce one bounded scalar |
| `eq:output` | `FrozenExecutor.step`, `reconstruct_sparse` | Reconstruct selected directions only; unselected coefficients are exactly zero |
| `eq:parameters` | `ReMemTree` fields of type `nn.Parameter` | Free parameters train; directions/codes/reference matrix are fixed buffers |
| `eq:training-loss` | `forward_window`, `free_parameter_penalty`, `train` | Each window starts at zero and runs warm-up and scored segments; supervised training uses dense nodes |
| `eq:adam` | `torch.optim.Adam` | First/second-moment statistics are offline only; deployment carries no Adam state |

`s_{ν,t}` is node `ν`'s state at time `t`. Updates are contractive for the same current features. `ρ_ν` is below 1, so effects of different old initial states decay under a common subsequent input sequence. The original manual's energy function, strong convexity, and majorization-minimization interpretation appear in `eq:energy/eq:strong-convex/eq:mm/eq:energy-descent`. Code performs one explicit recurrence rather than fully solving for an energy minimum at each time. State must not be called the current optimal solution.

The supervised loss uses dense predictions. Each training subsequence resets at its own origin, runs `burn_in` origins to establish state, then scores `score_length` origins. Warm-up does not directly contribute supervised error but remains in the computation graph, so its states affect later gradients. Per-sample loss is the **sum** of squared errors across all variables, averaged over batch items and scored origins, with a squared-free-parameter regularizer added. `train_mse` additionally divides by variable count, so it differs from `train_loss`.

Validation resets at the segment start and uses all nodes over the complete validation stream. Validation-best weights are saved. Adaptive sparse test execution may differ from dense training; sparse deployment cannot be assumed to achieve dense validation accuracy. `U` must not be initialized entirely to zero because the derivative of `U Uᵀ` with respect to its free parameter is zero at `U=0`.

Training mainly uses PyTorch floating-point tensors; frozen effective weights are exported to NumPy `float64`. Production export does not retain the training free matrix `U` or optimizer for computation, but conversion to 64 bits does not undo previous 32-bit rounding. Checkpoints retain necessary training information for traceability, while deployment accounting uses the actual exported effective matrices.

## 4. Three state behaviors and actual recovery

`W` is the maximum common-feature-buffer length and `w` the selected replay length. `w` belongs to a finite grid of powers of two plus `W` and is at least 1. `R_w` denotes resident mode; `P_w` denotes temporary mode, replayed from zero and released at every origin. A node is off when absent from the configuration.

| Mode/action | Corresponding `executor.py` path | Actual computation and retention |
|---|---|---|
| Deletion at a block switch | `prepare_block` | Delete old states that will no longer be resident before executing the new configuration; `R→P` also deletes the old state |
| Eligible resident carry | `step` branch `can_carry` | Timestamp must equal the immediately previous time; eligible state updates on the current features exactly once |
| Ineligible or absent old state | `_replay` | Process the actual buffer suffix sequentially from zero; current features are already in the suffix and must not be updated again |
| Temporary mode | Non-carry branch of `step` | Recover from zero at every prediction origin; do not borrow old states from other modes |
| Off | Node absent from configuration | No updates, readouts, or shadow-state retention |

`age` is the number of features processed continuously since the most recent zero initialization. `exact` means coverage of the segment's entire prefix starting from zero. These are structural metadata, not certification flags for floating-point error. Before current features are processed at block start, carry is allowed only if `exact` is true or `age+1 >= w`; the original formula is `eq:age-check`.

Let `Q_s = sqrt(d_s)` be the maximum Euclidean length of the state box relative to zero, `s*` the mathematical reference state obtained by processing all history from the segment start, and `s̃` the state recovered from a zero-initialized suffix. Original `eq:replay-bound` gives `||s̃-s*||₂ <= Q_s ρ_ν^w`. Radius `Q_s` applies because recovery really starts at zero. Starting recovery from an arbitrary old state generally requires the diameter or a new proof. When the complete prefix is covered, identical specification trajectories have zero error.

After residency begins, actually processing each new feature continues to reduce initial-state error; original `eq:carry-bound` corresponds to increasing `age`. Wall-clock time without actual updates must not increase `age` automatically. Each feature is written to the common buffer once even under an empty configuration, allowing later recovery. The buffer stores features, not every node's state history.

Original `eq:update-count` bounds updates in a full block. Resident mode replays at most `w` initial steps, then performs single updates for subsequent block origins; temporary mode performs at most `w` updates per origin. The program records actual `update_calls/readout_calls/rebuilds/carries/deletes`. Counts are smaller when history is insufficient. The upper bound is not a formula for filling tables while pretending those values were measured.

## 5. How delayed labels enter the controller

`H` is the number of prediction origins in a control block. Block index `j` starts at zero in code, and node/mode configuration remains fixed within a block. `q = 1 + ceil(D/H)` is the number of interleaved control lanes. The main implementation requires `H >= D`, hence `q = 2`. Each lane owns controller statistics, but there is only one physical node cache maintained in global temporal order.

Each block independently samples one audit origin and retains the node readouts **actually issued** at that time, the reference projection, modes, issuance probabilities, and timestamp. The sampled audit position does not alter the prediction-execution trajectory. Only after the true label arrives is its fixed-direction projection used to calculate the original prediction error. Coefficients recovered now must not replace the old issued prediction.

`g_{t,ν}` is a node's increment to squared loss at origin `t`. Original `eq:additive-loss` decomposes total error into a configuration-independent squared reference residual plus node increments. This holds because output directions are orthogonal, not because input variables are independent. `g` may be negative, meaning the correction reduces reference error. Adding resource charges gives net node cost.

| Original equation label | Code location | Verification point |
|---|---|---|
| `eq:additive-loss` | `evaluate.mature` | Saved coefficient squared minus twice that coefficient times the true residual projection; use the original reference projection |
| `eq:audit-sample/eq:audit-unbiased` | `evaluate` uses `rng.integers(H)` and `archives` | One uniform audit position; separate random streams for configuration and audit |
| `eq:lanes` | `TreeController.q`, `lanes`; `evaluate.settle` | Mature and settle the previous decision in the same lane before making its next decision |
| `eq:G-bound` | `G` in `evaluate` | Covers both audit increment and whole-block actual cost divided by `H`, not merely a mean bound |
| `eq:dummy` | Static-weight normalization in `PTWLane` | Retain the half-unit shift for unused slots to avoid systematically favoring fewer selected nodes |
| `eq:mix-policy/eq:cover-marginal` | Exploration distribution in `TreeController` | Uniform target-mode exploration, ancestors default to `P_1`; ancestor marginals are not simply uniform numbers |
| `eq:importance` | `choose` archives probabilities; `feedback` divides by the original probability | Unconditional inclusion probability after the full temporal mixture and exploration; estimates may exceed 1 and are not clipped |

`G` is a fixed positive constant used to shift and scale single-node audited net cost from `[-G,G]` to `[0,1]`. `π` is the true mode-inclusion probability at issuance. Importance weighting divides an observation by its probability of being observed, compensating for observing selected modes only. Code raises an error if a normalized value is outside the valid interval instead of hiding a range error by clipping.

At a local time, execution proceeds as follows: at block start, first settle old archives of that lane that matured by the previous time; process the current real observation and mark other old labels mature; encode current input; at block start choose the new structure and independent audit position; delete old states before recovery/update; issue the prediction; at an audit origin save original readouts; accumulate actual resource charges; seal charges at block end. A currently observed label may be marked mature first, but does not influence an already determined current configuration ahead of the defined lane protocol.

The tail block still samples uniformly from all `H` positions. If it samples a nonexistent position, set the prediction increment to zero without resampling, generating fictitious predictions, or updating nodes. Actual cost is still divided by the original `H`. Settle remaining archives after the final true targets arrive, listing waiting and settlement costs separately. Research evaluation saves predictions for all origins, but these complete records must not enter an online controller that has only sampled archives.

## 6. Spatial dynamic programming and temporal partition weighting

The spatial tree determines which directions and execution modes to choose; the temporal tree determines which historical interval's structural performance is more relevant now. The temporal tree does not duplicate predictor states. `M` is the number of modes per node, `d = N M` is the total node-mode count, `E = 2^r` is the number of local blocks per lane's statistical epoch, and `r` is that epoch's binary-partition depth.

| Original equation label | Implementation object/method | Verifiable behavior |
|---|---|---|
| `eq:spatial-weight` | Cumulative estimates and static weights in `PTWLane` | Subtract half the number of feedback blocks from cumulative values; retain log-weights to avoid underflow |
| `eq:tree-dp` | `SpatialTreeDP.evaluate` | Subtree budget tables include the empty configuration; activating a parent consumes one budget unit, with the remainder split left/right |
| `eq:reverse-node/eq:reverse-child/eq:dp-marginal` | Reverse pass of `SpatialTreeDP.evaluate` | Calculate all mode-inclusion probabilities, rather than independent soft node gates followed by projection |
| Spatial sampling procedure | `SpatialTreeDP.sample` | Sample total budget first, then node modes and child budgets, yielding genuinely legal hard configurations |
| `eq:static-Z` | Static-interval normalization in `PTWLane` | Divide by the total number of legal configurations and retain the empty-slot constant |
| `eq:ptw/eq:ptw-stop` | `PTWLane.temporal_weights` | Equal prior mass for stopping with a shared interval versus splitting left/right; leaves must stop |
| `eq:temporal-marginal` | `PTWLane.policy`, `TreeController.choose` | Mix all spatial marginals along the active path, then mix in exploration |
| `eq:control-complexity` | Active stack, reused DP workspace, second-pass sampling computation | Compress completed subintervals to scalars rather than permanently retaining all temporal-node arrays |

`PTW` means Partition Tree Weighting: assigning weights to a family of binary temporal partitions. This tool itself is an existing method. The model does not receive a future drift count. It assigns probabilities to different history lengths using only matured losses. Spatial splitting adds legal fine directions; spatial merging turns off fine directions and deletes their states rather than averaging two nonlinear states. Temporal splitting/merging changes statistical-history weights, not the number of model layers.

The original manual's spatial complexity `eq:dp-complexity` depends on a balanced tree and truncated subtree-budget tables; it cannot be directly applied to arbitrary degenerate trees. Log-domain dynamic programming describes the exact target distribution over real arithmetic. Actual `float64` marginals and random sampling remain subject to rounding. Small-tree enumeration tests verify partition functions, mode marginals, sampling, and budgets; they are not formal numerical-accuracy proofs for every scale.

## 7. The system theorem and implementation accounting must be distinguished

Original `thm:system-cost` in [chapter 9](theory_source/09_system_theory.tex) is not modified here. It assumes frozen maps, a passive exogenous observation stream, bounded orthogonal loss, accurate audits and complete mixture probabilities, additive node-kernel costs, correct delay ordering, and **exact real arithmetic**. Exogenous means that the algorithm's random choices do not alter the data. Arbitrarily nonstationary passive streams can satisfy this; an adversary that changes later data in response to actions does not automatically satisfy it.

The theorem's comparator uses its own cache history and the same frozen model. In expectation over the algorithm's random choices, the algorithm's cumulative complete cost is at most the independent reference's cost plus structural-learning cost, independent-cache catch-up cost, and additional control overhead. The number of reference-structure changes appears only in retrospective complexity, not as algorithm input. This is neither pathwise superiority over an oracle on every run nor an unrestricted comparison against arbitrary networks or compression algorithms.

The following three accounting layers must not be conflated:

1. **Mathematical specification:** `eq:full-cost/eq:all-cost/eq:common-cost` define squared error, stored words times prediction origins, operation units, and common/additional startup costs. `eq:hard-system-budget` is a peak-feasibility condition. Dividing block controller cost by `H` does not make it a single-origin peak.
2. **Numeric payload and declared code kernels:** `FrozenModel.cost_model`, actual executor calls, controller-array bytes, and operation counts compose `resource_cost`. One numeric-payload unit is 8 bytes; dot products are charged by declared scalar work. `node_resource_cost` is a component, not the whole algorithm cost. Controller/audit arrays, common buffers, temporary workspace, initialization, and finalization must be explicitly recorded in the corresponding version's ledger.
3. **Physical runtime measurements:** Python objects, allocators, library temporaries, evaluation inputs/predictions, logs, and process runtime make physical memory differ from numeric payload. Report RSS (process resident memory seen by the operating system), wall time, log writes, and baseline GPU memory. Theoretical word counts are not whole-machine peak RAM. When an upstream model lacks a calibrated, consistent, complete scalar-cost kernel, `resource_cost=null` means unknown, not zero.

Current `evaluate.py` has separate work proxies for shared and controller initialization, records `shared_initialization_cost` and associated time, and includes all trailing-wait payload and audit work. Checkpoint disk-loading time and bytes are reported separately; disk I/O is not calibrated to the same scalar price. If an older run still omits common startup, its `resource_cost` is not a complete numerical instance of original `cost_T^all`. Disclose that limitation or rerun the corrected version; changing documentation alone does not change old results. Mathematical common-startup terms must match the actual declared operation kernel. Uncalibrated I/O must not be described as proven zero cost.

Constants in original `eq:controller-memory-budget/eq:controller-compute-budget` bound one concrete layout, not arbitrary Python implementations. Actual code uses dictionaries for limited metadata, dynamic NumPy arrays, and reusable workspaces. Logged payload ledgers and RSS must be shown together. `K` limits active-node count, not automatically all Python runtime memory; there is currently no operating-system-level memory limiter.

## 8. Exact arithmetic, floating-point checks, and training reload

`float64` is double precision, not infinite-precision real arithmetic. Original `eq:float-cert` requires a verified numerical-error bound `δ_F` for each update, and readout also requires `δ_h`, with additional treatment of marginal-probability and sampling errors. The current implementation uses no interval arithmetic and has not verified `δ_F/δ_h` as universally valid constants. Therefore `state_error_bound_real_arithmetic` and `coefficient_error_bound_real_arithmetic` denote mathematical bounds for the real-arithmetic model.

The executor constrains final node scalars to their known amplitude bounds to prevent tiny rounding excursions. This is not a second projection of the whole correction vector and introduces no cross-direction fusion. `exact_prefix=true` means only specification-trajectory identity for the same zero initial state, prefix, and frozen map; it does not mean absence of floating-point rounding.

[diagnostics.py](../src/rememtree/diagnostics.py) separately runs full-history reference states and suffix recovery on real inputs, saving actual differences and mathematical bounds. A single-node loss check holds all other nodes at their full-history coefficients and replaces only one node. It must not be treated as the exact loss difference when all nodes change simultaneously. Diagnostics select fixed uniformly spaced times, record tolerances and violation counts, and separately account for full-history shadow updates, counterfactual replay, and dense-basis checks.

The training directory's `reload_check.json` verifies matching validation predictions after two independent reconstructions from file. The identically named file in a current ReMemTree evaluation directory checks actual test-prediction reload. Independent upstream baselines use `evaluation_reload_check.json` for actual test-reload evidence and retain a copy of the training-validation report. Inspect both the containing directory and `verified_on/split`. Reload agreement establishes reliable saving/loading, not accuracy, absence of overfitting, or bitwise theorem certification.

## 9. Verifiable constraints and remaining research questions

| Requirement | Main verification locations | Limits on interpretation |
|---|---|---|
| No input/target temporal leakage | `tests/test_data.py`, `data_manifest.json`, `feedback.csv` | Temporal extrapolation may remain very difficult |
| Update/readout agreement | `tests/test_model.py`, `tests/test_executor.py` | Agreement on finite cases does not certify all floating-point inputs |
| Actual deletion and suffix recovery | Executor-state dictionary, call counts, recovery diagnostics | Reconstruction after deletion can cause real accuracy loss |
| Legal trees, marginals, and temporal priors | `tests/test_controller.py`, [controller audit](controller_audit.md) | Short-run empirical frequencies are not proofs of exact probabilities |
| Saving, loading, and testing | Checkpoint hashes, reload checks, test archives | Same-device agreement does not imply bitwise agreement across hardware |
| Complete empirical cost | Payload ledger, controller/archives, initialization/tail charges, RSS/wall time | Proxy work is not electricity cost, FLOPs, or user latency |

Remaining empirical questions include dense-training versus sparse-deployment differences, fixed directions and variable order, recovery cost under slow contraction, controller overhead in low dimensions, an insufficient reference common-mean direction, long feedback delays, and nonstationary data. Explicitly reporting these limitations and testing them as planned helps establish the current model's actual contribution more than adding unproved modules.
