# Independent review of model–theory–experiment consistency

Review date: 2026-11-28. This historical review covers the phase-one implementation, the frozen phase-one suite, and the theoretical source documents retained with the repository. It does not use unfinished test-set results to change the model. Here, a check "passing" means that the code agrees with definitions under explicit assumptions; it does not mean that finite experiments have proved the theory or established any conference acceptance level.

Version scope: the original conclusions about the zero-mean direction below apply specifically to the default `basis=contrast`. The subsequently added `ReMemTree-FullBasis`, validation selection across clip settings, and matched structural ablation are reviewed in Section 12. Do not impose the old model's common-direction restriction on the complete basis. The original main suite, FullBasis, horizon extension, TimeMixer, and foundation-model extension are distinct experimental protocols; completion must be established from their respective artifacts.

No causality or model-identity error requiring a halt to the prescribed neural training has currently been found. One evaluation-fairness issue was corrected: `uniform_4` previously inherited the adaptive configuration's larger `W` buffer. Fixed uniform replay now allocates only its own `w` feature slots, and reload verification follows the same rule. Formal results must be generated with the corrected evaluator; documentation updates do not retroactively correct old bills.

This review preserves the original phase-one `legacy/shared` readout scope. Later `unit_norm/directional` readouts have separate bounded weights per fixed direction; see [REPRESENTATION_DIAGNOSIS.md](REPRESENTATION_DIAGNOSIS.md). Statements below about shared readout parameters describe that historical configuration, not every current optional mode. Later experiment outcomes are reported in the root RESULTS page.

## 1. What this implementation actually learns

`p` is the number of variables predicted jointly, and `L` is the raw historical-window length of each input. Model input `x_t` stacks the observed vectors at time `t` and the preceding `L-1` positions. Its output is one future vector `D` observations ahead, not every future vector at `1,…,D`. Shared features `f_t=tanh(W_f x_t+b_f)` jointly include all variables and lags. `W_f,b_f` are offline-trained encoder parameters.

The default contrast tree decomposes **fixed orthogonal directions of the output residual**, rather than partitioning the raw inputs into disjoint subsignals. There are `N=p-1` internal prediction nodes. Each corresponds to a fixed Haar contrast direction `c_n`, with positive weights on one group of adjacent columns and negative weights on another. The complete basis adds a constant direction; see Section 12. Individual leaf coordinates are not extra forecasting experts. Column order comes from the data manifest and is not changed through test-set clustering or supervised learning.

All nodes share the encoder, state-update matrices, and readout parameters. They differ through fixed positional codes, update-time coefficients learned by depth, and their independent historical states. The current state of a node is `s_{n,t}`; its update uses the common `f_t`, rather than only input columns supported by that node's direction. Thus, "activating node n" does not mean "selecting a group of input features," and selected output directions do not directly establish causal importance of a group of variables.

Parameter sharing reduces parameter count and transfers the same update rule across nodes, but also constrains expressiveness. Two nodes with different positional codes can have different dynamics, yet they are not two arbitrary independent neural networks. If positional-code terms learn values near zero, nodes at the same depth with identical initial values and execution histories may become highly homogeneous. There are currently no node-specific input masks, independent expert matrices, learnable tree rotations, or arbitrary node embeddings.

Update-time coefficients learned by depth lie in the same allowed interval, but the code **does not enforce faster deep levels and slower shallow levels**. The accurate statement is that different depths may have different memory rates, not that ordered temporal scales are mathematically guaranteed.

Code references: `HaarTree.__init__` and `node_codes` in [tree.py](../src/rememtree/tree.py); `__init__`, `effective_parameters`, `_update`, and `_readout` in [model.py](../src/rememtree/model.py).

## 2. The default contrast model's zero-mean direction is a substantive expressive restriction

Let `b_t` be the reference prediction, `m_{n,t}` the correction coefficient for direction n, and `r_t` the total correction. Then

```text
r_t = Σ_n m_{n,t} c_n,
ŷ_t = b_t + r_t,
1ᵀr_t = 0,
(1/√p)1ᵀŷ_t = (1/√p)1ᵀb_t.
```

`1` is the p-dimensional all-ones vector, `ŷ_t` is the final prediction, and the sum includes only active nodes. Neural memory therefore cannot change the reference prediction in the common direction. If the true residual lies almost entirely along a shared rise or fall of all standardized variables, adding nodes, lengthening replay, or changing the controller cannot repair that component. Squared error decomposes exactly into common-direction error and N contrast-direction errors; the former is identical for all legal configurations.

Here, "zero-mean" refers to coordinates standardized using training data and divided by `√p`. If `σ_j` is the training-estimated standard deviation of variable j and `Δraw_j` is its prediction correction in original units, the constraint is `Σ_j Δraw_j/σ_j=0`, generally not `Σ_j Δraw_j=0`. It does not directly imply conservation of a total across raw physical quantities with different units.

The reference model is fitted independently by ridge regression, then norm-limited and frozen during neural training. Its normal equations minimize squared loss plus regularization **before projection**; the projected reference function is generally not the global solution of the projected-loss problem. The implementation correctly follows this explicit training protocol, but pre-projection closed-form optimality must not be described as optimality of the final predictor.

With a common coefficient-amplitude bound `B=R_c/√N`, where `R_c` is the total amplitude budget across all directions, activating k nodes also implies `||r_t||₂≤R_c√(k/N)`. Sparse deployment therefore reduces the available output amplitude. Datasets of different dimensions do not have equal relative capacity under the same K. This is not a code error, but it should be reported as a capacity factor.

Code references: `amplitude`, `base`, and `reconstruct` in [model.py](../src/rememtree/model.py); `fit_ridge` and the `set_base` call in [train.py](../src/rememtree/train.py); orthogonality and mean-direction checks in [tests/test_model.py](../tests/test_model.py).

## 3. Precise scope of "nested learning" and "split–merge"

Training is offline supervised learning with labels. All neural and ridge parameters are frozen at deployment. Online changes concern probabilities and statistics for structure/execution modes, and states updated by incoming observations. This implementation does not execute multiple nested gradient optimizers at deployment, or train a meta-optimizer that can generate arbitrary update rules. Its connection to Nested Learning should be described as design motivation involving hierarchical temporal scales, updatable states, and resource allocation; that motivation alone is not a complete reproduction of Google's method of that name.

Tree nodes and directions are fixed. The controller decides which nodes are active, resident, or temporarily replayed. A split adds permitted fine-grained contrast nodes; a merge disables descendant directions and deletes their states. The code does not average, compress, or distill child states into a parent, and does not dynamically create new directions. A parent maintains its state through its own update rule, without reading or writing child states. This enables per-node conditional-counterfactual accounting and also limits the meaning of "memory merging."

A seemingly natural addition such as global softmax gating, global normalization of the total correction, or allowing parent states to read child states would change current loss additivity or counterfactual independence. Such changes require a new proof.

Code references: `prepare_block` and `step` in [executor.py](../src/rememtree/executor.py); `choose` in [controller.py](../src/rememtree/controller.py). Theory references: `additive-loss` and `importance` in [05_audit_loss.tex](theory_source/05_audit_loss.tex).

## 4. The gap between dense training and sparse deployment has not been proved eliminated

Every offline training segment begins at zero state; supervised loss is scored only after `burn_in` origins, although preceding state updates still participate in backpropagation. All N directions contribute to every training-step output. Validation selects dense-state predictions run continuously from the beginning of the validation segment. Adaptive deployment may disable directions, delete states, and recover from finite suffixes, so its execution distribution is not identical to training or checkpoint selection.

Contraction bounds the difference between a recovered state and a full-history state under the same frozen updater. It does not guarantee small error when a useful output direction is omitted, or that dense training makes a small number of directions suitable for sparse selection. Orthogonality removes cross terms from output squared loss, not the statistical coupling induced by optimizing shared parameters.

A finite burn-in is not a full-history state either. With state dimension `d_s` and node-n contraction bound `ρ_n<1`, replacing a legal old state by zero and running b steps gives an error bound `√d_s·ρ_n^b`. At the slowest permitted end, `d_s=32, ρ_n≈0.975, b=32`, this bound is about 2.52 and is not automatically negligible. The frozen model's actual `rho_by_node` is more informative and should be reported alongside burn-in/replay diagnostics. The bound does not assert that the actual error reaches 2.52.

Strict contraction also makes this a forgetting memory, rather than an archive that preserves exact information indefinitely. Two legal states differing only in old history, then receiving identical future inputs, must converge exponentially. Slower contraction permits longer memory but requires longer replay. One cannot use uniform strict contraction to prove that a short suffix suffices while also claiming lossless retention of arbitrary distant details.

`w` counts encoded features. Each feature already reads a causal window of length L, so replaying w consecutive features generally covers up to `L+w-1` raw positions. Even `P_1` does not see only one raw observation. Replay width is therefore not the raw history length for model comparisons.

`full_retain`, `uniform_w`, `fixed_subtree`, and `adaptive` must reuse the same checkpoint; otherwise the comparison changes both representation learning and resource control. `fixed_subtree` uses the first K nodes in a fixed BFS order, primarily to test whether simply reducing node count suffices. It is not the optimal static tree under the same budget, which would require a separate validation-set static-tree selection protocol.

Code references: `train` and `dense_predict` in [train.py](../src/rememtree/train.py); `forward_window` in [model.py](../src/rememtree/model.py); `_replay` in [executor.py](../src/rememtree/executor.py); `evaluate_suite` in [run_suite.py](../scripts/run_suite.py).

## 5. Bounded training objectives and unclipped test metrics answer different questions

All learned models use training means and standard deviations and clip standardized targets/inputs to fixed ranges. The theoretical squared loss and online controller objective use these bounded coordinates. Reported `model_mse` corresponds to this objective; primary `mse` restores predictions to the standardized scale and scores them against **unclipped true targets**. `raw_mse` additionally restores original units.

These quantities are not interchangeable. For heavy tails, distribution shifts, or long-term trends, clipping may remove important amplitude information; improvement on bounded targets need not imply improvement on unclipped targets. The theoretical `G`, importance-estimator range, and recovery-loss bounds do not automatically apply to unclipped heavy-tailed squared loss. Total-objective conclusions from a bounded-loss theorem cannot simply be replaced with original-unit MSE.

TSLib neural baseline outputs are not constrained by ReMemTree's global norm bound, although their training labels and inputs use the same clipping. This is another model-assumption difference. `persistence` predicts the current clipped observation; `persistence_raw` repeats the current raw observation specifically to avoid artificially truncating a financial persistence reference. The latter explicitly lies outside the bounded recovery theory.

The original contrast suite selects both checkpoints and learning-rate candidates by bounded validation MSE, while also reporting unclipped test MSE in the main table. This prespecified protocol is not test leakage, but its selection metric and primary test metric differ and may rank candidates differently. FullBasis candidates spanning clip settings use the added unclipped standardized validation MSE; see Section 12. No version may retrospectively switch to the checkpoint with the best unclipped test score. Disclose clipping fractions for each dataset.

Code references: `Scaler` and `load_dataset` in [data.py](../src/rememtree/data.py); `_metrics` and `persistence_raw` in [evaluate.py](../src/rememtree/evaluate.py); `baseline_metrics` in [evaluate_baseline.py](../src/rememtree/evaluate_baseline.py); `selection_metric` in [run_suite.py](../scripts/run_suite.py).

## 6. Conditions and limitations of unbiased delayed auditing

Let H be the number of origins in a structural block, n a node index, and m an execution-mode index. Conditional on the entire fixed exogenous data sequence and the algorithm's history at the block start, every conditional-counterfactual readout and resource bill for mode `(n,m)` in that block has a definite value; maintaining all counterfactuals is unnecessary. Independently sample a uniform origin U in the block, preserve its actually issued readout and reference-direction projection, and compute the increment `g_U` once its true label arrives.

If the whole-block node resource cost is `bill`, the audit value is `g_U+bill/H`, not merely the resource cost at the sampled step. Let `π` be the actual inclusion probability when a mode was issued, `h̃` its normalized audited loss, and `I·h̃/π` its importance estimate, with I indicating mode selection. Conditional unbiasedness requires audit randomness independent of configuration randomness, an execution trajectory unaffected by whether it is audited, the issuance-time π, a future stream unaffected by algorithm actions, and feedback maturity before the next selection on the same lane.

The code uses independent substreams derived from `SeedSequence`, preserves original probabilities, and settles only matured feedback from the old lane before selecting the current block. Sharing one audit position across several nodes creates correlation, but does not destroy first-moment unbiasedness. The theoretical second-moment step uses a sum-of-squares bound and does not assume node independence.

The final block, with fewer than H actual origins, uses zero-loss ghost positions: sampling remains uniform over H positions. Sampling a position with no issued prediction yields `g=0`, while the actual whole-block resource bill is still divided by H. This unbiasedly estimates the average increment of the zero-padded block; multiplying by H recovers the actual total. Sampling only actual positions while still dividing by H, or deleting actual resource costs associated with ghost positions, would introduce bias.

Unbiased does not mean low variance. Smaller selection probabilities produce larger importance estimates, and a shared audit is not H independent samples. Phase one uses H=64 and receives one supervised audit per block. Short datasets may have only a few test blocks, weakening the evidence for structural adaptation. Each training seed also affects both parameter learning and controller randomness; three runs cannot separately identify these two sources of uncertainty.

The main protocol requires H≥D, so `q=1+ceil(D/H)=2` lanes suffice. Missing labels, uncertain extra label delays, noisy feedback quality, and trading/intervention settings where actions affect the environment are outside this protocol. Historical financial-price forecasting is passive. Returns, transaction costs, market impact, and medical decision benefits do not follow automatically from prediction MSE.

Code references: `mature`, `settle`, block-start sampling, and tail waiting in [evaluate.py](../src/rememtree/evaluate.py); `choose` and `feedback` in [controller.py](../src/rememtree/controller.py). Theory reference: assumptions and proof steps one and two in [09_system_theory.tex](theory_source/09_system_theory.tex).

## 7. Stronger conclusions that the current system theorem does not establish

The system comparator uses the same frozen model, feasible modes, and preprocessing, but its own cache history. The analysis first compares conditional counterfactuals on the algorithm's block-start cache, then pays a catch-up term between the two caches using contraction certificates. This step is explicit in the current theory. It must not be skipped by treating conditional-loss unbiasedness as an unbiased reward estimate for any independent policy.

The theory allows an arbitrary fixed nonstationary exogenous sequence, but the comparator itself may forecast poorly. The conclusion is not that every nonstationary stream can be predicted accurately, a statistical generalization bound, or a guarantee that offline nonconvex training reaches a global optimum. Finite theoretical diagnostics verify numerical inequalities only for particular inputs, nodes, and replay lengths; they do not replace the system proof.

Phase one fixes `epoch_blocks=E=8`, with default learning rate `eta=1/√J`, where J is the total number of deployment blocks. The manual's prior complexity `Xi` contains `J/E`. Even with no comparator structural changes, that contribution to `Xi/eta` grows as `J^(3/2)/E`. Thus, fixed E and default eta do not support claims of asymptotic sublinearity, an optimal regret rate under unknown variation, or theoretically guaranteed practical benefit. The finite-sample inequality still holds but may exceed actual cumulative loss; report whether it is nonvacuous.

Default eta and the exploration rate also read the known total length J. They do not read future observations and do not leak labels. They support an unknown future variation budget with a known evaluation horizon, rather than an anytime algorithm with unknown stopping time. An infinite-stream version would require a prespecified new schedule and corresponding proof.

If a separate validation extension uses `E∈{8,128}` and `eta∈{0.01,1/√J}`, retain the original main configuration and all candidate and selection evidence. Specify whether `1/√J` is a preregistered rule or a numerical value computed on validation and then frozen for testing; do not choose between those interpretations afterward. Larger E increases controller arrays and computation and must enter the validation objective. This extension does not automatically repair asymptotic theory or authorize test-driven candidates.

Theory references: `structural-bound`, `independent-cache-bridge`, and the final section in [09_system_theory.tex](theory_source/09_system_theory.tex). Implementation references: default eta/epsilon in [evaluate.py](../src/rememtree/evaluate.py) and [suite.yaml](../configs/suite.yaml).

## 8. Algorithm bills, physical hardware, and comparability

Resident node-state words, executed updates, readouts, and deletion/reconstruction events are recorded by the actual executor; it does not maintain hidden full-node shadow states. Controller storage, feedback archives, shared buffers, timestamps, temporary states, and runner metadata are separately billed. Prediction/controller payload retained while waiting for final labels continues to accrue costs. Shared frozen initialization and controller initialization are included in the declared work proxy.

However, `operation_units` is a declared scalar-operation/element-copy charging kernel, not a CPU/GPU hardware counter. Some common costs use conservative fixed-reservation kernels rather than tracing every Python instruction. Physical process RSS includes the interpreter, objects, evaluation arrays, and logs, whereas algorithm payload excludes them. Actual checkpoint-loading bytes and time are recorded, but disk I/O, framework deserialization, and all Python object overhead have not been calibrated to a common price. The total objective should be described as a deployment objective under the declared cost model, not a fully validated physical `cost_T_all`.

`full_retain` and `fixed_subtree` reuse the general executor, retaining some certificate/configuration metadata and one feature slot. A dedicated full-retention implementation could remove unnecessary recovery certificates, shared replay buffers, and workspace, and batch all node updates. The current reference is **full retention under a consistent execution kernel**, not the fastest or smallest possible full-retention implementation. A hardware-superiority claim would additionally require such an optimized reference measured under identical precision, device, batch size, and throughput/latency objectives.

Uniform replay now stores only its own width-w buffer. `requested_config_W` records the adaptive candidate configuration's request; `effective_buffer_W` records the history width actually allocated by the variant. Plots must not treat the former as every strategy's actual cache. A cost advantage also cannot be inferred by subtracting two different worst-case upper bounds: conclusions require actual bills under a common charging kernel or independent hardware measurements.

Adaptive node bills enter controller learning, while extra controller/audit costs are added separately in system comparisons. Even substantial node-cost reductions may increase total cost, especially for small p, small states, or short structural blocks. Show node costs, all declared costs, and actual runtime together, rather than only the most favorable quantity.

Current ReMemTree online execution is serial CPU NumPy float64; upstream baselines may use batched GPU float32 inference. Their `wall_seconds` may also have different timing boundaries. Sorting these values does not establish a speed advantage under equal conditions. Upstream `resource_cost=null` means a common complete charging kernel has not been calibrated, not zero cost. Total training compute, energy, and carbon emissions are excluded from the deployment objective.

Code references: `FrozenModel.cost_model` in [model.py](../src/rememtree/model.py); cost and initialization fields in [evaluate.py](../src/rememtree/evaluate.py); `timing_definition` and `cost_caveat` in [evaluate_baseline.py](../src/rememtree/evaluate_baseline.py); [controller_audit.md](controller_audit.md).

## 9. Generalization claims the current suite can and cannot support

Phase one trains separately on electrical equipment, foreign exchange, public-health surveillance, and weather data, with an additional separate ECB foreign-exchange snapshot. It examines **applicability of the same model design after separate training in multiple domains**, not cross-domain zero-shot generalization of a shared checkpoint or patient-level clinical generalization. `illness` is population-level public-health surveillance; it does not replace individual medical datasets with patient splits, missingness mechanisms, and clinical endpoints.

The original main suite predicts one future vector 4 observations ahead; the independent `horizon_suite` extension must report its actual horizons separately. Hourly, trading-day, weekly, and ten-minute observations have different physical prediction distances. The main suite uses a sequential 70/10/20 ratio split, independent segment zero-padding, and zero states. It does not automatically reproduce each paper's customary splits or 96–720 multi-step settings. Pinned, verified official source under a common adapter protocol is not a reproduction of official paper scores.

The common training budget is 300 Adam updates and two learning-rate candidates. ReMemTree uses 16 segments per step and 16 scored origins per segment, matching the baselines' 256 single origins per step in **nominal supervised target-vector count**. ReMemTree additionally uses burn-in, overlapping windows, and backpropagation through states. Sample dependence, computation, parameter counts, training time, and regularization strength differ. ReMemTree minimizes channel-summed loss plus explicit L2; baselines default to coordinate-averaged MSE and L2=0. Equal update counts are not equal computation, optimization difficulty, or sufficient convergence.

The first seed selects the learning rate and also appears among the three reported seeds. This common practice still requires disclosure; the other two seeds use the selected hyperparameters. Variation across three seeds is not an independent-and-identically-distributed confidence interval for temporally dependent test errors. If temporal block resampling is added, prespecify its block length and comparison unit. Persistence predictions are identical across seeds; repeated records are not extra independent samples.

The original suite itself does not cover large pretrained time-series models, all runnable nearest neighbors addressing AURA/PADRE/update-rule aggregation directly, or a validated optimal static-structure reference. Later foundation-model, TimeMixer, and other extensions require separate review of data access, context length, pretraining sources, and completion evidence. Adapter code alone does not establish that a comparison finished. The current implementation and initial suite do not support claims of surpassing every neighboring mechanism or establishing top-conference-level overall novelty. Novelty assessment requires an explicit comparison of assumptions, states, actions, feedback, and complexity; architecture names and figure counts are not substitutes.

Code references: [suite.yaml](../configs/suite.yaml), [ecb_suite.yaml](../configs/ecb_suite.yaml), and `PROTOCOL` and training functions in [baselines.py](../src/rememtree/baselines.py); [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md), [RELATED_BASELINES.md](RELATED_BASELINES.md).

## 10. Limits of reproducibility and numerical guarantees

Formal evaluation reloads the checkpoint saved by training. Another independent load starts from zero state, replays already-issued configurations, and checks exact equality of every test prediction. This verifies persisted predictor and execution-protocol identity. It does not re-prove controller-policy optimality or claim bitwise identity across BLAS implementations, operating systems, PyTorch versions, or GPUs.

The float64 log-space controller and bounded states reduce numerical risk, but interval arithmetic is not implemented. `exact_prefix` means that origins, prefixes, and state advances correspond exactly, not that rounding error is absent. Exact real-arithmetic marginals, exact sampling, and contraction guarantees in the theory must be distinguished from floating-point engineering checks.

Historical-feature recovery is valid only while shared parameters remain frozen. Online encoder updates may invalidate cached-feature semantics. Changing state mappings, readouts, directions, or amplitudes also requires redefining recovery certificates and archived original predictions. Such changes are currently prohibited as supposedly minor tuning that leaves the theory unaffected.

Current scripts support reuse at the level of completed jobs, not exact resumption from an arbitrary interruption within training. Saving optimizer state does not establish restoration of control flow, every random state, and data-sampling state for stepwise continuation. Retain failed directories and version information.

Test references: [test_evaluate.py](../tests/test_evaluate.py), [test_suite_model_identity.py](../tests/test_suite_model_identity.py), [test_controller.py](../tests/test_controller.py), and [test_diagnostics.py](../tests/test_diagnostics.py). These are falsifiable implementation checks. None treats finite-sample success as a universal theoretical proof.

## 11. Minimum requirements for honest reporting

- Report unclipped standardized error, bounded model error, original-unit error, and clipping fractions together.
- Compare resource variants in groups sharing one checkpoint. Fixed subtrees, full retention, and uniform replay use their own actually required buffers.
- Present declared-cost objectives and hardware time separately. Leave uncalibrated costs null and retain initialization, controller, and tail-waiting bills.
- Report actual available controller audits, selection/residency trajectories, dense-to-sparse error changes, and actual recovery discrepancies.
- Cost advantages must cover added controller costs. Retain outcomes with no advantage or worse predictions.
- State separate evidence for separately trained multi-domain applicability, numerical checks, system theorems, and originality. They do not substitute for each other.

## 12. Final read-only supplementary review of old and new models

This review only reads core implementations and runs existing tests; it does not modify numerical paths while training is running. It covers `train.py`, `data.py`, `model.py`, `tree.py`, `executor.py`, `controller.py`, `evaluate.py`, FullBasis selection rules, and the matched-basis script. Models and hyperparameters were not selected or changed using formal test scores. No new reproducible error in causality, tree closure, feedback attribution, or replay bounds was found. This conclusion is limited to the checks performed, not a guarantee that the program has no defects.

### 12.1 Itemized checks of data flow and execution protocol

| Check | Current implementation and evidence | Scope |
|---|---|---|
| Training labels | `x=train.inputs()[:n_origins]`, `y=train.y[D:]`; segment-origin indices select both inputs and corresponding targets; burn-in excludes only its scored portion | Every scored prediction uses its own `t+D` label; training, validation, and test labels do not cross segments |
| Causal inputs | Each lag in `Segment.inputs` writes only the current and preceding observations; segment starts use zero-padding; shared encoding and reference prediction operate rowwise | Preallocating a complete offline input array does not consume future rows early; the formal online loop uses only current `x[i]` |
| Validation/test separation | Training fits train and selects on val; evaluation first loads a fixed checkpoint and checks data hashes, column order, boundaries, horizon, and scaler | Test labels do not update neural weights; matured test labels are used only by the prescribed online structural controller |
| Delayed supervision | Audit records retain issuance-time coefficients and reference projections; only the actual current observation with `target==i` matures a label; settlement waits for the block's resource bill to close | Past predictions are not regenerated; unavailable labels are not sent to the controller |
| Lane attribution | `choose` saves block/lane/epoch/position/node modes/issuance marginals; `feedback` checks attribution and prohibits duplicate or missing feedback | The previous block on the same lane settles first; there is still only one physical state pool |
| Block-start ordering | Settle the old same-lane block, then mature the current observation and choose a new configuration; `H≥D` places the old block's latest target strictly before the new block starts | Valid for the declared fixed delay; missing labels and uncertain additional lateness are not automatically supported |
| Replay bounds | Configuration checks `1≤w≤W` and membership in the grid; every ring-buffer slot checks its timestamp; replay includes the current feature exactly once | `P_w` always replays from zero and cannot borrow an old resident state; disabled nodes receive no hidden updates |
| Deletion/recovery | Delete states no longer resident at block start; carry a resident state only with continuous timestamps and valid certificates, otherwise replay it | Deleted states cannot provide free recovery; temporary workspace is separately billed |
| Tail block | Uniform audits include zero-loss ghosts, while retaining real resource fees; the last D observations mature feedback without issuing extra predictions | Padding does not increase the number of actual predictions; retained tail payload remains billed |
| Checkpoint | Parameters, ridge, and structural buffers load via strict `state_dict`; old checkpoints without basis metadata mean contrast; complete bases regenerate trees of the correct size | Predictions along the same deployment path are reproducible after saving/loading; the complete basis is not silently interpreted as the old tree |

Future-suffix perturbation checks in `test_evaluate.py` verify that earlier predictions and selections remain unchanged. `test_suite_model_identity.py` additionally enumerates small configurations and ghost-audit positions to check node-conditional execution-trajectory independence and the expectation of importance estimates. This is implementation evidence, not a formal proof for arbitrary inputs and sizes.

### 12.2 Conclusions that remain applicable or cease to apply to FullBasis

The complete basis explicitly adds `c_mean=1_p/√p`, giving a p×p direction matrix and N=p prediction nodes. The new root has one child; old node IDs, parent pointers, and depths shift together, and ancestor closure and the longest exploration chain are updated. Tests cover orthogonality, complete reconstruction, Torch/NumPy agreement for arbitrary non-power-of-two p, and control over a single-child subtree. The minimum complete-basis exploration budgets for the current five datasets appear below. FullBasis K=6 covers all of them; weather exactly reaches the longest-chain requirement.

| Dataset | Variables p | Complete-basis nodes N | Minimum K for exploration of every node |
|---|---:|---:|---:|
| etth1 | 7 | 7 | 4 |
| exchange_rate | 8 | 8 | 4 |
| illness | 7 | 7 | 4 |
| weather | 21 | 21 | 6 |
| ecb_fx8 | 8 | 8 | 4 |

Orthogonal loss additivity, shared-state contraction, suffix recovery, bounded corrections, and conditional auditing remain applicable, with the new N, mode count, tree depth, and actual costs substituted. The complete basis can correct common shifts; the old zero-sum restriction and common-direction error lower bound no longer hold, so F49 must be marked inapplicable. A complete direction space does not imply that the function class under the shared parameters, K, and `R_c` strictly contains the old model's class: N, per-node amplitude, and mandatory ancestor costs change together.

The asymptotic limitation of the old E=8 default schedule remains as described in Section 7. FullBasis's preset E=128 and fixed eta=0.01 do not automatically establish sublinear or optimal dynamic regret either. Validation tuning provides selection evidence on finite tasks, not a new regret-rate proof.

### 12.3 Cross-clip selection and structural pairing

FullBasis uses `standardized_unclipped_mse` both within training and for outer candidate selection. For the same data/split, training means and standard deviations do not depend on clip, so candidate selection evaluates identical unclipped validation labels. Log `val_mse` remains the bounded model-scale error. `val_selection_mse`, the payload field of that name, and summary `best_val_selection_mse` are selection values. `best_val_mse_model_scale` is the bounded error at the selected step, not the score of another independently optimal step. Candidates cannot each change selection metrics and then be ranked together.

Original `total_objective` values under different clip settings use different bounded targets and cannot directly rank models across clips. Compare common unclipped MSE and resource bills separately. A newly defined `n_origins*mse+resource_cost` would be another unclipped empirical proxy, not a conclusion of the original bounded theorem.

`run_matched_basis.py` is a structural ablation conditional on FullBasis-selected hyperparameters: it uses only the first seed, changes only the training basis to contrast and the administrative role to ablation, retrains from scratch, and retains the validation-selection rule and source hashes. It does not independently optimize contrast hyperparameters, share a checkpoint, or constitute F43's execution ablation. N, B, positional codes, and gradients all change with the basis definition; differences cannot be attributed to merely one additional scalar parameter.

### 12.4 Actual boundaries of data timestamps and target units

A read-only check of the five fixed local CSVs found all dates parseable and nondecreasing. Weather contains one fully duplicated row: zero-based rows 19043/19044 both have `2020-05-12 06:00:00`. Row 21514 jumps from `2020-05-29 09:30:00` to `11:10:00`, a 6000-second interval. Both occur in the training segment under the current ratio split; validation and test retain 600-second intervals. This is not early access to test labels and does not require changing already-frozen data, but the training stream must not be described as strictly regular everywhere.

The task always defines t+D by observation-row index. Current Weather test D=4 corresponds to the normal 40 minutes; that does not imply exactly 40 minutes between every training input/target pair in the full original data. General `load_dataset` follows input row order without automatically sorting or repairing arbitrary user CSV timestamps. Confirm temporal order before using new data. A segment array named `raw` has original units without scale transformation, but has undergone the prescribed causal missing-data handling; it must not be described as original missing labels without any cleaning.

### 12.5 Final wording on reloading, arithmetic, and cost

A learned checkpoint is not an online hot-recovery snapshot. It does not save the live resident states, feature ring buffer, PTW stack, pending audits, and every online random state. Current test reload starts at the segment boundary and replays already-issued configurations. Completed-job reuse and prediction recomputation from the beginning have been verified. Lossless continuation from an arbitrary online interruption has neither been implemented nor established by these checks.

Effective matrices/step sizes computed and exported during GPU training can differ in the final rounding bits when reconstructed after CPU loading. The current exact check compares two reloads through the same deployment path; it does not claim bitwise identity between GPU training and CPU deployment paths. Contraction and orthogonality theorems still assume ideal real arithmetic. No interval certification covers the entire controller's floating-point and sampling errors.

Resource bills include declared initialization, node execution, common buffers, controller, feedback, and tail-waiting payload. I/O, interpreter/object overhead, and heterogeneous hardware costs remain uncalibrated to one price system. Repricing a fixed action trajectory shows only that trajectory's bill under different prices. It does not imply that rerunning the adaptive policy at new prices selects the same trajectory or preserves its advantage. Orthogonal proofs, numerical diagnostics, real forecasting results, full hardware advantages, and SOTA are distinct evidence levels; none follows automatically from the preceding one.

Commands used for this review:

```text
python -m pytest tests/test_data.py tests/test_model.py tests/test_full_basis.py tests/test_executor.py tests/test_controller.py tests/test_evaluate.py tests/test_suite_model_identity.py tests/test_train_selection.py tests/test_matched_basis.py -q
```

Result: **79 passed (18.47 seconds)**. This is the result for these 9 relevant files, not the entire repository's test count. This review did not start or alter server training jobs.

### 12.6 Neural parameter count is not the total number of data-fitted coefficients

ReMemTree's `training_summary.json.parameters` counts `model.parameters()`: parameter elements optimized by neural gradients. The independently fitted training-segment ridge `base_weight` is stored as a frozen buffer and excluded from that field. It contributes another `p(pL+1)` fitted coefficients, where `p` is the variable count and `L` the input-window length. Training-scale means and standard deviations contribute another `p` data estimates each.

Consequently, this neural-parameter field alone cannot establish how many fewer learned coefficients the complete model has than another backbone. Capacity reports should distinguish neural parameters, ridge coefficients, scale statistics, and fixed structural buffers. The executor separately accounts for declared shared-weight payload; freezing the ridge matrix does not remove it from the execution bill. Neural parameter counts, numerical storage payload, and actual process memory remain distinct measures.
