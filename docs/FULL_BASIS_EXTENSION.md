# ReMemTree-FullBasis: an explicit complete orthogonal basis extension

This extension is named, trained, and saved separately from the original ReMemTree. The original default `basis: contrast` retains the p−1 contrast directions; the new `basis: complete` uses p complete orthogonal directions. The change removes the structural restriction that the common direction is determined entirely by the frozen reference predictor. It guarantees neither better prediction accuracy nor a SOTA result.

## 1. Original restriction and the added direction

Let p≥2 be the number of prediction variables, `1_p` the p-dimensional all-ones vector, and `c_1,…,c_{p-1}` the original model's Haar contrast directions. They are pairwise orthogonal, have unit norm, and satisfy `1_pᵀc_j=0`. The original residual correction is confined to the zero-mean subspace.

Define a new constant direction:

```text
c_0 = 1_p / √p.
```

It is orthogonal to all original directions: `c_0ᵀc_j=(1/√p)1_pᵀc_j=0`. Its own squared norm is `p/p=1`. Thus the matrix `C∈R^(p×p)` with these directions as rows satisfies

```text
C Cᵀ = I_p,
Cᵀ C = I_p,
z = Cᵀ(Cz)  for every z∈R^p.
```

`I_p` is the p-dimensional identity matrix and `z` is any p-dimensional vector. The second identity follows directly from row orthogonality and invertibility of the square matrix. The original model has `C_oldᵀC_old=I_p−1_p1_pᵀ/p`, the projection that removes the common direction. The new model can reconstruct any vector completely.

Code indices start at zero: node 0 is `c_0`, and old contrast node j becomes node j+1. The root of `CompleteHaarTree` has only one child: the old contrast-tree root. All other parent/child relationships are shifted unchanged. Old prediction-node depths increase by 1, as does the new maximum depth. This is an executable memory node, not a dummy node used only to connect a diagram.

This is still a decomposition of output directions, not input signals. The common direction represents changes with the same sign in training-standardized coordinates. Returning to raw units multiplies each variable by its own training standard deviation, so this must not be interpreted as a dimensionless sum of arbitrary physical quantities.

## 2. Exact definitions of state, readout, and fusion

Shared features, state updates, and readout formulas remain the same as in the original model. Let t be the prediction origin, n the node index, `s_{n,t}` the state, `f_t` the shared causal features, `ξ_n` the fixed two-dimensional node-position code, and `ℓ_n` the node depth. Define

```text
A_s = κ U Uᵀ / (1 + ||U||_F²),
α_ℓ = α_min + (α_max−α_min) sigmoid(γ_ℓ),
s_{n,t} = (1−α_{ℓ_n})s_{n,t−1}
          + α_{ℓ_n} tanh(A_s s_{n,t−1} + W_e f_t + V_e ξ_n + b_e),
v = V_max · v_bar / √(1+||v_bar||₂²),
m_{n,t} = B tanh(vᵀs_{n,t} + a_fᵀf_t + a_ξᵀξ_n + β),
B = R_c / √N,    N=p,
r_t = Σ_{n∈A_t} m_{n,t} c_n,
ŷ_t = b_t + r_t.
```

`U,W_e,V_e,b_e,γ,v_bar,a_f,a_ξ,β` are shared parameters learned offline. `κ∈(0,1)` bounds the spectral norm of the recurrent state matrix; `α_min,α_max` bound update-rate coefficients; `V_max` bounds the readout-vector norm; and `R_c` is the total correction-amplitude budget. `||·||_F` is the square root of the sum of squared matrix entries, and `||·||₂` is the Euclidean vector norm. `A_t` is the current ancestor-closed set of active nodes, `b_t` the independently fitted and then frozen reference prediction, `r_t` the total correction, and `ŷ_t` the final prediction.

The new root uses position code `(0,1/2)`. Shifted depths of old nodes are normalized by the new maximum depth; interval-center coordinates retain their original definition. The complete-basis model therefore requires independent training. Old node states and parameter arrays in an original checkpoint must not simply be reinterpreted as a complete-basis model.

The common-direction coefficient contributes `m_{0,t}1_p/√p`, hence

```text
mean(ŷ_t) = mean(b_t) + m_{0,t}/√p
```

When the root is active, the model can change the common offset of the reference prediction. An empty configuration still outputs only the reference. Every nonempty legal configuration contains the new mean root, and adding a fine contrast direction must pay its ancestor costs.

Although the complete directions span the whole space, this does not mean that, with fixed K, R_c, and shared-parameter structure, the new model strictly contains every prediction function of the old model. N increases from p−1 to p, reducing the amplitude limit per direction. The common root consumes one activation slot, and position codes and depths change. Whether the extension helps must therefore be assessed by independent validation comparisons; the word "complete" does not imply monotonically improving accuracy.

## 3. Mathematical conclusions that remain valid

### 3.1 Squared loss remains exactly additive across nodes

Let the true future target be Y_t and the residual be `z_t=Y_t−b_t`. By orthogonality of the new basis, every legal active set satisfies

```text
||Y_t−ŷ_t||₂²
= ||z_t||₂² + Σ_{n∈A_t}(m_{n,t}²−2m_{n,t}c_nᵀz_t).
```

Proof: expand `||z_t−Σ_n m_nc_n||²`. Cross terms `m_nm_j c_nᵀc_j` in the quadratic term vanish for n≠j, leaving `Σ_n m_n²`. Input variables, features, and node coefficients need not be statistically independent. The original audit increments, per-node costs, importance weighting, and empty-slot correction therefore still apply.

The original lower bound caused by an uncorrectable common direction no longer applies. Diagnostic figure F49 permits that bound only for the original contrast model. The complete-basis model skips the figure and explicitly marks it inapplicable; it must neither be shown as a theoretical failure nor retain the old zero-sum conclusion.

### 3.2 Contraction and recovery bounds do not depend on zero-mean directions

Let s and s′ be two old states with the same current features. Since tanh has Lipschitz constant at most 1 and `||A_s||₂≤κ`, the same-node update map F_n satisfies

```text
||F_n(s,f)−F_n(s′,f)||₂
≤ [(1−α_{ℓ_n})+α_{ℓ_n}κ] ||s−s′||₂
= ρ_n ||s−s′||₂,
ρ_n = 1−α_{ℓ_n}(1−κ) < 1.
```

`ρ_n` is that node's contraction upper bound. If states start at zero and stay in `[−1,1]^{d_s}`, where `d_s` is state dimension, replacing a valid old state by zero and replaying w steps incurs error at most `√d_s ρ_n^w`. Multiplying by `B||v||₂` bounds readout error. The new root satisfies the same conditions, and recovery execution rules are completely unchanged.

### 3.3 Total-amplitude and loss-difference bounds remain valid

Since each `|m_{n,t}|≤R_c/√N`,

```text
||r_t||₂² = Σ_{n∈A_t} m_{n,t}² ≤ |A_t|R_c²/N ≤ R_c².
```

The bounded-target radius `R_y`, reference-prediction radius `R_b`, and constraint `R_c≤R_y+R_b` are unchanged. Let `R=R_y+R_b`. The squared-loss difference from replacing one component remains bounded by `4R·|Δm|`. Its proof requires only orthogonal unit directions and amplitude constraints, not zero-sum direction entries.

### 3.4 Changes to spatial-control and delayed-feedback conditions

Tree dynamic programming supports at most two children, including the new root's one-child case. A missing subtree uses a unit table with only zero-node budget; the new root must not be treated as having two real subtrees. The original controller, resident/per-origin replay execution, one-point audit, ghost tail block, and delayed-feedback lanes retain the same implementation.

The following quantities must be updated: candidate-node count `N=p`; node-mode count `d=NM`, where M is the number of execution modes per node; node subtree sizes; maximum ancestor-chain length; full-model parameter/tree-metadata bytes; and actual updates, readouts, and controller charges per block. If the original contrast tree's maximum depth is L_old, the new tree's maximum ancestor-chain length is `L_old+2`, and exploration coverage requires `K≥L_old+2`. A smaller old K cannot be retained while claiming positive selection probability for every node.

The implementation rejects adaptive configurations that fail coverage. A fixed-subtree reference may use a smaller K because it does not claim to explore every candidate node. At p=2, the complete tree already has two prediction nodes; exploring all nodes requires at least K=2.

The system theorem can be instantiated with the updated quantities and costs: orthogonal additivity, frozen shared maps, conditional mode independence, strict contraction, bounded targets, independent auditing, true issuance marginals, delayed maturity, and actual pricing are retained. Old numerical constants, fixed-tree counting examples, substitutions using N=p−1, and the zero-mean error lower bound cannot be cited unchanged. This argument introduces no online parameter updates and does not elevate finite-precision checks into a real-arithmetic proof.

## 4. Retaining O(p) transforms and old-model compatibility

The new root is represented by interval `[start,mid,stop]=[0,p,p]`, left weight `1/√p`, and right weight 0. Projection takes the prefix sum of all coordinates and multiplies it by `1/√p`. Synthesis adds `m_0/√p` at difference-array entry 0, subtracts the same value at entry p, and then takes a prefix sum. Existing batched PyTorch, NumPy, and sparse-reconstruction kernels use the same interval definition and do not retain a resident p×p matrix.

Original `HaarTree` construction, weight calculation, and default numerical paths are unchanged. `make_tree(p,basis)` creates `CompleteHaarTree` only when `complete` is explicitly specified. Old checkpoints without a `basis` field default to `contrast` through `ModelConfig`; no new node is inserted automatically.

Evaluation records `basis`, `predictor_name`, `model_variant`, `basis_node_count`, and `mean_direction_node`. `graph_zero_sum` is false for the complete-basis model. A display-only `model_label` override may use names such as `FullBasis/adaptive`; `execution_variant` and `config.variant` still retain the actual execution method without changing predictions or costs. Different model families must use separate checkpoints and result directories and must not be pooled under the same adaptive label.

## 5. Optional zero-readout initialization

Training configuration `zero_readout_init: true` calls `model.zero_readout()`, setting only `v_bar,a_f,a_ξ,β` to zero. State-update and encoder parameters keep their original nonzero initialization; in particular, U is not set to zero. All initial correction coefficients are then exactly zero, so training starts from the reference prediction.

This changes only the optimization starting point, not the model class, parameter constraints, or deployment theory. On the first step, supervised-loss gradients to state/encoder parameters are zero because the corresponding readout weights are zero; readout parameters can usually already receive nonzero gradients. After one update, the readout opens, allowing subsequent supervised gradients into the state and encoder. Explicit L2 regularization may still update these parameters on the first step, so zero supervised gradient does not mean that no parameters can change.

The default false preserves original initialization and training behavior. Reloading a checkpoint does not apply zero-readout initialization again; it restores all saved learned parameters.

## 6. Validation selection across clipping thresholds

Different clip candidates change the bounded target, so their `best_val_mse_model_scale` values cannot be compared directly to choose the best clipping threshold. The new setting is

```yaml
selection_metric: standardized_unclipped_mse
```

At each validation, multiply model outputs by `√p` to restore training-standardized scale and calculate mean squared error against true validation targets using the same training means/standard deviations but **without clipping**. This selection metric uses no test targets. It changes neither the training supervised loss nor the scope of the bounded theory.

Logs in the new mode contain both `val_mse` (bounded model scale) and `val_selection_mse` (selection metric). A checkpoint's `val_mse` and `val_selection_mse` correspond to the same selected step. In the summary, `best_val_mse_model_scale` is that step's bounded error and `best_val_selection_mse` its selection value. The former must not be mistaken for the separate minimum bounded error over all steps. The `selection_metric` field explicitly records the selection rule.

The default `selection_metric: model_scale` preserves old checkpoint selection and log columns. Existing models in old suites do not change automatically. Outer candidate selection must read `best_val_selection_mse` and verify `selection_metric`; changing only inner training while the outer loop still selects by bounded values is insufficient.

Formal reports also must not pool `total_objective=model_sse_sum+resource_cost` across different clip values into a single task ranking, because the bounded true targets differ. Across clip values, compare the common unclipped standardized `mse/mae` and resource cost. If `n_origins*mse+resource_cost` is separately defined as a common empirical score, explicitly identify it as a proxy for the unclipped task to which the original bounded system theorem does not apply. Resource variants of the same checkpoint may still directly compare the original `total_objective`.

## 7. Suggested validation candidates to fix in advance

First run a complete-basis reference with the original configuration, separately testing basis and initialization changes before limited validation tuning. A manageable candidate set compares the two existing learning rates `1e−3` and `3e−4` with a complete basis, lookback=32, and clip=3; separately compare `zero_readout_init=false/true`. If changing clip is necessary, add the same two learning rates with `clip=6, zero_readout_init=true`. Select every candidate by the same unclipped validation metric and record complete budgets and failures.

Do not arbitrarily form a large Cartesian product of all parameters or keep adding candidates based on test rankings. Extensions to lookback, state_dim, training steps, and controller period should be separately declared in advance and reported with their additional training/selection costs. Clip candidates must also satisfy `R_c≤R_y+R_b`; for example, clip=2, R_b=3, R_c=6 is invalid.

Controller resource selection should be evaluated independently on validation using the final frozen checkpoint, including controller costs. Larger E still requires more controller storage. Switching to a complete basis does not automatically resolve asymptotic-regret limitations of fixed E and the eta schedule. Final reporting should show original contrast, FullBasis, full/fixed/uniform/adaptive variants within each checkpoint, and the external model references fixed in advance.

## 8. Code entry points and verification

Relevant files: [tree.py](../src/rememtree/tree.py), [model.py](../src/rememtree/model.py), [train.py](../src/rememtree/train.py), [evaluate.py](../src/rememtree/evaluate.py), and [diagnostics.py](../src/rememtree/diagnostics.py). Adding `basis: complete` to a single-model configuration trains a separate complete-basis model, for example:

```yaml
basis: complete
zero_readout_init: true
selection_metric: standardized_unclipped_mse
```

Data, random seed, lookback, horizon, budgets, and device settings must still be supplied explicitly. Use new directories for `python -m rememtree.train --config <new_config.yaml> --output <new_training_dir>`, followed by `python -m rememtree.evaluate --checkpoint <new_training_dir>/checkpoint.pt --output <new_evaluation_dir> --variant adaptive`. Do not point these commands to completed output directories from the original experiments.

New tests cover complete orthogonality and reconstruction for arbitrary non-power-of-two p, old contrast-direction identity, old-checkpoint compatibility, shared-parameter Torch/NumPy agreement, correction of common offsets, zero-initialization gradient stages, one-child-tree delayed execution and cost, test reload, diagnostic applicability, and checkpoint selection when two validation metrics deliberately rank steps in opposite orders. Test data are explicitly synthetic unit-test fixtures and must not count as empirical results on real datasets.

For the complete basis, diagnostic files use `zero_sum_applicable=false` and `zero_sum_max_abs_error=null`. They separately record errors for contrast directions that must remain zero-sum, the constant root, `reconstruction_target=identity`, and full reconstruction. Passing numerical checks is implementation evidence, not unconditional performance or floating-point certification.
