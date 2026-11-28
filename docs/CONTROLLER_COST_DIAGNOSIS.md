# Controller-cost lower bound: read-only code diagnosis and candidate mechanisms for a later version

> Source and version scope: the main text preserves a read-only diagnosis of the phase-1 **shared readout** and its candidate recommendations. It is not a result from the current confirmation task, and no new controller mechanism has been implemented on this basis. The listed prices, state dimensions, tree structure, fixed epoch settings, and workspace-charging conditions must not be omitted. Conditional adjustments for the new directional readout appear at the end. Shared costs must not be canceled across different predictor checkpoints.

This report did not read real test predictions or test scores and did not modify source code, formal configurations, or formal results. Numerical checks only instantiate trees/controllers and call pure cost formulas: no training, data-based parameter selection, or hardware-speed measurement.

## 1. Conclusion and scope

With the current defaults `state_dim=32, feature_dim=8, W=16, E=8` and original prices `lambda_M=1e-6, lambda_C=1e-8`, adaptive necessarily has a higher **defined resource-proxy cost** than full_retain for the same frozen predictor. Persistent controller-statistics storage alone is sufficient to prove this, regardless of prediction quality, selected nodes, random seed, or test performance. Tuning eta/epsilon alone therefore cannot reverse this pure resource comparison.

All candidate dimensions under the FullBasis default E=128 also have the positive lower bounds below. For ds=64/df=16, the guarantee requires including the workspace reservation explicitly charged by the current ledger. This conclusion must not be extended to arbitrary E, state dimensions, prices, or modified implementations. For example, the conservative bound for ds=64/df=16/E=8 is negative and therefore does not prove that it is necessarily more expensive.

The comparison concerns `resource_cost`, not prediction loss or `total_objective = model_sse_sum + resource_cost`. Adaptive could still theoretically reduce the total objective through lower prediction loss, but that requires independent validation and an untouched confirmation task. Prediction conclusions cannot be inferred from a pure resource lower bound.

## 2. Checking the constants term by term

Define p as the number of output variables; N as the number of executable tree nodes (contrast: N=p−1; complete: N=p); s as state dimension; f as shared-feature dimension; K as the active-node budget; W as feature-history length; E as epoch blocks per PTW lane; and L=1+log2(E) as the number of levels on each active path. M is the number of modes per node and q is the number of delayed-feedback lanes. In all formulas below, a word is the ledger's 8-byte numeric unit, not a complete Python object or RSS.

For W=16, the length grid is {1,2,4,8,16}. Each length has both R and P modes, so **M=10**. The implementation requires H>=D>=1, hence q=1+ceil(D/H)=**2**.

The controller's persistent numeric arrays are counted by `controller.py:controller_array_bytes`:

\[
P=qLNM+NM+4N=[(qL+1)M+4]N.
\]

- q lanes, each with L intervals, each interval holding a complete N×M cumulative importance-estimate array;
- an N×M exploration-marginal array;
- four length-N int64 arrays: parent/depth/subtree_size/caps.

Thus E8 gives L4 and P=**94N**; E128 gives L8 and P=**174N**. These are actual persistent NumPy arrays. Pending node/mode/probability arrays, runner archives, workspaces, configuration dictionaries, and other items are not yet included.

For full_retain, each node has `resident_words=s+4`, and the runner additionally charges 3 configuration-metadata words. Its differential term is therefore **(s+7)N**: **39N** for s32 and **71N** for s64. Shared-model weights, Haar-tree metadata, rho, shared inputs/features, and state workspace are identical between two executors of the same checkpoint and cancel in the comparison; they have not been removed from the full ledger. Adaptive retains W history items, while full retains only 1. The difference is **(W−1)(f+1)** words, where the final 1 is the timestamp.

The complete per-node costs in `model.py:cost_model` and `evaluate.py` give:

\[
c_F=2s^2+2sf+19s+32,\qquad c_h=2s+2f+19,
\]
\[
c_F+c_h=2s^2+2sf+21s+2f+51.
\]

For s32/f8 these are **3200 and 99, totaling 3299**; for s64/f16 they are **11488 and 179, totaling 11667**. From the first prediction onward, full_retain performs exactly one update and one readout per node. Additional updates following R/P reconstruction cannot be treated as free.

After the current spatial DP calculates marginals, its workspace upper bound is

\[
U=2NM+2N+2S+5(K+1),\quad S=\sum_{v=1}^N(\min(K,\text{subtree_size}_v)+1).
\]

This is the term-by-term sum of code counts, not a big-O guess. For K>=1, S>=2N, so U>=(2M+6)N+5(K+1). **At every prediction time, the current evaluator charges persistent controller arrays plus the historical workspace peak, or the larger live peak, whichever is greater.** U may therefore enter this ledger's per-point lower bound. This is a workspace-capacity reservation proxy, not a claim that temporary DP arrays are physically alive at every moment. Python container/allocator overhead is outside this numeric-word ledger and has separate RSS evidence. Charging object overhead only to full would not be a valid way to improve adaptive's comparison.

## 3. Resource-impossibility lemma and proof

Assume both execution methods use the same frozen model, input window, N/s/f, prediction time range, prices, and current complete ledger. Full_retain uses W=1 and N R1 nodes; adaptive satisfies the current budget and feedback protocol. Let λM and λC denote prices per word and per computation unit. Let Δ_t be adaptive resource cost minus full resource cost at prediction t.

**Lemma.** Without inspecting any labels or outcomes, the following lower bound holds:

\[
\Delta_t\ge
\lambda_M\{P-(s+7)N+(W-1)(f+1)\}
-\lambda_C N(c_F+c_h)=:\delta_0.
\]

Under the current ledger that reserves DP workspace at every point, we also have

\[
\Delta_t\ge\delta_0+\lambda_M U=:\delta_1.
\]

**Proof.** Charges for the common model, encoding, reference prediction, and common workspace are identical and cancel. Adaptive stores at least P controller words and W buffer entries. Full's differential storage is exactly (s+7)N node/configuration words and one buffer entry. Adaptive's actual node updates, readouts, controller computation, audits, and additional archives all have nonnegative costs. To give adaptive the greatest possible advantage, set all of these to zero. Full's complete per-point node computation is N(cF+ch); subtract all of it as a possible adaptive saving to obtain δ0. After the first choose call, the code has calculated marginals, and every prediction point is charged at least the persistent controller arrays plus peak workspace U. Therefore λMU may also be added. The bound holds pointwise and hence for every random configuration path. Summing over T predictions, additional adaptive initialization and trailing-feedback cleanup remain nonnegative, while common initialization cancels. The cumulative resource difference is therefore at least Tδ0 or Tδ1. QED.

For the default s32/f8/E8/W16:

\[
\delta_0=(55N+135)10^{-6}-3299N10^{-8}
=(22.01N+135)10^{-6}>0.
\]

This bound therefore covers not only p<=21 but every N satisfying the same protocol. **Increasing p alone, without changing the storage implementation, dimensions, and prices above, cannot remove this obstacle.**

For FullBasis E128 and K6, using U>=26N+35:

- s32/f8: δ1 >= (128.01N+170)×10^-6;
- s32/f16: δ1 >= (122.73N+290)×10^-6;
- s64/f16: δ1 >= (12.33N+290)×10^-6.

All are strictly positive. E8/s64/f16 has no corresponding positive guarantee; the default lemma must not be applied to that different configuration.

Independent array/formula checks (not data experiments, K6):

| p / basis | s / f / E | P words | full node+configuration words | U words | δ0 / prediction | δ1 / prediction |
|---|---|---:|---:|---:|---:|---:|
| 7 / contrast | 32 / 8 / 8 | 564 | 234 | 207 | 0.00026706 | 0.00047406 |
| 21 / contrast | 32 / 8 / 8 | 1880 | 780 | 621 | 0.00057520 | 0.00119620 |
| 7 / complete | 32 / 8 / 128 | 1218 | 273 | 243 | 0.00084907 | 0.00109207 |
| 21 / complete | 64 / 16 / 128 | 3654 | 1491 | 657 | −0.00003207 | 0.00062493 |
| 21 / complete | 64 / 16 / 8 | 1974 | 1491 | 657 | −0.00171207 | −0.00105507 |

A negative lower bound means only that this lemma cannot rule out savings. It never means that actual savings have occurred.

## 4. Minimal, substantive improvement priorities

**First priority: compress cumulative statistics without changing the original probability distribution.** Each settled block adds nonzero values to at most K (node,mode) coordinates, yet every interval currently stores a dense NM array. Sorted compact index/value arrays could store nonzero cumulative values, switching to dense when an actual byte threshold is exceeded. Charge explicitly for indices, values, capacity, conversion, and merge workspaces. Do not claim zero cost using dictionaries whose Python overhead is uncharged. Preserving the same chronological addition order per coordinate and supplying zeros at query time reconstructs the same log-weight. The PTW, exploration, and importance-estimation formulas can all remain unchanged.

Multiple active intervals in the same lane often have the same start, so their cumulative vectors and counts up to the current time are identical. They can share an object and be updated once; each interval's own log_w and completed-left-subtree weight must remain separate. Empty intervals need not allocate separate all-zero matrices. **Different delayed-feedback lanes have seen different block sequences, so their mutable cumulative statistics cannot simply be merged.** They may share immutable zero templates, tree geometry, and priors, or use copy-on-write after explicitly establishing identical states at a particular time. Sharing checks/reference metadata are still charged.

**Second priority: sample the defined configuration first, then query exact unconditional marginals only for the selected modes.** Temporal β comes from past feedback. First sample exploration/exploitation, the temporal component, and a legal configuration under the original mixture distribution. Then, for at most K selected modes, calculate the exact π after mixing every temporal component and retain it in the issuance archive. Mathematically, the full N×M marginal matrix need not be generated, persisted, and returned. The probability must be the **mixed unconditional π**, not the probability within the sampled component or conditional on exploitation. Queries occur before labels arrive and do not change the sampling distribution, preserving importance-estimator unbiasedness. The full marginals in the current metadata are deleted immediately, making these actual temporary arrays a suitable target for reduction.

**Optional exact incremental DP requires accounting for cache costs first.** The `+eta*count/2` term in centered log-weights is the same shift for every node; for budget k it becomes `+eta*count*k/2` in the root table. This global shift need not trigger recomputation of every node. Other nonzero loss updates affect only selected nodes; because configurations are ancestor-closed, the ancestors requiring recomputation are also selected. However, caching each interval's DP table across blocks adds real storage. Enable it only when the computation price saved exceeds cached words × retention time × storage price plus update/conversion charges, using only currently known counts/dimensions for the decision. Do not trade more cache for speed while retaining the old memory charge.

These optimizations preserve the same finite expert family and mathematical distribution. The original statistical argument can be retained with new, honest controller storage/computation bounds and numerical checks against small-tree enumeration, marginals, and same-random-stream regression. They do not guarantee eventual superiority over full. Before coding, substitute the new representation's worst-case capacity into the δ formulas to reject designs that remain impossible under the bound.

**Changing E from 128 to 32 reduces a fixed number of levels; it is not a storage-mechanism breakthrough.** L falls from 8 to 6, saving 40 persistent-statistics words per node, but changing the temporal-partition family/epoch does not solve the default s32 persistent-cost obstacle. If included in a later study, declare it in advance and select using validation. Do not rewrite the completed original protocol.

**Charging workspace by execution stage requires a separate declaration.** The original ledger treats the high-water workspace mark as reserved capacity at every point. If a new implementation actually frees/reuses temporary arrays, a stage-resolved physical numeric-payload ledger may be added. Apply the same rule to every method, retain the old-ledger comparison, and re-prove the complete cost bound. Changing the bill without a corresponding implementation change is not algorithmic savings.

## 5. Counterfactual skipping/full fallback after freezing an active configuration

The safe order is: at block start, use only permitted history to determine the defined policy/sampled configuration and retain its issuance probabilities; execute that configuration and retain the required audit quantities; provide feedback after true labels arrive. A configuration may be frozen before eliminating **unnecessary computation**, provided that outputs, exact selected-mode probabilities, and feedback quantities remain unchanged.

The decision to skip cannot first inspect the current block's actual error or use supposedly free counterfactual predictions from full/other modes. Counterfactual state advancement, recovery, prediction, and auditing all incur charges. It is invalid to freeze an "adaptive configuration," secretly execute full, and retain the original configuration's π.

Skipping statistical learning/sampling itself, for example by retaining an old configuration for several blocks, defines a new online policy. It requires explicit predictable activation probabilities, complete action probabilities and feedback estimators, and a new skipped-loss term or proof for a restricted comparison family. Simply removing unexecuted blocks from the regret sum is invalid. If a state-contraction bound supports approximate update skipping, the output-error bound must also be propagated into prediction-loss cost; equivalence to the original exact model can no longer be claimed.

A cost-admission threshold calculated from dimensions/prices can statically choose whether to run adaptive control or fixed execution before test data are viewed. That is a reasonable new system design. If full activates N nodes while the original budget K<N, full fallback violates the original hard budget. A new resource tier/comparison family must be explicitly allowed rather than quietly included in the old theorem. A fixed budgeted subtree can still satisfy K, but its prediction cost requires new validation evidence.

The next step should first freeze a small number of representations that could genuinely pass cost admission and their pricing protocol, adjusting them only with training/validation. Then preregister a new confirmation task whose labels/results have not been viewed, together with success criteria. The existing 414 delivered artifacts remain evidence for the old protocol. Repeatedly using them to select new strategies and then calling them unseen-test validation is invalid.

## 6. Conditional adaptation for the phase-2 directional readout

The new `readout_mode=directional` does not change the controller, residency/replay protocol, or state recurrence. When comparing adaptive and full_retain for **the same directional checkpoint**, all resident readout parameter tables, normalization initialization, and common serial workspace are still identical and cancel in the execution-cost difference. They remain in each strategy's complete ledger. These terms cannot cancel when comparing two different predictors, shared and directional.

Per-node arithmetic `readout_units` is unchanged, but the current evaluator adds `s+f+1` units for actual per-node advanced-indexing copies. This section therefore uses

\[
c_h^{\mathrm{directional}}=2s+2f+19+(s+f+1).
\]

For s32/f16, c_h=164 and c_F+c_h=3876; for s64/f16, c_h=260 and the total is 11748. Under the original E128/K6/W16 and prices, the corresponding workspace lower bounds in the main text become:

- s32/f16: δ1 >= (122.24N+290)×10^-6;
- s64/f16: δ1 >= (11.52N+290)×10^-6.

Both remain strictly positive. Changing the readout representation alone therefore does not solve adaptive's resource obstacle relative to full_retain under these conditions. To give adaptive the greatest possible advantage, the proof already sets adaptive node-readout cost to zero. Increasing full_retain's copy cost only reduces the conservative lower bound, so the old unadjusted numbers cannot be reused.

The serial-readout temporary numeric-array upper bound is `max(2s,f+2,4)+1` words. The evaluator reuses the original `5s` common-workspace words and charges additionally only for the excess `max(0,max(2s,f+2,4)+1−5s)`. This excess is zero for the actual candidate dimensions above. If nonzero for general dimensions, this common reservation also cancels between two strategies using the same checkpoint. It is an upper-bound proxy for API-visible arrays, not a guarantee for complete RSS, BLAS-internal workspaces, or Python allocator overhead.

These conditional algebraic conclusions are independent of new candidates' prediction accuracy. Without independent prediction evidence, they cannot establish whether the total objective is better or worse. This diagnosis is not SOTA or a proof of universal efficiency.
