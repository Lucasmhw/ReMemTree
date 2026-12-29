# Direction-specific gain diagnostic: validation fit, not test evidence

This follow-up uses the same 18 frozen checkpoints and validation-only predictions as `memory_diagnosis.md`. It changes no checkpoint, reference, model implementation or historical experiment. The objective, two solver initializations, exact acceptance checks, tie rule and iteration budget were written to `memory_directional_plan.json` before execution. Results for all 36 solver calls are retained in `memory_directional_results.json`, including termination status, iteration count, gain vector, objective, feasibility checks and elapsed time.

The fixed budget was two SciPy SLSQP calls per checkpoint, each with at most 300 iterations and ftol=1e-10. Initial gains were all ones and the previously declared global-grid winner. SLSQP received the analytic squared-error gradient and the deterministic sign-residual subgradient for exact absolute error, without smoothing. All 36 calls reported success; actual aggregate usage was 1,911 iterations and approximately 3.67 seconds on this local machine. These timings describe this small offline calibration diagnostic, not model training or online controller latency.

## Exact optimization problem

Let n be the validation sequence length, p its output dimension, and N the number of fixed orthonormal output directions. Here all checkpoints use the complete basis, so N=p. Let u_j be direction j, indexed from 0 through N-1 in the original tree's node order, and h_tj its original frozen readout coefficient at origin t. Let b_t and y_t be the reference forecast and true target in the same standardized, unclipped scoring scale. Let g_j be a fixed scalar gain for direction j. The prediction is

```text
prediction_t(g) = b_t + sum_j u_j g_j h_tj,   0 <= g_j <= 1.
```

The diagnostic works in standardized units: h_tj includes the original model-to-standardized factor sqrt(p). The individual directions themselves are unchanged. This is not a rotation of output coordinates and not a gain applied to the target variables.

Define M(g) as coordinate-mean squared error and A(g) as coordinate-mean absolute error over these validation vectors. Define positive constants M_full=M(1) and A_full=A(1), evaluated using the original full prediction's arithmetic. Introduce an epigraph variable q, a scalar that bounds both relative errors. The mathematical problem is

```text
minimize q
subject to
    0 <= g_j <= 1 for every j,
    0 <= q <= 1,
    M(g) / M_full <= q,
    A(g) / A_full <= q.
```

Both error functions are convex in g because the prediction is affine in g, squared error is convex, and absolute error is convex. Thus this is a convex mathematical problem. The all-ones gain with q=1 is feasible in exact arithmetic. The feasible set is closed and lies in the compact unit box, so continuity gives existence of a minimizing solution.

This mathematical fact does not certify that the finite SLSQP run found that optimum. Exact MAE is nonsmooth, and the recorded stopping criterion is numerical. The implementation therefore makes a weaker, directly checkable claim: every accepted candidate has successful solver termination, finite in-box gains and q, and independently recomputed original-scale MSE and MAE each no greater than their original full values. The metric comparison has **no tolerance allowing error to increase**. Only the epigraph q-constraint residual allows the predeclared 1e-8 numerical tolerance. An unsuccessful or failing candidate is excluded even if it looks favorable. If no solver output passes, the original full prediction is the explicit fallback. Accepted candidates are ordered by their recomputed maximum relative error, then distance to all-ones gains, then fixed initialization index.

The all-ones fallback is also retained when a successful numerical output is not better. None of the 18 final selections needed fallback in this diagnostic. All original global-grid results remain separately recorded. Solver success and empirical feasibility are not a theorem of future accuracy or a certificate of exact global optimality.

## Why direction-specific gains can help when a global gain cannot

Let e_t=y_t-b_t be the reference residual. Let E0=(1/(np)) sum_t ||e_t||². For direction j define a_j=(1/(np)) sum_t h_tj u_j^T e_t and d_j=(1/(np)) sum_t h_tj². Orthonormality removes all cross terms between different directions, giving

```text
M(g) = E0 - 2 sum_j a_j g_j + sum_j d_j g_j^2.
```

Here the superscript T denotes the inner product. A single global g must compromise between useful and harmful directions. Separate g_j can retain a useful direction while shrinking another whose correction energy is poorly aligned with the residual. MAE remains coupled across directions because absolute values are evaluated after reconstruction in the original output coordinates. Its convexity survives, but it does not become a sum of independent per-node MAEs.

The optimization's constraints guarantee nonworsening **on the calibration observations used in this problem**. That guarantee is algebraic and empirical. It is not an unseen-sample guarantee: these observations were already used for phase-three checkpoint selection, and this diagnostic now fits N additional coefficients on them. Under temporal drift, a direction useful on validation can later become harmful. The probe therefore must not be presented as 18 independent successful generalization trials.

## Measured validation outcomes

All numbers below are three-checkpoint means. Improvement is 100 times one minus calibrated error divided by original full error. Both metrics are scored against training-standardized, unclipped targets.

| Task | Direction-calibrated MSE | Direction-calibrated MAE | MSE reduction versus full | MAE reduction versus full |
|---|---:|---:|---:|---:|
| ETTh1 | 0.223703178 | 0.318309057 | 0.270751% | 0.383782% |
| ExchangeRate | 0.012240037 | 0.076852820 | 1.170353% | 0.814702% |
| ILI | 0.134408408 | 0.262734109 | 0.132185% | 0.131293% |
| ECB FX8 | 0.013544665 | 0.072521231 | 0.590893% | 0.605272% |
| Weather clean | 0.205241571 | 0.145976386 | 0.200281% | 1.113384% |
| ETTh2 | 0.097989809 | 0.214196850 | 0.218596% | 0.198740% |

The direction-specific diagnostic improves both aggregate metrics over the global-gain diagnostic on all six tasks. This does not hold for every individual metric of every checkpoint: Weather seed 20261128 has directional MAE 0.147194075 versus global-gain MAE 0.147160110, while directional MSE is lower. The minimax objective is not a rule that dominates every alternative on every metric. That slight tradeoff is retained.

Weather's direction-calibrated mean MAE, 0.145976386, remains worse than its reference-only mean, 0.144959183. Its calibrated MSE is better than the reference-only MSE, 0.206142810. Consequently the probe still does not remove the Weather MSE/MAE conflict. ILI's fitted validation reduction is about 0.13% on each metric, which is a very small diagnostic opportunity. No test score was computed for any gain vector; the larger previously identified test gaps are not claimed to be solved.

## Compatibility with the original system and required implementation accounting

If the model-unit coefficients satisfy |h_tj|<=r_c/sqrt(N), then fixed gains in [0,1] preserve the correction bound:

```text
||sum_j u_j g_j h_tj||² = sum_j g_j² h_tj² <= r_c².
```

The state transition and its contraction factor rho_j remain unchanged. If L_j is the original coefficient readout's Lipschitz constant and d_s is state dimension, the recovered/full-state coefficient discrepancy after w updates is bounded by

```text
g_j L_j * 2 sqrt(d_s) rho_j^w.
```

Old bounds are still conservative; a new implementation may use the scaled bounds after validating them. Fixed gains preserve the orthogonal squared-loss decomposition used by structural control. This is different from multiplying output coordinates by a diagonal matrix, which generally destroys orthogonality of the transformed directions. Gains must remain outside tanh, because g tanh(z) is generally not tanh(g z).

There are N additional fixed gains or N precomputed effective amplitudes. A production implementation must record their provenance, serialize them, charge their numerical payload and initialization work, and charge any extra per-node read/gather or multiplication that is actually executed. Deleting a memory cannot implicitly remove its globally retained gain parameter without accounting for how it is restored. Gains are additional fitted calibration parameters, even though they are frozen during deployment; they should not be called cost-free hyperparameters or omitted from parameter counts. Orthogonality does not make the offline calibration computation free either.

## Recommendation for a separately frozen next experiment

The evidence justifies testing direction-specific bounded calibration as a small optional mechanism, with an uncalibrated full-memory control. It does not justify overwriting the original checkpoint or promoting the current gain vectors directly into a claimed confirmed result.

If the reference ridge strength, prior or input changes, refit that reference and retrain memory before calibrating it. The old gains describe residuals relative to the old reference and cannot be transplanted to a different base. Predeclare how calibration labels and checkpoint-selection labels are allocated. One stronger design is a chronological calibration segment and a later separate selection segment, with the partition, resets, normalizers and solver fixed before training; repeatedly fitting and selecting on the same whole validation set would otherwise compound selection bias. The current probe is explicitly the latter exploratory diagnostic and is labeled accordingly.

A reproducible implementation should retain all solver attempts and failure paths, preserve the all-ones fallback, verify exact nonworsening on the actual calibration predictions rather than the solver's internal approximate values, and use saved/reloaded gain arrays for the later frozen evaluation. Needed tests include full-gain identity, zero/partial gains, known synthetic convex examples, nonsmooth absolute-error cases, failure and nonfinite fallback, mask/time-index correctness, the two-start budget, orthogonal reconstruction and gain-aware complete cost accounting. New evaluation must report both the calibrated model and its same-checkpoint reference/full controls, preserving unfavorable outcomes.
