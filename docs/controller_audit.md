# Structural controller: specification and audit trail

The controller implements the existing model, not a replacement heuristic. Its
source is `src/rememtree/controller.py`. The governing definitions are chapters
5--7 of the Chinese model manual. Node ids and global block ids are zero based
in code; mathematical one-based indices are shifted by one.

## Public interface

```python
ctl = TreeController(
    children=tree.children, K=4, W=32, H=16, D=4,
    epoch_blocks=32, eta=0.1, epsilon=0.1, seed=20261127,
    debug=True,
)
config, metadata = ctl.choose(block_id=0)
# config: {node_id: ("R" or "P", replay_length)}
# Wait until the audit label has arrived AND the block's resource bill is final.
ctl.feedback(0, {node_id: normalized_audit_value for node_id in config})
```

`normalized_audit_value` is `(g_audit + resource_bill/H + G)/(2*G)`,
where `g_audit` is the original issued prediction's node loss increment, `G` is
the fixed valid single-mode bound, and `resource_bill` is the entire block's
actual resource charge. The runner calculates these quantities. Values outside
`[0,1]` are rejected, not silently clipped. The controller itself divides each
observed value by the **issuance-time unconditional mode inclusion probability**.
Importance estimates may exceed one and remain un-clipped.

Call `choose` in successive global block order. Settle the previous decision of
the same lane before its next `choose`. Feedback may arrive earlier, but the
caller must never submit immature labels or a partial resource bill. There are
`q=1+ceil(D/H)` lanes; the supported main protocol requires `H>=D>=1`, hence two
lanes. Lanes own controller statistics only, never predictor state copies.

## Formula-to-code correspondence

| Model requirement | Implementation |
|---|---|
| Replay grid powers of two plus maximum W | `replay_lengths` |
| Modes ordered all resident, then all temporary | `TreeController.modes` |
| Ancestor closure, at most K nodes, one mode each | `SpatialTreeDP.evaluate`, `sample`, `validate` |
| Empty configuration weight one | DP table index zero has log-weight zero |
| DP sums all legal configurations once | Child budget convolution, no configuration enumeration |
| All mode inclusion probabilities | Reverse derivatives of partition function in log space |
| Empty-slot correction | `-eta*(cumulative-count/2)` |
| Average over uniform configuration prior | Static `log_z` subtracts `log_family_size` |
| Dummy slots contribute constant `n*K/2` | Static `log_z` also subtracts `eta*n*K/2` |
| Stop/split prior 1/2 at internal temporal nodes | `logaddexp(log_z, log_left+log_right)-log(2)` |
| Future, unobserved interval weight one | Log-weight zero |
| Mixture across temporal intervals before exploration | `PTWLane.policy`, then `TreeController.choose` |
| Exploration includes default-mode ancestors | Uniform target node-mode, ancestor chain with `P_1` |
| Every mode has probability at least epsilon/(N*M) | Analytic exploration marginals + mixture |
| Correct old probability retained | `_PendingDecision.probabilities` |
| No full epoch-by-mode table | At most `log2(epoch_blocks)+1` cumulative arrays per lane |
| Finished left intervals retained only as scalar weights | `_Interval.log_left_completed` |
| Parent statistics retained when entering right half | `_descend_from_empty` appends only new child intervals |
| Last feedback settled before epoch reset | `PTWLane.observe` computes completed root weight, then resets |
| Only one spatial workspace at a time | First pass marginal mixture; second pass chosen-interval sampling |

No weights are trained by this module. It uses past prediction feedback and
resource prices to select discrete execution plans. The physical memory
executor handles state residency, deletion and replay separately.

## Debug settings and resource accounting

Debug checks validate finite values, normalization bounds, ancestry, budgets,
feedback identity and epoch/position matching. Float64 log-space arithmetic
avoids ordinary underflow of unnormalized configuration weights. It is **not**
an exact-real or interval-arithmetic certificate. Extremely small exploitation
probabilities can round to zero; the explicit exploration mixture keeps every
mode observable. Categorical probabilities are normalized for floating-point
summation before sampling, without clipping the importance estimates.

The module records elapsed time separately from an explicit scalar-work proxy.
The proxy charges 5 units per log-sum-exp term, 6 per forward convolution term,
18 per reverse convolution term, plus the indicated additions, multiplications,
sampling-category work and estimate updates in source. This is a reproducible
accounting convention, **not hardware FLOPs or measured latency**. The runner
must report it as such or calibrate a consistent hardware cost model.

`controller_array_bytes` counts persistent NumPy numeric arrays, while
`archive_array_bytes` counts only retained selected node ids, mode ids and old
probabilities. The runner must add its original issued coefficients, base
projections, timestamps and resource counters. Returned full marginals are
transient diagnostics; retaining them in logs is additional evaluation storage.
The conservative `peak_live_array_bytes_upper` includes a reusable spatial
workspace and transient mixture arrays. Python objects, RNG state, interpreter
and allocator overhead are not included in those numeric-array counts; measured
process RSS/tracemalloc and diagnostic log bytes must be reported separately.
Initialization work is also reported separately and must not be treated as free.

## Independent tests

`tests/test_controller.py` intentionally enumerates small configurations and
builds a complete small time tree as an independent oracle. It checks:

1. The manual's 37-configuration count and 9/37, 4/37 mode marginals.
2. Random weighted partitions and reverse marginals against enumeration.
3. Ancestral sample frequencies against the full distribution.
4. Log-space stability at large positive and negative log weights.
5. Invalid topology rejection and non-monotone node numbering.
6. Every active PTW interval and every temporal marginal against a full-tree
   oracle at all positions, including entering right halves.
7. Correct final epoch weight before reset.
8. Stack memory proportional to depth, not epoch length.
9. Neutral half-cost feedback preserves the uniform configuration distribution,
   detecting a missing empty-slot correction.
10. The nonuniform ancestor-inclusive exploration marginals.
11. Issued mixture probabilities in inverse-probability weighting.
12. Values above one after importance weighting are retained.
13. Delayed lanes, pending archive bounds, local resets and duplicate feedback.
14. Fixed-seed deterministic choices with identical feedback.

These are algorithm correctness tests. They do not prove empirical forecasting
superiority, optimality of tuned hyperparameters, or floating-point validity of
the mathematical system theorem.
