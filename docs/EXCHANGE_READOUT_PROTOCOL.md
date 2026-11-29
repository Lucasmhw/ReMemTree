# Fixed-reference Exchange readout refinement

The reference predictor is the exact saved phase-ten reference, shared across
the three selected seeds. Its weights, preprocessing, local bounds, tree,
encoder and memory updates are fixed. Only the final directional head weights
and biases may change. This is continued development on the previously observed
test, not an independent confirmation. No candidate uses test metrics to choose
its settings.

The existing head maps encoded features h(t,i) to correction coefficient
`radius/sqrt(p) * tanh(h(t,i)@w(i)+b(i))`, where p is the number of channels and
i indexes a fixed tree direction. Multiplying by the original physical local
scale and synthesizing the Haar directions gives the complete prediction.
The exact Jacobian at zero correction is used as a linear fitting design:
`A(t,j;i,d) = radius * local_scale(t,j) * Q(i,j) * augmented_h(t,i,d)`.
Here j is an output channel, d is an encoded feature (including an appended
constant for the bias), and Q contains the fixed orthonormal direction rows.
The sqrt(p) factors in coefficient scaling and physical restoration cancel.

Training-column RMS normalization is fitted from the training design only.
Ridge solves the mean weighted squared residual against the fixed reference
plus lambda times squared normalized coefficient norm. Uniform and 512-origin
half-life weights are candidates. Their mean is one. Normal-equation
stationarity is checked numerically. This is a convex *linear surrogate*, not
a claimed global optimum of the deployed nonlinear model. Candidate evaluation
always uses the original tanh, radius, local coordinates and tree synthesis.

There are 128 refit settings: shared/direction-specific heads, two temporal
weightings, ridge values 1e-5/1e-4/0.001/0.01/0.1/1/10/100 and logit shrinkage
gains 0.03/0.1/0.3/1. The zero-correction reference and unchanged parent model
are retained as two controls. Each setting is applied to all three separately
trained parent encoders; these are not three fresh end-to-end trainings.

An eligible change must improve both mean validation metrics against the fixed
reference. Selection minimizes the overall mean-seed minimax ratio plus 0.1
times the sample SD of minimax ratios in two chronological validation halves.
Every ratio is relative to the fixed reference on the same observations. Ties
use candidate ID. Zero correction is the fallback. This rule cannot guarantee
test improvement. All 390 seed/candidate artifacts and validation metrics are
retained before any new test is run.

Selected weights are saved as compatible format-three checkpoints with explicit
refit and parent provenance. Stale parent optimizer state is removed. Two fresh
loads must reproduce validation predictions before test entries can be frozen.
Full, reference-only and instant-memory interventions will use the same selected
weights. Improving full-versus-reference accuracy alone would still not isolate
the memory contribution; the instant-memory intervention remains necessary.
