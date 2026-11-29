# The context forecasting extension

The purpose of this extension is to learn a forecast correction after accounting
for the recent level and scale of each signal. It uses the existing ReMemTree
encoder, state transition and output tree. The original controller experiments
are separate. This extension does not train a new controller or update network
weights after deployment begins.

## Causal coordinates

Let t be the current observation index, p the number of channels, L the history
length and H the direct prediction distance (H=4 in this study). Let x_t be the
observed p-vector, mu the training-only channel means and sigma the training-only
positive standard deviations. Division and multiplication between vectors below
are elementwise. The globally standardized input is z_t=(x_t-mu)/sigma. Actual
inputs have a safety cap of 1000 in absolute standardized units. The supervised
future truth z_(t+H) is never clipped when computing the context loss or metrics.

Each origin has an offset c_t and positive scale vector s_t, obtained only from
the available part of its own L-step history. Identity mode uses c_t=0,s_t=1;
last mode uses c_t=z_t,s_t=1; mean mode uses the window mean and unit scale;
revin mode uses the window mean and population standard deviation, with each
scale restricted to [0.1,10]. The name revin identifies a local reversible
normalization option, an established idea rather than a new contribution.
Window statistics exclude padded observations at the beginning of each split.

For lag l from 0 to L-1, the local input is

    u_(t,l) = clip((z_(t-l)-c_t)/s_t, -6, 6) / sqrt(p*L).

Missing pre-split lags are zero in local coordinates. Stack these vectors in
current-to-oldest order to obtain u_t of dimension pL. The code computes c_t and
s_t for every origin without reading future observations. In particular, an old
forecast must be inverted with its own origin statistics, not statistics at the
future target time.

## Reference and contracting correction

Let B be a fitted p-by-(pL+1) reference matrix, including an intercept. Its
unprojected local output is B[u_t;1]. The function Pi_R(v)=v/max(1,||v||_2/R)
projects a vector v onto the radius-R Euclidean ball. The reference output is
b_t=Pi_6(B[u_t;1]). References fit a persistence-centered ridge deviation using
training labels only. A full reference uses all channels; a diagonal reference
uses each target channel's own history. The diagonal Huber option uses exactly
12 iteratively reweighted least-squares updates with threshold 0.5. It is a
specified finite numerical procedure, not a claim of an exact robust optimum.

Let W_f and b_f be learned encoder weights and bias, and f_t=tanh(W_f u_t+b_f)
the shared feature vector. Each fixed tree direction has an index i, a fixed
two-coordinate node code xi_i, a depth d_i, and a state h_(t,i) with 32 coordinates.
The state equation is the existing implementation:

    A = kappa U U^T / (1 + ||U||_F^2)
    alpha_d = alpha_min + (alpha_max-alpha_min) sigmoid(gamma_d)
    h_(t,i) = (1-alpha_(d_i)) h_(t-1,i)
              + alpha_(d_i) tanh(A h_(t-1,i) + W_e f_t + V_e xi_i + b_e).

Here U, gamma, W_e, V_e and b_e are learned; kappa=0.5, alpha_min=0.05 and
alpha_max=0.5 are fixed. The symbol ||.||_F is the square root of the sum of
squared matrix entries. All histories and states reset at chronological split
boundaries. During training, randomly sampled windows also reset, and the first
32 updates are burn-in: they contribute to later states and their gradients,
but their forecast errors are not scored.

The complete tree basis has N=p fixed orthonormal directions q_i, including the
mean direction. Each direction reads a bounded scalar

    a_(t,i) = (2/sqrt(N)) tanh(v_i^T h_(t,i) + w_i^T f_t + a_xi^T xi_i + beta_i).

The learned v_i is constrained by v_i=bar_v_i/sqrt(1+||bar_v_i||_2^2); w_i,
a_xi and beta_i are learned. Thus each coefficient has magnitude at most
2/sqrt(N), and their reconstructed correction has Euclidean norm at most 2.
The full local prediction and restored standardized prediction are

    local_hat_z_t = b_t + sum_i q_i a_(t,i)
    hat_z_(t+H) = c_t + s_t * sqrt(p) * local_hat_z_t.

The forecast in raw dataset units is mu + sigma * hat_z_(t+H). The notation
local_hat_z_t describes a forecast issued at t, whose target is t+H; it is not
an estimate of the already observed current signal. The factor sqrt(p) reverses
the coordinate scaling in the reference target. Reference targets are
(z_(t+H)-c_t)/(s_t sqrt(p)); all neural supervision is computed after restoration.

## Loss, fitting and ablations

For each observed target coordinate let e be restored prediction minus true
standardized target. Let M and A0 be the training persistence MSE and MAE,
respectively, floored at 1e-12. The MSE loss is mean(e^2)/M. The balanced loss is

    0.5 mean(e^2)/M + 0.5 mean(sqrt(e^2+0.01^2)-0.01)/A0.

Means include only genuinely observed target coordinates. Missing Weather values
never become ground-truth labels after input filling. The optimizer objective
adds 1e-6 times the sum of squares of all free neural parameters. B is a fitted
buffer and receives no neural gradient. The local normalization rules, tree,
caps, radii, split and horizon are fixed; context mode, reference type/penalty,
history length, feature width and loss choice are selected offline on validation.
The parameters of the shared encoder, state update and readout are trained.

For precision, the full-reference implementation can form a placeholder
target-minus-anchor difference before applying its mask. The mask excludes that
placeholder before regression products or reductions; it does not mean every
preceding subtraction avoids missing positions. Neural losses index observed
coordinates before squaring or applying the smooth absolute-value function.

The readout starts at zero, so step zero exactly exposes the fitted reference
up to its saved float32 matrix precision. This checkpoint is eligible for
validation selection. A selected step-zero model has no useful learned residual;
it must not be reported as evidence that memory improved forecasting. The
reference-only ablation removes the correction from the same saved checkpoint.
The stateless ablation resets states at every origin, then applies one current
feature update; it still has the L-step input window and is not history-free.

Because step zero is eligible, the selected validation minimax objective cannot
exceed that of its own evaluated saved reference checkpoint: it is the minimum
over a set containing step zero. This statement concerns that one scalar
validation objective. It guarantees neither improvement in each individual
validation metric nor any improvement on a test set. The guarantee refers to
the saved float32 reference, not to a separately rounded diagnostic fit.

## What remains true mathematically

Consider two states driven by identical features and parameters, differing only
in their initial state. Let delta_(t,i) be their Euclidean distance. Because
tanh is 1-Lipschitz and ||A||_2 < kappa, the triangle inequality gives

    delta_(t,i) <= [1-alpha_(d_i)(1-kappa)] delta_(t-1,i).

Let rho_i=1-alpha_(d_i)(1-kappa). Iterating yields delta_(t,i)<=rho_i^K
delta_(t-K,i) after K equal-feature updates. This is the same state contraction
as before; changing input coordinates does not invalidate it when both copies
receive the identical transformed feature sequence.

Let S_t be the diagonal matrix with diagonal s_t, and let epsilon_i be a
difference in readout coefficients between two executions at origin t. Let Q
have columns q_i. The restored prediction difference is sqrt(p) S_t Q epsilon.
Since Q has orthonormal columns and each scale is at most 10,

    ||sqrt(p) S_t Q epsilon||_2 <= 10 sqrt(p) ||epsilon||_2.

Combining this with the readout's state Lipschitz bound gives a conservative
state-recovery sensitivity bound. It does not establish a prediction improvement
over any baseline. Also, the exact squared norm uses Q^T S_t^2 Q, which generally
has off-diagonal terms. Therefore directional losses no longer add independently
in restored units. The legacy sparse-controller resource theorem cannot simply
be cited unchanged. The context transform has a real computational/storage cost
and these experiments use full retention; no new controller cost advantage is
claimed. Strict translation equivariance also assumes the global safety cap is
inactive. This bounded implementation is not globally scale-equivariant because
of its fixed scale floor/ceiling.

## The finite replay check

The diagnostic reuses identical cached feature vectors and fixed saved weights.
It does not recompute a shortened input window: changing that window would change
the features and invalidate the equal-input contraction argument. Let d_s=32 be
the state width, K the number of cached updates replayed from a zero state, and
C_i=(2/sqrt(N))||v_i||_2 the readout's state Lipschitz constant for node i. Both
the full state and the replay state remain in [-1,1] in every coordinate, because
each update is a convex combination of the old state and a tanh output. Their
initial distance is therefore at most 2 sqrt(d_s). Contraction and the scalar
readout's Lipschitz inequality give

    |epsilon_i| <= 2 sqrt(d_s) C_i rho_i^K.

The current direct-feature term in the readout is identical in both executions.
Combining the coordinatewise bounds with the orthonormal reconstruction and the
current diagonal scaling gives the checked bound

    ||hat_z_full - hat_z_replay||_2
      <= sqrt(p) max_j(s_(t,j))
         sqrt(sum_i [2 sqrt(d_s) C_i rho_i^K]^2).

Here j indexes the original channels, and both forecasts refer to the same
target and origin. The factor 2 is conservative for a zero replay state but also
covers any two admissible initial states. If the suffix covers the entire prefix
since the split reset, both executions start at the same zero state and receive
the same updates, so their difference is exactly zero in real arithmetic.

`scripts/check_context_recovery.py` checks nine fixed validation origins and five
predeclared suffix lengths for each of the twelve selected models. It verifies
the saved state-matrix spectral norm and update-rate bounds before comparing
forecast differences. Float64 evaluation and explicit tolerances test 540 finite
examples; they are not interval-arithmetic certificates. The diagnostic measures
prediction sensitivity only. It does not account for the cost of retaining the
feature buffer or show that any particular suffix minimizes prediction error.
