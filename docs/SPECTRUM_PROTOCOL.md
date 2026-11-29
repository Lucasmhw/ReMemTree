# Phase six: factorized features and exact multiscale history

This is continued development on six already-observed historical test splits.
It is not independent confirmation and it does not establish SOTA. All trials,
including regressions, are retained. No test value chooses a checkpoint.

The data versions, channel order, training-only scaler, 70/10/20 chronological
splits, independent split resets, missing-label masks and direct t+4 target stay
the same. Weather's filled inputs never become observed supervision.

The frozen plan tries two history lengths per dataset; identity, last and revin
coordinates; full MSE ridge or diagonal Huber ridge; and penalties 0.1, 10, 1000.
This is 36 reference fits per dataset, 216 total. Two distinct coordinate/history
specifications are selected by validation max(MSE/persistence_MSE,
MAE/persistence_MAE), with candidate order resolving ties. Each specification has
channel and tree feature views and MSE and balanced training losses: eight neural
trials per dataset. Width 64, dropout 0.1, AdamW learning rate 0.001, weight decay
0.0001, gradient norm cap 5, 800 steps, 256 independently sampled origins per step.
Validation occurs at steps 0, 1, every 50, and 800; step zero is eligible. First
seed 20261130 chooses the configuration; seeds 20261201 and 20261202 repeat it.
There are 60 neural training runs. The historical baseline budgets were different
and may have shorter histories; comparisons must explicitly state this. They are
not freshly budget-matched comparisons.

The new model is **ReMemTree-Spectrum**, checkpoint format 3. The historical model
and format 2 remain unchanged. It replaces nonlinear learned recurrent states
with fixed linear exponential memories and a factorized nonlinear readout. It is
an accuracy-oriented architectural experiment, not a claim of a new memory idea.

Let p be channels, L history length, t the forecast origin, c_t and s_t the causal
context offset and positive scale, and u_t,l the clipped local history before
the old 1/sqrt(pL) normalization. Define u_(t,0) as the lag-zero vector and
v_t=clip(c_t+s_t*u_(t,0), -1000, 1000). Thus v_t is the current observed
sample reconstructed after input clipping, never a future target. For each fixed
half-life h in {1,4,16,64}, let rho_h=2^(-1/h) and

    m_t,h = rho_h*m_(t-1),h + (1-rho_h)*v_t,   m_-1,h = 0.

Half-lives count observation rows, not a common physical time unit across tasks.
Map memories into the current origin coordinates as

    b_t,h = clip((m_t,h-c_t)/s_t, -6, 6) - u_t,0.

Each channel's encoder input concatenates its L local lags with its four b values.
This retains slow departures from the current level. Averaging u_t,0 directly
would be invalid for last coordinates because it is identically zero; the
canonical recurrence above avoids that degeneracy. Initialization at zero is
part of the model; no hidden warm-up from the preceding split is supplied.

In the channel view a shared two-layer GELU network maps each channel input to
64 features (dropout after the first GELU). Haar projection of the features,
divided by each direction's L1 norm, produces a distinct feature vector per node.
In the tree view this same normalized projection is applied to lags and memory
features before the shared network instead. Learned node-specific linear heads
and biases output bounded coefficients (2/sqrt(p))*tanh(head_i*feature_i+bias_i).
Complete orthonormal synthesis adds this correction to the same fitted reference.
Finally c_t+s_t*sqrt(p)*local_forecast restores the standardized prediction.

Canonical exponential memories may be stored in channel coordinates or projected
onto the complete tree: because every channel uses the same fixed rho_h, the
linear update commutes with projection. Local rescaling is performed at readout
and can mix canonical tree coordinates. This implementation uses channel
coordinates to compute the cache. It does not claim independent physical-space
losses or a sparse-controller cost advantage. Production projection/synthesis
uses prefix/range sums and O(p) structural arrays, not a dense p-by-p matrix.

Learned parameters are the shared encoder, node heads and biases. The reference
is fitted only on training labels and then fixed. Half-lives, basis, coordinate
bounds and the selected configuration remain fixed at prediction time. Supervised
losses are exactly the phase-five physical-space MSE or normalized balanced
MSE/smooth-absolute loss; AdamW adds decoupled weight decay, not an added loss term.

Because recurrence parameters do not depend on learned weights, full chronological
states can be prepared once, and arbitrary minibatches reproduce the deployment
state at every origin. Training therefore does not substitute a short reset
history for a long memory. Preparation is O(T*p*(L+K)), with K=4 memories; the
training feature cache uses 4*T*p*(L+K) bytes in float32. Online persistent memory
uses p*K scalars, plus the required history buffer and model parameters. The
reference and feature computations, cache bytes and wall time are recorded.
No speed claim is inferred from asymptotic notation alone.

For two memories receiving identical drivers, subtraction gives
delta_t,h=rho_h*delta_(t-1),h exactly; induction gives delta_t,h=rho_h^k*delta_(t-k),h.
This proves the memory recovery identity. Bounded drivers and convex updates keep
states within [-1000,1000]. Context division followed by clipping is Lipschitz
with constant at most 1/0.1=10; subsequent learned encoder/head norms also enter
any forecast sensitivity bound. No contraction of forecast error or superiority
over a baseline follows from state contraction. Tests check closed-form memory,
prefix causality, minibatch/full-prefix agreement, synthesis gradients, bounded
corrections, and two fresh checkpoint reloads.

Before test prediction, the evaluator freezes the selected checkpoint hashes,
data/source hashes, ablations and metric rules. CPU float64 prediction is reloaded
twice. Training selection uses GPU float32 validation; the CPU reload tolerance
is stated and checked, and both validation metric versions are preserved.
