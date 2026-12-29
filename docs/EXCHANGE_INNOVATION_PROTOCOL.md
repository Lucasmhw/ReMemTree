# Delayed-innovation memory: Exchange Rate study

This is a separately identified extension of full-retention ReMemTree-Spectrum.
The exact phase-ten reference, normalization, clipping, encoder and original
input-level EMA features are fixed. A new memory contains errors of that fixed
reference after their true future observations have arrived. This is a causal
online state update, not test-time parameter fitting or future-label access.

At origin t, the forecast issued at t-H is now observable because its target
was z(t). Here H=4 and z is the training-standardized actual observation.
Define u(t)=clip(z(t)-reference(t-H), -4, 4) for t>=H and zero otherwise.
For each positive half-life h, rho=2^(-1/h) and
`m_h(t)=rho*m_h(t-1)+(1-rho)*u(t)` with zero split initialization. The driver
uses the *fixed reference*, so it is independent of the new correction and
does not introduce a feedback loop through the full predictor. For identical
drivers, two initial states differ by exactly rho^K after K updates. This
identity does not itself establish an accuracy or total-resource theorem.

Divide each channel memory by that origin's existing local scale, clip to
[-6,6], project into the existing orthonormal tree directions and divide by
each direction's L1 norm. Concatenate these four features to the 32 frozen
encoded features for each direction. The only learned parameters are the
new 36-feature directional readout weights and bias. The bounded tanh head,
radius 0.1, interval synthesis and physical coordinate restoration are
unchanged. Shared preprocessing and reference predictions must remain exactly
equal to the parent reference. No target value is clipped for scoring.

The fitting design is the same exact zero-head physical Jacobian. Use the
documented strongly convex readout objective with absolute weight 0 or 1,
smoothing fraction 0.5, ridge 0.1/1/10, gain 0.1/0.3/1, uniform or 512-origin
training weights, and feedback half-lives (1,4,16,64) or (4,16,64,256).
These are 72 configurations. Four controls retain zero correction and the
phase-ten, phase-eleven and phase-twelve heads, with all new feedback weights
zero. The 76 configurations use all three frozen parent encoders: 228 fits.

Validation selection uses the phase-twelve dual-metric eligibility and score:
overall minimax ratio + 0.5*max(0,worse-half ratio-1) + 0.1*sample SD of the two
half ratios. Zero correction is always eligible; ties use candidate ID. All
choices are frozen before new test predictions. Controls and unsuccessful
configurations remain in the results. The already-observed historical test
is not an independent confirmation set.

Four interventions use each selected checkpoint: full; reference; no_feedback
(zero only the new delayed-error features); and instant_feedback (use just the
latest matured error instead of its EMA). Original input-level memory remains
in both feedback interventions. The predictor receives the observed series
sequentially; at t it cannot access z(t+1) or later, even though an offline
evaluator holds the complete file. Tests perturb future observations and all
future target arrays to check prefix invariance and exact feedback arrival.

Checkpoints use a new explicit format four and include the frozen parent model,
new readout weights, feedback settings, data/scaler metadata, validation choice
and exact source hashes. A dedicated loader reconstructs the new predictor.
The format-three predictor and all previous archived source bytes are unchanged.
Separate models for each task do not demonstrate zero-shot generalization;
this accuracy extension does not inherit the original sparse-controller theorem.
