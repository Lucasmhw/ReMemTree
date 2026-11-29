# Signed delayed-feedback gate

This study evaluates a standard online exponential-weighting mechanism around
the fixed Spectrum correction. It is an experimental forecasting extension,
not a claim of a new general online-learning theorem or a novel Hedge method.
The exact phase-ten reference predictor and all preprocessing stay fixed.
The three frozen correction providers are the phase-ten parent and the
phase-eleven/twelve readout refinements. Their encoders and weights do not train
on test observations. Only a causal gate state updates when old labels mature.

For each origin k, retain reference r(k) and correction c(k). At origin t>=H,
the observed z(t) reveals the errors of the three counterfactual forecasts
`r(t-H)+s*c(t-H)` with signs s=-1,0,+1. Their normalized loss is
`a*error^2/training_reference_MSE + (1-a)*abs(error)/training_reference_MAE`.
Subtract the zero-sign loss and clip only this *update statistic* to [-5,5].
The original observations and evaluation losses remain untouched. Discounted
scores update as `score(t)=rho*score(t-1)+arrived_excess_loss`, where
rho=2^(-1/half_life), or one for no forgetting. Global scores average channels;
channel scores are separate. Gate probabilities are the softmax of
`log([0.1,0.8,0.1])-eta*score(t)`.

The signed multiplier is the weighted mean of {-1,0,+1}; its magnitude cannot
exceed one. The forecast is r(t)+multiplier(t)*c(t). Hence the gate cannot
increase the magnitude of any component correction. Before the first label
arrival the symmetric sign prior gives exactly the reference forecast. A
negative multiplier is an explicitly declared alternative, not a sign selected
using future errors. Prefix-invariance tests perturb future observations and
future stored corrections. No arrival after t can affect a prediction at t.

There are 144 gate configurations: three providers; half-lives 16/64/256/none;
learning rates 0.1/1/10; loss weights a=0.5/1; global/channel granularity. The
zero-correction fallback is eligible. Three static provider controls are
retained for diagnosis but do not enter the selection among gate architectures.
Each configuration is evaluated on all three frozen trained seeds. This is
444 validation streams, not 444 fresh neural training runs.

An eligible nonzero gate must improve both mean validation metrics globally
and in both chronological validation halves. Minimize the worse-half minimax
ratio, tie-breaking by candidate ID. Zero correction remains eligible at score
one. This conservative validation rule may select no correction. No test metric
selects signs, providers, rates, forgetting or stopping. The test is the same
previously observed historical split, so this is continued development.

Selected format-six checkpoints contain the frozen provider, gate settings,
training-only normalization and validation provenance. Evaluate full gate,
reference and static-parent interventions for all three seeds. Apply the
identical chronological delayed-feedback algorithm on validation and test.
Lower metric means alone do not establish statistical significance or universal
dominance; all controls and unsuccessful candidates remain in the archive.
