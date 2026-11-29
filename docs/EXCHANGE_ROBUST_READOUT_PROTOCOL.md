# Fixed-reference robust readout study

This continues development after the squared-error readout study improved test
MSE but slightly worsened test MAE. The prior outcome remains available. The
reference predictor, all preprocessing, encoder, tree and EMA updates stay
exactly fixed at the phase-ten parent weights. Only the existing head and bias
can change. No test metric selects any candidate within this study.

The zero-head physical Jacobian and training-only column RMS normalization are
unchanged. Let Z be this normalized training design, y the training residual
against the fixed reference, w the mean-one temporal weights, beta the normalized
coefficients and tau the weighted mean absolute training residual. Minimize

`mean(w * ((1-a)*r^2/2 + a*tau*(sqrt(r^2+delta^2)-delta))) + lambda*||beta||^2/2`,

where r=Z beta-y, delta=tau*s, a is the absolute-error weight, s is the smoothing
fraction and lambda is positive regularization. This is a strongly convex
linear surrogate. Iteratively reweighted least squares (IRLS) solves positive
definite systems using weights `w*((1-a)+a*tau/sqrt(r^2+delta^2))`. Every objective,
gradient norm and `||gradient||^2/(2*lambda)` objective-gap upper bound is saved.
This certificate concerns the surrogate only. Deployed prediction still uses
the original bounded tanh head and exact tree synthesis.

The 144 settings combine shared/directional heads; uniform/512-origin temporal
half-life; a=0.5/1; s=0.1/0.5; lambda=0.1/1/10; and logit gains 0.1/0.3/1.
Zero correction, the unchanged phase-ten head and the selected phase-eleven
head are three controls. All 147 settings use each of three existing parent
encoders, giving 441 seed/candidate artifacts, not 441 end-to-end trainings.

Eligibility requires both three-seed mean validation metrics below the fixed
reference. The score is overall minimax ratio plus 0.5 times positive excess
of the worse chronological validation-half minimax ratio over one, plus 0.1
times the sample SD of those two ratios. Ties use candidate ID. Zero correction
is always eligible. No improvement is guaranteed; a zero-head winner would not
support the claim that the full model adds predictive value.

After selection, save the chosen head and recheck fresh validation loads. Seal
checkpoint metadata so old optimizer losses are explicitly parent provenance.
Freeze full/reference/instant interventions for all three seeds before test.
Retain every unfavorable candidate and intervention. This historical test has
already informed research direction; it is not an untouched confirmation set.
