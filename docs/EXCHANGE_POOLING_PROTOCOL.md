# Exchange Rate: pooled physical-error reference refinement

This is continued development on the previously observed Exchange Rate test.
The data, all eight variables, 70/10/20 chronological split, single t+4 target,
training-only global scaler, full test origins and MSE/MAE definitions remain
those of the existing study. Every new choice below uses training/validation.

The Spectrum tree, fixed exponential memories, nonlinear encoder and directional
correction stay unchanged. Only the fitted reference is extended. A pooled fit
shares lag coefficients across channels; a diagonal fit estimates them separately.
For local feature row d(t,j), future-minus-current target r(t,j), local scale
s(t,j), temporal weight w(t) and coefficient vector theta, the reference minimizes
`sum(t,j) w(t)*s(t,j)^2*(d(t,j)@theta-r(t,j))^2 + lambda*||theta||^2`.
Both d and r use the existing 1/sqrt(channel-count) coordinates. With unit
temporal weights, the first term is the number of training origins times the
mean squared error in globally standardized physical units. This corrects the
implicit inverse-local-variance weighting of an unweighted local-coordinate fit.
The optional intercept is penalized. The prediction remains centered on
persistence, and the existing radius projection is applied after fitting.

Recency weights are exponential with an optional 512-origin half-life and mean
one. Subsampled training uses the original origin indices, preserving elapsed
time rather than treating two sampled rows as necessarily consecutive. Ridge
strength is expressed per original training origin and multiplied by the actual
sample count, matching the sum-loss objective.

The reference diagnostic fits 256 fixed configurations: lookback 16/32/64/128,
last/revin coordinates, pooled/diagonal coefficients, intercept off/on,
ridge-per-origin 1e-5/1e-3/0.1/10, and no recency weighting/512-origin half-life.
It uses four successive validation blocks beginning at 40%, 60%, 80% and 100%
of the original training rows; the last block is the original validation split.
Every fold fits its scaler and reference on its own preceding prefix. Context
and memory reset at split boundaries. Selection minimizes mean fold minimax
error ratio plus 0.25 sample SD, with candidate-ID ties. The minimax ratio is
the larger of MSE/persistence-MSE and MAE/persistence-MAE for that fold. The
three best distinct lookback/coordinate/coupling/recency settings advance.

Each reference gets four prespecified neural settings: width 32, learning rate
1e-4 and radius 0.1; width 32, rate 3e-4 and radius 0.1; width 64, rate 3e-4 and
radius 0.5; and the second setting with MSE-only training instead of the balanced
MSE/smooth-absolute-error objective. Other Spectrum settings are unchanged.
Twelve candidates receive 128 steps, batch 128 and a 25% temporal-block sample.
The top three by full-validation minimax score receive fresh 800-step full-data
training, batch 256. The winner receives two additional seeds, for three final
seeds 20261130/20261201/20261202. A reference-only step-zero checkpoint is eligible.
This is a heuristic search, not a proof that a pruned candidate cannot be better.

A fresh official DLinear search uses the selected lookback, the same data and
target, 800 steps, batch 256, four learning rates 1e-4/3e-4/1e-3/3e-3 and three
final seeds. Its upstream architecture and MSE objective are unchanged. The
historical DLinear result is retained as a separate comparator. All 23 new
trainings must complete before the test plan is frozen. Each selected checkpoint
is loaded twice for prediction. Reference-only and instant-memory interventions
are evaluated using the same weights; they are not retrained ablations.

Lower mean errors alone do not establish significance. Reference improvements
must not be attributed automatically to the memory mechanism. The extension
does not add adaptive split/merge control or inherit its resource theorem.
