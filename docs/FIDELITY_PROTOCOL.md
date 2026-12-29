# Lower-cost candidate screening with complete causal histories

This study follows the user's request to reduce early screening cost. It does
not assume that a small time-series sample automatically represents future
regimes, and it cannot guarantee the global optimum.

The complete training timeline is retained for input normalization, historical
windows and exponential memory states. Only supervised origin indices are
sampled: never shuffle or splice raw observations and then recompute a false
timeline. Divide the training origins into eight consecutive temporal strata.
Within each stratum, select one continuous block of ceil(fraction*stratum_size)
origins using a uniform valid start. All candidates share the same indices at a
given fidelity and draw. The sampling RNG is separate from the network RNG.
The block design preserves local clustering, but origins near stratum edges have
different inclusion probabilities. This is a computational proxy, not an
unbiased estimator or a few-shot labeling benchmark. Coverage files compare
sampled and full training quantiles and tail fractions; validation is always full.

All six datasets stay in the study. Four context/reference specifications are
frozen from phase-five validation selections. ECB uses last coordinates, L=128,
full ridge 100; ETTh2 uses last coordinates, L=64, full ridge 0.1. Their choices
are fixed in the plan before this study's outputs. Data, splits, horizon four,
true-label masking, fixed validation persistence normalizers and scoring remain
unchanged. No test predictions participate in promotion decisions.

Seven candidate modifications are compared: a channel-view width-64 anchor;
width 32; width 128; learning rate 0.0003; learning rate 0.003; tree feature view;
and an additional 256-row half-life. Unchanged settings are learning rate 0.001,
half-lives 1/4/16/64, balanced loss, dropout 0.1, AdamW decay 0.0001 and gradient
norm cap 5. This is an incremental controlled search around ReMemTree-Spectrum,
not seven claimed novel architectures.

1. Run all seven candidates on approximately 12.5% of training origins, 128
   optimizer steps, batches of 128. Sampling seed 20261203; model seed 20261130.
   Promote the two smallest validation minimax scores, breaking ties by index.
2. Refit those two candidates on approximately 25% of origins for 256 steps,
   separately with sampling seeds 20261204 and 20261205. Model seed remains fixed
   to isolate sampling variation. Choose the smallest mean validation score plus
   0.25 times its sample standard deviation, breaking ties by index. This penalty
   is a declared stability heuristic, not a confidence bound.
3. Refit the winner from scratch on 100% of training origins for 800 steps,
   batch 256, with model seeds 20261130/20261201/20261202. Only these complete-data
   checkpoints are eligible for the final test comparison.

Every stage starts with fresh weights and a newly fitted training-only reference;
there is no silent weight continuation. Ridge strengths are multiplied by the
actual sampled/full origin ratio because the reference minimizes a sum, not a
mean. With missing labels this only approximately matches channelwise effective
regularization; the actual strength and masks are recorded. Full-training means,
standard deviations and persistence loss normalizers are still used. Sampling
reduces fit/optimization effort, not access to the historical input series.

Step zero is eligible; validation checkpoints are 0,1,every 32 at stage one;
0,1,every 64 at stage two; and 0,1,every 50 at stage three. All use the earliest
minimum of max(MSE/persistence_MSE,MAE/persistence_MAE). Failed and pruned trials
are retained. Early rankings can miss slow-learning candidates; two medium-sample
draws reduce one source of uncertainty but do not remove this limitation.

The fixed search has 84 jobs and 25,920 optimizer steps. Running all seven
candidates at full budget and then two winner replicates on each dataset would
use 43,200 steps. Thus the planned step count is 40% smaller. Counting scored
origin presentations gives 5,160,960 versus 11,059,200, a 53.33% reduction.
These are budget calculations, not measured runtime speedups. Input preparation,
reference fitting, validation, repeated process startup and concurrent-job
contention all count toward actual wall time. The already-running phase-six
control study is additional work, not part of an alleged saving.

All study plans, pool indices and hashes, coverage diagnostics, logs, source
hashes, checkpoint weights, actual reference penalties, promotion decisions and
fresh-reload checks are preserved. Historical tests have already been observed,
so final scores remain development evidence rather than independent confirmation.
