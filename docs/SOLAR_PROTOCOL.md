# Solar Energy extension protocol

Use the canonical LSTNet repository's `solar-energy/solar_AL.txt.gz` at commit
`7f402f185cc2435b5e66aed13a3b560ed142e023`, SHA-256
`1ae9329c3e1032acbb8dd080bfc397c44507006812a715d2788f172820489a1c`.
The complete array has 52,560 ordered observations and 137 channels, sampled
every ten minutes according to the [upstream description](https://github.com/laiguokun/multivariate-time-series-data/tree/7f402f185cc2435b5e66aed13a3b560ed142e023).
All channels and all nighttime zeros remain. Do not resample or select a daytime
subset. The derived CSV preserves numeric cell text and adds sequential row IDs;
the raw file contains no calendar strings and no calendar features are invented.

## Common task

Use the full 70/10/20 chronological split, a training-only per-channel scaler,
lookback 64, and the single vector at t+4 (40 minutes ahead on the stated regular
grid). All test origins and all channels are included; initial split padding
and state resets follow the existing implementation. MSE and MAE compare
unclipped training-standardized truth. Input clipping is 1000 before model-local
feature clipping. No nonnegativity postprocessing is introduced for any method.

This task is a newly evaluated domain extension. It is not a standard
long-horizon benchmark. Historical results on other datasets have already been
observed. Report this extension's outcome independently rather than claiming
that the whole development history was a prospectively fixed task suite.

## Own method

Reuse the unchanged ReMemTree-Spectrum implementation and checkpoint format 3.
The base reference uses channelwise persistence-centered ridge with lambda 0.1.
The anchor uses last-observation local coordinates, width 64, dropout 0.1,
learning rate 0.001, weight decay 0.0001, correction radius 2, reference radius 6,
and half-lives [1, 4, 16, 64]. The objective is the existing balanced normalized
MSE/MAE loss, with training-only normalization and gradient norm cap 5.

Nine candidates are fixed before any training: anchor; reversible local
normalization; identity coordinates; channelwise Huber reference; learning rate
0.003; tree-first features; added half-life 256; width 128; learning rate 0.0003.
Only the specified field changes from the anchor. Huber uses the existing
delta 0.5 and 12 fixed IRLS iterations. The ridge coefficient is scaled by the
sampled/full origin count during sample screening, as in the existing trainer.

Stage one uses the same 12.5% block sample for all nine candidates, 128 steps,
batch 64, and model seed 20261130. Promote the best two by full-validation
minimax score. Stage two refits each survivor on two 25% block samples for
256 steps, batch 64, using the same model seed. Select the smallest two-draw
mean score plus 0.25 times sample SD; break ties by candidate ID. This is a
stability heuristic, not a confidence bound. Refit the winner on all training
origins for 800 steps, batch 128, with seeds 20261130, 20261201, 20261202.

Sample seeds are 20261203, 20261204/20261205 and 20261206 respectively. Sampling
selects supervision origins only: complete causal input histories and fixed
memory states remain. Samples are one contiguous block within each of eight
chronological strata. Edge inclusion probabilities differ, so screening is a
cost proxy rather than an unbiased small-data benchmark. Each stage refits the
reference and neural weights from scratch. A step-zero reference is eligible
under the existing own-model trainer.

## Official baselines

Retrain DLinear, PatchTST, iTransformer, TSMixer and TimeMixer from unmodified
Time-Series-Library commit `4e938a1767106324dd753b2a44832bf870a0252e`.
All use lookback 64, the same split, labels, scaler, 800 optimizer steps,
batch 128, and three final model seeds. Each baseline first trains four full-data
learning-rate candidates [0.0001, 0.0003, 0.001, 0.003] with seed 20261130, then
repeats its validation winner with the other two seeds. No test-based choice.
These baseline searches use more full-data optimization than the staged own
search; overall tuning compute and model capacity are not equalized.

Architecture defaults are width 64, feedforward width 128, two layers, four
attention heads, dropout 0.1. TimeMixer uses moving-average decomposition,
average downsampling, three downsampling layers, factor two, and channel
independence. The adapter predicts one vector aligned to the t+4 label; it
does not use future decoder values. Baselines use their existing MSE objective
and Adam optimizer without added L2; this differs from the own objective.

## Selection, execution and testing

Every method selects checkpoints by
`max(validation_MSE / persistence_MSE, validation_MAE / persistence_MAE)`.
The denominators are calculated once on the full validation split. Check every
50 steps during final training and every 32/64 steps in the two screening stages;
the last step is always checked. Baselines also check their first step. Ties
keep the earliest checkpoint. Do not use test metrics for promotion.

Debug settings, deterministic execution, anomaly detection, seeds, source/data
hashes, every step log, selected weights and fresh-load checks are saved.
Synthetic throughput screening selects CPU for Spectrum and CUDA for the
official baselines; this is an execution decision, not a universal efficiency
claim. Run up to two own CPU trainings and one baseline GPU training concurrently.
Store the synthetic benchmark separately from accuracy results.

There are 16 own jobs (9 + 4 + 3) and 30 baseline jobs (5 times 6), for 46 total.
Only after all complete, freeze all selected checkpoints and create a test plan.
Evaluate 18 primary model/seed entries and six own fixed-checkpoint interventions
(reference-only and instant memory). These interventions do not retrain ablations.
Reload each checkpoint twice for test inference, then recompute metric tables
from the stored prediction arrays and real dataset labels. Preserve every
candidate and all outcomes. Test numbers are not available when this protocol
is frozen.
