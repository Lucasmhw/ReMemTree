# Phase 5: context forecasting development

This is continued development on four previously observed test sets: ILI,
Weather-clean, ETTh1 and Exchange Rate. It is not an independent confirmation,
the paper-standard long-horizon benchmark, or a claim of state-of-the-art results.
ECB and ETTh2 retain their phase-four reports; no dataset or unsuccessful trial
is removed from the historical record.

## Forecast and model

The label at origin t is the complete vector at t+4. Splits remain chronological
70/10/20 with zero history and state resets at each split. All true labels remain
unclipped for reported MSE/MAE. Means and standard deviations use training only.
The global input safety cap is 1000 standardized units, replacing phase-four's
3/6 cap; therefore all five official baselines are retrained on matched inputs.
Weather's -9999 sentinels remain missing targets and use causal input filling.

ReMemTree-Context uses an origin's own past window to set an offset and optional
per-channel scale. The bounded local features drive the original shared encoder
and contractive directional memories. A train-fitted ridge/robust reference and
a learned tree correction are added in local coordinates, then restored to
train-standardized output units using the saved origin statistics. Context modes
are identity, current value, local mean, or local mean/standard deviation.
Local feature clipping is 6; scales are restricted to [0.1,10]. Padding is zero
in local coordinates and excluded from context statistics. Reference radius is 6,
correction radius 2. All memories remain resident in this accuracy experiment.

Local reversible normalization is established prior work, not a novelty claim:
[RevIN, ICLR 2022](https://openreview.net/pdf?id=cGDAkQo1C0p).
Our implementation is specified independently and does not import its code.
Channelwise restoration changes the loss geometry: the legacy controller's
orthogonal additive loss and resource theorem do not transfer unchanged. The
state contraction remains valid for identical feature sequences. Unclipped
targets also mean the old bounded-target loss constants cannot simply be reused.
This study evaluates forecasting accuracy, not a new system theorem.

## Frozen selection and budgets

Reference diagnostics: four modes x three reference types (full MSE, diagonal
MSE, diagonal Huber) x three ridge penalties (0.1,10,1000), using training fits
and validation selection only. Huber uses delta=0.5 and exactly 12 IRLS iterations.
Initial histories are ILI=16, Weather=32, ETTh1=64, Exchange=32. An additional
predeclared ILI diagnostic evaluates 32,64,128; its negative results are retained.
The two best references with distinct (context mode, lookback) enter neural search.
Ties prefer the smaller lookback and then the earlier diagnostic candidate.

Each task trains eight first-seed candidates: two references x feature width
(16,64) x supervised loss (normalized MSE, balanced normalized MSE/smooth MAE).
Both losses operate on restored, unclipped standardized outputs; normalizing
constants are training persistence errors, never test statistics. The balanced
loss has weights 0.5/0.5 and smooth-MAE epsilon=0.01. State width=32, correction
radius=2, Adam lr=0.001, explicit squared-parameter penalty=1e-6, 600 steps,
8 windows per step, 32 burn-in and 32 scored origins. Gradients flow through
burn-in. Zero readout is an eligible step-zero reference-only checkpoint.
No post-hoc choice between reference and full model uses test results.

All checkpoint and candidate choices minimize
max(validation MSE / validation persistence MSE,
validation MAE / validation persistence MAE), with strict improvement and earliest
ties. The first seed is 20261130; the chosen candidate is repeated with seeds
20261201 and 20261202. All three seeds are reported. Own training: 40 runs.

Baselines: the unmodified pinned Time-Series-Library implementations of PatchTST,
TimeMixer, DLinear, iTransformer and TSMixer. Each receives the selected own
history length and same raw input/scaling/split; local transforms are part of
our model, not preprocessing secretly imposed on a baseline. Four learning rates
(0.0001,0.0003,0.001,0.003), MSE training, 600 steps, batch size 256; first-seed
validation selection followed by the same two repeat seeds. Baseline training:
120 runs. Architecture settings remain the phase-four 64/128 widths and two layers.
The study plan records all values and source hashes before neural training.
The diagnostic and search budgets differ and are disclosed; equal step counts
do not establish equal compute or equal model-development effort.

## Evaluation and artifacts

No test predictions occur in the training driver. Freeze all selections and
checkpoint hashes before a separate test stage. Reload saved models for every
test evaluation. Report full, same-checkpoint reference-only, and same-checkpoint
stateless ablations; these are diagnostics, never a test-selected replacement.
Preserve per-seed predictions, all logs, configs, data/source hashes and failures.
Three seeds have limited inferential precision; report mean and sample standard
deviation without treating correlated forecast origins as independent samples.
Concurrent training wall times are not hardware efficiency benchmarks.

## Reproduction

Use the repository environment and pinned baseline sources described in README.
Set PYTHONPATH to this checkout's src, with OMP_NUM_THREADS, MKL_NUM_THREADS and
OPENBLAS_NUM_THREADS set to 1. Run the four `scripts/probe_context_reference.py`
jobs with their dataset/data-root/output arguments, then `scripts/probe_ili_history.py`.
The probe root should contain `probes/<dataset>` and `ili_history/L32,L64,L128`.
Create the frozen plan with `python scripts/run_context_study.py plan --root
results/phase5/study --probe-root results/phase5 --data-root data`, then run
`python scripts/run_context_study.py all --root results/phase5/study`.
Training uses anomaly detection, deterministic Torch operations, finite-gradient
checks and independent save/reload validation. Partial runs are retained and
cause a clear error instead of silently overwriting a checkpoint.
