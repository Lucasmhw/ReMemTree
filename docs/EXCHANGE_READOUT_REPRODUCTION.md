# Reproduce the fixed-reference readout studies

Use the pinned environment and phase-ten artifacts from
[the Exchange reproduction guide](EXCHANGE_POOLING_REPRODUCTION.md). The
three exact parent checkpoints, real Exchange CSV and metadata, phase-ten
reference test arrays and comparison tables are prerequisites. Keep the
original 70/10/20 split, horizon four, all eight channels and lookback 64.
Set `PYTHONPATH=src` and `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`.
Use the project interpreter, not a different editable checkout.

The commands below use Linux paths. On Windows PowerShell use the Python
interpreter in the virtual environment and set `$env:PYTHONPATH` to the absolute
project `src` directory. Output directories must be fresh; original evidence
is never overwritten.

```bash
python -m pytest tests/test_readout_refit.py tests/test_robust_readout.py -q
python scripts/refit_exchange_readout.py plan --root results/phase11/study --parent results/phase10/study
python scripts/refit_exchange_readout.py run --root results/phase11/study
python scripts/evaluate_exchange_readout.py plan --root results/phase11/study --output results/phase11/evaluation
python scripts/evaluate_exchange_readout.py run --output results/phase11/evaluation
python scripts/verify_exchange_readouts.py --phase 11 --data-root /path/to/data --output results/phase11/independent_verification.json
python scripts/publish_exchange_readouts.py --phase 11

python scripts/refit_exchange_robust.py plan --root results/phase12/study --parent results/phase10/study
python scripts/refit_exchange_robust.py run --root results/phase12/study
python scripts/evaluate_exchange_robust.py plan --root results/phase12/study --output results/phase12/evaluation
python scripts/evaluate_exchange_robust.py run --output results/phase12/evaluation
python scripts/verify_exchange_readouts.py --phase 12 --data-root /path/to/data --output results/phase12/independent_verification.json
python scripts/publish_exchange_readouts.py --phase 12
```

Phase eleven fits 130 settings to three frozen encoders. Phase twelve retains
the phase-eleven outcome as a control and fits 147 settings to the same three
encoders. Only head weights and biases change. Candidate arrays, metrics,
solver certificates and complete selection records are retained. The plan
action for evaluation independently audits all validation candidates, then
seals checkpoint metadata and all test dependencies before scoring any new
test prediction. Raw selected checkpoints remain unchanged. The sealed
checkpoint contains current validation metrics and explicit parent metadata;
it has no fictitious new optimizer state or optimizer-step count.

To predict from a saved, sealed checkpoint without training:

```bash
python scripts/predict_spectrum.py --checkpoint results/phase12/evaluation/sealed/seed_20261130/checkpoint.pt --data-root /path/to/data --split test --output results/readout_fresh_prediction
```

The verifier can be run after archive restoration on a different operating
system. Supply the local data directory and a fresh output receipt. It remaps
archived server artifact paths to the current project, reloads every selected
test intervention, compares complete prediction arrays, and recomputes all
metrics from the real labels. Archived training plans retain their original
paths and hashes; fresh retraining plans must use checkpoints configured with
the new machine's data paths. No network access or server credentials belong
in a checkpoint or in the repository.

Read [the squared-error protocol](EXCHANGE_READOUT_PROTOCOL.md) and
[the robust protocol](EXCHANGE_ROBUST_READOUT_PROTOCOL.md). The convex fitting
certificate concerns the linear surrogate. Validation uses the actual tanh
predictor, and neither stage guarantees out-of-sample improvement. These are
continued-development studies, not an untouched final confirmation experiment.
