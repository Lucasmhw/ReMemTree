# Reproduce the Exchange Rate refinement

Use the repository installation instructions, pinned official baseline source
and the original Exchange Rate CSV/sidecar. Run from the project checkout with
`PYTHONPATH=src`. This refinement runs on CPU with debug checks enabled. See
[the fixed protocol](EXCHANGE_POOLING_PROTOCOL.md) for the selection procedure.
The Solar run uses separate files and directories and can continue concurrently.

```bash
python -m pytest tests/test_pooled_reference.py tests/test_spectrum.py -q
python scripts/probe_exchange_pooling.py --data-root data --output results/phase10/probe
python scripts/run_exchange_pooling.py plan --root results/phase10/study --probe results/phase10/probe --data-root data --tslib-root third_party/Time-Series-Library
python scripts/run_exchange_pooling.py run --root results/phase10/study
python scripts/evaluate_exchange_pooling.py plan --root results/phase10/study --output results/phase10/evaluation
python scripts/evaluate_exchange_pooling.py run --output results/phase10/evaluation
python scripts/verify_exchange_pooling.py --project . --data-root data --output results/phase10/independent_verification.json
python scripts/diagnose_exchange_reference.py --project . --data-root data
python scripts/publish_exchange_pooling.py --project .
```

All paths must be fresh. Failed or partial runs are retained. Training saves the
complete optimizer log, configuration, scaler, training-origin IDs, selected
checkpoint and reload check. No test predictions are generated until all 23
jobs finish and the test-plan command authenticates their selection decisions.
The report retains both historical and fresh DLinear comparisons.

The pooled reference minimizes physical-space squared error before the existing
radius projection. The scalar ridge setting is per training origin; subsampling
rescales its sum-loss coefficient. Recency weights use original origin IDs.
The trained object remains a format-3 Spectrum checkpoint, so the existing
`scripts/predict_spectrum.py` entry point also loads these weights. Find the
selected checkpoint paths in `results/phase10/study/selections/own.json`.

## Seal, restore and check the saved model on another host

```bash
python scripts/archive_exchange_pooling.py --project . --archive /path/to/ReMemTree-exchange-pooling-artifacts.tar.gz --receipt /path/to/phase10_artifact_receipt.json
python scripts/restore_solar_artifacts.py --project . --archive /path/to/ReMemTree-exchange-pooling-artifacts.tar.gz --identity /path/to/phase10_artifact_receipt.json --receipt reports/phase10_restoration.json --manifest-name exchange_archive_manifest.json --extract-all
python scripts/verify_exchange_pooling.py --project . --data-root exchange_snapshot/data --output reports/phase10_local_verification.json
python scripts/check_exchange_portability.py --project . --data-root exchange_snapshot/data --output reports/phase10_portability.json
```

The archive contains every reference candidate, training run, checkpoint, test
array and figure, plus exact source and data snapshots. The shared archive
restorer verifies all bytes and the matching source checkout, and preserves
existing different files. Omit `--extract-all` to verify without restoring
experiment files. The distinct manifest name keeps the Solar and Exchange
archive receipts separate.

Portability checking reloads the first prespecified own seed, predicts every
test origin afresh and compares against the sealed server output. It is not a
new training run. Original server paths inside frozen configuration records
remain provenance; pass local paths to the standalone verification/inference
commands. Continued test-driven research history is retained, so these results
must not be relabeled as an independent untouched benchmark confirmation.
