# Restore recent experiment archives

Code, English reports and figures are tracked on `research/robust-forecasting`.
Large checkpoints, prediction arrays, logs and data snapshots are separate
assets in **private draft releases** of the same repository. The
`reports/phase*_github_artifact.json` receipts contain their actual release URLs,
asset names, IDs, byte sizes and verified hashes. Authentication to this private
repository is required. No password or access token belongs in a command file,
checkpoint or report.

Some execution records contain an earlier Git HEAD because exact source files
were uploaded before advancing the server checkout. The frozen per-file SHA256
maps bind the code actually executed; a historical HEAD field alone is not its
complete identity. Restoration checks those source bytes before accepting results.

Use a checkout with the recorded source bytes and the environment setup in
the README. Point `PYTHONPATH` to its `src` directory. On Windows, set
`$env:PYTHONPATH=(Join-Path (Get-Location) 'src')`; on Linux use
`export PYTHONPATH="$PWD/src"`. Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
`OPENBLAS_NUM_THREADS` to `1` for the recorded CPU configuration.

The examples assume archives have been downloaded to `/path/to/archives`.
On Windows replace that directory with its actual path. Each restoration
receipt must be a new filename **inside this repository**. The restorer
authenticates every archive member and bound source file, refuses path escapes
or links, and preserves any existing file whose bytes differ. It does not
silently rewrite historical plans or source code.

## Original Solar study

```bash
python scripts/restore_solar_artifacts.py --project . \
  --archive /path/to/archives/ReMemTree-solar-artifacts.tar.gz \
  --identity reports/phase9_artifact_receipt.json \
  --receipt reports/my_phase9_restore.json --extract-all \
  --manifest-name solar_archive_manifest.json
python scripts/verify_solar_artifacts.py --project . \
  --data-root solar_snapshot/data --output reports/my_phase9_check.json
```

The verified download in the original Windows workspace is named
`ReMemTree-solar-artifacts-fast.tar.gz`; the name differs from the GitHub asset,
but its bytes and SHA256 are identical. Its transfer receipt records that path.
Use the verified file, not any incomplete transfer left from an earlier attempt.

## Exchange fixed-reference readout studies

```bash
python scripts/restore_solar_artifacts.py --project . \
  --archive /path/to/archives/ReMemTree-exchange-readout-artifacts.tar.gz \
  --identity reports/phase11_12_artifact_receipt.json \
  --receipt reports/my_readout_restore.json --extract-all \
  --manifest-name readout_archive_manifest.json
python scripts/verify_exchange_readouts.py --phase 11 \
  --data-root readout_snapshot/data --output reports/my_phase11_check.json
python scripts/verify_exchange_readouts.py --phase 12 \
  --data-root readout_snapshot/data --output reports/my_phase12_check.json
```

The archive retains the squared-error and robust objectives, all validation
candidates, original and sealed checkpoints, and all favorable and unfavorable
test outcomes. Four recorded scripts intentionally retain CRLF bytes through
`.gitattributes`; converting their newlines invalidates their frozen hashes.

## Exchange delayed-feedback studies

```bash
python scripts/restore_solar_artifacts.py --project . \
  --archive /path/to/archives/ReMemTree-exchange-feedback-artifacts.tar.gz \
  --identity reports/phase13_15_artifact_receipt.json \
  --receipt reports/my_feedback_restore.json --extract-all \
  --manifest-name feedback_archive_manifest.json
python scripts/verify_exchange_feedback.py --phase 13 \
  --data-root feedback_snapshot/data --output reports/my_phase13_check.json
python scripts/verify_exchange_feedback.py --phase 15 \
  --data-root feedback_snapshot/data --output reports/my_phase15_check.json
python scripts/predict_feedback.py \
  --checkpoint results/phase15/study/selected/seed_20261130/checkpoint.pt \
  --data-root feedback_snapshot/data --split test --variant full \
  --output results/my_exchange_prediction
```

The independent verifiers recompute every validation candidate and all test
metrics from real labels, freshly reload selected models, and test chronological
prefix invariance. The innovation experiment did not add value under its
selection rule; it is retained alongside the successful signed-feedback gate.
The gate's small three-seed mean gains over its fixed reference do not establish
statistical significance or improvement for every trained seed.

## Solar fine-tuning refinement

Use [SOLAR_REFINEMENT_REPRODUCTION.md](SOLAR_REFINEMENT_REPRODUCTION.md) for the
format-five checkpoint loader, full archive restoration, independent verifier,
new-training commands and figure generation. It retains all twelve added
fine-tuning runs and compares every baseline with the identical nonnegative
physical-output constraint.

The recorded winner is candidate **05**. After restoring that archive, this
complete command reloads its first predeclared seed and predicts the full test:

```bash
python scripts/predict_solar_refinement.py \
  --checkpoint results/phase14/study/training/stage2/candidate_05/checkpoint.pt \
  --data-root solar_refinement_snapshot/data --split test --variant full \
  --output results/my_solar_prediction
```

The original server is `/root/autodl-tmp/ReMemTree-robust`. Local extraction
remaps artifact paths to the selected checkout; `--data-root` specifies the
actual local data. Archived plans keep their historical paths as provenance.
Fresh retraining requires a fresh plan with current machine paths. Restoring
and predicting from an existing checkpoint does not require a server login.
