# Reproduce the Solar Energy extension

Read [SOLAR_PROTOCOL.md](SOLAR_PROTOCOL.md) for the fixed data, target,
candidate grid, baseline settings and validation-only selection rule. Install
the repository's `dev,baselines` extras and fetch the pinned baseline source
using the main README. Run commands from this checkout with `PYTHONPATH=src`.
Training requires a CUDA device for the baseline jobs under this protocol.

```bash
python scripts/prepare_solar_energy.py --root data
python -m pytest tests/test_solar_extension.py tests/test_spectrum.py tests/test_sampling.py -q
python scripts/run_solar_study.py plan --root results/phase9/study --data-root data --tslib-root third_party/Time-Series-Library
python scripts/run_solar_study.py run --root results/phase9/study
python scripts/check_solar_recovery.py --root results/phase9/study --output results/phase9/recovery.json
python scripts/evaluate_solar_study.py plan --root results/phase9/study --output results/phase9/evaluation
python scripts/evaluate_solar_study.py run --output results/phase9/evaluation
python scripts/verify_solar_artifacts.py --project . --data-root data --output results/phase9/independent_verification.json
python scripts/plot_solar_study.py --project . --output figures/phase9
python scripts/publish_solar_report.py --project .
```

If direct network retrieval is unavailable, download the pinned `solar_AL.txt.gz`
from the source identified in the protocol, then use
`python scripts/prepare_solar_energy.py --root data --raw-file /path/to/solar_AL.txt.gz`.
The script verifies its SHA-256 before deriving the CSV. Existing data files
are preserved; use a fresh directory when regenerating them. Source CSV rows
have sequential identifiers rather than asserted calendar timestamps.

Each training job saves its configuration, environment, scaler, source identity,
complete optimizer log, selected checkpoint, summary and fresh-load verification.
Own jobs also save sampled origins, coverage and validation predictions. The
study root retains every candidate and promotion decision. Execution failures
leave their files intact; do not erase them to reuse the same path.

The test-plan command validates all 46 completed training jobs and their
selection decisions before freezing 24 evaluation entries. The run command
reloads each selected checkpoint twice. Outputs include prediction arrays,
per-seed metrics, aggregate means/sample SD, and all five baseline comparisons.
Original data, labels and all 137 channels are preserved, including nighttime
zeros. The main metric is standardized forecast error at the single future
time t+4, not the repository's bounded training-target diagnostic.

For a saved own checkpoint, use the generic prediction entry point:

```bash
python scripts/predict_spectrum.py --checkpoint results/phase9/study/training/own/stage3/seed_20261130/checkpoint.pt --data-root data --split test --output results/solar_manual_prediction
```

Use a new destination for every manual prediction. The saved training scaler
and reference weights are loaded; no test labels are used to refit the model.

## Archive verification and selective restoration

After completing the checks and report, seal every training candidate, selected
checkpoint, prediction array, figure, exact source file and canonical raw data:

```bash
python scripts/archive_solar_study.py --project . --archive /path/to/ReMemTree-solar-artifacts.tar.gz --receipt /path/to/phase9_artifact_receipt.json
python scripts/restore_solar_artifacts.py --project . --archive /path/to/ReMemTree-solar-artifacts.tar.gz --identity /path/to/phase9_artifact_receipt.json --receipt reports/phase9_archive_check.json
```

The second command verifies all archive bytes and the matching source checkout
without extracting experiment files. It saves the complete manifest and a
verification receipt. Add `--extract-all` to restore the full archive, or repeat
`--prefix` for a storage-limited restoration. For example, the following restores
the first selected own checkpoint and its complete server test output:

```bash
python scripts/restore_solar_artifacts.py --project . --archive /path/to/ReMemTree-solar-artifacts.tar.gz --identity /path/to/phase9_artifact_receipt.json --receipt reports/phase9_selected_restore.json --prefix results/phase9/study/training/own/stage3/seed_20261130 --prefix results/phase9/evaluation/own/full/20261130
python scripts/check_solar_portability.py --project . --data-root data --output reports/phase9_portability.json
```

Existing different files are preserved and cause restoration to stop. A partial
restore is not a full local rerun of the independent experiment verifier. For
that verifier, restore all files and use the matching data directory. Generated
source and data snapshots live under `solar_snapshot`; baseline source must still
be fetched at its pinned revision. On a different host, pass local paths to the
standalone prediction and verification commands; historical server paths inside
sealed plans and configuration records are retained as provenance.
