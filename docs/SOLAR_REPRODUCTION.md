# Reproduce the Solar Energy extension

Read [SOLAR_PROTOCOL.md](SOLAR_PROTOCOL.md) for the fixed data, target,
candidate grid, baseline settings and validation-only selection rule. Install
the repository's `dev,baselines` extras and fetch the pinned baseline source
using the main README. Run commands from this checkout with `PYTHONPATH=src`.
Training requires a CUDA device for the baseline jobs under this protocol.

```bash
python scripts/prepare_solar_energy.py --root data
python -m pytest tests/test_solar_extension.py tests/test_spectrum.py tests/test_sampling.py -q
python scripts/run_solar_study.py plan --root results/solar/study --data-root data --tslib-root third_party/Time-Series-Library
python scripts/run_solar_study.py run --root results/solar/study
python scripts/evaluate_solar_study.py plan --root results/solar/study --output results/solar/evaluation
python scripts/evaluate_solar_study.py run --output results/solar/evaluation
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
python scripts/predict_spectrum.py --checkpoint results/solar/study/training/own/stage3/seed_20261130/checkpoint.pt --data-root data --split test --output results/solar_manual_prediction
```

Use a new destination for every manual prediction. The saved training scaler
and reference weights are loaded; no test labels are used to refit the model.
