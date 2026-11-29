# Reproduce the phase-five context study

Read the [frozen protocol](CONTEXT_PROTOCOL.md) and [model definition](CONTEXT_MODEL.md)
first. This is continued development on previously inspected tests. The model
selection objective, all seeds and both unsuccessful and successful trials remain
in the saved evidence. The server uses a CUDA GPU for official baselines and CPU
for ReMemTree-Context. The orchestration script requires CUDA for its baseline
stage; the context predictor and its tests can also run on a CPU-only local PC.

## Environment and data

Use the repository installation and dataset instructions in the main README.
The existing phase-four environment lock files describe the reused environments.
No packages were upgraded during this study. Fetch the pinned official models
with `python scripts/fetch_baselines.py`. Prepare `illness`, `weather_clean`,
`etth1`, and `exchange_rate` CSV files and their source manifests. Retain Weather's
missing-value mask; do not replace -9999 with genuine supervised targets.

From this checkout on Linux:

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python -m pytest -q
```

On PowerShell the package-path command is
`$env:PYTHONPATH = (Resolve-Path src).Path`; set each thread variable using
`$env:NAME = '1'`. Explicit PYTHONPATH is essential if a virtual environment is
shared by several worktrees. Do not accidentally import an older editable install.

## Train and select

Run from an empty result root; completed or partial artifacts are not overwritten.
The first stage fits only training references and scores validation forecasts.
It produces no test predictions. The common CSV loader reads the source files
and split metadata, so this statement does not mean test bytes are never loaded.

```bash
for dataset in illness weather_clean etth1 exchange_rate; do
  python scripts/probe_context_reference.py \
    --dataset "$dataset" --data-root data \
    --output "results/phase5/probes/$dataset"
done
python scripts/probe_ili_history.py --data-root data \
  --output results/phase5/ili_history
python scripts/run_context_study.py plan --root results/phase5/study \
  --probe-root results/phase5 --data-root data
python scripts/run_context_study.py all --root results/phase5/study
```

The plan freezes diagnostic evidence, sources, datasets, training settings and
baseline source identity. Four own-task workers run 40 optimizer jobs; then two
baseline workers run 120 jobs. Equal steps do not equalize compute: the context
model uses recurrent burn-in and fitted references, whereas baseline batches use
independently sampled forecast origins. The separate `own` and `baselines` actions
can also be used; the `all` completion receipt is required by the evaluator.
Calling `all` after both stages verifies complete jobs before reusing them.

Logs reside under `study/logs` and in each training directory. `study/configs`
records every submitted configuration. `study/selection` records first-seed
candidate choices and all three selected checkpoints per model/task. Every model
saves a checkpoint and is reconstructed twice to verify validation predictions.
No in-memory final training weight is substituted for the selected checkpoint.
The eligible zero-step reference checkpoint is explicitly identified in summaries.

## Freeze and test

After the training driver completes and implementation checks pass:

```bash
python scripts/check_context_recovery.py --study results/phase5/study \
  --output results/phase5/recovery
python scripts/evaluate_context_study.py plan \
  --study results/phase5/study --output results/phase5/evaluation
python scripts/evaluate_context_study.py evaluate --output results/phase5/evaluation
python scripts/evaluate_context_study.py report --output results/phase5/evaluation
python scripts/plot_context_study.py --evaluation results/phase5/evaluation \
  --study results/phase5/study --output figures/phase5
```

The evaluator validates all 160 training logs and selection decisions, freezes
checkpoint hashes, and performs 96 model evaluations: 4 tasks x 3 seeds x
(full model, reference-only, reset-at-every-origin, and 5 baselines). Each test
evaluation uses two fresh loads and checks identical same-host predictions.
There are also four deterministic persistence scores. All 13 figure families
have PNG and PDF outputs. Figures describe measured behavior, not theorem proofs.
The replay check uses validation only: 12 selected models, nine fixed origins,
and five suffix lengths produce 540 numerical checks of the contracting-state
prediction-difference bound after coordinate restoration. Exact full-prefix
replays have zero difference. This does not test controller cost or regret.

Main scores are mean squared error and mean absolute error in train-standardized
units against unclipped truth, averaging all origins and channels. The three-seed
mean is a mean of metrics, not an ensemble prediction. Sample standard deviations
have only three seeds; no significance claim is inferred from them. Per-channel
and chronological diagnostics include all errors rather than selected good periods.
`per_seed.csv` exposes every individual model evaluation. `boundary_diagnostics.csv`
separately scores the first L-1 origins, which include padding, and later origins
with a complete input window. This diagnostic was specified before phase-five test
evaluation. Primary metrics continue to include every origin; the boundary subset
is never used to replace the primary model or select a favorable result.
`historical_comparison.csv` also retains the frozen phase-four means. For each
baseline metric it shows the stronger of its old and new means, so a weaker
retrained comparator cannot silently create an apparent improvement. That
metricwise envelope is a descriptive cross-phase check, not a single deployable
baseline or a source of model selection. Phase four used different clipping and
training budgets; the current input-matched comparison remains separately visible.

## Reload a downloaded model on a local CPU

Copy the chosen checkpoint and the exact dataset files to the local computer.
There is no need to recreate the server's absolute directory layout for this
standalone predictor. Specify the actual local data root:

```bash
python scripts/predict_context.py --checkpoint /path/to/checkpoint.pt \
  --data-root /path/to/data --split test --output results/local_prediction
```

The checkpoint stores its scaler, context settings, history length, horizon,
weights and training provenance. The predictor validates the CSV hash, columns,
split boundaries and scaling before saving standardized and raw predictions.
Context checkpoints require `checkpoint_load_context`; the legacy loader rejects
them so that the coordinate restoration cannot be accidentally omitted.

`scripts/check_context_test_portability.py` repeats this reload for the first
predeclared seed on all four tasks. Its `--root` contains one dataset-named
directory per task, each with `checkpoint.pt` and the completed server test
array `server_test.npz`. Pass `--data-root` and a fresh JSON `--output` receipt.
It checks target dates and labels and compares predictions using explicit
floating-point tolerances. This is a portability check of the existing test,
not a new independent test set or a new model-selection step.

Formal plans retain the original absolute execution paths. To reproduce a new
study elsewhere, create a fresh plan with your paths. Do not rewrite archived
JSON records to make them appear to have run on a different computer. Cross-device
or cross-library byte identity is not promised; same-host reload checks are exact.

For a copied completed artifact tree, `scripts/verify_context_artifacts.py` reads
an optional `--path-map` JSON dictionary of original directory prefixes to actual
local directory prefixes. It verifies all 160 checkpoints and training logs,
all 96 prediction artifacts, the real CSV labels/dates, training-only scalers,
Weather's 81 missing training cells, and all aggregate means/standard deviations.
Pass `--project`, `--phase-root` (the directory containing study/evaluation/probes),
and a new `--receipt` path. The plotting script accepts the same `--path-map` when
regenerating figures from copied evidence. Archived JSON remains unmodified.

## Verify, publish, and transfer the complete experiment

After testing and visually checking the generated figures, independently verify
the saved evidence before publishing the tables:

```bash
python scripts/verify_context_artifacts.py --project . \
  --phase-root results/phase5 --receipt results/phase5/native_verification.json
python scripts/publish_context_report.py --project . \
  --phase-root results/phase5 --figures figures/phase5 \
  --verification results/phase5/native_verification.json
python scripts/archive_context_study.py --project . \
  --archive /path/to/ReMemTree-forecast-artifacts.tar.gz \
  --receipt /path/to/phase5_artifact_receipt.json
```

The archive contains every selected and unselected checkpoint, full training
logs, prediction arrays, diagnostic records, figures, and copies of the exact
four dataset files. The dataset copies use `snapshot_data/`, avoiding a local
`data` junction or server symlink. The archive identity receipt records the file
count, archive hash, per-file manifest hash, and source identities. Preserve this
receipt alongside the archive. An archive hash checks identity, not accuracy.
Exact bytes of the bound phase-five implementation and its reproduction/model
documents are also retained under `snapshot_source/`. These snapshots supplement
the matching Git checkout and do not include Python packages or the separately
pinned upstream baseline repository.

On a second machine, check out the matching source revision and restore into
that checkout. The restorer refuses to overwrite different existing files:

```bash
python scripts/restore_context_artifacts.py \
  --archive /path/to/ReMemTree-forecast-artifacts.tar.gz \
  --identity /path/to/phase5_artifact_receipt.json --project . \
  --receipt reports/phase5_restore.json
python scripts/verify_context_artifacts.py --project . \
  --phase-root results/phase5 --path-map /path/to/path-map.json \
  --receipt reports/phase5_local_verification.json
```

For these server-produced artifacts, a Windows `path-map.json` can contain:

```json
{
  "/root/autodl-tmp/ReMemTree-forecast": "C:/path/to/ReMemTree-forecast",
  "/root/autodl-tmp/ReMemTree/data": "C:/path/to/ReMemTree-forecast/snapshot_data"
}
```

Use absolute paths for your machine. This mapping relocates reads only; it does
not rewrite historical evidence or alter the training/test protocol. The source
repository contains the code and compact report artifacts; large checkpoint and
data archives are retained separately on the local machine and server.
