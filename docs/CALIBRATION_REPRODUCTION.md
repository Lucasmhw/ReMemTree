# Phase-four reproduction

This phase retrains both reference configurations, fits bounded gains along fixed output directions, and reruns five input-matched supervised baselines. The [protocol](CALIBRATION_PROTOCOL.md) specifies the finite search, seeds, losses and selection rules. The [previous phase guide](DATASET_REFINEMENT_REPRODUCTION.md) describes how to produce the source experiment. Test sets were already observed during development; this is not an independent confirmation experiment.

## Prerequisites and exact artifacts

Use Python 3.10 or later and install this checkout with `python -m pip install -e ".[dev,baselines]"`. Use the pinned official source installed by `python scripts/fetch_baselines.py`; do not substitute another Time-Series-Library revision. A CUDA device is required by the formal baseline execution protocol. CPU-only fixture tests remain available. Dataset preparation, download and Weather cleaning commands are in the main README. Weather's 81 training sentinels must retain their missing-label masks.

The original phase-three results must be present in a separate frozen checkout. Exact source and result archive identities are listed in [EXPERIMENT_ARCHIVES.md](EXPERIMENT_ARCHIVES.md). A new checkpoint with merely similar scores is not a replacement for the referenced source artifact. The imported `reports/phase4_diagnosis` directory contains the complete reference-grid evidence; its binary NPZ companions are distributed with experiment artifacts, not Git. Copy those exact companions before launching. Original recorded Windows paths remain unchanged inside evidence; the runner maps only its explicitly declared source-project prefix.

Set `PYTHONPATH` explicitly to this checkout's `src` directory, particularly if other worktrees share one virtual environment. Example on Linux, from this repository:

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
python -m pytest -q
```

On PowerShell use `$env:PYTHONPATH = (Resolve-Path src).Path`. Formal numerical results record the actual Python, PyTorch and device environment; byte-identical predictions across different devices or numerical libraries are not promised.

The observed dependency closures are saved in [requirements-phase4-server.lock](../reports/requirements-phase4-server.lock) for the Linux training server and [requirements-phase4-local.lock](../reports/requirements-phase4-local.lock) for Windows verification. Use the file matching the target platform, and install its matching PyTorch wheel/index first as explained in the README. The pinned upstream model source is verified separately. These files record the environments actually used; creating them does not install or upgrade packages in an active experiment.

## Train without touching test predictions

The bounded launcher uses three CPU own-model processes, then two CUDA baseline processes. It writes launcher logs as well as per-training logs. Replace the example phase-three path with the actual restored source checkout. Keep the new output directory separate from frozen artifacts.

```bash
python scripts/launch_calibration_training.py \
  --phase3-results /root/autodl-tmp/ReMemTree-dataset/results \
  --data-root /root/autodl-tmp/ReMemTree/data \
  --output-root results --stage all
```

The stages can also be run separately with `--stage own` and `--stage baselines`. Own training consists of 36 full-budget optimizer runs and 36 separately saved calibrated children. Baselines consist of 180 optimizer runs and 90 validation-selected checkpoints. The children do not count as additional optimizer trainings. Every first-seed learning-rate candidate is retained. Two further seeds inherit the chosen learning rate; both own arms inherit their own first-seed gain vector unchanged.

To inspect one own-task plan without training:

```bash
python scripts/run_calibration_study.py \
  --phase3-results /root/autodl-tmp/ReMemTree-dataset/results \
  --data-root /root/autodl-tmp/ReMemTree/data \
  --datasets etth1 --output results/calibration_study/etth1 --stage plan
```

The baseline plan requires all six own studies to be complete. Run `scripts/run_calibration_baselines.py --studies results/calibration_study --output results/calibration_baselines --stage plan`. Its `--dataset` and `--model` filters select execution jobs without changing the full 180-training plan. The launcher handles these filters and assembles the final report after every job succeeds.

Rerunning at a completed-job boundary verifies existing artifacts before reusing them. Failed or partially written job directories cause a stop and remain available for diagnosis; there is no automatic optimizer resume or silent overwrite. Changes to frozen code, protocol, datasets, selections or checkpoints also cause a stop. Concurrent timings are not isolated performance benchmarks.

## Freeze, reload, and evaluate

Only after every own-model and baseline training is complete:

```bash
python scripts/run_calibration_evaluation.py --stage freeze
python scripts/run_calibration_evaluation.py --stage evaluate
python scripts/run_calibration_evaluation.py --stage report
```

The first command verifies all 216 optimizer trainings, 36 derived checkpoints, gains, validation selections, source identities and the exact test inventory. The next command loads saved checkpoints for 216 test evaluations and independently reloads each to check predictions. It does not retrain. The last command recomputes scores from saved prediction arrays and verifies them against real source labels, dates and origins. Its immutable `artifact_verification.json` is bound to the final completion record; do not overwrite it with another verification CLI.

Per dataset and seed, the report retains Control/full, Control/calibrated, Control/base, Refined/full, Refined/calibrated, Refined/base and one raw-persistence record. The selected primary method is an alias for one existing calibrated-arm record chosen on first-seed validation. It is not another experiment and is never selected independently per test metric. Five supervised methods supply the remaining 90 evaluations. Deterministic reference/persistence duplicates across seeds must not be treated as independent fitted models.

## Model changes and interpretation

The reference fits observed labels with squared error plus a ridge penalty centered on a scaled current-value persistence matrix. Its strength is selected before the new neural study. The final reference matrix folds in this prior, retaining the same deployment multiplication. The intermediate prior value 0.5 changes regularization, not the linear model class.

The selected history length is shared by the reference and nonlinear encoder. Changing it therefore also changes the encoder's input shape and supplied history; this is not a reference-only intervention. Both arms are retrained from scratch. Their full and calibrated test variants use `full_retain`. This phase contains no new adaptive-controller or uniform-replay cost experiment.

Directional calibration multiplies each frozen node correction by one number between zero and one after its bounded readout. It does not change the encoder, state update, fixed Haar directions, reference matrix or trained weights. Therefore it preserves orthogonality and the original contraction bound. It is a validation-fitted deployment parameter; its storage, arithmetic and fitting costs are recorded. SLSQP is a finite numerical solver, not a theorem or guarantee of exact optimization. Casting to checkpoint precision occurs before the strict two-metric feasibility check.

The first seed fits gains; later seeds apply those same numbers. Any degradation on later validation or test is retained. An all-zero correction means reference-only prediction and cannot support a claim that memory contributes. Even good aggregate baseline comparisons do not isolate architectural novelty: the new report must also compare the same checkpoint with its own reference-only prediction and disclose reused validation search.

## Figures and comparison tables

After verified completion, use a new or empty output directory:

```bash
python scripts/plot_calibration_study.py \
  --results results/calibration_evaluation --output figures/calibration
```

The script verifies all 216 evaluations before producing six distinct figure types (T01–T06), each as PNG and PDF, plus nine CSV tables and an English factual interpretation. They show primary-versus-baseline improvement in both metrics, same-checkpoint memory contribution, gain transfer across seeds, all direction gains and depths, all 120 first-seed baseline learning-rate trials, and full-period cumulative loss differences. Negative differences remain visible. The strongest test baseline used in diagnostic plots is explicitly a post-hoc comparator, not a new model-selection rule. Undefined relative improvement against a zero comparator is reported as unavailable, not infinity. The output manifest binds every input and output file; rerunning requires a different output directory.

## Read-only delivery verification on another machine

The source training runners intentionally rebuild their original absolute-path designs. Use the separate portable auditor after moving an archive; do not edit paths inside checkpoint files or JSON records to make those runners pass.

```bash
python scripts/verify_calibration_delivery.py \
  --results results/calibration_evaluation --project . \
  --plots-manifest figures/calibration/figure_manifest.json \
  --path-map-file /absolute/path/to/phase4-path-map.json \
  > reports/calibration_delivery_verification.json
```

The mapping file is a JSON object whose keys are recorded server prefixes and whose values are absolute paths on the auditing machine. Map the three restored roots `/root/autodl-tmp/ReMemTree-calibration`, `/root/autodl-tmp/ReMemTree-dataset` and `/root/autodl-tmp/ReMemTree`. Exact sidecar-file mappings take precedence over directory mappings. For example, if local Weather metadata has a different derivation timestamp, map the recorded `.../data/weather_clean.source.json` to the exact archived server sidecar in reports/phase4_source_sidecars rather than rewriting either file. Apply the same explicit file mapping to all six phase-four sidecars. The CSV, missing-label masks, scaler and label identities must still match. Use forward slashes for Windows paths in JSON. On the original server, omit the mapping argument.

This auditor checks all 216 training artifact sets by hash, 36 derived parent/child relationships and saved validation algebra, 216 actual-source test prediction records, and the complete six-figure output manifest. It does not rerun training, inference or optimization; recorded parent components are authenticated, not recomputed from parent weights. Its fixed cross-platform array replay tolerance never relaxes the archived selection or nonworsening rules. It prints its report without changing archived evidence; redirect it to a new report file outside the sealed evaluation directory.
