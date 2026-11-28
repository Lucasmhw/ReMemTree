# Phase 2 reproduction: representation refinement and ETTh2 confirmation

Phase 2 uses the separate branch `research/validation-refinement`. Its local directory is `ReMemTree-next`, and its server directory is `/root/autodl-tmp/ReMemTree-next`; the phase 1 `ReMemTree` directory and results are not overwritten. The formal settings are specified in the frozen [REFINEMENT_PROTOCOL.md](REFINEMENT_PROTOCOL.md). This document provides operating instructions and does not modify that protocol.

## 1. Environment and inputs

From this branch's root, install the README dependencies and the pinned Time-Series-Library and Chronos-2 assets. Our models use CPU in this phase; the five supervised baselines and Chronos use CUDA. Debug is enabled and the thread count is 1. If an existing virtual environment's editable installation points to phase 1, explicitly select this branch's src:

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_LAUNCH_BLOCKING=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
```

The corresponding PowerShell import setting is `$env:PYTHONPATH = Join-Path (Get-Location) 'src'`. CPU can verify model logic and trained weights. Strictly repeating this formal confirmation configuration requires CUDA; changing devices does not preserve the original frozen configuration.

The two actual repositories share data/ and third_party/, using symbolic links on Linux and directory junctions on Windows. Independent downloads are also possible when reproducing the work. Do not delete the original data targeted by a link. Downloads follow the fixed sources in src/rememtree/data.py. Weather uses weather_clean while retaining the original CSV and source metadata. The confirmation task uses all 7 ETTh2 variables, a chronological 70/10/20 split, 64 historical steps, and horizon 4, predicting a single future observation vector.

## 2. Representation study and shared mechanism selection

Once phase 1 is archived, its diagnostic can be rerun independently using only training/validation rows:

```bash
python scripts/probe_phase1_representations.py --phase1-root ../ReMemTree --output reports/phase1_representation_diagnosis.json
```

The mechanism study has four candidates for each of five tasks, 300 steps per candidate, and one fixed first seed. It reads phase 1 selection records only to determine the reference configuration, then trains from scratch rather than continuing phase 1 weights. These Bash commands reproduce the formal archive's directory layout:

```bash
for dataset in etth1 exchange_rate illness ecb_fx8 weather_clean; do
  python scripts/run_representation_study.py --phase1-results ../ReMemTree/results --datasets "$dataset" --output "results/representation_study/$dataset" --stage all
done
python scripts/select_representation.py --studies results/representation_study
```

Run these commands in new results directories. Sealed study directories reject overwrites with different sources, configurations, or evidence. Ties follow the predeclared candidate indices. The global criterion is the equally weighted mean across the five tasks of each candidate's validation MSE divided by that task's original-mechanism MSE; it is not a test ranking.

configs/confirmation_refined.yaml is bound to the actual selection in this run. In a complete reproduction from scratch, different paths, source code, or training platforms can change the global evidence's SHA256. In a **new reproduction checkout**, first preserve the historical configuration under another name, then generate a configuration bound to your own evidence. Do not modify the original experiment results:

```bash
mv configs/confirmation_refined.yaml configs/confirmation_refined_historical.yaml
python scripts/materialize_confirmation_config.py --studies results/representation_study --output configs/confirmation_refined.yaml
```

The generator strictly verifies all 20 training runs and selection records, and refuses to overwrite a different existing configuration. If the shared selection remains the original mechanism, it refuses to manufacture a duplicate Refined method. That means the reproduction did not reproduce this run's mechanism selection and should report that outcome rather than force a favorable result.

## 3. 42 supervised training runs

The following three commands perform training, validation, and validation reload checks only; they do not evaluate the test set. Each model has four learning-rate candidates (0.0001, 0.0003, 0.001, 0.003), followed by two additional seeds after validation selection: 7×6=42 runs, each completing 1000 steps, yielding 21 selected checkpoints.

```bash
python scripts/run_suite.py --config configs/confirmation_control.yaml --output results/confirmation/control --stage train
python scripts/run_suite.py --config configs/confirmation_refined.yaml --output results/confirmation/refined --stage train
python scripts/run_suite.py --config configs/confirmation_baselines.yaml --output results/confirmation/baselines --stage train
```

Suites with separate outputs may train in parallel, but all training must finish before formal testing. Retain command stdout and stderr. This run's logs are logs/confirmation_control_training.log, logs/confirmation_refined_training.log, and logs/confirmation_baselines_training.log; per-step supervised and validation metrics are in each training directory's train_log.csv. Each suite's selection registry is checkpoint_registry.json.

Both model categories supervise 256 target vectors per step. This does not equalize parameter counts, context accesses, or computation. Their training losses are explicitly recorded in their configurations, while all use unclipped standardized validation MSE for checkpoint selection. Testing uses the saved selected weights and independently reloads them to check prediction consistency.

## 4. Freeze first, then test and verify together

Run this only after all training above succeeds:

```bash
python scripts/run_confirmation_evaluation.py --stage all --include-foundation --dependency-root third_party/foundation-deps-linux
```

Alternatively, run --stage freeze, --stage evaluate, and --stage report separately, retaining the same foundation arguments each time. The initial call creates results/confirmation/pretest_freeze.json and pretest_source_snapshot.json, binding source code, the protocol, 42 training runs, validation selections, selected weights, the ETTh2 CSV, official baseline source, and Chronos assets. Existing test artifacts cannot be retrospectively accepted without a prior freeze. Changes to source code, configurations, or weights after freezing cause refusal to continue; failed artifacts are preserved for investigation.

The fixed scope is 51 supervised-model or fixed-rule evaluations plus 1 supplementary externally pretrained Chronos evaluation with raw 512-step context, for 52 records. Our models' primary accuracy comparison is fixed as full_retain, while all six execution strategies remain reported. The best test strategy is not retrospectively presented as the primary model. Chronos has different pretraining and context budgets and is interpreted separately.

The completion marker is results/confirmation/confirmation_complete.json. It requires complete prediction/label identity verification, together with 18 same-checkpoint cost pairs and 6 complete three-seed groups. The main summary is in reports/confirmation/; cost comparisons are in reports/confirmation_execution_costs/. Fixed persistence is not independently retrained, and its source seeds do not constitute random training replicates.

## 5. Six additional figure types, tests, and archiving

```bash
python scripts/plot_refinement.py --results results/confirmation --studies results/representation_study --output figures/refinement
python -m pytest -q
python scripts/package_results.py --output /root/autodl-tmp/ReMemTree-refinement-artifacts.tar.gz
```

Figure output must use a new empty directory without overwriting existing figures. R01/R02 show validation results for all four mechanisms on all five tasks; R03 shows test MSE/MAE and three-seed standard deviations in a fixed method order; R04 shows prediction error and complete costs for same-checkpoint execution strategies; R05 shows every learning-rate validation curve for all seven supervised methods; R06 shows test MAE for all seven variables. Each has PNG/PDF versions, with source and figure hashes in the manifest. Three-seed standard deviation is not a time-independent confidence interval; single-seed Chronos and fixed persistence do not receive fabricated seed variance.

The 50 phase 1 figure types remain in the phase 1 directory. The six phase 2 figures are additions, not redrawings of old figures presented as new results. Resource plots use the declared numerical-payload and operation proxies, not purported hardware FLOPs or whole-process memory measurements.

The archive contains results/, logs/, reports/, and figures/ with per-file SHA256 hashes. Source code, original data, and external pretrained assets have their own fixed identities. Complete weights and logs remain local and on the server rather than in Git. When relocating artifacts, preserve original JSON paths and verify them using the prefix mappings in [ARTIFACT_MIGRATION.md](ARTIFACT_MIGRATION.md); do not rewrite evidence to fabricate paths from the original environment.
