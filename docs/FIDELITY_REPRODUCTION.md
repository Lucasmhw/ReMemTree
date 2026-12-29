# Reproduce the CPU multi-fidelity study

This guide covers checkpoint format 3 and phase eight. Historical checkpoints
and phase-five instructions are unchanged. Read FIDELITY_PROTOCOL.md and
FIDELITY_CPU_PROTOCOL.md for the exact sampling and promotion rules. Read
SPECTRUM_PROTOCOL.md for architecture, features, fixed memory updates and losses.

## Environment

From the repository root on Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest tests/test_spectrum.py tests/test_sampling.py -q
```

On Windows PowerShell, activate `.venv\Scripts\Activate.ps1` and use:

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
```

The experiments record exact environments per run. CPU training and validation
selection use float32; final reload inference uses float64 parameters with the
specified float32 feature cache. Small cross-platform rounding differences can
occur, so the archive is the reference for exact original outcomes.

## Data

Use the exact CSVs and source sidecars from the artifact archive under
`snapshot_data`. They include ILI, Weather-clean, ETTh1, Exchange Rate, ECB FX8
and ETTh2. The fixed ECB cutoff is 2026-11-27. To fetch sources for a new run:

```bash
python -m rememtree.data --datasets illness weather_clean etth1 exchange_rate ecb_fx8 etth2 --root data --ecb-end 2026-11-27
```

A newly fetched ECB archive may have changed upstream. Exact historical
reproduction therefore uses the archived CSV bytes and verifies their hashes.
Weather-clean converts the specified -9999 values to missing labels, fills only
inputs causally, and masks unobserved training targets. No label is manufactured
by filling. The target is all channels at t+4, not a four-step trajectory.

## Run a fresh staged search

Use a fresh output directory; completed, failed or partial runs are never silently
overwritten. The plan below uses fresh downloads in `data`. For archived inputs, substitute `snapshot_data` in the plan command.

```bash
python scripts/run_fidelity_cpu.py plan --root results/reproduce_cpu/study --data-root data
python scripts/run_fidelity_cpu.py run --root results/reproduce_cpu/study --workers 4
python scripts/check_spectrum_recovery.py --study-kind fidelity --root results/reproduce_cpu/study --output results/reproduce_cpu/recovery.json
python scripts/evaluate_fidelity_search.py plan --root results/reproduce_cpu/study --output results/reproduce_cpu/evaluation
python scripts/evaluate_fidelity_search.py run --output results/reproduce_cpu/evaluation
```

The last two commands freeze all selected checkpoint hashes and then evaluate
only full-data winners. The evaluator checks all 84 training logs, sampled-origin
indices and every promotion decision. Training never calls test prediction.
Repeat `run` only to continue a study whose previously completed jobs are intact;
an interrupted partial job is preserved and requires an explicit new run instead
of being silently reused. Four workers means four independent single-thread CPU
processes, not four threads inside one model.

The first stage trains seven candidates on approximately 12.5% of training labels
for 128 steps. The best two are refitted on two approximately 25% samples for
256 steps. The winner is refitted on all training labels for 800 steps with three
model seeds. Histories and fixed exponential states always use the complete
causal prefix. Validation remains complete at all stages. Sampling does not
compress the time axis or replace actual histories with adjacent sampled rows.

## Reload a selected model yourself

For example, after restoring the original study:

```bash
python scripts/predict_spectrum.py --checkpoint results/phase8/study/training/illness/stage3/seed_20261130/checkpoint.pt --data-root snapshot_data --split test --output results/manual_ili_test
```

The output contains standardized and raw predictions, actual truth, dates and
masks, plus independently recomputed metrics and a two-instance reload check.
The loader uses the saved training scaler and fitted reference; it does not
retrain on test observations. Feed observations chronologically; do not update
network weights on future labels.

## Artifacts and plots

Each training directory contains config, complete step log, data/environment
manifests, sample indices and coverage, checkpoint, validation predictions,
summary and reload check. Selection files retain every candidate and the exact
promotion score. Earlier GPU attempts in phases six and seven remain separate;
their interruption is an execution amendment, not a completed test experiment.

For the original restored phase-eight layout:

```bash
python scripts/verify_robust_artifacts.py --project . --data-root snapshot_data --output results/local_artifact_verification.json
python scripts/plot_robust_studies.py --project . --output figures/phase8_reproduced
```

Eight new plot families show historical comparisons, screening trajectories,
actual sampled positions, budget and measured job time, learning curves,
reference/memory interventions, per-channel errors and replay sensitivity.
The repository retains the earlier figure suites as well. Historical baselines
were not rerun with an identically matched new search budget. Report every task,
including regressions, and distinguish planned computation reductions from actual
end-to-end wall time. These are development results on previously observed tests.
