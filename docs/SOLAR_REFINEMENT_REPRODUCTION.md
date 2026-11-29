# Reproduce the Solar physical-output refinement

The original [Solar study](SOLAR_REPRODUCTION.md) supplies the three independently
trained parent checkpoints, frozen TSMixer validation checkpoints and all original
baseline test arrays. The [new protocol](SOLAR_REFINEMENT_PROTOCOL.md) freezes
12 additional fine-tuning runs before testing. This is continued development on
an observed test; the extra own-model tuning budget is not baseline compute parity.

Use Python 3.12 and the environment setup in the repository README. Run commands
from this repository root. `PYTHONPATH` must point to this checkout's `src`,
especially if another editable copy is installed. Set the three thread variables
to one for the recorded CPU configuration. In PowerShell use `$env:NAME='value'`
instead of the following shell syntax.

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip install -e '.[dev,baselines]'
python scripts/fetch_baselines.py
```

## Restore and independently verify completed artifacts

Download the private draft-release archive identified by
`reports/phase14_github_artifact.json` and the corresponding
`reports/phase14_artifact_receipt.json`. The archive includes all 12 new runs,
test arrays, exact parent and comparator dependencies, source snapshots and data.
Restore into a checkout with the matching archived source hashes; the restorer
refuses to overwrite different existing bytes.

```bash
python scripts/restore_solar_artifacts.py \
  --project . --archive /path/to/ReMemTree-solar-refinement-artifacts.tar.gz \
  --identity reports/phase14_artifact_receipt.json \
  --receipt reports/new-solar-restoration.json --extract-all \
  --manifest-name solar_refinement_archive_manifest.json
python scripts/verify_solar_refinement.py \
  --project . --data-root solar_refinement_snapshot/data \
  --output /path/to/new-local-verification.json
```

The verifier reconstructs every validation choice and sample pool, checks frozen
reference/tree weights and real target dates, recomputes all 48 result records,
and freshly reloads all 12 new test variants. It also perturbs future inputs and
labels to check that earlier predictions do not change. The 36 comparator records
are derived from the original saved predictions, not newly trained baselines.

## Reload a trained model and predict

The selected first-seed checkpoint is in
`results/phase14/study/training/stage2/candidate_XX/checkpoint.pt`, where `XX` is
the winner recorded in `results/phase14/study/selections/own.json`. The two
additional seeds use `training/replicate_20261201` and `training/replicate_20261202`.
Use a fresh output directory; the script preserves existing predictions.

```bash
python scripts/predict_solar_refinement.py \
  --checkpoint results/phase14/study/training/stage2/candidate_XX/checkpoint.pt \
  --data-root solar_refinement_snapshot/data --split test --variant full \
  --output results/my_solar_reload
```

Checkpoint format five stores the output-bound flag and parent hashes. The
format-three Spectrum predictor does not apply this flag and must not be used
for these checkpoints. Predictions are standardized arrays with 10,508 rows and
137 channels. The physical bound is `-training_mean/training_std`; targets are
never clipped. `reference`, `instant`, and `unprojected_full` expose fixed-checkpoint
interventions. Every inference call reloads twice and checks exact agreement.

## Run a fresh fine-tuning search

First restore or reproduce the original phase-nine study in its documented
layout. Prepare its canonical data and pinned baseline source as documented
there. The planner reads the original plan's data/source paths; fresh original
plans must refer to the current machine. Historical server plans are immutable
provenance records, not portable new-training configurations. For archived
checkpoint inference, the explicit `--data-root` commands above are portable.

```bash
python scripts/run_solar_refinement.py plan --root results/new_solar_refinement
python scripts/run_solar_refinement.py run --root results/new_solar_refinement
python scripts/evaluate_solar_refinement.py plan \
  --root results/new_solar_refinement --output results/new_solar_evaluation
python scripts/evaluate_solar_refinement.py run --output results/new_solar_evaluation
```

Eight screening runs use 256 steps and 25% of origins, with complete historical
memory inputs. Two promoted configurations use all origins and 1,200 steps.
The validation winner is repeated on the other two parent seeds. Each run can
keep its original weights at step zero, resets AdamW, enables debug checks and
saves optimizer state, random state, configuration, source hashes and logs.
No baseline or target is removed based on its test result.

The publication and archive scripts target the frozen historical `phase14`
layout and require its successful independent verification:

```bash
python scripts/publish_solar_refinement.py --project .
python scripts/archive_solar_refinement.py --project . \
  --archive /path/to/fresh-artifacts.tar.gz --receipt /path/to/fresh-receipt.json
```

Figures are emitted as PNG/PDF pairs, with a hash/caption manifest. Existing
reports are preserved; reproduce figures in a separate restored checkout with
fresh report destinations. Twelve figure families cover all comparator means,
constraints, seeds, validation curves, screening, all plants, chronological
errors, physical feasibility, power regimes, fixed forecast windows, component
interventions and added training cost. None is a proof of model superiority.
