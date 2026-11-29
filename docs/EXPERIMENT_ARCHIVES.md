# Frozen experiment archives and the English release

The English release is a separate checkout containing current English guidance. It does not replace the source, protocols, configurations, or evidence associated with the three research stages. Historical documents and results are retained under their original experiment identities; translation is not a retrospective change to an experiment.

| Stage | Original experiment directory | Historical source identity | Interpretation |
|---|---|---|---|
| Phase 1 | `ReMemTree` | `phase1-2026-11-28` | Original model, FullBasis, baseline studies, and separately identified cleaned-Weather experiments |
| Phase 2 | `ReMemTree-next` | `phase2-2026-11-29` | Representation validation study and the then-unseen ETTh2 confirmation task |
| Phase 3 | `ReMemTree-dataset` | `phase3-2026-11-29` | Follow-up exploration on six previously observed tasks, not independent confirmation |

The server copies are under `/root/autodl-tmp/` with the same directory names. A branch name can move; use the final archival tag/commit and archive digests recorded at sealing, rather than a later branch tip, to identify an exact historical version. Never move historical tags to an English translation commit or overwrite the original experiment directories. In particular, phase-1 `results/full_basis_cpu` is the formal CPU FullBasis suite; `results/full_basis` is retained superseded GPU exploration, not an interchangeable source.

## What must be retained

Keep both the result archives and raw source snapshots. Result archives contain weights, complete training and validation logs, prediction arrays, reload evidence, registries, selection records, frozen manifests, reports, and figures. They are not replaced by Git's small aggregate tables. Data CSVs, source metadata, and external pretrained assets retain their separately recorded identities and must also be available for the corresponding audits. Do not assume that a result archive includes source code, raw data, or every external dependency; inspect its inventory.

A Git checkout alone may not reproduce the exact source-file bytes used by a frozen run. Git's text normalization and checkout rules can produce LF text where the actual experiment used CRLF, or the reverse. The repository's `.gitattributes` requests LF, but a historical working copy and its recorded SHA256 hashes still refer to the actual bytes present at execution. Identical visible code or the same Git commit does not establish identical raw-file SHA256 values. Retain a raw source snapshot tar archive preserving those exact bytes, including the bound protocols and configurations, alongside its SHA256 and file manifest. Do not normalize line endings inside the frozen snapshot or replace original hashes to make a new checkout pass.

## Verified archive inventory

All files below are retained in the local workspace under `work/server_ops/` and on the server under `/root/autodl-tmp/`. Full archives are not included in Git. Use the local filename column for the downloaded result archives. Result archive manifests bind their original contents; later interpretation/local-audit reports are supplied by the matching source snapshot and Git tag.

| Phase | Server result archive | Local result archive | Bytes | SHA256 |
|---|---|---|---:|---|
| 1 | `ReMemTree-experiment-artifacts.tar.gz` | `experiment_artifacts_parallel.tar.gz` | 1823435240 | `abb8fb32f824243b62c03b31fc0535c4cae2d72f1e85a72c45021ce44f6c578c` |
| 2 | `ReMemTree-refinement-artifacts.tar.gz` | `refinement-artifacts.tar.gz` | 114270632 | `c5b0b0dd5952831dc9a099b96588bcfb27cda2828bc807d624d39ce2e3797a0b` |
| 3 | `ReMemTree-dataset-artifacts.tar.gz` | `dataset-artifacts.tar.gz` | 148611884 | `fa0d758ae0d3ffce681b08b444e8c9a49349f52d7eb08b03582977df8646d219` |

| Phase | Exact tracked source archive (same filename locally and on server) | Files | SHA256 |
|---|---|---:|---|
| 1 | `phase1_source_exact.tar.gz` | 161 | `4c79bb20e5ba4195e19c812197dcd1e84b3281625152bb1ecbc76daca79ae325` |
| 2 | `phase2_source_exact.tar.gz` | 176 | `ef3379f593d66cdc13bc9ee4618e14ccbaf457bc8580f2d3bd55a6fd378a60ab` |
| 3 | `phase3_source_exact.tar.gz` | 200 | `1337ff5f5281ad0396c2a32f693b3d74938ca9bfcda762161d6878b2dd4cb2bb` |

Each source archive has a same-name `.json` sidecar containing its actual commit and every archived file SHA256. The source snapshots preserve raw working-file bytes, while the result archives preserve the original run records. Phase-three server source checks and local delivery checks verify the same frozen prediction files; the English publication changes documentation only.

Phase 3 also includes exact server data-metadata snapshots in `reports/source_sidecars/`. One local Weather metadata timestamp differs from the server timestamp while the data CSV, mask, scale and numerical protocol are identical. The new local audit maps only the recorded metadata path to its exact archived copy; it does not overwrite either original metadata file.

## Auditing a relocated copy

Use explicit recorded-prefix-to-local-prefix mappings as described in [ARTIFACT_MIGRATION.md](ARTIFACT_MIGRATION.md). Mapping changes where the auditor reads a checkpoint or source CSV; it does not alter the original JSON paths, hashes, labels, dates, checkpoints, or predictions. Keep mappings and any new local audit reports outside the immutable evidence, and retain both the recorded and actual read locations.

The per-evaluation `verify_evaluation` API is read-only. The `verify_artifacts.py` CLI additionally writes `artifact_verification.json` under its `--results` root. In phase 2 and phase 3, an existing report at that name can already be hash-bound by the completion marker. **Do not run a report-writing command directly against the immutable sealed root.** Use a complete working copy, or invoke the read-only API and write the new audit report to a separate destination. Preserve the original sealed report even when a relocated audit succeeds. Summary and plotting commands likewise need new output directories.

Path mapping is not a way to resume training under altered provenance, relax source checks, or make every frozen orchestration/plotting command portable. Commands that rebuild an original freeze may require its original root layout and exact raw source snapshot. The phase-3 `plot_dataset_refinement.py` explicitly requires the original frozen workspace. Do not rewrite its freeze to bypass that requirement; retain the verified archived figures or reproduce the experiment under a new identity.

## Running from the English release

For a fresh experiment, install the release's dependencies, explicitly select its `src` when using an editable environment, and use new output directories for training, selection, evaluation, reports, and figures. Follow [DATASET_REFINEMENT_REPRODUCTION.md](DATASET_REFINEMENT_REPRODUCTION.md) for phase 3 and [REFINEMENT_REPRODUCTION.md](REFINEMENT_REPRODUCTION.md) for the historical phase-2 procedure. Run historical procedures from their own archived source versions when reproducing those exact implementations.

New English protocol bytes, paths, source hashes, and newly generated predictions belong to a new run. Do not attach them to old completion markers or reuse an old immutable design while changing its source or protocol. Keep the original results alongside fresh results, and distinguish scientific agreement from byte-for-byte archive verification and same-device checkpoint-reload agreement.

## Phase four: reference refinement and directional calibration

Phase four is a separate completed experiment in `ReMemTree-calibration`, on both machines. It contains 216 optimizer trainings (36 own and 180 baseline), 36 derived checkpoints, 216 test evaluations and six new figure types. Its results are continued development on already examined tasks. Earlier directories and archival tags remain unchanged. See [the full results](CALIBRATION_RESULTS.md) and [reproduction commands](CALIBRATION_REPRODUCTION.md).

The final server publication checkout is `/root/autodl-tmp/ReMemTree-calibration-release`. Its code and current English documentation match the published revision; its data, upstream sources, results, logs and figures link to the completed experiment. The original server `ReMemTree-calibration` directory retains the training/test checkout and recorded absolute paths. Locally, `ReMemTree-calibration` contains both the restored evidence and current publication. The portable audit records this explicit distinction.

| Artifact | Filename on both machines | Bytes | SHA256 |
|---|---|---:|---|
| Complete results, weights, predictions, logs and figures | `ReMemTree-calibration-artifacts.tar.gz` | 773558668 | `03772bfd1f4d3a7682647e07408c33f48201a7291263ebccecd5c7c1146a7d5e` |

The archive is under local `work/server_ops/` and server `/root/autodl-tmp/`. Its `.tar.gz.json` identity binds the archive and `reports/artifact_bundle_manifest.json`; 5,431 original files plus that manifest are present. Final publication interpretation and local verification were created later and are supplied as Git/raw-source supplements. They are not retroactively included in this archive. Copies of nine exact CSV tables and six PNGs are Git-visible under `reports/calibration_results/` and `docs/assets/phase4/`; PDFs and full prediction arrays remain in the archive.

The core training checkout was `62b35b24abfb0fcd6eaa2cc49d6a7619afc6da54`. Plotting and portable verification tools were added at `a4cf42970fbdf75a167a129f9079cb78f9984006`, without changing the model/training implementation used by the completed runs. The global pretest freeze binds all 121 implementation/configuration/test files and the exact protocol before any phase-four test prediction. Later publication changes do not alter those frozen bytes.

The exact delivery source archive is `phase4_source_exact.tar.gz`, with a `.manifest.json` sidecar recording its capture commit and every raw file hash. It also includes the 30 diagnostic NPZ companions needed by the reference study. The archive's own identity is recorded separately after capture; a source archive cannot include a document containing its own final hash. Subsequent archive-identity documentation is a publication supplement, not a changed scientific implementation.

For an existing-run audit, restore the original result artifacts and use `scripts/verify_calibration_delivery.py` with the explicit path map in the reproduction guide. The six exact phase-four server sidecars are in `reports/phase4_source_sidecars/`. Preserve the older `reports/source_sidecars/` copies: equal parsed JSON may still have different line-ending bytes. The portable auditor checks the frozen training, calibration, source-label/prediction and figure identities without rewriting records or rerunning inference. Keep its new report outside `results/calibration_evaluation/`, where the original completion-bound report must remain unchanged.

For a fresh rerun, use new output directories and the original phase-three source artifacts. From the phase-four result archive, extract the exact `reports/phase4_diagnosis/` companions before launching; a Git checkout alone omits these NPZ files. Use the recorded Linux/CUDA dependency closure for the formal baseline run. Reproducing a fresh numerical result is different from checking hashes of an existing archived experiment.

### Captured phase-four source identity

| Exact source archive | Files | Bytes | SHA256 |
|---|---:|---:|---|
| `phase4_source_exact.tar.gz` | 371 | 28514832 | `6a9c5bfd4a7e51120550aa70f0a3b7898bf4ae9511180034f5718b5c1210d7cb` |

The snapshot was captured at `bef81f6ed4d94b6f5e7ae47528bae230ac416179`. Its full `.manifest.json` sidecar travels with the archive; the [published identity](../reports/phase4_source_archive.json) also binds that sidecar. This identity section was added after capture. The scientific implementation, frozen protocol and experiment artifacts were not changed by that metadata publication.

## Phase five: causal context forecasting

Phase five is retained separately in `ReMemTree-forecast` locally and at
`/root/autodl-tmp/ReMemTree-forecast` on the server. It contains 160 optimizer
trainings, 252 reference diagnostics, 96 test model evaluations, four persistence
scores, 540 validation replay checks, and 13 final PNG/PDF figure pairs. All
selected and unselected candidates are preserved. Read the [results](CONTEXT_RESULTS.md)
and [reproduction guide](CONTEXT_REPRODUCTION.md) for the actual comparison scope.
This is continued development on previously observed tests.

| Artifact | Filename on both machines | Bytes | SHA256 |
|---|---|---:|---|
| Complete context-study archive | `ReMemTree-forecast-artifacts.tar.gz` | 379449797 | `b2ea202336a43f5ba2783ff8d0ac1d0b7ca3023e08d4975ad7415e1a8cab445a` |

The archive lives under local `work/server_ops/` and server `/root/autodl-tmp/`.
Its [identity receipt](../reports/phase5_artifact_receipt.json) binds 2,604 files
plus `ARTIFACT_MANIFEST.json`. The manifest SHA256 is
`bf7477f8c4a8dc63a8cf1e3998b9831ebaec6923e959b938f3b01f54d7189510`.
The total uncompressed payload is 419,223,117 bytes, excluding the manifest.

Unlike earlier result-only bundles, this archive also includes the exact four
CSV files and their source sidecars under `snapshot_data/`, and exact bytes of
24 bound implementation/protocol/model/reproduction files under `snapshot_source/`.
It does not include a virtual environment or the separately pinned upstream
baseline checkout. Use the repository environment records and baseline fetcher.

The original plots and the two layout-review renderings remain in separate
directories. The published 13 figure families use `figures/phase5_final`; duplicate
renderings are not additional figure types. The visual-review record binds the
final figure manifest and records the two corrected labels. No predictions or
metrics changed during the layout review.

Windows/server validation and test portability records are retained, including
their actual prediction arrays. Existing-run restoration uses
`scripts/restore_context_artifacts.py`; subsequent independent verification uses
`scripts/verify_context_artifacts.py` with the explicit prefix mapping described
in the reproduction guide. Map the server data prefix to `snapshot_data/`, and
keep the archived JSON unchanged. Current README/result summaries and the new
local restoration/audit receipts are publication supplements created after the
archive was sealed, rather than retroactive changes to its contents.

The [private draft release](https://github.com/Lucasmhw/ReMemTree/releases/tag/untagged-8fe40cb3890f91d37c52)
holds an identical archive and identity receipt for HTTPS transfer. It remains a
draft in the same private repository. Its [transfer receipt](../reports/phase5_github_artifact.json)
records GitHub's matching asset digest and the independently checked download
hash. The download was subsequently renamed to the original archive filename
shown above; the receipt retains its transfer-time local path.

The completed [Windows restoration](../reports/phase5_restore.json) verified all
2,604 files and all 24 bound source files. The subsequent
[independent local audit](../reports/phase5_local_verification.json) verified all
160 training runs and 96 model evaluations, including true CSV labels and dates,
training-only scalers, and the aggregate MSE/MAE values. The separate
[fresh local test reload](../reports/phase5_test_portability.json) differs from the
server by at most 1.9e-8 in standardized predictions across the four fixed
first-seed checkpoints. Cross-library bit identity is not required.
