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
