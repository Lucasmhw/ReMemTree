# Paired Structural Ablation of FullBasis

`scripts/run_matched_basis.py` asks what happens when the output basis is changed back to the original contrast definition while retaining training settings selected on FullBasis validation data. This is a structural ablation between independently trained models, not an execution-policy ablation of one checkpoint.

## What stays fixed and what changes

For each dataset and forecast horizon, only the source suite's first predeclared random seed is used. The script reads the completed FullBasis registry and selection records after strict verification, then copies the entire `training_config` from that task's winning checkpoint.

The only training-semantic change is from `basis: complete` to `basis: contrast`; the administrative `suite_role` label also changes to `ablation`. The random seed, training steps, sampled segments, zero-readout initialization, clip, reference radius, correction radius, ridge, learning rate, window length, feature dimension, state dimension, regularizer, validation frequency, and validation-selection metric are preserved. Training starts from scratch without loading the source FullBasis learned weights. Checkpoint selection still uses the same unclipped standardized validation MSE.

Changes inherent in the basis definition must be acknowledged: the node count N changes from p to p−1; the per-node amplitude `B=R_c/√N` changes; the mean root disappears; depth, normalized positional codes, and effective capacity under the same budget change. The number of depth coefficients in the shared parameters changes with the tree. An identical seed does not imply identical gradients or final weights in different computation graphs.

These settings were selected for FullBasis; hyperparameters are not searched again for contrast. The result therefore cannot be interpreted as “optimal FullBasis beats optimal contrast,” nor can the entire difference be attributed to one isolated mean-readout parameter. It provides a **paired experiment between complete and contrast basis definitions under the selected settings**.

## Commands

Run from the repository root:

```powershell
python scripts/run_matched_basis.py --suite results/full_basis_cpu --output results/matched_basis
```

The formal source for the original five tasks is `results/full_basis_cpu`. The old GPU `results/full_basis` is marked by `suite_superseded.json` as a superseded execution trial and must not be mixed in or used as the formal source. Specify `--suite` explicitly rather than relying on the old default.

Cleaned weather requires its independently trained and selected source:

```powershell
python scripts/run_matched_basis.py --suite results/weather_clean/full_basis --output results/weather_clean/matched_basis
```

If the original five-task CPU source produces an original `weather` ablation, that ablation also belongs only to the historical archive, not the final cleaned-task main report. It must not be renamed `weather_clean`. The script currently processes all tasks in the source registry and does not provide dataset filtering.

The source must contain complete `training_complete.json`, registry, evidence for all candidate training runs, and selection records. Source test scores need not already exist; the script does not read source test metrics or use them to choose training or evaluation configurations. The output directory must be separate from the source: it must neither be nested inside nor contain the source directory.

Each task trains one contrast model and evaluates two fixed execution modes: `full_retain` and `adaptive`. Display names are `ContrastMatched/full_retain` and `ContrastMatched/adaptive`; all training and evaluation roles are `ablation`. Explicit controller overrides in the source suite are also copied to avoid unintended resource-controller changes. The original FullBasis directory remains unchanged.

## Artifacts and acceptance checks

- `matched_basis_design.json`: freezes source configuration, registry/selection/checkpoint hashes, all paired settings, structural-change disclosures, and relevant implementation-file hashes before training.
- `<dataset>_D<horizon>_s<seed>/source_pair.json`: the task's source checkpoint, selection, and design hashes.
- `.../training/`: the new checkpoint, complete training log, validation records, independent reload validation, training summary, and run status.
- `.../evaluations/full_retain/`, `.../evaluations/adaptive/`: actual test predictions, cost and state logs, per-prediction verification after independent reload, metrics, and provenance.
- `matched_basis_summary.csv`: actual metrics for both execution modes, selection values, matched hyperparameters, N/B, source hashes, and artifact paths. This table contains only the new contrast results; it does not silently read or filter source test scores.
- `matched_basis_complete.json`: acceptance records for every training/evaluation run, per-prediction verification counts, and the CSV hash.

The script reuses `run_suite.validate_registry`, `validate_training`, `completed_job`, and `verify_evaluation`. A completion marker alone does not establish completion; rerunning revalidates actual files and predictions. Changed source data, changed source-selection hashes, incomplete training logs, incorrect roles, reload evidence that does not cover the whole test segment, or missing completed artifacts all cause errors. Failed or partial output is retained and must not be silently overwritten by retraining; inspect it and use a new output directory.

## How to pair the results

Pair this CSV with the corresponding FullBasis first-seed results for the same dataset, horizon, clip/normalization, forecast origins, and execution mode. The original source-checkpoint and selection hashes are preserved; the two models' own checkpoint hashes must differ. If source evaluation is incomplete, wait for complete evidence rather than selecting only favorable tasks already observed.

Do not insert these records into F43's “same-checkpoint execution ablation”: parameters are relearned and the basis changes here. Paired structural error differences, parameter/node counts, and declared resource costs may be displayed separately. An extension to more seeds should be declared separately in advance; the current single matched seed does not support a reliable confidence interval.

Because each pair uses the same clip and preprocessing, model-scale error and the original total_objective have the same target semantics within that pair. Costs across datasets or paired settings still require interpretation under their declared prices and implementation scope. These results do not establish a complete hardware-cost advantage or SOTA status.

The tiny CPU synthetic fixtures in `tests/test_matched_basis.py` verify software; they are not formal real-data results. Actual server execution and completion are established by independent artifacts and final reports. This document does not predict completion or the direction of results. Tests cover real small-scale training from scratch, the first-seed restriction, configuration matching, unchanged sources, full reload acceptance, reuse of completed jobs, and rejection of changed hashes or missing evidence.
