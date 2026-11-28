# Local and server operations record

This repository was created and published through GitHub Desktop at `https://github.com/Lucasmhw/ReMemTree`, with private visibility at creation. Git stores source code, configurations, tests, explanations linking the implementation to the theory, and small result summaries. Raw data, trained weights, per-origin predictions, full execution logs, and figures are retained in the local and server directories without relying on Git LFS.

## Environments and directories

- Local Windows repository: `C:/Users/homa0245/Documents/Codex/2026-11-27/hello-nested-learning-moe-baseline-6/ReMemTree`.
- Server data-disk repository: `/root/autodl-tmp/ReMemTree`.
- Separate server virtual environment: `/root/autodl-tmp/rememtree-venv`, using the server's existing PyTorch/CUDA installation.
- Run paths are relative; enter the repository root before running README commands.
- Local CPU and server CUDA environment snapshots are saved in `requirements-local.lock.txt` and `requirements-server.lock.txt`. These are observational records; a Windows CPU PyTorch installation line is not a universal CUDA server installation command.

Login uses the user's own SSH authentication; the repository stores no passwords or private keys. Initial server deployment used local downloads followed by SFTP transfer because direct connections from the server to some data hosts timed out. The data retain their official sources, fixed revisions, and SHA256 hashes; simulated data were not substituted.

## Long experiments and recovery

```bash
cd /root/autodl-tmp/ReMemTree
source /root/autodl-tmp/rememtree-venv/bin/activate
python scripts/run_suite.py --config configs/suite.yaml --output results/main --stage train
python scripts/run_suite.py --config configs/suite.yaml --output results/main --stage evaluate --exclude-evaluation-datasets weather
python scripts/run_suite.py --config configs/ecb_suite.yaml --output results/ecb --stage train
python scripts/run_suite.py --config configs/ecb_suite.yaml --output results/ecb --stage evaluate
```

The original main suite's raw Weather evaluation was completed and retained; the subsequent evaluation scope above does not run it again. The training registry still contains every original candidate. Do not remove Weather from the configuration and then reuse the old registry. Scope filtering saves a separate design with a scope hash and `complete_requested_scope` completion information; completion of a requested scope does not imply completion of the entire original design. To reproduce the old Weather archive exactly, run the original unfiltered command separately and treat its results as historical reporting only.

Run the user-requested cleaned Weather protocol separately:

```bash
python -m rememtree.data --datasets weather_clean --root data
python scripts/run_suite.py --config configs/weather_clean_suite.yaml --output results/weather_clean/main
python scripts/run_suite.py --config configs/weather_clean_baselines_suite.yaml --output results/weather_clean/baselines
python scripts/run_suite.py --config configs/weather_clean_full_basis_suite.yaml --output results/weather_clean/full_basis
python scripts/run_foundation_suite.py --config configs/weather_clean_foundation_suite.yaml --output results/weather_clean/foundation --dependency-root third_party/foundation-deps-linux
```

The cleaned original ReMemTree and FullBasis use CPU; the five supervised baselines and Chronos use GPU. Sources, masks, scales, and budgets are specified in [WEATHER_CLEAN_PROTOCOL.md](WEATHER_CLEAN_PROTOCOL.md). The formal CPU FullBasis source is `results/full_basis_cpu`; the cleaned version's source is `results/weather_clean/full_basis`. Their registries are not interchangeable.

For background execution, use a tmux session you manage or the shell command `nohup COMMAND > logs/NAME.log 2>&1 < /dev/null &`, then inspect the process and logs. A successful launch command alone does not establish that training finished.

The suite revalidates and reuses completed jobs. Failed or partially trained directories are retained: checkpoints are not overwritten, and incomplete state is not presented as exact training resumption. Before retrying a failed job, inspect `failure.json` and `stdout.log`, fix the cause, and use a new output root. `--stage evaluate` requires a complete selected-checkpoint registry with the correct identity.

## Integrity and result entry points

Run the report-writing commands below on an active, unsealed results directory or a separate working copy. For sealed phase 2/3 archives, use the read-only API procedure in [ARTIFACT_MIGRATION.md](ARTIFACT_MIGRATION.md): the verification CLI can replace `artifact_verification.json`, invalidating a completion record that binds its old hash. Keep any new audit report outside the sealed archive.

```bash
python scripts/verify_artifacts.py --results results
python scripts/summarize_results.py --results results --output reports/final --comparison-scope forecast_task --exclude-datasets weather
python scripts/compare_execution_costs.py --results results --output reports/final_execution_costs --exclude-datasets weather
python -m rememtree.plots --results results --output figures --exclude-datasets weather --strict
python scripts/build_gallery.py --figures figures
python scripts/source_snapshot.py --output reports/source_manifest.json
```

These summary and plotting commands assume that the complete root actually contains the old `weather` archive. They explicitly remove it from the final main tables and figures, replacing it with `weather_clean`; reports record exclusion counts, source paths/digests, and the reason. Unknown exclusion names cause an error. Do not use this exclusion on a root containing only cleaned data. Integrity verification with `verify_artifacts.py` does not exclude old Weather and preserves its evidence. When migrating to a local machine, use the path mapping in [ARTIFACT_MIGRATION.md](ARTIFACT_MIGRATION.md), without rewriting original JSON files. A separate original-snapshot report can be generated with `python scripts/summarize_results.py --results results/main --output reports/raw_snapshot_main --comparison-scope forecast_task`. The original suite includes persistence predictors that use only the current 1 observation and an unclipped reference in original units, whose actual inputs differ from the neural models. The default `matched_inputs` scope correctly rejects that combination; the explicit scope still strictly verifies identical targets, dates, and training scales.

Open `figures/gallery.html` directly in a browser offline; it requires no server or third-party scripts. Each figure retains a PNG, a vector PDF, and an evidence manifest. Summary tables do not treat different tasks, configurations, or tuning records as repeated random seeds.

Each formal evaluation constructs a fresh instance from a saved checkpoint. ReMemTree also uses a second independent load, zero initial states, and the already-issued configurations to replay all test origins. This verifies model persistence and inference identity; it is not another independent execution of the complete controller. Upstream backbones are independently loaded twice and their full test prediction arrays are compared.

## Scope of performance measurements

Debug experiments enable numerical assertions, deterministic algorithms, gradient anomaly detection, and CUDA synchronization for debugging. Several training suites may share one GPU concurrently, so training-log times are not a fair cross-model throughput ranking. Formal inference should run sequentially after training finishes; the delivery report records the actual schedule.

The original-task configurations for formal FullBasis and TimeMixer are `configs/full_basis_cpu_suite.yaml` and `configs/timemixer_suite.yaml`. Chronos currently uses `configs/foundation_nonweather_suite.yaml` plus the separate cleaned configuration; `configs/foundation_suite.yaml` is retained only as the original five-task design identity. Separate configurations for each cleaned-data method appear in the commands above. Old FullBasis GPU exploration is retained under `results/full_basis` and marked superseded. The formal CPU suite trains from scratch under `results/full_basis_cpu`. Preserve separate output directories and method names; do not overwrite original results. Use the explicit `forecast_task` scope above for the full comparison. The default strict input scope is appropriate only for subsets whose actual inputs and original audit protocols all match; the full original suite containing persistence predictors still requires `forecast_task`.

After copying a checkpoint between the local machine and server, run `python -m rememtree.evaluate --checkpoint <local-checkpoint-path> --output <new-local-output-directory> --variant full_retain` for Windows CPU inference. First enter the local repository root and retain data with identical hashes. GPU-trained weights can be loaded through the CPU entry point without retraining. This checks consistency between independent reloads on each host; it does not guarantee bitwise-identical predictions across hosts. Do not silently rewrite the source paths or hashes of completed runs for migration; save new inference in a new directory.

Numerical payload and declared work units, process RSS, GPU memory, and actual wall-clock time are recorded separately. Disk I/O, framework deserialization, and Python object overhead have not been calibrated into one common resource price. The numerical total objective therefore is not the entire server's bill. Test predictions and theoretical diagnostics are research records; their storage must not be disguised as free deployment-algorithm memory.
