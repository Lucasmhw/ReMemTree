# ReMemTree

ReMemTree predicts all channels at a **single future time, four observations ahead**. A fitted reference makes a first forecast. A shared encoder reads local observations and departures from moving averages. The model predicts a correction in an orthogonal tree basis and transforms it back into channel space. The six reported configurations retain every temporal state and tree direction.

| Task | Forecast rule | MSE | MAE |
| --- | --- | ---: | ---: |
| Weather (cleaned) | Spectrum | 0.075867379 | 0.094758672 |
| ETTh1 | Spectrum | 0.277373256 | 0.339176874 |
| ETTh2 | Spectrum | 0.080281658 | 0.193707811 |
| ECB FX8 | Spectrum | 0.012113899 | 0.075454807 |
| Exchange Rate | Refit with delayed sign selection | 0.008915854 | 0.058707096 |
| Solar Energy | Refinement with a power floor | 0.037849996 | 0.091753240 |

Scores average three independently trained seeds on the chronological test split. The [comparison table](reports/current_comparisons.csv) contains all 30 task and baseline pairs. Both mean errors are lower in every row for the five evaluated configurations. The tasks use different training procedures, and development included inspection of test periods. See [results and controls](docs/CURRENT_RESULTS.md) for per-task interpretation.

## Verify the reported comparison

From the repository root, use Python 3.10 or later. This check uses the standard library, runs offline and leaves the original evidence untouched.

```bash
python scripts/verify_release.py
```

It verifies the four input tables and recomputes the CSV and audit in a temporary directory. This tests the arithmetic of the archived summaries. Loading model weights requires separate checkpoints.

## Train and evaluate

Use Python 3.12 for the recorded environment. In a fresh virtual environment on Linux, run

```bash
python -m pip install -e '.[dev,baselines]'
python scripts/fetch_baselines.py
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q
```

| Experiment | Main implementation | Protocol and commands |
| --- | --- | --- |
| Fixed memory and tree corrections | [Spectrum](src/rememtree/spectrum.py) | [Model](docs/SPECTRUM_PROTOCOL.md) · [Staged training](docs/FIDELITY_REPRODUCTION.md) |
| Exchange Rate | [Feedback gate](src/rememtree/feedback_gate.py) | [Readout](docs/EXCHANGE_READOUT_REPRODUCTION.md) · [Selection and inference](docs/EXCHANGE_FEEDBACK_REPRODUCTION.md) |
| Solar Energy | [Physical projection](src/rememtree/solar_refinement.py) | [Parent models](docs/SOLAR_REPRODUCTION.md) · [Refinement](docs/SOLAR_REFINEMENT_REPRODUCTION.md) |

Exchange scores each stored proposal only once its target arrives. Solar applies the same nonnegative power constraint to all evaluated methods. The [archive guide](docs/ARTIFACT_RESTORE_GUIDE.md) explains where an existing run or parent checkpoint is needed. This source distribution includes training and inference code, settings, tests, compact evidence and figures. Raw datasets, original weights, full prediction arrays and complete run archives are separate artifacts.

## Reproducibility and earlier experiments

Published records use portable path examples and omit project-specific Git and hosting identifiers. Historical checksums describe the original files before those edits. Use the run commands to generate a fresh plan with local paths. Use the offline check above to verify the current tables. The original resource controller and the later full-retention forecasters have different objectives. The earlier studies and implementation notes below document how they differ.

The [Solar parent study](docs/SOLAR_RESULTS.md) gives the original results. Fine-tuning
improves MSE over the equally constrained parent but worsens its MAE, a retained
tradeoff. These are single-vector `t+4` results on previously observed tests,
with differing search budgets and effective historical context; they are not
a standard long-horizon SOTA claim.

Use the [artifact restoration guide](docs/ARTIFACT_RESTORE_GUIDE.md),
[archive inventories and digests](docs/RECENT_ARTIFACTS.md),
[Exchange reproduction commands](docs/EXCHANGE_FEEDBACK_REPRODUCTION.md), and
[Solar reproduction commands](docs/SOLAR_REFINEMENT_REPRODUCTION.md). The signed gate
uses only matured observations to weight a frozen correction. It is a separately
identified causal adaptation mechanism, not a newly proved online-learning
algorithm. The earlier [readout](docs/EXCHANGE_READOUT_PHASE11_RESULTS.md),
[robust readout](docs/EXCHANGE_READOUT_PHASE12_RESULTS.md) and
[innovation](docs/EXCHANGE_FEEDBACK_PHASE13_RESULTS.md) outcomes remain visible.

The completed CPU staged search contains **84 training jobs and 54 checkpoint
test evaluations**, plus eight figure families. Follow the
[reproduction commands](docs/FIDELITY_REPRODUCTION.md),
[complete study record](docs/FIDELITY_RESULTS.md), and
[architecture specification](docs/SPECTRUM_PROTOCOL.md). Its fixed exponential
memory features support exact chronological caching before sampling training
origins. It is a separately identified full-retention architecture. All 2,252
archive files were restored and verified locally; independent arithmetic/data
checks passed, and fresh Windows test inference agreed with the server within
7.11e-15 on the first predeclared seed for each task.

Phase five is complete: **40 own-model trainings, 120 baseline trainings, 252
reference diagnostics, and 96 saved-checkpoint test evaluations** on ILI,
Weather-clean, ETTh1 and Exchange Rate. ReMemTree-Context improves both three-seed
mean metrics over PatchTST and TimeMixer on **Weather and Exchange Rate**; Weather
also beats all five newly trained baselines. ILI improves substantially over our
previous model but remains behind PatchTST and TimeMixer. ETTh1 does not win, and
DLinear remains stronger on Exchange Rate. These are continued-development
results on previously observed tests, not independent confirmation or a SOTA claim.
See the [full results and thirteen figure families](docs/CONTEXT_RESULTS.md),
[reproduction guide](docs/CONTEXT_REPRODUCTION.md), [frozen protocol](docs/CONTEXT_PROTOCOL.md),
and [model specification](docs/CONTEXT_MODEL.md). This extension uses full retention;
its coordinate restoration does not inherit the old sparse-controller loss theorem
unchanged. All selected models were reloaded for prediction, including a separate
Windows/server test comparison.

Phase four is complete: **36 own-model trainings, 36 derived calibration checkpoints, 180 baseline trainings and 216 new test evaluations**. The fixed primary model improves mean MSE over all five input-matched supervised baselines on 3/6 tasks, mean MAE on 2/6, and both on ECB FX8 and ETTh2. These are continued-development results on previously examined test sets, not independent confirmation or a SOTA claim. Follow [CALIBRATION_REPRODUCTION.md](docs/CALIBRATION_REPRODUCTION.md), its [frozen protocol](docs/CALIBRATION_PROTOCOL.md), and the [full results with six figures](docs/CALIBRATION_RESULTS.md).

The historical phase-three study selected reference priors and offline training losses per dataset using validation MSE and MAE. The first three phases have separate historical records in [the archive inventory](docs/EXPERIMENT_ARCHIVES.md). Phase three was also follow-up exploration on six previously examined tasks. Its run instructions remain in [DATASET_REFINEMENT_REPRODUCTION.md](docs/DATASET_REFINEMENT_REPRODUCTION.md), and its original tables remain below phase four in [RESULTS.md](RESULTS.md).

The completed phase-three delivery contains 36 training runs, 54 final evaluation records, and a verified 150-record comparison with earlier supervised baselines and native-context Chronos. Follow the phase-three reproduction guide above for the exact commands; [RESULTS.md](RESULTS.md) reports the measured outcomes and their limitations. These are completed artifact counts, not a claim that every metric improved.

All current README files and user guides are in English. Original generated reports, theory-source artifacts and frozen experiment snapshots retain their original bytes. See [EXPERIMENT_ARCHIVES.md](docs/EXPERIMENT_ARCHIVES.md) for version selection, source/result archive identities and safe auditing of historical evidence. The four historical stages contain 50, 6, 4 and 6 figure families respectively; phase five adds 13 experiment-specific families with PNG/PDF pairs. Some diagnostic forms recur across stages, so their sum is not a count of globally unique visualization types.

Phase four evaluates full retention for prediction accuracy. Its fixed per-direction gains attenuate the same trained correction without changing the contracting state update. It includes no new adaptive-controller versus uniform-replay cost experiment. Matching the supplied input window does not equalize effective historical context: recurrent memory can retain older observations. Ridge fitting, architecture capacity, objectives, prior development and total compute also remain different.


## 1. Original resource controller and memory model

- **Supervised training:** historical inputs and true future labels train the shared nonlinear encoder, state-writing mechanism, gated readout, and other parameters offline. Training saves a checkpoint—a file containing model parameters and necessary metadata—and reconstructs the model from the validation-selected checkpoint.
- **Deployment prediction:** network weights remain frozen; only selected memory states update with actual new observations. Structural-controller statistics update only when the corresponding true labels arrive. Deleted states receive no background updates, and there is no deployment-time backpropagation.
- **Prediction task:** after observing time `t`, use history through `t` to directly predict all variables at the single future time `t + D`. `D` is the prediction distance. The output is not a complete trajectory over the next `D` times.
- **Comparators:** adaptive execution, full retention, uniform suffix replay, reference prediction, and persistence prediction from the same checkpoint; adapters for pinned-source DLinear, PatchTST, iTransformer, TSMixer, TimesNet, and TimeMixer; and a separately labeled official Chronos-2 zero-shot entry point.
- **Implementation scope:** the current model requires at least two target variables. A node is not a patient, time point, or arbitrary expert network; it is a fixed output-correction direction with an independent state. Separate training in multiple domains demonstrates applicability across domains, not zero-shot generalization.

### 1.1 Architecture and actual data flow

```mermaid
flowchart TD
    A[Observed history window through t] --> B[Trained reference predictor]
    A --> C[Shared nonlinear encoder]
    C --> D[Shared historical-feature ring buffer]
    C --> E[Memory executor for selected nodes]
    D -->|Recovery after deletion: replay suffix in order| E
    H[Structure and resource controller] -->|Nodes, resident/temporary modes, recovery lengths| E
    E --> F[Correction coefficient for each selected node]
    F --> G[Reconstruct correction along fixed Haar directions]
    B --> I[Reference prediction + correction vector]
    G --> I
    I --> J[Issue prediction for t+D at time t]
    J -->|Sample per block: retain original prediction and probability| K[Bounded delayed-audit archive]
    L[True observation at t+D arrives] --> M[Compute supervised error of original prediction]
    K --> M
    M -->|After label maturity and completion of block bill| H
    E -->|Actual residency, update, and recovery costs| H
```

`Haar directions` are predetermined, mutually orthogonal vectors: each direction assigns a positive constant to the left half of a group of variables and a negative constant to its right half, then normalizes the vector. Orthogonality means that the inner product of any two distinct directions is zero. The tree recursively bisects variables in input-CSV column order, supports non-power-of-two variable counts, and does not reorder variables using test correlations.

A node consists of its direction ID and support interval, a fixed node code, its own state vector, and its current execution mode. Nodes share the encoder and state-update weights but retain different states; shared or direction-specific readout weights depend on the configured readout mode. Node codes enter the shared state update and readout, allowing one network to produce different coefficients for different directions. **A node is associated with an output direction; its encoder still reads the entire input window rather than hard-partitioning input variables into separately modeled groups.**

In **original ReMemTree (`basis=contrast`)**, `p` denotes the target-variable count, and the `p` variables have `p-1` zero-sum correction directions. Correction components sum to zero, so only the reference predictor handles the common mean direction. This expressive restriction is explicitly retained in the original version. Original checkpoints, result identities, and the applicable F49 error lower bound are not rewritten.

**ReMemTree-FullBasis (`basis=complete`)** is a separately named extension. It explicitly adds a unit-length common constant direction as the root, yielding `p` orthogonal directions and allowing correction of the common mean. The diagram's execution flow is unchanged, but box G uses the complete basis including that constant root. Separate configurations, retraining, and `FullBasis/…` result names record this extension; it does not silently replace the original zero-sum model. The zero-sum error lower bound does not apply to the complete-basis version.

Phase-two `Control/` uses the complete basis and original `legacy/shared` representation; `Refined/` uses the validation-selected `unit_norm/directional` representation. `unit_norm` changes the initial encoder-weight scale to avoid excessively shrinking inputs already normalized by dimension. `directional` provides separate bounded readout weights for each fixed direction, allowing different directions to read different patterns from shared features and their own states. It adds no independent encoders and does not change the contracting state update. Added weights, norm normalization, and read/copy work enter the cost account; this representation change does not automatically solve controller overhead. Original defaults and old checkpoint behavior remain unchanged. See the [representation diagnosis](docs/REPRESENTATION_DIAGNOSIS.md) and [controller-cost diagnosis](docs/CONTROLLER_COST_DIAGNOSIS.md).

### 1.2 Why contraction permits replaying a short suffix

Let `s` denote a node's state vector, `f` the same current input feature, and `F(s,f)` one state update. The model parameterization ensures that any two old states `s` and `s'`, after receiving the same `f`, satisfy the Euclidean-distance bound

\[
\|F(s,f)-F(s',f)\|_2\leq\rho\|s-s'\|_2,\qquad 0<\rho<1.
\]

Here, `||·||₂` is Euclidean length and `ρ` is the node's contraction bound. This means that different initial states move closer after receiving identical new information; it does not mean shrinking input-feature values. Replaying `w` identical features multiplies the initial-state error by at most `ρ^w`, where `w` is the actual number of replay steps. State coordinates are bounded, and `executor.py` explicitly computes the error bound for recovery from zero.

The buffer therefore retains a longer history as an available option, without requiring every recovery to recompute it all. Short replay is cheaper but introduces error; long replay is closer to the full-history state but costs more. Resident mode recovers once and then updates continuously. Temporary mode replays from zero whenever an output is needed and then releases the state. Slow contraction, data requiring precise long-term information, or high controller overhead can make this mechanism worse than full retention; experiments must allow that outcome.

## 2. Installation: local machine and Linux server

Use **Python 3.12** where possible and run the following commands from the repository root. Minimum package versions are in [pyproject.toml](pyproject.toml). CUDA is NVIDIA's GPU computing runtime; without a GPU, set configuration `device` to `cpu`.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,baselines]"
python -m pytest -q
```

Linux / SSH server:

```bash
cd /path/to/ReMemTree
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,baselines]'
python -m pytest -q
```

An existing suitable isolated Python/PyTorch environment on the server can also be used. `-e` means editable installation, so changes under `src/` do not require reinstalling. `dev` installs test tools; `baselines` installs extra import dependencies for selected upstream models. Each run's `environment.json` records actual PyTorch, CUDA runtime and Python versions, plus GPU information when available. It does not record the NVIDIA driver version. Bitwise identity is not promised across devices, but same-device checkpoint reload checks require it.

To reproduce this Linux/Python 3.12 dependency setup in a fresh environment on the same platform, use [requirements-server-repro.lock.txt](requirements-server-repro.lock.txt). It pins the 57 relevant packages and their dependency versions used here, with server PyTorch 2.8.0 and the cu128 CUDA wheel. Install the matching PyTorch wheel first, followed by the other pinned versions:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-server-repro.lock.txt
python -m pip install -e '.[dev,baselines]'
```

[requirements-local-repro.lock.txt](requirements-local-repro.lock.txt) records 43 relevant package versions from the Windows CPU environment. For CPU, use the general installation procedure above or the corresponding local lock on the same platform. Do not mix these locks across platforms. Matching dependencies alone is insufficient to establish reproducibility without matching data/source snapshots and appropriate hardware.

`requirements-server.lock.txt` is a full observational `pip freeze` record of the server image, including conda build paths; **it is not directly installable as a requirements file**. To record your current relevant dependency closure, run `python scripts/environment_lock.py --output requirements-my-platform-repro.lock.txt`. This tool reads the current environment without installing or changing packages.

Run experiments on the data disk. Repository, data, log, checkpoint, and figure locations use relative paths. Never put SSH passwords, access tokens, or private keys in configurations, Git, or reports.

## 3. Download real data and freeze provenance

```bash
python -m rememtree.data --datasets etth1 exchange_rate illness weather --root data
python -m rememtree.data --datasets ecb_fx8 --root data
```

Optional extensions:

```bash
python -m rememtree.data --datasets etth2 electricity traffic --root data
```

`fred_fx8` is another optional extension, **not a prerequisite for reproducing the five formal datasets in this study**. The server's connections to the official FRED endpoint timed out, so this extension is absent from formal results. Run it only if attempting the extension separately:

```bash
python -m rememtree.data --datasets fred_fx8 --root data
```

Each dataset saves `data/<name>.csv` and `data/<name>.source.json`. The source record contains the download URL, retrieval time, CSV SHA256, date range, variable-column order, and pinned mirror revision. SHA256 is a content digest used to detect file changes; changed contents under the same filename are not silently reused. Repeated download commands reuse hash-verified files by default. `--refresh` explicitly retrieves new data and may produce a different snapshot.

Classic datasets come from a [pinned Hugging Face revision of Time-Series-Library](https://huggingface.co/datasets/thuml/Time-Series-Library/tree/ffdb671c1a34bbed9fa689dbc4bcbf1ac7c5ba4a). Historical sources and limitations are described in the [experiment plan](docs/EXPERIMENT_PLAN.md). Optional `fred_fx8` downloads eight foreign-exchange series from official FRED CSV endpoints, with default cutoff `2026-11-27`. Even a successfully retrieved snapshot is not necessarily unrevised, historically real-time-available data.

`ecb_fx8` uses official daily European Central Bank exchange rates. The retrieved fixed snapshot contains 6,887 observation days from `2000-01-03` to `2026-11-27`; actual hashes and variables are recorded in `.source.json`. Download success does not establish completion of model experiments. Completion records determine this extension suite's status.

`illness` is population-level public-health surveillance, not patient-level medical validation. The experiment plan describes a patient-level PhysioNet extension; unexecuted extensions are not presented as completed experiments. If `electricity` uses `max_channels: 16`, label results explicitly as a 16-channel subset and retain the actual column list.

See the [data-quality audit](reports/data_quality_audit.json) for a read-only inspection of the five original snapshots. Their original files contain no missing numerical values or infinities. Weather's training segment contains 81 exact `-9999` values, one duplicated timestamp, and one 100-minute interval; these records do not occur in validation or test. Available verifiable station documentation has not established the meaning of `-9999` in this snapshot, so the report retains that uncertainty about official semantics. Original-suite `weather` was fully evaluated and retained, but the `weather_clean` protocol supersedes it in the final main report. Original results remain a separate historical snapshot archive. These values affected the old training scale: old scores must not be called cleaned results, and old results must not be deleted to hide differences.

### 3.1 Weather-cleaning extension

The separate `weather_clean` dataset implements the user's explicit request: only exact `-9999` values become missing observations; no time rows are deleted and original data are not overwritten. The derived file retains all 52,696 rows, with all 81 missing coordinates in training. Scales are fitted only on genuinely observed training values. Inputs are forward-filled causally; supervision uses the original observation mask, and imputed values are not true labels. Validation/test truths in original units remain unchanged and must be fully observed. See [WEATHER_CLEAN_PROTOCOL.md](docs/WEATHER_CLEAN_PROTOCOL.md) for loss normalization, optimizer behavior on entirely unlabeled batches, file hashes, and theoretical scope.

```bash
python -m rememtree.data --datasets weather_clean --root data
python scripts/run_suite.py --config configs/weather_clean_suite.yaml --output results/weather_clean/main
python scripts/run_suite.py --config configs/weather_clean_baselines_suite.yaml --output results/weather_clean/baselines
python scripts/run_suite.py --config configs/weather_clean_full_basis_suite.yaml --output results/weather_clean/full_basis
python scripts/run_foundation_suite.py --config configs/weather_clean_foundation_suite.yaml --output results/weather_clean/foundation --dependency-root third_party/foundation-deps-linux
```

After the cleaned suites pass complete training and selection validation, controller selection, same-checkpoint execution ablations, and matched structural ablations also use cleaned sources, with separate output directories:

```bash
python scripts/run_control_selection.py --suite results/weather_clean/main --output results/weather_clean/control_main
python scripts/run_control_selection.py --suite results/weather_clean/full_basis --output results/weather_clean/control_full_basis
python scripts/run_ablations.py --suite results/weather_clean/main --output results/weather_clean/ablations
python scripts/run_matched_basis.py --suite results/weather_clean/full_basis --output results/weather_clean/matched_basis
```

Cleaned original ReMemTree runs on CPU and the five supervised baselines on GPU. Each still uses two first-seed learning-rate candidates, three training seeds, and 300 steps per training run, totaling 24 training runs. Cleaned FullBasis retains the original CPU four-candidate design; Chronos runs two fixed zero-shot protocols on GPU. Results are separate and do not overwrite old Weather. The commands' existence does not establish completion of these experiments. Device separation follows earlier debug-throughput checks without changing search rules. Disclose that old original Weather used GPU whereas cleaned original ReMemTree uses CPU.

Cleaning changes training means/standard deviations. Therefore, do not directly compute improvement percentages between old and new standardized MSE, mix them in one ranking, or count them as independent domain evidence. The cleaned main table compares methods within the cleaned protocol; the original snapshot remains historical. Old/new `raw_mse` comparisons require identical dates, target indices, column order, and truths in original units. Even then, differences combine cleaning, scale refitting, retraining, reselection, and device settings; they are not a causal experiment isolating cleaning alone.

If the final report root contains both old `weather` and new `weather_clean`, explicitly use `--exclude-datasets weather` for performance summaries, resource reports, and main figures. This changes only display scope, retaining source paths, exclusion counts, and the cleaning reason. It does not rewrite metrics or automatically select dataset versions by test scores:

```bash
python scripts/summarize_results.py --results results --output reports/final --comparison-scope forecast_task --exclude-datasets weather
python scripts/compare_execution_costs.py --results results --output reports/final_execution_costs --exclude-datasets weather
python -m rememtree.plots --results results --output figures/final --exclude-datasets weather --strict
```

The default exclusion list is empty, preserving previous behavior. Unknown dataset names cause an error to prevent silent omission from typos. `--exclusion-reason` records a more specific explicit protocol reason. Verification and cost summaries still audit excluded benchmark runs, and independent `verify_artifacts.py` continues to check the entire old archive. Original-snapshot reports remain separate. If the input root contains only `weather_clean`, do not pass the nonexistent `weather` exclusion.

## 4. From debug training to saving, reloading, and testing

Inspect [configs/debug.yaml](configs/debug.yaml) first. It trains for a small number of steps to check the complete path. `debug: true` enables gradient anomaly detection, finite-value checks, deterministic algorithms, and synchronized CUDA debugging. Full benchmarks may retain debug settings, with corresponding runtime overhead. `device: cuda` requires a working CUDA PyTorch installation; without a GPU, change it to `cpu` first.

```bash
python -m rememtree.train --config configs/debug.yaml --output results/debug/etth1_train
python -m rememtree.evaluate --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_adaptive --variant adaptive
python -m rememtree.evaluate --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_full --variant full_retain
python -m rememtree.evaluate --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_uniform8 --variant uniform_8
python -m rememtree.evaluate --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_base --variant base
python -m rememtree.evaluate --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_persistence --variant persistence
python -m rememtree.evaluate --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_persistence_raw --variant persistence_raw
```

Training first fits a ridge reference predictor on the training segment, then trains the nonlinear correction. It saves the best `checkpoint.pt` by validation error only, including model configuration and parameters, training configuration, data hashes, training scales, and optimizer state. After training, two new models are constructed from disk and their validation predictions must match bitwise, producing `reload_check.json`. In a separate invocation, `evaluate` loads the checkpoint again, resets states, and predicts the test segment chronologically. It does not substitute the final training step's in-memory weights for the selected checkpoint.

One actual local portability check has completed: a server-trained, validation-selected ETTh1 checkpoint was loaded on Windows and used with `full_retain` to predict all 3,480 test origins, then independently reloaded and repeated. The two Windows outputs were elementwise identical. Records are under `results/local_portability/etth1_full_retain`, with role `debug`, excluded from primary scores and extra-seed counts. This verifies complete local loading and repeat inference from that server checkpoint, not bitwise identity across arbitrary CPU/GPU combinations.

All output directories above must be distinct. Directories containing existing checkpoints or completed metrics refuse overwriting, preventing accidental loss of experiments. Use a new directory for another experiment. Tune on validation:

```bash
python -m rememtree.evaluate --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_validation --variant adaptive --split val
```

`--overrides` accepts configuration JSON, but only for predefined execution settings selected on validation. Do not keep changing parameters after viewing test scores and then claim an independent test. Main experiments manage these choices centrally through suite configurations to avoid command-string escaping mistakes and omissions.

### 4.1 Key configuration parameters

| Field | Meaning | Learned/fixed status |
|---|---|---|
| `lookback` | Historical length of each input window | Fixed hyperparameter, selected on validation |
| `horizon` | Interval `D` from current time to target time | Task definition |
| `feature_dim` | Shared encoded-feature dimension | Fixed capacity |
| `state_dim` | State-vector dimension per node | Fixed capacity |
| `kappa` | Norm bound on the state-mapping matrix, strictly between 0 and 1 | Fixed constraint constant |
| `alpha_min`, `alpha_max` | Allowed interval for layer update-time coefficients | Fixed bounds; coefficients inside them are learnable |
| `clip` | Coordinatewise clipping threshold after input/training-target standardization | Fixed boundedness parameter |
| `r_b`, `r_c` | Reference-output and total-correction amplitude budgets | Fixed constraints; `r_c <= clip + r_b` |
| `K` | Maximum simultaneously selected node count | Execution budget; must cover the longest ancestor chain |
| `W` | Maximum shared suffix length; replay candidates include powers of two and the maximum | Fixed capacity; actual length is selected by the controller |
| `H` | Number of prediction origins sharing one structural configuration | Block length; main implementation requires `H >= D` |
| `epoch_blocks` | Blocks between temporal-statistics restarts | Prespecified; cannot use future change counts |
| `eta`, `epsilon` | Controller learning rate and exploration probability | Defaults use known experimental length; may be selected on validation |
| `lambda_M`, `lambda_C` | Price per 8-byte storage unit per step and per declared computation unit | Definition of the cost objective; identical in comparisons |
| `burn_in`, `score_length` | State-building prefix and scored lengths in training subsequences | Training settings; prefix builds state without direct supervised loss |
| `steps`, `batch_size`, `lr`, `l2`, `ridge` | Gradient steps, batch size, learning rate, free-parameter regularization, and reference-fit regularization | Optimization settings |

See `ReMemTree` in [model.py](src/rememtree/model.py) for learnable network parameters. Tree directions, node IDs, output reconstruction, and amplitude bounds are not learned from test data. The online controller updates selection statistics, not these network parameters. Changes to `K/W/H` cannot bypass model shape, timing, or budget assertions.

## 5. Run the fixed real-data suites

The original suite configuration and archive identities are retained below. Their `weather` task is used only to reproduce historical original-snapshot results. The final main comparison uses separately trained `weather_clean` from Section 3.1; do not modify an original suite configuration and reuse its old registry.

```bash
python scripts/run_suite.py --config configs/suite.yaml --output results/main
python scripts/run_suite.py --config configs/ecb_suite.yaml --output results/ecb
```

The job list comes from [configs/suite.yaml](configs/suite.yaml). Read the configuration for training steps, seeds, horizons, controller settings, and comparators before running. Logs and `metrics.json` establish actual completion; a command's existence does not mean every job finished. See [RESULTS.md](RESULTS.md) for result summaries.

Each result has a `suite_role`: `debug` checks the pipeline, `benchmark` identifies main comparisons, `sensitivity` identifies hyperparameter sensitivity, and `ablation` identifies explicit component comparisons. Main comparison figures aggregate only `benchmark`, never treating tuning/debug outputs as extra random seeds. Duplicate results for the same data, task, method, and seed are not silently averaged; first distinguish their experiment identities.

After runs finish, generate artifact-audited CSVs and result tables. Default `matched_inputs` requires matching input windows, actual contexts, and clipping within a task. Explicit `forecast_task` is required to combine FullBasis settings with different clipping or Chronos's raw 512-step context in one performance table. Replace the directories below with actual suite outputs; the second root must contain the complete suites being compared:

```bash
python scripts/summarize_results.py --results results/main --output reports/raw_snapshot_main --comparison-scope forecast_task
python scripts/summarize_results.py --results results --output reports/final --comparison-scope forecast_task --exclude-datasets weather
```

The original main suite already contains fixed persistence predictors with actual context 1 and an unclipped original-unit reference. Its full historical report therefore requires explicit `forecast_task` even without FullBasis/Chronos; default `matched_inputs` correctly rejects their combination with multistep bounded neural inputs. Both scopes verify identical data hashes, variable order, split boundaries, training means/standard deviations, unclipped raw and standardized truths, prediction origins, target indices, and target dates. `forecast_task` relaxes only input-protocol matching. Reports disclose window, actual context, input/target clipping, structural basis, and zero-shot pretraining status. This is a **forecast-task performance comparison, not a causal conclusion isolating architecture**. Bounded `total_objective` values at different clips remain per-run audit values rather than cross-model aggregates in this scope; cost ratios require original adaptive execution and fully seed-matched controls sharing its checkpoint and configuration.

For complete resource comparisons of original and FullBasis `adaptive/adaptive_tuned`, use the dedicated report, pairing each with its own same-checkpoint `full_retain/uniform_4/uniform_16`:

```bash
python scripts/compare_execution_costs.py --results results --output reports/final_execution_costs --exclude-datasets weather
```

By default, the complete seed set `20261127 20261128 20261129` is required. Supply other prespecified sets explicitly via `--expected-seeds`. The program verifies actual predictions, identities, and bills file by file, exporting `execution_cost_pairs.csv`, `execution_cost_report.json`, and `EXECUTION_COSTS.md`. Missing seeds or cost evidence retain explicit reasons and prevent partial-seed group averages; different clips are not pooled. Execution-policy settings such as controller period and learning rate may differ, but data/labels, checkpoint, prices, and billing definitions must match. Bills are numerical proxies over the complete declared scope, not whole-machine hardware costs.

The original phase-one main suite compares two learning rates only on the first seed for each dataset/horizon/method and selects by bounded model-scale validation MSE. The first seed reuses the winning checkpoint; remaining seeds train independently with that learning rate. This is not independent retuning for every seed. Selection reports retain all candidates and the winner; test scores do not participate.

After each relevant suite finishes training, run the prespecified controller-validation selection and execution ablations. The FullBasis controller command first requires completion of the CPU FullBasis training shown later in this section. `--suite` points to original suite registries. Original Weather has complete historical evaluation; subsequent execution explicitly excludes it and adds corresponding experiments on the separate cleaned suite. Exclusion skips only that dataset's execution without changing original training registries, candidate selection, or existing artifacts:

```bash
python scripts/run_control_selection.py --suite results/main --output results/control_main --exclude-datasets weather
python scripts/run_control_selection.py --suite results/ecb --output results/control_ecb
python scripts/run_control_selection.py --suite results/full_basis_cpu --output results/control_full_basis --exclude-datasets weather
python scripts/run_ablations.py --suite results/main --output results/ablations_main --exclude-datasets weather
python scripts/run_ablations.py --suite results/ecb --output results/ablations_ecb
python scripts/run_suite.py --config configs/horizon_suite.yaml --output results/horizon
```

Controller candidates are the four combinations of statistics period `E ∈ {8,128}` and structural learning rate `eta ∈ {0.01,0.05}`, with exploration fixed at `0.1`. Selection uses only the complete numerical-proxy total objective on each task's first-seed validation set, then freezes the same setting for all test seeds. Results are separately named `adaptive_tuned`, retaining original `adaptive`. This adds controller-selection budget to ReMemTree while independent neural backbones still have two learning-rate candidates. Therefore, **total tuning budgets are not equal across methods**. Default fixed `E=8` repeatedly restarts the prior; the original bound does not automatically guarantee asymptotically sublinear complete cost.

Ablations share one checkpoint and compare adaptive execution, a fixed ancestor-closed resident subtree, full retention, uniform replay, and the uncorrected reference. These are execution-mechanism ablations, not retrained variants. The supplementary horizon configuration uses prespecified methods and seeds for ETTh1 `D=1/12`; actual completion still depends on result archives.

FullBasis's four bundled configurations and TimeMixer's two learning-rate candidates do not have equal search budgets. Windows, clip, initialization, capacity, validation scale, and controller settings may also differ. Training each for 300 steps does not establish equal total compute. See the [experimental-fairness review](docs/EXPERIMENT_PLAN.md) for the budget table, three-seed statistical limitations, and allowable conclusions. The five phase-one tasks are ETTh1, Exchange Rate, ILI, weather_clean, and ECB FX8, covering four broad domains. Original Weather is not an additional sixth task. Supervised models retrain separately for each dataset, rather than transferring one shared model zero-shot across domains.

Formal FullBasis now uses [configs/full_basis_cpu_suite.yaml](configs/full_basis_cpu_suite.yaml), training independently from scratch under `results/full_basis_cpu`. It retains the original GPU configuration's four candidates, 300 steps, and validation-selection rule, changing only device and administrative name:

```bash
python scripts/run_suite.py --config configs/full_basis_cpu_suite.yaml --output results/full_basis_cpu --stage train
python scripts/run_suite.py --config configs/full_basis_cpu_suite.yaml --output results/full_basis_cpu --stage evaluate --exclude-evaluation-datasets weather
```

This device change was based only on debug-enabled throughput checks, not test errors. Incomplete old GPU trials are retained in `results/full_basis` and marked by `suite_superseded.json`; do not mix them with formal CPU runs or count them as extra seeds. Original main-suite and TimeMixer GPU runs retain their own identities. Explain training runtimes together with hardware and debug settings; they do not directly establish a model speed advantage.

To compare the complete and original contrast bases under identical selected training settings, run a separate matched structural ablation. It copies the first-seed validation-selected FullBasis settings, changes only the basis definition, and retrains from scratch with role `ablation`. Do not mix it with same-checkpoint execution ablations:

```bash
python scripts/run_matched_basis.py --suite results/full_basis_cpu --output results/matched_basis
```

This command is the structural ablation for the original five-task CPU suite. Any original `weather` result is archived only, outside the final main comparison. Run the cleaned version separately with `--suite results/weather_clean/full_basis --output results/weather_clean/matched_basis`; do not borrow old Weather selection records. Source training and selection artifacts must pass complete verification first, but source test scores need not be viewed. Node count, depth, and amplitude normalization change with the basis, so this does not isolate a single mean parameter. See [MATCHED_BASIS_ABLATION.md](docs/MATCHED_BASIS_ABLATION.md) for limitations and pairing fields.

A formal paper should use at least three, preferably five independent seeds per task, paired at identical time indices. Result reports explicitly state completed seed counts, search budgets, and data coverage without preclaiming large-scale validation. Save a new configuration version for additional experiments and retain old result identities and logs.

## 6. Representative forecasting baselines

Fetch the pinned upstream source first:

```bash
python scripts/fetch_baselines.py
python -m rememtree.baselines --config configs/debug.yaml --baseline DLinear --output results/debug/dlinear_train
python -m rememtree.baselines --config configs/debug.yaml --baseline PatchTST --output results/debug/patchtst_train
python -m rememtree.evaluate_baseline --checkpoint results/debug/dlinear_train/checkpoint.pt --output results/debug/dlinear_test --split test
```

Other supported names are `iTransformer`, `TSMixer`, `TimesNet`, and `TimeMixer`. The training entry point saves checkpoints and reload checks; `run_suite.py` handles baseline testing and main comparisons. Source is kept in the Git-excluded `third_party/Time-Series-Library/`, preserving upstream licenses and verifying the complete Python file set and hashes. The pinned commit is `4e938a1767106324dd753b2a44832bf870a0252e`.

Adapters use upstream networks rather than relabeling locally simplified networks with paper names. However, preprocessing, the direct-horizon task, small hyperparameter settings, and training budgets are this repository's common protocol, **not a reproduction of every original-paper benchmark**. TSMixer uses TSLib's implementation, not Google's original-author repository. Upstream TimesNet frequency selection depends on batch statistics, so testing handles one origin at a time to avoid borrowing future-origin windows. Equal training steps also do not establish equal total training samples or FLOPs; parameter counts, sample counts, and time are recorded separately.

**TimeMixer** uses the same pinned TSLib source, with upstream-supported `moving_avg` decomposition and `avg` downsampling, without modifying the upstream network. Three downsampling layers of window 2 map 32 observations into scales 32/16/8/4. `channel_independence=1` applies the same temporal mixing network separately to variables; `use_norm=1` computes each sample's normalization statistics only from its current input window. DFT decomposition is disabled because this fixed source's threshold depends on other origins in the batch. Its `conv` downsampling is also disabled because that branch creates unregistered convolution weights anew on every forward pass, so the saved checkpoint cannot determine them. These native settings do not reproduce the paper's entire training protocol. Consult the [paper](https://arxiv.org/abs/2405.14616) and [pinned source](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/TimeMixer.py).

```bash
python -m pytest tests/test_timemixer.py -q
python scripts/run_suite.py --config configs/timemixer_suite.yaml --output results/timemixer --stage train
python scripts/run_suite.py --config configs/timemixer_suite.yaml --output results/timemixer --stage evaluate --exclude-evaluation-datasets weather
```

This original supplementary suite covers ETTh1, Exchange Rate, ILI, original Weather, and ECB FX8, with three seeds, two first-seed learning-rate candidates, and 300 steps per training run. The final weather comparison uses separately trained TimeMixer from `configs/weather_clean_baselines_suite.yaml`; original Weather records are archival and cannot be mixed with cleaned results. Validation selects the learning rate, then the remaining seeds use it; original suite configurations and results are retained. Forward/backward, batch-origin isolation, and checkpoint-reload unit checks use explicitly labeled synthetic test data. **They do not establish completion of real-data TimeMixer results**; actual training/testing status comes from suite logs, reload evidence, and [RESULTS.md](RESULTS.md).

PADRE, AURA, and related methods appear in the [full literature comparison plan](docs/RELATED_BASELINES.md). Unsupported methods are not treated as executed. Closest-neighbor adapters require independent verification; ordinary SGD is not a substitute for these methods.

Official Chronos-2 has a separate pinned-weight zero-shot comparison, retaining `Chronos2ZS_matched32` and `Chronos2ZS_native_raw512` as distinct names. The latter receives longer raw context without external clipping. Both use a fixed median point prediction, not a claimed MSE-optimal conditional mean. External pretraining budget differs from 300 task-training steps, and sequence-level data contamination has not been ruled out. Separate dependencies, asset verification, single-run entry points, and added suite orchestration are documented in [FOUNDATION.md](docs/FOUNDATION.md). An available entry point is not evidence that both protocols' real-data results have finished.

After installing the isolated Linux dependencies described there, the current orchestration saves four non-weather tasks separately from the cleaned task. The following runs four datasets × two protocols; the cleaned configuration in Section 3.1 runs another two, still totaling five tasks and ten inference jobs. There is only one inference seed, with no fictitious training repetitions:

```bash
python scripts/run_foundation_suite.py --config configs/foundation_nonweather_suite.yaml --output results/foundation_nonweather --dependency-root third_party/foundation-deps-linux
```

The original five-task design in `configs/foundation_suite.yaml` remains for provenance, with original Weather superseded by cleaning. Repeated evaluation of the same non-weather task is not an extra random seed. Do not point different configurations at an output registry already bound to another configuration.

## 7. Training loss, evaluation scales, and resource accounts

The formula below is the original `training_loss=mse` objective for samples with every target coordinate actually observed. Missing `weather_clean` coordinates do not contribute supervision; observed-coordinate normalization and entirely unlabeled-batch rules appear in Section 3.1 and the [cleaning protocol](docs/WEATHER_CLEAN_PROTOCOL.md). `p` is the number of target variables; `y` is the training target after standardization, clipping, and division by `sqrt(p)`; `ŷ` is the prediction on the same scale; and `θ` contains the regularized free network parameters. For complete targets, training minimizes

\[
\mathcal L_{\mathrm{train}}=\operatorname{mean}_{\mathrm{batch,time}}\!\left[\sum_{j=1}^{p}(\hat y_j-y_j)^2\right]+\lambda_2\|\theta\|_2^2.
\]

`j` indexes variable coordinates; `λ₂` corresponds to configuration `l2`. Averaging covers only scored subsequence positions and batch samples. The reference ridge is fitted separately on training data first, then frozen. `train_loss` is the summed squared error plus regularization above, whereas `train_mse` is coordinatewise mean squared error. Their normalization and numerical scale differ; do not compare their numeric values as if they were the same loss. Independent upstream baselines use an explicitly recorded coordinatewise MSE training criterion.

Phase three also permits `training_loss=mixed_mse_mae`: each squared residual term is replaced with `0.8 e^2 + 0.2 (sqrt(e^2 + 0.01^2) - 0.01)`, where `e` is prediction minus target in bounded model units. The same missing-target mask and regularization apply; `train_mse` still records squared error. `validation_minimax_mse_mae` selects checkpoints by the larger of validation MSE/source MSE and validation MAE/source MAE. The source denominators are fixed before new training. After checkpoint selection, the four candidates are compared against this round's candidate 0: both validation metrics must be nonworse, and the maximum relative MSE/MAE breaks the remaining ranking; otherwise candidate 0 is retained. This offline objective does not replace the online controller's squared-loss feedback. See the [phase-three protocol](docs/DATASET_REFINEMENT_PROTOCOL.md) and [derivation](docs/REFERENCE_OBJECTIVE_RATIONALE.md).

| Field | Correct interpretation |
|---|---|
| `metrics.mse`, `metrics.mae` | Primary test error against standardized but **unclipped true labels**, with predictions mapped back to the standardized scale |
| `metrics.raw_mse`, `metrics.raw_mae` | Error against unclipped original truths; aggregation across variables with different units requires caution |
| `metrics.model_mse`, `metrics.model_sse_sum` | Coordinatewise MSE and total SSE on the bounded model scale, used for theory and cost objectives |
| `predictions.y_true/y_pred` | Standardized scale matching primary test metrics |
| `predictions.model_y_true/model_y_pred` | Theoretical bounded scale |
| `predictions.raw_y_true/raw_y_pred` | Original-unit scale |
| `trace.loss` | Bounded vector SSE used by the control account |
| `trace.standardized_loss` | Per-origin coordinatewise MSE on the primary metric scale |

`persistence` repeats the last observation after bounded preprocessing; `persistence_raw` repeats the unclipped last raw observation. Both actually read only the current 1 observation, without needing the checkpoint's 32/64-step training window. Reports distinguish source `lookback` from actual `context_length=1`, use `input_clip=None` for the raw version, and label fixed-rule selection as `none_fixed_rule`. `persistence_raw` and `FullBasis/persistence_raw` are two provenance labels for the same fixed rule, not two independent methods or independent training repetitions simply because source checkpoint seeds differ. Financial comparisons especially should report both bounded and raw persistence. `clipping_fraction` reports the fraction of clipped data; do not report only favorable errors on clipped labels. Unclipped external references do not automatically inherit the bounded model's theoretical assumptions.

In the resource objective, `M_t` is billed numerical payload at time `t`, measured in 8-byte units; `C_t` is the declared scalar-operation proxy at that time. Neither is measured whole-machine RAM or actual hardware FLOPs. The total objective is

\[
\sum_t\|\hat y_t-y_t\|_2^2+\lambda_M\sum_t M_t+\lambda_C\sum_t C_t+\text{initialization and cleanup costs}.
\]

`λ_M/λ_C` are the configured storage/computation unit prices. The account includes shared weights, feature buffers, states, controller statistics, dynamic-programming workspace, pending-feedback archives, update/readout/deletion work, initialization, and final-feedback cleanup. `node_resource_cost` contains only node-related costs. Total-cost comparisons require `resource_cost` and `total_objective`, not node costs alone. Full retention is not charged for a controller it does not need.

Actual buffer capacity is `effective_buffer_W`; `requested_config_W` is the requested configuration's maximum candidate length. `uniform_4` stores only 4 features and `uniform_16` only 16; full/fixed retention needs only 1. Do not impose the adaptive maximum buffer on baselines that do not need it to manufacture savings.

Also recorded are peak process resident memory `peak_process_rss_bytes`, actual wall-clock time, controller time, and log-writing time. Python objects, library workspace, and research-evaluation arrays differ from theoretical payload and are reported separately. Offline diagnostics' full-history shadow states and counterfactual replays also receive separate accounting; they are not free online prediction steps.

Shared and controller initialization work proxies are charged separately. Checkpoint disk-loading time and bytes are reported separately because disk I/O is not calibrated to the same scalar price. Upstream backbones without a consistent complete charging kernel have null `resource_cost`, not zero. Cost-frontier figures explicitly omit those methods while accuracy comparisons retain their actual results.

### 7.1 CPU/GPU training-speed comparison

Earlier concurrent speed probes used for device selection are not fair hardware benchmarks. After all formal experiments finish, use one fixed small ETTh1 FullBasis configuration to compare CPU/CUDA and debug on/off sequentially, with three repetitions each:

```bash
python scripts/profile_training_device.py --data-root data --output results/device_profile --steps 20 --repeats 3
```

Results go to `results/device_profile/profile_summary.json` and `profile_runs.csv`, retaining every configuration, log, checkpoint, and validation-reload record. The primary timing covers the entire fresh-process workflow; auxiliary training-step intervals are not GPU kernel times. The current online memory executor uses NumPy CPU, so this comparison cannot show that a GPU version would be slower or establish general energy, memory, or total-resource advantages. See [device-timing documentation](docs/TRAINING_DEVICE_PROFILE.md) for scope, occupancy checks, and debug definitions.

## 8. Numerical theory diagnostics and 50 figure types

Add diagnostics to a completed prediction directory to associate figures with the same checkpoint and data:

```bash
python -m rememtree.diagnostics --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_adaptive --split test --sample-origins 12
python -m rememtree.plots --results results --output figures --exclude-datasets weather --strict
python -m rememtree.plots --results results --output figures_selected --only F11 F26 F37 F47 F48 F49 F50 --exclude-datasets weather --strict
```

Diagnostics produce `theory_checks.csv`, `contraction_checks.csv`, `basis_checks.json`, and `diagnostics_summary.json`. Checks cover fixed-direction orthogonality and zero-sum structure, one-step contraction under common inputs, suffix-recovery state error, readout error, and mathematical bounds on loss changes from altering one node. Checkpoints in time are selected uniformly, not by outcomes. Mathematical bounds assume real arithmetic; floating-point checks use explicit tolerances. Computer certification with interval arithmetic is not implemented.

The full catalog is [FIGURE_CATALOG.md](docs/FIGURE_CATALOG.md). These 50 types are not the same line chart recolored. They include task-error maps, matched rankings, seed distributions, horizon responses, error–cost frontiers, optimization trajectories, residual correlations/spectra, paired temporal-block bootstrap, delayed-execution resource trajectories, node-residency/replay heatmaps, mode transitions, and recovery-error/contraction-bound checks. F49 checks the common-direction error lower bound that fixed zero-sum corrections cannot change. After strict pairing and bill verification, F50 shows price break-even regions for realized action trajectories relative to full retention/uniform replay.

F49's architectural lower bound is not an accuracy-success guarantee. F50 only reprices saved actual action trajectories. Rerunning the controller under new prices may select different actions, so the figure is not an experiment on those new policies. Both explicitly skip generation when required evidence is absent.

Each figure produces PNG and PDF files. `figures/figure_manifest.json` records input paths, SHA256 hashes, data-selection rules, interpretive limitations, and generation status; `figures/INDEX.md` is the entry point. Missing required experiments cause an explicit skip with a reason, never fabricated data. **Having 50 plotting functions does not establish that 50 types of real-result figures have been generated**; the manifest determines actual counts.

Default representative-run selection prefers benchmark ReMemTree runs, then sorts by path; it never selects the prettiest example by test score. Temporal-block bootstrap intervals are empirical stability analyses conditional on fixed trained models, not guaranteed coverage for arbitrary nonstationary processes. Missing evidence is not an excuse to hide failures; real unfavorable results must remain available.

## 9. File layout and verification

```text
configs/                  Fixed training and suite configurations
src/rememtree/
  data.py                 Pinned sources, temporal splits, training scales, valid targets
  tree.py                 Balanced Haar directions and fast projection/reconstruction
  model.py                Shared supervised model, constrained parameters, NumPy export
  executor.py             Actual deletion, residency, temporary suffix recovery, work counts
  controller.py           Tree-budget distributions, sampling, delayed statistics, temporal weighting
  train.py                Supervised training, validation selection, checkpoint save/reload
  evaluate.py             Causal testing, original-prediction audits, full cost/prediction archives
  baselines.py            Common-task adapters for pinned upstream source
  diagnostics.py          Numerical theory checks separate from prediction
  plots.py                50 evidence-driven scientific figure types
scripts/                  Upstream retrieval, suite execution, and reporting tools
tests/                    Model, executor, controller, data, and adapter checks
docs/                     Experiment plan, literature, figure catalog, controller audit
data/                     Local real data and provenance files, excluded from Git
third_party/              Pinned upstream source and licenses, excluded from Git
results/                  Training, predictions, statistics, logs, models, and diagnostics
figures/                  Actual result figures and provenance manifests
```

A training run should contain at least `config.json`, `data_manifest.json`, `environment.json`, `train_log.csv`, `training_summary.json`, `checkpoint.pt`, and `reload_check.json`. A completed online evaluation should contain `metrics.json`, `predictions.npz`, `trace.csv`, `selected.csv`, `feedback.csv`, and related files. Independent backbones do not fabricate nonexistent node-control files. Suite logs retain standard output and exceptions; a directory's existence alone does not establish experimental success.

Training-directory `reload_check.json` verifies reloaded validation predictions. The same filename in a ReMemTree evaluation directory verifies actual test predictions from a newly loaded instance. Independent upstream baselines' actual test-reload evidence is `evaluation_reload_check.json`; their `reload_check.json` is a copy of training-validation evidence. Inspect `verified_on`/`split` rather than calling a validation reload a test reload.

Git stores code, configurations, documentation, and aggregate reports. Large raw data, checkpoints, full prediction archives, raw run logs, and figures are excluded by default but retained locally and on the server. After cloning, redownload from recorded sources and retrain from configurations, or obtain original run artifacts from an explicitly provided result archive. Cloning Git history does not automatically supply trained weights or all training logs. Preserve four identities for reproduction: current commit, environment versions, data digests, and upstream commit.

Do not rewrite absolute paths inside original JSON after downloading server artifacts. Supply prefix mappings as described in [ARTIFACT_MIGRATION.md](docs/ARTIFACT_MIGRATION.md). `REMEMTREE_ARTIFACT_PATH_MAP` lets verification, performance summaries, and resource reports inherit the same mapping while requiring local source-CSV and checkpoint hash checks. For sealed archives, use the read-only audit procedure described there; run report-writing CLI commands only on a working copy.

## 10. Guarantees and claims requiring evidence

The code requires causal inputs, fixed training scales, labels contained within splits, no background updates of deleted states, no replacement of original predictions by recomputation, archived original sampling probabilities, and legal budgets/ancestor closure. Tests enumerate small trees to check dynamic programming and marginals, and compare the supervised model numerically with its frozen executor. See [controller_audit.md](docs/controller_audit.md) for additional controller correspondences.

These checks do not imply better accuracy or lower cost on arbitrary data, or automatic verification of a complete statistical theorem by one experiment. Controller overhead can exceed savings in low-dimensional forecasting. Fixed variable order and the original contrast version's zero-sum corrections can limit expressiveness. Extreme drift and long delays can reduce the value of past feedback. Only disclosure of actual errors, complete costs, uncertainty analyses, and failures supports statements about particular tasks and price ranges where the model outperforms full retention or uniform replay.

Further research design and nearest-neighbor positioning: [complete experiment plan](docs/EXPERIMENT_PLAN.md), [method sources and comparison boundaries](docs/RELATED_BASELINES.md), and [figure catalog](docs/FIGURE_CATALOG.md).

Equation-to-code correspondence and original derivation sources: [MODEL_IMPLEMENTATION.md](docs/MODEL_IMPLEMENTATION.md), [unchanged theoretical source](docs/theory_source/README.md).

Local/server operations, archiving, and recovery: [OPERATIONS.md](docs/OPERATIONS.md). Independent review: [REVIEW_NOTES.md](docs/REVIEW_NOTES.md). After generating formal figures, run `python scripts/build_gallery.py --figures figures`, then open `figures/gallery.html` offline to browse all PNG/PDF files.

Historical experimental audits must use the matching frozen tag and original source/artifact hashes. These current English guides improve accessibility without modifying historical experimental artifacts, protocols, or their recorded identities.
