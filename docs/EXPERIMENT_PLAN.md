# ReMemTree Experiment Plan and Decision Criteria

Plan date: 2026-11-28. This document records experimental designs fixed in stages and their interpretation boundaries. **It is not a table of completed results and does not imply preregistration on a public platform.** The original suite, user-requested TimeMixer addition, FullBasis, and official foundation model retain separate configuration identities. Later designs must not be presented as experiments that were identical from the outset. Executed experiments are established by `results/**/metrics.json`, original predictions, run logs, and summary reports. Listing a dataset or baseline here does not mean it has been downloaded, adapted, or successfully run. This fairness review read only source code, configurations, and protocol documents, not actual test scores.

## 1. What is being tested

The model learns shared encoding, memory-write, and readout parameters through offline supervised training; parameters are frozen at deployment. Each new observation updates currently selected memory states, while mature delayed feedback updates structural-control statistics. The research question is “how to execute fixed recoverable forecasting memories under a budget.” It must not be described as an implementation of continual online gradient training, arbitrary MoE, or an unconstrained general-purpose foundation model.

| Research question | Falsifiable prediction | Negative results that must be shown |
|---|---|---|
| H1: Recovery is task-related | For the same frozen model, some nodes can approximate full-history states with short replay; selective residency/replay can improve the total objective over some resource-price regions | Slow contraction or an insufficient shared buffer may cause excessive recovery error and recomputation cost |
| H2: Structure needs selection | The importance of forecast directions varies over real time, so permanently retaining the same small tree may be insufficient | If the selector does not beat a fixed small tree, report that the controller provided no benefit |
| H3: Complete accounting is necessary | Counting node states alone overstates savings; including the controller and archives narrows the feasible region | Controller time/memory may dominate the system, especially on small forecasting tasks |
| H4: Delayed auditing is effective but costly | Archiving original probabilities and respecting feedback timing enables leakage-free learning; sampling reduces archive size but increases estimation variability | Greater delay, low exploration probability, and few blocks may substantially impair control |
| H5: Applicability across domains | The same algorithm and a set of search rules specified in advance can run in finance, public health, industry, weather, and other domains | Winning in every domain is not required; separate training across domains is not zero-shot generalization |

Forecast accuracy, theoretical correctness, and actual resource benefits are distinct questions. Figures can check whether code satisfies theorem assumptions; they cannot replace proofs. A mathematically permitted worst-case bound does not guarantee an advantage on real data.

## 2. Task definition and strict temporal protocol

At each forecast origin `t`, the input contains only an observation window ending at `t`. The true label is the multivariate vector at the single future time `t + D`. `D` is the lead, **not an automatic request to output all D future times**. An experiment with a different lead should train/select its corresponding task separately. Direct single-target results must not be placed directly into a multistep-trajectory benchmark table.

1. Set chronological training, validation, and test boundaries before constructing valid samples. No training target may cross the training boundary, and no validation target may cross the validation boundary.
2. Estimate normalization means, scales, missing-value initial constants, and any ordering rules using training data only. Bidirectional interpolation, backward filling, or scale estimation from the whole test segment is prohibited.
3. In the main version, each segment independently initializes memory, shared buffers, controllers, and pending-feedback archives to zero. Whether a raw input window may extend into the previous segment must be explicit in the config. This repository's main protocol uses independent segments and zero-padding; it must not be mixed with warm-start baselines without disclosure.
4. Labels are unavailable when constructing inputs and issuing predictions. Once mature, labels may affect only predictions not yet issued. Structure stays fixed within a block; feedback is submitted once resource counts for the whole block are complete.
5. Two interleaved feedback lanes duplicate only control statistics, not two sets of physical node states. The main version with `H >= D` uses two lanes; each lane's period is measured in its own local block count.
6. Deleted states must not be updated in the background. Recovery directly processes a suffix of encoded features actually present in the buffer, in chronological order from zero. The current feature must not be consumed twice.
7. Full evaluation logs must remain separate from the controller's sampled supervision archive. The former support research auditing and are not free training information for the controller; their disk-write time, buffers, and file bytes should be reported separately.

**Scale conventions:** training vector SSE sums squared differences over all components of each target vector; coordinate MSE additionally divides by the number of variables. Regularization in training loss cannot be directly subtracted from validation MSE. Main `metrics.json` fields `mse/mae` compare against **standardized but unclipped ground truth**. `model_mse/model_sse` compare against bounded model-scale targets and use the theoretical loss convention; `raw_mse/raw_mae` compare against unclipped raw targets. In `predictions.npz`, `y_true/y_pred/baseline/persistence` use the standardized forecasting scale, `model_y_true/model_y_pred` use the bounded model scale, and `raw_y_true/raw_y_pred` use original units. `trace.loss` is bounded vector SSE for control and must not be confused with main-result MSE. Also report clipping fractions and quantile errors. Summing raw squared errors for variables with different units may lack a domain interpretation; report per-variable errors separately.

## 3. Dataset matrix: reproducible classics, updated snapshots, and clinical extensions

### 3.1 Initial real-data suite

| Data | Domain and purpose | Basic task | Interpretation boundary |
|---|---|---|---|
| ETTh1 / ETTh2 | Industrial transformer load and oil temperature | Small multivariate hourly forecasts; check balanced-tree implementation when dimension is not a power of 2 | Classic benchmarks, not newly collected data |
| Exchange Rate | Financial exchange rates | Forecast 8 historical exchange-rate variables; test small gains in highly persistent series | Retain a persistence baseline; error reductions are not investment returns |
| ILI / national illness | Public-health surveillance | Weekly multivariate disease-related indicator forecasts | Population surveillance, not patient-level clinical diagnosis validation |
| Weather / `weather_clean` | Meteorology | Original snapshot and user-requested missing-value version of the same 10-minute series | Final main comparisons use only `weather_clean`; original `weather` is historical only. Scales differ, so do not mix rankings or count them as two independent tasks |
| Electricity | Electricity demand | Hourly multiclient load forecasts with greater dimensional/resource pressure | If only the first 16 channels are used, name it `electricity16` and record the channel list; do not present it as a full-data result |
| Traffic | Road occupancy | High-dimensional cross-sensor forecasts and controller scaling measurements | Report full-data runs separately from any channel subsets |
| `fred_fx8` | Recent official foreign-exchange snapshot | 8 FRED daily exchange-rate series through a fixed cutoff date | Preserve `retrieved_utc`, cutoff date, source URL, and SHA256; a snapshot is not a historical real-time vintage |
| `ecb_fx8` | Recent official foreign-exchange snapshot | Daily reference rates for 8 currencies per 1 euro | 6,887 observed days from 2000-01-03 through 2026-11-27 have been obtained; these are price levels, not returns; weekends are not inserted |

The ETT authors' repository specifies historical periods and variable sources: [ETDataset](https://github.com/zhouhaoyi/ETDataset). The authors maintain classic Exchange Rate, Electricity, Traffic, Solar, and related datasets in [LSTNet data](https://github.com/laiguokun/multivariate-time-series-data). Common datasets and scripts for multiple models are available from [TSLib](https://github.com/thuml/Time-Series-Library). When downloading through a pinned Hugging Face revision mirror, preserve both the mirror revision and original-source description.

CDC ILINet monitors outpatient influenza-like illness; these indicators must not be equated with laboratory-confirmed disease or individual patient outcomes: [CDC surveillance overview](https://www.cdc.gov/fluview/overview/). A recent FRED snapshot is an additional experiment, not the latest version of the old Exchange Rate dataset. FRED provides separate resources for macroeconomic database revisions and vintages: [FRED-MD / FRED-QD](https://www.stlouisfed.org/research/economists/mccracken/fred-databases).

The ECB extension uses the historical ZIP from the [European Central Bank's official reference exchange rates](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/html/index.en.html), preserving hashes for the original ZIP, member CSV, and derived table. All eight variables share the EUR reference, so their correlations are affected by a common quote currency. They must not be described as eight independent asset-return series. This extension uses a separate `ecb_suite.yaml`; the main suite's configuration must not be silently changed after execution begins. Report download completion separately from training/test completion.

**Accurate coverage count:** the final main-comparison list contains five tasks: ETTh1, Exchange Rate, ILI, `weather_clean`, and ECB FX8. The cleaned version replaces Weather in the original design, with the old snapshot retained only historically. These span four broad application domains: industry, finance, public health, and meteorology. Two foreign-exchange datasets do not constitute two independent domains, and their rankings should not be treated as five independent domain samples. ReMemTree, FullBasis, and supervised baselines train separately on each dataset. Running and reproducing results across datasets is not an experiment in zero-shot transfer of one fixed model from finance to medicine.

### 3.2 User-requested Weather revision and final presentation scope

The user explicitly requested ignoring the 81 exact `-9999` values in original Weather. This revision follows data-quality facts and the user's request, not any test scores. Original main-suite Weather was fully evaluated; its CSV, training runs, predictions, and logs remain unchanged. Final main tables and figures use separate `weather_clean` results without renaming or deleting old results. Full rules, real-data summaries, and four separate configurations are in [WEATHER_CLEAN_PROTOCOL.md](WEATHER_CLEAN_PROTOCOL.md).

Cleaning marks only exact `-9999` values as missing while preserving every time row, column order, and other value. Training scales are fitted only to valid training observations. Inputs are causally forward-filled; supervision excludes originally missing coordinates, with the label mask aligned to target `t+D`. All 81 missing coordinates occur in training; validation/test ground truth in original units is unchanged. The loader explicitly rejects missing cleaned-version validation/test labels. This training-mask extension is not presented as a new system theorem under arbitrary missing feedback.

Cleaned original ReMemTree uses CPU, while DLinear, PatchTST, iTransformer, TSMixer, and TimeMixer use GPU. Each retains two learning rates, three seeds, and 300 steps per run, totaling 24 actual training runs. FullBasis adds 6 CPU training runs under four candidates, and neither Chronos protocol performs task training. These counts follow the frozen rules; they do not prove completion. The difference between GPU for original ReMemTree on old Weather and CPU on cleaned Weather must be disclosed. The old/new change jointly includes scales, supervision, retraining, and device, so it is not a causal ablation isolating cleaning.

Because training means/standard deviations change, standardized MSE for original `weather` and `weather_clean` is on different scales. Do not directly compute improvement percentages between them. A separate original-unit error comparison is allowed only with exactly paired dates, column order, and unclipped original-unit ground truth, and must disclose the multiple changes. Main conclusions come from model comparisons within the cleaned protocol.

When a summary root contains old Weather archives, performance tables, resource tables, and main figures explicitly use `--exclude-datasets weather`, recording the excluded name, source paths/hashes, counts, and user-requested revision rationale. The default still excludes nothing; unknown exclusion names are errors. A root containing only the cleaned version needs no such argument. `verify_artifacts.py` still checks all old artifacts. Report filtering must not hide damaged archives or rewrite metrics.

### 3.3 External extensions for a full paper

- **Clinical: PhysioNet/CinC 2019.** Use public hospital A/B patient trajectories to forecast continuous vital signs, split training/validation by patient, and use hospitals for an additional external test. Reset every state at each patient's start. Do not concatenate different patients into one continuous physiological trajectory. This is a newly defined vital-sign regression task, not a reproduction of the original sepsis-classification leaderboard. [Official data and original task](https://physionet.org/content/challenge-2019/1.0.0/)
- **Missing clinical labels.** The current orthogonal squared-loss decomposition assumes complete target vectors. Do not apply a coordinate-masked loss and still claim the same theorem: masking changes the inner product and generally reintroduces cross-direction terms. First use a cohort experiment specified in advance with a small number of continuous vital signs and fully observed target vectors, reporting retention fractions and missingness-selection bias. Inputs may use causal forward filling and availability features, but that is an explicitly named extension. Every change requires corresponding tests and theoretical scope limits.
- **Broader task collection: GIFT-Eval.** Use subsets specified in advance from traffic, energy, natural environments, retail, and other domains. Native evaluation uses different horizon/window protocols; adapted single-target results cannot be presented as full leaderboard scores. Pretrained foundation models must disclose pretraining overlap and adaptation. [Official GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval)
- **Updated weather stream: pinned official Jena snapshot.** Freeze downloads for specified years, preserve sources and file hashes, and test temporal extrapolation on separate future years. Do not conflate this extension with the common Weather CSV. [Official weather data](https://www.bgc-jena.mpg.de/wetter/weather_data.html)

Extended datasets enter a “completed experiments” table only after licensing, label handling, actual execution, and auditing are complete.

## 4. Comparison groups and fairness

### A. Identical forecasting parameters, different execution modes: same-checkpoint mechanism comparisons

All groups load the same frozen parameters from the same selected checkpoint and use identical data, segments, output directions, and initial states.

1. `reference`: the trained linear reference forecaster alone.
2. `persistence`: use the last observed vector directly as the future forecast; especially indispensable in finance.
3. `full_resident`: retain all nodes, updating each new feature exactly once. This group does not need the full controller, so its cost must not be artificially added.
4. `uniform_replay_w`: fix the same valid node tree and replay the same length `w` from zero at each origin, running multiple `w` values. Do not allow free shadow states.
5. `fixed_subtree_resident`: fix an ancestor-closed budget tree to test the explanation that fewer nodes were already sufficient.
6. `ReMemTree`: full PTW + tree-budget dynamic programming + exploration + delayed auditing + actual deletion and recovery.

Same-tree comparisons and all-node comparisons answer different questions and should be labeled separately. Total-cost comparisons charge each method for its actual required buffers, archives, selection computation, and workspace. They must not merely subtract two nominal upper bounds.

### B. Independently trained forecasting baselines

The currently frozen independent supervised comparisons are DLinear (2023), PatchTST (2023), iTransformer (2024), TSMixer (2023), and the user-requested TimeMixer (2024). TimesNet (2023) has an adapter, but that alone does not make it an executed method in the current formal suite. A full paper may add it, N-HiTS (2022 preprint, AAAI 2023), or TFT (2021). Use authors' implementations or explicitly label simplified versions, pinning upstream commits, trainable parameter counts, and tuning budgets. **Compact adapters must not appear in results under only the original paper's model name**; otherwise model differences cannot be distinguished from inadequate adaptation. See `RELATED_BASELINES.md` for sources.

### C. Closest online-adaptation methods

PADRE, AURA, PROCEED, and similar methods should undergo audited official-implementation adaptation in a second stage. AURA's originally reported tasks do not use this time-series regression protocol; transfer requires separate validation. Ordinary online SGD must not be substituted and labeled AURA. Methods allowed to update weights online may be compared with frozen-weight ReMemTree, but all online backward passes, optimizer states, label queues, and pretraining/adaptation costs must be reported. Without successful execution, retain “not executed” rather than filling in estimated scores.

### D. Official pretrained Chronos-2: two distinct input protocols

Original `configs/foundation_suite.yaml` fixes a five-task design and is retained for traceability. After the user-requested cleaning revision, formal execution uses the four non-weather tasks in `configs/foundation_nonweather_suite.yaml` and the cleaned-weather task in `configs/weather_clean_foundation_suite.yaml`. The total remains five tasks with `D=4` and one identifying seed `20261127`. Each task runs both `Chronos2ZS_matched32` and `Chronos2ZS_native_raw512`. Neither task-specific training nor learning-rate search is performed. Repeating zero-shot inference with identical weights and inputs does not count as multiple independent training seeds. Report both protocols rather than retaining only the better name after seeing test scores. Sources, assets, isolated dependencies, and commands are in [FOUNDATION.md](FOUNDATION.md).

- `matched32` uses the original supervised suite's training mean/standard deviation, clip=3, 32 historical positions, and segment-start zero-padding. Matching input values does not equalize external pretraining budgets, parameter counts, or pretraining data access. If FullBasis selects another window/clip, its inputs are no longer strictly matched to this protocol either.
- `native_raw512` uses up to 512 already observed raw values within the current segment, without external clipping or invented zero history. Chronos's native internal scaling is unchanged. Longer context, different preprocessing, and pretraining change together, making this a separate performance comparison whose differences cannot be attributed solely to architecture. The data manifest's `lookback` may remain 32 for shared label construction; read actual context from `protocol.context_length=512`.
- Both predict steps 1 through D from known history and score only step D; neither reads actual intermediate future values. The point forecast is fixed in advance at quantile 0.5, the median. Squared loss is minimized by the conditional mean, and absolute loss by the conditional median; these may differ for skewed distributions. MSE of the median is therefore a valid score for the prescribed point forecast, but must not be called “optimal MSE of Chronos's conditional mean.” Also report MAE and appropriate quantile diagnostics. Do not choose a quantile by minimum test MSE, switch to a mean estimator after the fact, or present the simple average of 21 quantiles as an exact conditional mean. [Pinned official prediction pipeline](https://github.com/amazon-science/chronos-forecasting/blob/1224fafa91e1ecd6674f5204066b159e40b5e4a1/src/chronos/chronos2/pipeline.py)
- The official technical report includes real and synthetic pretraining data. This repository has not established complete nonoverlap with the five test tasks for every sequence and date. A weight-release date before the snapshot end date does not imply that the whole test segment postdates pretraining. Reports explicitly retain contamination uncertainty and must not call this a “certified contamination-free zero-shot benchmark.” [Official training-data description](https://arxiv.org/html/2510.15821v1#A1)

### E. A common forecast task is not the same as identical inputs

By default, `scripts/summarize_results.py` uses `matched_inputs`: besides verifying true targets and normalization, it requires matching input windows, actual context, clipping, and preprocessing. Combined performance tables with additional FullBasis/Chronos runs must explicitly use `--comparison-scope forecast_task`. The original suite also needs this explicit mode when including `persistence`/`persistence_raw`: these fixed rules actually read only the current 1 observation, and the latter does not clip. A source checkpoint's lookback/clip must not be substituted for their actual inputs or treated as evidence of neural model selection. `persistence_raw` and `FullBasis/persistence_raw` are provenance labels for the same fixed rule, not two independent methods. The relaxed scope changes only input-protocol requirements; it still recomputes errors for every run and verifies identical data SHA256, column order, split boundaries, training means/standard deviations, unclipped raw and standardized truths, forecast origins, target indices, and dates.

Per-run CSV and Markdown disclose `lookback/context_length/clip/input_clip/basis/zero_shot/selection_metric`. Under `forecast_task`, different clips change the bounded target itself, so `model_mse` or `total_objective` cannot establish cross-model superiority. Cross-protocol main tables use only the common unclipped standardized target. Complete bounded-cost ratios remain restricted to execution controls with the same checkpoint, target/prices/work definition, and complete seed pairing. External neural baselines have no calibrated common cost kernel; missing values do not mean zero cost.

Cost comparisons for each original/FullBasis family's `adaptive/adaptive_tuned` are generated separately by [compare_execution_costs.py](../scripts/compare_execution_costs.py), with `full_retain/uniform_4/uniform_16` from the same named family as references. This report permits different controller periods/learning rates/execution budgets but requires the same checkpoint, complete target identity, prices, and accounting definitions. It reconstructs storage word-time and work bills including initialization and the feedback tail. Default complete seeds are `20261127/28/29`. Missing evidence, null costs, or changed clip/target definitions across seeds prevent a group average; raw pairwise values and rejection reasons remain saved. Resource and total-objective ratios are means of per-seed ratios over the complete predetermined seed set, not a favorable seed subset.

## 5. Training, tuning, testing, and reproduction experiments

### Stage 0: Debug correctness

Fix random streams and enable checks for finite values, shapes, timestamps, budgets, probabilities, and ancestor closure. First use small data to check basis orthogonality, contraction inequalities, Torch/NumPy numerical agreement, residency/deletion/recovery branches, PTW prior normalization, and whether importance probabilities equal full mixture marginals. Compare dynamic programming with explicit enumeration on small trees. These checks are not real-data performance results.

### Stage 1: Fast real-data operability checks

Run at least one small debug job per initial dataset with few training steps. Save the checkpoint, reload it into a new model instance, then forecast the test segment. Check agreement on the same valid inputs before and after loading within specified numerical tolerances. These quick trials check the entire pipeline; their scores are not final performance conclusions.

### Stage 2: Limited search on validation data

A fuller paper may separately fix a search list, such as `lookback={32,64,96}`, `feature_dim={8,16}`, `state_dim={16,32,64}`, `kappa={0.25,0.5,0.75}`, and learning rates `{3e-4,1e-3}`. Capacities may be `W={8,16,32,64}`, with node budgets ranging from the valid tree-depth lower limit to all nodes. **These are extension suggestions, not a Cartesian-product search already executed.** `H` must satisfy `H>=D`. Do not learn network weights online or add arbitrary fusion matrices without a new derivation.

A comparison at equal compute requires separately assigning each method the same measurable total budget. **The current additional suites do not satisfy that equal-compute condition.** Preserve all current search outcomes and failed configurations, with the selection criterion explicitly recorded in each configuration. A changed criterion requires a new configuration version; it must not be switched after seeing test results.

Determine `eta`, exploration probability, and temporal-tree statistical periods on training/validation data, without access to the true future number of changes. Record both default formulas and tuned values. The controller chooses buffer lengths from the allowed grid; a future-optimal length observed afterward must not be substituted for an online decision.

#### Actual search budgets in the current frozen configurations

Hyperparameter optimization (HPO) selects one training setting from candidates using validation data. FullBasis's four candidates are bundled combinations, not single-factor experiments; jointly changing settings does not separate their individual contributions.

| Group | First-seed search per task | Main input/capacity | Validation checkpoint selection | Subsequent seeds |
|---|---|---|---|---|
| Original ReMemTree and original supervised baselines | Two learning rates, 0.001 and 0.0003 | lookback=32, clip=3; backbone capacities follow their configurations | Original bounded-scale MSE; validation every 50 steps and at step 1/final step | Reuse the winning first-seed training run, then train the other two seeds with the same winning settings |
| User-requested TimeMixer | Two learning rates, 0.001 and 0.0003 | lookback=32, clip=3, d_model=64, d_ff=128, two mixing layers; three average-downsampling stages | Bounded-scale MSE; validation every 50 steps and at step 1/final step | Same as above |
| ReMemTree-FullBasis | Four combinations below | Complete orthogonal basis, zero-readout initialization; variable window/clip/capacity | **Unclipped standardized validation MSE**; validation every 25 steps and at step 1/final step | Reuse the first-seed winner, then independently train the other two seeds |
| Chronos-2 | No task HPO; retain both fixed protocols | External pretrained weights; 32 bounded values or up to 512 raw values | No task checkpoint selection; fixed median output | One fixed-weight run; reload verification adds no seeds |

Formal FullBasis candidates come from [full_basis_cpu_suite.yaml](../configs/full_basis_cpu_suite.yaml); identical candidates for cleaned weather are separately preserved in [weather_clean_full_basis_suite.yaml](../configs/weather_clean_full_basis_suite.yaml). Every row trains for 300 steps. `feature_dim` is the shared encoding dimension; `state_dim` is each node's state dimension; `r_b/r_c` bound the reference/correction radii; and `ridge` is the reference ridge-regression regularization coefficient:

| Candidate | lookback | feature_dim | state_dim | clip | r_b | r_c | ridge | lr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 8 | 32 | 3 | 3 | 1 | 0.1 | 0.001 |
| 2 | 64 | 16 | 32 | 6 | 6 | 2 | 1 | 0.001 |
| 3 | 64 | 16 | 64 | 6 | 6 | 2 | 1 | 0.0003 |
| 4 | 96 | 16 | 64 | 6 | 6 | 1 | 10 | 0.001 |

FullBasis also fixes `zero_readout_init=true`, `epoch_blocks=128`, `eta=0.01`, and `epsilon=0.1`. The original main version has a statistical period of 8. Separately selected `adaptive_tuned` adds another four controller-validation candidates and retains a distinct name. FullBasis versus original therefore jointly changes the complete basis, initialization, regularization/bounds, possibly longer windows and greater capacity, validation-selection scale/frequency, and controller settings. It is not an ablation that “only adds one mean direction.”

**Execution-device revision:** after throughput checks without reading formal test errors, FullBasis was rerun from scratch using [full_basis_cpu_suite.yaml](../configs/full_basis_cpu_suite.yaml) into `results/full_basis_cpu`. A 20-step debug check of the same larger candidate took about 3.18 seconds on server CPU; synchronous CUDA and anomaly detection made the original GPU check slower. This is a throughput observation for that specific debug implementation, not a general conclusion that CPU outperforms GPU. The CPU configuration changes only device and administrative name, retaining all four candidates, step counts, and selection rules. Numerical optimization paths may still differ by device, so preserve each environment.

The four completed candidate trials and partial subsequent training in original GPU `results/full_basis` remain preserved and marked by `suite_superseded.json`. There were no formal test results when they stopped. They are superseded execution trials and must not be combined with the new CPU suite's formal three seeds. Compute already spent exploring them should remain recorded in total project cost. This revision does not replace original main-suite or TimeMixer GPU runs. The formal source for matched-basis ablation correspondingly becomes `results/full_basis_cpu`.

Assuming no failures and reuse of the first-seed winner, the two-learning-rate design requires 4 training runs and 1,200 optimizer steps per method/task; four-candidate FullBasis requires 6 runs and 1,800 optimizer steps. Saying only “300 steps” hides the total search-budget difference. Currently, each TimeMixer step scores 256 sampled origins. ReMemTree scores 16 segments × 16 consecutive targets, also nominally 256 target vectors, but additionally executes 32 warmup positions per segment. Overlapping input windows, recurrent state updates, node counts, and parameter dimensions differ. **Equal nominal scored samples per step do not imply equal independent samples, forward/backward computation, ridge-fitting cost, or total HPO sample access.** Recount after configuration changes rather than generalizing this coincidence.

Reports must list every candidate and failure, total training/validation time, parameter count, effective scored targets, warmup/context access, and peak resources. Current small-scale results can describe performance at these explicit budgets; they cannot establish superiority over TimeMixer at fair equal compute or broader architectural optimality.

### Stage 3: Freeze configurations and test independently

Use at least 3 independent seeds per task; a formal paper should preferably use 5. Suggested seeds are `20261127, 20261128, 20261129, 20261130, 20261201`. Methods share input and target indices for the same data/seed. Separate random streams handle initialization, configuration exploration, tree sampling, and audit sampling.

Multiple leads must reflect data frequency: hourly data may use `D={1,4,24,96}`, weekly ILI `{1,2,4,8}`, and daily exchange rates `{1,5,20}`. These are protocol choices, not the official horizon table of an existing long-sequence benchmark. Record valid origin counts and data summaries for each segment.

Only selected configurations are tested. If a software bug is found, explicitly invalidate old results and rerun all affected methods after fixing it. Do not tune using test error and continue calling that same test set an independent final evaluation.

Result-level `suite_role` is `debug/benchmark/sensitivity/ablation`. Main comparisons use only `benchmark`; sensitivity and ablation are plotted separately. Different resource configurations must not be averaged as extra random seeds. If multiple main results exist for the same task, method, and seed, resolve configuration identity before aggregation.

## 6. Metrics, confidence intervals, and statistical comparisons

- Main forecasting metrics: MSE/MAE averaged over variables, plus per-variable components; also give error ratios relative to persistence and the reference with the same parameters.
- Mechanism metrics: recovery counts, replay steps, continuous-residency fraction, node utilization, switch counts, selection-probability distributions, and certificate violation counts.
- Resource metrics: node-state bytes, shared feature buffer, workspace, controller arrays, pending-feedback archive, peak process RAM/VRAM, actual state-update and readout counts, per-origin p50/p95/p99 latency, and controller time.
- Complete objective: sum of squared prediction error + storage-time-integral cost + actual computation cost + initialization cost. Report parameter storage, total training cost, and evaluation-log I/O separately. If charging only numeric-array bytes, explicitly exclude Python-object/interpreter overhead and supplement with measured RSS.
- Report at least one explicit resource-price configuration, plus fixed-policy repricing over a range specified in advance. Repricing is not equivalent to retraining/rerunning an optimal controller at those prices.
- Compute seed means and standard deviations over independent training seeds. Repeating controller random seeds for the same checkpoint is not independent training replication.
- For paired loss differences on one test trajectory, use a moving temporal-block bootstrap to show robustness. Default block length is at least the forecast lead; also examine 0.5/1/2 times that length. Coverage depends on assumptions; strict coverage cannot be promised under arbitrary nonstationarity.
- Cross-task average ranks use only tasks shared by all compared models. Do not treat missing scores as last place or directly average raw MSE values with different units. Report all comparisons and failures, not only significant results.

### Statistical limits of three seeds

“Mean ± standard deviation” in current main performance tables is not a 95% confidence interval. Under three independent, identically distributed, approximately normal training repetitions, a Student-t interval for the mean takes the form `mean ± 4.303 × sample standard deviation / sqrt(3)`. Here 4.303 is the two-sided 95% critical value for 2 degrees of freedom; it must not be replaced by the large-sample value 1.96. Three results cannot adequately test normality or variance stability, so any such interval must be labeled exploratory and conditional on those assumptions.

The suite also uses the first seed for hyperparameter selection and reuses its winning run. It does not have exactly the same selection history as the two seeds trained after selection was frozen. The three results therefore cannot automatically be called “three identically distributed repetitions fully independent of model selection,” nor claimed to cover HPO, data-split, or cross-domain uncertainty. More formal inference requires multiple new seeds after freezing selection, with paired comparisons and multiplicity treatment specified in advance. Identical results from two reloads establish reproducibility without increasing statistical sample size.

F40's 95% percentile interval comes from **circular temporal-block resampling of paired loss differences for one frozen model on the same test trajectory**. Its default block length is `max(D, round(T^(1/3)))`, where `T` is the number of actual forecast origins, with 1,200 repetitions. This is an explicit display rule, not a proven optimal block length or a guarantee of capturing all long-range dependence. It does not retrain the model or repeat HPO. Under strong nonstationarity, long-range dependence, or structural breaks, the nominal 95% level does not guarantee actual coverage. Check block-length and subperiod stability separately, treating intervals as empirical robustness diagnostics. An interval excluding zero does not establish a system theorem or universally significant superiority.

The five datasets are not random samples from all industries, and two financial datasets are related. Do not treat test time points as independent training repetitions or conflate standard-deviation bands across variables, seed min–max ranges, and temporal-block intervals. Without multiplicity correction specified in advance, a few “significant” findings selected from many methods/figures/periods cannot serve as an overall conclusion.

## 7. Ablations and stress tests

| Experiment | Held fixed | Changed | Purpose |
|---|---|---|---|
| full vs fixed K vs adaptive K | Same checkpoint/target | Structure selection | Whether control is needed |
| resident vs per-step replay | Same directions and write rule | Storage/recomputation | Verify exchanging computation for storage |
| Multiple uniform w vs adaptive w | Same candidate tree/prices | Recovery length | Whether precision allocation is needed |
| PTW vs single-interval statistics | Tree DP, feedback, and exploration | Segmentation of statistical history | Effect of history weighting under nonstationarity |
| Different delays and block lengths | No early label access | D and H | Cost of delayed feedback |
| Different buffer capacities | Fixed forecasting parameters | W | Recovery-capacity limits |
| Different channel permutations | Ordering determined on training/validation | Organization of fixed Haar directions | Sensitivity to imposed architectural bias |
| Common-mode residual case | Same output directions | All variables move in the same direction | Expose limitations of the zero-sum correction branch |
| Floating-point precision | Same inputs and update order | float32/float64 | Separate real-arithmetic theory from implementation error |
| Contraction strength | Comparable training budgets | kappa/layer step sizes | Expressiveness–recoverability tradeoff |

Variants changing contraction constraints, removing exploration, changing loss normalization, or adding a common-mean node must receive separate names; the original main theorem cannot be applied unconditionally. Any “recoverable without a buffer” variant must explain the source of historical material.

The additional `scripts/run_matched_basis.py` copies only the first-seed training settings selected by validation for each FullBasis task, changes `basis=complete` to `contrast`, and trains from scratch. Both execution modes stay fixed as `full_retain/adaptive`. It does not read source test scores to select tasks. Its role is `ablation`, and it does not enter F43's same-checkpoint execution ablation. See [MATCHED_BASIS_ABLATION.md](MATCHED_BASIS_ABLATION.md) for full details.

This comparison controls window, clip, learning rate, capacity settings, and selection scale. However, replacing the complete basis with a contrast basis also changes node count, mean root, depth structure, positional codes, and per-node amplitude normalization, with parameters retrained. It establishes only “performance differences between the two basis definitions under settings selected for FullBasis.” It does not prove the causal contribution of an isolated mean parameter or compare two separately fully optimized models. One matched seed per task supplies case evidence, not a reliable seed confidence interval.

## 8. Failures the code must catch

1. Off-by-one alignment of raw labels and target times; training labels crossing segment boundaries.
2. Consuming the current feature twice after recovery; updating closed nodes; duplicating physical states for two delayed-feedback lanes.
3. Replacing the full mixture probability with a probability conditional on the selected time interval, or replacing the archived audit-time probability with a current probability.
4. Failing to divide PTW static weights by the number of valid configurations; ignoring empty-slot constants; losing final feedback during period resets.
5. Treating a node's error increment as the full forecast error; clipping negative increments to zero; counting resources only at audit times.
6. Removing failed seeds, changing y-axis meanings, or inserting scores for unexecuted baselines to make curves look better.
7. Using a state-error upper bound to directly prove actual forecast accuracy; subtracting two cost upper bounds to claim a strict advantage.
8. Presenting public-health results as individual clinical validation, or retraining across datasets as zero-shot generalization.

## 9. Figures, paper conclusions, and completion standards

`python -m rememtree.plots --results results --output figures --exclude-datasets weather --strict` generates final main figures and source-hash manifests from the complete result root containing old archives, explicitly replacing the original weather snapshot with the cleaned version. If the root does not contain original `weather`, do not pass a nonexistent exclusion name. See `FIGURE_CATALOG.md` for the 50 figure types. When fewer than expected are generated, inspect missing-evidence reasons in `figure_manifest.json`; do not invent data to fill gaps.

A completed research-level reproduction requires at least: the same source commit locally and on the server, dependencies and hardware records, data hashes and split indices, all configurations and random seeds, training/validation logs, real checkpoints, independent test predictions after reload, complete costs for each baseline, original plotting data, and failure records. Successfully executing the initial real-data suite does not establish ICML acceptance standards, novelty, or universal superiority.

## 10. Final permitted and unsupported conclusions

Every permitted statement below still requires that the corresponding real experiment is complete, all pairing checks pass, and the results actually support it. This section does not predict result directions.

| What may be stated from evidence | Required disclosures | What does not follow |
|---|---|---|
| A method has lower unclipped standardized MSE/MAE on specified data, D, seeds, and budgets | Complete scores, failures, protocols, selection budgets, and sample sizes | Universal SOTA, full reproduction of a paper benchmark, or superiority in every condition |
| FullBasis achieves a particular forecasting result under its four-candidate validation search | Search volume, window, clip, initialization, and controller differences relative to two-learning-rate TimeMixer/original ReMemTree | The complete basis alone causes the advantage; total compute, input information, or tuning budgets are fully equal |
| Adaptive execution has a lower realized total objective at explicit prices for the same checkpoint | Actual complete ledgers, same targets/prices, initialization and tail, unpriced I/O boundaries | Necessarily lower physical memory/FLOPs/dollars; the controller would choose the same trajectory if rerun at different prices |
| Operability and empirical results from separate training on five tasks in four broad domains | Weather counted only once using its cleaned version; independent task training/selection; dependence between the two exchange-rate tasks | Cross-domain zero-shot generalization of one weight set, patient-level clinical efficacy, or financial returns |
| Fixed-weight results for two official Chronos protocols | Context differences, median point forecast, external pretraining budget, and unknown contamination | Certified noncontamination, architecture superiority at equal budgets, or optimal conditional-mean MSE |
| The numerical implementation passes contraction/recovery/orthogonality checks on finite inputs | Floating-point tolerances, diagnostic computation cost, and theorem assumptions | Numerical plots replacing complete proofs; finite samples proving arbitrary-nonstationarity performance guarantees |
| Reloading saved checkpoints reproduces all specified test predictions | Fixed source/weight/data hashes, hardware and dependencies, and verification counts | Bitwise agreement on any hardware; reload repetitions creating more independent seeds |
| Matched-basis ablation shows differences under selected settings | Retraining, accompanying structural changes, selection bias, and single-seed limits | An isolated causal mean-direction effect or a conclusion about optimal contrast versus optimal FullBasis |

Accuracy, complete resource benefits, novelty, and top-conference publication standards each require different evidence. Model/code consistency, rich figures, or wins on limited data do not guarantee an ICML Oral or any publication tier.
