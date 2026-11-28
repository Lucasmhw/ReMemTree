# Comparison Methods, Sources, and Reproduction Status

Verification date: 2026-11-28. The links below identify the methods and the questions they should address. Whether a method actually ran, which commit and adapter were used, and which configuration was applied must be established by the corresponding provenance records and `metrics.json`. This document is a literature reference, not a results table.

## Forecasting backbones: representative methods within the 2020–2026 research scope

| Method | Publication/version | Comparison question | Primary source |
|---|---|---|---|
| N-BEATS | ICLR 2020 | Fully connected residual modeling and basis expansion without attention | [Authors' paper](https://arxiv.org/abs/1905.10437), [ServiceNow implementation](https://github.com/ServiceNow/N-BEATS) |
| Informer | AAAI 2021 | Attention over long histories and forecasting efficiency | [Authors' paper](https://arxiv.org/abs/2012.07436), [Authors' repository](https://github.com/zhouhaoyi/Informer2020) |
| Autoformer | NeurIPS 2021 | Explicit decomposition, autocorrelation, and temporal structure | [Authors' paper](https://arxiv.org/abs/2106.13008), [Authors' repository](https://github.com/thuml/Autoformer) |
| TFT | International Journal of Forecasting 2021; preprint 2019 | Known future covariates, selection, and interpretable gating; differences in available information require explicit handling | [Authors' paper](https://arxiv.org/abs/1912.09363) |
| N-HiTS | AAAI 2023; preprint 2022 | Hierarchical interpolation and multiple sampling rates | [Authors' paper](https://arxiv.org/abs/2201.12886) |
| DLinear | AAAI 2023 | Whether simple decomposition and linear forecasting are already sufficient | [Authors' paper](https://arxiv.org/abs/2205.13504), [Authors' implementation](https://github.com/cure-lab/LTSF-Linear) |
| PatchTST | ICLR 2023 | Patched inputs and a channel-independent Transformer | [Authors' paper](https://arxiv.org/abs/2211.14730), [Authors' implementation](https://github.com/yuqinie98/PatchTST) |
| TimesNet | ICLR 2023 | Modeling temporal variation in two dimensions across multiple periods | [Authors' paper](https://arxiv.org/abs/2210.02186), [Authors' TSLib implementation](https://github.com/thuml/Time-Series-Library) |
| TSMixer | TMLR 2023 | MLP mixing across the time and variable dimensions | [Google's original paper page](https://research.google/pubs/tsmixer-an-all-mlp-architecture-for-time-series-forecasting/), [Original authors' implementation](https://github.com/google-research/google-research/tree/master/tsmixer); this repository uses the TSLib version, which must be distinguished from it |
| iTransformer | ICLR 2024 | Treating variables as tokens to learn cross-variable relationships | [Authors' paper](https://arxiv.org/abs/2310.06625), [Authors' implementation](https://github.com/thuml/iTransformer) |
| TimeMixer | ICLR 2024 | Decomposition and mixing across sampling scales | [Authors' paper](https://arxiv.org/abs/2405.14616), [Authors' implementation](https://github.com/kwuking/TimeMixer) |

Using author-provided code requires preserving its license, pinning its source commit, and recording specific changes. Importing a model class from TSLib does not automatically reproduce the original paper's training protocol. Directly predicting time D in the future, producing D steps and scoring the last one, and training on a loss over all D steps are three different settings. Choose one shared setting in advance, rather than allowing each method to choose whichever favors it.

The executable adapters in `baselines.py` currently support DLinear, PatchTST, iTransformer, TSMixer, TimesNet, and TimeMixer. They pin TSLib commit `4e938a1767106324dd753b2a44832bf870a0252e` and verify the source-file set and SHA256 hashes. TSLib's TSMixer implementation is not presented as Google's original implementation. N-HiTS, TFT, and similar entries remain planned comparisons; appearing in this table does not establish execution. TimesNet is evaluated one forecast origin at a time so that its within-batch frequency statistics cannot access input windows from future forecast origins.

TimeMixer is an additional official adapter requested by the user. It imports the [original model class from the pinned TSLib revision](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/TimeMixer.py) without rewriting upstream source. The authors' repository explicitly records its [integration into TSLib in 2024-3](https://github.com/kwuking/TimeMixer). `configs/timemixer_suite.yaml` separately preserves the additional experiment design: the original five datasets, three seeds, two learning rates, and 300 steps. Original `weather` results are retained only as historical artifacts. The final weather comparison uses independently trained TimeMixer runs in `configs/weather_clean_baselines_suite.yaml`, with the same cleaned inputs and valid-label rules as the other four supervised baselines; see [WEATHER_CLEAN_PROTOCOL.md](WEATHER_CLEAN_PROTOCOL.md). Defaults use moving-average decomposition, average pooling, three downsampling layers, window 2, channel independence, and within-window normalization. The direct label remains `y[t+D]`, with output length 1; this is not claimed to reproduce the original paper's full multistep forecasting tables.

The pinned source uses a global cross-batch threshold in its DFT decomposition, and its `conv` downsampling branch creates a new convolutional layer during the forward pass. The adapter therefore rejects both branches and uses the existing upstream moving-average and deterministic-pooling options. It does not silently patch the source and call it the original version. `tests/test_timemixer.py` checks real-model forward/backward passes, post-training reload, batch reordering, gradient isolation between origins, and perturbations to future inputs. Passing software tests is not a real benchmark result; completion must be established from the additional suite's checkpoints, test reload records, and result reports.

Basic controls are not restricted by publication year: last-value persistence, seasonal persistence, the training-period mean, and ridge regression. Strong persistence can make these controls highly competitive on financial series; they must not be removed merely because they are not recent papers.

## Official pretrained foundation model and input protocols

[FOUNDATION.md](FOUNDATION.md) pins the sources, weight revision, and content hashes for official Chronos-2 assets and its pipeline. The local adapter does not rewrite the upstream network. The fixed names `Chronos2ZS_matched32` and `Chronos2ZS_native_raw512` denote 32 historical steps on the training-derived clipped scale and up to 512 historical steps in original units, respectively. Both use a median point forecast fixed in advance; the quantile is not chosen by test MSE. Differences in context, external pretraining budget, and preprocessing must be disclosed in a `forecast_task` performance table using common unclipped targets. They do not support a causal architecture comparison at an equal budget. Overlap between the pretraining data and test series has not been ruled out sequence by sequence.

Current orchestration uses four tasks in `foundation_nonweather_suite.yaml` plus one in `weather_clean_foundation_suite.yaml`. Each task has two protocols, one inference seed, and zero task-training runs. The original `foundation_suite.yaml` design containing raw Weather is retained for provenance only. Repeated zero-shot inference does not create additional training seeds, and a missing resource ledger does not mean zero resource use. Actual completion is established by artifact verification, not by the existence of an adapter.

## Online adaptation, memory, and closest related work

| Work | Mechanism to compare | What must not be treated as already equivalent | Primary source |
|---|---|---|---|
| PADRE | Choosing adaptation magnitude from delayed drift evidence | Its weight-update decisions differ from this model's residency/replay decisions; replacing it with SGD is not a PADRE reproduction | [IJCAI 2026 proceedings page](https://ijcai.org/proceedings/2026/503) |
| AURA | Learning an adaptation representation offline, then tracking latent variables online with Bayesian inference | Its reported tasks are wireless reception and image classification; transfer to this regression protocol requires additional adaptation and validation | [Authors' preprint](https://arxiv.org/abs/2609.31559) |
| Nested Learning | Memory hierarchies with different objectives and update clocks | This implementation is not the complete Hope architecture and does not allow arbitrary deployment-time weight self-modification | [NeurIPS 2025 paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4309616aaed8e848009bc4a7ef73b493-Abstract-Conference.html) |
| PTW | Weighting alternative temporal partitions | Temporal partitioning itself is not introduced here | [Veness et al., DCC 2013](https://arxiv.org/abs/1211.0587) |
| Online Dynamic Programming | Aggregating exponentially many combinatorial choices through dynamic programming | Tree dynamic programming itself is not new; the specific budget, modes, and controller overhead must be examined | [NeurIPS 2017 paper](https://proceedings.neurips.cc/paper/2017/hash/7a6a74cbe87bc60030a4bd041dd47b78-Abstract.html) |
| Capacity-constrained delayed online learning | Sampling a representative time within each block to compress pending-feedback archives | Single-point auditing has precedents; this system must additionally handle recovery and comparisons with independently maintained caches | [COLT 2025 paper](https://proceedings.mlr.press/v291/ryabchenko25a.html) |

Developments in 2026 are rapid. Methods whose code licenses, download availability, and training protocols have not been verified remain in the experiment plan; conjectured scores must not fill result tables. In particular, AURA's author-reported acceptance status, proceedings status, and executable-source status must be recorded separately.

## Result identity fields

Each external method's run record should preserve:

```json
{
  "model": "PatchTST_official_adapter",
  "upstream_repository": "https://github.com/yuqinie98/PatchTST",
  "upstream_commit": "<actual commit, not a moving branch>",
  "adapter_version": "<our commit>",
  "task": "direct_single_target",
  "horizon": 4,
  "training_protocol": "train-only normalization; validation selection",
  "status": "completed only after checkpoint reload and test finish"
}
```

`<...>` marks documentation placeholders and must not be copied literally into completed results. Compact reproductions should be named `*_compact_adapter`, with their layer counts, dimensions, regularization, and output-head differences explained. Reports retain the artifacts and failure reasons for all executed methods. The final main table explicitly excludes original `weather` under the user-requested cleaning scope, recording counts, paths, and reasons in the manifest. Historical reports for the original snapshot remain separate. This data-version replacement is not based on test scores and must not be described as if original Weather had never been run.

## Novelty and experimental conclusions

The model's candidate contribution is the unified execution and comparison of actual deletion of fixed recoverable forecasting memories, recovery from a finite shared suffix, joint selection of structure and execution mode, delayed-feedback archives, and controller costs. Haar bases, contractive recurrences, exponential weighting, PTW, dynamic programming, importance weighting, and single-point auditing all have prior sources.

Even if every consistency test passes, that establishes correspondence between the code and the specified model. Better metrics on some datasets do not directly establish originality, complete theory, universal generalization, or a publication tier. A paper should state theoretical assumptions, measured regions of benefit, failure cases, and reproduction experiments separately.
