# Official Chronos-2: a separate pretrained zero-shot comparison

This entry point runs Amazon's official Chronos-2 directly, without rewriting its network. It has 119,477,664 parameters; the pinned public weights are a 477,930,472-byte safetensors file. Here, "zero-shot" means this repository performs no task-specific gradient training of that network. It does not mean that no large-scale pretraining data were used, or that the absence of overlap between pretraining and test data has been established. [Official model card](https://huggingface.co/amazon/chronos-2/tree/29ec3766d36d6f73f0696f85560a422f50e8498c)

The official paper reports strong results on several pretrained time-series benchmarks. This repository does not transfer those results into a SOTA claim of its own: our prediction distance, data segmentation, and metrics require independent measurement. [Chronos-2 technical report](https://arxiv.org/html/2510.15821v1)

## Pinned assets

| Item | Pinned identity |
|---|---|
| Official source | `amazon-science/chronos-forecasting` |
| Source commit | `1224fafa91e1ecd6674f5204066b159e40b5e4a1` |
| Model repository | `amazon/chronos-2` |
| Model revision | `29ec3766d36d6f73f0696f85560a422f50e8498c` |
| Weight SHA256 | `ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42` |
| Local source location | `third_party/chronos-forecasting/` |
| Local weight location | `third_party/chronos-2/` |

`fetch_foundation.py` pins these versions and verifies official Git blob identities, the full weight SHA256, and file length. Inference after download loads only local files. Source and model-card licenses and attribution are retained. Python source files, licenses, and project definitions have recorded hashes that are checked again before loading. Public access requires no token, and private Hugging Face credentials are not read. These large assets are not committed to Git.

## Report the two protocols separately

| Argument value | Display name | Input | Interpretation |
|---|---|---|---|
| `matched32` | `Chronos2ZS_matched32` | The same training-segment mean/standard deviation, clipping, then division by `sqrt(p)`; 32 history positions; left zero-padding at the segment start | Window values match the original supervised suite, but pretraining budgets differ |
| `native_raw512` | `Chronos2ZS_native_raw512` | Up to 512 actual historical values within the current segment, through the prediction origin; no external standardization, clipping, or fabricated zero history | A separate zero-shot protocol with longer, unclipped context; not an architecture comparison under identical inputs |

`p` is the number of variables. Both follow this repository's reset-at-segment-boundary convention: test origins use no inputs or hidden states from the preceding segment. Here, native means direct use of original observations, not reproduction of every official benchmark setting. Chronos-2's internal scale handling is preserved as implemented upstream.

Each origin supplies an array of shape `[p, available history length]`. Variables in the array share one prediction origin, allowing the model to use relationships among variables. Different origins have different attention groups—a group is a set of variables allowed to exchange information—with `cross_learning=False` explicitly set. The official loader assigns different group IDs to different arrays, and the model masks cross-group attention accordingly. Combining every prediction origin into a single group for speed is therefore invalid. [Pinned data loader](https://github.com/amazon-science/chronos-forecasting/blob/1224fafa91e1ecd6674f5204066b159e40b5e4a1/src/chronos/chronos2/dataset.py), [pinned grouped-attention implementation](https://github.com/amazon-science/chronos-forecasting/blob/1224fafa91e1ecd6674f5204066b159e40b5e4a1/src/chronos/chronos2/model.py)

From that history, the model generates quantile predictions for steps 1 through D in one call; only step D is scored. There are no future covariates and no true intermediate future values supplied to the model. The point prediction is fixed to the 0.5 quantile, the median. Although official `predict_quantiles` names one returned variable `mean`, the source also returns the median there; this adapter does not mislabel it a conditional mean. [Pinned prediction pipeline](https://github.com/amazon-science/chronos-forecasting/blob/1224fafa91e1ecd6674f5204066b159e40b5e4a1/src/chronos/chronos2/pipeline.py)

## Environment and execution

Do not upgrade torch, numpy, or transformers in a server environment while training is running. A separate environment can inherit compatible base packages. The example below assumes the base environment already has this repository's dependencies, including torch, numpy, pandas, requests, psutil, packaging, filelock, fsspec, and PyYAML.

```bash
python -m venv --system-site-packages /root/autodl-tmp/rememtree-foundation-env
/root/autodl-tmp/rememtree-foundation-env/bin/python -m pip install --no-deps -r docs/foundation-requirements.txt
/root/autodl-tmp/rememtree-foundation-env/bin/python -m pip install --no-deps -e .
```

If the base interpreter itself belongs to another virtual environment, `--system-site-packages` does not guarantee inheritance of every package in that environment; check dependencies separately in the new environment. The requirements file does not request an upgrade of installed torch. Official source requires torch>=2.2,<3 and numpy<3. The server's PyTorch2.8/NumPy2.3 satisfy these declared ranges, but an actual GPU smoke test is still required to confirm the combination works.

Downloading requires only ordinary base Python, without importing transformers first:

```bash
python scripts/fetch_foundation.py
```

You can download locally, then copy `third_party/chronos-forecasting` and `third_party/chronos-2` unchanged to the same repository locations on the server. Server inference does not access the network.

Then use an explicit dataset configuration. Supervised-training fields such as `steps/lr` are not used by the foundation entry point, and no fictitious training log is generated.

```bash
python -m rememtree.evaluate_foundation --config configs/debug_cpu.yaml --protocol matched32 --output results/foundation/matched32
python -m rememtree.evaluate_foundation --config configs/debug_cpu.yaml --protocol native_raw512 --output results/foundation/native_raw512
```

For GPU, set `device: cuda`; start with `foundation_dtype: float32`, `foundation_batch_origins: 8`, and `foundation_max_batch_series: 128`. The actual origin batch is automatically limited to no more than 128 variable series without splitting a multivariate group; peak GPU memory is recorded. BF16 is another optional, explicitly declared setting. Do not silently change numerical protocols after seeing test scores.

An optional local dependency-directory setup avoids modifying packages in the original environment:

```bash
python -m pip install --no-deps --target third_party/foundation-deps -r docs/foundation-requirements.txt
python -m rememtree.evaluate_foundation --config configs/debug_cpu.yaml --protocol matched32 --output results/foundation/matched32 --dependency-root third_party/foundation-deps
```

A Windows `foundation-deps` directory contains platform-specific extensions and cannot be copied directly to Linux. Source code and safetensors weights can be copied across platforms.

## Artifacts, reloading, and scoring

`checkpoint.pt` is a descriptor for this zero-shot run, recording the pinned weight revision, protocol, and data identity. Actual model weights remain in the official safetensors file above, rather than duplicating 478MB in every dataset directory. Evaluation first constructs the official model from the descriptor and predicts the entire segment. It then destroys the instance, reloads the model from disk, and repeats every prediction and all 21 quantiles, requiring exact elementwise equality. `reload_check.json` records the actual number of origins checked, weight hash, and descriptor hash.

Primary MSE/MAE use true labels standardized by training scales without clipping. `model_*` are diagnostic quantities on this repository's bounded-label scale; `raw_*` use original units. Native predictions are not clipped when mapped to these evaluation scales. `predictions.npz` additionally saves all 21 quantile predictions for calibration checks; calibration on these data is not guaranteed.

Batch time includes causal-window construction, inference, transfers, and output conversion. Model loading and the second reload verification are reported separately. Amortized batch throughput is not single-origin online latency. A common cost kernel has not been calibrated, so `resource_cost/total_objective` are null, not 0. The default `suite_role=foundation` is saved separately. To explicitly include the run in a cross-model main table, set `suite_role: benchmark`, but retain both names and their budget differences; do not publish only the better test protocol.

## Limits of pretraining-overlap assessment

The model card and paper state that pretraining includes real and synthetic data. The appendix explicitly lists real sources including Electricity; source and time-range audits should therefore be a priority when adding tasks from that family. Sequence-by-sequence and timestamp-by-timestamp overlap with pretraining has not been established for every current task. A test period later than a model-card date does not automatically prove that the entire test segment is uncontaminated. This uncertainty is recorded in each run's metrics and asset manifest. [Official pretraining-data description](https://arxiv.org/html/2510.15821v1#A1), [Chronos dataset card](https://huggingface.co/datasets/autogluon/chronos_datasets), [GIFT-Eval pretraining dataset card](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain)

This comparison measures the actual performance of a recent official pretrained model on our task. Winning or losing against it alone cannot replace a comprehensive audit of current methods, budgets, and data contamination.
