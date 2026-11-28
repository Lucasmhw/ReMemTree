# Phase 2 results: validation refinement and ETTh2 confirmation

This phase completed 20 representation-study trainings, 42 confirmation trainings and 52 real test evaluations. All 180,960 test prediction vectors passed source-data, time-index and independent checkpoint-reload checks. Six additional figure types were generated in PNG and PDF and inspected. See the [independent interpretation](reports/CONFIRMATION_INTERPRETATION.md), [complete results](reports/confirmation/RESULTS.md) and [same-checkpoint cost report](reports/confirmation_execution_costs/EXECUTION_COSTS.md). Historical generated evidence is retained in its original language.

**Some baseline advantages were observed, but the new representation mechanism did not pass independent confirmation.** Control/full_retain had 0.9552% lower MSE than PatchTST, the strongest supervised MSE baseline in this run, but 1.8377% higher MAE. Refined had 1.3201% higher MSE and 1.1248% higher MAE than Control; both metrics worsened for all three seeds. These results do not support a claim of improvement in both metrics or confirmation of the proposed mechanism.

## 1. Fixed-task results

The task uses all seven ETTh2 variables, a chronological 70/10/20 train/validation/test split and 3,480 test origins per run. Lead time D=4 means predicting one future observation vector, rather than a four-step trajectory. Supervised methods share a 64-step window, clip=6 and training-statistic standardization; evaluation uses unclipped true targets. Each method receives four learning-rate candidates and 1,000 training steps, followed by validation selection and three total seeds. The primary own-model policy is fixed as full_retain; execution policies are not selected using test scores.

| Method | Mean MSE | Mean MAE |
|---|---:|---:|
| ReMemTree Control/full_retain | 0.084355 | 0.201483 |
| ReMemTree Refined/full_retain | 0.085469 | 0.203749 |
| DLinear | 0.089833 | 0.205695 |
| PatchTST | 0.085169 | 0.197847 |
| iTransformer | 0.087909 | 0.202257 |
| TSMixer | 0.089972 | 0.206553 |
| TimeMixer | 0.086690 | 0.200275 |
| Fixed own-model ridge reference, base | 0.083810 | 0.201250 |
| Raw persistence | 0.138819 | 0.257245 |
| Chronos-2 native raw512, supplementary | 0.073649 | 0.174666 |

Every seed, standard deviation and execution policy is retained in the [per-run CSV](reports/confirmation/run_metrics.csv) and [interpretation](reports/CONFIRMATION_INTERPRETATION.md). Three-seed standard deviations are not time-series confidence intervals. Source seed identifiers for deterministic base and persistence forecasts do not constitute three independent estimates. Chronos has one fixed zero-shot run, external pretraining and up to 512 raw context steps. Its resource budget differs from the supervised methods, and pretraining-data overlap has not been ruled out.

Control has lower mean MSE and MAE than DLinear, iTransformer and TSMixer; compared with PatchTST and TimeMixer, only MSE is lower. Refined improves both metrics over DLinear and TSMixer but does not beat the strongest supervised reference, PatchTST. These findings apply to this repository's task and training budgets. They do not reproduce every original paper's full training recipe or establish SOTA on standard long-trajectory leaderboards.

## 2. Attribution and cost

Neither complete model beats its own base on mean MSE or MAE. Refined fails to beat base for every seed. This task therefore does not demonstrate a forecasting benefit from the memory correction. Baseline advantages and this negative ablation are reported together; the reference predictor's ability is not attributed to the memory tree.

All 18 same-checkpoint cost pairs and six complete three-seed groups passed verification. Relative to full_retain, adaptive increases the resource proxy by 17.15% for Control and 16.77% for Refined. Relative to uniform 16-step replay, resource costs decrease by approximately 8.99% and 8.84%, and the scalar total objective decreases by approximately 1.53% and 1.22%, respectively. There is no resource-saving result against full retention. The proxy includes the controller, archive, initialization and finalization; it is not physical FLOPs, whole-machine RAM or dollars.

## 3. Validation study, source and reproduction

The prespecified 2-by-2 validation study on five historical tasks selected unit_norm/directional, with a 0.8127% reduction in mean relative validation MSE: four tasks improved and ECB worsened. This was single-seed validation selection; the subsequent negative ETTh2 generalization result is retained. See the [global selection](reports/representation_global_selection.json) and [protocol](docs/REFINEMENT_PROTOCOL.md).

The prediction-source commit is `372ecf0e4e882a2413b5758c2903a15dd23b91cd`. The pretest source snapshot binds 96 source, configuration and test files. Later documentation/report updates do not change those prediction files. Local regression checks: 386 passed, three environment-related skips and 24 passing subtests. Server checks: 387 passed, two skips for unavailable historical local smoke artifacts and 24 passing subtests. The corresponding GitHub Actions source checks passed.

Follow [REFINEMENT_REPRODUCTION.md](docs/REFINEMENT_REPRODUCTION.md). Weights, step logs, predictions, true labels and frozen evidence are retained locally and on the server under `results/confirmation` and `results/representation_study`; full artifacts are not downloaded by Git. Phase 1's five-dataset experiments and 50 figure types remain in the original ReMemTree directory and the [phase1-2026-11-28 tag](https://github.com/Lucasmhw/ReMemTree/tree/phase1-2026-11-28).

The completed phase-2 snapshot is [phase2-2026-11-29](https://github.com/Lucasmhw/ReMemTree/tree/phase2-2026-11-29). Current English guides do not replace archived protocol bytes. Use the matching frozen checkout and exact source archive when auditing historical hashes; run fresh experiments in separate output directories.

## 4. Additional figures

- [R01: all 20 validation candidates](figures/refinement/R01.pdf)
- [R02: validation gains and regressions by task](figures/refinement/R02.pdf)
- [R03: fixed-method test MSE/MAE and three-seed variation](figures/refinement/R03.pdf)
- [R04: same-checkpoint error and complete resource cost](figures/refinement/R04.pdf)
- [R05: all learning-rate validation curves for seven methods](figures/refinement/R05.pdf)
- [R06: MAE for all seven variables](figures/refinement/R06.pdf)

Each PDF has a corresponding PNG. Input and output SHA256 records are in `figures/refinement/manifest.json`; figure verification is recorded in [refinement_figure_qa.json](reports/refinement_figure_qa.json). Figures are retained in the local/server artifact directories and are not included in Git by default.
