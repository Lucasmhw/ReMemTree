# Solar physical-output refinement results

The selected refinement has lower three-seed mean MSE and MAE than 5 of the five equally constrained baseline configurations. Every comparator and unsuccessful screen is retained.

This is continued development on a previously observed test. The task is the single future vector at t+4, 64 input steps, all 137 plants and all 10,508 test origins. Zero-power observations remain present. Training-only standardization and the original chronological split are unchanged.

## Identical nonnegative-output constraint

| Model | MSE mean ± seed SD | MAE mean ± seed SD |
|---|---:|---:|
| Spectrum-refined | 0.037849996 ± 0.000139752 | 0.091753240 ± 0.000484771 |
| Spectrum-parent | 0.039556270 ± 0.000406997 | 0.089892657 ± 0.000787955 |
| DLinear | 0.059340659 ± 0.000494745 | 0.151257341 ± 0.003865208 |
| PatchTST | 0.049674023 ± 0.002633777 | 0.116260761 ± 0.009440700 |
| iTransformer | 0.041459889 ± 0.000453728 | 0.095239210 ± 0.001645606 |
| TSMixer | 0.038052871 ± 0.001252781 | 0.099150856 ± 0.004155313 |
| TimeMixer | 0.054811004 ± 0.005360880 | 0.109737042 ± 0.006691904 |

| Comparator | MSE reduction | MAE reduction | Both lower? |
|---|---:|---:|---|
| DLinear | +36.2157% | +39.3396% | True |
| PatchTST | +23.8032% | +21.0798% | True |
| iTransformer | +8.7070% | +3.6602% | True |
| TSMixer | +0.5331% | +7.4610% | True |
| TimeMixer | +30.9445% | +16.3881% | True |

Positive reductions favor the refinement. Original raw comparisons and every seed are in the linked tables; the figures below show both forms.

## What changed and why

Eight fine-tuning settings varied learning rate, MSE versus mixed loss, and projection. The selected setting is candidate 5, loss `mse`, learning rate 0.0003, nonnegative output `True`. All runs start from the matching original Solar checkpoint; only existing encoder/readout parameters train. Reference weights, tree, contextual preprocessing and memory-update rates remain fixed. AdamW is restarted. No test label enters training or selection.

Validation selection uses the worse of MSE and MAE ratios to fixed projected TSMixer validation means. Stage one uses 25% of training origins for 256 steps; its parent was already trained on all origins. The two best distinct loss/constraint families run 1,200 full-data steps, then the winner is repeated for the other two seeds. Step-zero checkpoints remain eligible. All twelve optimizer runs and all checkpoint decisions are retained.

For standardized prediction z, training mean m and positive standard deviation s, zero physical power corresponds to −m/s. The output is max(z, −m/s) independently for each channel. If the true physical power y is nonnegative, projecting a negative prediction to zero weakly reduces both its absolute and squared error; nonnegative predictions are unchanged. This pointwise fact applies to every predictor, so the same projection is applied to all baselines. It does not establish a model-specific superiority theorem.

Twelve new checkpoint tests (four interventions, three seeds) were independently recomputed and freshly reloaded. Thirty-six comparator records are raw/projected transformations of the exact frozen original Solar test arrays, not new baseline training or inference. Total search budgets differ: the own method received these additional twelve fine-tuning runs. These comparisons do not establish significance, a universal SOTA claim, or a resource saving.

## Reproduction and evidence

Use [SOLAR_REFINEMENT_REPRODUCTION.md](SOLAR_REFINEMENT_REPRODUCTION.md), the [frozen protocol](SOLAR_REFINEMENT_PROTOCOL.md), and [all result tables](../reports/solar_refinement). The [original study](SOLAR_RESULTS.md) remains unchanged. Full retention and fixed timescales remain in use; this experiment is not a sparse-controller evaluation.

![Three-seed means for all models, before and after the same physical-output projection.](assets/phase14/01_all_comparators.png)

Three-seed means for all models, before and after the same physical-output projection.

![Positive values favor the selected refinement; all comparators receive the identical nonnegative constraint.](assets/phase14/02_paired_constraints.png)

Positive values favor the selected refinement; all comparators receive the identical nonnegative constraint.

![Individual trained seeds are retained; a mean advantage does not imply that every seed wins.](assets/phase14/03_all_seeds.png)

Individual trained seeds are retained; a mean advantage does not imply that every seed wins.

![Full-data candidate validation curves. Dashed lines are fixed, projected TSMixer validation means, not test values.](assets/phase14/04_validation_learning.png)

Full-data candidate validation curves. Dashed lines are fixed, projected TSMixer validation means, not test values.

![All eight low-cost screening runs are shown; parents had already been trained on the complete training history.](assets/phase14/05_screening.png)

All eight low-cost screening runs are shown; parents had already been trained on the complete training history.

![Every plant in original column order; negative differences favor the refinement. No plant is excluded.](assets/phase14/06_every_plant.png)

Every plant in original column order; negative differences favor the refinement. No plant is excluded.

![Cumulative paired error difference versus projected TSMixer, including every test origin.](assets/phase14/07_chronological_error.png)

Cumulative paired error difference versus projected TSMixer, including every test origin.

![Constraint benefit is measured for every method; it is not an architecture-exclusive advantage.](assets/phase14/08_physical_projection.png)

Constraint benefit is measured for every method; it is not an architecture-exclusive advantage.

![Retrospective zero/positive-power target cells; zero observations are retained throughout training and testing.](assets/phase14/09_power_regimes.png)

Retrospective zero/positive-power target cells; zero observations are retained throughout training and testing.

![First two nominal days and fixed plant indices 0, 68, 136; windows were not selected by performance.](assets/phase14/10_fixed_forecast_examples.png)

First two nominal days and fixed plant indices 0, 68, 136; windows were not selected by performance.

![Same trained checkpoint with output projection, reference-only, current-state substitution, and projection removed. These are not independently retrained ablations.](assets/phase14/11_fixed_checkpoint_interventions.png)

Same trained checkpoint with output projection, reference-only, current-state substitution, and projection removed. These are not independently retrained ablations.

![Added fine-tuning cost only. Summed job training time is not parallel wall time, total historical compute, or deployment latency.](assets/phase14/12_search_cost.png)

Added fine-tuning cost only. Summed job training time is not parallel wall time, total historical compute, or deployment latency.

