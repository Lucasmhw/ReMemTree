# Current forecasting results

The current tasks are Weather-clean, ETTh1, ETTh2, ECB FX8, Exchange Rate and
Solar Energy. The target is all variables at the single future time `t+4`,
using the 70/10/20 chronological split, training-only scaling and complete test
origins. Targets are not clipped. These are means of three separately trained
seeds, not ensemble scores.

| Dataset | MSE mean | MAE mean | Compared baseline means |
|---|---:|---:|---|
| Weather-clean | 0.075867379 | 0.094758672 | Both below all five |
| ETTh1 | 0.277373256 | 0.339176874 | Both below all five |
| ETTh2 | 0.080281658 | 0.193707811 | Both below all five |
| ECB FX8 | 0.012113899 | 0.075454807 | Both below all five |
| Exchange Rate, signed feedback | 0.008915853527 | 0.058707096021 | Both below all five historical baselines and fresh DLinear |
| Solar Energy, constrained refinement | 0.037849996305 | 0.091753240285 | Both below all five, including equally constrained TSMixer |

The [complete 30-row comparison matrix](../reports/current_comparisons.csv)
and [arithmetic audit](../reports/current_comparison_audit.json) recompute all
60 metric comparisons from the cited source tables. Recreate them with
`python scripts/summarize_current_comparisons.py` in a checkout with those
source reports and fresh summary destinations.

The five comparators are DLinear, PatchTST, iTransformer, TSMixer and TimeMixer.
The first four rows use phase-eight Spectrum settings. Exchange uses its
separately specified phase-fifteen causal signed gate. Solar uses phase-fourteen
physical-output fine-tuning with the same nonnegative
constraint also applied to every comparator.
The latest method is therefore a family of explicitly identified configurations,
not one unchanged architecture and training rule across every task.

## Exchange: fixed-reference component check

The exact reference-only prediction scores 0.008916876087 MSE and 0.058733119783
MAE. The full gate is lower by 0.011468% and 0.044308%. Historical DLinear scores
0.009227511969 / 0.059518892207; reductions are 3.377492% / 1.363930%. The fresh
DLinear search scores 0.009330277185 / 0.060240211488 and is also retained.

All 444 validation streams and nine test interventions were independently
checked, including fresh Windows checkpoint inference and future-data
perturbations. Maximum Windows/server prediction difference is 1.16e-14.
Provider weights and the exact reference stay fixed. The gate observes only
labels that have already arrived at each prediction origin. Its static provider
has slightly lower MSE than the gate but higher MAE. The third trained seed does
not improve MSE over the reference, and the descriptive paired time-block
intervals cross zero for both mean reference improvements.

See [complete results](EXCHANGE_FEEDBACK_PHASE15_RESULTS.md),
[the mechanism](EXCHANGE_FEEDBACK_GATE_PROTOCOL.md), and
[reproduction](EXCHANGE_FEEDBACK_REPRODUCTION.md). All unsuccessful
[robust readout](EXCHANGE_READOUT_PHASE12_RESULTS.md) and
[innovation](EXCHANGE_FEEDBACK_PHASE13_RESULTS.md) results are retained.

## Solar: equal physical constraints

The selected refinement scores 0.037849996305 MSE / 0.091753240285 MAE. Raw
TSMixer scores 0.038312289472 / 0.105200760982; reductions are 1.206645% /
12.782722%. Giving TSMixer the identical nonnegative-power constraint yields
0.038052871167 / 0.099150856221; the refinement is still lower by 0.533139% /
7.460970%. Both metrics are below all five equally constrained comparators.

All 137 plants and 10,508 test origins remain, including zero-power cells.
Twelve added training runs used validation to select one pure-MSE fine-tuning
configuration. The exact reference weights, tree and memory-update rates remain
fixed. Twelve fresh checkpoint evaluations cover full, reference, instant-memory
and unprojected-output interventions across three seeds. Thirty-six raw/projected
comparator records reuse the exact original frozen test arrays; these are not
new baseline trainings or newly loaded comparator predictions.

The independent Windows check covers all twelve new tests and 126,096 forecast
vectors, with maximum prediction difference 1.03e-14 from the server. Future
perturbation checks pass. See [the local verification](../reports/phase14_local_verification.json)
and [archive restoration](../reports/phase14_restoration.json).

Against the equally constrained original parent, MSE improves 4.313535% but
MAE worsens 2.069784%. The new configuration meets the comparison target against
TSMixer; it does not dominate every own-model intervention. Its output constraint
is active during both training and inference, and removing it materially changes
the fitted model's behavior.

Read [the complete refinement report](SOLAR_REFINEMENT_RESULTS.md),
[reproduction commands](SOLAR_REFINEMENT_REPRODUCTION.md),
[the frozen protocol](SOLAR_REFINEMENT_PROTOCOL.md), and
[the unchanged original study](SOLAR_RESULTS.md).

## Evidence and comparison limits

The [artifact inventory](RECENT_ARTIFACTS.md) links exact verified private-release
copies. [The restoration guide](ARTIFACT_RESTORE_GUIDE.md) supplies executable
commands. Code and reports are English; immutable historical snapshots retain
their exact bytes. The [phase-eight study](FIDELITY_RESULTS.md) and
[historical results](../RESULTS.md) keep their original scope.

These tests were observed during continued development. Validation freezes
prevent within-round test selection but do not make the tests untouched
confirmation data. Search budgets, objectives, fitted references and effective
historical context differ. Lower three-seed means do not prove significance,
universal dominance or a SOTA percentage. Full-retention Spectrum, the new
gate and physical-output constraints do not automatically inherit the original
sparse-controller resource theorem. Diagnostic plots are measurements, not
mathematical proofs.
