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
| Solar Energy, original Spectrum | 0.040927956 | 0.100260189 | Both below four of five; TSMixer has lower MSE |

The five comparators are DLinear, PatchTST, iTransformer, TSMixer and TimeMixer.
The first four rows use phase-eight Spectrum settings. Exchange uses its
separately specified phase-fifteen causal signed gate. Solar's original study
is complete; its 12-run physical-output fine-tuning refinement is still running.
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

## Solar: complete comparison

The original Solar study retains 46 trainings, 24 test evaluations, all 137
plants and zero-power observations. TSMixer scores 0.038312289472 MSE /
0.105200760982 MAE. The original full model improves MAE but remains behind on
MSE. The new refinement uses fixed TSMixer validation scales and compares all
methods with the same nonnegative physical-output constraint; its test result
will be added after completion and verification.

Read [the full original results and 13 figure families](SOLAR_RESULTS.md),
[original reproduction](SOLAR_REPRODUCTION.md), and
[the new frozen refinement protocol](SOLAR_REFINEMENT_PROTOCOL.md).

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
