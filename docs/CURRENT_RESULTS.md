# Current forecasting results

This summary covers Weather-clean, ETTh1, ETTh2, ECB FX8 and Exchange Rate.
Solar Energy is the next extension and has no completed accuracy result yet.
The method here is ReMemTree-Spectrum, the separately identified fixed-timescale,
full-retention extension. The prediction is all variables at the single time
`t + 4`, using the 70/10/20 chronological split and training-only scaling.
Reported MSE and MAE use the complete test split and unclipped standardized truth.

| Dataset | MSE, three-seed mean | MAE, three-seed mean | Compared baseline means |
|---|---:|---:|---|
| Weather-clean | 0.075867379 | 0.094758672 | Both below all five |
| ETTh1 | 0.277373256 | 0.339176874 | Both below all five |
| ETTh2 | 0.080281658 | 0.193707811 | Both below all five |
| ECB FX8 | 0.012113899 | 0.075454807 | Both below all five |
| Exchange Rate | 0.009426292 | 0.059888598 | Both below four; DLinear is stronger |

The five official comparators are DLinear, PatchTST, iTransformer, TSMixer and
TimeMixer. In particular, all five named datasets have both mean errors below
PatchTST and TimeMixer. Exchange Rate's DLinear result is MSE 0.009227512 and MAE
0.059518892. The Spectrum means are approximately 2.15% and 0.62% higher.

These are comparisons to earlier frozen official baseline runs. The new model
search was not accompanied by a matched fresh baseline search budget. The tests
have been observed during continued development; lower means alone do not
establish statistical significance. No percentage SOTA claim is derived from
this selected task summary. The [complete study record](FIDELITY_RESULTS.md),
[all comparison rows](../reports/fidelity_results/comparisons.csv),
[per-seed results](../reports/fidelity_results/per_seed.csv), and historical
records in [RESULTS.md](../RESULTS.md) retain their original scope.

The artifact checks cover 84 completed trainings, 54 evaluations, 84 sampled
origin pools and 185,166 forecast vectors. Every evaluation reloads the selected
checkpoint twice. A separate Windows run reloads the first predeclared seed for
each task and matches the server within 7.11e-15. See the
[independent local verification](../reports/phase8_local_verification.json),
[portability check](../reports/phase8_portability.json), and
[archive receipt](../reports/phase8_artifact_receipt.json).

Reproduction uses [FIDELITY_REPRODUCTION.md](FIDELITY_REPRODUCTION.md).
The [screening detail figure](assets/phase8_detail/screening_detail.png) separates
candidate IDs into distinct panels for easier reading; it preserves the original
archived values. The [Solar protocol](SOLAR_PROTOCOL.md) and
[Solar run commands](SOLAR_REPRODUCTION.md) describe the next extension.
Architecture and memory mathematics are specified in
[SPECTRUM_PROTOCOL.md](SPECTRUM_PROTOCOL.md). The accuracy results and numerical
recovery diagnostics do not establish a new sparse-controller resource theorem.
