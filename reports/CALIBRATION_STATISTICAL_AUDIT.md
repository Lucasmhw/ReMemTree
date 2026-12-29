# Independent phase-four statistical audit

Independent statistical interpretation audit of hashed metric/provenance subset; no new execution or inference attestation. Previously observed test tasks, exploratory only.

Recomputed from all 216 JSON metrics after verifying every file in the 287-file review archive. Means use all three fixed seeds; SD is sample SD (ddof=1). Primary arms and gains match the pretest freeze. No training, inference, selection changes or result filtering occurred.

Every dataset beats at least one of the five neural baselines on both mean metrics. Across all 30 task-baseline pairs, MSE improves in 21 and MAE in 17; both improve in 17. Against the strongest baseline mean for each metric, only ECB and ETTh2 win both. Weather wins MSE but loses MAE; ETTh1, Exchange and ILI lose both best-baseline comparisons.

| Dataset | Fixed primary arm | MSE mean +/- seed SD | Best MSE baseline | MSE change % | MAE mean +/- seed SD | Best MAE baseline | MAE change % |
|---|---|---:|---|---:|---:|---|---:|
| etth1 | refined | 0.296590221277 +/- 0.000877563 | TimeMixer | -3.555189 | 0.36446788969 +/- 0.0010824 | PatchTST | -4.087638 |
| exchange_rate | refined | 0.00998520766742 +/- 0.000176578 | DLinear | -6.221486 | 0.0627610971088 +/- 0.000561275 | DLinear | -4.174949 |
| illness | refined | 1.88160014064 +/- 0.0128235 | iTransformer | -18.335796 | 0.826157431874 +/- 0.00225422 | iTransformer | -15.470267 |
| ecb_fx8 | refined | 0.0122220163289 +/- 4.50596e-05 | DLinear | +3.889551 | 0.076263907441 +/- 0.000231661 | DLinear | +1.455249 |
| weather_clean | refined | 0.0774775307246 +/- 6.4654e-05 | TimeMixer | +0.450961 | 0.115650873705 +/- 0.000326246 | TimeMixer | -14.555936 |
| etth2 | control | 0.0834820010566 +/- 0.000267938 | PatchTST | +2.474858 | 0.198815238184 +/- 0.000418013 | PatchTST | +0.178120 |

Positive percentage means lower error. The JSON retains full floating-point values, every seed, all 30 baseline pairs and both arms.

Dual-metric baseline wins out of five: etth1 1/5, exchange_rate 2/5, illness 2/5, ecb_fx8 5/5, weather_clean 2/5, etth2 5/5.

## Attribution and retained failures

- Primary versus full, all 18 seed records: MSE 14 wins / 4 losses; MAE 14 wins / 4 losses; both improve in 13. No ties.
- Primary versus base, all 18 seed records: MSE 8 wins / 10 losses; MAE 8 wins / 10 losses; both improve in 7. No ties.
- Primary versus persistence_raw, all 18 seed records: MSE 9 wins / 9 losses; MAE 6 wins / 12 losses; both improve in 6. No ties.

Calibration improves both test means relative to the same-parent full model on five tasks; ILI slightly worsens. The calibrated model improves both means relative to its own reference only on ETTh1 and ILI. Exchange and ECB remain worse than their own reference and raw persistence on both means. Thus the results support useful incremental calibration in several settings, but do not establish consistently useful memory beyond a simple reference.

The fixed primary arm is worse than the unused arm on both test means for ILI, Weather and ETTh2. These outcomes are retained; no post-test arm switch is made. All 12 fitted first-seed gain vectors improve both validation metrics. Of 24 fixed-gain later-seed transfers, 18 improve both validation metrics, four worsen both, and two have opposing metric changes.

## Historical phase-three comparison

Checked original metric hashes and exact CSV identity, train scaler, columns, split boundaries, true-target hash, origin hash, horizon and evaluation counts before comparison. History length may differ. Old and new seeds differ, so these are descriptive phase comparisons, not paired training replicates.

| Dataset | Old / new history | MSE change % vs phase three | MAE change % vs phase three |
|---|---|---:|---:|
| etth1 | 64 / 64 | +0.625300 | +0.556446 |
| exchange_rate | 64 / 32 | +3.135841 | +2.809915 |
| illness | 32 / 16 | -6.981019 | -4.036232 |
| ecb_fx8 | 64 / 128 | +4.761516 | +3.710404 |
| weather_clean | 64 / 32 | -1.788363 | +1.003757 |
| etth2 | 64 / 64 | -0.392926 | -0.264650 |

## Limits

- Best-of-five is a retrospective comparison; the best MSE and MAE model can differ.
- Three training-seed SDs are descriptive, not a time-series confidence interval or evidence of statistical significance.
- Base and raw-persistence repeated seed records are deterministic controls, not independent retrainings.
- Historical phases share verified targets/scales but differ in seeds, window/prior/calibration and development history; no paired or single-factor causal claim.
- This review subset has no checkpoints or full prediction NPZs; their native execution audit is reported separately and portable full-archive verification is pending.
