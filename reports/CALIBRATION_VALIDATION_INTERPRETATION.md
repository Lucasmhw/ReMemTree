# Phase-four validation-only interpretation

Input SHA256: `6e1c0c6c87857d895cc94ab226923f47ab6e3293255cfa6392e3c4975c0dd2a0`. The sole numerical input is `C:\Users\homa0245\Documents\Codex\2026-11-27\hello-nested-learning-moe-baseline-6\ReMemTree-calibration\reports\calibration_validation_summary.json`. No test metrics or test predictions were accessed, no tuning was performed, and frozen repository files were not edited.

The downloaded summary contains all 36 dataset/arm/seed records. Re-encoding each embedded calibration JSON and parent summary with the original JSON formatting reproduced all 72 recorded hashes. All 36 parent bindings/metrics and all 24 transferred gain-source hashes and exact vectors agree. This is a summary consistency check, not a fresh model/prediction audit.

## Fitted gains versus fixed-gain transfer

| Group | Records | Both strictly better | Both strictly worse | Tradeoff / one worse | Unchanged |
|---|---:|---:|---:|---:|---:|
| First seed: fitted gains | 12 | 12 | 0 | 0 | 0 |
| Later seeds: fixed gains | 24 | 18 | 4 | 2 | 0 |

All 24 SLSQP attempts reported success and passed eligibility; no fitted vector used the all-ones fallback. All 24 repetitions reused their own arm's first-seed vector without fitting or validation-dependent fallback. Across the 12 distinct fitted vectors, 10/116 gains are exactly zero; 30 are at most 1e-8 (including exact zeros). No vector is all-zero or all-one. The 1e-8 count is display-only, not an inference threshold. Zero gain does not imply state deletion in full-retention execution.

Eight of 12 arms improved both metrics on both transferred seeds; two did so on one seed, and two on neither. Ten of 12 arms improved both three-seed mean metrics against their own uncalibrated parents. Fitted-seed success is expected to be optimistic because the gains and nonworsening guard used those same validation labels.

## Same-parent calibration effect: three-seed means

MSE and MAE use unclipped truth standardized with training-only scales. Each table row averages seeds 20261130, 20261201 and 20261202. Positive improvement means lower error. Percentage columns compare the two means, not an average of per-seed percentages.

| Dataset | Arm | Parent MSE | Calibrated MSE | MSE improvement % | Parent MAE | Calibrated MAE | MAE improvement % |
|---|---|---:|---:|---:|---:|---:|---:|
| etth1 | control | 0.224658841 | 0.224526947 | +0.05871 | 0.319917487 | 0.319758713 | +0.04963 |
| etth1 | refined | 0.223994934 | 0.223959387 | +0.01587 | 0.319134833 | 0.319069619 | +0.02043 |
| exchange_rate | control | 0.012458992 | 0.012336632 | +0.98211 | 0.077856652 | 0.077386850 | +0.60342 |
| exchange_rate | refined | 0.012210176 | 0.012069050 | +1.15581 | 0.076893811 | 0.076136633 | +0.98471 |
| illness | control | 0.134964487 | 0.134562301 | +0.29799 | 0.260596183 | 0.260386951 | +0.08029 |
| illness | refined | 0.128234943 | 0.128238998 | -0.00316 | 0.250005843 | 0.250064563 | -0.02349 |
| ecb_fx8 | control | 0.013606694 | 0.013612145 | -0.04006 | 0.072822663 | 0.072707917 | +0.15757 |
| ecb_fx8 | refined | 0.013052368 | 0.012983458 | +0.52795 | 0.071407424 | 0.070984020 | +0.59294 |
| weather_clean | control | 0.206169631 | 0.205875052 | +0.14288 | 0.146101583 | 0.144914578 | +0.81245 |
| weather_clean | refined | 0.203975354 | 0.203706328 | +0.13189 | 0.143496780 | 0.142590646 | +0.63147 |
| etth2 | control | 0.097866190 | 0.097746425 | +0.12238 | 0.214603158 | 0.214382437 | +0.10285 |
| etth2 | refined | 0.097514581 | 0.097444107 | +0.07227 | 0.214487671 | 0.214429187 | +0.02727 |

## First-seed versus repetition stability

| Dataset | Arm | Fitted MSE improvement % | Fitted MAE improvement % | Later seeds jointly better | Exact zero gains | Gains <= 1e-8 |
|---|---|---:|---:|---:|---:|---:|
| etth1 | control | +0.20176 | +0.08972 | 1/2 | 0/7 | 1/7 |
| etth1 | refined | +0.03441 | +0.02596 | 2/2 | 0/7 | 0/7 |
| exchange_rate | control | +1.77667 | +1.43394 | 2/2 | 1/8 | 5/8 |
| exchange_rate | refined | +0.92263 | +1.02744 | 2/2 | 2/8 | 3/8 |
| illness | control | +0.16339 | +0.09734 | 2/2 | 0/7 | 1/7 |
| illness | refined | +0.02347 | +0.02347 | 0/2 | 0/7 | 1/7 |
| ecb_fx8 | control | +0.28122 | +0.28122 | 0/2 | 0/8 | 2/8 |
| ecb_fx8 | refined | +0.52167 | +0.68259 | 2/2 | 0/8 | 1/8 |
| weather_clean | control | +0.30404 | +1.04375 | 2/2 | 0/21 | 5/21 |
| weather_clean | refined | +0.32734 | +1.06890 | 2/2 | 7/21 | 11/21 |
| etth2 | control | +0.19792 | +0.19792 | 1/2 | 0/7 | 0/7 |
| etth2 | refined | +0.05464 | +0.04834 | 2/2 | 0/7 | 0/7 |

Every transferred-seed regression is retained below. Gains are positive for improvement and negative for regression.

| Dataset | Arm | Seed | MSE improvement % | MAE improvement % |
|---|---|---:|---:|---:|
| etth1 | control | 20261201 | -0.04500 | -0.02310 |
| illness | refined | 20261201 | -0.02022 | -0.05484 |
| illness | refined | 20261202 | -0.01301 | -0.03926 |
| ecb_fx8 | control | 20261201 | -0.08104 | +0.30358 |
| ecb_fx8 | control | 20261202 | -0.32247 | -0.11345 |
| etth2 | control | 20261202 | +0.06922 | -0.00593 |

## Descriptive arm comparison

This compares the already fixed arms; it does not select a new arm or isolate the effect of the prior from the changed history length, fitting and checkpoint selection.

| Dataset | Refined/full versus Control/full: MSE % | MAE % | Refined/calibrated versus Control/calibrated: MSE % | MAE % |
|---|---:|---:|---:|---:|
| etth1 | +0.29552 | +0.24464 | +0.25278 | +0.21550 |
| exchange_rate | +1.99708 | +1.23669 | +2.16900 | +1.61554 |
| illness | +4.98616 | +4.06389 | +4.69916 | +3.96425 |
| ecb_fx8 | +4.07392 | +1.94341 | +4.61857 | +2.37099 |
| weather_clean | +1.06431 | +1.78287 | +1.05342 | +1.60366 |
| etth2 | +0.35927 | +0.05381 | +0.30929 | -0.02181 |

## Interpretation limits

- Every first-seed gain vector was fitted on the same validation data on which its nonworsening is checked; 12/12 fitted improvements are in-sample evidence and partly a consequence of the eligibility guard.
- Later seeds do not refit gains, but reuse the same historical validation segment and the same validation-based checkpoint selector. Their results describe transfer across initialization, not an untouched time period or independent generalization.
- Reference/window proposals and training checkpoint/arm decisions also reused validation evidence; repeated development creates selection optimism.
- All six test sets had been observed in earlier phases. No phase-four test result was read here, and neither current validation nor later reused-test performance supplies new independent confirmation.
- Both arms remain fixed and every regression is retained. These summaries cannot trigger new hyperparameter, gain or primary-arm changes.
- Baseline studies remain unfinished at interpretation time; these own-model validation records alone cannot establish a win over baselines, SOTA, a new theorem, memory-specific novelty, or future improvement.

The accompanying JSON retains all individual metrics, sample standard deviations, exact gains, comparisons and provenance hashes. Seed variation is not a time-series confidence interval.
