# CPU multi-fidelity forecasting results

The staged search completed 84 training jobs across all six tasks. All seven early candidates, both medium-sample survivors and all three full-data winner seeds are retained. Only full-data winners were tested: 54 evaluations including reference and instant-memory ablations, each with two fresh checkpoint loads. The validation recovery diagnostic contains 810 numerical checks.

These are continued-development results on previously observed test splits. They are not independent confirmation or a SOTA claim. Historical official baseline runs retain their original tuning budgets. A lower three-seed mean is not evidence of statistical significance.

The task is the single vector at t+4, using a training-only scaler and the unchanged 70/10/20 chronological split. All test origins and channels are scored; the future truth is not clipped. Weather missing training labels are masked.

## Every task

| Dataset | MSE mean +/- seed SD | MAE mean +/- seed SD | Change vs previous own MSE / MAE | Both below PatchTST and TimeMixer? |
|---|---:|---:|---:|---|
| ILI | 1.506768322 +/- 0.032301143 | 0.761546597 +/- 0.007886375 | -18.885% / -10.807% | No |
| Weather-clean | 0.075867379 +/- 0.000232958 | 0.094758672 +/- 0.000235402 | +0.249% / +0.326% | Yes |
| ETTh1 | 0.277373256 +/- 0.001536206 | 0.339176874 +/- 0.001388018 | +10.370% / +6.344% | Yes |
| Exchange Rate | 0.009426292 +/- 0.000015621 | 0.059888598 +/- 0.000060106 | +0.166% / +0.056% | Yes |
| ECB FX8 | 0.012113899 +/- 0.000002832 | 0.075454807 +/- 0.000052482 | +0.885% / +1.061% | Yes |
| ETTh2 | 0.080281658 +/- 0.000520800 | 0.193707811 +/- 0.000184362 | +3.834% / +2.569% | Yes |

The full-data winners have both mean metrics below both named historical baselines on 5/6 tasks. Positive changes in the table mean lower error; negative changes are regressions. No losing task is removed.

![Historical comparisons](assets/phase8/01_historical_comparison.png)

## Validation-selected configurations

| Dataset | Candidate | View | Width | Learning rate | Half-lives | Context / history |
|---|---|---|---:|---:|---|---|
| ILI | tree_view | tree | 64 | 0.001 | [1.0, 4.0, 16.0, 64.0] | identity / 16 |
| Weather-clean | lr003 | channel | 64 | 0.003 | [1.0, 4.0, 16.0, 64.0] | revin / 32 |
| ETTh1 | width128 | channel | 128 | 0.001 | [1.0, 4.0, 16.0, 64.0] | revin / 64 |
| Exchange Rate | lr0003 | channel | 64 | 0.0003 | [1.0, 4.0, 16.0, 64.0] | revin / 32 |
| ECB FX8 | anchor | channel | 64 | 0.001 | [1.0, 4.0, 16.0, 64.0] | last / 128 |
| ETTh2 | long_memory | channel | 64 | 0.001 | [1.0, 4.0, 16.0, 64.0, 256.0] | last / 64 |

Candidate IDs: 0 anchor; 1 width 32; 2 width 128; 3 learning rate 0.0003; 4 learning rate 0.003; 5 tree feature view; 6 additional half-life 256. The medium-stage selector is mean validation minimax score plus 0.25 times the two-draw sample SD. It is a heuristic, not a confidence bound.

![Screening outcomes](assets/phase8/02_screening_trajectories.png)

The same samples are used for candidate comparisons. Only supervised origins are sampled; complete causal input histories and memory states remain intact. Small samples can miss rare regimes. This study does not show that every pruned candidate would lose after full training, nor that the search found a global optimum.

![Sample coverage](assets/phase8/03_sampled_origins.png)

## Contributions and limitations

| Dataset | Full MSE / MAE | Reference-only MSE / MAE | Instant-memory MSE / MAE |
|---|---:|---:|---:|
| ILI | 1.506768 / 0.761547 | 1.355761 / 0.745624 | 1.397404 / 0.750468 |
| Weather-clean | 0.075867 / 0.094759 | 0.078144 / 0.095837 | 0.078473 / 0.096863 |
| ETTh1 | 0.277373 / 0.339177 | 0.306562 / 0.353587 | 0.307649 / 0.363218 |
| Exchange Rate | 0.009426 / 0.059889 | 0.009443 / 0.059954 | 0.009434 / 0.059895 |
| ECB FX8 | 0.012114 / 0.075455 | 0.012106 / 0.075435 | 0.012112 / 0.075452 |
| ETTh2 | 0.080282 / 0.193708 | 0.081854 / 0.195500 | 0.081023 / 0.193401 |

Instant memory replaces every exponential average with the current observation; the L-step input window remains. These are fixed-checkpoint interventions, not separately retrained ablations. A win over a baseline cannot automatically be attributed to memory. The model is a full-retention forecasting extension and does not inherit the old sparse-controller resource theorem.

![Ablations](assets/phase8/06_memory_contributions.png)

## Computation and retained operational attempts

The CPU search uses 25,920 optimizer steps and 5,160,960 scored-origin presentations. The specified flat seven-candidate-plus-two-replicate budget would use 43,200 and 11,059,200, respectively: planned reductions of 40% and 53.33%. A matched flat-budget wall-time experiment was not run, so these percentages are not measured speedups.

Measured sums of individual job minutes (including startup and overlapping workers): stage 1: 6.42, stage 2: 5.60, stage 3: 12.81. They are not elapsed wall time because jobs ran concurrently.

GPU studies were stopped after a debug-workload timing comparison favored CPU under concurrent load. Retained completed GPU trainings: phase 6: 31, phase 7: 29. Interrupted checkpoints/logs also remain. Neither study had started test evaluation at the amendment. Their expense is additional development cost, not erased by the planned CPU-search saving.

![Cost accounting](assets/phase8/04_screening_cost.png)

## More diagnostics

![Selected learning curves](assets/phase8/05_selected_learning_curves.png)

![Per-channel errors](assets/phase8/07_channel_errors.png)

![Replay sensitivity](assets/phase8/08_replay_sensitivity.png)

The replay inequalities concern sensitivity to state restoration with identical inputs. They do not prove prediction superiority. The diagnostic uses float64 features; production feature caches use float32. Complete artifact verification separately checks real labels, dates, checkpoint identities and metric arithmetic.

See [the reproduction guide](FIDELITY_REPRODUCTION.md), [the sampling protocol](FIDELITY_PROTOCOL.md), [the CPU amendment](FIDELITY_CPU_PROTOCOL.md), and [the architecture specification](SPECTRUM_PROTOCOL.md).
