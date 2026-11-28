# CPU/CUDA and debug-switch timing for one fixed configuration

This tool answers: **In the current implementation, how long does the complete short training workflow for fixed ETTh1 FullBasis candidate0 take on this machine, on CPU or CUDA, with debug enabled or disabled?** It does not answer questions about every model size, every dataset, online prediction, or the paper's overall resource efficiency. Nor does it use the runtime of a different TimeMixer experiment as its comparison baseline.

Run it only after the formal experimental pipeline has finished. The script starts subprocesses sequentially and never schedules these timing jobs concurrently. Before and after each training run, it checks known experiment-entry processes from this repository and NVIDIA compute processes, failing if another job is detected. The report records the checks' scope. System services, disk caches, temperature, CPU scheduling, and activity between checks can still affect timing, so the result is not a fully isolated whole-machine performance measurement.

```bash
python scripts/profile_training_device.py --data-root data --output results/device_profile --steps 20 --repeats 3
```

You may instead preselect `--steps 30`, using the same step count for every condition. Do not select whichever of 20 or 30 produces favorable results after observing them. Existing nonempty output directories are never overwritten. After a failure, retain every log and partial artifact, investigate the cause, and repeat the complete comparison in a new output directory.

## Fixed settings and factors being compared

- Data: the fixed official ETTh1 CSV, SHA256 `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066`, using the original ratio split and prediction distance D=4.
- Model: FullBasis, L=32, feature dimension 8, state dimension 32, clip=3, Rb=3, Rc=1, ridge=0.1, learning rate 0.001, and initial readout 0.
- Training: burn-in=32, score_length=16, batch_size=16, L2=0.00001, validation interval 25. Preserve the original training function's validation rule: step 1, every 25 steps, and the last step. Select the checkpoint by validation MSE on training-standardized but unclipped targets.
- Four conditions: CPU/debug on, CUDA/debug on, CPU/debug off, and CUDA/debug off. Each condition repeats 3 times by default. All repetitions use the same seed 20261127 and fully reset the model and optimizer; these are not three independent statistical seeds.
- Python/PyTorch/BLAS threads are fixed at 1, as are PyTorch inter-op threads. Environment variables are set before the fresh subprocess imports PyTorch.
- `debug=True` enables gradient anomaly detection and `CUDA_LAUNCH_BLOCKING=1`; `debug=False` disables anomaly detection and explicitly sets `CUDA_LAUNCH_BLOCKING=0` to avoid inheriting an old terminal setting. Both retain deterministic algorithms, deterministic cuDNN, and the same CUBLAS workspace configuration. Thus, "debug off" does not remove all determinism constraints.
- Repetition r rotates the four-condition list by r−1 positions, giving a prespecified order that distributes some order effects. The default 3 repetitions are not a fully balanced hardware experimental design.

The existing loader reads the complete CSV, constructs all three splits, and checks masks. Therefore, this tool does not claim that no bytes belonging to test data are read. It calls only the original `train()`: no test predictions, no test loss, and no selection of parameters or checkpoints using test performance.

## Meaning of the timings

The primary metric, **`process_wall_seconds`**, is total wall-clock time from starting a fresh Python subprocess until it exits. It includes dependency imports, data loading and scaling, Ridge fitting, initialization, optimization steps, validation, checkpoint saving, and loading two fresh models to verify identical validation predictions. It is neither pure GPU kernel time nor steady-state throughput.

`train_call_wall_seconds` measures the existing training-function call and final device synchronization. It excludes subprocess import overhead but still includes Ridge, validation, saving, and reloading. Existing validation/reload prediction uses the NumPy CPU implementation, so the complete workflow contains CPU stages even when neural training runs on CUDA.

`step_interval_estimate` is an auxiliary diagnostic only. Cumulative seconds in the training log are recorded before validation at the current step, so adjacent differences may include validation from the **previous** step. The script checks fields, consecutive step numbers, and monotonic time; excludes the first 3 training steps and intervals with a validation record at either endpoint; and reports the remaining differences and their median. These intervals still include Python, optimizer, transfer, and logging overhead. They must not be called GPU kernel throughput or online latency.

## Saving and reading results

`profile_manifest.json` records the fixed configuration, source and data hashes, hardware information, CUDA availability, scheduling order, and check boundaries. `profile_runs.csv` and `profile_summary.json` list every total runtime, the median of the three repetitions per condition, and auxiliary timings. Conditions with unavailable CUDA or a failed CUDA capability probe explicitly record `skipped`, a reason, and null times; results are neither fabricated nor replaced with CPU runs. If CUDA is detected but GPU process-occupancy queries are unavailable, execution refuses to start.

Each `runs/repeatXX_<device>_debug_<on|off>/` retains the requested configuration, launch environment, complete stdout/stderr, before/after idle snapshots, process time, and work-function time. Its `training/` directory retains the original training configuration, data manifest, environment, per-step log, checkpoint, validation reload check, and training summary. Before completion, the tool strictly verifies training steps, validation-selection evidence, checkpoint hashes, and debug/thread settings. If source code or data change during the comparison, no completion report is published.

Report all four conditions' individual values and medians first, along with the machine, step count, and workflow scope above. Even if CPU is faster in a condition, that supports only a shorter runtime for this configuration and implementation's short training workflow. It does not prove that the model is generally slower on GPU, and cannot establish GPU performance of the NumPy online executor or the paper's total resource advantage.
