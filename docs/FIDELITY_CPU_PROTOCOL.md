# CPU execution amendment

Phase eight is a fresh execution of the staged protocol in FIDELITY_PROTOCOL.md.
All 84 jobs use CPU with one PyTorch/BLAS thread per process, anomaly detection,
finite loss/gradient checks and deterministic settings. Candidate settings,
fractions, sampling seeds, model seeds, promotion rules, losses, chronological
splits and horizons are unchanged. Every candidate is retrained; no GPU weights
or partial optimizer state are silently carried into the CPU study.

This amendment was made before any phase-six or phase-seven test prediction.
A synthetic step-timing diagnostic under the actual concurrent GPU workload
measured 0.0312 seconds CPU versus 0.3185 seconds CUDA for p=7, L=64, width=128,
batch=128, and 0.0750 versus 0.7859 seconds for p=21, L=32, width=64. Both used
anomaly detection and the same model arithmetic. Five warm-up steps preceded 20
timed steps. CUDA synchronization surrounded each measured step. These are
contended debug-workload measurements, not isolated GPU benchmarks, end-to-end
speedup measurements, or universal CPU superiority claims.

The earlier GPU studies and all completed/partial trials remain in their original
directories. A termination receipt records affected processes and progress;
completed checkpoints and unsuccessful or interrupted trials are not deleted.
Those abandoned computations are additional development cost. The planned 40%
step and 53.33% scored-origin reductions compare the CPU staged search against
its specified hypothetical flat budget; they do not erase earlier expenditure.

Final test inference uses the three full-data CPU winners per dataset, two fresh
checkpoint loads, and all six original tasks. Historical official baselines are
retained, with their different optimization budgets disclosed. No universal
improvement or independent confirmation is assumed in advance.
