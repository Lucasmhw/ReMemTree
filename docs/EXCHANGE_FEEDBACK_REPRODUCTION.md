# Reproduce the Exchange feedback extensions

Restore the phase-ten parent artifacts and the complete phase-eleven/twelve
readout artifacts. Use the pinned environment, the unchanged real Exchange
CSV, `PYTHONPATH=src`, and one OMP/MKL/OpenBLAS thread. The same eight channels,
70/10/20 split, 64-step context and single-vector t+4 target are required.
Output directories must be fresh. These are continued-development studies on
an already observed historical test.

For a new innovation-memory search, use the corrected v2 exporter:

```bash
python -m pytest tests/test_innovation.py tests/test_feedback_gate.py -q
python scripts/run_exchange_innovation_v2.py plan --root results/phase13/study
python scripts/run_exchange_innovation_v2.py run --root results/phase13/study
python scripts/evaluate_exchange_innovation.py plan --root results/phase13/study --output results/phase13/evaluation
python scripts/evaluate_exchange_innovation.py run --output results/phase13/evaluation
python scripts/verify_exchange_feedback.py --phase 13 --data-root /path/to/data --output results/phase13/independent_verification.json
python scripts/publish_exchange_feedback.py --phase 13
```

The archived v1 run completed all 228 validation streams but its first export
was rejected by PyTorch's safe loader because the selection record contained
NumPy scalar metadata. The unchanged selected fit arrays were re-exported with
`finalize_innovation_checkpoints.py --root results/phase13/study`. Both the
failed file and the repair receipt remain in the archive. The v2 exporter
converts those metadata scalars to Python floats before saving; it does not
change fitting, prediction, candidate ordering or the validation score.

The signed-feedback gate is a separate study using fixed providers:

```bash
python scripts/run_exchange_feedback_gate.py plan --root results/phase15/study
python scripts/run_exchange_feedback_gate.py run --root results/phase15/study
python scripts/evaluate_exchange_feedback_gate.py plan --root results/phase15/study --output results/phase15/evaluation
python scripts/evaluate_exchange_feedback_gate.py run --output results/phase15/evaluation
python scripts/verify_exchange_feedback.py --phase 15 --data-root /path/to/data --output results/phase15/independent_verification.json
python scripts/publish_exchange_feedback.py --phase 15
```

All 444 validation streams are retained. The test-freezing command recomputes
every stream, the chosen configuration and fixed provider identities before
creating test entries. The predictor then reloads each checkpoint twice for
full, reference and static-parent interventions. It updates only causal gate
state from observations already available at the prediction origin; it never
updates neural parameters on the test data.

For fresh prediction without fitting:

```bash
python scripts/predict_feedback.py --checkpoint results/phase15/study/selected/seed_20261130/checkpoint.pt --data-root /path/to/data --split test --output results/fresh_feedback_prediction
```

This command reads a complete file for convenience but processes feedback in
chronological order. At t, only the forecast issued at t-4 has just matured.
The verifier additionally perturbs future observations and all target arrays
and requires earlier predictions to remain identical. It can run on Windows
after artifact restoration by remapping saved server paths to the local project.

See the [innovation protocol](EXCHANGE_INNOVATION_PROTOCOL.md) and the
[signed-gate protocol](EXCHANGE_FEEDBACK_GATE_PROTOCOL.md). The latter uses
standard exponential weighting and does not claim a new general Hedge theorem.
All losses, controls, unsuccessful candidates and per-seed test values remain
available. Small mean improvements do not establish significance or universal
dominance; the conditional block diagnostics omit research-selection uncertainty.
