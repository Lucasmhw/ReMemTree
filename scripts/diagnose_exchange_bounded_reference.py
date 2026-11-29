"""Separate fixed local clipping, fitted reference and memory effects after testing."""
import argparse
import math
from pathlib import Path
import numpy as np
from rememtree.context import ContextConfig, make_context_frame, reference_predict, scores
from rememtree.data import load_dataset, Scaler
from rememtree.train_spectrum import load_spectrum
from rememtree.spectrum import predict_spectrum
from rememtree.utils import save_json, sha256, seed_everything
from run_exchange_pooling import read
from evaluate_exchange_pooling import rows


def run(project, data_root, output):
    project, output = Path(project), Path(output)
    if output.exists(): raise FileExistsError(output)
    phase = project/'results/phase10'; seed_everything(17, True, 1)
    first = read(phase/'study/selections/own.json')['selected'][0]
    checkpoint = phase/'study/training'/first['key']/'checkpoint.pt'; model, payload = load_spectrum(checkpoint, double=True)
    cfg = ContextConfig(**payload['context_config']); scaler = Scaler.from_dict(payload['data_manifest']['scaler'])
    segments, _, info = load_dataset('exchange_rate', data_root, model.cfg.lookback, 4, 1000., scaler=scaler)
    if info['sha256'] != payload['data_manifest']['sha256']: raise ValueError('Data changed')
    segment = segments['test']; frame = make_context_frame(segment, scaler, cfg)
    raw = (segment.raw[:-4]-scaler.mean)/scaler.std
    weight = np.zeros_like(model.base_weight.detach().numpy())
    weight[np.arange(8), np.arange(8)] = math.sqrt(model.cfg.lookback)
    bounded = reference_predict(frame, weight, cfg)
    fitted = predict_spectrum(model, frame, 'reference')
    with np.load(phase/'evaluation/Spectrum-pooled/reference/20261130/predictions.npz') as a:
        np.testing.assert_array_equal(fitted, a['prediction']); np.testing.assert_array_equal(frame.truth, a['truth'])
    full_row = next(r for r in rows(phase/'evaluation/aggregate.csv') if r['variant'] == 'full')
    metrics = dict(raw_persistence=scores(raw, frame.truth), bounded_local_persistence=scores(bounded, frame.truth),
        fitted_reference=scores(fitted, frame.truth), full_three_seed_mean={k: float(full_row[k]) for k in ('mse', 'mae')})
    changed = np.abs(raw-bounded) > 1e-8
    strata = []
    for name, mask in [('changed_by_local_bound', changed), ('unchanged_by_local_bound', ~changed)]:
        strata.append(dict(name=name, cells=int(mask.sum()), metrics={key: scores(pred, frame.truth, mask)
            for key, pred in [('raw_persistence', raw), ('bounded_local_persistence', bounded), ('fitted_reference', fitted)]} if mask.any() else None))
    result = dict(passed=True, metric_variants=metrics, input_defined_strata=strata,
        total_cells=int(changed.size), changed_cells=int(changed.sum()), changed_origins=int(changed.any(axis=1).sum()),
        fitted_vs_bounded_max_abs_difference=float(np.max(np.abs(fitted-bounded))),
        checkpoint_sha256=sha256(checkpoint), data_sha256=info['sha256'], source_sha256=sha256(__file__),
        interpretation='Fixed-checkpoint diagnostics; the local-bound rule uses only the current observed window, retains all targets and is not a separately trained model. No new hyperparameter choices are made on these results.')
    save_json(output, result); print(result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); p.add_argument('--data-root', required=True)
    p.add_argument('--output', required=True); a = p.parse_args(); run(a.project, a.data_root, a.output)
