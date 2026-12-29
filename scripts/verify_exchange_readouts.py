"""Portable verification of all validation choices and all saved test predictions."""
import argparse
from pathlib import Path
import numpy as np
import torch
from rememtree.context import ContextConfig, make_context_frame, scores
from rememtree.data import load_dataset, Scaler
from rememtree.spectrum import predict_spectrum
from rememtree.train_spectrum import load_spectrum
from rememtree.utils import save_json, sha256, environment
from audit_exchange_readout import local_path
from evaluate_exchange_readout import comparisons
from evaluate_exchange_pooling import rows
from run_solar_study import read


def verify(project, data_root, phase, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    if output.exists(): raise FileExistsError(output)
    if phase == 11:
        from audit_exchange_readout import audit
    elif phase == 12:
        from audit_exchange_robust import audit
    else: raise ValueError('Unsupported phase')
    root = project/f'results/phase{phase}/study'; evaluation = project/f'results/phase{phase}/evaluation'
    result = audit(project, root, data_root); test = read(evaluation/'plan.json')
    complete = read(root/'complete.json')
    if test['training_plan_sha256'] != sha256(root/'plan.json') or not test['selected_before_test']:
        raise ValueError('Test plan identity differs')
    for path, expected in test['files_sha256'].items():
        if sha256(local_path(project, path)) != expected: raise ValueError('Frozen file changed: '+path)
    keys = {(e['variant'], e['seed']) for e in test['entries']}
    if len(test['entries']) != 9 or keys != {(v, s) for v in ('full', 'reference', 'instant') for s in (20261130, 20261201, 20261202)}:
        raise ValueError('Test coverage differs')
    actual_rows = []; vectors = 0; max_difference = 0.
    for entry in test['entries']:
        checkpoint = local_path(project, entry['checkpoint'])
        if sha256(checkpoint) != entry['checkpoint_sha256']: raise ValueError('Checkpoint changed')
        model, payload = load_spectrum(checkpoint, double=True)
        selected = next(r for r in complete['selected'] if r['seed'] == entry['seed'])
        if entry['config'] != selected['config'] or payload['validation'] != selected['validation']:
            raise ValueError('Sealed fit metadata differs')
        if payload['validation_selection'] != complete['winner'] or 'optimizer_state_dict' in payload:
            raise ValueError('Sealed selection/optimizer metadata differs')
        raw = torch.load(local_path(project, selected['checkpoint']), map_location='cpu', weights_only=True)
        if payload['seal']['raw_checkpoint_sha256'] != selected['checkpoint_sha256']:
            raise ValueError('Raw-to-sealed provenance differs')
        for name, value in raw['state_dict'].items():
            if not torch.equal(payload['state_dict'][name], value): raise ValueError('Sealing changed weights')
        cfg = entry['config']; scaler = Scaler.from_dict(payload['data_manifest']['scaler'])
        segments, _, info = load_dataset('exchange_rate', data_root, 64, 4, 1000., scaler=scaler)
        if any(info[k] != payload['data_manifest'][k] for k in ('sha256', 'boundaries', 'columns', 'scaler')):
            raise ValueError('Test data differs')
        frame = make_context_frame(segments['test'], scaler, ContextConfig(**cfg['context']))
        directory = evaluation/entry['output_key']; saved = read(directory/'metrics.json')
        if saved['entry'] != entry or saved['predictions_sha256'] != sha256(directory/'predictions.npz') or saved['reload_max_abs_diff'] != 0.:
            raise ValueError('Prediction provenance/reload differs')
        with np.load(directory/'predictions.npz') as a:
            if a['prediction'].shape != (1514, 8): raise ValueError('Incomplete Exchange test')
            np.testing.assert_allclose(a['truth'], frame.truth, rtol=1e-12, atol=1e-14)
            np.testing.assert_array_equal(a['label_mask'], frame.label_mask)
            np.testing.assert_array_equal(a['origin_dates'], segments['test'].dates[:-4].astype(str))
            np.testing.assert_array_equal(a['target_dates'], segments['test'].dates[4:].astype(str))
            metric = scores(a['prediction'], a['truth'])
            if metric != saved['metrics']: raise ValueError('Metric arithmetic differs')
            fresh = predict_spectrum(model, frame, entry['variant'])
            np.testing.assert_allclose(fresh, a['prediction'], rtol=1e-6, atol=1e-7)
            max_difference = max(max_difference, float(np.max(np.abs(fresh-a['prediction']))))
            if entry['variant'] == 'reference':
                with np.load(project/'results/phase10/evaluation/Spectrum-pooled/reference/20261130/predictions.npz') as old:
                    np.testing.assert_array_equal(a['prediction'], old['prediction'])
                    np.testing.assert_array_equal(a['truth'], old['truth'])
            actual_rows.append(dict(variant=entry['variant'], seed=entry['seed'], **metric)); vectors += len(fresh)
    if rows(evaluation/'per_seed.csv') != [{k: str(v) for k, v in r.items()} for r in actual_rows]:
        raise ValueError('Per-seed table differs')
    aggregate = rows(evaluation/'aggregate.csv')
    if len(aggregate) != 3: raise ValueError('Aggregate coverage differs')
    for row in aggregate:
        group = [r for r in actual_rows if r['variant'] == row['variant']]
        for k in ('mse', 'mae'):
            if float(row[k]) != float(np.mean([r[k] for r in group])) or float(row[k+'_sd']) != float(np.std([r[k] for r in group], ddof=1)):
                raise ValueError('Aggregate arithmetic differs')
    compared = comparisons(project, aggregate)
    if rows(evaluation/'comparisons.csv') != [{k: str(v) for k, v in r.items()} for r in compared]:
        raise ValueError('Comparison arithmetic differs')
    expected = dict(passed=True, evaluations=9, plan_sha256=sha256(evaluation/'plan.json'),
        aggregate_sha256=sha256(evaluation/'aggregate.csv'), comparisons=compared, reference_identical_to_parent=True)
    if read(evaluation/'complete.json') != expected: raise ValueError('Test completion differs')
    result.update(phase=phase, evaluations=9, forecast_vectors=vectors, channels=8, fresh_prediction_max_abs_difference=max_difference,
        evaluation_plan_sha256=sha256(evaluation/'plan.json'), verifier_sha256=sha256(__file__), environment=environment())
    save_json(output, result); print(result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); p.add_argument('--data-root', required=True)
    p.add_argument('--phase', type=int, required=True); p.add_argument('--output', required=True)
    a = p.parse_args(); verify(a.project, a.data_root, a.phase, a.output)
