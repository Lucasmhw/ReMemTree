"""Independent real-label, selection, sampled-reference and metric checks."""
import argparse
from pathlib import Path
import numpy as np
import torch
from rememtree.context import ContextConfig, make_context_frame, scores
from rememtree.data import load_dataset
from rememtree.pooled_reference import fit_reference
from rememtree.sampling import sample_frame
from rememtree.utils import save_json, sha256
from evaluate_exchange_pooling import validate_all, comparison_rows, rows
from run_exchange_pooling import read


def verify(project, data_root, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    if output.exists(): raise FileExistsError(output)
    root = project/'results/phase10/study'; evaluation = project/'results/phase10/evaluation'
    plan, test = read(root/'plan.json'), read(evaluation/'plan.json')
    for name, expected in plan['source_sha256'].items():
        if sha256(project/name) != expected: raise ValueError('Source changed: '+name)
    own, baseline, checked = validate_all(root, plan)
    if test['training_plan_sha256'] != sha256(root/'plan.json') or not test['selected_before_test']:
        raise ValueError('Test plan identity differs')
    segments, scaler, info = load_dataset('exchange_rate', data_root, own[0]['config']['lookback'], 4, 1000.)
    if info['sha256'] != plan['data_manifest']['sha256'] or info['boundaries'] != plan['data_manifest']['boundaries']:
        raise ValueError('Task data differs')
    probe = project/'results/phase10/probe'; diagnostic = read(probe/'complete.json')
    if sha256(probe/'plan.json') != plan['probe_sha256']['plan.json'] or sha256(probe/'complete.json') != plan['probe_sha256']['complete.json']:
        raise ValueError('Probe identity differs')
    if [r['candidate'] for r in diagnostic['candidates']] != list(range(256)): raise ValueError('Probe coverage differs')
    for row in diagnostic['candidates']:
        values = [r['score'] for r in row['folds']]
        if len(values) != 4 or row['score'] != float(np.mean(values)+.25*np.std(values, ddof=1)):
            raise ValueError('Rolling score arithmetic differs')
        if sha256(probe/f"candidate_{row['candidate']:03d}.npz") != row['artifact_sha256']: raise ValueError('Probe arrays changed')
    selected = []; seen = set()
    for row in sorted(diagnostic['candidates'], key=lambda r: (r['score'], r['candidate'])):
        cfg = row['config']; key = tuple(cfg[k] for k in ('lookback', 'mode', 'coupling', 'recency_half_life'))
        if key in seen: continue
        selected.append(row); seen.add(key)
        if len(selected) == 3: break
    if selected != diagnostic['selected']: raise ValueError('Rolling winner selection differs')
    reference_count = 0
    for key in sorted(checked):
        if not key.startswith('own/'): continue
        directory = root/'training'/key; cfg = read(directory/'config.json')
        own_segments, own_scaler, _ = load_dataset('exchange_rate', data_root, cfg['lookback'], 4, 1000.)
        frame = make_context_frame(own_segments['train'], own_scaler, ContextConfig(**cfg['context']))
        pool = np.load(directory/'training_origin_ids.npy')
        spec = {**cfg['reference'], 'ridge': cfg['reference']['ridge']*len(pool)/len(frame.x)}
        recomputed = fit_reference(sample_frame(frame, pool), origin_ids=pool, **spec).astype(np.float32)
        payload = torch.load(directory/'checkpoint.pt', map_location='cpu', weights_only=True)
        np.testing.assert_allclose(recomputed, payload['state_dict']['base_weight'].numpy(), rtol=1e-6, atol=1e-7)
        reference_count += 1
    mapping = {(model, r['seed']): r for model, selected in [('Spectrum-pooled', own), ('DLinear-fresh', baseline)] for r in selected}
    expected_keys = {(m, v, s) for m, variants in [('Spectrum-pooled', ('full', 'reference', 'instant')), ('DLinear-fresh', ('primary',))]
                     for v in variants for s in (20261130, 20261201, 20261202)}
    if len(test['entries']) != 12 or {(e['model'], e['variant'], e['seed']) for e in test['entries']} != expected_keys:
        raise ValueError('Test entry coverage differs')
    truth = (segments['test'].raw[4:]-scaler.mean)/scaler.std; actual_rows = []; forecast_vectors = 0
    for entry in test['entries']:
        selected = mapping[entry['model'], entry['seed']]; checkpoint = root/'training'/selected['key']/'checkpoint.pt'
        if entry['config'] != selected['config'] or entry['checkpoint'].split('/training/', 1)[1] != selected['key']+'/checkpoint.pt':
            raise ValueError('Test checkpoint was not validation-selected')
        if entry['checkpoint_sha256'] != sha256(checkpoint): raise ValueError('Checkpoint changed')
        directory = evaluation/entry['output_key']; record = read(directory/'metrics.json')
        with np.load(directory/'predictions.npz') as a:
            if entry['model'] == 'Spectrum-pooled':
                prediction, target, date = a['prediction'], a['truth'], a['target_dates']; metric = record['metrics']
                if record['entry'] != entry or record['reload_max_abs_diff'] != 0. or record['predictions_sha256'] != sha256(directory/'predictions.npz'):
                    raise ValueError('Own identity or reload differs')
                np.testing.assert_array_equal(a['label_mask'], segments['test'].label_mask[4:])
            else:
                prediction, target, date = a['y_pred'], a['y_true'], a['target_date']; metric = record
                reload = read(directory/'evaluation_reload_check.json')
                if not reload['passed'] or reload['max_abs_diff'] != 0. or reload['checkpoint_sha256'] != entry['checkpoint_sha256']:
                    raise ValueError('Baseline reload differs')
            if prediction.shape != truth.shape: raise ValueError('Incomplete test predictions')
            np.testing.assert_allclose(target, truth, rtol=1e-12, atol=1e-14)
            np.testing.assert_array_equal(date, segments['test'].dates[4:].astype(str))
            actual = scores(prediction, target)
            if any(actual[k] != metric[k] for k in actual): raise ValueError('Metric arithmetic differs')
            actual_rows.append(dict(dataset='exchange_rate', model=entry['model'], variant=entry['variant'], seed=entry['seed'],
                                    **actual, output_key=entry['output_key']))
            forecast_vectors += len(target)
    if rows(evaluation/'per_seed.csv') != [{k: str(v) for k, v in row.items()} for row in actual_rows]:
        raise ValueError('Published seed metrics differ')
    aggregate = rows(evaluation/'aggregate.csv')
    if len(aggregate) != 4: raise ValueError('Aggregate coverage differs')
    for row in aggregate:
        chosen = [r for r in actual_rows if (r['model'], r['variant']) == (row['model'], row['variant'])]
        if len(chosen) != 3: raise ValueError('Missing seed')
        for key in ('mse', 'mae'):
            values = [r[key] for r in chosen]
            if float(row[key]) != float(np.mean(values)) or float(row[key+'_sd']) != float(np.std(values, ddof=1)):
                raise ValueError('Aggregate arithmetic differs')
    comparisons = comparison_rows(aggregate)
    if rows(evaluation/'comparisons.csv') != [{k: str(v) for k, v in row.items()} for row in comparisons]: raise ValueError('Comparison arithmetic differs')
    if read(evaluation/'complete.json') != dict(passed=True, evaluations=12, plan_sha256=sha256(evaluation/'plan.json'),
        aggregate_sha256=sha256(evaluation/'aggregate.csv'), comparisons=comparisons): raise ValueError('Completion identity differs')
    result = dict(passed=True, training_runs=23, references_refit=reference_count, reference_candidates=256, evaluations=12,
        forecast_vectors=forecast_vectors, channels=truth.shape[1], training_plan_sha256=sha256(root/'plan.json'),
        evaluation_plan_sha256=sha256(evaluation/'plan.json'), verifier_sha256=sha256(__file__))
    save_json(output, result); print(result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); p.add_argument('--data-root', required=True)
    p.add_argument('--output', required=True); a = p.parse_args(); verify(a.project, a.data_root, a.output)
