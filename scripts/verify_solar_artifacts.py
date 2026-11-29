"""Portable independent arithmetic, real-label, scaler and selection checks."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
import torch
from rememtree.context import scores
from rememtree.data import load_dataset
from rememtree.sampling import temporal_pool
from rememtree.utils import save_json, sha256
from evaluate_solar_study import validate
from run_solar_study import read, choose, own_config, SEEDS, MODELS, RATES


def verify(project, data_root, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    if output.exists(): raise FileExistsError(output)
    root, evaluation = project/'results/phase9/study', project/'results/phase9/evaluation'
    plan, test = read(root/'plan.json'), read(evaluation/'plan.json')
    if test.get('selected_before_test') is not True or test.get('expected_evaluations') != 24:
        raise ValueError('Frozen evaluation protocol differs')
    statuses = [read(p) for p in (root/'status').rglob('*.json')]
    if len(statuses) != 46 or any(s['state'] != 'complete' for s in statuses):
        raise ValueError('Training completion records differ')
    for name, expected in plan['source_sha256'].items():
        if sha256(project/name) != expected: raise ValueError('Training source differs: '+name)
    if test['training_plan_sha256'] != sha256(root/'plan.json'): raise ValueError('Plan differs')
    segments, scaler, manifest = load_dataset('solar_energy', data_root, 64, 4, 1000.)
    for key in ('sha256', 'columns', 'boundaries', 'p', 'horizon', 'lookback'):
        if manifest[key] != plan['data_manifest'][key]: raise ValueError('Data task differs: '+key)
    for key in ('mean', 'std'):
        np.testing.assert_allclose(scaler.to_dict()[key], plan['data_manifest']['scaler'][key], rtol=1e-12, atol=1e-14)
    val = segments['val']
    normalizers = scores((val.raw[:-4]-scaler.mean)/scaler.std, (val.raw[4:]-scaler.mean)/scaler.std)
    for key in normalizers:
        if not math.isclose(normalizers[key], plan['normalizers'][key], rel_tol=1e-12, abs_tol=1e-14):
            raise ValueError('Validation normalizer differs')
    checked = set(); expected_selected = {}; own = read(root/'selections/own.json')
    for row in own['stage1']:
        cfg = own_config(plan['own_candidates'][row['candidate']], plan['stage1'], SEEDS[0], 20261203, 'stage1')
        checked.add(validate(root, row, cfg, f"own/stage1/candidate_{row['candidate']:02d}"))
    if [r['candidate'] for r in own['stage1']] != list(range(9)): raise ValueError('Early candidate coverage differs')
    survivors = [r['candidate'] for r in choose(own['stage1'], 2)]
    if [r['candidate'] for r in own['stage2']] != survivors: raise ValueError('Promotion differs')
    for row in own['stage2']:
        if [r['sample_seed'] for r in row['replicas']] != [20261204, 20261205]: raise ValueError('Medium-draw coverage differs')
        for trial in row['replicas']:
            cfg = own_config(plan['own_candidates'][row['candidate']], plan['stage2'], SEEDS[0], trial['sample_seed'], 'stage2')
            checked.add(validate(root, trial, cfg, f"own/stage2/candidate_{row['candidate']:02d}/sample_{trial['sample_seed']}"))
        values = [r['score'] for r in row['replicas']]
        if float(np.mean(values)+.25*np.std(values, ddof=1)) != row['score']: raise ValueError('Promotion arithmetic differs')
    winner = choose(own['stage2'])[0]['candidate']
    if winner != own['winner'] or [r['seed'] for r in own['selected']] != list(SEEDS): raise ValueError('Final own choice differs')
    for row in own['selected']:
        cfg = own_config(plan['own_candidates'][winner], plan['stage3'], row['seed'], 20261206, 'stage3')
        checked.add(validate(root, row, cfg, f"own/stage3/seed_{row['seed']}"))
        expected_selected[('Spectrum', row['seed'])] = row
    for model in MODELS:
        selection = read(root/'selections'/f'{model}.json')
        if [r['candidate'] for r in selection['candidates']] != list(range(4)): raise ValueError('Baseline grid differs')
        for row in selection['candidates']:
            cfg = {**plan['baseline'], 'baseline': model, 'lr': RATES[row['candidate']], 'seed': SEEDS[0]}
            checked.add(validate(root, row, cfg, f"baselines/{model}/candidate_{row['candidate']:02d}", True))
        best = choose(selection['candidates'])[0]
        if selection['winner'] != best['candidate'] or [r['seed'] for r in selection['selected']] != list(SEEDS):
            raise ValueError('Baseline final choice differs')
        for row in selection['selected']:
            cfg = {**best['config'], 'seed': row['seed']}
            key = best['key'] if row['seed'] == SEEDS[0] else f"baselines/{model}/replicate_{row['seed']}"
            checked.add(validate(root, row, cfg, key, True))
            expected_selected[(model, row['seed'])] = row
    if checked != {p.parent for p in (root/'training').rglob('training_summary.json')} or len(checked) != 46:
        raise ValueError('Training coverage differs')
    counts = dict(training_runs=46, evaluations=0, forecast_vectors=0, channels=137, sample_pools=16)
    calculated = []
    expected_keys = {(model, variant, seed) for model, variants in [('Spectrum', ('full', 'reference', 'instant')),
                     *((m, ('primary',)) for m in MODELS)] for variant in variants for seed in SEEDS}
    if {(e['model'], e['variant'], e['seed']) for e in test['entries']} != expected_keys or len(test['entries']) != 24:
        raise ValueError('Test coverage differs')
    segment = segments['test']
    expected_truth = (segment.raw[4:]-scaler.mean)/scaler.std
    for entry in test['entries']:
        expected = expected_selected[(entry['model'], entry['seed'])]
        relative_checkpoint = entry['checkpoint'].split('/training/', 1)[1]
        if relative_checkpoint != expected['key']+'/checkpoint.pt' or entry['config'] != expected['config']:
            raise ValueError('Test entry is not the validation-selected checkpoint')
        checkpoint = root/'training'/relative_checkpoint
        if sha256(checkpoint) != entry['checkpoint_sha256']: raise ValueError('Test checkpoint changed')
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        for key in ('mean', 'std'):
            np.testing.assert_allclose(payload['data_manifest']['scaler'][key], scaler.to_dict()[key], rtol=1e-12, atol=1e-14)
        directory = evaluation/entry['output_key']; record = read(directory/'metrics.json')
        with np.load(directory/'predictions.npz') as a:
            if entry['model'] == 'Spectrum':
                prediction, truth, date = a['prediction'], a['truth'], a['target_dates']
                metric = record['metrics']
                np.testing.assert_array_equal(a['label_mask'], segment.label_mask[4:])
                np.testing.assert_array_equal(a['origin_dates'], segment.dates[:-4].astype(str))
                if record['reload_max_abs_diff'] != 0. or record['predictions_sha256'] != sha256(directory/'predictions.npz'):
                    raise ValueError('Own reload or prediction hash differs')
            else:
                prediction, truth, date = a['y_pred'], a['y_true'], a['target_date']
                metric = record
                np.testing.assert_array_equal(a['target_index'], np.arange(segment.global_start+4, segment.global_start+len(segment.raw)))
                reload = read(directory/'evaluation_reload_check.json')
                if (not reload['passed'] or reload['max_abs_diff'] != 0. or
                    reload['checkpoint_sha256'] != entry['checkpoint_sha256'] or
                    record['checkpoint_sha256'] != entry['checkpoint_sha256']):
                    raise ValueError('Baseline reload or checkpoint identity differs')
            if prediction.shape != (10508, 137): raise ValueError('Full forecast shape differs')
            np.testing.assert_allclose(truth, expected_truth, rtol=1e-12, atol=1e-14)
            np.testing.assert_array_equal(date, segment.dates[4:].astype(str))
            actual = scores(prediction, truth)
            for key in actual:
                if actual[key] != metric[key]: raise ValueError('Metric does not match prediction arrays')
            calculated.append({'model': entry['model'], 'variant': entry['variant'], 'seed': entry['seed'], **actual})
            counts['evaluations'] += 1; counts['forecast_vectors'] += len(prediction)
    with (evaluation/'per_seed.csv').open(newline='', encoding='utf-8') as handle:
        published = list(csv.DictReader(handle))
    if len(published) != 24: raise ValueError('Published row coverage differs')
    for saved, actual in zip(published, calculated):
        if saved['model'] != actual['model'] or saved['variant'] != actual['variant'] or int(saved['seed']) != actual['seed']:
            raise ValueError('Published evaluation identity differs')
        if any(float(saved[k]) != actual[k] for k in ('mse', 'mae')): raise ValueError('Published metric differs')
    with (evaluation/'aggregate.csv').open(newline='', encoding='utf-8') as handle:
        aggregate = list(csv.DictReader(handle))
    if len(aggregate) != 8: raise ValueError('Aggregate coverage differs')
    for saved in aggregate:
        subset = [r for r in calculated if (r['model'], r['variant']) == (saved['model'], saved['variant'])]
        if len(subset) != 3: raise ValueError('Mean does not include all three seeds')
        for key in ('mse', 'mae'):
            values = [r[key] for r in subset]
            if float(saved[key]) != float(np.mean(values)) or float(saved[key+'_sd']) != float(np.std(values, ddof=1)):
                raise ValueError('Mean or sample SD differs')
    primary = next(r for r in aggregate if (r['model'], r['variant']) == ('Spectrum', 'full'))
    comparisons = []
    for model in MODELS:
        row = next(r for r in aggregate if r['model'] == model)
        a, b, x, y = map(float, (primary['mse'], primary['mae'], row['mse'], row['mae']))
        comparisons.append(dict(comparator=model, own_mse=a, own_mae=b, baseline_mse=x, baseline_mae=y,
            mse_improvement_percent=100*(x-a)/x, mae_improvement_percent=100*(y-b)/y, both_lower=a<x and b<y))
    with (evaluation/'comparisons.csv').open(newline='', encoding='utf-8') as handle:
        saved_comparisons = list(csv.DictReader(handle))
    if saved_comparisons != [{k: str(v) for k, v in row.items()} for row in comparisons]:
        raise ValueError('Published baseline comparison arithmetic differs')
    complete = read(evaluation/'complete.json')
    if complete != dict(passed=True, evaluations=24, plan_sha256=sha256(evaluation/'plan.json'),
                        aggregate_sha256=sha256(evaluation/'aggregate.csv'), comparisons=comparisons):
        raise ValueError('Evaluation completion identity differs')
    result = dict(passed=True, **counts, training_plan_sha256=sha256(root/'plan.json'),
                  evaluation_plan_sha256=sha256(evaluation/'plan.json'), verifier_sha256=sha256(__file__),
                  scope='Read-only source, all training/promotions, fresh-load records, actual raw labels/scalers/dates and aggregate arithmetic')
    save_json(output, result); print(result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); p.add_argument('--data-root', required=True)
    p.add_argument('--output', required=True); a = p.parse_args(); verify(a.project, a.data_root, a.output)
