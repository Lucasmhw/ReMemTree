"""Authenticate every Solar promotion, freeze selected weights, then test all entries."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
from rememtree.context import scores
from rememtree.data import load_dataset, Scaler
from rememtree.evaluate_baseline import evaluate_baseline
from rememtree.sampling import temporal_pool
from rememtree.utils import save_json, sha256
from evaluate_spectrum_study import evaluate as evaluate_own, validate_run
import run_solar_study as study


def validate(root, row, expected, key, baseline=False):
    if row['config'] != expected or row['key'] != key:
        raise ValueError('Config/key differs from frozen training plan')
    directory = root/'training'/key
    summary = study.validate_job(directory, expected, baseline)
    if summary != row['summary'] or study.score(summary) != row['score']:
        raise ValueError('Stored candidate score or summary differs')
    if not baseline:
        validate_run(directory, expected)
        ids = np.load(directory/'training_origin_ids.npy')
        if not np.array_equal(ids, temporal_pool(36788, expected['sample_fraction'], expected['sample_seed'])):
            raise ValueError('Sampling differs from the fixed timeline')
        if sha256(directory/'training_origin_ids.npy') != summary['pool_sha256']:
            raise ValueError('Sample identity changed')
    else:
        with (directory/'train_log.csv').open(newline='', encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))
        if [int(r['step']) for r in rows] != list(range(1, expected['steps']+1)):
            raise ValueError('Baseline step log incomplete')
        candidates = [(float(r['val_selection_score']), int(r['step'])) for r in rows if r.get('val_selection_score')]
        if not all(math.isfinite(x[0]) for x in candidates) or min(candidates) != (row['score'], summary['best_step']):
            raise ValueError('Baseline checkpoint is not the earliest validation minimum')
    return directory


def freeze(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    plan = study.verify(root)
    if study.read(root/'complete.json') != {'passed': True, 'jobs': 46, 'plan_sha256': sha256(root/'plan.json'), 'test_predictions': False}:
        raise ValueError('Training not complete')
    files = {str(root/'plan.json'): sha256(root/'plan.json'), str(root/'complete.json'): sha256(root/'complete.json')}
    directories, entries = set(), []
    own = study.read(root/'selections/own.json')
    first = own['stage1']
    if [r['candidate'] for r in first] != list(range(9)):
        raise ValueError('Early candidate coverage differs')
    for row in first:
        cfg = study.own_config(plan['own_candidates'][row['candidate']], plan['stage1'], study.SEEDS[0], 20261203, 'stage1')
        directories.add(validate(root, row, cfg, f"own/stage1/candidate_{row['candidate']:02d}"))
    survivors = [r['candidate'] for r in study.choose(first, 2)]
    if [r['candidate'] for r in own['stage2']] != survivors:
        raise ValueError('Promotion differs')
    for row in own['stage2']:
        if [r['sample_seed'] for r in row['replicas']] != [20261204, 20261205]:
            raise ValueError('Sample-draw coverage differs')
        for trial in row['replicas']:
            cfg = study.own_config(plan['own_candidates'][row['candidate']], plan['stage2'], study.SEEDS[0], trial['sample_seed'], 'stage2')
            directories.add(validate(root, trial, cfg, f"own/stage2/candidate_{row['candidate']:02d}/sample_{trial['sample_seed']}"))
        values = [r['score'] for r in row['replicas']]
        if float(np.mean(values)+.25*np.std(values, ddof=1)) != row['score']:
            raise ValueError('Two-draw selection arithmetic differs')
    winner = study.choose(own['stage2'])[0]['candidate']
    if own['winner'] != winner or [r['seed'] for r in own['selected']] != list(study.SEEDS):
        raise ValueError('Full-data winner or seed coverage differs')
    for row in own['selected']:
        cfg = study.own_config(plan['own_candidates'][winner], plan['stage3'], row['seed'], 20261206, 'stage3')
        directory = validate(root, row, cfg, f"own/stage3/seed_{row['seed']}")
        directories.add(directory)
        for variant in ('full', 'reference', 'instant'):
            entries.append(dict(dataset='solar_energy', model='Spectrum', seed=row['seed'], variant=variant,
                config=cfg, checkpoint=str(directory/'checkpoint.pt'), checkpoint_sha256=sha256(directory/'checkpoint.pt'),
                output_key=f"own/{variant}/{row['seed']}"))
    for model in study.MODELS:
        selection = study.read(root/'selections'/f'{model}.json')
        if [r['candidate'] for r in selection['candidates']] != list(range(4)):
            raise ValueError('Baseline search coverage differs')
        for row in selection['candidates']:
            cfg = {**plan['baseline'], 'baseline': model, 'lr': study.RATES[row['candidate']], 'seed': study.SEEDS[0]}
            directories.add(validate(root, row, cfg, f"baselines/{model}/candidate_{row['candidate']:02d}", True))
        best = study.choose(selection['candidates'])[0]
        if best['candidate'] != selection['winner'] or [r['seed'] for r in selection['selected']] != list(study.SEEDS):
            raise ValueError('Baseline selected winner or seed coverage differs')
        for row in selection['selected']:
            if row['candidate'] != best['candidate']:
                raise ValueError('Baseline replica changed candidate')
            cfg = {**best['config'], 'seed': row['seed']}
            key = best['key'] if row['seed'] == study.SEEDS[0] else f"baselines/{model}/replicate_{row['seed']}"
            directory = validate(root, row, cfg, key, True)
            directories.add(directory)
            entries.append(dict(dataset='solar_energy', model=model, seed=row['seed'], variant='primary', config=cfg,
                checkpoint=str(directory/'checkpoint.pt'), checkpoint_sha256=sha256(directory/'checkpoint.pt'),
                output_key=f"baselines/{model}/{row['seed']}"))
    actual = {p.parent for p in (root/'training').rglob('training_summary.json')}
    if len(directories) != 46 or directories != actual or len(entries) != 24:
        raise ValueError('Unaccounted training or evaluation coverage')
    for directory in directories:
        for name in ('config.json', 'training_summary.json', 'checkpoint.pt', 'train_log.csv', 'reload_check.json', 'data_manifest.json'):
            files[str(directory/name)] = sha256(directory/name)
    for file in (root/'selections').glob('*.json'):
        files[str(file)] = sha256(file)
    for relative in ('scripts/evaluate_solar_study.py', 'scripts/evaluate_spectrum_study.py', 'src/rememtree/evaluate_baseline.py'):
        files[str(study.PROJECT/relative)] = sha256(study.PROJECT/relative)
    study.immutable(output/'plan.json', {'study_root': str(root), 'data_root': plan['data_root'], 'tslib_root': plan['tslib_root'],
          'entries': entries, 'files_sha256': files, 'expected_evaluations': 24, 'primary_models': ['Spectrum', *study.MODELS],
          'metric': 'Full test origins and all 137 channels; unclipped training-standardized true targets',
          'selected_before_test': True, 'training_plan_sha256': sha256(root/'plan.json')})
    print({'frozen_entries': len(entries), 'training_jobs_verified': len(directories)})


def verify(output):
    plan = study.read(Path(output)/'plan.json')
    study.verify(plan['study_root'])
    for name, expected in plan['files_sha256'].items():
        if sha256(name) != expected:
            raise ValueError('Frozen evaluation dependency changed: '+name)
    return plan


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def run(output):
    output = Path(output).resolve(); plan = verify(output); rows = []
    for entry in plan['entries']:
        target = output/entry['output_key']
        if entry['model'] == 'Spectrum':
            result = evaluate_own(entry, output)
            metric = result['metrics']
        else:
            if not (target/'metrics.json').exists():
                evaluate_baseline(entry['checkpoint'], target, 'test', {'device': 'cuda', 'data_root': plan['data_root'],
                    'tslib_root': plan['tslib_root'], 'eval_batch_size': 128, 'threads': 1, 'debug': True})
            metric = study.read(target/'metrics.json')
            if metric['checkpoint_sha256'] != entry['checkpoint_sha256'] or not study.read(target/'evaluation_reload_check.json')['passed']:
                raise ValueError('Baseline test identity differs')
        rows.append(dict(dataset='solar_energy', model=entry['model'], variant=entry['variant'], seed=entry['seed'],
                         mse=metric['mse'], mae=metric['mae'], output_key=entry['output_key']))
        print(rows[-1], flush=True)
    write_csv(output/'per_seed.csv', rows)
    aggregate = []
    for model, variant in dict.fromkeys((r['model'], r['variant']) for r in rows):
        selected = [r for r in rows if (r['model'], r['variant']) == (model, variant)]
        if len(selected) != 3: raise ValueError('Aggregation must include three seeds')
        record = dict(dataset='solar_energy', model=model, variant=variant)
        for metric in ('mse', 'mae'):
            values = [r[metric] for r in selected]
            record[metric] = float(np.mean(values)); record[metric+'_sd'] = float(np.std(values, ddof=1))
        aggregate.append(record)
    write_csv(output/'aggregate.csv', aggregate)
    primary = next(r for r in aggregate if (r['model'], r['variant']) == ('Spectrum', 'full'))
    comparisons = [dict(comparator=r['model'], own_mse=primary['mse'], own_mae=primary['mae'], baseline_mse=r['mse'], baseline_mae=r['mae'],
                        mse_improvement_percent=100*(r['mse']-primary['mse'])/r['mse'], mae_improvement_percent=100*(r['mae']-primary['mae'])/r['mae'],
                        both_lower=primary['mse'] < r['mse'] and primary['mae'] < r['mae'])
                   for r in aggregate if r['variant'] == 'primary']
    write_csv(output/'comparisons.csv', comparisons)
    save_json(output/'complete.json', {'passed': True, 'evaluations': len(rows), 'plan_sha256': sha256(output/'plan.json'),
                                    'aggregate_sha256': sha256(output/'aggregate.csv'), 'comparisons': comparisons})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['plan', 'run', 'verify'])
    p.add_argument('--root'); p.add_argument('--output', required=True); a = p.parse_args()
    if a.action == 'plan': freeze(a.root, a.output)
    elif a.action == 'run': run(a.output)
    else: verify(a.output)
