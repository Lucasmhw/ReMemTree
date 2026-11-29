"""Authenticate all Exchange choices, freeze tests, and retain all comparisons."""
import argparse
import csv
from pathlib import Path
import numpy as np
from rememtree.evaluate_baseline import evaluate_baseline
from rememtree.utils import save_json, sha256
from evaluate_spectrum_study import evaluate as evaluate_own
import run_exchange_pooling as study


def rows(path):
    with Path(path).open(newline='', encoding='utf-8') as handle: return list(csv.DictReader(handle))


def validate_all(root, plan):
    root = Path(root); checked = set()
    first = study.read(root/'selections/stage1.json')
    if [r['candidate'] for r in first['candidates']] != list(range(12)): raise ValueError('Early coverage differs')
    def check(row, expected, key, baseline=False):
        if row['config'] != expected or row['key'] != key: raise ValueError('Training config differs')
        summary = study.validate(root/'training'/key, expected, baseline)
        if row['summary'] != summary or row['score'] != study.score(summary): raise ValueError('Training summary differs')
        checked.add(key)
    for row in first['candidates']:
        check(row, study.config(plan['candidates'][row['candidate']], plan['stage1'], study.SEEDS[0]), f"own/stage1/candidate_{row['candidate']:02d}")
    survivors = [r['candidate'] for r in study.choose(first['candidates'], 3)]
    if survivors != first['survivors']: raise ValueError('Early promotion differs')
    second = study.read(root/'selections/stage2.json')
    if [r['candidate'] for r in second['candidates']] != survivors: raise ValueError('Full-data candidate coverage differs')
    for row in second['candidates']:
        check(row, study.config(plan['candidates'][row['candidate']], plan['stage2'], study.SEEDS[0]), f"own/stage2/candidate_{row['candidate']:02d}")
    best = study.choose(second['candidates'])[0]
    own = study.read(root/'selections/own.json')
    if own['winner'] != best['candidate'] or second['winner'] != best['candidate'] or [r['seed'] for r in own['selected']] != list(study.SEEDS):
        raise ValueError('Own winner or seed coverage differs')
    for row in own['selected']:
        key = best['key'] if row['seed'] == study.SEEDS[0] else f"own/replicate_{row['seed']}"
        check(row, {**best['config'], 'seed': row['seed']}, key)
    baseline = study.read(root/'selections/DLinear.json')
    if [r['candidate'] for r in baseline['candidates']] != list(range(4)): raise ValueError('Baseline grid differs')
    for row in baseline['candidates']:
        expected = {**plan['baseline'], 'lookback': best['config']['lookback'], 'lr': study.RATES[row['candidate']], 'seed': study.SEEDS[0]}
        check(row, expected, f"baseline/candidate_{row['candidate']:02d}", True)
    winner = study.choose(baseline['candidates'])[0]
    if baseline['winner'] != winner['candidate'] or [r['seed'] for r in baseline['selected']] != list(study.SEEDS):
        raise ValueError('Baseline winner differs')
    for row in baseline['selected']:
        key = winner['key'] if row['seed'] == study.SEEDS[0] else f"baseline/replicate_{row['seed']}"
        check(row, {**winner['config'], 'seed': row['seed']}, key, True)
    actual = {p.parent.relative_to(root/'training').as_posix() for p in (root/'training').rglob('training_summary.json')}
    if checked != actual or len(checked) != 23: raise ValueError('Training coverage differs')
    statuses = [study.read(f) for f in (root/'status').rglob('*.json')]
    if len(statuses) != 23 or any(s['state'] != 'complete' for s in statuses): raise ValueError('Incomplete jobs')
    if study.read(root/'complete.json') != dict(passed=True, jobs=23, plan_sha256=sha256(root/'plan.json'), test_predictions=False):
        raise ValueError('Training completion identity differs')
    return own['selected'], baseline['selected'], checked


def freeze(root, output):
    root, output = Path(root).resolve(), Path(output).resolve(); p = study.verify(root)
    own, baseline, checked = validate_all(root, p); entries = []
    for model, selected, variants in [('Spectrum-pooled', own, ('full', 'reference', 'instant')), ('DLinear-fresh', baseline, ('primary',))]:
        for row in selected:
            for variant in variants:
                checkpoint = root/'training'/row['key']/'checkpoint.pt'
                entries.append(dict(dataset='exchange_rate', model=model, variant=variant, seed=row['seed'], config=row['config'],
                    checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint), output_key=f"{model}/{variant}/{row['seed']}"))
    files = {str(root/'plan.json'): sha256(root/'plan.json')}
    for key in checked:
        for name in ('checkpoint.pt', 'training_summary.json', 'train_log.csv', 'config.json', 'reload_check.json', 'data_manifest.json'):
            path = root/'training'/key/name; files[str(path)] = sha256(path)
    for path in (root/'selections').glob('*.json'): files[str(path)] = sha256(path)
    for name in ('scripts/evaluate_exchange_pooling.py', 'scripts/evaluate_spectrum_study.py', 'scripts/run_solar_study.py', 'src/rememtree/evaluate_baseline.py',
                 'reports/fidelity_results/comparisons.csv', 'reports/fidelity_results/aggregate.csv'):
        files[str(study.PROJECT/name)] = sha256(study.PROJECT/name)
    study.immutable(output/'plan.json', dict(study_root=str(root), data_root=p['data_root'], tslib_root=p['tslib_root'], entries=entries,
        files_sha256=files, selected_before_test=True, expected_evaluations=12, training_plan_sha256=sha256(root/'plan.json'),
        scope='Continued development on the observed historical test; all configurations chosen using train/validation only'))
    print({'test_entries_frozen': len(entries), 'training_jobs_checked': len(checked)})


def verify(output):
    p = study.read(Path(output)/'plan.json'); study.verify(p['study_root'])
    for name, expected in p['files_sha256'].items():
        if sha256(name) != expected: raise ValueError('Frozen test dependency changed: '+name)
    return p


def write_csv(path, records):
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)


def comparison_rows(aggregate):
    own = next(r for r in aggregate if r['variant'] == 'full')
    baseline = next(r for r in aggregate if r['variant'] == 'primary')
    historical = next(r for r in rows(study.PROJECT/'reports/fidelity_results/comparisons.csv') if r['dataset'] == 'exchange_rate' and r['comparator'] == 'DLinear')
    previous = next(r for r in rows(study.PROJECT/'reports/fidelity_results/aggregate.csv') if r['dataset'] == 'exchange_rate' and r['model'] == 'full')
    comparators = [('DLinear-historical', float(historical['previous_mse']), float(historical['previous_mae'])),
                   ('DLinear-fresh', float(baseline['mse']), float(baseline['mae'])),
                   ('Spectrum-previous', float(previous['mse']), float(previous['mae']))]
    a, b = float(own['mse']), float(own['mae'])
    return [dict(comparator=name, own_mse=a, own_mae=b, comparator_mse=x, comparator_mae=y,
                 mse_improvement_percent=100*(x-a)/x, mae_improvement_percent=100*(y-b)/y, both_lower=a<x and b<y)
            for name, x, y in comparators]


def run(output):
    output = Path(output).resolve(); plan = verify(output); results = []
    for entry in plan['entries']:
        target = output/entry['output_key']
        if entry['model'] == 'Spectrum-pooled': metric = evaluate_own(entry, output)['metrics']
        else:
            if (target/'metrics.json').exists(): raise FileExistsError('Prior baseline evaluation preserved')
            evaluate_baseline(entry['checkpoint'], target, 'test', dict(device='cpu', data_root=plan['data_root'],
                tslib_root=plan['tslib_root'], eval_batch_size=128, threads=1, debug=True))
            metric = study.read(target/'metrics.json')
        row = dict(dataset='exchange_rate', model=entry['model'], variant=entry['variant'], seed=entry['seed'],
                   mse=metric['mse'], mae=metric['mae'], output_key=entry['output_key'])
        results.append(row); print(row, flush=True)
    write_csv(output/'per_seed.csv', results); aggregate = []
    for model, variant in dict.fromkeys((r['model'], r['variant']) for r in results):
        chosen = [r for r in results if (r['model'], r['variant']) == (model, variant)]
        if len(chosen) != 3: raise ValueError('Three seeds required')
        row = dict(model=model, variant=variant)
        for key in ('mse', 'mae'):
            values = [r[key] for r in chosen]; row[key] = float(np.mean(values)); row[key+'_sd'] = float(np.std(values, ddof=1))
        aggregate.append(row)
    comparisons = comparison_rows(aggregate)
    write_csv(output/'aggregate.csv', aggregate); write_csv(output/'comparisons.csv', comparisons)
    save_json(output/'complete.json', dict(passed=True, evaluations=12, plan_sha256=sha256(output/'plan.json'),
        aggregate_sha256=sha256(output/'aggregate.csv'), comparisons=comparisons))
    print(comparisons, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['plan', 'run', 'verify']); p.add_argument('--root')
    p.add_argument('--output', required=True); a = p.parse_args()
    if a.action == 'plan': freeze(a.root, a.output)
    elif a.action == 'run': run(a.output)
    else: verify(a.output)
