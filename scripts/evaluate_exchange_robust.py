"""Seal accurate checkpoint metadata and freeze all three readout interventions."""
import argparse
from pathlib import Path
import numpy as np
import torch
from rememtree.utils import sha256, environment, save_json
from audit_exchange_robust import audit, seal_payload
from evaluate_spectrum_study import evaluate, write_csv
from evaluate_exchange_pooling import rows
from run_solar_study import read, immutable

PROJECT = Path(__file__).resolve().parents[1]
CODE = ('scripts/audit_exchange_robust.py', 'scripts/evaluate_exchange_robust.py',
        'scripts/evaluate_spectrum_study.py', 'src/rememtree/train_spectrum.py', 'src/rememtree/readout_refit.py', 'src/rememtree/robust_readout.py')


def freeze(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists(): raise FileExistsError('Existing evaluation preserved')
    complete = read(root/'complete.json'); data_root = complete['selected'][0]['config']['data_root']
    result = audit(PROJECT, root, data_root)
    immutable(output/'validation_audit.json', result)
    sources = {name: sha256(PROJECT/name) for name in CODE}
    entries = []
    for row in complete['selected']:
        raw = torch.load(row['checkpoint'], map_location='cpu', weights_only=True)
        payload = seal_payload(raw, row['validation'], complete['winner'], row['checkpoint_sha256'],
            sha256(output/'validation_audit.json'), environment(), sources)
        target = output/'sealed'/f"seed_{row['seed']}"/'checkpoint.pt'; target.parent.mkdir(parents=True)
        torch.save(payload, target)
        loaded = torch.load(target, map_location='cpu', weights_only=True)
        for key in raw['state_dict']:
            if not torch.equal(raw['state_dict'][key], loaded['state_dict'][key]): raise ValueError('Sealing changed weights')
        for variant in ('full', 'reference', 'instant'):
            entries.append(dict(dataset='exchange_rate', model='Spectrum-robust-readout', variant=variant, seed=row['seed'],
                config=row['config'], checkpoint=str(target), checkpoint_sha256=sha256(target),
                output_key=f"{variant}/{row['seed']}"))
    files = {str(p): sha256(p) for p in root.rglob('*') if p.is_file()}
    files.update({str(PROJECT/k): v for k, v in sources.items()})
    for p in (output/'sealed').rglob('checkpoint.pt'): files[str(p)] = sha256(p)
    for relative in ('reports/exchange_pooling/aggregate.csv', 'reports/exchange_pooling/comparisons.csv',
                     'results/phase10/evaluation/Spectrum-pooled/reference/20261130/predictions.npz'):
        files[str(PROJECT/relative)] = sha256(PROJECT/relative)
    files[str(output/'validation_audit.json')] = sha256(output/'validation_audit.json')
    immutable(output/'plan.json', dict(study_root=str(root), entries=entries, files_sha256=files,
        expected_evaluations=9, selected_before_test=True, training_plan_sha256=sha256(root/'plan.json'),
        scope='Continued development on a previously observed test; no independent confirmation claim',
        primary='Three-seed arithmetic mean, not a prediction ensemble; all test origins and channels retained'))
    print(dict(frozen_evaluations=len(entries), validation_audit=result))


def verify(output):
    plan = read(Path(output)/'plan.json')
    for path, expected in plan['files_sha256'].items():
        if sha256(path) != expected: raise ValueError('Frozen test dependency changed: '+path)
    return plan


def comparisons(project, aggregate):
    full = next(r for r in aggregate if r['variant'] == 'full')
    reference = next(r for r in aggregate if r['variant'] == 'reference')
    parent = rows(Path(project)/'reports/exchange_pooling/aggregate.csv')
    history = rows(Path(project)/'reports/exchange_pooling/comparisons.csv')
    fresh = next(r for r in parent if r['model'] == 'DLinear-fresh')
    old = next(r for r in history if r['comparator'] == 'DLinear-historical')
    previous = next(r for r in parent if r['variant'] == 'full')
    values = [('Fixed-reference', float(reference['mse']), float(reference['mae'])),
              ('DLinear-historical', float(old['comparator_mse']), float(old['comparator_mae'])),
              ('DLinear-fresh', float(fresh['mse']), float(fresh['mae'])),
              ('Unchanged-parent-full', float(previous['mse']), float(previous['mae']))]
    a, b = float(full['mse']), float(full['mae'])
    return [dict(comparator=name, own_mse=a, own_mae=b, comparator_mse=x, comparator_mae=y,
        mse_improvement_percent=100*(x-a)/x, mae_improvement_percent=100*(y-b)/y, both_lower=a<x and b<y) for name, x, y in values]


def run(output):
    output = Path(output).resolve(); plan = verify(output)
    if (output/'complete.json').exists(): raise FileExistsError('Completed test preserved')
    results = []
    for entry in plan['entries']:
        saved = evaluate(entry, output)
        if entry['variant'] == 'reference':
            with np.load(output/entry['output_key']/'predictions.npz') as a, np.load(PROJECT/'results/phase10/evaluation/Spectrum-pooled/reference/20261130/predictions.npz') as b:
                np.testing.assert_array_equal(a['prediction'], b['prediction'])
                np.testing.assert_array_equal(a['truth'], b['truth'])
        row = dict(variant=entry['variant'], seed=entry['seed'], **saved['metrics'])
        results.append(row); print(row, flush=True)
    write_csv(output/'per_seed.csv', results); aggregate = []
    for variant in ('full', 'reference', 'instant'):
        group = [r for r in results if r['variant'] == variant]
        if len(group) != 3: raise ValueError('Three seeds required')
        row = dict(variant=variant)
        for key in ('mse', 'mae'):
            row[key] = float(np.mean([r[key] for r in group])); row[key+'_sd'] = float(np.std([r[key] for r in group], ddof=1))
        aggregate.append(row)
    compared = comparisons(PROJECT, aggregate)
    write_csv(output/'aggregate.csv', aggregate); write_csv(output/'comparisons.csv', compared)
    save_json(output/'complete.json', dict(passed=True, evaluations=9, plan_sha256=sha256(output/'plan.json'),
        aggregate_sha256=sha256(output/'aggregate.csv'), comparisons=compared, reference_identical_to_parent=True))
    print(compared, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=('plan', 'run', 'verify')); p.add_argument('--root')
    p.add_argument('--output', required=True); a = p.parse_args()
    if a.action == 'plan': freeze(a.root, a.output)
    elif a.action == 'run': run(a.output)
    else: verify(a.output)
