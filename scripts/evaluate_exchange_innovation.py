"""Freeze and evaluate all delayed-innovation interventions from saved checkpoints."""
import argparse
from pathlib import Path
import numpy as np
from rememtree.innovation import load, forecast
from rememtree.context import scores
from rememtree.utils import sha256, seed_everything
from audit_exchange_innovation import audit, data
from evaluate_exchange_readout import comparisons
from evaluate_spectrum_study import write_csv
from run_solar_study import read, immutable

PROJECT = Path(__file__).resolve().parents[1]
VARIANTS = ('full', 'reference', 'no_feedback', 'instant_feedback')


def freeze(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists(): raise FileExistsError('Prior evaluation preserved')
    complete = read(root/'complete.json'); _, first = load(complete['selected'][0]['checkpoint'])
    result = audit(PROJECT, root, first['parent_model']['training_config']['data_root'])
    immutable(output/'validation_audit.json', result); files = {str(p): sha256(p) for p in root.rglob('*') if p.is_file()}
    for name in ('scripts/evaluate_exchange_innovation.py', 'scripts/audit_exchange_innovation.py', 'scripts/finalize_innovation_checkpoints.py', 'scripts/evaluate_exchange_readout.py',
                 'scripts/evaluate_exchange_pooling.py', 'src/rememtree/innovation.py', 'reports/exchange_pooling/aggregate.csv',
                 'reports/exchange_pooling/comparisons.csv', 'results/phase10/evaluation/Spectrum-pooled/reference/20261130/predictions.npz'):
        files[str(PROJECT/name)] = sha256(PROJECT/name)
    files[str(output/'validation_audit.json')] = sha256(output/'validation_audit.json')
    entries = [dict(seed=r['seed'], checkpoint=r['checkpoint'], checkpoint_sha256=r['checkpoint_sha256'],
        variant=v, output_key=f"{v}/{r['seed']}") for r in complete['selected'] for v in VARIANTS]
    immutable(output/'plan.json', dict(study_root=str(root), entries=entries, files_sha256=files, selected_before_test=True,
        training_plan_sha256=sha256(root/'plan.json'), expected_evaluations=12,
        scope='Causal delayed observed-error state updates; fixed parameters. Previously observed historical test, not independent confirmation.'))
    print(dict(frozen_evaluations=12, validation_audit=result), flush=True)


def verify(output):
    plan = read(Path(output)/'plan.json')
    for path, expected in plan['files_sha256'].items():
        if sha256(path) != expected: raise ValueError('Frozen dependency changed: '+path)
    return plan


def run(output):
    output = Path(output).resolve(); plan = verify(output); seed_everything(17, True, 1)
    if (output/'complete.json').exists(): raise FileExistsError('Completed evaluation preserved')
    results = []
    for entry in plan['entries']:
        destination = output/entry['output_key']
        if destination.exists(): raise FileExistsError('Prior prediction preserved')
        model, payload = load(entry['checkpoint']); root = payload['parent_model']['training_config']['data_root']
        frames, observed, segments = data(payload, root, ('test',)); frame = frames['test']
        predicted = forecast(model, payload, frame, observed['test'], entry['variant'])
        fresh, again_payload = load(entry['checkpoint']); again = forecast(fresh, again_payload, frame, observed['test'], entry['variant'])
        np.testing.assert_array_equal(predicted, again)
        if entry['variant'] == 'reference':
            with np.load(PROJECT/'results/phase10/evaluation/Spectrum-pooled/reference/20261130/predictions.npz') as old:
                np.testing.assert_array_equal(predicted, old['prediction']); np.testing.assert_array_equal(frame.truth, old['truth'])
        destination.mkdir(parents=True)
        np.savez_compressed(destination/'predictions.npz', prediction=predicted, truth=frame.truth, label_mask=frame.label_mask,
            origin_dates=segments['test'].dates[:-4].astype(str), target_dates=segments['test'].dates[4:].astype(str))
        metric = scores(predicted, frame.truth)
        immutable(destination/'metrics.json', dict(entry=entry, metrics=metric, predictions_sha256=sha256(destination/'predictions.npz'),
            reload_max_abs_difference=0., origins=len(predicted), channels=8))
        row = dict(variant=entry['variant'], seed=entry['seed'], **metric); results.append(row); print(row, flush=True)
    aggregate = []
    for variant in VARIANTS:
        group = [r for r in results if r['variant']==variant]; row = dict(variant=variant)
        if len(group) != 3: raise ValueError('All three seeds required')
        for k in ('mse', 'mae'):
            row[k] = float(np.mean([r[k] for r in group])); row[k+'_sd'] = float(np.std([r[k] for r in group], ddof=1))
        aggregate.append(row)
    compared = comparisons(PROJECT, aggregate)
    write_csv(output/'per_seed.csv', results); write_csv(output/'aggregate.csv', aggregate); write_csv(output/'comparisons.csv', compared)
    immutable(output/'complete.json', dict(passed=True, evaluations=12, plan_sha256=sha256(output/'plan.json'),
        aggregate_sha256=sha256(output/'aggregate.csv'), comparisons=compared, reference_identical_to_parent=True))
    print(compared, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=('plan', 'run', 'verify')); p.add_argument('--root')
    p.add_argument('--output', required=True); a = p.parse_args()
    if a.action == 'plan': freeze(a.root, a.output)
    elif a.action == 'run': run(a.output)
    else: verify(a.output)
