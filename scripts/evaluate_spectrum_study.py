"""Freeze all validation decisions before test; preserve every task and ablation."""
import argparse
import csv
import json
import math
from pathlib import Path
import time
import numpy as np
from rememtree.context import ContextConfig, make_context_frame, scores
from rememtree.data import load_dataset, Scaler
from rememtree.train import require_observed_heldout
from rememtree.train_spectrum import load_spectrum
from rememtree.spectrum import predict_spectrum
from rememtree.utils import seed_everything, save_json, sha256
import run_spectrum_study as study


def validate_run(directory, expected):
    cfg = study.read(directory/'config.json')
    report = study.read(directory/'training_summary.json')
    reload = study.read(directory/'reload_check.json')
    if cfg != expected or report['checkpoint_sha256'] != sha256(directory/'checkpoint.pt') or not reload['passed']:
        raise ValueError('Training identity/reload differs')
    with (directory/'train_log.csv').open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    if [int(r['step']) for r in rows] != list(range(cfg['steps']+1)):
        raise ValueError('Optimizer log incomplete')
    values = []
    for r in rows:
        for key in ('train_loss', 'train_mse', 'grad_norm', 'selection_score'):
            if r.get(key) and not math.isfinite(float(r[key])):
                raise ValueError('Nonfinite training log')
        if r.get('selection_score'):
            values.append((float(r['selection_score']), int(r['step'])))
    if min(values) != (report['best_val_selection_score'], report['best_step']):
        raise ValueError('Checkpoint is not the first validation minimum')
    return report


def freeze(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    plan = study.verify(root)
    if (output/'plan.json').exists():
        raise FileExistsError('Evaluation already frozen')
    if study.read(root/'complete.json')['plan_sha256'] != sha256(root/'plan.json'):
        raise ValueError('Incomplete study')
    statuses = list((root/'status').rglob('*.json'))
    if len(statuses) != 60 or any(study.read(p)['state'] != 'complete' for p in statuses):
        raise ValueError('Expected all 60 complete trainings')
    entries, files = [], {str(root/'plan.json'): sha256(root/'plan.json')}
    recovery = root.parent/'recovery.json'
    proof_check = study.read(recovery)
    if not proof_check['passed'] or proof_check['test_predictions'] or proof_check['checks'] != 810:
        raise ValueError('Expected 810 validation-only replay checks')
    files[str(recovery)] = sha256(recovery)
    for ds in plan['datasets']:
        selection_path = root/'selections'/f'{ds}.json'
        selection = study.read(selection_path)
        files[str(selection_path)] = sha256(selection_path)
        configs = study.read(root/'selections'/f'{ds}_candidates.json')['configs']
        winner = min(selection['candidates'], key=lambda r: (r['score'], r['candidate']))
        if selection['config'] != configs[winner['candidate']]:
            raise ValueError('Selected config differs')
        for row in selection['candidates']:
            directory = root/'training'/row['key']
            summary = validate_run(directory, configs[row['candidate']])
            if row['summary'] != summary or row['score'] != summary['best_val_selection_score']:
                raise ValueError('Candidate differs')
        if [r['seed'] for r in selection['selected']] != study.SEEDS:
            raise ValueError('Seed coverage differs')
        for row in selection['selected']:
            if row['candidate'] != winner['candidate']:
                raise ValueError('Test-informed candidate change')
            cfg = {**selection['config'], 'seed': row['seed']}
            directory = root/'training'/row['key']
            summary = validate_run(directory, cfg)
            if summary != row['summary']:
                raise ValueError('Replica differs')
            checkpoint = directory/'checkpoint.pt'
            files[str(checkpoint)] = sha256(checkpoint)
            for variant in ('full', 'reference', 'instant'):
                entries.append({'dataset': ds, 'seed': row['seed'], 'variant': variant, 'config': cfg,
                                'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
                                'output_key': f"{ds}/{variant}/{row['seed']}"})
    for relative in ('reports/context_results/aggregate.csv', 'reports/calibration_results/all_method_summary.csv'):
        files[str(study.PROJECT/relative)] = sha256(study.PROJECT/relative)
    value = {'study_root': str(root), 'training_plan_sha256': sha256(root/'plan.json'), 'entries': entries,
             'files_sha256': files, 'evaluator_sha256': sha256(__file__), 'expected_evaluations': 54,
             'primary': 'full', 'ablations': ['reference', 'instant'],
             'scope': 'continued development on previously observed tests; no independent confirmation',
             'historical_baselines': 'previous official runs, not freshly matched tuning budgets or lookbacks',
             'metric': 'mean over all test origins and observed channels, unclipped training-standardized truth',
             'aggregation': 'mean and sample SD of three seed metrics; not an ensemble'}
    study.immutable(output/'plan.json', value)


def verify(output):
    plan = study.read(Path(output)/'plan.json')
    study.verify(plan['study_root'])
    if sha256(__file__) != plan['evaluator_sha256']:
        raise ValueError('Evaluator changed')
    for path, digest in plan['files_sha256'].items():
        if sha256(path) != digest:
            raise ValueError('Frozen evaluation input differs: '+path)
    return plan


def evaluate(entry, output):
    directory = Path(output)/entry['output_key']
    if (directory/'metrics.json').exists():
        saved = study.read(directory/'metrics.json')
        if saved['entry'] != entry or sha256(directory/'predictions.npz') != saved['predictions_sha256']:
            raise ValueError('Saved evaluation differs')
        with np.load(directory/'predictions.npz') as a:
            if scores(a['prediction'], a['truth']) != saved['metrics']:
                raise ValueError('Metric arithmetic differs')
        return saved
    if directory.exists() and any(directory.iterdir()):
        raise RuntimeError('Partial evaluation retained')
    cfg = entry['config']
    seed_everything(entry['seed'], True, 1)
    start = time.perf_counter()
    model, payload = load_spectrum(entry['checkpoint'], double=True)
    if payload['training_config'] != cfg:
        raise ValueError('Checkpoint config differs')
    scaler = Scaler.from_dict(payload['data_manifest']['scaler'])
    segments, _, manifest = load_dataset(cfg['dataset'], cfg['data_root'], cfg['lookback'], cfg['horizon'],
                                          cfg['context']['input_clip'], split=cfg['split'], scaler=scaler)
    for key in ('sha256', 'columns', 'boundaries', 'lookback', 'horizon', 'scaler'):
        if manifest[key] != payload['data_manifest'][key]:
            raise ValueError('Test protocol differs: '+key)
    segment = segments['test']
    require_observed_heldout(segment)
    frame = make_context_frame(segment, scaler, ContextConfig(**payload['context_config']))
    prediction = predict_spectrum(model, frame, entry['variant'])
    fresh, _ = load_spectrum(entry['checkpoint'], double=True)
    again = predict_spectrum(fresh, frame, entry['variant'])
    if not np.array_equal(prediction, again):
        raise AssertionError('Fresh test reload differs')
    directory.mkdir(parents=True)
    np.savez_compressed(directory/'predictions.npz', prediction=prediction, truth=frame.truth, label_mask=frame.label_mask,
                        raw_prediction=prediction*scaler.std+scaler.mean, raw_truth=segment.raw[cfg['horizon']:],
                        origin_dates=segment.dates[:-cfg['horizon']].astype(str), target_dates=segment.dates[cfg['horizon']:].astype(str))
    result = {'entry': entry, 'metrics': scores(prediction, frame.truth), 'reload_max_abs_diff': 0.,
              'origins': len(prediction), 'channels': prediction.shape[1], 'seconds_including_reload_io': time.perf_counter()-start,
              'predictions_sha256': sha256(directory/'predictions.npz')}
    save_json(directory/'metrics.json', result)
    return result


def write_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output, verifier=None):
    output = Path(output)
    plan = (verify if verifier is None else verifier)(output)
    rows = []
    for entry in plan['entries']:
        result = evaluate(entry, output)
        row = {'dataset': entry['dataset'], 'model': entry['variant'], 'seed': entry['seed'], **result['metrics'],
               'checkpoint_sha256': entry['checkpoint_sha256']}
        rows.append(row)
        save_json(output/'progress.json', {'completed': len(rows), 'rows': rows})
        print(json.dumps(row), flush=True)
    aggregates = []
    for ds in study.HISTORIES:
        for model in ('full', 'reference', 'instant'):
            group = [r for r in rows if r['dataset'] == ds and r['model'] == model]
            agg = {'dataset': ds, 'model': model}
            for metric in ('mse', 'mae'):
                vals = [r[metric] for r in group]
                agg[metric], agg[metric+'_sd'] = float(np.mean(vals)), float(np.std(vals, ddof=1))
            aggregates.append(agg)
    comparisons = []
    with (study.PROJECT/'reports/context_results/aggregate.csv').open(newline='', encoding='utf-8') as handle:
        old5 = list(csv.DictReader(handle))
    with (study.PROJECT/'reports/calibration_results/all_method_summary.csv').open(newline='', encoding='utf-8') as handle:
        old4 = list(csv.DictReader(handle))
    for own in (r for r in aggregates if r['model'] == 'full'):
        ds = own['dataset']
        historical = {}
        if ds in ('illness', 'weather_clean', 'etth1', 'exchange_rate'):
            historical = {r['model']: {k: float(r[k]) for k in ('mse', 'mae')} for r in old5 if r['dataset'] == ds and r['model'] not in ('reference', 'stateless')}
            phase = 5
        else:
            phase = 4
            for r in old4:
                if r['dataset'] == ds:
                    historical.setdefault('full' if r['method'] == 'Primary' else r['method'], {})[r['metric']] = float(r['mean'])
        for name, previous in historical.items():
            if not {'mse', 'mae'}.issubset(previous):
                continue
            comparisons.append({'dataset': ds, 'comparator': 'previous_own' if name == 'full' else name,
                                'historical_phase': phase, 'previous_mse': previous['mse'], 'previous_mae': previous['mae'],
                                'new_mse': own['mse'], 'new_mae': own['mae'],
                                'mse_improvement_percent': 100*(1-own['mse']/previous['mse']),
                                'mae_improvement_percent': 100*(1-own['mae']/previous['mae']),
                                'both_lower': own['mse'] < previous['mse'] and own['mae'] < previous['mae']})
    write_csv(output/'per_seed.csv', rows)
    write_csv(output/'aggregate.csv', aggregates)
    write_csv(output/'comparisons.csv', comparisons)
    save_json(output/'complete.json', {'plan_sha256': sha256(output/'plan.json'), 'evaluations': len(rows),
                                      'all_reload_checks_passed': True, 'aggregate': aggregates, 'comparisons': comparisons})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['plan', 'run', 'verify'])
    p.add_argument('--root')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    if a.action == 'plan':
        freeze(a.root, a.output)
    elif a.action == 'run':
        run(a.output)
    else:
        verify(a.output)
