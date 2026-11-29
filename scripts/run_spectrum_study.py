"""Finite phase-six development study, with immutable train/validation choices."""
import argparse
import concurrent.futures
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from rememtree.context import ContextConfig, make_context_frame, fit_context_reference, reference_predict, scores
from rememtree.data import load_dataset
from rememtree.train_spectrum import SOURCE
from rememtree.utils import save_json, sha256

PROJECT = Path(__file__).resolve().parents[1]
HISTORIES = {'illness': [16, 52], 'weather_clean': [32, 144], 'etth1': [64, 168],
             'exchange_rate': [32, 128], 'etth2': [64, 168], 'ecb_fx8': [64, 128]}
SEEDS = [20261130, 20261201, 20261202]
CODE = (*SOURCE, 'scripts/run_spectrum_study.py', 'docs/SPECTRUM_PROTOCOL.md')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def immutable(path, value):
    if Path(path).exists():
        if read(path) != value:
            raise ValueError('Immutable artifact differs: '+str(path))
    else:
        save_json(path, value)


def plan(root, data):
    root, data = Path(root).resolve(), Path(data).resolve()
    if (root/'plan.json').exists():
        raise FileExistsError(root/'plan.json')
    inputs = {}
    for ds in HISTORIES:
        for suffix in ('.csv', '.source.json'):
            path = data/(ds+suffix)
            inputs[str(path)] = sha256(path)
    value = {'study': 'spectrum_v1', 'datasets': list(HISTORIES), 'histories': HISTORIES,
             'data_root': str(data), 'seeds': SEEDS, 'horizon': 4, 'split': 'ratio',
             'source_sha256': {f: sha256(PROJECT/f) for f in CODE}, 'data_sha256': inputs,
             'reference_modes': ['identity', 'last', 'revin'],
             'reference_types': [['full', 'mse'], ['diagonal', 'huber']], 'reference_ridges': [.1, 10., 1000.],
             'views': ['channel', 'tree'], 'losses': ['mse', 'balanced'], 'width': 64,
             'half_lives': [1., 4., 16., 64.], 'steps': 800, 'batch_size': 256,
             'validate_every': 50, 'lr': .001, 'dropout': .1, 'weight_decay': .0001,
             'selection': 'validation max(MSE/persistence_MSE,MAE/persistence_MAE), strict minimum; ties by candidate then step',
             'scope': 'Continued development; all historical test splits previously observed. No independent confirmation claim.',
             'baseline_scope': 'Previously frozen official-baseline runs; budgets/history may differ, disclose rather than call matched SOTA.',
             'test_predictions': False, 'expected_reference_trials': 216, 'expected_neural_training_jobs': 60}
    immutable(root/'plan.json', value)
    return value


def verify(root):
    value = read(Path(root)/'plan.json')
    for f, digest in value['source_sha256'].items():
        if sha256(PROJECT/f) != digest:
            raise ValueError('Frozen training source differs: '+f)
    for f, digest in value['data_sha256'].items():
        if sha256(f) != digest:
            raise ValueError('Frozen input differs: '+f)
    return value


def references(root, ds, value):
    directory = Path(root)/'references'/ds
    if (directory/'complete.json').exists():
        report = read(directory/'complete.json')
        for row in report['rows']:
            if sha256(directory/f"candidate_{row['candidate']:02d}.npz") != row['artifact_sha256']:
                raise ValueError('Reference artifact differs')
        return report
    rows, normalizers = [], None
    for lookback, mode in itertools.product(value['histories'][ds], value['reference_modes']):
        segments, scaler, info = load_dataset(ds, value['data_root'], lookback, 4, 1000.)
        context = ContextConfig(mode=mode)
        train = make_context_frame(segments['train'], scaler, context)
        validation = make_context_frame(segments['val'], scaler, context)
        normalizers = scores((segments['val'].raw[:-4]-scaler.mean)/scaler.std, validation.truth)
        for (coupling, loss), ridge in itertools.product(value['reference_types'], value['reference_ridges']):
            spec = {'coupling': coupling, 'loss': loss, 'ridge': ridge}
            start = time.perf_counter()
            weight = fit_context_reference(train, **spec)
            pred = reference_predict(validation, weight, context)
            metrics = scores(pred, validation.truth)
            i = len(rows)
            directory.mkdir(parents=True, exist_ok=True)
            artifact = directory/f'candidate_{i:02d}.npz'
            if artifact.exists():
                raise FileExistsError('Partial reference trial retained: '+str(artifact))
            np.savez_compressed(artifact, weight=weight, prediction=pred, truth=validation.truth)
            row = {'candidate': i, 'lookback': lookback, 'mode': mode, 'reference': spec, 'metrics': metrics,
                   'score': max(metrics[k]/normalizers[k] for k in ('mse', 'mae')), 'seconds': time.perf_counter()-start,
                   'artifact_sha256': sha256(artifact)}
            rows.append(row)
            save_json(directory/'progress.json', {'rows': rows, 'test_predictions': False})
    selected, seen = [], set()
    for row in sorted(rows, key=lambda r: (r['score'], r['candidate'])):
        key = (row['mode'], row['lookback'])
        if key not in seen:
            selected.append(row)
            seen.add(key)
        if len(selected) == 2:
            break
    result = {'dataset': ds, 'rows': rows, 'selected': selected, 'normalizers': normalizers, 'test_predictions': False}
    immutable(directory/'complete.json', result)
    return result


def job(root, key, cfg):
    root = Path(root)
    output = root/'training'/key
    if (output/'training_summary.json').exists():
        report = read(output/'training_summary.json')
        if read(output/'config.json') != cfg or report['checkpoint_sha256'] != sha256(output/'checkpoint.pt'):
            raise ValueError('Completed job differs')
        return report
    if output.exists() and any(output.iterdir()):
        raise RuntimeError('Partial job retained: '+str(output))
    config_path = root/'configs'/Path(key).with_suffix('.json')
    immutable(config_path, cfg)
    log = root/'logs'/Path(key).with_suffix('.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(PROJECT/'src'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', CUDA_LAUNCH_BLOCKING='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    save_json(root/'status'/Path(key).with_suffix('.json'), {'state': 'running', 'started_unix': time.time()})
    with log.open('w', encoding='utf-8') as handle:
        completed = subprocess.run([sys.executable, '-u', '-m', 'rememtree.train_spectrum', '--config', str(config_path), '--output', str(output)],
                                   env=env, cwd=PROJECT, stdout=handle, stderr=subprocess.STDOUT)
    if completed.returncode:
        save_json(root/'status'/Path(key).with_suffix('.json'), {'state': 'failed', 'returncode': completed.returncode})
        raise RuntimeError('Training failed: '+str(log))
    result = read(output/'training_summary.json')
    save_json(root/'status'/Path(key).with_suffix('.json'), {'state': 'complete', 'checkpoint_sha256': result['checkpoint_sha256']})
    return result


def dataset(root, ds):
    value = verify(root)
    refs = references(root, ds, value)
    configs, rows = [], []
    for ref, view, loss in itertools.product(refs['selected'], value['views'], value['losses']):
        cfg = {k: value[k] for k in ('data_root', 'horizon', 'split', 'width', 'half_lives', 'steps', 'batch_size', 'validate_every',
                                     'lr', 'dropout', 'weight_decay')}
        cfg.update(dataset=ds, lookback=ref['lookback'], context=ContextConfig(mode=ref['mode']).to_dict(),
                   reference=ref['reference'], view=view, training_loss=loss, correction_radius=2.,
                   selection_normalizers=refs['normalizers'], seed=SEEDS[0], device='cuda', debug=True, threads=1)
        configs.append(cfg)
    immutable(Path(root)/'selections'/f'{ds}_candidates.json', {'configs': configs})
    for i, cfg in enumerate(configs):
        key = f'{ds}/candidate_{i:02d}'
        summary = job(root, key, cfg)
        rows.append({'candidate': i, 'key': key, 'seed': SEEDS[0], 'score': summary['best_val_selection_score'], 'summary': summary})
        save_json(Path(root)/'progress'/f'{ds}.json', {'completed': len(rows), 'rows': rows})
    winner = min(rows, key=lambda r: (r['score'], r['candidate']))
    cfg = configs[winner['candidate']]
    immutable(Path(root)/'selections'/f'{ds}_choice.json', {'winner': winner, 'config': cfg, 'candidates': rows})
    selected = [winner]
    for seed in SEEDS[1:]:
        key = f'{ds}/replicate_{seed}'
        summary = job(root, key, {**cfg, 'seed': seed})
        selected.append({'candidate': winner['candidate'], 'key': key, 'seed': seed,
                         'score': summary['best_val_selection_score'], 'summary': summary})
    immutable(Path(root)/'selections'/f'{ds}.json', {'config': cfg, 'selected': selected, 'candidates': rows})
    return ds


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['plan', 'run', 'verify'])
    p.add_argument('--root', required=True)
    p.add_argument('--data-root', default='data')
    p.add_argument('--workers', type=int, default=2)
    a = p.parse_args()
    root = Path(a.root).resolve()
    if a.action == 'plan':
        plan(root, a.data_root)
    elif a.action == 'verify':
        verify(root)
    else:
        value = verify(root)
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            futures = [pool.submit(dataset, root, ds) for ds in value['datasets']]
            for future in concurrent.futures.as_completed(futures):
                print(json.dumps({'complete_dataset': future.result()}), flush=True)
        immutable(root/'complete.json', {'plan_sha256': sha256(root/'plan.json'), 'test_predictions': False, 'training_jobs': 60})
