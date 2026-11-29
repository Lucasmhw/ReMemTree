"""Fixed Solar Energy search; all decisions use train/validation only."""
import argparse
import concurrent.futures
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from rememtree.baselines import TSLIB_COMMIT, verify_tslib
from rememtree.context import ContextConfig, scores
from rememtree.data import load_dataset
from rememtree.train_fidelity import SOURCE
from rememtree.utils import sha256, save_json

PROJECT = Path(__file__).resolve().parents[1]
MODELS = ('DLinear', 'PatchTST', 'iTransformer', 'TSMixer', 'TimeMixer')
SEEDS = (20261130, 20261201, 20261202)
RATES = (.0001, .0003, .001, .003)
CODE = (*SOURCE, 'src/rememtree/baselines.py', 'src/rememtree/evaluate_baseline.py',
        'src/rememtree/train_spectrum.py', 'scripts/prepare_solar_energy.py',
        'scripts/run_solar_study.py', 'docs/SOLAR_PROTOCOL.md')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def immutable(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2)


def score(summary):
    value = summary['best_val_selection_score']
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('Invalid validation score')
    return value


def choose(rows, count=1):
    if len({r['candidate'] for r in rows}) != len(rows) or not 1 <= count <= len(rows):
        raise ValueError('Invalid candidate set')
    for row in rows:
        score({'best_val_selection_score': row['score']})
    return sorted(rows, key=lambda row: (row['score'], row['candidate']))[:count]


def plan(root, data_root, tslib_root):
    root, data_root, tslib_root = map(lambda p: Path(p).resolve(), (root, data_root, tslib_root))
    if (root/'plan.json').exists():
        raise FileExistsError(root/'plan.json')
    upstream = verify_tslib(tslib_root)
    segments, scaler, manifest = load_dataset('solar_energy', data_root, 64, 4, 1000.)
    if manifest['p'] != 137 or manifest['boundaries'] != [0, 36792, 42048, 52560]:
        raise ValueError('Solar Energy task differs from the fixed full dataset')
    if manifest['sha256'] != '9f26d28abae8fe3312a7f7bc7bb8be67a60b60b44bfff5e5d4ebd0427672131e':
        raise ValueError('Derived Solar Energy bytes differ')
    val = segments['val']
    normalizers = scores((val.raw[:-4]-scaler.mean)/scaler.std, (val.raw[4:]-scaler.mean)/scaler.std)
    base = dict(dataset='solar_energy', data_root=str(data_root), horizon=4, lookback=64, split='ratio',
                context=ContextConfig(mode='last').to_dict(), reference=dict(ridge=.1, coupling='diagonal', loss='mse'),
                width=64, half_lives=[1., 4., 16., 64.], view='channel', dropout=.1, correction_radius=2.,
                training_loss='balanced', lr=.001, weight_decay=.0001, selection_normalizers=normalizers,
                device='cpu', threads=1, debug=True)
    changes = [dict(name='anchor'), dict(name='revin', context=ContextConfig(mode='revin').to_dict()),
               dict(name='identity', context=ContextConfig(mode='identity').to_dict()),
               dict(name='huber', reference=dict(ridge=.1, coupling='diagonal', loss='huber')),
               dict(name='lr003', lr=.003), dict(name='tree_view', view='tree'),
               dict(name='long_memory', half_lives=[1., 4., 16., 64., 256.]),
               dict(name='width128', width=128), dict(name='lr0003', lr=.0003)]
    baseline = dict(dataset='solar_energy', data_root=str(data_root), horizon=4, lookback=64, split='ratio',
                    clip=1000., d_model=64, d_ff=128, e_layers=2, n_heads=4, dropout=.1,
                    moving_avg=25, decomp_method='moving_avg', down_sampling_method='avg',
                    down_sampling_layers=3, down_sampling_window=2, channel_independence=1, use_norm=1,
                    device='cuda', threads=1, debug=True, tslib_root=str(tslib_root),
                    steps=800, validate_every=50, batch_size=128, baseline_batch_size=128,
                    baseline_l2=0., eval_batch_size=128, selection_metric='validation_minimax_mse_mae',
                    selection_mse_normalizer=normalizers['mse'], selection_mae_normalizer=normalizers['mae'])
    value = {'study': 'solar_energy_extension_v1', 'dataset': 'solar_energy', 'source_sha256': {p: sha256(PROJECT/p) for p in CODE},
             'data_root': str(data_root), 'data_manifest': manifest, 'normalizers': normalizers,
             'data_sha256': {str(data_root/('solar_energy'+suffix)): sha256(data_root/('solar_energy'+suffix))
                             for suffix in ('.csv', '.source.json')},
             'upstream': upstream, 'upstream_commit': TSLIB_COMMIT, 'tslib_root': str(tslib_root),
             'own_candidates': [{**copy.deepcopy(base), **change} for change in changes], 'baseline': baseline,
             'models': list(MODELS), 'seeds': list(SEEDS), 'learning_rates': list(RATES),
             'stage1': dict(fraction=.125, steps=128, batch_size=64, validate_every=32, sample_seeds=[20261203]),
             'stage2': dict(fraction=.25, steps=256, batch_size=64, validate_every=64, sample_seeds=[20261204, 20261205]),
             'stage3': dict(fraction=1., steps=800, batch_size=128, validate_every=50, sample_seeds=[20261206]),
             'expected_jobs': 46, 'test_predictions': False, 'created_unix': time.time()}
    immutable(root/'plan.json', value)
    print(json.dumps({'plan': str(root/'plan.json'), 'sha256': sha256(root/'plan.json'), 'expected_jobs': 46}), flush=True)


def verify(root):
    value = read(Path(root)/'plan.json')
    for name, expected in value['source_sha256'].items():
        if sha256(PROJECT/name) != expected:
            raise ValueError('Frozen source changed: '+name)
    for name, expected in value['data_sha256'].items():
        if sha256(name) != expected:
            raise ValueError('Frozen data changed: '+name)
    if verify_tslib(value['tslib_root']) != value['upstream']:
        raise ValueError('Upstream source identity differs')
    return value


def validate_job(output, cfg, baseline):
    output = Path(output)
    saved = read(output/'config.json')
    for key, val in cfg.items():
        if saved.get(key) != val:
            raise ValueError('Saved configuration differs: '+key)
    summary = read(output/'training_summary.json')
    if summary['total_steps'] != cfg['steps'] or summary['checkpoint_sha256'] != sha256(output/'checkpoint.pt'):
        raise ValueError('Incomplete or changed training')
    reload = read(output/'reload_check.json')
    if not reload['passed'] or reload['max_abs_diff'] != 0 or reload['checkpoint_sha256'] != summary['checkpoint_sha256']:
        raise ValueError('Fresh-load verification missing')
    score(summary)
    return summary


def job(root, key, cfg, baseline=False):
    root = Path(root)
    out = root/'training'/key
    if (out/'training_summary.json').exists():
        return validate_job(out, cfg, baseline)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError('Partial run retained: '+str(out))
    config = root/'configs'/Path(key).with_suffix('.json')
    status = root/'status'/Path(key).with_suffix('.json')
    immutable(config, cfg)
    immutable(status, {'state': 'running', 'started_unix': time.time()})
    log = root/'logs'/Path(key).with_suffix('.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(PROJECT/'src'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', CUDA_LAUNCH_BLOCKING='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    started = time.perf_counter()
    with log.open('x', encoding='utf-8') as handle:
        process = subprocess.run([sys.executable, '-u', '-m', 'rememtree.baselines' if baseline else 'rememtree.train_fidelity',
                                  '--config', str(config), '--output', str(out)], cwd=PROJECT, env=env,
                                 stdout=handle, stderr=subprocess.STDOUT)
    if process.returncode:
        save_json(status, {'state': 'failed', 'returncode': process.returncode})
        raise RuntimeError('Training failed: '+str(log))
    result = validate_job(out, cfg, baseline)
    save_json(status, {'state': 'complete', 'wall_seconds': time.perf_counter()-started,
                       'checkpoint_sha256': result['checkpoint_sha256']})
    print(json.dumps({'completed': key, 'score': score(result)}), flush=True)
    return result


def own_config(base, stage, model_seed, sample_seed, label):
    return {**base, 'seed': model_seed, 'sample_seed': sample_seed, 'sample_fraction': stage['fraction'],
            'steps': stage['steps'], 'batch_size': stage['batch_size'], 'validate_every': stage['validate_every'],
            'fidelity_stage': label}


def parallel_jobs(root, jobs, workers=2):
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(job, root, row['key'], row['config']): row for row in jobs}
        for future in concurrent.futures.as_completed(futures):
            row = futures[future]
            summary = future.result()
            rows.append({**row, 'summary': summary, 'score': score(summary)})
    return sorted(rows, key=lambda r: r['key'])


def train_own(root):
    root = Path(root); p = verify(root)
    if (root/'selections/own.json').exists():
        return read(root/'selections/own.json')
    first = parallel_jobs(root, [dict(candidate=i, key=f'own/stage1/candidate_{i:02d}',
            config=own_config(base, p['stage1'], SEEDS[0], 20261203, 'stage1'))
            for i, base in enumerate(p['own_candidates'])])
    survivors = choose(first, 2)
    immutable(root/'selections/own_stage1.json', {'candidates': first, 'survivors': [r['candidate'] for r in survivors]})
    replicas = parallel_jobs(root, [dict(candidate=r['candidate'], sample_seed=s,
            key=f"own/stage2/candidate_{r['candidate']:02d}/sample_{s}",
            config=own_config(p['own_candidates'][r['candidate']], p['stage2'], SEEDS[0], s, 'stage2'))
            for r in survivors for s in p['stage2']['sample_seeds']])
    second = []
    for row in survivors:
        trials = [r for r in replicas if r['candidate'] == row['candidate']]
        values = [r['score'] for r in trials]
        second.append({'candidate': row['candidate'], 'replicas': trials,
                       'score': float(np.mean(values)+.25*np.std(values, ddof=1))})
    winner = choose(second)[0]['candidate']
    immutable(root/'selections/own_stage2.json', {'candidates': second, 'winner': winner})
    selected = parallel_jobs(root, [dict(candidate=winner, seed=s, key=f'own/stage3/seed_{s}',
            config=own_config(p['own_candidates'][winner], p['stage3'], s, 20261206, 'stage3')) for s in SEEDS])
    value = {'stage1': first, 'stage2': second, 'winner': winner, 'selected': selected}
    immutable(root/'selections/own.json', value)
    return value


def train_baselines(root):
    root = Path(root); p = verify(root)
    for model in MODELS:
        destination = root/'selections'/f'{model}.json'
        if destination.exists():
            continue
        candidates = []
        for i, rate in enumerate(RATES):
            cfg = {**p['baseline'], 'baseline': model, 'lr': rate, 'seed': SEEDS[0]}
            key = f'baselines/{model}/candidate_{i:02d}'
            summary = job(root, key, cfg, True)
            candidates.append(dict(candidate=i, key=key, config=cfg, summary=summary, score=score(summary)))
        winner = choose(candidates)[0]
        immutable(root/'selections'/f'{model}_choice.json', {'candidates': candidates, 'winner': winner})
        selected = [{**winner, 'seed': SEEDS[0]}]
        for seed in SEEDS[1:]:
            cfg = {**winner['config'], 'seed': seed}
            key = f'baselines/{model}/replicate_{seed}'
            summary = job(root, key, cfg, True)
            selected.append(dict(candidate=winner['candidate'], key=key, config=cfg, seed=seed, summary=summary, score=score(summary)))
        immutable(destination, {'candidates': candidates, 'selected': selected, 'winner': winner['candidate']})


def complete(root):
    root = Path(root); verify(root)
    statuses = list((root/'status').rglob('*.json'))
    if len(statuses) != 46 or any(read(p)['state'] != 'complete' for p in statuses):
        raise ValueError('Expected 46 complete training jobs')
    for model in ('own', *MODELS):
        value = read(root/'selections'/f'{model}.json')
        if [r['seed'] for r in value['selected']] != list(SEEDS):
            raise ValueError('Selected seed coverage differs')
        for row in value['selected']:
            if validate_job(root/'training'/row['key'], row['config'], model != 'own') != row['summary']:
                raise ValueError('Selected summary changed')
    immutable(root/'complete.json', {'passed': True, 'jobs': 46, 'plan_sha256': sha256(root/'plan.json'), 'test_predictions': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['plan', 'own', 'baselines', 'run', 'verify'])
    parser.add_argument('--root', required=True); parser.add_argument('--data-root'); parser.add_argument('--tslib-root')
    a = parser.parse_args(); root = Path(a.root).resolve()
    if a.action == 'plan': plan(root, a.data_root, a.tslib_root)
    elif a.action == 'verify': verify(root)
    elif a.action == 'own': train_own(root)
    elif a.action == 'baselines': train_baselines(root)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(train_own, root), pool.submit(train_baselines, root)]
            for future in futures: future.result()
        complete(root)
