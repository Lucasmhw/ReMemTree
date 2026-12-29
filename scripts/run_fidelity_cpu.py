"""CPU execution amendment: fresh staged search, retained earlier GPU attempts."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from rememtree.context import ContextConfig, scores
from rememtree.data import load_dataset
from rememtree.train_fidelity import SOURCE
from rememtree.utils import save_json, sha256
from run_spectrum_study import read, immutable

PROJECT = Path(__file__).resolve().parents[1]
DATASETS = ('illness', 'etth1', 'weather_clean', 'exchange_rate', 'ecb_fx8', 'etth2')
SEEDS = (20261130, 20261201, 20261202)
CODE = (*SOURCE, 'src/rememtree/train_spectrum.py', 'scripts/run_fidelity_search.py', 'scripts/run_fidelity_cpu.py',
        'docs/FIDELITY_PROTOCOL.md', 'docs/FIDELITY_CPU_PROTOCOL.md')
VARIANTS = [dict(name='anchor'), dict(name='width32', width=32), dict(name='width128', width=128),
            dict(name='lr0003', lr=.0003), dict(name='lr003', lr=.003), dict(name='tree_view', view='tree'),
            dict(name='long_memory', half_lives=[1., 4., 16., 64., 256.])]


def plan(root, data):
    root, data = Path(root).resolve(), Path(data).resolve()
    if (root/'plan.json').exists():
        raise FileExistsError(root/'plan.json')
    tasks, evidence = {}, {}
    for ds in DATASETS:
        previous = PROJECT/'reports/context_results/selections'/f'own_{ds}.json'
        if previous.exists():
            parent = read(previous)['config']
            evidence[str(previous)] = sha256(previous)
            base = {k: parent[k] for k in ('lookback', 'context', 'reference', 'selection_normalizers')}
        else:
            length = 128 if ds == 'ecb_fx8' else 64
            segments, scaler, _ = load_dataset(ds, data, length, 4, 1000.)
            normalizers = scores((segments['val'].raw[:-4]-scaler.mean)/scaler.std,
                                  (segments['val'].raw[4:]-scaler.mean)/scaler.std)
            base = dict(lookback=length, context=ContextConfig(mode='last').to_dict(),
                        reference={'ridge': 100. if ds == 'ecb_fx8' else .1, 'coupling': 'full', 'loss': 'mse'},
                        selection_normalizers=normalizers)
        base.update(dataset=ds, data_root=str(data), horizon=4, split='ratio', width=64, half_lives=[1., 4., 16., 64.],
                    view='channel', dropout=.1, correction_radius=2., training_loss='balanced', lr=.001,
                    weight_decay=.0001, seed=SEEDS[0], device='cpu', debug=True, threads=1)
        tasks[ds] = [{**base, **v} for v in VARIANTS]
        for suffix in ('.csv', '.source.json'):
            path = data/(ds+suffix)
            evidence[str(path)] = sha256(path)
    value = {'study': 'temporal_multifidelity_cpu_v1', 'tasks': tasks, 'datasets': list(DATASETS), 'seeds': list(SEEDS),
             'execution_amendment': 'Fresh CPU-only restart; GPU attempts in phases 6/7 retained, not silently resumed or claimed complete.',
             'source_sha256': {p: sha256(PROJECT/p) for p in CODE}, 'evidence_sha256': evidence,
             'stage1': {'fraction': .125, 'steps': 128, 'batch_size': 128, 'sample_seeds': [20261203], 'survivors': 2},
             'stage2': {'fraction': .25, 'steps': 256, 'batch_size': 128, 'sample_seeds': [20261204, 20261205], 'survivors': 1},
             'stage3': {'fraction': 1., 'steps': 800, 'batch_size': 256, 'sample_seeds': [20261206]},
             'selection': 'earliest validation minimax checkpoint; stage1 best two; stage2 smallest mean score+0.25*sample SD; ties by candidate',
             'stage_restart': 'fresh model and reference fitting at each fidelity, no weight warm-start',
             'expected_jobs': 84, 'total_optimizer_steps': 25920,
             'flat_seven_candidates_plus_two_replicas_steps': 43200,
             'scored_origin_presentations': 5160960, 'flat_origin_presentations': 11059200,
             'scope': 'continued development; not an unbiased low-label benchmark or a guaranteed optimum; no test decisions',
             'test_predictions': False}
    immutable(root/'plan.json', value)


def verify(root):
    value = read(Path(root)/'plan.json')
    for path, digest in value['source_sha256'].items():
        if sha256(PROJECT/path) != digest:
            raise ValueError('Frozen source changed: '+path)
    for path, digest in value['evidence_sha256'].items():
        if sha256(path) != digest:
            raise ValueError('Frozen evidence changed: '+path)
    return value


def job(root, key, cfg):
    root = Path(root)
    output = root/'training'/key
    if (output/'training_summary.json').exists():
        result = read(output/'training_summary.json')
        if read(output/'config.json') != cfg or sha256(output/'checkpoint.pt') != result['checkpoint_sha256']:
            raise ValueError('Completed run differs')
        return result
    if output.exists() and any(output.iterdir()):
        raise RuntimeError('Partial run retained: '+str(output))
    path = root/'configs'/Path(key).with_suffix('.json')
    immutable(path, cfg)
    log = root/'logs'/Path(key).with_suffix('.log')
    log.parent.mkdir(parents=True, exist_ok=True)
    status = root/'status'/Path(key).with_suffix('.json')
    save_json(status, {'state': 'running', 'started_unix': time.time()})
    env = dict(os.environ, PYTHONPATH=str(PROJECT/'src'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', CUDA_LAUNCH_BLOCKING='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    start = time.perf_counter()
    with log.open('w', encoding='utf-8') as handle:
        completed = subprocess.run([sys.executable, '-u', '-m', 'rememtree.train_fidelity', '--config', str(path), '--output', str(output)],
                                   cwd=PROJECT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    seconds = time.perf_counter()-start
    if completed.returncode:
        save_json(status, {'state': 'failed', 'returncode': completed.returncode, 'wall_seconds': seconds})
        raise RuntimeError('Training failed; see '+str(log))
    result = read(output/'training_summary.json')
    save_json(status, {'state': 'complete', 'checkpoint_sha256': result['checkpoint_sha256'], 'wall_seconds_including_startup': seconds})
    return result


def stage_config(base, stage, model_seed, sample_seed, label):
    return {**base, 'sample_fraction': stage['fraction'], 'sample_seed': sample_seed, 'seed': model_seed,
            'steps': stage['steps'], 'batch_size': stage['batch_size'], 'validate_every': 50 if label == 'stage3' else stage['steps']//4,
            'fidelity_stage': label}


def dataset(root, ds):
    root = Path(root)
    plan = verify(root)
    configs = plan['tasks'][ds]
    first = []
    for i, base in enumerate(configs):
        cfg = stage_config(base, plan['stage1'], SEEDS[0], plan['stage1']['sample_seeds'][0], 'stage1')
        key = f'{ds}/stage1/candidate_{i:02d}'
        result = job(root, key, cfg)
        first.append({'candidate': i, 'key': key, 'score': result['best_val_selection_score'], 'summary': result})
        save_json(root/'progress'/f'{ds}.json', {'stage': 1, 'rows': first})
    survivors = sorted(first, key=lambda r: (r['score'], r['candidate']))[:2]
    immutable(root/'selections'/f'{ds}_stage1.json', {'candidates': first, 'survivors': [r['candidate'] for r in survivors]})
    second = []
    for row in survivors:
        i = row['candidate']
        replicas = []
        for sample_seed in plan['stage2']['sample_seeds']:
            cfg = stage_config(configs[i], plan['stage2'], SEEDS[0], sample_seed, 'stage2')
            key = f'{ds}/stage2/candidate_{i:02d}_sample_{sample_seed}'
            result = job(root, key, cfg)
            replicas.append({'key': key, 'sample_seed': sample_seed, 'score': result['best_val_selection_score'], 'summary': result})
        vals = [r['score'] for r in replicas]
        second.append({'candidate': i, 'score': float(np.mean(vals)+.25*np.std(vals, ddof=1)),
                       'mean_score': float(np.mean(vals)), 'sample_score_sd': float(np.std(vals, ddof=1)), 'replicas': replicas})
    winner = min(second, key=lambda r: (r['score'], r['candidate']))
    immutable(root/'selections'/f'{ds}_stage2.json', {'candidates': second, 'winner': winner['candidate']})
    selected = []
    for seed in SEEDS:
        cfg = stage_config(configs[winner['candidate']], plan['stage3'], seed, plan['stage3']['sample_seeds'][0], 'stage3')
        key = f'{ds}/stage3/seed_{seed}'
        result = job(root, key, cfg)
        selected.append({'candidate': winner['candidate'], 'key': key, 'seed': seed, 'score': result['best_val_selection_score'], 'summary': result})
    cfg = stage_config(configs[winner['candidate']], plan['stage3'], SEEDS[0], plan['stage3']['sample_seeds'][0], 'stage3')
    immutable(root/'selections'/f'{ds}.json', {'config': cfg, 'selected': selected, 'stage1': first, 'stage2': second})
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
        immutable(root/'complete.json', {'plan_sha256': sha256(root/'plan.json'), 'test_predictions': False, 'jobs': 84})
