"""Frozen Exchange refinement with a fresh matched-lookback DLinear search."""
import argparse
import concurrent.futures
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from rememtree.baselines import verify_tslib
from rememtree.context import ContextConfig, scores
from rememtree.data import load_dataset
from rememtree.sampling import temporal_pool
from rememtree.train_pooled_spectrum import SOURCE
from rememtree.utils import save_json, sha256
from run_solar_study import read, immutable, choose, score, validate_job
from evaluate_spectrum_study import validate_run

PROJECT = Path(__file__).resolve().parents[1]
SEEDS = (20261130, 20261201, 20261202)
RATES = (.0001, .0003, .001, .003)
CODE = (*SOURCE, 'scripts/run_exchange_pooling.py', 'scripts/probe_exchange_pooling.py',
        'src/rememtree/baselines.py', 'src/rememtree/evaluate_baseline.py', 'docs/EXCHANGE_POOLING_PROTOCOL.md')


def plan(root, probe, data_root, tslib_root):
    root, probe, data_root, tslib_root = [Path(p).resolve() for p in (root, probe, data_root, tslib_root)]
    if root.exists(): raise FileExistsError(root)
    diagnostic = read(probe/'complete.json'); diagnostic_plan = read(probe/'plan.json')
    if not diagnostic['passed'] or diagnostic['test_predictions'] or len(diagnostic['candidates']) != 256:
        raise ValueError('Complete training/validation diagnostic required')
    if diagnostic['plan_sha256'] != sha256(probe/'plan.json'): raise ValueError('Probe changed')
    for name, expected in diagnostic_plan['source_sha256'].items():
        if sha256(PROJECT/name) != expected: raise ValueError('Probe source changed')
    segments, scaler, manifest = load_dataset('exchange_rate', data_root, 32, 4, 1000.)
    if manifest['sha256'] != diagnostic_plan['data_manifest']['sha256']: raise ValueError('Data changed')
    val = segments['val']; normalizers = scores((val.raw[:-4]-scaler.mean)/scaler.std, (val.raw[4:]-scaler.mean)/scaler.std)
    neural = [dict(width=32, lr=.0001, correction_radius=.1, training_loss='balanced'),
              dict(width=32, lr=.0003, correction_radius=.1, training_loss='balanced'),
              dict(width=64, lr=.0003, correction_radius=.5, training_loss='balanced'),
              dict(width=32, lr=.0003, correction_radius=.1, training_loss='mse')]
    candidates = []
    for selected in diagnostic['selected']:
        ref = selected['config']
        for variant in neural:
            candidates.append(dict(dataset='exchange_rate', data_root=str(data_root), horizon=4, lookback=ref['lookback'],
                split='ratio', context=ContextConfig(mode=ref['mode']).to_dict(), reference=dict(
                    ridge=ref['ridge_per_origin']*segments['train'].n_origins, coupling=ref['coupling'],
                    intercept=ref['intercept'], recency_half_life=ref['recency_half_life']),
                half_lives=[1., 4., 16., 64.], view='channel', dropout=.1, weight_decay=.0001,
                selection_normalizers=normalizers, device='cpu', threads=1, debug=True,
                reference_probe_candidate=selected['candidate'], **variant))
    baseline = read(PROJECT/'reports/context_results/selections/DLinear_exchange_rate.json')['config'].copy()
    baseline.update(data_root=str(data_root), device='cpu', tslib_root=str(tslib_root), steps=800, validate_every=25)
    value = dict(study='exchange_pooled_physical_reference_v1', candidates=candidates, seeds=list(SEEDS), baseline=baseline,
        baseline_rates=list(RATES), data_manifest=manifest, data_root=str(data_root), probe=str(probe),
        probe_sha256={name: sha256(probe/name) for name in ('plan.json', 'complete.json')},
        data_sha256={str(data_root/('exchange_rate'+s)): sha256(data_root/('exchange_rate'+s)) for s in ('.csv', '.source.json')},
        source_sha256={name: sha256(PROJECT/name) for name in CODE}, upstream=verify_tslib(tslib_root), tslib_root=str(tslib_root),
        stage1=dict(fraction=.25, steps=128, batch_size=128, validate_every=16, sample_seed=20261210),
        stage2=dict(fraction=1., steps=800, batch_size=256, validate_every=25, sample_seed=20261211),
        expected_jobs=23, test_predictions=False, selection='Top three early candidates by validation minimax; full-data winner by same score; ties by ID, checkpoint ties by earliest step',
        scope='Continued development on an already-observed historical test. Historical DLinear remains a comparator; fresh DLinear uses the selected lookback and four learning rates.')
    immutable(root/'plan.json', value); print({'jobs': 23, 'plan_sha256': sha256(root/'plan.json')})


def verify(root):
    value = read(Path(root)/'plan.json')
    for name, expected in value['source_sha256'].items():
        if sha256(PROJECT/name) != expected: raise ValueError('Frozen source changed: '+name)
    for name, expected in value['data_sha256'].items():
        if sha256(name) != expected: raise ValueError('Data changed')
    for name, expected in value['probe_sha256'].items():
        if sha256(Path(value['probe'])/name) != expected: raise ValueError('Probe evidence changed')
    if verify_tslib(value['tslib_root']) != value['upstream']: raise ValueError('Upstream changed')
    return value


def config(base, stage, seed):
    return {**base, 'seed': seed, 'sample_fraction': stage['fraction'], 'sample_seed': stage['sample_seed'],
            'steps': stage['steps'], 'batch_size': stage['batch_size'], 'validate_every': stage['validate_every']}


def validate(directory, cfg, baseline=False):
    summary = validate_job(directory, cfg, baseline)
    if not baseline:
        validate_run(directory, cfg)
        info = read(directory/'data_manifest.json'); n = info['boundaries'][1]-cfg['horizon']
        np.testing.assert_array_equal(np.load(directory/'training_origin_ids.npy'), temporal_pool(n, cfg['sample_fraction'], cfg['sample_seed']))
    else:
        with (directory/'train_log.csv').open(newline='', encoding='utf-8') as handle: rows = list(csv.DictReader(handle))
        if [int(r['step']) for r in rows] != list(range(1, cfg['steps']+1)): raise ValueError('Incomplete baseline log')
        values = [(float(r['val_selection_score']), int(r['step'])) for r in rows if r.get('val_selection_score')]
        if not all(math.isfinite(v) for v, _ in values) or min(values) != (score(summary), summary['best_step']):
            raise ValueError('Baseline checkpoint selection differs')
    return summary


def job(root, item, baseline=False):
    key, cfg = item['key'], item['config']; out = root/'training'/key
    if out.exists(): raise FileExistsError('Preserve prior training: '+str(out))
    path = root/'configs'/Path(key).with_suffix('.json'); immutable(path, cfg)
    status = root/'status'/Path(key).with_suffix('.json'); immutable(status, dict(state='running', started_unix=time.time()))
    log = root/'logs'/Path(key).with_suffix('.log'); log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(PROJECT/'src'), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    start = time.perf_counter()
    with log.open('x', encoding='utf-8') as handle:
        result = subprocess.run([sys.executable, '-u', '-m', 'rememtree.baselines' if baseline else 'rememtree.train_pooled_spectrum',
            '--config', str(path), '--output', str(out)], cwd=PROJECT, env=env, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        save_json(status, dict(state='failed', returncode=result.returncode)); raise RuntimeError('Training failed: '+str(log))
    summary = validate(out, cfg, baseline)
    save_json(status, dict(state='complete', seconds=time.perf_counter()-start, checkpoint_sha256=summary['checkpoint_sha256']))
    row = {**item, 'summary': summary, 'score': score(summary)}
    print(json.dumps(dict(completed=key, score=row['score'])), flush=True); return row


def parallel(root, jobs):
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(job, root, item) for item in jobs]
        return [f.result() for f in futures]


def run(root):
    root = Path(root).resolve(); p = verify(root)
    first = parallel(root, [dict(candidate=i, key=f'own/stage1/candidate_{i:02d}', config=config(c, p['stage1'], SEEDS[0])) for i, c in enumerate(p['candidates'])])
    survivors = choose(first, 3); immutable(root/'selections/stage1.json', dict(candidates=first, survivors=[r['candidate'] for r in survivors]))
    second = parallel(root, [dict(candidate=r['candidate'], key=f"own/stage2/candidate_{r['candidate']:02d}", config=config(p['candidates'][r['candidate']], p['stage2'], SEEDS[0])) for r in survivors])
    best = choose(second)[0]; immutable(root/'selections/stage2.json', dict(candidates=second, winner=best['candidate']))
    selected = [{**best, 'seed': SEEDS[0]}]+parallel(root, [dict(candidate=best['candidate'], seed=seed, key=f'own/replicate_{seed}', config={**best['config'], 'seed': seed}) for seed in SEEDS[1:]])
    immutable(root/'selections/own.json', dict(selected=selected, winner=best['candidate']))
    baseline = {**p['baseline'], 'lookback': best['config']['lookback']}
    candidates = [job(root, dict(candidate=i, key=f'baseline/candidate_{i:02d}', config={**baseline, 'lr': rate, 'seed': SEEDS[0]}), True) for i, rate in enumerate(RATES)]
    winner = choose(candidates)[0]
    immutable(root/'selections/DLinear_choice.json', dict(candidates=candidates, winner=winner['candidate']))
    selected = [{**winner, 'seed': SEEDS[0]}]
    for seed in SEEDS[1:]:
        selected.append(job(root, dict(candidate=winner['candidate'], seed=seed, key=f'baseline/replicate_{seed}', config={**winner['config'], 'seed': seed}), True))
    immutable(root/'selections/DLinear.json', dict(candidates=candidates, winner=winner['candidate'], selected=selected))
    statuses = [read(f) for f in (root/'status').rglob('*.json')]
    if len(statuses) != 23 or any(s['state'] != 'complete' for s in statuses): raise ValueError('Incomplete training')
    verify(root); immutable(root/'complete.json', dict(passed=True, jobs=23, plan_sha256=sha256(root/'plan.json'), test_predictions=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['plan', 'run', 'verify']); p.add_argument('--root', required=True)
    p.add_argument('--probe'); p.add_argument('--data-root'); p.add_argument('--tslib-root'); a = p.parse_args()
    if a.action == 'plan': plan(a.root, a.probe, a.data_root, a.tslib_root)
    elif a.action == 'run': run(a.root)
    else: verify(a.root)
