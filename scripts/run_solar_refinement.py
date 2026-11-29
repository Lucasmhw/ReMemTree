"""Staged fine-tuning with physical output bounds and fixed baseline validation."""
import argparse
import concurrent.futures
import copy
import itertools
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from rememtree.evaluate_baseline import evaluate_baseline
from rememtree.context import scores
from rememtree.solar_refinement import nonnegative
from rememtree.train_solar_refinement import SOURCE
from rememtree.utils import sha256, save_json
from evaluate_spectrum_study import validate_run
from run_solar_study import read, immutable

PROJECT = Path(__file__).resolve().parents[1]
SEEDS = (20261130, 20261201, 20261202)


def plan(root):
    root = Path(root).resolve()
    if root.exists(): raise FileExistsError(root)
    original = PROJECT/'results/phase9/study'; prior = read(original/'plan.json')
    own = read(original/'selections/own.json')['selected']; baseline = read(original/'selections/TSMixer.json')['selected']
    parents = []
    for row in own:
        checkpoint = original/'training'/row['key']/'checkpoint.pt'
        if sha256(checkpoint) != row['summary']['checkpoint_sha256']: raise ValueError('Parent changed')
        parents.append(dict(seed=row['seed'], checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint), config=row['config']))
    references = []; files = {}
    for row in baseline:
        checkpoint = original/'training'/row['key']/'checkpoint.pt'
        if sha256(checkpoint) != row['summary']['checkpoint_sha256']: raise ValueError('Baseline changed')
        destination = root/'baseline_validation'/str(row['seed'])
        evaluate_baseline(checkpoint, destination, 'val', dict(device='cpu', data_root=prior['data_root'], tslib_root=prior['tslib_root'], eval_batch_size=128, threads=1, debug=True))
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        scaler = payload['data_manifest']['scaler']
        with np.load(destination/'predictions.npz') as a:
            raw = scores(a['y_pred'], a['y_true']); projected = scores(nonnegative(a['y_pred'], scaler['mean'], scaler['std']), a['y_true'])
        references.append(dict(seed=row['seed'], checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint), raw=raw, projected=projected))
        files[str(checkpoint)] = sha256(checkpoint)
    for path in (root/'baseline_validation').rglob('*'):
        if path.is_file(): files[str(path)] = sha256(path)
    normalizers = {k: float(np.mean([r['projected'][k] for r in references])) for k in ('mse', 'mae')}
    base = copy.deepcopy(own[0]['config'])
    candidates = [{**base, 'lr': rate, 'training_loss': loss, 'nonnegative_output': bounded,
        'selection_normalizers': normalizers, 'weight_decay': .0001}
        for rate, loss, bounded in itertools.product((.0001, .0003), ('mse', 'balanced'), (False, True))]
    code = (*SOURCE, 'scripts/run_solar_refinement.py', 'docs/SOLAR_REFINEMENT_PROTOCOL.md', 'src/rememtree/evaluate_baseline.py')
    immutable(root/'plan.json', dict(study='solar_frozen_reference_finetune_v1', parents=parents, candidates=candidates,
        baseline_validation=references, files_sha256=files, source_sha256={p: sha256(PROJECT/p) for p in code},
        data_root=prior['data_root'], tslib_root=prior['tslib_root'], selection_normalizers=normalizers, seeds=list(SEEDS),
        stage1=dict(sample_fraction=.25, steps=256, batch_size=64, validate_every=64, sample_seed=20261210),
        stage2=dict(sample_fraction=1., steps=1200, batch_size=256, validate_every=100, sample_seed=20261211),
        expected_jobs=12, test_predictions=False))
    print(dict(plan_sha256=sha256(root/'plan.json'), baseline_validation=normalizers, jobs=12), flush=True)


def verify(root):
    plan = read(Path(root)/'plan.json')
    for name, expected in plan['source_sha256'].items():
        if sha256(PROJECT/name) != expected: raise ValueError('Frozen source changed: '+name)
    for name, expected in plan['files_sha256'].items():
        if sha256(name) != expected: raise ValueError('Frozen baseline input changed')
    for parent in plan['parents']:
        if sha256(parent['checkpoint']) != parent['checkpoint_sha256']: raise ValueError('Parent changed')
    return plan


def configuration(plan, candidate, seed, stage):
    parent = next(p for p in plan['parents'] if p['seed']==seed)
    return {**plan['candidates'][candidate], **plan[stage], 'seed': seed, 'parent_checkpoint': parent['checkpoint'],
            'parent_checkpoint_sha256': parent['checkpoint_sha256'], 'fidelity_stage': stage, 'device': 'cpu', 'threads': 1, 'debug': True}


def job(root, key, config):
    destination = root/'training'/key
    if destination.exists(): raise FileExistsError('Existing training preserved')
    path = root/'configs'/Path(key).with_suffix('.json'); immutable(path, config)
    log = root/'logs'/Path(key).with_suffix('.log'); log.parent.mkdir(parents=True, exist_ok=True)
    status = root/'status'/Path(key).with_suffix('.json'); immutable(status, dict(state='running'))
    env = dict(os.environ, PYTHONPATH=str(PROJECT/'src'), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    start = time.perf_counter()
    with log.open('x', encoding='utf-8') as handle:
        result = subprocess.run([sys.executable, '-u', '-m', 'rememtree.train_solar_refinement', '--config', str(path), '--output', str(destination)], env=env, cwd=PROJECT, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        save_json(status, dict(state='failed', returncode=result.returncode)); raise RuntimeError('Training failed: '+str(log))
    summary = validate_run(destination, config)
    save_json(status, dict(state='complete', seconds=time.perf_counter()-start, checkpoint_sha256=summary['checkpoint_sha256']))
    print(dict(completed=key, score=summary['best_val_selection_score']), flush=True)
    return dict(key=key, config=config, summary=summary, score=summary['best_val_selection_score'])


def parallel(root, jobs):
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [(candidate, pool.submit(job, root, key, config)) for candidate, key, config in jobs]
        return [dict(candidate=candidate, **future.result()) for candidate, future in futures]


def run(root):
    root = Path(root).resolve(); plan = verify(root)
    first = parallel(root, [(i, f'stage1/candidate_{i:02d}', configuration(plan, i, SEEDS[0], 'stage1')) for i in range(8)])
    survivors = []; families = set()
    for row in sorted(first, key=lambda r: (r['score'], r['candidate'])):
        family = row['config']['training_loss'], row['config']['nonnegative_output']
        if family in families: continue
        survivors.append(row['candidate']); families.add(family)
        if len(survivors)==2: break
    immutable(root/'selections/stage1.json', dict(candidates=first, survivors=survivors))
    second = parallel(root, [(i, f'stage2/candidate_{i:02d}', configuration(plan, i, SEEDS[0], 'stage2')) for i in survivors])
    winner = min(second, key=lambda r: (r['score'], r['candidate']))
    immutable(root/'selections/stage2.json', dict(candidates=second, winner=winner['candidate']))
    selected = [dict(seed=SEEDS[0], **winner)]
    replicas = parallel(root, [(winner['candidate'], f'replicate_{seed}', configuration(plan, winner['candidate'], seed, 'stage2')) for seed in SEEDS[1:]])
    selected += [dict(seed=row['config']['seed'], **row) for row in replicas]
    immutable(root/'selections/own.json', dict(winner=winner['candidate'], selected=selected))
    immutable(root/'complete.json', dict(passed=True, jobs=12, plan_sha256=sha256(root/'plan.json'), test_predictions=False))
    print(dict(complete=True, winner=winner['candidate']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=('plan', 'run', 'verify')); p.add_argument('--root', required=True)
    a = p.parse_args()
    if a.action=='plan': plan(a.root)
    elif a.action=='run': run(a.root)
    else: verify(a.root)
