"""Verify the complete screening decision tree before freezing full-data tests."""
import argparse
from pathlib import Path
import numpy as np
from rememtree.sampling import temporal_pool
from rememtree.utils import sha256
from run_spectrum_study import read, immutable
import run_fidelity_search as search
from evaluate_spectrum_study import validate_run, run


def validate(directory, config):
    result = validate_run(directory, config)
    coverage = read(directory/'sample_coverage.json')
    ids = np.load(directory/'training_origin_ids.npy')
    expected = temporal_pool(coverage['origins'], config['sample_fraction'], config['sample_seed'])
    if not np.array_equal(ids, expected) or result['pool_sha256'] != sha256(directory/'training_origin_ids.npy'):
        raise ValueError('Sampling indices differ from frozen rule')
    if result['sample_count'] != len(ids):
        raise ValueError('Sample count differs')
    return result


def freeze(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    value = search.verify(root)
    if (output/'plan.json').exists():
        raise FileExistsError('Evaluation already frozen')
    if read(root/'complete.json')['plan_sha256'] != sha256(root/'plan.json'):
        raise ValueError('Search incomplete')
    statuses = list((root/'status').rglob('*.json'))
    if len(statuses) != 84 or any(read(p)['state'] != 'complete' for p in statuses):
        raise ValueError('Expected 84 complete jobs')
    recovery = root.parent/'recovery.json'
    check = read(recovery)
    if not check['passed'] or check['test_predictions'] or check['checks'] != 810:
        raise ValueError('Expected validation recovery checks')
    files = {str(root/'plan.json'): sha256(root/'plan.json'), str(recovery): sha256(recovery)}
    entries = []
    for ds in value['datasets']:
        path = root/'selections'/f'{ds}.json'
        selection = read(path)
        files[str(path)] = sha256(path)
        first = selection['stage1']
        if [r['candidate'] for r in first] != list(range(7)):
            raise ValueError('Stage-one candidates differ')
        for row in first:
            cfg = search.stage_config(value['tasks'][ds][row['candidate']], value['stage1'], search.SEEDS[0],
                                      value['stage1']['sample_seeds'][0], 'stage1')
            actual = validate(root/'training'/row['key'], cfg)
            if actual != row['summary'] or actual['best_val_selection_score'] != row['score']:
                raise ValueError('Stage-one scores differ')
        survivors = [r['candidate'] for r in sorted(first, key=lambda r: (r['score'], r['candidate']))[:2]]
        second = selection['stage2']
        if [r['candidate'] for r in second] != survivors:
            raise ValueError('Promotion differs from validation rule')
        for row in second:
            if [r['sample_seed'] for r in row['replicas']] != value['stage2']['sample_seeds']:
                raise ValueError('Medium-sample draw coverage differs')
            scores = []
            for trial in row['replicas']:
                cfg = search.stage_config(value['tasks'][ds][row['candidate']], value['stage2'], search.SEEDS[0], trial['sample_seed'], 'stage2')
                actual = validate(root/'training'/trial['key'], cfg)
                if actual != trial['summary'] or actual['best_val_selection_score'] != trial['score']:
                    raise ValueError('Stage-two scores differ')
                scores.append(trial['score'])
            if float(np.mean(scores)+.25*np.std(scores, ddof=1)) != row['score']:
                raise ValueError('Stability selector differs')
        winner = min(second, key=lambda r: (r['score'], r['candidate']))['candidate']
        expected_config = search.stage_config(value['tasks'][ds][winner], value['stage3'], search.SEEDS[0], value['stage3']['sample_seeds'][0], 'stage3')
        if selection['config'] != expected_config:
            raise ValueError('Selected configuration differs from the frozen promotion')
        if [r['seed'] for r in selection['selected']] != list(search.SEEDS):
            raise ValueError('Full-data seed coverage differs')
        for row in selection['selected']:
            cfg = search.stage_config(value['tasks'][ds][winner], value['stage3'], row['seed'], value['stage3']['sample_seeds'][0], 'stage3')
            if row['candidate'] != winner or cfg['sample_fraction'] != 1.:
                raise ValueError('Only full-data winners may be tested')
            directory = root/'training'/row['key']
            if validate(directory, cfg) != row['summary']:
                raise ValueError('Full-data training differs')
            path = directory/'checkpoint.pt'
            files[str(path)] = sha256(path)
            for variant in ('full', 'reference', 'instant'):
                entries.append({'dataset': ds, 'seed': row['seed'], 'variant': variant, 'config': cfg,
                                'checkpoint': str(path), 'checkpoint_sha256': sha256(path),
                                'output_key': f"{ds}/{variant}/{row['seed']}"})
    for relative in ('reports/context_results/aggregate.csv', 'reports/calibration_results/all_method_summary.csv',
                     'scripts/evaluate_spectrum_study.py', 'scripts/check_spectrum_recovery.py'):
        path = search.PROJECT/relative
        files[str(path)] = sha256(path)
    immutable(output/'plan.json', {'study_root': str(root), 'entries': entries, 'expected_evaluations': 54,
                'files_sha256': files, 'evaluator_sha256': sha256(__file__), 'scope': 'previously observed historical test development',
                'primary': 'full', 'ablations': ['reference', 'instant'], 'all_sampled_models_excluded_from_final_test': True,
                'historical_baselines': 'previous official runs, not freshly budget-matched searches'})


def verify(output):
    plan = read(Path(output)/'plan.json')
    search.verify(plan['study_root'])
    if sha256(__file__) != plan['evaluator_sha256']:
        raise ValueError('Evaluator changed')
    for path, digest in plan['files_sha256'].items():
        if sha256(path) != digest:
            raise ValueError('Frozen input changed: '+path)
    return plan


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['plan', 'run', 'verify'])
    p.add_argument('--root')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    if a.action == 'plan':
        freeze(a.root, a.output)
    elif a.action == 'run':
        run(a.output, verify)
    else:
        verify(a.output)
