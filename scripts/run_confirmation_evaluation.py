"""Freeze and evaluate only the predeclared ETTh2 confirmation experiment.

No training entry point is called. Forty-two complete 1000-step training jobs,
the twenty development candidates, and all selected weights must be verified
before the first test prediction. One process performs all inference serially.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_representation_study as study
import select_representation as selection
import source_snapshot
from run_suite import read_json, validate_registry, validate_training, completed_job
from rememtree.utils import save_json, sha256


SEEDS = (20261127, 20261128, 20261129)
BASELINES = ('DLinear', 'PatchTST', 'iTransformer', 'TSMixer', 'TimeMixer')
VARIANTS = ('full_retain', 'adaptive', 'uniform_4', 'uniform_16', 'base', 'persistence_raw')
FAMILIES = {'Control': 'Control/', 'Refined': 'Refined/'}
SUITES = ('baselines', 'control', 'refined')
TRAIN_FILES = ('checkpoint.pt', 'training_summary.json', 'config.json', 'data_manifest.json',
               'reload_check.json', 'train_log.csv', 'environment.json')


def project_root():
    return study.assert_next_import()


def _resolve(project, value):
    path = Path(value)
    return (path if path.is_absolute() else project/path).resolve()


def _load_yaml(path):
    with Path(path).open(encoding='utf-8') as stream:
        return yaml.safe_load(stream)


def _source_files(project):
    return {path.relative_to(project).as_posix(): sha256(path)
            for directory in ('src', 'scripts', 'configs', 'tests')
            for path in sorted((project/directory).rglob('*'))
            if path.is_file() and '__pycache__' not in path.parts
            and path.suffix in {'.py', '.yaml', '.yml'}}


def _tslib_identity(project):
    from rememtree.baselines import verify_tslib
    source = verify_tslib(project/'third_party/Time-Series-Library')
    return {key: source[key] for key in ('repository', 'commit', 'archive_sha256', 'source_file_sha256')}


def _require_equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f'{label} differs from the predeclared confirmation protocol')


def validate_specs(project, specs):
    for name, spec in specs.items():
        _require_equal(spec.get('datasets'), ['etth2'], name+' dataset')
        _require_equal(spec.get('horizons'), [4], name+' horizon')
        _require_equal(spec.get('seeds'), list(SEEDS), name+' seeds')
        _require_equal(spec.get('training_candidates'), [{'lr': v} for v in (.0001, .0003, .001, .003)], name+' LR candidates')
        _require_equal(spec.get('models'), list(BASELINES) if name == 'baselines' else ['ReMemTree'], name+' models')
        _require_equal(spec.get('variants'), [] if name == 'baselines' else list(VARIANTS), name+' execution variants')
        _require_equal(spec.get('sensitivity'), {}, name+' sensitivity')
        if spec.get('controller') or spec.get('dataset_overrides') or spec.get('template_only'):
            raise ValueError('Confirmation does not permit controller/dataset overrides or a template launch')
        required = {'split': 'ratio', 'lookback': 64, 'clip': 6., 'steps': 1000,
                    'validate_every': 50, 'selection_metric': 'standardized_unclipped_mse',
                    'debug': True, 'threads': 1, 'K': 6, 'W': 16, 'H': 64,
                    'epoch_blocks': 128, 'eta': .01, 'epsilon': .1,
                    'lambda_M': 1e-6, 'lambda_C': 1e-8}
        if name == 'baselines':
            required.update(batch_size=256, baseline_batch_size=256, device='cuda', baseline_l2=0.)
        else:
            required.update(basis='complete', feature_dim=16, state_dim=32, r_b=6., r_c=2.,
                            ridge=1., zero_readout_init=True, burn_in=32, score_length=16,
                            batch_size=16, device='cpu', l2=1e-5)
        for key, value in required.items():
            _require_equal(spec['defaults'].get(key), value, name+' '+key)
        if spec['defaults'].get('max_channels') is not None:
            raise ValueError('Confirmation requires all seven variables')
    _require_equal(specs['control'].get('method_prefix'), 'Control/', 'Control method prefix')
    _require_equal(specs['refined'].get('method_prefix'), 'Refined/', 'Refined method prefix')
    for key, value in {'encoder_init': 'legacy', 'readout_mode': 'shared'}.items():
        _require_equal(specs['control']['defaults'].get(key), value, 'Control '+key)
    # Enforce the materialized refinement is exactly the template plus selection.
    template_path = project/'configs/confirmation_rememtree_template.yaml'
    template = _load_yaml(template_path)
    template.pop('template_only', None)
    template['name'] = 'etth2_confirmation_refined_v1'
    template['defaults'].update({key: specs['refined']['defaults'][key] for key in ('encoder_init', 'readout_mode')})
    actual = copy.deepcopy(specs['refined'])
    binding = actual.pop('mechanism_selection', {})
    _require_equal(actual, template, 'Refined template materialization')
    _require_equal(binding.get('template_sha256'), sha256(template_path), 'Refined template hash')
    return binding


def verify_mechanism(project, refined, binding):
    path = _resolve(project, binding['global_selection_file'])
    _require_equal(sha256(path), binding.get('global_selection_sha256'), 'Global selection hash')
    global_choice = read_json(path)
    _require_equal(global_choice.get('datasets'), list(study.DATASETS), 'Development task set')
    _require_equal(global_choice.get('training_jobs_verified'), 20, 'Development coverage')
    for key, expected in [('status', 'complete'), ('seed', SEEDS[0]), ('horizon', 4),
                          ('source_test_metrics_read', False), ('test_predictions_performed', False)]:
        _require_equal(global_choice.get(key), expected, 'Global selection '+key)
    references = global_choice['study_evidence']
    _require_equal(set(global_choice['source_hashes']), set(study.CODE_FILES), 'Development source hash coverage')
    _require_equal([row['dataset'] for row in references], list(study.DATASETS), 'Development evidence order')
    choices = []
    for reference in references:
        dataset = reference['dataset']; root = _resolve(project, reference['study_root'])
        expected_files = {*selection.REPORT_FILES, f'{dataset}/selection.json'}
        _require_equal(set(reference['artifacts_sha256']), expected_files, 'Development artifact coverage')
        for name, digest in reference['artifacts_sha256'].items():
            _require_equal(sha256(root/name), digest, 'Development artifact '+name)
        design = read_json(root/'study_design.json')
        _require_equal(design['source_hashes'], global_choice['source_hashes'], 'Development source hashes')
        _require_equal(design['datasets'], [dataset], 'Development design task')
        # This read-only reconstruction validates every trained candidate and
        # compares it with the already sealed per-task and global evidence.
        task = design['tasks'][0]
        rows = [study._candidate_row(root, task, candidate) for candidate in task['candidates']]
        choice = read_json(root/dataset/'selection.json')
        _require_equal(rows, choice['candidates'], 'Development actual checkpoint evidence')
        _require_equal(choice['winner'], min(rows, key=lambda r: (r['validation_mse'], r['candidate_index'])), 'Development winner')
        choices.append(choice)
    summaries, winner, rows = selection.aggregate_candidates(choices)
    _require_equal(summaries, global_choice['candidate_summaries'], 'Global candidate ratios')
    _require_equal(rows, global_choice['candidate_evidence'], 'Global candidate checkpoint binding')
    _require_equal(winner, global_choice['winner'], 'Global winning mechanism')
    if winner['candidate_index'] == 0:
        raise ValueError('Legacy/shared won: do not launch a duplicate Refined confirmation; this declared seven-model scope is inapplicable')
    for key in ('encoder_init', 'readout_mode'):
        _require_equal(refined['defaults'][key], winner[key], 'Refined winning '+key)
    for name, digest in global_choice['source_hashes'].items():
        _require_equal(sha256(project/name), digest, 'Development implementation '+name)
    return {'path': str(path), 'sha256': sha256(path), 'winner': winner,
            'twenty_candidates_reverified': True, 'study_evidence': references}


def _manifest_identity(manifest):
    for key, value in {'dataset': 'etth2', 'p': 7, 'split': 'ratio', 'lookback': 64, 'horizon': 4}.items():
        _require_equal(manifest.get(key), value, 'Training data '+key)
    if len(manifest['columns']) != 7 or len(set(manifest['columns'])) != 7:
        raise ValueError('Expected seven unique variables in fixed column order')
    _require_equal(manifest['scaler']['clip'], 6., 'Training data clip')
    means, stds = manifest['scaler']['mean'], manifest['scaler']['std']
    if len(means) != 7 or len(stds) != 7 or not all(math.isfinite(x) for x in means+stds) or not all(x > 0 for x in stds):
        raise ValueError('Invalid training-only scaler identity')
    cuts = manifest['boundaries']
    if len(cuts) != 4 or cuts != [0, int(cuts[3]*.7), int(cuts[3]*.8), cuts[3]]:
        raise ValueError('Confirmation requires the 70/10/20 chronological target split')
    return {key: manifest[key] for key in ('dataset', 'sha256', 'columns', 'p', 'split', 'boundaries',
                                          'lookback', 'horizon', 'scaler', 'missing_policy', 'reset_policy', 'label_policy')}


def training_evidence(project, specs):
    suites, jobs, common = {}, [], None
    for name in SUITES:
        root = project/'results/confirmation'/name
        spec = specs[name]
        registry_path, marker_path = root/'checkpoint_registry.json', root/'training_complete.json'
        registry, marker = read_json(registry_path), read_json(marker_path)
        _require_equal(read_json(root/'suite_config.json'), spec, name+' saved suite configuration')
        _require_equal(marker.get('status'), 'complete', name+' training status')
        _require_equal(marker.get('selected_checkpoints'), len(spec['models'])*3, name+' selected checkpoints')
        _require_equal(marker.get('registry_sha256'), sha256(registry_path), name+' registry hash')
        validate_registry(spec, registry, root)
        choices = {}
        for model in spec['models']:
            group = root/'training'/'etth2_D4'/model
            choice_path = group/'selection.json'; choice = read_json(choice_path)
            choices[model] = {'path': str(choice_path), 'sha256': sha256(choice_path)}
            for index in range(6):
                seed = SEEDS[0] if index < 4 else SEEDS[index-3]
                patch = spec['training_candidates'][index] if index < 4 else choice['winner']['patch']
                folder = group/(f'trial{index}_seed{seed}' if index < 4 else f'seed{seed}')
                cfg = {**spec['defaults'], 'dataset': 'etth2', 'horizon': 4, **patch, 'seed': seed,
                       'suite_role': 'tuning' if index < 4 else 'benchmark'}
                if model != 'ReMemTree': cfg['baseline'] = model
                checked = validate_training(folder, cfg, model)
                _require_equal(checked['summary']['total_steps'], 1000, 'Completed training steps')
                payload = torch.load(folder/'checkpoint.pt', map_location='cpu', weights_only=True)
                if model == 'ReMemTree':
                    for key in ('basis', 'encoder_init', 'readout_mode'):
                        _require_equal(payload['model_config'].get(key), cfg[key], 'Actual checkpoint '+key)
                else:
                    _require_equal(payload['model_config'].get('model_name'), model, 'Actual baseline model')
                identity = _manifest_identity(checked['data_manifest'])
                if common is None: common = identity
                _require_equal(identity, common, 'Cross-model data/target/scaler identity')
                csv_path = _resolve(project, cfg.get('data_root', 'data'))/'etth2.csv'
                _require_equal(sha256(csv_path), identity['sha256'], 'Actual ETTh2 snapshot')
                jobs.append({'suite': name, 'model': model, 'seed': seed, 'trial_index': index if index < 4 else None,
                             'folder': str(folder), 'files_sha256': {file: sha256(folder/file) for file in TRAIN_FILES}})
        suites[name] = {'config_path': str(project/f'configs/confirmation_{name}.yaml'),
                        'config_sha256': sha256(project/f'configs/confirmation_{name}.yaml'),
                        'root': str(root), 'registry_sha256': sha256(registry_path),
                        'training_complete_sha256': sha256(marker_path),
                        'suite_config_sha256': sha256(root/'suite_config.json'),
                        'registry': registry, 'selections': choices}
        designated = {Path(job['folder']) for job in jobs if job['suite'] == name}
        for filename in ('checkpoint.pt', 'training_summary.json'):
            if {path.parent for path in (root/'training').rglob(filename)} != designated:
                raise ValueError('Unplanned or missing training job artifacts: confirmation budget is exactly 42 jobs')
    if len(jobs) != 42 or len({row['folder'] for row in jobs}) != 42:
        raise ValueError('Exactly 42 distinct completed training jobs are required')
    return suites, jobs, common


def foundation_evidence(project, include, dependency_root):
    if not include:
        if dependency_root is not None:
            raise ValueError('--dependency-root requires --include-foundation')
        return None
    from run_foundation_suite import current_assets, asset_identity
    path = project/'configs/confirmation_chronos_native.yaml'
    cfg = _load_yaml(path)
    if dependency_root is not None: cfg['foundation_dependency_root'] = str(dependency_root)
    for key, value in {'dataset': 'etth2', 'horizon': 4, 'seed': SEEDS[0], 'split': 'ratio',
                       'lookback': 64, 'clip': 6., 'suite_role': 'benchmark', 'device': 'cuda',
                       'debug': True, 'threads': 1, 'foundation_dtype': 'float32'}.items():
        _require_equal(cfg.get(key), value, 'Supplementary native Chronos '+key)
    return {'config_path': str(path), 'config_sha256': sha256(path), 'effective_config': cfg,
            'protocol': 'native_raw512', 'assets': asset_identity(current_assets(cfg)),
            'scope': 'One supplementary zero-shot reference; not matched supervised pretraining/context budget.'}


def expected_evaluations(project, specs, foundation, suites):
    records = []
    for name in SUITES:
        root = project/'results/confirmation'/name
        for seed in SEEDS:
            names = BASELINES if name == 'baselines' else VARIANTS
            for method in names:
                model = method if name == 'baselines' else specs[name]['method_prefix']+method
                training_model = method if name == 'baselines' else 'ReMemTree'
                checkpoint = next(row for row in suites[name]['registry'] if row['model'] == training_model and row['seed'] == seed)
                records.append({'path': str(root/'benchmark'/f'etth2_D4_s{seed}'/method/'metrics.json'),
                                'dataset': 'etth2', 'horizon': 4, 'seed': seed, 'model': model,
                                'checkpoint_sha256': checkpoint['checkpoint_sha256'],
                                'suite_role': 'benchmark', 'split': 'test'})
    if foundation:
        from rememtree.foundation import PROTOCOLS
        records.append({'path': str(project/'results/confirmation/foundation/native_raw512/metrics.json'),
                        'dataset': 'etth2', 'horizon': 4, 'seed': SEEDS[0],
                        'model': PROTOCOLS['native_raw512']['name'], 'suite_role': 'benchmark', 'split': 'test'})
    return records


def prepare_freeze(project, include_foundation=False, dependency_root=None, require_existing=False):
    root = project/'results/confirmation'; freeze_path = root/'pretest_freeze.json'
    if require_existing and not freeze_path.is_file():
        raise ValueError('Evaluation/report requires a pre-existing complete pretest freeze; run --stage freeze first')
    if not freeze_path.exists():
        if list(root.rglob('metrics.json')) or list(root.rglob('predictions.npz')):
            raise ValueError('Test artifacts exist before the pretest freeze; do not retrospectively adopt them')
        if any(path.is_file() for folder in [*(root/name/'benchmark' for name in SUITES), root/'foundation']
               for path in folder.rglob('*')):
            raise ValueError('A partial test job exists before the pretest freeze')
    specs = {name: _load_yaml(project/f'configs/confirmation_{name}.yaml') for name in SUITES}
    binding = validate_specs(project, specs)
    mechanism = verify_mechanism(project, specs['refined'], binding)
    suites, training, identity = training_evidence(project, specs)
    foundation = foundation_evidence(project, include_foundation, dependency_root)
    data_paths = {_resolve(project, spec['defaults'].get('data_root', 'data'))/'etth2.csv' for spec in specs.values()}
    if foundation:
        data_paths.add(_resolve(project, foundation['effective_config'].get('data_root', 'data'))/'etth2.csv')
    for path in data_paths:
        _require_equal(sha256(path), identity['sha256'], 'Supervised/foundation data snapshot')
    upstream = _tslib_identity(project)
    expected = expected_evaluations(project, specs, foundation, suites)
    source_files = _source_files(project)
    snapshot_path = root/'pretest_source_snapshot.json'
    if snapshot_path.exists():
        _require_equal(read_json(snapshot_path)['files_sha256'], source_files, 'Pretest source snapshot')
    elif freeze_path.exists():
        raise ValueError('A frozen source snapshot is missing; do not recreate evidence')
    else:
        source_snapshot.snapshot(snapshot_path)
        _require_equal(read_json(snapshot_path)['files_sha256'], source_files, 'Fresh source snapshot')
    freeze = {'schema_version': 1, 'experiment': 'etth2_confirmation_v1',
              'source_snapshot': str(snapshot_path), 'source_snapshot_sha256': sha256(snapshot_path),
              'source_files_sha256': source_files,
              'official_tslib_source': upstream,
              'protocol_sha256': sha256(project/'docs/REFINEMENT_PROTOCOL.md'),
              'mechanism_selection': mechanism, 'suites': suites, 'training_jobs': training,
              'training_job_count': 42, 'steps_per_training_job': 1000, 'data_target_identity': identity,
              'data_csv_paths': sorted(str(path) for path in data_paths),
              'test_origin_index_interval': [identity['boundaries'][2], identity['boundaries'][3]-4],
              'test_target_index_interval': [identity['boundaries'][2]+4, identity['boundaries'][3]],
              'interval_convention': 'half-open global row indices; target = origin + 4',
              'primary_prediction_variant': 'full_retain', 'foundation': foundation,
              'expected_test_evaluations': expected, 'expected_test_evaluation_count': 52 if foundation else 51,
              'execution_cost_family_map': dict(FAMILIES), 'execution_cost_policies': ['adaptive'],
              'execution_cost_references': ['full_retain', 'uniform_4', 'uniform_16'],
              'expected_execution_cost_seed_pairs': 18, 'expected_execution_cost_complete_groups': 6,
              'test_predictions_preceded_by_freeze': True,
              'scope': 'Fixed ETTh2 confirmation only; no score-based exclusions, retraining, or test selection.'}
    study.immutable_json(freeze_path, freeze)
    return freeze, specs


def _assert_frozen_files(project, freeze):
    _require_equal(_source_files(project), freeze['source_files_sha256'], 'Current frozen source')
    _require_equal(_tslib_identity(project), freeze['official_tslib_source'], 'Current official TSLib source')
    _require_equal(sha256(freeze['source_snapshot']), freeze['source_snapshot_sha256'], 'Frozen source snapshot evidence')
    _require_equal(sha256(project/'docs/REFINEMENT_PROTOCOL.md'), freeze['protocol_sha256'], 'Frozen protocol')
    for path in freeze['data_csv_paths']:
        _require_equal(sha256(path), freeze['data_target_identity']['sha256'], 'Frozen actual data snapshot')
    mechanism = freeze['mechanism_selection']
    _require_equal(sha256(mechanism['path']), mechanism['sha256'], 'Frozen global mechanism selection')
    for job in freeze['training_jobs']:
        for name, digest in job['files_sha256'].items():
            _require_equal(sha256(Path(job['folder'])/name), digest, 'Frozen training artifact '+name)
    for suite in freeze['suites'].values():
        for path, digest in [(Path(suite['config_path']), suite['config_sha256']),
                             (Path(suite['root'])/'checkpoint_registry.json', suite['registry_sha256']),
                             (Path(suite['root'])/'training_complete.json', suite['training_complete_sha256']),
                             (Path(suite['root'])/'suite_config.json', suite['suite_config_sha256'])]:
            _require_equal(sha256(path), digest, 'Frozen suite evidence')
        for selected in suite['selections'].values():
            _require_equal(sha256(selected['path']), selected['sha256'], 'Frozen validation selection')


def _run_suite_evaluation(project, suite):
    subprocess.run([sys.executable, str(project/'scripts/run_suite.py'), '--config', suite['config_path'],
                    '--output', suite['root'], '--stage', 'evaluate'], cwd=project, check=True)


def _run_foundation(project, frozen):
    from run_foundation_suite import current_assets, asset_identity, verify_foundation_run
    from rememtree.evaluate_foundation import evaluate_foundation
    cfg = frozen['effective_config']; assets = current_assets(cfg)
    _require_equal(asset_identity(assets), frozen['assets'], 'Frozen foundation source/weights')
    folder = project/'results/confirmation/foundation/native_raw512'
    completed_job(folder, 'metrics.json', lambda: evaluate_foundation(cfg, folder, 'native_raw512', 'test'),
                  validator=lambda: verify_foundation_run(folder, cfg, 'native_raw512', assets, allow_running=True))


def _verify_foundation(project, frozen):
    from run_foundation_suite import current_assets, asset_identity, verify_foundation_run
    cfg = frozen['effective_config']; assets = current_assets(cfg)
    _require_equal(asset_identity(assets), frozen['assets'], 'Frozen foundation source/weights')
    return verify_foundation_run(project/'results/confirmation/foundation/native_raw512',
                                 cfg, 'native_raw512', assets, allow_running=False)


def evaluate_frozen(project, freeze):
    root = project/'results/confirmation'
    if not (root/'pretest_freeze.json').is_file():
        raise ValueError('No pretest freeze: inference is forbidden')
    _require_equal(read_json(root/'pretest_freeze.json'), freeze, 'On-disk pretest freeze')
    _assert_frozen_files(project, freeze)
    expected = {Path(row['path']) for row in freeze['expected_test_evaluations']}
    if set(root.rglob('metrics.json'))-expected:
        raise ValueError('Unplanned metrics exist inside the confirmation scope')
    for name in SUITES:
        _assert_frozen_files(project, freeze)
        print(f'Confirmation test evaluation, serial suite: {name}', flush=True)
        _run_suite_evaluation(project, freeze['suites'][name])
    if freeze['foundation']:
        _assert_frozen_files(project, freeze)
        print('Confirmation supplementary native Chronos evaluation', flush=True)
        _run_foundation(project, freeze['foundation'])
    _assert_frozen_files(project, freeze)


def execution_report(results, output):
    """Adapt declared family labels only; preserve the phase-1 reporter defaults."""
    import compare_execution_costs as costs
    previous_families, previous_policies = costs.FAMILIES, costs.ADAPTIVE
    try:
        costs.FAMILIES = dict(FAMILIES); costs.ADAPTIVE = ('adaptive',)
        report = costs.compare(results, output, expected_seeds=SEEDS)
    finally:
        costs.FAMILIES, costs.ADAPTIVE = previous_families, previous_policies
    if report['pair_rows'] != 18 or report['matched_pair_rows'] != 18 or report['complete_groups'] != 6:
        raise ValueError('Confirmation costs require all 18 valid seed pairs and six complete groups; no empty/partial report is complete')
    report['confirmation_family_map'] = dict(FAMILIES)
    report['confirmation_policies'] = ['adaptive']
    save_json(Path(output)/'execution_cost_report.json', report)
    path = Path(output)/'EXECUTION_COSTS.md'
    if path.exists():
        text = path.read_text(encoding='utf-8').replace('模型分别按原始与 FullBasis 名称配对', '模型分别按预声明 Control/ 与 Refined/ 名称配对')
        path.write_text(text, encoding='utf-8')
    return report


def report_frozen(project, freeze):
    from verify_artifacts import verify, verify_evaluation
    from summarize_results import summarize
    _assert_frozen_files(project, freeze)
    root = project/'results/confirmation'
    expected = freeze['expected_test_evaluations']
    _require_equal(set(root.rglob('metrics.json')), {Path(row['path']) for row in expected}, 'Complete confirmation evaluation path coverage')
    for row in expected:
        verify_evaluation(row['path'], {key: value for key, value in row.items() if key != 'path'})
    if freeze['foundation']:
        _verify_foundation(project, freeze['foundation'])
    audit = verify(root)
    _require_equal(audit['count'], freeze['expected_test_evaluation_count'], 'Verified confirmation count')
    summarize(root, project/'reports/confirmation', comparison_scope='forecast_task')
    costs = execution_report(root, project/'reports/confirmation_execution_costs')
    completion = {'status': 'complete', 'pretest_freeze_sha256': sha256(root/'pretest_freeze.json'),
                  'evaluations': len(expected), 'training_jobs_verified': 42,
                  'artifact_verification_sha256': sha256(root/'artifact_verification.json'),
                  'execution_cost_pairs': costs['matched_pair_rows'], 'execution_cost_complete_groups': costs['complete_groups'],
                  'primary_prediction_variant': 'full_retain', 'comparison_scope': 'forecast_task',
                  'supplementary_native_foundation': freeze['foundation'] is not None,
                  'test_selection_or_retraining': False}
    study.immutable_json(root/'confirmation_complete.json', completion)
    return completion


@contextlib.contextmanager
def _working_directory(path):
    previous = Path.cwd()
    os.chdir(path)
    try: yield
    finally: os.chdir(previous)


def run(stage='all', include_foundation=False, dependency_root=None):
    if stage not in {'freeze', 'evaluate', 'report', 'all'}:
        raise ValueError('Unknown confirmation stage')
    project = project_root()
    with _working_directory(project):
        freeze, _ = prepare_freeze(project, include_foundation, dependency_root, require_existing=stage in {'evaluate', 'report'})
        if stage == 'freeze': return freeze
        if stage in {'evaluate', 'all'}: evaluate_frozen(project, freeze)
        if stage in {'report', 'all'}: return report_frozen(project, freeze)
        return {'status': 'evaluated', 'expected_evaluations': freeze['expected_test_evaluation_count']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['freeze', 'evaluate', 'report', 'all'], default='all')
    parser.add_argument('--include-foundation', action='store_true', help='Freeze and execute the predeclared supplementary native_raw512 reference (52 rather than 51 records)')
    parser.add_argument('--dependency-root', help='Isolated Chronos dependency directory; requires --include-foundation')
    args = parser.parse_args()
    result = run(args.stage, args.include_foundation, args.dependency_root)
    print(json.dumps({'stage': args.stage, 'status': result.get('status', 'frozen'),
                      'expected_evaluations': result.get('expected_test_evaluation_count', result.get('evaluations'))}, ensure_ascii=False))
