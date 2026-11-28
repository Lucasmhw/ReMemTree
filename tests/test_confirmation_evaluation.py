"""Mocked orchestration with synthetic training evidence; no real test scores."""
from copy import deepcopy
from pathlib import Path
import shutil
import sys

import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import run_confirmation_evaluation as confirm
import run_suite
from rememtree.utils import save_json, sha256
from test_representation_study import phase1
from test_select_representation import completed


@pytest.fixture
def confirmation(tmp_path, monkeypatch):
    real_project = Path(confirm.__file__).resolve().parents[1]
    project = tmp_path/'next'; (project/'configs').mkdir(parents=True)
    (project/'docs').mkdir(); (project/'docs/REFINEMENT_PROTOCOL.md').write_text('Frozen fixture protocol')
    (project/'scripts').mkdir(); (project/'scripts/frozen.py').write_text('FROZEN = True\n')
    (project/'data').mkdir(); (project/'data/etth2.csv').write_text('synthetic source, no predictions\n')
    for name in ('baselines', 'control', 'refined', 'rememtree_template', 'chronos_native'):
        shutil.copyfile(real_project/f'configs/confirmation_{name}.yaml', project/f'configs/confirmation_{name}.yaml')
    selection_path = project/'results/representation_study/global_selection.json'
    save_json(selection_path, {'synthetic_validation_selection': True})
    refined_path = project/'configs/confirmation_refined.yaml'
    spec = confirm._load_yaml(refined_path)
    spec['mechanism_selection']['global_selection_sha256'] = sha256(selection_path)
    refined_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding='utf-8')
    manifest = {'dataset': 'etth2', 'sha256': sha256(project/'data/etth2.csv'),
                'p': 7, 'columns': [f'v{i}' for i in range(7)], 'split': 'ratio',
                'lookback': 64, 'horizon': 4, 'boundaries': [0, 140, 160, 200],
                'scaler': {'clip': 6., 'mean': [0.]*7, 'std': [1.]*7},
                'missing_policy': 'causal fill', 'label_policy': 't+D within split', 'reset_policy': 'zero'}
    for name in confirm.SUITES:
        spec = confirm._load_yaml(project/f'configs/confirmation_{name}.yaml')
        root = project/'results/confirmation'/name
        save_json(root/'suite_config.json', spec)
        registry = []
        for model in spec['models']:
            group = root/'training'/'etth2_D4'/model
            candidates = []
            for index in range(6):
                seed = confirm.SEEDS[0] if index < 4 else confirm.SEEDS[index-3]
                patch = spec['training_candidates'][index] if index < 4 else spec['training_candidates'][1]
                cfg = {**spec['defaults'], 'dataset': 'etth2', 'horizon': 4, **patch, 'seed': seed,
                       'suite_role': 'tuning' if index < 4 else 'benchmark'}
                if model != 'ReMemTree': cfg['baseline'] = model
                folder = group/(f'trial{index}_seed{seed}' if index < 4 else f'seed{seed}')
                folder.mkdir(parents=True)
                model_config = ({'basis': 'complete', 'encoder_init': cfg['encoder_init'], 'readout_mode': cfg['readout_mode']}
                                if model == 'ReMemTree' else {'model_type': 'tslib_baseline', 'model_name': model})
                torch.save({'training_config': cfg, 'data_manifest': manifest, 'model_config': model_config}, folder/'checkpoint.pt')
                score = [.4, .2, .3, .5][index] if index < 4 else .2
                save_json(folder/'config.json', cfg); save_json(folder/'data_manifest.json', manifest)
                save_json(folder/'training_summary.json', {'total_steps': 1000, 'selection_metric': 'standardized_unclipped_mse',
                    'best_val_selection_mse': score, 'checkpoint_sha256': sha256(folder/'checkpoint.pt')})
                save_json(folder/'reload_check.json', {'passed': True}); save_json(folder/'environment.json', {'fixture': True})
                (folder/'train_log.csv').write_text('synthetic mocked validator evidence\n')
                if index < 4:
                    candidates.append({'trial': index, 'patch': patch, 'validation_mse': score, 'checkpoint': str(folder/'checkpoint.pt')})
                if index == 1 or index >= 4:
                    registry.append({'dataset': 'etth2', 'horizon': 4, 'seed': seed, 'model': model,
                                     'checkpoint': str(folder/'checkpoint.pt'), 'checkpoint_sha256': sha256(folder/'checkpoint.pt')})
            save_json(group/'selection.json', {'dataset': 'etth2', 'horizon': 4, 'model': model,
                                               'candidates': candidates, 'winner': candidates[1]})
        save_json(root/'checkpoint_registry.json', registry)
        save_json(root/'training_complete.json', {'status': 'complete', 'selected_checkpoints': len(registry),
                                                  'registry_sha256': sha256(root/'checkpoint_registry.json')})
    checked = []
    def fake_validate(folder, config=None, model=None, allow_running=False):
        folder = Path(folder); cfg = confirm.read_json(folder/'config.json')
        payload = torch.load(folder/'checkpoint.pt', weights_only=True)
        assert cfg == payload['training_config']
        assert all(cfg.get(k) == v for k, v in (config or {}).items())
        summary = confirm.read_json(folder/'training_summary.json')
        if summary['checkpoint_sha256'] != sha256(folder/'checkpoint.pt'):
            raise ValueError('Fixture checkpoint changed')
        checked.append(str(folder))
        return {'config': cfg, 'summary': summary, 'model': model,
                'data_manifest': confirm.read_json(folder/'data_manifest.json'), 'checkpoint_sha256': sha256(folder/'checkpoint.pt')}
    monkeypatch.setattr(confirm, 'validate_training', fake_validate)
    monkeypatch.setattr(run_suite, 'validate_training', fake_validate)
    monkeypatch.setattr(confirm, 'project_root', lambda: project)
    def fake_mechanism(project, refined, binding):
        path = project/binding['global_selection_file']
        confirm._require_equal(sha256(path), binding['global_selection_sha256'], 'Fixture global selection hash')
        return {'path': str(path), 'sha256': sha256(path), 'twenty_candidates_reverified': True}
    monkeypatch.setattr(confirm, 'verify_mechanism', fake_mechanism)
    monkeypatch.setattr(confirm, '_tslib_identity', lambda project: {'fixture_source_hash': 'stable'})
    monkeypatch.setattr(confirm.source_snapshot, 'snapshot',
                        lambda output: save_json(output, {'files_sha256': confirm._source_files(project), 'environment': {'fixture': True}}))
    return project, checked


def test_freeze_checks_all_42_jobs_without_inference_and_resume_is_identical(confirmation, monkeypatch):
    project, checked = confirmation
    monkeypatch.setattr(confirm, '_run_suite_evaluation', lambda *a: pytest.fail('No inference during freeze'))
    freeze = confirm.run('freeze')
    assert len(freeze['training_jobs']) == 42 and len(set(checked)) == 42
    assert freeze['expected_test_evaluation_count'] == 51
    assert len(freeze['expected_test_evaluations']) == 51
    for row in freeze['expected_test_evaluations']:
        suite = 'control' if row['model'].startswith('Control/') else 'refined' if row['model'].startswith('Refined/') else 'baselines'
        model = 'ReMemTree' if suite != 'baselines' else row['model']
        registered = next(item for item in freeze['suites'][suite]['registry'] if item['model'] == model and item['seed'] == row['seed'])
        assert row['checkpoint_sha256'] == registered['checkpoint_sha256']
    assert freeze['test_target_index_interval'] == [164, 200]
    target = project/'results/confirmation/pretest_freeze.json'; before = target.read_bytes()
    assert confirm.run('freeze') == freeze and target.read_bytes() == before


def test_evaluate_requires_existing_freeze_even_when_training_is_complete(confirmation, monkeypatch):
    _, checked = confirmation
    monkeypatch.setattr(confirm, '_run_suite_evaluation', lambda *a: pytest.fail('Must not evaluate'))
    with pytest.raises(ValueError, match='pre-existing complete pretest freeze'):
        confirm.run('evaluate')
    assert checked == []


def test_test_artifacts_cannot_be_adopted_retroactively(confirmation):
    project, _ = confirmation
    save_json(project/'results/confirmation/control/benchmark/old/metrics.json', {'not_read': True})
    with pytest.raises(ValueError, match='before the pretest freeze'):
        confirm.run('all')
    assert not (project/'results/confirmation/pretest_freeze.json').exists()


@pytest.mark.parametrize('change', ['missing_registry', 'missing_marker', 'bad_registry', 'not_1000_steps', 'scaler', 'head'])
def test_incomplete_or_mismatched_training_cannot_freeze(confirmation, change):
    project, _ = confirmation
    root = project/'results/confirmation/refined'
    folder = root/'training/etth2_D4/ReMemTree/trial3_seed20261127'
    if change == 'missing_registry': (root/'checkpoint_registry.json').unlink()
    elif change == 'missing_marker': (root/'training_complete.json').unlink()
    elif change == 'bad_registry':
        path = root/'checkpoint_registry.json'; rows = confirm.read_json(path); rows.pop(); save_json(path, rows)
    elif change == 'not_1000_steps':
        path = folder/'training_summary.json'; value = confirm.read_json(path); value['total_steps'] = 999; save_json(path, value)
    elif change == 'scaler':
        path = folder/'data_manifest.json'; value = confirm.read_json(path); value['scaler']['std'][0] = 2.; save_json(path, value)
    else:
        path = folder/'checkpoint.pt'; value = torch.load(path, weights_only=True); value['model_config']['readout_mode'] = 'shared'; torch.save(value, path)
        summary = confirm.read_json(folder/'training_summary.json'); summary['checkpoint_sha256'] = sha256(path); save_json(folder/'training_summary.json', summary)
    with pytest.raises((ValueError, FileNotFoundError)):
        confirm.run('freeze')
    assert not (project/'results/confirmation/pretest_freeze.json').exists()


def test_global_selection_hash_mismatch_blocks_freeze(confirmation):
    project, _ = confirmation
    (project/'results/representation_study/global_selection.json').write_text('changed')
    with pytest.raises(ValueError, match='global selection hash'):
        confirm.run('freeze')


@pytest.mark.parametrize('change', ['source', 'config', 'weights'])
def test_frozen_changes_refuse_resume_and_never_infer(confirmation, monkeypatch, change):
    project, _ = confirmation
    confirm.run('freeze')
    if change == 'source': (project/'scripts/frozen.py').write_text('CHANGED = True\n')
    elif change == 'config':
        with (project/'configs/confirmation_baselines.yaml').open('a') as stream: stream.write('\n# changed bytes\n')
    else:
        checkpoint = next((project/'results/confirmation/control/training').rglob('checkpoint.pt'))
        checkpoint.write_bytes(b'changed')
    monkeypatch.setattr(confirm, '_run_suite_evaluation', lambda *a: pytest.fail('No changed frozen inference'))
    with pytest.raises(Exception): confirm.run('evaluate')


def test_evaluation_uses_only_serial_evaluate_commands_and_same_order(confirmation, monkeypatch):
    project, _ = confirmation
    confirm.run('freeze')
    commands = []
    def call(command, cwd, check):
        assert Path(cwd) == project and check
        assert command[-2:] == ['--stage', 'evaluate']
        assert 'train' not in command
        commands.append(command)
    monkeypatch.setattr(confirm.subprocess, 'run', call)
    confirm.run('evaluate'); confirm.run('evaluate')
    assert [Path(command[3]).stem for command in commands] == [f'confirmation_{name}' for name in confirm.SUITES]*2


def test_report_requires_exact_coverage_before_summary_or_publication(confirmation, monkeypatch):
    project, _ = confirmation
    confirm.run('freeze')
    import summarize_results
    monkeypatch.setattr(summarize_results, 'summarize', lambda *a, **k: pytest.fail('Incomplete scope cannot publish summary'))
    with pytest.raises(ValueError, match='path coverage'):
        confirm.run('report')
    assert not (project/'results/confirmation/confirmation_complete.json').exists()


def test_optional_foundation_scope_is_frozen_and_has_exact_52_paths(confirmation, monkeypatch):
    _, _ = confirmation
    monkeypatch.setattr(confirm, 'foundation_evidence', lambda project, include, dependencies:
                        {'protocol': 'native_raw512', 'effective_config': {}, 'assets': {}} if include else None)
    freeze = confirm.run('freeze', include_foundation=True)
    assert len(freeze['expected_test_evaluations']) == 52
    assert sum('foundation/native_raw512' in row['path'].replace('\\', '/') for row in freeze['expected_test_evaluations']) == 1
    with pytest.raises(ValueError, match='Immutable study evidence changed'):
        confirm.run('freeze', include_foundation=False)


@pytest.mark.parametrize('pairs,groups', [(0, 0), (17, 6), (18, 5), (18, 6)])
def test_cost_mapping_requires_actual_complete_pairs_and_restores_defaults(tmp_path, monkeypatch, pairs, groups):
    import compare_execution_costs as costs
    original_families, original_policies = deepcopy(costs.FAMILIES), costs.ADAPTIVE
    def fake_compare(results, output, expected_seeds):
        assert costs.FAMILIES == {'Control': 'Control/', 'Refined': 'Refined/'}
        assert costs.ADAPTIVE == ('adaptive',) and expected_seeds == confirm.SEEDS
        return {'pair_rows': pairs, 'matched_pair_rows': pairs, 'complete_groups': groups}
    monkeypatch.setattr(costs, 'compare', fake_compare)
    if pairs == 18 and groups == 6:
        result = confirm.execution_report(tmp_path/'results', tmp_path/'costs')
        assert result['confirmation_family_map'] == confirm.FAMILIES
    else:
        with pytest.raises(ValueError, match='all 18 valid seed pairs'):
            confirm.execution_report(tmp_path/'results', tmp_path/'costs')
    assert costs.FAMILIES == original_families and costs.ADAPTIVE == original_policies


def test_cost_adapter_really_verifies_18_seed_pairs_from_24_synthetic_artifacts(tmp_path):
    from test_execution_cost_report import cost_fixture
    import compare_execution_costs as costs
    original_families, original_policies = deepcopy(costs.FAMILIES), costs.ADAPTIVE
    for family, prefix in confirm.FAMILIES.items():
        for seed in confirm.SEEDS:
            for policy in ('adaptive', 'full_retain', 'uniform_4', 'uniform_16'):
                cost_fixture(tmp_path/'results'/family, prefix+policy, seed, cheap=policy == 'adaptive')
    report = confirm.execution_report(tmp_path/'results', tmp_path/'report')
    assert report['evaluations_verified'] == 24
    assert report['pair_rows'] == report['matched_pair_rows'] == 18
    assert report['complete_groups'] == 6
    assert all(group['paired_seeds'] == list(confirm.SEEDS) for group in report['groups'])
    assert {group['family'] for group in report['groups']} == set(confirm.FAMILIES)
    assert costs.FAMILIES == original_families and costs.ADAPTIVE == original_policies


def test_full_52_record_reporting_uses_confirmation_only_and_forecast_task(confirmation, monkeypatch):
    project, _ = confirmation
    import verify_artifacts
    import summarize_results
    monkeypatch.setattr(confirm, 'foundation_evidence', lambda project, include, dependencies:
                        {'protocol': 'native_raw512', 'effective_config': {}, 'assets': {}} if include else None)
    freeze = confirm.run('freeze', include_foundation=True)
    for row in freeze['expected_test_evaluations']:
        save_json(row['path'], {key: value for key, value in row.items() if key != 'path'})
    checked, summarized = [], []
    def fake_verify_one(path, expected):
        assert confirm.read_json(path) == expected
        checked.append(str(path))
    def fake_verify(root):
        assert root == project/'results/confirmation'
        report = {'passed': True, 'count': 52}
        save_json(root/'artifact_verification.json', report)
        return report
    def fake_summary(results, output, comparison_scope):
        assert results == project/'results/confirmation'
        assert output == project/'reports/confirmation'
        assert comparison_scope == 'forecast_task'
        summarized.append(True)
    monkeypatch.setattr(verify_artifacts, 'verify_evaluation', fake_verify_one)
    monkeypatch.setattr(verify_artifacts, 'verify', fake_verify)
    monkeypatch.setattr(summarize_results, 'summarize', fake_summary)
    monkeypatch.setattr(confirm, 'execution_report', lambda *a: {'matched_pair_rows': 18, 'complete_groups': 6})
    monkeypatch.setattr(confirm, '_verify_foundation', lambda project, frozen: {'verified': True})
    report = confirm.run('report', include_foundation=True)
    assert report['status'] == 'complete' and report['evaluations'] == 52
    assert len(checked) == 52 and summarized == [True]
    assert report['primary_prediction_variant'] == 'full_retain'
    assert confirm.run('report', include_foundation=True) == report


def test_real_mechanism_verifier_checks_all_twenty_and_recomputes_global_choice(completed):
    root, _, _ = completed
    global_choice = confirm.selection.run(root)
    path = root/'global_selection.json'
    binding = {'global_selection_file': str(path), 'global_selection_sha256': sha256(path)}
    refined = {'defaults': {key: global_choice['winner'][key] for key in ('encoder_init', 'readout_mode')}}
    project = Path(confirm.__file__).resolve().parents[1]
    result = confirm.verify_mechanism(project, refined, binding)
    assert result['twenty_candidates_reverified']
    global_choice = confirm.read_json(path)
    global_choice['winner']['candidate_index'] = 3
    save_json(path, global_choice); binding['global_selection_sha256'] = sha256(path)
    with pytest.raises(ValueError, match='Global winning mechanism'):
        confirm.verify_mechanism(project, refined, binding)
