"""Cheap synthetic orchestration and strict score-audit tests; no real test results."""
from copy import deepcopy
import csv
from pathlib import Path
import shutil
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import run_dataset_refinement as study
from rememtree.data import load_dataset, Scaler
from rememtree.utils import save_json, sha256


PAIRS = ((.30, .45), (.24, .42), (.20, .50), (.21, .36))


def write_training(folder, cfg, manifest, pair=None):
    """Synthetic full-length logs make MSE-only and minimax optima disagree."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    index = next(i for i, patch in enumerate(study.CANDIDATES) if all(cfg[k] == v for k, v in patch.items()))
    pair = PAIRS[index] if pair is None else pair
    normalizers = {'mse': cfg['selection_mse_normalizer'], 'mae': cfg['selection_mae_normalizer']}
    best_step = min(cfg.get('validate_every', 50), cfg['steps'])
    columns = ['step', 'epoch', 'train_loss', 'train_mse', 'grad_norm', 'lr', 'seconds',
               'val_mse', 'val_selection_mse', 'val_standardized_mse', 'val_standardized_mae', 'val_selection_score']
    with (folder/'train_log.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
        for step in range(1, cfg['steps']+1):
            row = {'step': step, 'epoch': 1., 'train_loss': .2, 'train_mse': .1,
                   'grad_norm': .1, 'lr': cfg['lr'], 'seconds': step*.001}
            if step == 1 or step % cfg.get('validate_every', 50) == 0 or step == cfg['steps']:
                mse, mae = (pair[0]/2, pair[1]*3) if step < best_step else pair
                row.update(val_mse=mse/manifest['p'], val_selection_mse=mse,
                           val_standardized_mse=mse, val_standardized_mae=mae,
                           val_selection_score=max(mse/normalizers['mse'], mae/normalizers['mae']))
            writer.writerow(row)
    score = max(pair[0]/normalizers['mse'], pair[1]/normalizers['mae'])
    selected = {'best_step': best_step, 'val_mse': pair[0]/manifest['p'], 'val_selection_mse': pair[0],
                'best_val_selection_mse': pair[0], 'val_standardized_mse': pair[0], 'val_standardized_mae': pair[1],
                'val_selection_score': score, 'best_val_selection_score': score, 'selection_metric': study.METRIC,
                'selection_normalizers': normalizers, 'training_loss': cfg['training_loss']}
    payload = {'training_config': cfg, 'data_manifest': manifest,
               'model_config': {key: cfg[key] for key in ('basis', 'encoder_init', 'readout_mode', 'base_mode')}, **selected}
    torch.save(payload, folder/'checkpoint.pt')
    save_json(folder/'config.json', cfg); save_json(folder/'data_manifest.json', manifest)
    save_json(folder/'training_summary.json', {**selected, 'total_steps': cfg['steps'],
               'best_val_mse_model_scale': pair[0]/manifest['p'], 'checkpoint_sha256': sha256(folder/'checkpoint.pt')})
    save_json(folder/'reload_check.json', {'passed': True, 'max_abs_diff': 0., 'rtol': 0., 'atol': 0.,
        'checkpoint_sha256': sha256(folder/'checkpoint.pt'), 'verified_on': 'validation; test reload is separate',
        'best_step': best_step, 'predictions_checked': manifest['boundaries'][2]-manifest['boundaries'][1]-4})
    save_json(folder/'environment.json', {'synthetic_fixture': True})
    return folder/'checkpoint.pt'


@pytest.fixture
def setup_study(tmp_path, monkeypatch):
    actual_project = Path(study.__file__).resolve().parents[1]
    project = tmp_path/'dataset'; phase2 = tmp_path/'phase2/results'
    for relative in study.CODE_FILES:
        target = project/relative; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(actual_project/relative, target)
    protocol = project/'docs/DATASET_REFINEMENT_PROTOCOL.md'; protocol.parent.mkdir()
    shutil.copyfile(actual_project/'docs/DATASET_REFINEMENT_PROTOCOL.md', protocol)
    data = project/'data'; data.mkdir()
    tasks = {}
    for dataset in study.DATASETS:
        t = np.arange(120)
        pd.DataFrame({'date': t.astype(str), 'a': np.sin(t/5), 'b': np.cos(t/7)}).to_csv(data/f'{dataset}.csv', index=False)
        _, _, manifest = load_dataset(dataset, data, 4, 4, 3.)
        cfg = {'dataset': dataset, 'data_root': str(data), 'horizon': 4, 'seed': study.SEEDS[0],
               'lookback': 4, 'clip': 3., 'basis': 'complete', 'encoder_init': 'unit_norm',
               'readout_mode': 'directional', 'feature_dim': 4, 'state_dim': 4, 'r_b': 3., 'r_c': 2.,
               'ridge': .123, 'burn_in': 4, 'score_length': 4, 'batch_size': 2, 'lr': .007,
               'steps': 1000 if dataset == 'etth2' else 300, 'validate_every': 50,
               'device': 'cpu', 'debug': True, 'threads': 1, 'suite_role': 'development',
               'selection_metric': 'standardized_unclipped_mse'}
        source = phase2/dataset/'source'; source.mkdir(parents=True)
        torch.save({'training_config': cfg, 'data_manifest': manifest, 'val_selection_mse': .25,
                    'model_config': {key: cfg[key] for key in ('basis', 'encoder_init', 'readout_mode')}}, source/'checkpoint.pt')
        for name in study.TRAIN_FILES:
            if name != 'checkpoint.pt': (source/name).write_text('synthetic source evidence')
        ref = source/'source_selection.json'; save_json(ref, {'fixed_source': True})
        tasks[dataset] = {'dataset': dataset, 'horizon': 4, 'source_policy': 'fixture fixed source',
            'source_checkpoint': str(source/'checkpoint.pt'), 'source_checkpoint_sha256': sha256(source/'checkpoint.pt'),
            'source_training_files_sha256': study._files(source), 'source_training_config': cfg,
            'data_manifest': manifest, 'source_csv': str(data/f'{dataset}.csv'), 'source_csv_sha256': sha256(data/f'{dataset}.csv'),
            'training_data_root': str(data), 'steps': cfg['steps'], 'source_evidence_sha256': {str(ref): sha256(ref)}}
    monkeypatch.setattr(study, 'assert_dataset_import', lambda: project)
    monkeypatch.setattr(study, 'source_task', lambda name, phase2_results, project: deepcopy(tasks[name]))
    def checkpoint_load(path):
        payload = torch.load(path, weights_only=True)
        return SimpleNamespace(manifest=payload['data_manifest']), payload
    forward_splits = []
    def dense_predict(model, segment):
        assert segment.name == 'val', 'Test forward is forbidden'
        forward_splits.append(segment.name)
        scaler = Scaler.from_dict(model.manifest['scaler'])
        truth = (segment.raw[4:]-scaler.mean)/scaler.std
        return (truth+.5)/np.sqrt(truth.shape[1])
    monkeypatch.setattr(study, 'checkpoint_load', checkpoint_load)
    monkeypatch.setattr(study, 'dense_predict', dense_predict)
    calls = []
    def fake_train(cfg, folder):
        calls.append(dict(cfg))
        return write_training(folder, cfg, tasks[cfg['dataset']]['data_manifest'])
    monkeypatch.setattr(study, 'train', fake_train)
    original_read = study.read_json
    def guarded(path):
        assert Path(path).name != 'metrics.json', 'Test score file must never be read'
        return original_read(path)
    monkeypatch.setattr(study, 'read_json', guarded)
    return project, phase2, tasks, calls, forward_splits


def test_all_six_tasks_use_only_fixed_budget_configs_and_exactly_36_fresh_jobs(setup_study, tmp_path):
    project, phase2, tasks, calls, forwards = setup_study
    output = tmp_path/'study'
    result = study.run(phase2, output)
    assert result['training_jobs'] == 36 and result['selected_checkpoints'] == 18
    assert len(calls) == 36 and forwards == ['val']*12
    assert all(choice['winner']['candidate_index'] == 3 for choice in result['selections'])
    assert all(cfg['lr'] == .007 and cfg['ridge'] == .123 and cfg['readout_mode'] == 'directional' for cfg in calls)
    assert all(cfg['steps'] == (1000 if cfg['dataset'] == 'etth2' else 300) for cfg in calls)
    for cfg in calls:
        assert cfg['selection_metric'] == study.METRIC
        assert cfg['selection_mse_normalizer'] == pytest.approx(.25)
        assert cfg['selection_mae_normalizer'] == pytest.approx(.5)
        assert cfg['base_mode'] == 'persistence_delta' if cfg['seed'] != study.SEEDS[0] else True
    assert not result['test_predictions_performed'] and not result['test_metrics_read']
    assert not list(output.rglob('metrics.json'))


def test_plan_has_no_forward_train_and_verified_resume_is_pure_read_only(setup_study, tmp_path, monkeypatch):
    _, phase2, _, calls, forwards = setup_study; output = tmp_path/'single'
    design = study.run(phase2, output, ['etth1'], 'plan')
    assert not calls and not forwards and set(design['source_hashes']) == set(study.CODE_FILES)
    report = study.run(phase2, output, ['etth1'], 'train')
    before = {path: sha256(path) for path in output.rglob('*') if path.is_file()}
    monkeypatch.setattr(study, 'train', lambda *a: pytest.fail('No training during verification/resume'))
    monkeypatch.setattr(study, 'dense_predict', lambda *a: pytest.fail('No source forward during verification/resume'))
    verified = study.verify_study(output)
    assert verified['dataset'] == 'etth1' and len(verified['training_jobs']) == 6
    assert len(verified['selected_checkpoints']) == 3
    assert all('config' in row and 'data_manifest' in row for row in verified['selected_checkpoints'])
    assert all(sha256(path) == value for path, value in verified['files_sha256'].items())
    assert study.run(phase2, output, ['etth1'], 'train') == report
    assert all(sha256(path) == value for path, value in before.items())
    assert len(calls) == 6 and len(forwards) == 2


def test_new_control_denominator_pareto_and_two_metric_guard_are_distinct_from_source_score():
    rows = [{'candidate_index': i, 'validation_mse': mse, 'validation_mae': mae,
             'checkpoint_selection_score': 900-i} for i, (mse, mae) in enumerate(PAIRS)]
    choice = study.select_candidates(rows)
    assert choice['winner']['candidate_index'] == 3
    assert choice['new_control_denominators'] == {'mse': .30, 'mae': .45}
    assert choice['candidates'][2]['pareto_efficient'] and not choice['candidates'][2]['both_not_worse_than_control']
    assert choice['candidates'][3]['max_ratio_to_new_control'] == pytest.approx(.8)
    rows[1].update(validation_mse=.30, validation_mae=.30)
    rows[2].update(validation_mse=.5, validation_mae=.5)
    rows[3].update(validation_mse=.4, validation_mae=.2)
    assert study.select_candidates(rows)['winner']['candidate_index'] == 0  # exact minimax tie retains earliest index


def test_historical_cross_environment_allowance_never_changes_new_selection_tolerance():
    archived, current = .2238660617655935, .22386606176753227
    report = study.historical_source_comparison(current, archived)
    assert report['current_validation_mse'] == current and report['archived_validation_mse'] == archived
    assert report['absolute_difference'] == abs(current-archived)
    assert report['rtol'] == 1e-8 and report['atol'] == 1e-10
    with pytest.raises(ValueError, match='actual validation evidence'):
        study._close(current, archived, 'New training evidence remains strict')
    with pytest.raises(ValueError, match='beyond the fixed'):
        study.historical_source_comparison(archived+1e-5, archived)


def test_only_weather_derivation_timestamp_is_disclosed_without_ignoring_source_metadata():
    source = {'dataset': 'weather_clean', 'sha256': 'csv', 'scaler': {'mean': [1.], 'std': [2.]},
              'source': {'derived_utc': 'historical', 'derivation': {'parent_sha256': 'raw', 'replacement_count': 81},
                         'sha256': 'csv'}}
    original = deepcopy(source); current = deepcopy(source)
    current['source']['derived_utc'] = 'current'
    differences = study.compare_source_and_training_manifests(source, current)
    assert differences[0]['field'] == 'source.derived_utc' and source == original
    for field in ('scaler', 'parent', 'cleaning'):
        changed = deepcopy(current)
        if field == 'scaler': changed['scaler']['mean'][0] = 2.
        elif field == 'parent': changed['source']['derivation']['parent_sha256'] = 'wrong'
        else: changed['source']['derivation']['replacement_count'] = 80
        with pytest.raises(ValueError, match='beyond the single permitted'):
            study.compare_source_and_training_manifests(source, changed)
    changed = deepcopy(current); changed['dataset'] = source['dataset'] = 'etth1'
    with pytest.raises(ValueError, match='differs from the frozen'):
        study.compare_source_and_training_manifests(source, changed)


@pytest.mark.parametrize('value', [0., float('nan'), float('inf'), -1.])
def test_invalid_control_denominator_cannot_be_repaired_with_hidden_epsilon(value):
    rows = [{'candidate_index': i, 'validation_mse': .2, 'validation_mae': .3} for i in range(4)]
    rows[0]['validation_mse'] = value
    with pytest.raises(ValueError): study.select_candidates(rows)


def test_checkpoint_uses_minimax_and_earliest_tie_not_smallest_mse(setup_study, tmp_path):
    _, _, tasks, _, _ = setup_study; task = tasks['etth1']
    cfg = study.candidate_config(task, 3, {'mse': .25, 'mae': .5})
    folder = tmp_path/'job'; write_training(folder, cfg, task['data_manifest'])
    checked = study.validate_training(folder, cfg, task['data_manifest'])
    assert checked['summary']['best_step'] == 50
    with (folder/'train_log.csv').open(newline='') as stream: rows = list(csv.DictReader(stream))
    assert float(rows[0]['val_standardized_mse']) < checked['summary']['val_standardized_mse']
    payload = torch.load(folder/'checkpoint.pt', weights_only=True); payload['best_step'] = 100
    torch.save(payload, folder/'checkpoint.pt')
    for name in ('reload_check.json', 'training_summary.json'):
        value = study.read_json(folder/name); value['checkpoint_sha256'] = sha256(folder/'checkpoint.pt')
        value['best_step'] = 100; save_json(folder/name, value)
    with pytest.raises(ValueError, match='Earliest'): study.validate_training(folder, cfg, task['data_manifest'])


@pytest.mark.parametrize('change', ['missing_log_row', 'false_score', 'normalizer', 'reload_coverage'])
def test_strict_validator_rejects_incomplete_or_misnamed_minimax_evidence(setup_study, tmp_path, change):
    _, _, tasks, _, _ = setup_study; task = tasks['etth1']
    cfg = study.candidate_config(task, 0, {'mse': .25, 'mae': .5}); folder = tmp_path/'job'
    write_training(folder, cfg, task['data_manifest'])
    if change in {'missing_log_row', 'false_score'}:
        path = folder/'train_log.csv'
        with path.open(newline='') as stream: reader = csv.DictReader(stream); fields = reader.fieldnames; rows = list(reader)
        if change == 'missing_log_row': rows.pop()
        else: rows[49]['val_selection_score'] = rows[49]['val_standardized_mse']
        with path.open('w', newline='') as stream: writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    else:
        path = folder/('training_summary.json' if change == 'normalizer' else 'reload_check.json')
        value = study.read_json(path)
        if change == 'normalizer': value['selection_normalizers']['mse'] *= 2
        else: value['predictions_checked'] -= 1
        save_json(path, value)
    with pytest.raises(ValueError): study.validate_training(folder, cfg, task['data_manifest'])


def test_failed_partial_candidate_is_preserved_and_not_retrained(setup_study, tmp_path, monkeypatch):
    _, phase2, _, _, _ = setup_study; output = tmp_path/'study'
    def fail(cfg, folder):
        (Path(folder)/'partial.txt').write_text('preserved')
        raise RuntimeError('injected training failure')
    monkeypatch.setattr(study, 'train', fail)
    with pytest.raises(RuntimeError, match='injected'): study.run(phase2, output, ['etth1'])
    failure = next(output.rglob('failure.json')); before = failure.read_bytes()
    with pytest.raises(RuntimeError, match='preserved'): study.run(phase2, output, ['etth1'])
    assert failure.read_bytes() == before and not (output/'training_complete.json').exists()


def test_sealed_missing_candidate_or_normalizer_never_repaired(setup_study, tmp_path, monkeypatch):
    _, phase2, _, _, _ = setup_study; output = tmp_path/'study'
    study.run(phase2, output, ['etth1'])
    normalizer = output/'etth1/source_validation/normalizers.json'; normalizer.unlink()
    monkeypatch.setattr(study, 'train', lambda *a: pytest.fail('No repair training'))
    with pytest.raises(ValueError, match='do not silently recompute'): study.run(phase2, output, ['etth1'])
    assert not normalizer.exists()
    with pytest.raises(FileNotFoundError): study.verify_study(output)
    assert not normalizer.exists()


@pytest.mark.parametrize('changed', ['protocol', 'source', 'selection'])
def test_protocol_code_and_saved_selection_changes_fail_closed(setup_study, tmp_path, changed):
    project, phase2, _, _, _ = setup_study; output = tmp_path/'study'
    study.run(phase2, output, ['etth1'])
    if changed == 'protocol': (project/'docs/DATASET_REFINEMENT_PROTOCOL.md').write_text('changed')
    elif changed == 'source': (project/'src/rememtree/model.py').write_text('changed')
    else:
        path = output/'etth1/selection.json'; value = study.read_json(path)
        value['winner'] = value['candidates'][0]; save_json(path, value)
    with pytest.raises(ValueError): study.verify_study(output)


def test_real_two_step_minimax_training_passes_runner_validator(tmp_path):
    from rememtree.train import train as real_train
    data = tmp_path/'data'; data.mkdir(); t = np.arange(120)
    pd.DataFrame({'date': t.astype(str), 'a': np.sin(t/5), 'b': np.cos(t/7)}).to_csv(data/'tiny.csv', index=False)
    cfg = {'dataset': 'tiny', 'data_root': str(data), 'horizon': 4, 'seed': 19, 'steps': 2,
           'validate_every': 1, 'lookback': 4, 'clip': 3., 'basis': 'complete', 'encoder_init': 'unit_norm',
           'readout_mode': 'directional', 'base_mode': 'persistence_delta', 'training_loss': 'mixed_mse_mae',
           'feature_dim': 4, 'state_dim': 4, 'burn_in': 4, 'score_length': 4, 'batch_size': 2,
           'device': 'cpu', 'debug': True, 'threads': 1, 'selection_metric': study.METRIC,
           'selection_mse_normalizer': .5, 'selection_mae_normalizer': .4}
    folder = tmp_path/'trained'; real_train(cfg, folder)
    manifest = study.read_json(folder/'data_manifest.json')
    result = study.validate_training(folder, cfg, manifest)
    assert result['summary']['total_steps'] == 2
