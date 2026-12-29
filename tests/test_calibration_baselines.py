"""Small control-flow/audit fixtures; none are experimental benchmark results."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_calibration_baselines as runner
from rememtree import baselines
from rememtree.data import load_dataset
from rememtree.utils import save_json, sha256


@pytest.fixture
def source_fixture(tmp_path, monkeypatch):
    """An explicitly synthetic source manifest plus tiny upstream-class double."""
    root = tmp_path/'synthetic_upstream'; (root/'models').mkdir(parents=True)
    hashes = {}
    for name in baselines.SUPPORTED_BASELINES:
        path = root/'models'/f'{name}.py'; path.write_text('# synthetic source fixture only\n')
        hashes[f'models/{name}.py'] = sha256(path)
    save_json(root/baselines.SOURCE_MANIFEST, {'commit': baselines.TSLIB_COMMIT,
        'repository': baselines.TSLIB_REPOSITORY, 'archive_sha256': 'SYNTHETIC_TEST_ONLY',
        'source_file_sha256': hashes})
    class TestDouble(nn.Module):
        def __init__(self, cfg):
            super().__init__(); self.p = cfg.enc_in
            self.linear = nn.Linear(cfg.seq_len*cfg.enc_in, cfg.enc_in)
        def forward(self, x, *unused):
            return self.linear(x.reshape(len(x), -1)).reshape(len(x), 1, self.p)
    monkeypatch.setattr(baselines, '_official_model_class', lambda name, path: TestDouble)
    return root


def dataset_fixture(root, name, lookback=16, clip=6.):
    root.mkdir(parents=True, exist_ok=True)
    values = np.random.default_rng(42).normal(size=(100, 2)); values[70:80] += 3.
    if name == 'weather_clean': values[7, 0] = np.nan
    frame = pd.DataFrame(values, columns=['a', 'b']); frame.insert(0, 'date', np.arange(len(frame)))
    frame.to_csv(root/f'{name}.csv', index=False)
    return load_dataset(name, root, lookback, 4, clip)


@pytest.fixture
def trained(tmp_path, source_fixture):
    data = tmp_path/'data'; segments, _, manifest = dataset_fixture(data, 'etth1')
    cfg = {'dataset': 'etth1', 'data_root': str(data), 'lookback': 16, 'horizon': 4, 'clip': 6.,
        'steps': 3, 'validate_every': 1, 'split': 'ratio', 'max_channels': None,
        'device': 'cpu', 'debug': True, 'threads': 1, 'baseline': 'DLinear', 'seed': runner.SEEDS[0],
        'lr': .001, 'batch_size': 4, 'baseline_batch_size': 4, 'baseline_l2': 0., 'eval_batch_size': 8,
        'selection_metric': runner.METRIC, 'selection_mse_normalizer': 2., 'selection_mae_normalizer': .3,
        'tslib_root': str(source_fixture), **runner.ARCHITECTURE}
    folder = tmp_path/'trained'; baselines.train_baseline(cfg, folder)
    return folder, cfg, manifest


def read_log(folder):
    with (folder/'train_log.csv').open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle); return reader.fieldnames, list(reader)


def write_log(folder, fields, rows):
    with (folder/'train_log.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def test_pure_validator_checks_saved_training_without_constructing_or_predicting(trained, monkeypatch):
    folder, cfg, manifest = trained
    def forbidden(*args, **kwargs): pytest.fail('Pure validator must not train, construct models or predict')
    for name in ('predict_baseline', 'train_baseline', 'checkpoint_load_baseline', '_official_model_class'):
        monkeypatch.setattr(baselines, name, forbidden)
    evidence = runner.validate_training(folder, cfg, 'DLinear', expected_manifest=manifest)
    assert evidence['checkpoint_sha256'] == sha256(folder/'checkpoint.pt')
    assert set(evidence['files_sha256']) == set(runner.TRAIN_FILES)
    assert evidence['summary']['total_steps'] == 3


@pytest.mark.parametrize('corruption', ['missing_step', 'missing_validation', 'wrong_score', 'fake_mse', 'wrong_lr', 'nonfinite'])
def test_validator_rejects_incomplete_or_inconsistent_logs(trained, corruption):
    folder, cfg, manifest = trained; fields, rows = read_log(folder)
    if corruption == 'missing_step': rows.pop()
    elif corruption == 'missing_validation': rows[1]['val_standardized_mae'] = ''
    elif corruption == 'wrong_score': rows[1]['val_selection_score'] = '0'
    elif corruption == 'fake_mse': rows[1]['val_selection_mse'] = '0'
    elif corruption == 'wrong_lr': rows[1]['lr'] = '.003'
    else: rows[1]['train_loss'] = 'nan'
    write_log(folder, fields, rows)
    with pytest.raises(ValueError): runner.validate_training(folder, cfg, 'DLinear', expected_manifest=manifest)


def test_validator_earliest_tie_cannot_be_replaced_by_later_step(trained):
    folder, cfg, manifest = trained; fields, rows = read_log(folder)
    # Make all validation logs equal to the saved checkpoint, then coherently
    # relabel the saved step as 2. All metrics/hashes agree, but earliest min is 1.
    payload = torch.load(folder/'checkpoint.pt', weights_only=True)
    best = next(row for row in rows if int(row['step']) == payload['best_step'])
    for row in rows:
        for key in fields:
            if key.startswith('val_'): row[key] = best[key]
    write_log(folder, fields, rows)
    payload['best_step'] = 2; torch.save(payload, folder/'checkpoint.pt')
    for filename in ('training_summary.json', 'reload_check.json'):
        record = runner.read_json(folder/filename); record['best_step'] = 2
        record['checkpoint_sha256'] = sha256(folder/'checkpoint.pt'); save_json(folder/filename, record)
    with pytest.raises(ValueError, match='earliest'): runner.validate_training(folder, cfg, 'DLinear', expected_manifest=manifest)


def test_validator_rejects_modified_source_and_failed_status(trained):
    folder, cfg, manifest = trained
    save_json(folder/'job_status.json', {'status': 'running'})
    with pytest.raises(ValueError, match='Incomplete training status'): runner.validate_training(folder, cfg, 'DLinear')
    runner.validate_training(folder, cfg, 'DLinear', allow_running=True)
    save_json(folder/'failure.json', {'message': 'interrupted fixture'})
    with pytest.raises(ValueError, match='Failed training preserved'): runner.validate_training(folder, cfg, 'DLinear', allow_running=True)
    (folder/'failure.json').unlink(); save_json(folder/'job_status.json', {'status': 'complete'})
    (Path(cfg['tslib_root'])/'models/DLinear.py').write_text('# changed source fixture\n')
    with pytest.raises(ValueError, match='source changed'): runner.validate_training(folder, cfg, 'DLinear', expected_manifest=manifest)


def test_trial_selection_uses_joint_score_and_earliest_rate_not_smallest_mse():
    task = {'dataset': 'etth1', 'selection_normalizers': {'mse': 1., 'mae': 1.}}
    values = [(.1, 1.), (.4, .4), (.4, .4), (.05, 1.1)]
    rows = [{'dataset': 'etth1', 'model': 'DLinear', 'seed': runner.SEEDS[0], 'trial': index,
        'learning_rate': rate, 'validation_mse': mse, 'validation_mae': mae,
        'validation_selection_score': max(mse, mae)}
        for index, (rate, (mse, mae)) in enumerate(zip(runner.LEARNING_RATES, values))]
    choice = runner.selection_record(task, 'DLinear', rows, 'design-fixture')
    assert choice['winner']['trial'] == 1 and choice['winner']['learning_rate'] == .0003
    assert not choice['test_predictions_performed']
    with pytest.raises(ValueError): runner.selection_record(task, 'DLinear', rows[:-1], 'design-fixture')
    rows[0]['seed'] = runner.SEEDS[1]
    with pytest.raises(ValueError, match='identity'): runner.selection_record(task, 'DLinear', rows, 'design-fixture')


@pytest.fixture
def own_studies(tmp_path, source_fixture, monkeypatch):
    """Mock the separately tested own verifier, retaining real six-task data/hash checks."""
    studies = tmp_path/'own'; data = tmp_path/'data'; evidence = {}
    for dataset, lookback in zip(runner.DATASETS, (64, 32, 16, 128, 32, 64)):
        _, _, manifest = dataset_fixture(data, dataset, lookback)
        root = studies/dataset; rows = []; normalizers = {'mse': 2., 'mae': .3}
        for seed in runner.SEEDS:
            cfg = {'dataset': dataset, 'data_root': str(data), 'lookback': lookback, 'horizon': 4,
                'clip': 6., 'steps': 1000 if dataset == 'etth2' else 300, 'validate_every': 50,
                'selection_mse_normalizer': 2., 'selection_mae_normalizer': .3, 'seed': seed,
                'split': 'ratio', 'max_channels': None}
            child = root/dataset/'refined'/f'seed{seed}'/'calibrated'; child.mkdir(parents=True)
            (child/'checkpoint.pt').write_bytes(b'synthetic-own-child-fixture')
            save_json(child/'calibration.json', {'gains': [.8, 1.]})
            rows.append({'dataset': dataset, 'arm': 'refined', 'seed': seed, 'config': cfg,
                'data_manifest': manifest, 'checkpoint': str(child/'checkpoint.pt'),
                'checkpoint_sha256': sha256(child/'checkpoint.pt'), 'gains': [.8, 1.],
                'calibration_files_sha256': {'calibration.json': sha256(child/'calibration.json')}})
        save_json(root/'study_design.json', {'seeds': list(runner.SEEDS), 'dataset': dataset})
        save_json(root/'training_complete.json', {'status': 'complete', 'fixture': True})
        save_json(root/'primary_checkpoint_registry.json', rows)
        save_json(root/dataset/'selection.json', {'primary_arm': 'refined'})
        save_json(root/dataset/'source_validation/normalizers.json', {'selection_normalizers': normalizers})
        files = {str(path): sha256(path) for path in root.rglob('*') if path.is_file()}
        evidence[str(root.resolve())] = {'datasets': [dataset], 'design': {'seeds': list(runner.SEEDS)},
            'report': {'status': 'complete'}, 'selected_checkpoints': rows,
            'selections': [{'primary_arm': 'refined'}], 'files_sha256': files}
    calls = []
    def verify(root):
        calls.append(str(Path(root).resolve()))
        return deepcopy(evidence[str(Path(root).resolve())])
    monkeypatch.setattr(runner.own, 'verify_study', verify)
    return studies, evidence, calls


def test_plan_freezes_all180_jobs_primary_inputs_sources_gains_and_scales(own_studies, source_fixture):
    studies, _, calls = own_studies
    plan = runner.build_plan(studies, device='cpu', tslib_root=source_fixture)
    assert len(calls) == 6
    assert plan['datasets'] == list(runner.DATASETS) and plan['models'] == list(runner.MODELS)
    assert plan['expected_training_jobs'] == 180 and plan['expected_selected_checkpoints'] == 90
    assert plan['learning_rates'] == [.0001, .0003, .001, .003]
    assert [task['config']['lookback'] for task in plan['tasks']] == [64, 32, 16, 128, 32, 64]
    assert [task['config']['steps'] for task in plan['tasks']] == [300]*5+[1000]
    for task in plan['tasks']:
        assert task['config']['baseline_batch_size'] == 256
        assert task['config']['selection_mse_normalizer'] == 2.
        assert task['config']['selection_mae_normalizer'] == .3
        assert all(row['gains'] == [.8, 1.] for row in task['own_selected_checkpoints'])
    assert plan['tasks'][4]['missing_label_training']['missing_target_coordinates'] == 1
    runner.verify_plan(plan)
    wrong = deepcopy(plan); wrong['tasks'][0]['config']['lookback'] = 32
    with pytest.raises(ValueError, match='Matched primary'): runner.verify_plan(wrong)
    wrong = deepcopy(plan); wrong['learning_rates'].pop()
    with pytest.raises(ValueError, match='learning_rates'): runner.verify_plan(wrong)
    gain_path = studies/'etth1/etth1/refined'/f'seed{runner.SEEDS[0]}'/'calibrated/calibration.json'
    save_json(gain_path, {'gains': [.9, 1.]})
    with pytest.raises(ValueError, match='Frozen dependency'): runner.verify_plan(plan)


def test_missing_own_task_prevents_plan(own_studies, source_fixture):
    studies, evidence, _ = own_studies
    evidence[str((studies/'etth2').resolve())]['report']['status'] = 'incomplete'
    with pytest.raises(ValueError, match='Own completion'): runner.build_plan(studies, 'cpu', source_fixture)


def test_filtered_train_preserves180scope_partial_runs_and_cannot_write_global_report(
        tmp_path, own_studies, source_fixture, monkeypatch):
    studies, _, _ = own_studies; output = tmp_path/'baselines'
    plan = runner.run(studies, output, 'plan', 'cpu', tslib_root=source_fixture)
    original = sha256(output/'study_design.json'); seen = []
    def lightweight_train(cfg, folder):
        # Exercise real job lifecycle/selection with explicit synthetic evidence;
        # tiny actual training is separately exercised by validator fixtures.
        seen.append((cfg['dataset'], cfg['baseline'], cfg['seed'], cfg['lr']))
        (Path(folder)/'training_summary.json').write_text('{}')
    monkeypatch.setattr(baselines, 'train_baseline', lightweight_train)
    monkeypatch.setattr(runner, 'validate_training', lambda *args, **kwargs: {})
    def synthetic_row(task, model, seed, rate, folder, trial=None, allow_running=False):
        if not (Path(folder)/'training_summary.json').exists(): raise ValueError('Missing sealed fixture')
        value = {0.0001: .8, .0003: .4, .001: .4, .003: .6}[rate]
        return {'dataset': task['dataset'], 'model': model, 'seed': seed, 'trial': trial,
                'learning_rate': rate, 'validation_mse': value*2, 'validation_mae': value*.3,
                'validation_selection_score': value, 'checkpoint': str(Path(folder)/'checkpoint.pt')}
    monkeypatch.setattr(runner, 'training_row', synthetic_row)
    result = runner.run(studies, output, 'train', 'cpu', 'etth1', 'DLinear')
    assert result['status'] == 'requested_jobs_complete' and not result['global_completion_claimed']
    assert seen == [('etth1', 'DLinear', runner.SEEDS[0], rate) for rate in runner.LEARNING_RATES]+[
        ('etth1', 'DLinear', seed, .0003) for seed in runner.SEEDS[1:]]
    assert sha256(output/'study_design.json') == original
    assert not (output/'training_complete.json').exists() and not (output/'checkpoint_registry.json').exists()
    assert not list(output.rglob('worker.lock'))
    runner.run(studies, output, 'train', 'cpu', 'etth1', 'DLinear')
    assert len(seen) == 6  # Valid completed jobs are reused, never retrained.
    broken = runner.training_folder(output, 'etth1', 'PatchTST', runner.SEEDS[0], 0)
    broken.mkdir(parents=True); (broken/'partial.bin').write_bytes(b'retain me')
    with pytest.raises(RuntimeError, match='Incomplete job preserved'):
        runner.run(studies, output, 'train', 'cpu', 'etth1', 'PatchTST')
    assert (broken/'partial.bin').read_bytes() == b'retain me'
    assert (broken.parent/'worker.lock').exists()
    assert len(seen) == 6 and sha256(output/'study_design.json') == original
    with pytest.raises(ValueError, match='cannot narrow'):
        runner.run(studies, output, 'report', 'cpu', 'etth1', 'DLinear')


def test_exclusive_worker_lease_prevents_duplicate_workers_and_preserves_failure(tmp_path):
    group = tmp_path/'job'
    with runner.job_lease(group):
        with pytest.raises(FileExistsError):
            with runner.job_lease(group): pytest.fail('Must reject the second writer')
    assert not (group/'worker.lock').exists()
    with pytest.raises(RuntimeError):
        with runner.job_lease(group): raise RuntimeError('simulated interruption')
    assert (group/'worker.lock').exists()


def test_no_implicit_plan_or_overwrite_of_undeclared_output(tmp_path, own_studies, source_fixture):
    studies, _, _ = own_studies; output = tmp_path/'unplanned'
    with pytest.raises(ValueError, match='immutable plan'): runner.run(studies, output, 'train', 'cpu')
    output.mkdir(); (output/'unrelated.txt').write_text('keep')
    with pytest.raises(ValueError, match='Preserve nonempty'):
        runner.run(studies, output, 'plan', 'cpu', tslib_root=source_fixture)
    assert (output/'unrelated.txt').read_text() == 'keep'


def test_actual_masked_training_contract_is_checked_against_primary_manifest(trained, tmp_path):
    _, cfg, _ = trained; segments, _, manifest = dataset_fixture(tmp_path/'masked', 'weather_clean')
    cfg = {**cfg, 'dataset': 'weather_clean', 'data_root': str(tmp_path/'masked')}
    folder = tmp_path/'masked_training'; baselines.train_baseline(cfg, folder)
    expected = runner.mask_contract(segments['train'])
    evidence = runner.validate_training(folder, cfg, 'DLinear', expected_manifest=manifest, expected_missing_info=expected)
    assert evidence['summary']['missing_label_training']['missing_target_coordinates'] == 1
    wrong = {**expected, 'missing_target_coordinates': 0}
    with pytest.raises(ValueError, match='missing-label rule'):
        runner.validate_training(folder, cfg, 'DLinear', expected_manifest=manifest, expected_missing_info=wrong)


def test_complete180_training90_selection_assembly_and_pure_freeze_reject_tampering(
        tmp_path, own_studies, source_fixture, monkeypatch):
    """Mock training evidence only; tests orchestration, never model accuracy."""
    studies, _, _ = own_studies; output = tmp_path/'all_baselines'; calls = []
    plan = runner.run(studies, output, 'plan', 'cpu', tslib_root=source_fixture)
    def synthetic_train(cfg, folder):
        calls.append((cfg['dataset'], cfg['baseline'], cfg['seed'], cfg['lr']))
        save_json(Path(folder)/'training_summary.json', {'synthetic_fixture': True})
        (Path(folder)/'checkpoint.pt').write_bytes(b'SYNTHETIC_ORCHESTRATION_FIXTURE')
    monkeypatch.setattr(baselines, 'train_baseline', synthetic_train)
    monkeypatch.setattr(runner, 'validate_training', lambda *args, **kwargs: {})
    def synthetic_row(task, model, seed, rate, folder, trial=None, allow_running=False):
        folder = Path(folder)
        if not (folder/'training_summary.json').is_file(): raise ValueError('Missing training fixture')
        value = {0.0001: .8, .0003: .4, .001: .4, .003: .6}[rate]
        return {'dataset': task['dataset'], 'model': model, 'seed': seed, 'trial': trial,
            'learning_rate': rate, 'validation_mse': value*2, 'validation_mae': value*.3,
            'validation_selection_score': value, 'checkpoint': str(folder/'checkpoint.pt'),
            'checkpoint_sha256': sha256(folder/'checkpoint.pt'),
            'config': runner.training_config(task, model, seed, rate), 'data_manifest': task['data_manifest'],
            'files_sha256': {path.name: sha256(path) for path in folder.iterdir() if path.is_file()}}
    monkeypatch.setattr(runner, 'training_row', synthetic_row)
    runner.train_plan(plan, output)
    assert len(calls) == 180 and len(set(calls)) == 180
    assert not (output/'training_complete.json').exists()
    report = runner.run(studies, output, 'report', 'cpu')
    assert report['training_jobs'] == 180 and report['selected_checkpoints'] == 90
    def forbidden(*args, **kwargs): pytest.fail('Pure freeze cannot train, predict, calibrate or write')
    monkeypatch.setattr(baselines, 'train_baseline', forbidden)
    monkeypatch.setattr(baselines, 'predict_baseline', forbidden)
    monkeypatch.setattr(runner, 'save_json', forbidden)
    before = {str(path): sha256(path) for path in output.rglob('*') if path.is_file()}
    evidence = runner.verify_baseline_study(output)
    after = {str(path): sha256(path) for path in output.rglob('*') if path.is_file()}
    assert before == after
    assert evidence['training_jobs'] == 180 and len(evidence['all_training_jobs']) == 180
    assert len(evidence['selected_checkpoints']) == 90
    assert all(row['learning_rate'] == .0003 for row in evidence['selected_checkpoints'])
    assert len({(r['dataset'], r['model'], r['seed']) for r in evidence['selected_checkpoints']}) == 90
    selection = output/'training/etth1/DLinear/selection.json'
    old = runner.read_json(selection); wrong = deepcopy(old); wrong['winner'] = wrong['candidates'][0]
    save_json(selection, wrong)
    with pytest.raises(ValueError, match='Frozen learning-rate selection'): runner.verify_baseline_study(output)
    save_json(selection, old)
    extra = output/'training/etth1/DLinear/unregistered_partial'; extra.mkdir()
    with pytest.raises(ValueError, match='Exact training folder inventory'): runner.verify_baseline_study(output)
