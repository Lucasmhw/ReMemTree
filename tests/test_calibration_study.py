"""Validation-only study lifecycle tests, with cheap synthetic trained artifacts.

The network and gain solver have separate numerical tests. These tests exercise
the actual score audit, complete-budget checks, selection, freeze and resume
rules while making every prediction outside validation a hard failure.
"""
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
import run_calibration_study as study
from rememtree.data import load_dataset, Scaler
from rememtree.utils import save_json, sha256


def write_training(folder, cfg, manifest):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    # Step one wins MSE alone; step two wins the declared minimax criterion.
    mse, mae = .20, .40
    norm = {'mse': cfg['selection_mse_normalizer'], 'mae': cfg['selection_mae_normalizer']}
    best_step = cfg['validate_every']
    columns = ['step', 'epoch', 'train_loss', 'train_mse', 'grad_norm', 'lr', 'seconds',
               'val_mse', 'val_selection_mse', 'val_standardized_mse', 'val_standardized_mae', 'val_selection_score']
    with (folder/'train_log.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
        for step in range(1, cfg['steps']+1):
            row = dict(step=step, epoch=1., train_loss=.2, train_mse=.1, grad_norm=.1, lr=cfg['lr'], seconds=step*.001)
            if step == 1 or step % cfg['validate_every'] == 0 or step == cfg['steps']:
                a, b = (mse/2, mae*3) if step < best_step else (mse, mae)
                row.update(val_mse=a/manifest['p'], val_selection_mse=a, val_standardized_mse=a,
                           val_standardized_mae=b, val_selection_score=max(a/norm['mse'], b/norm['mae']))
            writer.writerow(row)
    score = max(mse/norm['mse'], mae/norm['mae'])
    selected = dict(best_step=best_step, val_mse=mse/manifest['p'], val_selection_mse=mse,
                    best_val_selection_mse=mse, val_standardized_mse=mse, val_standardized_mae=mae,
                    val_selection_score=score, best_val_selection_score=score, selection_metric=study.METRIC,
                    selection_normalizers=norm, training_loss=cfg['training_loss'])
    if cfg['base_mode'] == 'persistence_prior': selected['reference_prior_strength'] = cfg['reference_prior_strength']
    payload = dict(training_config=cfg, data_manifest=manifest,
                   model_config={k: cfg[k] for k in ('basis', 'encoder_init', 'readout_mode', 'base_mode')}, **selected)
    torch.save(payload, folder/'checkpoint.pt')
    save_json(folder/'config.json', cfg); save_json(folder/'data_manifest.json', manifest)
    save_json(folder/'training_summary.json', dict(selected, total_steps=cfg['steps'],
              best_val_mse_model_scale=mse/manifest['p'], checkpoint_sha256=sha256(folder/'checkpoint.pt')))
    save_json(folder/'reload_check.json', dict(passed=True, max_abs_diff=0., rtol=0., atol=0.,
        checkpoint_sha256=sha256(folder/'checkpoint.pt'), verified_on='validation only', best_step=best_step,
        predictions_checked=manifest['boundaries'][2]-manifest['boundaries'][1]-4))
    save_json(folder/'environment.json', {'synthetic_fixture': True})


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    project = tmp_path/'calibration'; phase3 = tmp_path/'archived/results'; data = tmp_path/'data'
    data.mkdir(); phase3.mkdir(parents=True); project.mkdir()
    for relative in (*study.CODE_FILES, study.PROTOCOL):
        target = project/relative; target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('immutable fixture source: '+relative, encoding='utf-8')
    selection = project/'configs/calibration_reference_selection.json'; selection.parent.mkdir()
    save_json(selection, {'fixture': True})
    tasks = {}; calls = []; forwards = []; gain_calls = []
    for index, dataset in enumerate(study.DATASETS):
        t = np.arange(120)
        pd.DataFrame({'date': t.astype(str), 'a': np.sin(t/5), 'b': np.cos(t/7)}).to_csv(data/f'{dataset}.csv', index=False)
        _, _, manifest = load_dataset(dataset, data, 4, 4, 3.)
        _, _, refined_manifest = load_dataset(dataset, data, 8, 4, 3.)
        cfg = dict(dataset=dataset, data_root=str(data), horizon=4, lookback=4, clip=3., basis='complete',
            encoder_init='unit_norm', readout_mode='directional', feature_dim=4, state_dim=4, r_b=3., r_c=2.,
            ridge=.1, burn_in=4, score_length=4, batch_size=2, lr=.007, base_mode='level', training_loss='mse',
            steps=1000 if dataset == 'etth2' else 300, validate_every=50, device='cpu', debug=True, threads=1,
            suite_role='development', selection_metric=study.METRIC)
        refined = dict(cfg, lookback=8, ridge=10., base_mode='persistence_prior', reference_prior_strength=.5)
        source = phase3/dataset; source.mkdir()
        torch.save({'training_config': cfg, 'data_manifest': manifest}, source/'checkpoint.pt')
        tasks[dataset] = dict(dataset=dataset, source_checkpoint=str(source/'checkpoint.pt'),
            source_checkpoint_sha256=sha256(source/'checkpoint.pt'), source_training_config=cfg,
            source_data_manifest=manifest, manifest_provenance_differences={},
            data_manifests={'control': manifest, 'refined': refined_manifest}, arm_configs={'control': cfg, 'refined': refined},
            selected_reference={'lookback': 8, 'ridge': 10., 'prior_strength': .5},
            source_files_sha256={str(source/'checkpoint.pt'): sha256(source/'checkpoint.pt'), str(data/f'{dataset}.csv'): sha256(data/f'{dataset}.csv')},
            source_validation_metrics={'mse': .25, 'mae': .5})
    monkeypatch.setattr(study, 'assert_import', lambda: project)
    monkeypatch.setattr(study, 'source_task', lambda name, *a: deepcopy(tasks[name]))
    monkeypatch.setattr(study, 'reference_plan', lambda *a: ({d: {} for d in study.DATASETS}, {str(selection): sha256(selection)}))
    def load(path):
        payload = torch.load(path, weights_only=True)
        return SimpleNamespace(manifest=payload['data_manifest']), payload
    def predict(model, segment):
        assert segment.name == 'val', 'Test prediction is forbidden in this study'
        forwards.append(segment.name)
        scaler = Scaler.from_dict(model.manifest['scaler'])
        return ((segment.raw[4:]-scaler.mean)/scaler.std+.5)/np.sqrt(model.manifest['p'])
    def train(cfg, folder):
        calls.append(deepcopy(cfg))
        arm = Path(folder).parent.parent.name
        write_training(folder, cfg, tasks[cfg['dataset']]['data_manifests'][arm])
    def calibrate(parent, output, fixed_gains=None, gain_source=None):
        output = Path(output)
        assert not output.exists() or not any(output.iterdir()), 'Calibrator requires empty artifact directory'
        output.mkdir(parents=True, exist_ok=True)
        payload = torch.load(parent, weights_only=True); cfg = payload['training_config']
        arm = Path(parent).parent.parent.parent.name; dataset = cfg['dataset']; seed = cfg['seed']
        gain_calls.append(dict(dataset=dataset, arm=arm, seed=seed, fixed_gains=fixed_gains, gain_source=gain_source))
        gains = ([.25, .75] if arm == 'control' else [.5, .8]) if fixed_gains is None else fixed_gains
        first = seed == study.SEEDS[0]
        # First dataset chooses refined; later-seed deterioration must not cause fallback.
        pair = (.2, .4) if arm == 'control' else ((.19, .39) if dataset == study.DATASETS[0] else (.19, .41))
        if not first and arm == 'refined': pair = (.8, .9)
        torch.save(dict(payload, fixture_gains=gains), output/'checkpoint.pt')
        np.savez(output/'validation_predictions.npz', fixture_only=np.array(pair))
        save_json(output/'reload_check.json', {'passed': True, 'fixture_only': True})
        source = None
        if gain_source is not None:
            source_json = study.read_json(gain_source)
            source = dict(path=str(gain_source), sha256=sha256(gain_source),
                parent_checkpoint_sha256=source_json['parent_checkpoint_sha256'], checkpoint_sha256=source_json['checkpoint_sha256'])
        record = dict(format_version=1, fitted=first, gains=gains, validation_mse=pair[0], validation_mae=pair[1],
            parent_checkpoint_path=str(parent), parent_checkpoint_sha256=sha256(parent), checkpoint_sha256=sha256(output/'checkpoint.pt'),
            predictions_sha256=sha256(output/'validation_predictions.npz'), reload_sha256=sha256(output/'reload_check.json'), gain_source=source)
        save_json(output/'calibration.json', record)
        return output/'checkpoint.pt'
    def verify_child(folder):
        record = study.read_json(Path(folder)/'calibration.json')
        for file, key in [('checkpoint.pt', 'checkpoint_sha256'), ('validation_predictions.npz', 'predictions_sha256'), ('reload_check.json', 'reload_sha256')]:
            study.same(sha256(Path(folder)/file), record[key], 'Synthetic child binding')
        study.same(sha256(record['parent_checkpoint_path']), record['parent_checkpoint_sha256'], 'Synthetic parent binding')
        return record
    monkeypatch.setattr(study, 'checkpoint_load', load); monkeypatch.setattr(study, 'dense_predict', predict)
    monkeypatch.setattr(study, 'train', train); monkeypatch.setattr(study, 'fit_child', calibrate); monkeypatch.setattr(study, 'verify_child', verify_child)
    read = study.read_json
    def guarded(path):
        assert Path(path).name != 'metrics.json', 'Previously observed test scores are forbidden'
        return read(path)
    monkeypatch.setattr(study, 'read_json', guarded)
    return SimpleNamespace(project=project, phase3=phase3, data=data, tasks=tasks, calls=calls, forwards=forwards, gain_calls=gain_calls)


def run(f, output, datasets=study.DATASETS, stage='train'):
    return study.run(f.phase3, f.data, output, datasets, stage)


def test_all_six_full_budgets_both_arms_fixed_gains_and_no_per_seed_reselection(fixture, tmp_path):
    f = fixture; output = tmp_path/'study'; result = run(f, output)
    assert result['parent_trainings'] == result['calibrated_children'] == len(f.calls) == len(f.gain_calls) == 36
    assert result['selected_checkpoints'] == 18 and f.forwards == ['val']*12
    assert result['selections'][0]['primary_arm'] == 'refined'
    assert all(s['primary_arm'] == 'control' for s in result['selections'][1:])
    assert {r['arm'] for r in result['all_children']} == set(study.ARMS)
    assert len([r for r in result['all_children'] if r['fitted_gains']]) == 12
    for cfg in f.calls:
        assert cfg['steps'] == (1000 if cfg['dataset'] == 'etth2' else 300)
        assert (cfg['lr'], cfg['selection_mse_normalizer'], cfg['selection_mae_normalizer']) == pytest.approx((.007, .25, .5))
        assert cfg['device'] == 'cpu' and cfg['debug'] and cfg['threads'] == 1
        assert cfg['seed'] in study.SEEDS and cfg['selection_metric'] == study.METRIC
    for item in f.gain_calls:
        assert (item['fixed_gains'] is None) == (item['seed'] == study.SEEDS[0])
        if item['fixed_gains'] is not None:
            assert item['fixed_gains'] == ([.25, .75] if item['arm'] == 'control' else [.5, .8])
            assert Path(item['gain_source']) == study.child_folder(output, item['dataset'], item['arm'], study.SEEDS[0])/'calibration.json'
    first_primary = [r for r in result['primary_checkpoints'] if r['dataset'] == study.DATASETS[0]]
    assert len(first_primary) == 3 and all(r['arm'] == 'refined' for r in first_primary)
    assert first_primary[-1]['validation_mse'] > .2  # Harmful repetition remains recorded and primary.
    assert not result['test_predictions_performed'] and not result['test_metrics_read']
    assert not list(output.rglob('metrics.json'))


def test_plan_verification_and_completed_resume_never_predict_train_or_repair(fixture, tmp_path, monkeypatch):
    f = fixture; output = tmp_path/'study'; design = run(f, output, ['etth1'], 'plan')
    assert design['expected_parent_trainings'] == 6 and not f.calls and not f.forwards and not f.gain_calls
    result = run(f, output, ['etth1'])
    before = {str(p): sha256(p) for p in output.rglob('*') if p.is_file()}
    for name in ('train', 'dense_predict', 'fit_child'):
        monkeypatch.setattr(study, name, lambda *a, **k: pytest.fail('Pure verify/resume must not execute model work'))
    verified = study.verify_study(output)
    assert verified['dataset'] == 'etth1' and len(verified['all_children']) == 6 and len(verified['selected_checkpoints']) == 3
    assert all(sha256(p) == h for p, h in verified['files_sha256'].items())
    assert run(f, output, ['etth1']) == result
    assert before == {str(p): sha256(p) for p in output.rglob('*') if p.is_file()}


def test_resume_after_first_seed_selection_keeps_gains_and_runs_all_new_seeds(fixture, tmp_path, monkeypatch):
    f = fixture; output = tmp_path/'study'; original = study.immutable_json
    def pause_after_selection(path, value):
        original(path, value)
        if Path(path).name == 'selection.json': raise KeyboardInterrupt('Simulated stop at completed-job boundary')
    monkeypatch.setattr(study, 'immutable_json', pause_after_selection)
    with pytest.raises(KeyboardInterrupt): run(f, output, ['etth1'])
    assert len(f.calls) == len(f.gain_calls) == 2 and len(f.forwards) == 2
    assert not list(output.rglob('failure.json'))
    selection_hash = sha256(output/'etth1/selection.json')
    monkeypatch.setattr(study, 'immutable_json', original)
    result = run(f, output, ['etth1'])
    assert result['parent_trainings'] == 6 and len(f.calls) == len(f.gain_calls) == 6 and len(f.forwards) == 2
    assert sha256(output/'etth1/selection.json') == selection_hash


@pytest.mark.parametrize('refined,expected', [((.2, .4), 'control'), ((.19, .41), 'control'), ((.21, .39), 'control'),
                                            ((.19, .4), 'refined'), ((.2, .39), 'refined'), ((.19, .39), 'refined')])
def test_primary_guard_is_exact_two_metric_first_seed_only(refined, expected):
    rows = [dict(arm=a, seed=study.SEEDS[0], validation_mse=m, validation_mae=n)
            for a, (m, n) in zip(study.ARMS, ((.2, .4), refined))]
    assert study.select_primary(rows)['primary_arm'] == expected
    rows[1]['seed'] = study.SEEDS[1]
    with pytest.raises(ValueError, match='first-seed'): study.select_primary(rows)


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -.1, True])
def test_primary_rejects_invalid_numbers(bad):
    rows = [dict(arm=a, seed=study.SEEDS[0], validation_mse=.2, validation_mae=.4) for a in study.ARMS]
    rows[1]['validation_mse'] = bad
    with pytest.raises(ValueError, match='finite'): study.select_primary(rows)


def test_failed_job_preserves_logs_and_rejects_retry_in_same_root(fixture, tmp_path, monkeypatch):
    f = fixture; output = tmp_path/'study'
    def fail(cfg, folder):
        (Path(folder)/'partial.bin').write_bytes(b'preserve me')
        raise RuntimeError('Synthetic training failure')
    monkeypatch.setattr(study, 'train', fail)
    with pytest.raises(RuntimeError, match='Synthetic'): run(f, output, ['etth1'])
    folder = study.parent_folder(output, 'etth1', 'control', study.SEEDS[0])
    before = {p.name: sha256(p) for p in folder.iterdir() if p.is_file()}
    with pytest.raises(RuntimeError, match='Failed/incomplete'): run(f, output, ['etth1'])
    assert before == {p.name: sha256(p) for p in folder.iterdir() if p.is_file()}


@pytest.mark.parametrize('kind', ['source', 'source_code', 'protocol', 'config', 'log', 'child', 'source_gain', 'job_status'])
def test_verified_evidence_rejects_changed_inputs_or_artifacts(fixture, tmp_path, kind):
    f = fixture; output = tmp_path/'study'; run(f, output, ['etth1'])
    parent = study.parent_folder(output, 'etth1', 'refined', study.SEEDS[1])
    child = study.child_folder(output, 'etth1', 'refined', study.SEEDS[1])
    paths = dict(source=Path(f.tasks['etth1']['source_checkpoint']), source_code=f.project/study.CODE_FILES[0],
                 protocol=f.project/study.PROTOCOL, config=parent/'config.json', log=parent/'train_log.csv',
                 child=child/'checkpoint.pt', source_gain=study.child_folder(output, 'etth1', 'refined', study.SEEDS[0])/'calibration.json',
                 job_status=parent/'job_status.json')
    path = paths[kind]
    if path.suffix == '.json':
        obj = study.read_json(path)
        if kind == 'source_gain': obj['gains'][0] += .01
        elif kind == 'job_status': obj['status'] = 'running'
        else: obj['lr'] *= 2
        save_json(path, obj)
    else:
        with path.open('ab') as stream: stream.write(b'\nchanged')
    with pytest.raises((ValueError, RuntimeError, AssertionError)): study.verify_study(output)


def test_missing_sealed_child_is_not_silently_recalibrated(fixture, tmp_path):
    f = fixture; output = tmp_path/'study'; run(f, output, ['etth1'])
    checkpoint = study.child_folder(output, 'etth1', 'refined', study.SEEDS[0])/'checkpoint.pt'
    checkpoint.unlink(); calls = len(f.gain_calls)
    with pytest.raises((ValueError, FileNotFoundError)): run(f, output, ['etth1'])
    assert len(f.gain_calls) == calls and not checkpoint.exists()


def test_unplanned_failed_directory_cannot_disappear_from_complete_inventory(fixture, tmp_path):
    f = fixture; output = tmp_path/'study'; run(f, output, ['etth1'])
    folder = output/'undeclared_job'; folder.mkdir()
    save_json(folder/'failure.json', {'type': 'SyntheticError'})
    with pytest.raises(ValueError, match='Failed job artifacts'): study.verify_study(output)
    assert (folder/'failure.json').is_file()


def test_explicit_source_root_mapping_rejects_traversal(tmp_path):
    assert study.source_path('/root/project/results/x.pt', '/root/project', tmp_path) == (tmp_path/'results/x.pt').resolve()
    assert study.source_path(r'C:\old\project\results\x.pt', r'C:\old\project', tmp_path) == (tmp_path/'results/x.pt').resolve()
    with pytest.raises(ValueError, match='escapes'): study.source_path('/root/other/x.pt', '/root/project', tmp_path)
    with pytest.raises(ValueError, match='traversal'): study.source_path('/root/project/../x.pt', '/root/project', tmp_path)
