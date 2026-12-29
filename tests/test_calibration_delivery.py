"""Portable archive audit tests: real label verification; no test model tuning."""
from contextlib import contextmanager
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import verify_calibration_delivery as audit
import run_calibration_evaluation as evaluation
from rememtree.data import load_dataset
from rememtree.utils import save_json, sha256
from rememtree.calibration import calibrate_checkpoint
from rememtree.train import train
from test_reference_objectives import fixture_config


@contextmanager
def changed(path, content):
    original = path.read_bytes()
    path.write_bytes(content)
    try: yield
    finally: path.write_bytes(original)


def training_files(folder, baseline=False):
    folder.mkdir(parents=True)
    names = audit.TRAIN_FILES | {'job_status.json', 'stdout.log'} | ({'upstream_source.json'} if baseline else set())
    for name in names:
        if name == 'job_status.json': save_json(folder/name, {'status': 'complete'})
        else: (folder/name).write_text('synthetic archive: '+str(folder)+'/'+name, encoding='utf-8')
    return {name: sha256(folder/name) for name in names}


@pytest.fixture(scope='module')
def archive(tmp_path_factory):
    """216 real saved-metric audits; model execution is deliberately synthetic."""
    tmp = tmp_path_factory.mktemp('delivery_archive'); server = tmp/'server'; project = server/'project'; project.mkdir(parents=True)
    data = project/'data'; data.mkdir(); results = project/'results/evaluation'; results.mkdir(parents=True)
    plots = project/'figures/calibration'; plots.mkdir(parents=True)
    (project/'src/rememtree').mkdir(parents=True); (project/'scripts').mkdir(); (project/'docs').mkdir()
    actual = Path(audit.__file__).resolve().parents[1]
    shutil.copyfile(actual/'src/rememtree/calibration.py', project/'src/rememtree/calibration.py')
    (project/'scripts/plot_calibration_study.py').write_text('synthetic frozen plotting script')
    (project/'docs/CALIBRATION_PROTOCOL.md').write_text('Synthetic fixed protocol; no claims of training.')
    own = []; baseline_jobs = []; selected = []; evidence = {}; tasks = {}
    for dataset in audit.DATASETS:
        t = np.arange(100)
        pd.DataFrame({'date': t.astype(str), 'a': np.sin(t/5), 'b': np.cos(t/7)}).to_csv(data/f'{dataset}.csv', index=False)
        segments, scaler, manifest = load_dataset(dataset, data, 4, 4, 3.)
        tasks[dataset] = (segments, scaler, manifest)
        evidence[str(data/f'{dataset}.csv')] = sha256(data/f'{dataset}.csv')
        rows = []
        for seed in audit.SEEDS:
            for arm in audit.ARMS:
                parent = project/'results/own'/dataset/arm/str(seed)/'training'
                files = training_files(parent); job = parent.parent/'calibrated'; folder = job/'artifacts'; folder.mkdir(parents=True)
                save_json(job/'job_status.json', {'status': 'complete'}); (job/'stdout.log').write_text('Complete synthetic calibration')
                for name in ('checkpoint.pt', 'calibration.json', 'validation_predictions.npz', 'reload_check.json'):
                    (folder/name).write_text(str(folder)+'/'+name)
                cfg = dict(dataset=dataset, data_root=str(data), lookback=4, horizon=4, clip=3., seed=seed, base_mode='level',
                    steps=1000 if dataset == 'etth2' else 300, validate_every=25, selection_metric='validation_minimax_mse_mae',
                    selection_mse_normalizer=.25, selection_mae_normalizer=.5)
                row = dict(dataset=dataset, horizon=4, arm=arm, seed=seed, config=cfg, data_manifest=manifest,
                    parent_checkpoint=str(parent/'checkpoint.pt'), parent_checkpoint_sha256=files['checkpoint.pt'],
                    parent_files_sha256={k: v for k, v in files.items() if k in audit.TRAIN_FILES},
                    parent_job_files_sha256={k: v for k, v in files.items() if k not in audit.TRAIN_FILES},
                    checkpoint=str(folder/'checkpoint.pt'), checkpoint_sha256=sha256(folder/'checkpoint.pt'),
                    calibration_path=str(folder/'calibration.json'), calibration_files_sha256={p.name: sha256(p) for p in folder.iterdir()},
                    calibration_job_files_sha256={n: sha256(job/n) for n in ('job_status.json', 'stdout.log')},
                    gains=[1., 1.], fitted_gains=seed == audit.SEEDS[0], gain_source=None, validation_mse=.2, validation_mae=.4)
                rows.append(row)
                evidence.update({str(parent/k): v for k, v in files.items()})
                evidence.update({str(folder/k): v for k, v in row['calibration_files_sha256'].items()})
                evidence.update({str(job/k): v for k, v in row['calibration_job_files_sha256'].items()})
        selection = dict(primary_arm='control', selection_seed=audit.SEEDS[0], candidates=rows[:2])
        own.append(dict(dataset=dataset, datasets=[dataset], all_children=rows, selections=[selection],
                        selected_checkpoints=[r for r in rows if r['arm'] == 'control']))
        for model in audit.BASELINES:
            for index in range(6):
                seed = audit.SEEDS[0] if index < 4 else audit.SEEDS[index-3]
                folder = project/'results/baselines'/dataset/model/str(index); files = training_files(folder, True)
                cfg = dict(rows[0]['config'], seed=seed, baseline=model)
                row = dict(dataset=dataset, model=model, seed=seed, trial=index if index < 4 else None, config=cfg, data_manifest=manifest,
                           checkpoint=str(folder/'checkpoint.pt'), checkpoint_sha256=files['checkpoint.pt'], files_sha256=files)
                baseline_jobs.append(row)
                if index in (0, 4, 5): selected.append(row)
                evidence.update({str(folder/k): v for k, v in files.items()})
    baseline = dict(training_jobs=180, all_training_jobs=baseline_jobs, selected_checkpoints=selected)
    records = evaluation.expected_evaluations(results, own, baseline)
    freeze = dict(datasets=list(audit.DATASETS), seeds=list(audit.SEEDS), horizon=4,
        training_job_count=216, own_training_job_count=36, baseline_training_job_count=180, derived_checkpoint_count=36,
        expected_test_evaluation_count=216, own_studies=own, baseline_study=baseline, expected_test_evaluations=records,
        primary_selection={d: 'control' for d in audit.DATASETS}, output_root=str(results),
        independent_confirmation=False, test_predictions_preceded_by_global_freeze=True,
        source_files_sha256={n: sha256(project/n) for n in ('src/rememtree/calibration.py', 'scripts/plot_calibration_study.py')},
        protocol_sha256=sha256(project/'docs/CALIBRATION_PROTOCOL.md'), evidence_files_sha256=evidence)
    save_json(results/'pretest_freeze.json', freeze)
    checked = []
    for record in records:
        expected = record['expected']; dataset = expected['dataset']; folder = Path(record['path']).parent; folder.mkdir(parents=True)
        segments, scaler, manifest = tasks[dataset]; segment = segments['test']; raw = segment.raw[4:]
        truth = (raw-scaler.mean)/scaler.std; pred = truth+.1; p = truth.shape[1]
        model_truth, model_pred = scaler.transform(raw), pred/math.sqrt(p)
        raw_pred = pred*scaler.std+scaler.mean; origin = np.arange(segment.global_start, segment.global_start+segment.n_origins)
        np.savez_compressed(folder/'predictions.npz', y_true=truth, y_pred=pred, model_y_true=model_truth, model_y_pred=model_pred,
            raw_y_true=raw, raw_y_pred=raw_pred, origin=origin, target_index=origin+4, target_date=segment.dates[4:].astype(str))
        row = next(r for item in own for r in item['all_children'] if r['dataset'] == dataset and r['seed'] == expected['seed'])
        cfg = dict(row['config']); metric = dict(expected, config=cfg, data_sha256=manifest['sha256'], column_order=manifest['columns'],
            checkpoint_path=record['checkpoint'], n_origins=len(truth), resource_cost=None, total_objective=None,
            mse=float(np.mean((pred-truth)**2)), mae=float(np.mean(np.abs(pred-truth))),
            model_mse=float(np.mean((model_pred-model_truth)**2)), model_sse_sum=float(np.sum((model_pred-model_truth)**2)),
            raw_mse=float(np.mean((raw_pred-raw)**2)), raw_mae=float(np.mean(np.abs(raw_pred-raw))))
        save_json(folder/'metrics.json', metric); save_json(folder/'config.json', cfg); save_json(folder/'data_manifest.json', manifest)
        save_json(folder/'environment.json', {'synthetic': True}); save_json(folder/'job_status.json', {'status': 'complete'})
        reload = dict(passed=True, max_abs_diff=0., rtol=0., atol=0., predictions_checked=len(truth), checkpoint_sha256=expected['checkpoint_sha256'])
        baseline_run = record['kind'] == 'baseline'; reload['split' if baseline_run else 'verified_on'] = 'test'
        save_json(folder/('evaluation_reload_check.json' if baseline_run else 'reload_check.json'), reload)
        checked.append(audit.verify_evaluation(folder/'metrics.json', expected, record['checkpoint']))
    save_json(results/'artifact_verification.json', dict(passed=True, count=216, checked=checked))
    (results/'summary').mkdir(); (results/'summary/result.csv').write_text('synthetic only\n')
    complete = dict(status='complete', evaluations=216, training_jobs_verified=216, derived_checkpoints_verified=36,
        test_selection_or_retraining=False, independent_confirmation=False,
        pretest_freeze_sha256=sha256(results/'pretest_freeze.json'), artifact_verification_sha256=sha256(results/'artifact_verification.json'),
        primary_selection=freeze['primary_selection'], summary_files_sha256={'summary/result.csv': sha256(results/'summary/result.csv')})
    save_json(results/'calibration_evaluation_complete.json', complete)
    for extension, count in [('png', 6), ('pdf', 6), ('csv', 9)]:
        for index in range(count): (plots/f'fixture{index}.{extension}').write_text('synthetic plot/table')
    (plots/'interpretation.txt').write_text('Synthetic fixtures do not attest training.')
    save_json(plots/'figure_manifest.json', dict(status='complete', figure_count=6, test_evaluations=216,
        primary_evaluations_reused=18, inference_performed=False, test_selection_performed=False,
        pretest_freeze_sha256=sha256(results/'pretest_freeze.json'), plot_script_sha256=sha256(project/'scripts/plot_calibration_study.py'),
        input_files_sha256={str(results/'calibration_evaluation_complete.json'): sha256(results/'calibration_evaluation_complete.json')},
        output_files_sha256={p.name: sha256(p) for p in plots.iterdir()}))
    client = tmp/'client'; shutil.copytree(project, client)
    server.rename(tmp/'retired_server')  # Recorded absolute references are now genuinely unavailable.
    return SimpleNamespace(project=client, results=client/'results/evaluation', plots=client/'figures/calibration/figure_manifest.json',
        mapping={str(project): str(client)}, original_project=project)


def verify_archive(f, monkeypatch):
    # Parent/child algebra is separately exercised below using actual tensors.
    monkeypatch.setattr(audit, 'verify_child', lambda *a: {'fixture_only': True})
    return audit.verify_delivery(f.results, f.project, plots_manifest=f.plots, path_map=f.mapping)


def test_complete_portable_inventory_all_216_labels_and_read_only_behavior(archive, monkeypatch):
    before = {p: sha256(p) for p in archive.project.rglob('*') if p.is_file()}
    result = verify_archive(archive, monkeypatch)
    assert result['evaluations_verified'] == result['training_artifact_sets_hash_verified'] == 216
    assert result['derived_checkpoints_verified'] == 36 and result['figure_types_verified'] == 6
    assert result['heldout_predictions_checked'] == 216*16
    assert not result['inference_performed'] and not result['training_performed'] and not result['training_execution_attested']
    assert result['path_mapping_enabled'] and not result['artifacts_rewritten']
    assert before == {p: sha256(p) for p in archive.project.rglob('*') if p.is_file()}


def test_missing_explicit_mapping_never_guesses_archive_roots(archive, monkeypatch):
    monkeypatch.setattr(audit, 'verify_child', lambda *a: pytest.fail('Must reject paths before child audit'))
    with pytest.raises(ValueError, match='mapping'):
        audit.verify_delivery(archive.results, archive.project, plots_manifest=archive.plots, path_map={})


@pytest.mark.parametrize('kind', ['training', 'source', 'summary', 'plot', 'test_metrics', 'test_predictions', 'test_reload'])
def test_changed_delivered_bytes_are_rejected(archive, monkeypatch, kind):
    path = {'training': archive.project/'results/baselines/etth1/DLinear/0/train_log.csv',
            'source': archive.project/'data/etth1.csv', 'summary': archive.results/'summary/result.csv',
            'plot': archive.plots.parent/'fixture0.png',
            'test_metrics': archive.results/f'benchmark/etth1_D4_s{audit.SEEDS[0]}/control/full/metrics.json',
            'test_predictions': archive.results/f'benchmark/etth1_D4_s{audit.SEEDS[0]}/control/full/predictions.npz',
            'test_reload': archive.results/f'benchmark/etth1_D4_s{audit.SEEDS[0]}/control/full/reload_check.json'}[kind]
    if path.suffix == '.json':
        data = audit.read_json(path)
        if kind == 'test_metrics': data['mse'] += .5
        else: data['predictions_checked'] -= 1
        altered = json.dumps(data).encode()
    else: altered = path.read_bytes()+b'\nmodified'
    with changed(path, altered), pytest.raises((ValueError, RuntimeError)):
        verify_archive(archive, monkeypatch)


@pytest.mark.parametrize('kind', ['missing_parent', 'changed_primary', 'wrong_variant', 'changed_baseline_window'])
def test_archived_scope_selection_and_matching_are_checked(archive, kind):
    freeze = audit.read_json(archive.results/'pretest_freeze.json')
    if kind == 'missing_parent': freeze['own_studies'][0]['all_children'].pop()
    elif kind == 'changed_primary': freeze['primary_selection']['etth1'] = 'refined'
    elif kind == 'wrong_variant': freeze['expected_test_evaluations'][0]['variant'] = 'adaptive'
    else: freeze['baseline_study']['selected_checkpoints'][0]['config']['lookback'] += 1
    with pytest.raises(ValueError): audit.frozen_inventory(freeze)


@pytest.fixture(scope='module')
def derived_archive(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('real_derived'); server = tmp/'server'; server.mkdir()
    cfg = fixture_config(server); cfg.update(seed=audit.SEEDS[0], horizon=4)
    sidecar = server/'fixture.source.json'; save_json(sidecar, {'derived_utc': 'archived original', 'dataset': 'fixture'})
    rows = []
    first_record = None
    for seed in audit.SEEDS[:2]:
        current = dict(cfg, seed=seed); parent = train(current, server/f'seed{seed}/training')
        folder = server/f'seed{seed}/calibrated/artifacts'
        child = calibrate_checkpoint(parent, folder, fixed_gains=None if first_record is None else first_record['gains'],
                                    gain_source=None if first_record is None else rows[0]['calibration_path'])
        record = audit.read_json(folder/'calibration.json'); payload = torch.load(parent, weights_only=True)
        row = dict(dataset='fixture', arm='control', seed=seed, config=payload['training_config'], data_manifest=payload['data_manifest'],
            parent_checkpoint=str(parent), parent_checkpoint_sha256=sha256(parent), checkpoint=str(child), checkpoint_sha256=sha256(child),
            calibration_path=str(folder/'calibration.json'), calibration_files_sha256={p.name: sha256(p) for p in folder.iterdir()},
            gains=record['gains'], fitted_gains=record['fitted'], gain_source=record['gain_source'],
            validation_mse=record['validation_mse'], validation_mae=record['validation_mae'])
        rows.append(row)
        if first_record is None: first_record = record
    client = tmp/'client'; shutil.copytree(server, client)
    old_sidecar = client/'archived_sidecar.json'; shutil.copyfile(client/'fixture.source.json', old_sidecar)
    save_json(client/'fixture.source.json', {'derived_utc': 'local regenerated', 'dataset': 'fixture'})
    server.rename(tmp/'retired_server')
    mapping = {str(server): str(client), str(server/'fixture.source.json'): str(old_sidecar)}
    return SimpleNamespace(client=client, rows=rows, mapping=mapping, original=server,
        source_sha256=sha256(Path(audit.__file__).parents[1]/'src/rememtree/calibration.py'))


def test_real_parent_tensors_calibration_algebra_and_fixed_gain_source_after_move(derived_archive, monkeypatch):
    import rememtree.calibration as calibration
    monkeypatch.setattr(calibration, 'dense_predict', lambda *a: pytest.fail('Archive audit must not forward'))
    monkeypatch.setattr(calibration, 'minimize', lambda *a, **k: pytest.fail('Archive audit must not optimize'))
    f = derived_archive; index = {(r['dataset'], r['arm'], r['seed']): r for r in f.rows}
    before = {p: sha256(p) for p in f.client.rglob('*') if p.is_file()}
    inputs = {}
    checked = [audit.verify_child(r, audit.load_path_map(f.mapping), inputs, index, f.source_sha256) for r in f.rows]
    assert all(c['parent_tensors_unchanged'] and c['gains_verified'] and not c['inference_repeated'] for c in checked)
    assert str(f.client/'archived_sidecar.json') in inputs
    assert before == {p: sha256(p) for p in f.client.rglob('*') if p.is_file()}


def test_sidecar_override_is_required_without_changing_recorded_payload(derived_archive):
    f = derived_archive; row = f.rows[0]; mapping = audit.load_path_map({str(f.original): str(f.client)})
    with pytest.raises(ValueError, match='sidecar'):
        audit.verify_child(row, mapping, {}, {(r['dataset'], r['arm'], r['seed']): r for r in f.rows}, f.source_sha256)


def test_altered_parent_tensor_is_detected_even_if_attacker_updates_local_hashes(derived_archive):
    f = derived_archive; row = deepcopy(f.rows[0]); path = audit.load_path_map(f.mapping).resolve(row['checkpoint']).path
    original = path.read_bytes(); payload = torch.load(path, weights_only=True)
    payload['state_dict']['base_weight'][0, 0] += .1
    try:
        torch.save(payload, path); row['checkpoint_sha256'] = sha256(path); row['calibration_files_sha256']['checkpoint.pt'] = sha256(path)
        record_path = path.parent/'calibration.json'; record = audit.read_json(record_path); record['checkpoint_sha256'] = sha256(path)
        with changed(record_path, json.dumps(record).encode()):
            row['calibration_files_sha256']['calibration.json'] = sha256(record_path)
            with pytest.raises(ValueError, match='parent tensor'):
                audit.verify_child(row, audit.load_path_map(f.mapping), {}, {(row['dataset'], row['arm'], row['seed']): row}, f.source_sha256)
    finally: path.write_bytes(original)


def test_path_maps_and_relative_output_checks_are_component_safe(tmp_path):
    assert audit.recorded_parent(r'C:\server\result\x.pt') == r'C:\server\result'
    assert audit.recorded_join('/server/data', 'a.csv') == '/server/data/a.csv'
    with pytest.raises(ValueError, match='Unsafe'): audit.local_relative(tmp_path, '../outside')
    with pytest.raises(ValueError, match='Unsafe'): audit.local_relative(tmp_path, r'C:\outside')
