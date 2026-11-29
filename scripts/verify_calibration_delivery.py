"""Read-only portable audit of a completed phase-four delivery.

This verifies integrity relative to the archived freeze, source labels, saved
predictions, parent/child tensors and calibration algebra. It does NOT rerun
training, inference or an optimizer, and is not an execution attestation.
Recorded paths and checkpoint metadata are never rewritten. Use explicit
component-aware path mappings, including exact sidecar-file overrides.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_artifacts import verify_evaluation
from rememtree.artifact_paths import load_path_map
from rememtree.calibration import ALGORITHM_ID, GLOBAL_GRID, SOLVER_OPTIONS, Q_TOLERANCE, _identity, _unchanged_parent, _prediction
from rememtree.data import load_dataset, Scaler
from rememtree.tree import make_tree
from rememtree.utils import sha256

DATASETS = ('etth1', 'exchange_rate', 'illness', 'ecb_fx8', 'weather_clean', 'etth2')
SEEDS = (20261130, 20261201, 20261202)
ARMS = ('control', 'refined')
BASELINES = ('DLinear', 'PatchTST', 'iTransformer', 'TSMixer', 'TimeMixer')
TRAIN_FILES = {'checkpoint.pt', 'config.json', 'training_summary.json', 'data_manifest.json',
               'train_log.csv', 'reload_check.json', 'environment.json'}
AUDIT_KEYS = ('metrics_sha256', 'predictions_sha256', 'reload_sha256', 'checkpoint_sha256',
              'truth_sha256', 'origin_sha256', 'predictions_checked', 'reload_verified_on', 'source_targets_verified')
RTOL, ATOL = 1e-10, 1e-12  # Array replay compatibility, never a selection/guard tolerance.


def require(condition, message):
    if not condition: raise ValueError(message)


def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def recorded_join(root, *parts):
    cls = PureWindowsPath if PureWindowsPath(str(root)).drive else PurePosixPath
    return str(cls(str(root)).joinpath(*parts))


def recorded_parent(path):
    cls = PureWindowsPath if PureWindowsPath(str(path)).drive else PurePosixPath
    return str(cls(str(path)).parent)


def local_relative(root, name):
    relative = PurePosixPath(str(name).replace('\\', '/'))
    require(not relative.is_absolute() and not PureWindowsPath(str(name)).drive and '..' not in relative.parts,
            'Unsafe relative artifact path')
    root = Path(root).resolve(); actual = root.joinpath(*relative.parts).resolve()
    require(actual.is_relative_to(root), 'Relative artifact escapes its explicit root')
    return actual


def remember(inputs, path, expected=None):
    path = Path(path).resolve(); actual = sha256(path)
    require(expected is None or actual == expected, 'Artifact hash mismatch: '+str(path))
    require(str(path) not in inputs or inputs[str(path)] == actual, 'Artifact changed during audit: '+str(path))
    inputs[str(path)] = actual
    return path


def mapped_file(recorded, mapping, inputs, expected=None):
    return remember(inputs, mapping.resolve(recorded).path, expected)


def close(actual, expected, name):
    require(np.shape(actual) == np.shape(expected) and np.isfinite(actual).all()
            and np.isfinite(expected).all() and np.allclose(actual, expected, rtol=RTOL, atol=ATOL),
            'Saved numeric evidence differs: '+name)


def scores(prediction, truth):
    error = prediction-truth
    return {'mse': float(np.mean(error**2)), 'mae': float(np.mean(np.abs(error)))}


def validation_source(payload, mapping, inputs):
    cfg, saved = payload['training_config'], payload['data_manifest']
    csv_path = mapped_file(recorded_join(cfg['data_root'], cfg['dataset']+'.csv'), mapping, inputs, saved['sha256'])
    scaler = Scaler.from_dict(saved['scaler'])
    segments, _, actual = load_dataset(cfg['dataset'], csv_path.parent, saved['lookback'], saved['horizon'],
        scaler.clip, saved.get('max_channels'), saved.get('split', 'ratio'), scaler)
    # Hash and compare the archived sidecar separately. A local regenerated
    # sidecar beside the same CSV may have a different derived_utc timestamp.
    source = saved.get('source')
    if source is not None:
        sidecar = mapped_file(recorded_join(cfg['data_root'], cfg['dataset']+'.source.json'), mapping, inputs)
        require(read_json(sidecar) == source, 'Archived source sidecar differs from checkpoint manifest')
    actual = {k: v for k, v in actual.items() if k != 'source'}
    numerical = {k: v for k, v in saved.items() if k != 'source'}
    require(actual == numerical, 'Actual CSV/scaler/mask protocol differs from parent')
    val = segments['val']
    require(val.observed_mask[val.horizon:].all(), 'Missing validation truth is unsupported')
    return val, scaler


def check_fitted_record(record, tree, base, coefficients, truth, dtype):
    """Recheck saved guards/ties exactly; numeric reductions only use tolerance."""
    full = {k: record['full_validation_'+k] for k in ('mse', 'mae')}
    require(all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0 for v in full.values()),
            'Invalid positive calibration normalizers')
    require(record['solver_options'] == SOLVER_OPTIONS and record['global_grid'] == list(GLOBAL_GRID)
            and record['full_metrics'] == full and len(record['solver_candidates']) == 2,
            'Changed fitted calibration protocol')
    grid = record['global_candidates']
    require([c['gain'] for c in grid] == list(GLOBAL_GRID), 'Changed global initialization grid')
    for candidate in grid:
        values = scores(_prediction(tree, base, coefficients, np.full(tree.N, candidate['gain'])), truth)
        for key in full: close(values[key], candidate[key], 'Global initialization '+key)
        require(candidate['score'] == max(candidate[k]/full[k] for k in full)
                and candidate['nonworse'] == all(candidate[k] <= full[k] for k in full), 'Changed recorded global gain score')
    winner = min((c for c in grid if c['nonworse']), key=lambda c: (c['score'], -c['gain']))
    require(record['global_winner'] == winner, 'Changed initialization tie rule')
    starts = [np.ones(tree.N+1).tolist(), [winner['gain']]*tree.N+[winner['score']]]
    fallback = dict(start_index=-1, gains=np.ones(tree.N).tolist(), score=1., distance_to_full=0.,
                    metrics=full, eligible=True, source='original_full_fallback')
    eligible = [fallback]
    for index, candidate in enumerate(record['solver_candidates']):
        require(candidate['start_index'] == index and candidate['initial'] == starts[index], 'Changed declared solver starts')
        if 'raw_solution' not in candidate:
            require(not candidate['eligible'] and not candidate['solver_success'], 'Failed solver cannot be eligible')
            continue
        raw = np.asarray(candidate['raw_solution'], dtype=float)
        finite = bool(raw.shape == (tree.N+1,) and np.isfinite(raw).all())
        box = bool(finite and np.all(raw >= 0) and np.all(raw <= 1))
        gains = torch.as_tensor(raw[:-1], dtype=dtype).double().numpy() if finite else np.ones(tree.N)
        require(candidate['finite'] == finite and candidate['box_exact'] == box and candidate['gains'] == gains.tolist(),
                'Changed dtype/finite/box guard')
        accepted = False
        if finite:
            values = scores(_prediction(tree, base, coefficients, gains), truth)
            for key in full: close(values[key], candidate['metrics'][key], 'Solver candidate '+key)
            ratio = max(candidate['metrics'][k]/full[k] for k in full)
            nonworse = all(candidate['metrics'][k] <= full[k] for k in full)
            violation = max(0., ratio-raw[-1])
            require(candidate['score'] == ratio and candidate['q'] == raw[-1]
                    and candidate['both_metrics_exact_nonworse'] == nonworse
                    and candidate['q_constraint_violation'] == violation, 'Changed archived solver guard')
            close(float(np.sum((gains-1)**2)), candidate['distance_to_full'], 'Archived tie-distance reduction')
            accepted = bool(candidate['solver_success'] and box and nonworse and violation <= Q_TOLERANCE)
        require(candidate['eligible'] == accepted, 'Changed candidate eligibility')
        if accepted: eligible.append(candidate)
    selected = min(eligible, key=lambda c: (c['score'], c['distance_to_full'], c['start_index']))
    require(record['selected'] == selected and record['gains'] == selected['gains'], 'Changed calibrated gain selection/ties')
    require(record['guard'] == {'exact_mse_and_mae_nonworse_after_dtype_quantization': True,
            'saved_dtype': str(dtype), 'q_tolerance_only': Q_TOLERANCE, 'used_full_fallback': selected['start_index'] == -1},
            'Changed fitted calibration guard declaration')


def verify_child(row, mapping, inputs, records, calibration_source_sha256):
    parent_path = mapped_file(row['parent_checkpoint'], mapping, inputs, row['parent_checkpoint_sha256'])
    child_path = mapped_file(row['checkpoint'], mapping, inputs, row['checkpoint_sha256'])
    record_path = mapped_file(row['calibration_path'], mapping, inputs,
                              row['calibration_files_sha256']['calibration.json'])
    record = read_json(record_path); folder = record_path.parent
    require(child_path == folder/'checkpoint.pt', 'Child/record directory mismatch')
    require(record['format_version'] == 1 and record['algorithm_id'] == ALGORITHM_ID
            and record['source_sha256'] == calibration_source_sha256, 'Calibration algorithm/source identity differs')
    require(record['parent_checkpoint_path'] == row['parent_checkpoint']
            and record['parent_checkpoint_sha256'] == row['parent_checkpoint_sha256']
            and record['checkpoint_sha256'] == row['checkpoint_sha256'], 'Changed child/parent provenance')
    for filename, key in [('checkpoint.pt', 'checkpoint_sha256'), ('validation_predictions.npz', 'predictions_sha256'),
                          ('reload_check.json', 'reload_sha256')]:
        require(row['calibration_files_sha256'][filename] == record[key], 'Frozen child inventory mismatch')
        remember(inputs, folder/filename, record[key])
    parent = torch.load(parent_path, map_location='cpu', weights_only=True)
    child = torch.load(child_path, map_location='cpu', weights_only=True)
    _unchanged_parent(parent, child)
    require(parent['training_config'] == row['config'] and parent['data_manifest'] == row['data_manifest'], 'Parent/frozen config mismatch')
    binding = child['deployment_calibration']
    require(all(record.get(k) == v for k, v in binding.items()) and binding['optimizer_training_performed'] is False
            and binding['selection_split'] == 'val' and binding['learned_weights_unchanged'] is True,
            'Derived checkpoint calibration provenance differs')
    require(record['arm_identity'] == _identity(parent), 'Changed calibration arm identity')
    tree = make_tree(parent['model_config']['p'], parent['model_config'].get('basis', 'contrast'))
    tensor = child['state_dict']['readout_gain']; gains = tensor.double().numpy()
    require(tensor.dtype == parent['state_dict']['base_weight'].dtype and gains.shape == (tree.N,)
            and np.isfinite(gains).all() and np.all(gains >= 0) and np.all(gains <= 1)
            and gains.tolist() == record['gains'] == row['gains'], 'Saved gains are not exact fixed-dtype bounded values')
    first = row['seed'] == SEEDS[0]
    require(record['fitted'] is first and row['fitted_gains'] is first and record['gain_source'] == row['gain_source'], 'Changed fit/transfer policy')
    if first:
        require(record['gain_source'] is None and record['calibration_cost']['solver_calls'] == 2, 'Invalid first-seed calibration')
    else:
        source_row = records[(row['dataset'], row['arm'], SEEDS[0])]
        source = record['gain_source']; source_path = mapped_file(source['path'], mapping, inputs, source['sha256'])
        require(source['path'] == source_row['calibration_path']
                and source['sha256'] == source_row['calibration_files_sha256']['calibration.json']
                and source['parent_checkpoint_sha256'] == source_row['parent_checkpoint_sha256']
                and source['checkpoint_sha256'] == source_row['checkpoint_sha256'], 'Transferred gains reference another arm/seed')
        first_record = read_json(source_path)
        require(first_record['fitted'] is True and first_record['gain_source'] is None
                and first_record['gains'] == record['gains'] and first_record['arm_identity'] == record['arm_identity'],
                'Transferred gains differ from the fitted same-arm source')
        require(record['calibration_cost']['solver_calls'] == 0 and record['solver_candidates'] == []
                and record['guard'] == {'transfer_without_refit_or_validation_fallback': True}, 'Transfer refit/fallback is forbidden')
    val, scaler = validation_source(parent, mapping, inputs)
    with np.load(folder/'validation_predictions.npz', allow_pickle=False) as values:
        arrays = {key: values[key] for key in values.files}
    truth = (val.raw[val.horizon:]-scaler.mean)/scaler.std
    origins = np.arange(val.global_start, val.global_start+val.n_origins)
    for key, expected in dict(y_true=truth, raw_y_true=val.raw[val.horizon:], origin=origins,
            target_index=origins+val.horizon, target_date=val.dates[val.horizon:].astype(str)).items():
        require(key in arrays and np.array_equal(arrays[key], expected), 'Archived validation label/time identity differs: '+key)
    base, coefficients = arrays['parent_base_model'], arrays['parent_coefficients_model']
    require(base.shape == truth.shape and coefficients.shape == (len(truth), tree.N)
            and np.isfinite(base).all() and np.isfinite(coefficients).all(), 'Invalid archived parent components')
    pred = arrays['y_pred']; close(pred, arrays['model_y_pred']*math.sqrt(tree.p), 'Validation scale')
    close(pred, _prediction(tree, base, coefficients, gains), 'Gain reconstruction')
    calibrated, full = scores(pred, truth), scores(_prediction(tree, base, coefficients, np.ones(tree.N)), truth)
    for metric in ('mse', 'mae'):
        close(calibrated[metric], record['validation_'+metric], 'Calibrated validation '+metric)
        close(full[metric], record['full_validation_'+metric], 'Full validation '+metric)
        require(row['validation_'+metric] == record['validation_'+metric], 'Frozen calibrated metric differs')
        if first: require(record['validation_'+metric] <= record['full_validation_'+metric], 'Archived exact guard is violated')
    if first: check_fitted_record(record, tree, base, coefficients, truth, tensor.dtype)
    reload = read_json(folder/'reload_check.json')
    require(reload.get('passed') is True and reload.get('max_abs_diff') == reload.get('rtol') == reload.get('atol') == 0
            and reload.get('checkpoint_sha256') == row['checkpoint_sha256']
            and reload.get('predictions_sha256') == record['predictions_sha256']
            and reload.get('independent_checkpoint_loads') == 2 and reload.get('verified_on') == 'validation'
            and reload.get('predictions_checked') == record['validation_vectors'] == len(truth), 'Invalid archived validation reload evidence')
    return {'dataset': row['dataset'], 'arm': row['arm'], 'seed': row['seed'], 'checkpoint_sha256': row['checkpoint_sha256'],
            'parent_tensors_unchanged': True, 'gains_verified': True, 'validation_vectors': len(truth),
            'recorded_reload_evidence_verified': True, 'inference_repeated': False}


def frozen_inventory(freeze):
    require(freeze['datasets'] == list(DATASETS) and freeze['seeds'] == list(SEEDS) and freeze['horizon'] == 4
            and freeze['training_job_count'] == 216 and freeze['own_training_job_count'] == 36
            and freeze['baseline_training_job_count'] == 180 and freeze['derived_checkpoint_count'] == 36
            and freeze['expected_test_evaluation_count'] == 216, 'Unexpected frozen experiment scope')
    own = freeze['own_studies']; require([x['dataset'] for x in own] == list(DATASETS), 'Missing own dataset studies')
    rows = [r for item in own for r in item['all_children']]
    require(len(rows) == 36 and len({r['parent_checkpoint'] for r in rows}) == len({r['checkpoint'] for r in rows}) == 36,
            'Missing/duplicate trained parents or derived children')
    indexed = {(r['dataset'], r['arm'], r['seed']): r for r in rows}
    require(set(indexed) == {(d, a, s) for d in DATASETS for a in ARMS for s in SEEDS}, 'Incomplete own arm/seed inventory')
    for row in rows:
        require(all(row['config'][key] == row[key] for key in ('dataset', 'seed')) and row['config']['horizon'] == 4
                and row['data_manifest']['dataset'] == row['dataset'], 'Own row/config/data task identity differs')
    primary = {}
    for item in own:
        require(len(item['selections']) == 1, 'Exactly one archived arm selection required')
        selection = item['selections'][0]; dataset = item['dataset']
        a, b = [indexed[(dataset, arm, SEEDS[0])] for arm in ARMS]
        winner = 'refined' if all(b[k] <= a[k] for k in ('validation_mse', 'validation_mae')) and any(b[k] < a[k] for k in ('validation_mse', 'validation_mae')) else 'control'
        require(selection['primary_arm'] == winner and selection['selection_seed'] == SEEDS[0]
                and selection['candidates'] == [a, b], 'Changed archived first-seed primary selection')
        primary[dataset] = winner
        require(item['selected_checkpoints'] == [indexed[(dataset, winner, s)] for s in SEEDS], 'Primary registry changed')
    require(freeze['primary_selection'] == primary, 'Global primary selection differs')
    baseline = freeze['baseline_study']; jobs = baseline['all_training_jobs']; selected = baseline['selected_checkpoints']
    require(baseline['training_jobs'] == len(jobs) == 180 and len({r['checkpoint'] for r in jobs}) == 180
            and len(selected) == 90 and {(r['dataset'], r['model'], r['seed']) for r in selected} ==
            {(d, m, s) for d in DATASETS for m in BASELINES for s in SEEDS}, 'Incomplete sealed baseline inventory')
    require(all(any(r == j for j in jobs) for r in selected), 'Selected baseline absent from full sealed inventory')
    schedule = {(r['dataset'], r['model'], r['seed'], r['trial']) for r in jobs}
    expected_schedule = ({(d, m, SEEDS[0], i) for d in DATASETS for m in BASELINES for i in range(4)}
                         | {(d, m, s, None) for d in DATASETS for m in BASELINES for s in SEEDS[1:]})
    require(schedule == expected_schedule, 'Changed four-trial/two-repetition baseline schedule')
    for row in selected:
        ref = indexed[(row['dataset'], primary[row['dataset']], SEEDS[0])]
        require(row['data_manifest'] == ref['data_manifest'], 'Baseline/primary data identity differs')
        require(row['config']['baseline'] == row['model'] and all(row['config'][k] == row[k] for k in ('dataset', 'seed')),
                'Baseline row/config task identity differs')
        for key in ('lookback', 'clip', 'horizon', 'steps', 'validate_every', 'selection_metric', 'selection_mse_normalizer', 'selection_mae_normalizer'):
            require(row['config'].get(key) == ref['config'].get(key), 'Baseline/primary protocol differs: '+key)
    records = freeze['expected_test_evaluations']
    require(len(records) == 216 and len({r['path'] for r in records}) == 216 and sum(r['primary'] for r in records) == 18,
            'Incomplete/duplicate test evaluation inventory')
    own_keys = {(r['expected']['dataset'], r['arm'], r['expected']['seed'], r['variant']) for r in records if r['kind'] == 'own'}
    expected_keys = {(d, a, s, v) for d in DATASETS for a in ARMS for s in SEEDS
                     for v in (('full', 'calibrated', 'base', 'persistence_raw') if a == 'control' else ('full', 'calibrated', 'base'))}
    require(own_keys == expected_keys and sum(r['kind'] == 'own' for r in records) == 126, 'Changed own test variants')
    selected_index = {(r['dataset'], r['model'], r['seed']): r for r in selected}
    baseline_keys = set()
    for record in records:
        exp = record['expected']; require(exp['split'] == 'test' and exp['horizon'] == 4, 'Wrong held-out task')
        if record['kind'] == 'own':
            row = indexed[(exp['dataset'], record['arm'], exp['seed'])]
            calibrated = record['variant'] == 'calibrated'; key = 'checkpoint' if calibrated else 'parent_checkpoint'
            require(record['checkpoint'] == row[key] and exp['checkpoint_sha256'] == row[key+'_sha256']
                    and record['primary'] == (calibrated and record['arm'] == primary[exp['dataset']]), 'Changed own test checkpoint/primary alias')
        else:
            require(record['kind'] == 'baseline', 'Unknown test variant')
            key = (exp['dataset'], record['variant'], exp['seed']); baseline_keys.add(key); row = selected_index[key]
            require(record['checkpoint'] == row['checkpoint'] and exp['checkpoint_sha256'] == row['checkpoint_sha256']
                    and not record['primary'], 'Changed selected baseline test checkpoint')
        require(record['data_manifest'] == row['data_manifest'], 'Frozen test/training manifest differs')
    require(baseline_keys == set(selected_index) and sum(r['kind'] == 'baseline' for r in records) == 90, 'Changed baseline test scope')
    return rows, indexed, records


def verify_delivery(evaluation_root, project_root, *, plots_manifest, path_map=None):
    root, project = Path(evaluation_root).resolve(), Path(project_root).resolve()
    mapping = load_path_map(path_map); inputs = {}
    complete = read_json(remember(inputs, root/'calibration_evaluation_complete.json'))
    require(complete.get('status') == 'complete' and complete.get('evaluations') == 216
            and complete.get('training_jobs_verified') == 216 and complete.get('derived_checkpoints_verified') == 36
            and complete.get('test_selection_or_retraining') is False and complete.get('independent_confirmation') is False,
            'Delivery is not a complete exploratory phase-four evaluation')
    freeze_path = remember(inputs, root/'pretest_freeze.json', complete['pretest_freeze_sha256']); freeze = read_json(freeze_path)
    require(mapping.resolve(freeze['output_root']).path.resolve() == root, 'Output root needs an explicit correct mapping')
    require(freeze['independent_confirmation'] is False and freeze['test_predictions_preceded_by_global_freeze'] is True,
            'Frozen disclosure/protocol differs')
    for name, digest in freeze['source_files_sha256'].items(): remember(inputs, local_relative(project, name), digest)
    remember(inputs, project/'docs/CALIBRATION_PROTOCOL.md', freeze['protocol_sha256'])
    for path, digest in freeze['evidence_files_sha256'].items(): mapped_file(path, mapping, inputs, digest)
    rows, indexed, records = frozen_inventory(freeze)
    # These files were strictly audited on the server before freeze. Local
    # verification authenticates their bytes; it does not reexecute trainers.
    for row in rows:
        require(set(row['parent_files_sha256']) == TRAIN_FILES, 'Incomplete sealed parent training files')
        for name, digest in row['parent_files_sha256'].items():
            mapped_file(recorded_join(recorded_parent(row['parent_checkpoint']), name), mapping, inputs, digest)
        for root_path, job_key in [(recorded_parent(row['parent_checkpoint']), 'parent_job_files_sha256'),
                                   (recorded_parent(recorded_parent(row['checkpoint'])), 'calibration_job_files_sha256')]:
            require(set(row[job_key]) == {'job_status.json', 'stdout.log'}, 'Incomplete archived own job logs/status')
            for name, digest in row[job_key].items():
                path = mapped_file(recorded_join(root_path, name), mapping, inputs, digest)
                if name == 'job_status.json': require(read_json(path)['status'] == 'complete', 'Unfinished archived own job')
    for row in freeze['baseline_study']['all_training_jobs']:
        require(set(row['files_sha256']) == TRAIN_FILES | {'upstream_source.json', 'job_status.json', 'stdout.log'},
                'Incomplete sealed baseline training files')
        for name, digest in row['files_sha256'].items():
            path = mapped_file(recorded_join(recorded_parent(row['checkpoint']), name), mapping, inputs, digest)
            if name == 'job_status.json': require(read_json(path)['status'] == 'complete', 'Unfinished archived baseline job')
    children = [verify_child(row, mapping, inputs, indexed, freeze['source_files_sha256']['src/rememtree/calibration.py']) for row in rows]
    verification_path = remember(inputs, root/'artifact_verification.json', complete['artifact_verification_sha256'])
    verification = read_json(verification_path)
    require(verification.get('passed') is True and verification.get('count') == len(verification['checked']) == 216,
            'Incomplete sealed test verification')
    sealed = {mapping.resolve(item['metrics']).path.resolve(): item for item in verification['checked']}
    planned = {mapping.resolve(r['path']).path.resolve() for r in records}
    require(len(sealed) == 216 and set(sealed) == planned == {p.resolve() for p in root.rglob('metrics.json')},
            'Actual/sealed/planned test inventories differ')
    checked, identities = [], {}
    for record in records:
        path = mapping.resolve(record['path']).path.resolve()
        audit = verify_evaluation(path, record['expected'], checkpoint=record['checkpoint'], path_map=mapping)
        require(audit['source_targets_verified'], 'Actual mapped source labels are required')
        for key in AUDIT_KEYS: require(audit[key] == sealed[path][key], 'Sealed test evidence changed: '+key)
        require(read_json(path.parent/'data_manifest.json') == record['data_manifest'], 'Archived test manifest differs')
        for name in ('metrics.json', 'predictions.npz', 'data_manifest.json', 'config.json', 'environment.json', 'job_status.json'):
            remember(inputs, path.parent/name)
        remember(inputs, audit['reload_path'], audit['reload_sha256'])
        require(read_json(path.parent/'job_status.json')['status'] == 'complete', 'Incomplete delivered test job')
        signature = {k: v for k, v in audit['task_signature'].items() if k != 'lookback'}
        signature.update({k: audit[k] for k in ('truth_sha256', 'origin_sha256', 'predictions_checked')})
        dataset = record['expected']['dataset']; identities.setdefault(dataset, signature)
        require(signature == identities[dataset], 'Cross-method target/scaler/time identity differs')
        checked.append(audit)
    require(complete['primary_selection'] == freeze['primary_selection'], 'Completion primary choices differ')
    for name, digest in complete['summary_files_sha256'].items(): remember(inputs, local_relative(root, name), digest)
    plot_path = remember(inputs, plots_manifest); plots = read_json(plot_path)
    require(plots['status'] == 'complete' and plots['test_evaluations'] == 216
            and plots['pretest_freeze_sha256'] == sha256(freeze_path) and plots['figure_count'] == 6
            and plots['primary_evaluations_reused'] == 18 and plots['inference_performed'] is False
            and plots['test_selection_performed'] is False, 'Plots do not refer to this fixed evaluation')
    require(plots['input_files_sha256'] and plots['output_files_sha256'], 'Incomplete plots manifest')
    for path, digest in plots['input_files_sha256'].items(): mapped_file(path, mapping, inputs, digest)
    for name, digest in plots['output_files_sha256'].items(): remember(inputs, local_relative(plot_path.parent, name), digest)
    names = list(plots['output_files_sha256'])
    require(sum(Path(name).suffix == '.png' for name in names) == sum(Path(name).suffix == '.pdf' for name in names) == 6
            and sum(Path(name).suffix == '.csv' for name in names) == 9 and 'interpretation.txt' in names
            and len(names) == 22, 'Incomplete declared plot/table/text inventory')
    require({p.resolve() for p in plot_path.parent.rglob('*') if p.is_file() and p != plot_path} ==
            {local_relative(plot_path.parent, name) for name in names}, 'Unmanifested delivered plot artifact')
    remember(inputs, project/'scripts/plot_calibration_study.py', plots['plot_script_sha256'])
    for path, digest in inputs.items(): require(sha256(path) == digest, 'Evidence changed during delivery audit')
    return {'passed': True, 'evaluation_root': str(root), 'project_root': str(project), 'evaluations_verified': 216,
            'training_artifact_sets_hash_verified': 216, 'derived_checkpoints_verified': 36, 'figure_types_verified': 6,
            'primary_evaluations_reused': 18, 'heldout_predictions_checked': sum(a['predictions_checked'] for a in checked),
            'children': children, 'files_sha256': inputs, 'path_mapping_enabled': mapping.enabled,
            'pretest_freeze_sha256': sha256(freeze_path), 'plots_manifest_sha256': sha256(plot_path),
            'inference_performed': False, 'training_performed': False, 'optimizer_performed': False,
            'artifacts_rewritten': False, 'training_execution_attested': False,
            'numeric_replay_tolerance': {'rtol': RTOL, 'atol': ATOL, 'selection_tolerance': 0},
            'scope': 'Local hash and source/prediction/algebra verification relative to the archived freeze; no repeated inference or training attestation. Recorded parent components are authenticated, not recomputed from parent weights.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True); parser.add_argument('--project', required=True)
    parser.add_argument('--plots-manifest', required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--path-map'); group.add_argument('--path-map-file')
    args = parser.parse_args()
    mapping = Path(args.path_map_file).read_text(encoding='utf-8-sig') if args.path_map_file else args.path_map
    result = verify_delivery(args.results, args.project, plots_manifest=args.plots_manifest, path_map=mapping)
    print(json.dumps(result, indent=2, ensure_ascii=False))
