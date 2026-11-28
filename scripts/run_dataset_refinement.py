"""Fixed six-task, four-candidate validation study; this entry NEVER tests.

Source weights are used only to measure fixed full-validation normalizers.
All 24 candidates and 12 selected-seed replicates train from scratch. The six
test sets were already visible in earlier phases: this is further development,
not a new independent confirmation study.
"""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import rememtree
from rememtree.artifact_paths import load_path_map
from rememtree.data import load_dataset, Scaler
from rememtree.train import train, checkpoint_load, dense_predict, require_observed_heldout
from rememtree.utils import save_json, sha256, environment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_suite import completed_job, read_json, validate_training as validate_source_training


DATASETS = ('etth1', 'exchange_rate', 'illness', 'ecb_fx8', 'weather_clean', 'etth2')
SEEDS = (20261127, 20261128, 20261129)
HORIZON = 4
CANDIDATES = (
    {'base_mode': 'level', 'training_loss': 'mse'},
    {'base_mode': 'persistence_delta', 'training_loss': 'mse'},
    {'base_mode': 'level', 'training_loss': 'mixed_mse_mae'},
    {'base_mode': 'persistence_delta', 'training_loss': 'mixed_mse_mae'},
)
PHASE2_CANDIDATES = (
    {'encoder_init': 'legacy', 'readout_mode': 'shared'},
    {'encoder_init': 'unit_norm', 'readout_mode': 'shared'},
    {'encoder_init': 'legacy', 'readout_mode': 'directional'},
    {'encoder_init': 'unit_norm', 'readout_mode': 'directional'},
)
METRIC = 'validation_minimax_mse_mae'
SOURCE_REFERENCE_RTOL, SOURCE_REFERENCE_ATOL = 1e-8, 1e-10
TRAIN_FILES = ('checkpoint.pt', 'config.json', 'training_summary.json', 'data_manifest.json',
               'train_log.csv', 'reload_check.json', 'environment.json')
CODE_FILES = ('scripts/run_dataset_refinement.py', 'scripts/run_suite.py',
              'src/rememtree/__init__.py', 'src/rememtree/model.py', 'src/rememtree/train.py',
              'src/rememtree/data.py', 'src/rememtree/tree.py', 'src/rememtree/utils.py',
              'src/rememtree/artifact_paths.py')


def assert_dataset_import():
    project = Path(__file__).resolve().parents[1]
    if Path(rememtree.__file__).resolve().parent != project/'src/rememtree':
        raise RuntimeError('Wrong editable environment: use ReMemTree-dataset/src, never the frozen next package')
    return project


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f'Immutable study evidence changed; preserve this run and use a new output: {path}')
    else: save_json(path, value)


def csv_bytes(rows):
    stream = io.StringIO(newline=''); writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def immutable_csv(path, rows):
    value = csv_bytes(rows)
    path = Path(path)
    if path.exists():
        if path.read_bytes() != value: raise ValueError('Immutable candidate report changed')
    else: path.write_bytes(value)


def _same(actual, expected, label):
    if actual != expected: raise ValueError(f'{label} mismatch')


def _positive(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{label} must be finite and strictly positive')
    return float(value)


def _close(actual, expected, label):
    if (not isinstance(actual, (int, float)) or not math.isfinite(actual)
            or not math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-14)):
        raise ValueError(f'{label} differs from actual validation evidence')


def historical_source_comparison(current_mse, archived_mse):
    """Compatibility check only: current exact-reload predictions define norms.

    Historical Linux and current Windows library/hardware reductions can differ
    in tiny roundoff. This allowance never applies to new checkpoint selection,
    new training logs, the two same-host reload passes, or candidate ordering.
    """
    _positive(current_mse, 'Current source validation MSE')
    _positive(archived_mse, 'Archived source validation MSE')
    if not math.isclose(current_mse, archived_mse, rel_tol=SOURCE_REFERENCE_RTOL, abs_tol=SOURCE_REFERENCE_ATOL):
        raise ValueError('Source complete-validation MSE differs beyond the fixed cross-environment compatibility tolerance')
    return {'archived_validation_mse': archived_mse, 'current_validation_mse': current_mse,
            'absolute_difference': abs(current_mse-archived_mse),
            'rtol': SOURCE_REFERENCE_RTOL, 'atol': SOURCE_REFERENCE_ATOL,
            'purpose': 'Historical source summary compatibility only; library/hardware reduction order may differ.',
            'normalizer_definition': 'Metrics of current full-validation predictions with two independent same-host checkpoint reloads exactly equal.'}


def _source_path(value, phase2_project, mapping):
    path = mapping.resolve(value).path
    return (path if path.is_absolute() else phase2_project/path).resolve()


def _files(folder):
    return {name: sha256(Path(folder)/name) for name in TRAIN_FILES}


def compare_source_and_training_manifests(source, current):
    """Keep exact numerical identity; disclose only a Weather derivation time.

    CSV bytes, parent CSV identity, cleaning rules, columns, masks, partitions,
    scaler and label/reset semantics are NEVER removed from this comparison.
    """
    if source == current: return []
    first, second = copy.deepcopy(source), copy.deepcopy(current)
    if first.get('dataset') != 'weather_clean' or second.get('dataset') != 'weather_clean':
        raise ValueError('Current training manifest differs from the frozen source manifest')
    old_time = first.get('source', {}).pop('derived_utc', None)
    new_time = second.get('source', {}).pop('derived_utc', None)
    if first != second or not isinstance(old_time, str) or not isinstance(new_time, str):
        raise ValueError('Manifest differs beyond the single permitted Weather derivation timestamp')
    return [{'field': 'source.derived_utc', 'historical_source_value': old_time,
             'current_training_value': new_time,
             'meaning': 'Non-numerical sidecar derivation timestamp only; all remaining fields and CSV bytes agree exactly.'}]


def _source_first_five(dataset, phase2_results, mapping):
    project = phase2_results.parent; root = phase2_results/'representation_study'/dataset
    design, complete = read_json(root/'study_design.json'), read_json(root/'study_complete.json')
    _same(design['datasets'], [dataset], 'Phase-2 dataset scope')
    _same(design['candidate_order'], list(PHASE2_CANDIDATES), 'Phase-2 mechanism candidate order')
    _same(complete['datasets'], [dataset], 'Phase-2 completion dataset')
    _same(complete['training_jobs'], 4, 'Phase-2 complete candidate count')
    _same(complete['status'], 'complete', 'Phase-2 training status')
    for filename, key in [('study_design.json', 'design_sha256'), ('training_complete.json', 'training_complete_sha256'),
                           ('representation_study_candidates.csv', 'candidates_csv_sha256')]:
        _same(sha256(root/filename), complete[key], 'Phase-2 report hash')
    choice = read_json(root/dataset/'selection.json')
    _same(complete['selections'], [choice], 'Phase-2 sealed selections')
    _same(read_json(root/'training_complete.json')['candidate_evidence'], choice['candidates'], 'Phase-2 candidate evidence')
    if len(design['tasks']) != 1 or len(choice['candidates']) != 4: raise ValueError('Incomplete phase-2 source task')
    task = design['tasks'][0]
    if len(task['candidates']) != 4: raise ValueError('Phase-2 source must contain all four candidates')
    evidence_by_index = {}
    source_refs = {str(root/name): sha256(root/name) for name in
                   ('study_design.json', 'study_complete.json', 'training_complete.json',
                    'representation_study_candidates.csv', f'{dataset}/selection.json')}
    for index, (candidate, row) in enumerate(zip(task['candidates'], choice['candidates'])):
        _same(candidate['index'], index, 'Phase-2 source candidate index')
        _same(candidate['mechanism'], PHASE2_CANDIDATES[index], 'Phase-2 source mechanism')
        folder = root/dataset/f"candidate{index}_{candidate['label']}"/'training'
        _same(_source_path(row['checkpoint'], project, mapping), (folder/'checkpoint.pt').resolve(), 'Phase-2 source checkpoint path')
        evidence = validate_source_training(folder, candidate['training_config'], 'ReMemTree')
        _same(row['checkpoint_sha256'], evidence['checkpoint_sha256'], 'Phase-2 checkpoint hash')
        _same(row['config_sha256'], sha256(folder/'config.json'), 'Phase-2 training config hash')
        _same(row['training_summary_sha256'], sha256(folder/'training_summary.json'), 'Phase-2 training summary hash')
        _same(row['validation_mse'], evidence['summary']['best_val_selection_mse'], 'Phase-2 source validation score')
        evidence_by_index[index] = (folder/'checkpoint.pt', evidence)
    checkpoint, evidence = evidence_by_index[3]
    return checkpoint, evidence, source_refs, 'Fixed phase-2 candidate3 unit_norm/directional; not chosen again from test or taskwise winner.'


def _source_etth2(phase2_results, mapping):
    project = phase2_results.parent; root = phase2_results/'confirmation/refined'
    spec, registry, complete = (read_json(root/name) for name in
                                ('suite_config.json', 'checkpoint_registry.json', 'training_complete.json'))
    _same(spec['datasets'], ['etth2'], 'ETTh2 source dataset')
    _same(spec['models'], ['ReMemTree'], 'ETTh2 source model')
    _same(spec['horizons'], [4], 'ETTh2 source horizon')
    _same(spec['seeds'], list(SEEDS), 'ETTh2 source seeds')
    _same(spec['method_prefix'], 'Refined/', 'ETTh2 source identity')
    _same(complete, {'selected_checkpoints': 3, 'status': 'complete',
                    'registry_sha256': sha256(root/'checkpoint_registry.json')}, 'ETTh2 complete registry')
    keys = [(r['dataset'], r['horizon'], r['model'], r['seed']) for r in registry]
    _same(set(keys), {('etth2', 4, 'ReMemTree', seed) for seed in SEEDS}, 'ETTh2 registry coverage')
    if len(keys) != 3: raise ValueError('Duplicate ETTh2 registry entries')
    group = root/'training/etth2_D4/ReMemTree'; choice = read_json(group/'selection.json')
    if len(choice['candidates']) != 4 or len(spec['training_candidates']) != 4:
        raise ValueError('ETTh2 source needs four validation candidates')
    candidates = {}
    for index, (row, patch) in enumerate(zip(choice['candidates'], spec['training_candidates'])):
        folder = group/f'trial{index}_seed{SEEDS[0]}'
        _same(row['trial'], index, 'ETTh2 trial index'); _same(row['patch'], patch, 'ETTh2 trial patch')
        _same(_source_path(row['checkpoint'], project, mapping), (folder/'checkpoint.pt').resolve(), 'ETTh2 trial path')
        cfg = {**spec['defaults'], 'dataset': 'etth2', 'horizon': 4, **patch, 'seed': SEEDS[0], 'suite_role': 'tuning'}
        evidence = validate_source_training(folder, cfg, 'ReMemTree')
        _same(row['validation_mse'], evidence['summary']['best_val_selection_mse'], 'ETTh2 validation score')
        candidates[index] = evidence
    winner = min(choice['candidates'], key=lambda row: (row['validation_mse'], row['trial']))
    _same(choice['winner'], winner, 'ETTh2 validation-only winner')
    entry = next(r for r in registry if r['seed'] == SEEDS[0])
    checkpoint = _source_path(entry['checkpoint'], project, mapping)
    _same(checkpoint, _source_path(winner['checkpoint'], project, mapping), 'ETTh2 source selected checkpoint')
    _same(entry['checkpoint_sha256'], sha256(checkpoint), 'ETTh2 registry checkpoint hash')
    freeze_path = phase2_results/'confirmation/pretest_freeze.json'; freeze = read_json(freeze_path)
    for filename, key in [('suite_config.json', 'suite_config_sha256'), ('checkpoint_registry.json', 'registry_sha256'),
                           ('training_complete.json', 'training_complete_sha256')]:
        _same(sha256(root/filename), freeze['suites']['refined'][key], 'ETTh2 original pretest freeze')
    _same(sha256(group/'selection.json'), freeze['suites']['refined']['selections']['ReMemTree']['sha256'], 'ETTh2 selection freeze')
    refs = {str(path): sha256(path) for path in (root/'suite_config.json', root/'checkpoint_registry.json',
                                               root/'training_complete.json', group/'selection.json', freeze_path)}
    return checkpoint, candidates[winner['trial']], refs, 'Phase-2 Refined first-seed validation-selected ETTh2 checkpoint; test scores are not read.'


def source_task(dataset, phase2_results, project):
    mapping = load_path_map()
    checkpoint, evidence, refs, policy = (_source_etth2(phase2_results, mapping) if dataset == 'etth2'
                                         else _source_first_five(dataset, phase2_results, mapping))
    cfg = evidence['config']; budget = 1000 if dataset == 'etth2' else 300
    for key, expected in {'dataset': dataset, 'horizon': 4, 'seed': SEEDS[0], 'steps': budget,
                           'basis': 'complete', 'encoder_init': 'unit_norm', 'readout_mode': 'directional',
                           'selection_metric': 'standardized_unclipped_mse'}.items():
        _same(cfg.get(key), expected, 'Fixed source config '+key)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    for key, expected in {'basis': 'complete', 'encoder_init': 'unit_norm', 'readout_mode': 'directional'}.items():
        _same(payload['model_config'].get(key), expected, 'Actual source mechanism '+key)
    _same(payload['model_config'].get('base_mode', 'level'), 'level', 'Source base mode')
    _same(cfg.get('training_loss', 'mse'), 'mse', 'Source loss')
    source_data_root = _source_path(cfg.get('data_root', 'data'), phase2_results.parent, mapping)
    source_csv = source_data_root/f'{dataset}.csv'
    training_data_root = project/'data'; training_csv = training_data_root/f'{dataset}.csv'
    for path in (source_csv, training_csv):
        _same(sha256(path), evidence['data_manifest']['sha256'], 'Original and new data CSV identity')
    _, _, current_manifest = load_dataset(dataset, training_data_root, cfg['lookback'], 4, cfg['clip'],
                                          cfg.get('max_channels'), cfg.get('split', 'ratio'))
    provenance_differences = compare_source_and_training_manifests(evidence['data_manifest'], current_manifest)
    sidecars = []
    for label, csv_path in [('current_source_sidecar', source_csv), ('current_training_sidecar', training_csv)]:
        sidecar = csv_path.with_suffix('.source.json')
        if sidecar.exists(): sidecars.append({'role': label, 'path': str(sidecar), 'sha256': sha256(sidecar)})
    return {'dataset': dataset, 'horizon': 4, 'source_policy': policy, 'source_checkpoint': str(checkpoint),
            'source_checkpoint_sha256': sha256(checkpoint), 'source_training_files_sha256': _files(checkpoint.parent),
            'source_training_config': cfg, 'source_data_manifest': evidence['data_manifest'],
            'data_manifest': current_manifest, 'manifest_provenance_differences': provenance_differences,
            'current_source_sidecars': sidecars,
            'source_csv': str(source_csv), 'source_csv_sha256': sha256(source_csv),
            'training_data_root': str(training_data_root), 'steps': budget, 'source_evidence_sha256': refs}


def build_design(phase2_results, datasets=DATASETS):
    project = assert_dataset_import(); phase2_results = Path(phase2_results).resolve()
    if project == phase2_results.parent: raise ValueError('Phase-2 sources must be in the separate frozen next repository')
    names = list(datasets)
    if not names or len(names) != len(set(names)) or set(names)-set(DATASETS):
        raise ValueError('Choose a unique nonempty subset of the six predeclared datasets; raw weather is forbidden')
    names = [name for name in DATASETS if name in names]
    protocol = project/'docs/DATASET_REFINEMENT_PROTOCOL.md'
    return {'schema_version': 1, 'study': 'dataset_specific_two_objective_refinement_v1',
            'phase2_results_root': str(phase2_results), 'project_root': str(project), 'datasets': names,
            'seeds': list(SEEDS), 'horizon': 4, 'candidate_order': list(CANDIDATES),
            'protocol_path': str(protocol), 'protocol_sha256': sha256(protocol),
            'source_hashes': {name: sha256(project/name) for name in CODE_FILES},
            'tasks': [source_task(dataset, phase2_results, project) for dataset in names],
            'source_weights_used_only_for_validation_normalizers': True, 'all_candidate_training_from_scratch': True,
            'test_predictions_performed': False, 'test_metrics_read': False,
            'loader_disclosure': 'Existing loader reads the source CSV and constructs train/validation/test arrays; only validation is forwarded for source normalizers. No test prediction or loss is computed.',
            'selection_rule': 'Checkpoint: max(validation MSE/source MSE, validation MAE/source MAE), earliest step. Candidate: both metrics <= new candidate0; minimize max(MSE/control MSE, MAE/control MAE), exact ties smallest candidate index.',
            'scientific_scope': 'Further development after all six test sets were previously visible; not independent confirmation.',
            'parallelism': 'One independent output root per process/dataset; never concurrent writers for a study root.'}


def _source_validation(task):
    cfg = task['source_training_config']
    historical = task.get('source_data_manifest', task['data_manifest'])
    compare_source_and_training_manifests(historical, task['data_manifest'])
    scaler = Scaler.from_dict(historical['scaler'])
    segments, _, manifest = load_dataset(task['dataset'], task['training_data_root'], cfg['lookback'], 4,
                                         cfg['clip'], cfg.get('max_channels'), cfg.get('split', 'ratio'), scaler)
    _same(manifest, task['data_manifest'], 'Source normalizer data preprocessing')
    segment = segments['val']; require_observed_heldout(segment)
    return segment, scaler


def compute_normalizer(task, folder):
    folder = Path(folder); segment, scaler = _source_validation(task)
    _same(sha256(task['source_checkpoint']), task['source_checkpoint_sha256'], 'Source normalizer weights')
    model, payload = checkpoint_load(task['source_checkpoint'])
    prediction = dense_predict(model, segment)
    second, _ = checkpoint_load(task['source_checkpoint'])
    repeated = dense_predict(second, segment)
    if not np.array_equal(prediction, repeated): raise ValueError('Source validation reload predictions are not exact')
    p = prediction.shape[1]; truth = (segment.raw[4:]-scaler.mean)/scaler.std
    standardized = prediction*math.sqrt(p); error = standardized-truth
    normalizers = {'mse': _positive(float(np.mean(error**2)), 'Source validation MSE'),
                   'mae': _positive(float(np.mean(np.abs(error))), 'Source validation MAE')}
    historical = historical_source_comparison(normalizers['mse'], payload['val_selection_mse'])
    origin = np.arange(segment.global_start, segment.global_start+segment.n_origins, dtype=np.int64)
    np.savez_compressed(folder/'validation_predictions.npz', model_y_pred=prediction, y_pred=standardized,
                        y_true=truth, raw_y_true=segment.raw[4:], origin=origin, target_index=origin+4,
                        target_date=segment.dates[4:].astype(str))
    save_json(folder/'reload_check.json', {'passed': True, 'max_abs_diff': 0., 'rtol': 0., 'atol': 0.,
        'verified_on': 'validation only', 'predictions_checked': segment.n_origins,
        'source_checkpoint_sha256': task['source_checkpoint_sha256']})
    save_json(folder/'normalizers.json', {'dataset': task['dataset'], 'horizon': 4, 'seed': SEEDS[0],
        'selection_normalizers': normalizers, 'source_checkpoint_sha256': task['source_checkpoint_sha256'],
        'source_csv_sha256': task['source_csv_sha256'], 'predictions_checked': segment.n_origins,
        'predictions_sha256': sha256(folder/'validation_predictions.npz'), 'reload_sha256': sha256(folder/'reload_check.json'),
        'historical_source_comparison': historical,
        'source_environment_sha256': task['source_training_files_sha256']['environment.json'],
        'normalizer_runtime_environment': environment(),
        'scale': 'train-standardized unclipped targets and sqrt(p) times model predictions',
        'split': 'val', 'test_predictions_performed': False})


def validate_normalizer(task, folder):
    folder = Path(folder); record = read_json(folder/'normalizers.json')
    _same(record['source_checkpoint_sha256'], task['source_checkpoint_sha256'], 'Normalizer checkpoint binding')
    _same(record['source_csv_sha256'], task['source_csv_sha256'], 'Normalizer data binding')
    _same(record['dataset'], task['dataset'], 'Normalizer dataset'); _same(record['split'], 'val', 'Normalizer split')
    _same(record['test_predictions_performed'], False, 'Normalizer no-test policy')
    _same(record['predictions_sha256'], sha256(folder/'validation_predictions.npz'), 'Normalizer prediction hash')
    _same(record['reload_sha256'], sha256(folder/'reload_check.json'), 'Normalizer reload hash')
    segment, scaler = _source_validation(task)
    with np.load(folder/'validation_predictions.npz', allow_pickle=False) as values:
        truth = (segment.raw[4:]-scaler.mean)/scaler.std; prediction = values['y_pred']
        _same(prediction.shape, truth.shape, 'Normalizer prediction shape')
        if not np.isfinite(prediction).all(): raise ValueError('Nonfinite normalizer predictions')
        for actual, expected in [(values['raw_y_true'], segment.raw[4:]), (values['y_true'], truth),
                                  (values['target_date'].astype(str), segment.dates[4:].astype(str)),
                                  (values['origin'], np.arange(segment.global_start, segment.global_start+segment.n_origins)),
                                  (values['target_index'], np.arange(segment.global_start+4, segment.global_start+segment.n_origins+4))]:
            if not np.array_equal(actual, expected): raise ValueError('Normalizer source labels/dates/origins disagree')
        if not np.array_equal(prediction, values['model_y_pred']*math.sqrt(truth.shape[1])):
            raise ValueError('Normalizer prediction scales disagree')
        actual = {'mse': float(np.mean((prediction-truth)**2)), 'mae': float(np.mean(np.abs(prediction-truth)))}
    for key, value in actual.items():
        _positive(value, 'Normalizer '+key); _close(record['selection_normalizers'][key], value, 'Normalizer '+key)
    payload = torch.load(task['source_checkpoint'], map_location='cpu', weights_only=True)
    _same(record['historical_source_comparison'], historical_source_comparison(
        record['selection_normalizers']['mse'], payload['val_selection_mse']), 'Recorded historical source compatibility')
    _same(record['source_environment_sha256'], task['source_training_files_sha256']['environment.json'], 'Source environment evidence')
    if not isinstance(record['normalizer_runtime_environment'], dict): raise ValueError('Normalizer runtime environment missing')
    check = read_json(folder/'reload_check.json')
    _same(check, {'passed': True, 'max_abs_diff': 0., 'rtol': 0., 'atol': 0., 'verified_on': 'validation only',
                  'predictions_checked': segment.n_origins, 'source_checkpoint_sha256': task['source_checkpoint_sha256']}, 'Normalizer full-validation reload')
    _same(record['predictions_checked'], segment.n_origins, 'Normalizer coverage')
    return record


def candidate_config(task, candidate_index, normalizers, seed=SEEDS[0]):
    cfg = dict(task['source_training_config'])
    cfg.update(CANDIDATES[candidate_index])
    cfg.update(data_root=task['training_data_root'], seed=seed, suite_role='development',
               device='cpu', debug=True, threads=1, selection_metric=METRIC,
               selection_mse_normalizer=normalizers['mse'], selection_mae_normalizer=normalizers['mae'])
    return cfg


def candidate_folder(output, task, index):
    patch = CANDIDATES[index]
    return Path(output)/task['dataset']/f"candidate{index}_{patch['base_mode']}__{patch['training_loss']}"/'training'


def validate_training(folder, expected_config, expected_manifest, allow_running=False):
    """Strict criterion-aware validator; never delegates minimax to old MSE selection."""
    folder = Path(folder)
    if (folder/'failure.json').exists(): raise ValueError('Failed training artifact is preserved')
    if (folder/'job_status.json').exists() and not allow_running:
        _same(read_json(folder/'job_status.json')['status'], 'complete', 'Training job status')
    for name in TRAIN_FILES:
        if not (folder/name).is_file(): raise ValueError(f'Missing training artifact: {name}')
    cfg = read_json(folder/'config.json'); _same(cfg, expected_config, 'Exact training configuration')
    _same(cfg['selection_metric'], METRIC, 'Checkpoint selection metric')
    normalizers = {'mse': _positive(cfg['selection_mse_normalizer'], 'MSE normalizer'),
                   'mae': _positive(cfg['selection_mae_normalizer'], 'MAE normalizer')}
    summary = read_json(folder/'training_summary.json'); reload = read_json(folder/'reload_check.json')
    payload = torch.load(folder/'checkpoint.pt', map_location='cpu', weights_only=True)
    checkpoint_hash = sha256(folder/'checkpoint.pt')
    for recorded in (summary, reload): _same(recorded['checkpoint_sha256'], checkpoint_hash, 'Training checkpoint hash')
    _same(payload['training_config'], cfg, 'Checkpoint training config')
    _same(read_json(folder/'data_manifest.json'), expected_manifest, 'Training data manifest')
    _same(payload['data_manifest'], expected_manifest, 'Checkpoint data manifest')
    _same(summary['total_steps'], cfg['steps'], 'Full training budget')
    for key in ('basis', 'encoder_init', 'readout_mode', 'base_mode'):
        _same(payload['model_config'][key], cfg[key], 'Actual trained model '+key)
    for recorded in (summary, payload):
        _same(recorded['selection_metric'], METRIC, 'Recorded selection metric')
        _same(recorded['selection_normalizers'], normalizers, 'Recorded fixed normalizers')
        _same(recorded['training_loss'], cfg['training_loss'], 'Recorded training loss')
    if not (reload.get('passed') is True and reload.get('max_abs_diff') == reload.get('rtol') == reload.get('atol') == 0):
        raise ValueError('Training independent checkpoint reload is not exact')
    if 'val' not in str(reload.get('verified_on', '')): raise ValueError('Training reload must concern validation')
    with (folder/'train_log.csv').open(newline='', encoding='utf-8') as stream: rows = list(csv.DictReader(stream))
    _same([int(row['step']) for row in rows], list(range(1, cfg['steps']+1)), 'Contiguous full training log')
    if any(not math.isfinite(float(row[key])) for row in rows for key in ('train_loss', 'train_mse', 'grad_norm')):
        raise ValueError('Nonfinite training loss/gradient')
    expected_steps = {s for s in range(1, cfg['steps']+1) if s == 1 or s % cfg.get('validate_every', 50) == 0 or s == cfg['steps']}
    columns = ('val_mse', 'val_selection_mse', 'val_standardized_mse', 'val_standardized_mae', 'val_selection_score')
    for key in columns:
        _same({int(row['step']) for row in rows if row.get(key)}, expected_steps, 'Complete validation log '+key)
    validation = [row for row in rows if row.get('val_selection_score')]
    for row in validation:
        values = {key: float(row[key]) for key in columns}
        if any(not math.isfinite(value) or value < 0 for value in values.values()): raise ValueError('Invalid validation metric')
        _close(values['val_selection_mse'], values['val_standardized_mse'], 'Legacy MSE field semantics')
        score = max(values['val_standardized_mse']/normalizers['mse'], values['val_standardized_mae']/normalizers['mae'])
        _close(values['val_selection_score'], score, 'Logged minimax score')
    best = min(validation, key=lambda row: (float(row['val_selection_score']), int(row['step'])))
    for recorded in (summary, payload):
        _same(recorded['best_step'], int(best['step']), 'Earliest validation-minimax checkpoint')
        _close(recorded['best_val_selection_score'], float(best['val_selection_score']), 'Best minimax score')
        _close(recorded['best_val_selection_mse'], float(best['val_standardized_mse']), 'Selected-step unclipped MSE')
        for key in ('val_standardized_mse', 'val_standardized_mae'):
            _close(recorded[key], float(best[key]), 'Selected-step '+key)
    _close(payload['val_selection_score'], float(best['val_selection_score']), 'Checkpoint minimax score')
    _close(payload['val_selection_mse'], float(best['val_standardized_mse']), 'Checkpoint unclipped MSE')
    _close(payload['val_mse'], float(best['val_mse']), 'Checkpoint bounded MSE')
    _close(summary['best_val_mse_model_scale'], float(best['val_mse']), 'Summary bounded MSE')
    _same(reload['best_step'], int(best['step']), 'Reload selected checkpoint step')
    cuts = expected_manifest['boundaries']
    _same(reload.get('predictions_checked'), cuts[2]-cuts[1]-cfg['horizon'], 'Reload full-validation coverage')
    return {'config': cfg, 'summary': summary, 'data_manifest': expected_manifest, 'checkpoint_sha256': checkpoint_hash,
            'files_sha256': _files(folder)}


def training_row(task, index, seed, folder, cfg):
    evidence = validate_training(folder, cfg, task['data_manifest'])
    summary = evidence['summary']
    return {'dataset': task['dataset'], 'horizon': 4, 'seed': seed, 'candidate_index': index, **CANDIDATES[index],
            'validation_mse': summary['val_standardized_mse'], 'validation_mae': summary['val_standardized_mae'],
            'checkpoint_selection_score': summary['best_val_selection_score'], 'best_step': summary['best_step'],
            'checkpoint': str(Path(folder)/'checkpoint.pt'), 'checkpoint_sha256': evidence['checkpoint_sha256'],
            'files_sha256': evidence['files_sha256'], 'steps': cfg['steps'], 'suite_role': 'development',
            'test_predictions_performed': False}


def select_candidates(rows):
    if len(rows) != 4 or [row['candidate_index'] for row in rows] != list(range(4)):
        raise ValueError('Exactly four candidates in declared order are required')
    for row in rows:
        for key in ('validation_mse', 'validation_mae'):
            value = row[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError('Validation metrics must be finite and nonnegative')
    control = rows[0]
    denominators = {key: _positive(control['validation_'+key], 'New control '+key) for key in ('mse', 'mae')}
    candidates = []
    for row in rows:
        ratios = {key: row['validation_'+key]/denominators[key] for key in ('mse', 'mae')}
        if not all(math.isfinite(value) for value in ratios.values()): raise ValueError('Nonfinite candidate ratio')
        pareto = not any(other['validation_mse'] <= row['validation_mse'] and other['validation_mae'] <= row['validation_mae']
                         and (other['validation_mse'] < row['validation_mse'] or other['validation_mae'] < row['validation_mae']) for other in rows)
        candidates.append({**row, 'mse_ratio_to_new_control': ratios['mse'], 'mae_ratio_to_new_control': ratios['mae'],
                           'max_ratio_to_new_control': max(ratios.values()), 'both_not_worse_than_control': all(value <= 1 for value in ratios.values()),
                           'pareto_efficient': pareto})
    feasible = [row for row in candidates if row['both_not_worse_than_control']]
    winner = min(feasible, key=lambda row: (row['max_ratio_to_new_control'], row['candidate_index']))
    return {'candidates': candidates, 'winner': winner, 'new_control_denominators': denominators,
            'selection_split': 'validation only', 'candidate_rule': 'Both metrics nonworse than candidate0, then minimum max relative MSE/MAE; exact ties use declared candidate index.',
            'retained_control': winner['candidate_index'] == 0}


def train_design(design, output):
    output = Path(output)
    for task in design['tasks']:
        root = output/task['dataset']; normalizer_folder = root/'source_validation'
        sealed = (root/'selection.json').exists() or (output/'training_complete.json').exists()
        if sealed and not (normalizer_folder/'normalizers.json').is_file():
            raise ValueError('Previously selected normalizers are missing; do not silently recompute')
        completed_job(normalizer_folder, 'normalizers.json', lambda t=task, f=normalizer_folder: compute_normalizer(t, f),
                      validator=lambda t=task, f=normalizer_folder: validate_normalizer(t, f))
        normalizers = validate_normalizer(task, normalizer_folder)['selection_normalizers']
        if sealed:
            for index in range(4):
                validate_training(candidate_folder(output, task, index), candidate_config(task, index, normalizers), task['data_manifest'])
        for index in range(4):
            cfg = candidate_config(task, index, normalizers); folder = candidate_folder(output, task, index)
            completed_job(folder, 'training_summary.json', lambda c=cfg, f=folder: train(dict(c), f),
                          validator=lambda c=cfg, f=folder, t=task: validate_training(f, c, t['data_manifest'], allow_running=True))
        rows = [training_row(task, index, SEEDS[0], candidate_folder(output, task, index), candidate_config(task, index, normalizers)) for index in range(4)]
        choice = {'dataset': task['dataset'], 'horizon': 4, 'seed': SEEDS[0], **select_candidates(rows),
                  'design_sha256': sha256(output/'study_design.json'),
                  'normalizers_sha256': sha256(normalizer_folder/'normalizers.json'), 'test_predictions_performed': False}
        immutable_json(root/'selection.json', choice)
        winner = choice['winner']['candidate_index']
        for seed in SEEDS[1:]:
            cfg = candidate_config(task, winner, normalizers, seed); folder = root/'replicates'/f'seed{seed}'/'training'
            if (output/'training_complete.json').exists(): validate_training(folder, cfg, task['data_manifest'])
            completed_job(folder, 'training_summary.json', lambda c=cfg, f=folder: train(dict(c), f),
                          validator=lambda c=cfg, f=folder, t=task: validate_training(f, c, t['data_manifest'], allow_running=True))
    return report_design(design, output)


def report_design(design, output, write=True):
    """Revalidate actual jobs; never trains or reconstructs missing outputs."""
    output = Path(output); selected = []; all_jobs = []; choices = []; normalizer_evidence = []
    for task in design['tasks']:
        root = output/task['dataset']; normalizer_folder = root/'source_validation'
        normalizers = validate_normalizer(task, normalizer_folder)['selection_normalizers']
        rows = [training_row(task, index, SEEDS[0], candidate_folder(output, task, index), candidate_config(task, index, normalizers)) for index in range(4)]
        expected = {'dataset': task['dataset'], 'horizon': 4, 'seed': SEEDS[0], **select_candidates(rows),
                    'design_sha256': sha256(output/'study_design.json'), 'normalizers_sha256': sha256(normalizer_folder/'normalizers.json'),
                    'test_predictions_performed': False}
        _same(read_json(root/'selection.json'), expected, 'Sealed candidate selection')
        winner = expected['winner']['candidate_index']; choices.append(expected); all_jobs.extend(rows)
        selected.append({**rows[winner], 'selection_sha256': sha256(root/'selection.json')})
        for seed in SEEDS[1:]:
            cfg = candidate_config(task, winner, normalizers, seed); folder = root/'replicates'/f'seed{seed}'/'training'
            row = training_row(task, winner, seed, folder, cfg); all_jobs.append(row)
            selected.append({**row, 'selection_sha256': sha256(root/'selection.json')})
        normalizer_evidence.append({'dataset': task['dataset'], 'folder': str(normalizer_folder),
            'files_sha256': {name: sha256(normalizer_folder/name) for name in ('normalizers.json', 'validation_predictions.npz', 'reload_check.json')}})
    if len(all_jobs) != 6*len(design['tasks']) or len({row['checkpoint'] for row in all_jobs}) != len(all_jobs):
        raise ValueError('Expected exactly six distinct training jobs per dataset')
    planned = {Path(row['checkpoint']).parent for row in all_jobs}
    actual = {path.parent for path in output.rglob('training_summary.json')}
    _same(actual, planned, 'Exact training artifact scope')
    if write: immutable_json(output/'checkpoint_registry.json', selected)
    else: _same(read_json(output/'checkpoint_registry.json'), selected, 'Actual selected checkpoint registry')
    csv_rows = [{key: value for key, value in row.items() if key != 'files_sha256'}
                for choice in choices for row in choice['candidates']]
    if write: immutable_csv(output/'candidate_validation_pareto.csv', csv_rows)
    else: _same((output/'candidate_validation_pareto.csv').read_bytes(), csv_bytes(csv_rows), 'Immutable candidate CSV')
    report = {'schema_version': 1, 'status': 'complete', 'datasets': design['datasets'],
              'training_jobs': len(all_jobs), 'initial_candidate_jobs': 4*len(design['tasks']),
              'selected_seed_replication_jobs': 2*len(design['tasks']), 'selected_checkpoints': len(selected),
              'design_sha256': sha256(output/'study_design.json'), 'registry_sha256': sha256(output/'checkpoint_registry.json'),
              'candidate_csv_sha256': sha256(output/'candidate_validation_pareto.csv'), 'all_training_jobs': all_jobs,
              'normalizer_evidence': normalizer_evidence, 'selections': choices,
              'test_predictions_performed': False, 'test_metrics_read': False,
              'scope': 'Validation development only; all six test sets were already visible in earlier research phases.'}
    if write: immutable_json(output/'training_complete.json', report)
    else: _same(read_json(output/'training_complete.json'), report, 'Complete actual training evidence')
    return report


def verify_study(root):
    """Pure read-only, fail-closed bridge for the later global test freeze.

    No training, normalizer prediction, missing-report repair, or file write.
    Source checkpoints and source/new validation evidence are revalidated.
    """
    root = Path(root).resolve(); saved = read_json(root/'study_design.json')
    design = build_design(saved['phase2_results_root'], saved['datasets'])
    _same(saved, design, 'Rebuilt immutable study design')
    report = report_design(design, root, write=False)
    jobs = [{**row, 'folder': str(Path(row['checkpoint']).parent),
             'config': read_json(Path(row['checkpoint']).parent/'config.json')}
            for row in report['all_training_jobs']]
    by_checkpoint = {row['checkpoint']: row for row in jobs}
    manifests = {task['dataset']: task['data_manifest'] for task in design['tasks']}
    selected = [{**row, 'config': by_checkpoint[row['checkpoint']]['config'],
                 'data_manifest': manifests[row['dataset']]}
                for row in read_json(root/'checkpoint_registry.json')]
    files = {str(root/name): sha256(root/name) for name in
             ('study_design.json', 'checkpoint_registry.json', 'candidate_validation_pareto.csv', 'training_complete.json')}
    files[design['protocol_path']] = design['protocol_sha256']
    for task in design['tasks']:
        files.update(task['source_evidence_sha256'])
        files.update({entry['path']: entry['sha256'] for entry in task.get('current_source_sidecars', [])})
        files[task['source_csv']] = task['source_csv_sha256']
        files[str(Path(task['training_data_root'])/f"{task['dataset']}.csv")] = task['source_csv_sha256']
        files.update({str(Path(task['source_checkpoint']).parent/name): digest
                      for name, digest in task['source_training_files_sha256'].items()})
        files[str(root/task['dataset']/'selection.json')] = sha256(root/task['dataset']/'selection.json')
    for item in report['normalizer_evidence']:
        files.update({str(Path(item['folder'])/name): digest for name, digest in item['files_sha256'].items()})
    for job in jobs:
        files.update({str(Path(job['folder'])/name): digest for name, digest in job['files_sha256'].items()})
        status = Path(job['folder'])/'job_status.json'
        if status.exists(): files[str(status)] = sha256(status)
    return {'study_root': str(root), 'design_path': str(root/'study_design.json'),
            'design_sha256': sha256(root/'study_design.json'), 'datasets': design['datasets'],
            'dataset': design['datasets'][0] if len(design['datasets']) == 1 else None,
            'design': design, 'report': report, 'training_jobs': jobs,
            'selected_checkpoints': selected, 'files_sha256': files,
            'normalizer_evidence': report['normalizer_evidence'],
            'selections': report['selections'],
            'selection': report['selections'][0] if len(report['selections']) == 1 else None,
            'test_predictions_performed': False}


def run(phase2_results, output, datasets=DATASETS, stage='train'):
    if stage not in {'plan', 'train', 'report'}: raise ValueError('Only plan/train/report are supported; testing is a separate frozen stage')
    project = assert_dataset_import(); phase2_results = Path(phase2_results).resolve(); output = Path(output).resolve()
    if output == project or output.is_relative_to(phase2_results.parent) or phase2_results.parent.is_relative_to(output):
        raise ValueError('Output must be isolated from the frozen phase-2 repository and project roots')
    design = build_design(phase2_results, datasets)
    if stage == 'report' and not (output/'study_design.json').is_file():
        raise ValueError('Report requires an existing immutable study design')
    output.mkdir(parents=True, exist_ok=True); path = output/'study_design.json'
    if not path.exists() and any(output.iterdir()): raise ValueError('Nonempty output has no immutable design; preserve it')
    immutable_json(path, design)
    if stage == 'plan': return design
    return train_design(design, output) if stage == 'train' else report_design(design, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase2-results', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--stage', choices=['plan', 'train', 'report'], default='train')
    args = parser.parse_args(); result = run(args.phase2_results, args.output, args.datasets, args.stage)
    print(json.dumps({'status': result.get('status', 'planned'), 'datasets': result['datasets'],
                      'training_jobs': result.get('training_jobs'), 'test_predictions_performed': False}, ensure_ascii=False))
