"""Phase-four paired-arm training and validation-only gain calibration.

Every dataset trains both arms for all three new seeds. Only the first seed
selects a primary arm and fits each arm's gains; repetitions inherit both
decisions. This entry never produces test predictions or reads test scores.
"""
from __future__ import annotations
import argparse
import copy
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import sys
import numpy as np
import torch
import rememtree
from rememtree.data import load_dataset, Scaler
from rememtree.train import train, checkpoint_load, dense_predict, require_observed_heldout
from rememtree.utils import sha256, save_json, environment

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_dataset_refinement as previous
from run_suite import read_json, completed_job

DATASETS = previous.DATASETS
SEEDS = (20261130, 20261201, 20261202)
SOURCE_SEEDS = previous.SEEDS
ARMS = ('control', 'refined')
METRIC = previous.METRIC
TRAIN_FILES = previous.TRAIN_FILES
CHILD_FILES = ('checkpoint.pt', 'calibration.json', 'validation_predictions.npz', 'reload_check.json')
CODE_FILES = ('scripts/run_calibration_study.py', 'scripts/run_dataset_refinement.py', 'scripts/run_suite.py',
              'src/rememtree/__init__.py', 'src/rememtree/model.py', 'src/rememtree/train.py',
              'src/rememtree/calibration.py', 'src/rememtree/data.py', 'src/rememtree/tree.py',
              'src/rememtree/utils.py', 'src/rememtree/artifact_paths.py')
PROTOCOL = 'docs/CALIBRATION_PROTOCOL.md'
same, close, immutable_json = previous._same, previous._close, previous.immutable_json


def assert_import():
    root = Path(__file__).resolve().parents[1]
    if Path(rememtree.__file__).resolve().parent != root/'src/rememtree':
        raise RuntimeError('Wrong package: set PYTHONPATH to this calibration checkout/src')
    return root


def fit_child(parent, output, fixed_gains=None, gain_source=None):
    from rememtree.calibration import calibrate_checkpoint
    return calibrate_checkpoint(parent, output, fixed_gains=fixed_gains, gain_source=gain_source)


def verify_child(folder):
    from rememtree.calibration import verify_calibration_artifact
    return verify_calibration_artifact(folder)


def source_path(recorded, recorded_project, actual_project):
    """Map one explicit recorded project root; never guess by basename."""
    windows = bool(PureWindowsPath(str(recorded_project)).drive)
    cls = PureWindowsPath if windows else PurePosixPath
    path, prefix = cls(str(recorded)), cls(str(recorded_project))
    try: relative = path.relative_to(prefix)
    except ValueError as error: raise ValueError('Source path escapes its recorded project') from error
    if '..' in relative.parts: raise ValueError('Parent traversal in recorded source path')
    result = Path(actual_project).joinpath(*relative.parts).resolve()
    if not result.is_relative_to(Path(actual_project).resolve()): raise ValueError('Source link escapes explicit project mapping')
    return result


def reference_plan(selection_path, evidence_root):
    selection_path, evidence_root = Path(selection_path).resolve(), Path(evidence_root).resolve()
    selected = read_json(selection_path)
    root = evidence_root/'reference_window_probe_v1'
    complete, design = read_json(root/'complete.json'), read_json(root/'design.json')
    same(sha256(root/'complete.json'), selected['source_complete_sha256'], 'Reference probe completion hash')
    same(sha256(root/'design.json'), selected['source_design_sha256'], 'Reference probe design hash')
    same(complete['design_sha256'], selected['source_design_sha256'], 'Probe completion/design binding')
    if complete.get('status') != 'complete' or complete.get('candidate_count') != 270 or complete.get('reused') != 72:
        raise ValueError('Expected the complete declared 270-point reference probe')
    if any(complete.get(key) is not False for key in ('test_predictions_performed', 'test_metrics_read', 'neural_training_performed')):
        raise ValueError('Reference probe must use training/validation only')
    same([r['dataset'] for r in selected['candidates']], list(DATASETS), 'Complete ordered reference selection')
    files = {str(selection_path): sha256(selection_path), str(root/'complete.json'): sha256(root/'complete.json')}
    for name, digest in complete['output_files_sha256'].items():
        path = (root/name).resolve()
        if not path.is_relative_to(root): raise ValueError('Unsafe probe inventory path')
        same(sha256(path), digest, 'Reference evidence inventory'); files[str(path)] = digest
    choices = {}
    for row, summary, task in zip(selected['candidates'], complete['summaries'], design['tasks'], strict=True):
        dataset = row['dataset']; same(summary['dataset'], dataset, 'Probe summary dataset')
        same(task['dataset'], dataset, 'Probe design dataset')
        relative = PureWindowsPath(row['source_report']).parts
        if relative[:2] != ('work', 'phase4_diagnosis') or '..' in relative:
            raise ValueError('Expected explicitly imported work/phase4_diagnosis evidence prefix')
        report = evidence_root.joinpath(*relative[2:]).resolve()
        if not report.is_relative_to(evidence_root): raise ValueError('Probe source report escapes evidence root')
        same(sha256(report), row['source_report_sha256'], 'Selected probe report hash')
        same(read_json(report), summary, 'Probe complete/report equality')
        winner = summary['descriptive_winner']
        candidates = summary['all_candidates']
        if len(candidates) != 45: raise ValueError('Missing probe candidates')
        feasible = [r for r in candidates if r['validation_mse'] <= summary['control']['validation_mse']
                    and r['validation_mae'] <= summary['control']['validation_mae']]
        rebuilt = min(feasible, key=lambda r: (max(r['validation_mse']/summary['control']['validation_mse'],
                         r['validation_mae']/summary['control']['validation_mae']), not r['is_original_tuple'],
                         r['lookback'], -r['ridge'], r['prior_strength'], r['candidate_index']))
        same(winner, rebuilt, 'Rebuilt reference winner')
        for key in ('lookback', 'ridge'): same(row[key], winner[key], 'Selected reference '+key)
        same(row['persistence_prior_strength'], winner['prior_strength'], 'Selected prior strength')
        same(row['source_candidate_index'], winner['candidate_index'], 'Selected probe index')
        choices[dataset] = {'lookback': row['lookback'], 'ridge': row['ridge'],
                            'prior_strength': row['persistence_prior_strength'],
                            'probe_numerical_manifest': task['numerical_manifest']}
    return choices, files


def source_task(dataset, phase3_results, data_root, choice):
    root = Path(phase3_results)/'dataset_refinement'/dataset
    design = read_json(root/'study_design.json'); complete = read_json(root/'training_complete.json')
    registry = read_json(root/'checkpoint_registry.json'); selection = read_json(root/dataset/'selection.json')
    same(design['datasets'], [dataset], 'Phase-three study scope')
    same(design['seeds'], list(SOURCE_SEEDS), 'Phase-three seed scope')
    same(design['candidate_order'], list(previous.CANDIDATES), 'Phase-three candidate order')
    same(complete['status'], 'complete', 'Phase-three source completion')
    same(complete['training_jobs'], 6, 'Complete phase-three source trainings')
    same(complete['selected_checkpoints'], 3, 'Phase-three selected count')
    for name, key in [('study_design.json', 'design_sha256'), ('checkpoint_registry.json', 'registry_sha256'),
                      ('candidate_validation_pareto.csv', 'candidate_csv_sha256')]:
        same(sha256(root/name), complete[key], 'Phase-three '+key)
    same(complete['selections'], [selection], 'Source selection report')
    same(selection['design_sha256'], sha256(root/'study_design.json'), 'Source selection/design binding')
    first_rows = sorted((r for r in complete['all_training_jobs'] if r['seed'] == SOURCE_SEEDS[0]), key=lambda r: r['candidate_index'])
    rebuilt = previous.select_candidates(first_rows)
    for key in rebuilt: same(selection[key], rebuilt[key], 'Rebuilt phase-three choice '+key)
    winner = selection['winner']['candidate_index']
    same([r['seed'] for r in registry], list(SOURCE_SEEDS), 'Source registry seed order')
    if any(r['candidate_index'] != winner for r in registry): raise ValueError('Source repetition changed the selected mechanism')
    saved_manifest = design['tasks'][0]['data_manifest']; files = {}
    source_rows = {}
    for row in complete['all_training_jobs']:
        checkpoint = source_path(row['checkpoint'], design['project_root'], Path(phase3_results).parent)
        folder = checkpoint.parent; cfg = read_json(folder/'config.json')
        evidence = previous.validate_training(folder, cfg, saved_manifest)
        same(evidence['checkpoint_sha256'], row['checkpoint_sha256'], 'Source checkpoint identity')
        same(evidence['files_sha256'], row['files_sha256'], 'Complete source training file identities')
        same(cfg['dataset'], dataset, 'Source training dataset'); same(cfg['horizon'], 4, 'Source horizon')
        same(cfg['seed'], row['seed'], 'Source training seed')
        for field, key in (('validation_mse', 'val_standardized_mse'), ('validation_mae', 'val_standardized_mae'),
                           ('checkpoint_selection_score', 'val_selection_score'), ('best_step', 'best_step')):
            same(row[field], evidence['summary'][key], 'Source recorded training metric '+field)
        for key, value in previous.CANDIDATES[row['candidate_index']].items(): same(cfg[key], value, 'Source mechanism '+key)
        source_rows[row['checkpoint']] = (folder, cfg)
        files.update({str(folder/name): digest for name, digest in row['files_sha256'].items()})
    if len(source_rows) != 6: raise ValueError('Expected six distinct phase-three source weights')
    for record in registry:
        matches = [r for r in complete['all_training_jobs'] if r['checkpoint'] == record['checkpoint']]
        if len(matches) != 1: raise ValueError('Source registry references an untrained checkpoint')
        for key, value in matches[0].items(): same(record[key], value, 'Source registry/training '+key)
        same(record['selection_sha256'], sha256(root/dataset/'selection.json'), 'Source selected registry identity')
    folder, cfg = source_rows[registry[0]['checkpoint']]
    same(cfg['steps'], 1000 if dataset == 'etth2' else 300, 'Inherited complete budget')
    same(cfg['basis'], 'complete', 'Inherited complete basis')
    same(cfg['encoder_init'], 'unit_norm', 'Inherited encoder'); same(cfg['readout_mode'], 'directional', 'Inherited readout')
    scaler = Scaler.from_dict(saved_manifest['scaler'])
    segments, _, current = load_dataset(dataset, data_root, cfg['lookback'], 4, cfg['clip'], cfg.get('max_channels'), cfg.get('split', 'ratio'), scaler)
    require_observed_heldout(segments['val'])
    differences = previous.compare_source_and_training_manifests(saved_manifest, current)
    for key in ('sha256', 'scaler', 'columns', 'boundaries', 'p'):
        same(choice['probe_numerical_manifest'][key], saved_manifest[key], 'Reference probe/source '+key)
    refined = copy.deepcopy(cfg); refined.update(lookback=choice['lookback'], ridge=choice['ridge'])
    strength = choice['prior_strength']; refined.pop('reference_prior_strength', None)
    if strength == 0: refined['base_mode'] = 'level'
    elif strength == 1: refined['base_mode'] = 'persistence_delta'
    elif isinstance(strength, (int, float)) and not isinstance(strength, bool) and 0 < strength < 1:
        refined.update(base_mode='persistence_prior', reference_prior_strength=float(strength))
    else: raise ValueError('Invalid selected reference prior strength')
    _, _, refined_manifest = load_dataset(dataset, data_root, refined['lookback'], 4, cfg['clip'], cfg.get('max_channels'), cfg.get('split', 'ratio'), scaler)
    expected_refined = copy.deepcopy(current); expected_refined['lookback'] = refined['lookback']
    same(refined_manifest, expected_refined, 'Only reference window changes the data manifest')
    configs = {}
    for arm, candidate in zip(ARMS, (cfg, refined), strict=True):
        candidate = copy.deepcopy(candidate)
        candidate.update(data_root=str(Path(data_root).resolve()), device='cpu', debug=True, threads=1,
                         suite_role='development', selection_metric=METRIC)
        for key in ('seed', 'selection_mse_normalizer', 'selection_mae_normalizer'): candidate.pop(key, None)
        configs[arm] = candidate
    for name in ('study_design.json', 'training_complete.json', 'checkpoint_registry.json', 'candidate_validation_pareto.csv', f'{dataset}/selection.json'):
        files[str(root/name)] = sha256(root/name)
    for item in complete['normalizer_evidence']:
        same(item['dataset'], dataset, 'Source normalizer dataset')
        normalizer_folder = source_path(item['folder'], design['project_root'], Path(phase3_results).parent)
        for name, digest in item['files_sha256'].items():
            same(sha256(normalizer_folder/name), digest, 'Source normalizer evidence')
            files[str(normalizer_folder/name)] = digest
        same(sha256(normalizer_folder/'normalizers.json'), selection['normalizers_sha256'], 'Source selection normalizer binding')
    csv = Path(data_root)/f'{dataset}.csv'; same(sha256(csv), current['sha256'], 'Actual training CSV')
    files[str(csv)] = sha256(csv)
    sidecar = csv.with_suffix('.source.json')
    if sidecar.exists(): files[str(sidecar)] = sha256(sidecar)
    return {'dataset': dataset, 'source_checkpoint': str(folder/'checkpoint.pt'),
            'source_checkpoint_sha256': sha256(folder/'checkpoint.pt'), 'source_training_config': cfg,
            'source_data_manifest': saved_manifest, 'manifest_provenance_differences': differences,
            'data_manifests': {'control': current, 'refined': refined_manifest}, 'arm_configs': configs,
            'selected_reference': choice, 'source_files_sha256': files,
            'source_validation_metrics': {'mse': registry[0]['validation_mse'], 'mae': registry[0]['validation_mae']}}


def build_design(phase3_results, data_root, selection_path, evidence_root, datasets=DATASETS):
    project = assert_import(); datasets = list(datasets)
    if not datasets or len(set(datasets)) != len(datasets) or any(d not in DATASETS for d in datasets):
        raise ValueError('Datasets must be a nonempty unique subset of the fixed six tasks')
    choices, files = reference_plan(selection_path, evidence_root)
    tasks = [source_task(d, Path(phase3_results).resolve(), Path(data_root).resolve(), choices[d]) for d in datasets]
    return {'schema_version': 1, 'study': 'reference_refinement_and_fixed_directional_gain_v1', 'datasets': datasets,
            'seeds': list(SEEDS), 'arms': list(ARMS), 'horizon': 4, 'tasks': tasks,
            'phase3_results': str(Path(phase3_results).resolve()), 'data_root': str(Path(data_root).resolve()),
            'reference_selection': str(Path(selection_path).resolve()), 'evidence_root': str(Path(evidence_root).resolve()),
            'reference_evidence_sha256': files, 'source_hashes': {name: sha256(project/name) for name in CODE_FILES},
            'protocol_path': str(project/PROTOCOL), 'protocol_sha256': sha256(project/PROTOCOL),
            'expected_parent_trainings': 6*len(datasets), 'expected_calibrated_children': 6*len(datasets),
            'all_training_from_scratch': True, 'test_predictions_performed': False, 'test_metrics_read': False,
            'normalizer_rule': 'Two independent full-validation source checkpoint reloads; actual current MSE/MAE fixed before new training.',
            'primary_rule': 'First seed only: refined calibrated MSE and MAE both <= control calibrated, with at least one strict improvement; exact equality retains control.',
            'repetition_rule': 'Train both arms for both later seeds; each inherits its own first-seed gains. No refitting, per-seed fallback, or primary reselection.',
            'scope': 'Post-test exploratory development; all six historical tests were previously observed.'}


def source_validation(task):
    cfg = task['source_training_config']; scaler = Scaler.from_dict(task['source_data_manifest']['scaler'])
    segments, _, manifest = load_dataset(task['dataset'], task['arm_configs']['control']['data_root'], cfg['lookback'], 4,
                                        cfg['clip'], cfg.get('max_channels'), cfg.get('split', 'ratio'), scaler)
    same(manifest, task['data_manifests']['control'], 'Source validation data identity')
    require_observed_heldout(segments['val']); return segments['val'], scaler


def compute_normalizer(task, folder):
    folder = Path(folder); segment, scaler = source_validation(task)
    first, _ = checkpoint_load(task['source_checkpoint']); second, _ = checkpoint_load(task['source_checkpoint'])
    with torch.no_grad(): a, b = dense_predict(first, segment), dense_predict(second, segment)
    if not np.array_equal(a, b): raise ValueError('Source validation reloads differ')
    truth = (segment.raw[4:]-scaler.mean)/scaler.std; prediction = a*math.sqrt(truth.shape[1])
    normalizers = {'mse': float(np.mean((prediction-truth)**2)), 'mae': float(np.mean(np.abs(prediction-truth)))}
    comparison = {}
    for key in normalizers:
        comparison[key] = previous.historical_source_comparison(normalizers[key], task['source_validation_metrics'][key])
    origin = np.arange(segment.global_start, segment.global_start+segment.n_origins)
    np.savez_compressed(folder/'validation_predictions.npz', model_y_pred=a, y_pred=prediction, y_true=truth,
        raw_y_true=segment.raw[4:], origin=origin, target_index=origin+4, target_date=segment.dates[4:].astype(str))
    save_json(folder/'reload_check.json', {'passed': True, 'max_abs_diff': 0., 'rtol': 0., 'atol': 0.,
        'verified_on': 'validation only', 'predictions_checked': segment.n_origins,
        'source_checkpoint_sha256': task['source_checkpoint_sha256']})
    save_json(folder/'normalizers.json', {'dataset': task['dataset'], 'selection_normalizers': normalizers,
        'source_checkpoint_sha256': task['source_checkpoint_sha256'], 'historical_comparison': comparison,
        'predictions_sha256': sha256(folder/'validation_predictions.npz'), 'reload_sha256': sha256(folder/'reload_check.json'),
        'runtime_environment': environment(), 'test_predictions_performed': False})


def validate_normalizer(task, folder):
    folder = Path(folder); record = read_json(folder/'normalizers.json'); segment, scaler = source_validation(task)
    same(record['dataset'], task['dataset'], 'Normalizer dataset')
    same(record['source_checkpoint_sha256'], task['source_checkpoint_sha256'], 'Normalizer source weights')
    same(record['test_predictions_performed'], False, 'Normalizer no-test policy')
    same(record['predictions_sha256'], sha256(folder/'validation_predictions.npz'), 'Normalizer arrays')
    same(record['reload_sha256'], sha256(folder/'reload_check.json'), 'Normalizer reload hash')
    with np.load(folder/'validation_predictions.npz', allow_pickle=False) as values:
        truth = (segment.raw[4:]-scaler.mean)/scaler.std
        origin = np.arange(segment.global_start, segment.global_start+segment.n_origins)
        for key, expected in {'y_true': truth, 'raw_y_true': segment.raw[4:], 'origin': origin,
                              'target_index': origin+4, 'target_date': segment.dates[4:].astype(str)}.items():
            if not np.array_equal(values[key], expected): raise ValueError('Normalizer labels/time indices differ: '+key)
        prediction = values['y_pred']
        if not np.isfinite(prediction).all() or not np.array_equal(prediction, values['model_y_pred']*math.sqrt(truth.shape[1])):
            raise ValueError('Normalizer prediction scale/finite check failed')
        actual = {'mse': float(np.mean((prediction-truth)**2)), 'mae': float(np.mean(np.abs(prediction-truth)))}
    for key in actual:
        previous._positive(actual[key], 'Source normalizer '+key); close(record['selection_normalizers'][key], actual[key], 'Normalizer '+key)
        same(record['historical_comparison'][key], previous.historical_source_comparison(actual[key], task['source_validation_metrics'][key]), 'Historical compatibility record')
    same(read_json(folder/'reload_check.json'), {'passed': True, 'max_abs_diff': 0., 'rtol': 0., 'atol': 0.,
         'verified_on': 'validation only', 'predictions_checked': segment.n_origins,
         'source_checkpoint_sha256': task['source_checkpoint_sha256']}, 'Full-validation source reload')
    return record['selection_normalizers']


def training_config(task, arm, seed, normalizers):
    if arm not in ARMS or seed not in SEEDS: raise ValueError('Undeclared arm or seed')
    return {**task['arm_configs'][arm], 'seed': seed,
            'selection_mse_normalizer': normalizers['mse'], 'selection_mae_normalizer': normalizers['mae']}


def parent_folder(root, dataset, arm, seed): return Path(root)/dataset/arm/f'seed{seed}'/'training'
def child_folder(root, dataset, arm, seed): return parent_folder(root, dataset, arm, seed).parent/'calibrated/artifacts'


def job_files(folder, completion, allow_running=False):
    """Bind execution logs separately from immutable model/calibration artifacts."""
    folder = Path(folder)
    if (folder/'failure.json').exists(): raise ValueError('Failed job must remain preserved')
    status = read_json(folder/'job_status.json')
    if status.get('status') not in ({'running', 'complete'} if allow_running else {'complete'}):
        raise ValueError('Incomplete job is not valid evidence')
    same(status['completion_artifact'], completion, 'Job completion identity')
    return {name: sha256(folder/name) for name in ('job_status.json', 'stdout.log')}


def validate_parent(folder, cfg, manifest, allow_running=False):
    evidence = previous.validate_training(folder, cfg, manifest, allow_running)
    if cfg['base_mode'] == 'persistence_prior':
        strength = cfg['reference_prior_strength']; payload = torch.load(Path(folder)/'checkpoint.pt', map_location='cpu', weights_only=True)
        for record in (payload, evidence['summary']): same(record['reference_prior_strength'], strength, 'Actual trained fractional prior')
    return evidence


def child_row(task, arm, seed, root, cfg, allow_running=False):
    parent = parent_folder(root, task['dataset'], arm, seed); folder = child_folder(root, task['dataset'], arm, seed)
    trained = validate_parent(parent, cfg, task['data_manifests'][arm])
    parent_logs = job_files(parent, 'training_summary.json')
    child_logs = job_files(folder.parent, 'artifacts/calibration.json', allow_running)
    verify_child(folder); record = read_json(folder/'calibration.json')
    same(record['parent_checkpoint_sha256'], trained['checkpoint_sha256'], 'Child parent binding')
    same(Path(record['parent_checkpoint_path']).resolve(), (parent/'checkpoint.pt').resolve(), 'Child parent path')
    same(record['checkpoint_sha256'], sha256(folder/'checkpoint.pt'), 'Child checkpoint hash')
    same(record['fitted'], seed == SEEDS[0], 'Only first seed fits gains')
    if seed == SEEDS[0]: same(record['gain_source'], None, 'First-seed gain provenance')
    else:
        source = child_folder(root, task['dataset'], arm, SEEDS[0])/'calibration.json'; first = read_json(source)
        same(record['gains'], first['gains'], 'Later seed reuses its own arm gains exactly')
        same(record['gain_source']['sha256'], sha256(source), 'Fixed gain source hash')
        same(Path(record['gain_source']['path']).resolve(), source.resolve(), 'Fixed gain source arm/path')
    for key in ('validation_mse', 'validation_mae'):
        value = record[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError('Invalid calibrated validation metric')
    return {'dataset': task['dataset'], 'arm': arm, 'seed': seed, 'horizon': 4,
            'config': cfg, 'data_manifest': task['data_manifests'][arm],
            'parent_checkpoint': str(parent/'checkpoint.pt'), 'parent_checkpoint_sha256': trained['checkpoint_sha256'],
            'parent_files_sha256': trained['files_sha256'], 'checkpoint': str(folder/'checkpoint.pt'),
            'parent_job_files_sha256': parent_logs, 'calibration_job_files_sha256': child_logs,
            'checkpoint_sha256': record['checkpoint_sha256'], 'calibration_files_sha256': {name: sha256(folder/name) for name in CHILD_FILES},
            'calibration_path': str(folder/'calibration.json'), 'gains': record['gains'], 'fitted_gains': record['fitted'],
            'gain_source': record['gain_source'], 'validation_mse': record['validation_mse'], 'validation_mae': record['validation_mae']}


def select_primary(rows):
    if [r['arm'] for r in rows] != list(ARMS) or any(r['seed'] != SEEDS[0] for r in rows):
        raise ValueError('Primary selection requires first-seed control and refined in fixed order')
    control, refined = rows
    for row in rows:
        for key in ('validation_mse', 'validation_mae'):
            value = row[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError('Primary selection requires finite nonnegative validation metrics')
    nonworse = all(refined[k] <= control[k] for k in ('validation_mse', 'validation_mae'))
    strict = any(refined[k] < control[k] for k in ('validation_mse', 'validation_mae'))
    return {'primary_arm': 'refined' if nonworse and strict else 'control',
            'refined_both_nonworse': nonworse, 'refined_at_least_one_strict': strict,
            'selection_seed': SEEDS[0], 'candidates': rows, 'test_metrics_read': False}


def train_design(design, output):
    output = Path(output)
    for task in design['tasks']:
        dataset = task['dataset']; source = output/dataset/'source_validation'
        completed = (output/'training_complete.json').exists(); selected = (output/dataset/'selection.json').exists()
        if (completed or selected) and not (source/'normalizers.json').exists(): raise ValueError('Sealed source normalizers missing; do not repair')
        completed_job(source, 'normalizers.json', lambda: compute_normalizer(task, source),
                      validator=lambda: validate_normalizer(task, source))
        normalizers = validate_normalizer(task, source); first_rows = []
        for seed in SEEDS:
            for arm in ARMS:
                cfg = training_config(task, arm, seed, normalizers)
                parent = parent_folder(output, dataset, arm, seed); child = child_folder(output, dataset, arm, seed)
                if completed or (selected and seed == SEEDS[0]):
                    validate_parent(parent, cfg, task['data_manifests'][arm]); child_row(task, arm, seed, output, cfg)
                completed_job(parent, 'training_summary.json', lambda: train(cfg, parent),
                    validator=lambda: validate_parent(parent, cfg, task['data_manifests'][arm], allow_running=True))
                gain_path = None if seed == SEEDS[0] else child_folder(output, dataset, arm, SEEDS[0])/'calibration.json'
                gains = None if gain_path is None else read_json(gain_path)['gains']
                completed_job(child.parent, 'artifacts/calibration.json', lambda: fit_child(parent/'checkpoint.pt', child, gains, gain_path),
                    validator=lambda: child_row(task, arm, seed, output, cfg, allow_running=True))
                row = child_row(task, arm, seed, output, cfg)
                if seed == SEEDS[0]: first_rows.append(row)
            if seed == SEEDS[0]:
                immutable_json(output/dataset/'selection.json', {'dataset': dataset, **select_primary(first_rows),
                    'design_sha256': sha256(output/'study_design.json'), 'normalizers_sha256': sha256(source/'normalizers.json')})
    return report_design(design, output, write=True)


def report_design(design, output, write=False):
    output = Path(output); rows = []; selections = []; normalizers_evidence = []
    if list(output.rglob('failure.json')): raise ValueError('Failed job artifacts block completion; preserve the output root')
    for task in design['tasks']:
        dataset = task['dataset']; source = output/dataset/'source_validation'; normalizers = validate_normalizer(task, source)
        source_job = job_files(source, 'normalizers.json')
        task_rows = [child_row(task, arm, seed, output, training_config(task, arm, seed, normalizers)) for seed in SEEDS for arm in ARMS]
        choice = {'dataset': dataset, **select_primary(task_rows[:2]), 'design_sha256': sha256(output/'study_design.json'),
                  'normalizers_sha256': sha256(source/'normalizers.json')}
        same(read_json(output/dataset/'selection.json'), choice, 'Immutable first-seed primary selection')
        rows.extend(task_rows); selections.append(choice)
        normalizers_evidence.append({'dataset': dataset, 'folder': str(source),
            'files_sha256': {name: sha256(source/name) for name in ('normalizers.json', 'validation_predictions.npz', 'reload_check.json')},
            'job_files_sha256': source_job})
    expected = 6*len(design['tasks'])
    if len(rows) != expected or len({r['checkpoint'] for r in rows}) != expected: raise ValueError('Incomplete child scope')
    same({p.parent.resolve() for p in output.rglob('training_summary.json')},
         {Path(r['parent_checkpoint']).parent.resolve() for r in rows}, 'Exact parent training inventory')
    same({p.parent.resolve() for p in output.rglob('calibration.json')},
         {Path(r['checkpoint']).parent.resolve() for r in rows}, 'Exact child calibration inventory')
    expected_jobs = ({Path(r['parent_checkpoint']).parent.resolve() for r in rows}
                     | {Path(r['checkpoint']).parent.parent.resolve() for r in rows}
                     | {Path(item['folder']).resolve() for item in normalizers_evidence})
    same({p.parent.resolve() for p in output.rglob('job_status.json')}, expected_jobs, 'Exact completed execution inventory')
    selected = [r for choice in selections for r in rows if r['dataset'] == choice['dataset'] and r['arm'] == choice['primary_arm']]
    if write: immutable_json(output/'checkpoint_registry.json', rows); immutable_json(output/'primary_checkpoint_registry.json', selected)
    else:
        same(read_json(output/'checkpoint_registry.json'), rows, 'All child registry')
        same(read_json(output/'primary_checkpoint_registry.json'), selected, 'Primary child registry')
    report = {'status': 'complete', 'datasets': design['datasets'], 'parent_trainings': expected, 'calibrated_children': expected,
              'selected_checkpoints': len(selected), 'design_sha256': sha256(output/'study_design.json'),
              'registry_sha256': sha256(output/'checkpoint_registry.json'), 'primary_registry_sha256': sha256(output/'primary_checkpoint_registry.json'),
              'all_children': rows, 'primary_checkpoints': selected, 'selections': selections,
              'normalizer_evidence': normalizers_evidence, 'test_predictions_performed': False, 'test_metrics_read': False}
    if write: immutable_json(output/'training_complete.json', report)
    else: same(read_json(output/'training_complete.json'), report, 'Complete original training report')
    return report


def verify_study(root):
    """Pure read-only verification; no training, prediction, calibration or repair."""
    root = Path(root).resolve(); saved = read_json(root/'study_design.json')
    design = build_design(saved['phase3_results'], saved['data_root'], saved['reference_selection'], saved['evidence_root'], saved['datasets'])
    same(saved, design, 'Rebuilt immutable calibration study')
    report = report_design(design, root, write=False)
    files = dict(design['reference_evidence_sha256']); files[design['protocol_path']] = design['protocol_sha256']
    project = assert_import()
    files.update({str(project/name): digest for name, digest in design['source_hashes'].items()})
    for task in design['tasks']: files.update(task['source_files_sha256'])
    for name in ('study_design.json', 'checkpoint_registry.json', 'primary_checkpoint_registry.json', 'training_complete.json'):
        files[str(root/name)] = sha256(root/name)
    for item in report['normalizer_evidence']:
        files.update({str(Path(item['folder'])/name): digest for name, digest in item['files_sha256'].items()})
        files.update({str(Path(item['folder'])/name): digest for name, digest in item['job_files_sha256'].items()})
    for row in report['all_children']:
        files.update({str(Path(row['parent_checkpoint']).parent/name): digest for name, digest in row['parent_files_sha256'].items()})
        files.update({str(Path(row['checkpoint']).parent/name): digest for name, digest in row['calibration_files_sha256'].items()})
        files.update({str(Path(row['parent_checkpoint']).parent/name): digest for name, digest in row['parent_job_files_sha256'].items()})
        files.update({str(Path(row['checkpoint']).parent.parent/name): digest for name, digest in row['calibration_job_files_sha256'].items()})
    for dataset in design['datasets']: files[str(root/dataset/'selection.json')] = sha256(root/dataset/'selection.json')
    for path, digest in files.items(): same(sha256(path), digest, 'Verified complete evidence identity')
    return {'study_root': str(root), 'dataset': design['datasets'][0] if len(design['datasets']) == 1 else None,
            'datasets': design['datasets'], 'design': design, 'report': report, 'files_sha256': files,
            'all_children': report['all_children'], 'selected_checkpoints': report['primary_checkpoints'],
            'selections': report['selections'], 'test_predictions_performed': False}


def run(phase3_results, data_root, output, datasets=DATASETS, stage='train', reference_selection=None, evidence_root=None):
    project = assert_import(); output = Path(output).resolve(); source_project = Path(phase3_results).resolve().parent
    if stage not in {'plan', 'train', 'report'}: raise ValueError('Only plan/train/report are supported')
    if output == project or output.is_relative_to(source_project) or source_project.is_relative_to(output) or output.is_relative_to(Path(data_root).resolve()):
        raise ValueError('Output must be separate from frozen source and data directories')
    selection_path = Path(reference_selection or project/'configs/calibration_reference_selection.json').resolve()
    evidence_root = Path(evidence_root or project/'reports/phase4_diagnosis').resolve()
    design = build_design(phase3_results, data_root, selection_path, evidence_root, datasets)
    if stage == 'report' and not (output/'study_design.json').is_file(): raise ValueError('Report requires an existing study design')
    output.mkdir(parents=True, exist_ok=True); path = output/'study_design.json'
    if not path.exists() and any(output.iterdir()): raise ValueError('Nonempty output without immutable design; preserve it')
    immutable_json(path, design)
    if stage == 'plan': return design
    return train_design(design, output) if stage == 'train' else report_design(design, output, write=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase3-results', required=True); p.add_argument('--data-root', required=True); p.add_argument('--output', required=True)
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    p.add_argument('--reference-selection'); p.add_argument('--evidence-root')
    p.add_argument('--stage', choices=['plan', 'train', 'report'], default='train')
    a = p.parse_args(); result = run(a.phase3_results, a.data_root, a.output, a.datasets, a.stage, a.reference_selection, a.evidence_root)
    print(__import__('json').dumps({'status': result.get('status', 'planned'), 'datasets': result['datasets'],
          'parent_trainings': result.get('parent_trainings'), 'calibrated_children': result.get('calibrated_children'), 'test_predictions_performed': False}))
