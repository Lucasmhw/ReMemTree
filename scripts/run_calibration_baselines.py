"""Frozen, input-matched phase-four baselines; never run test prediction.

Plan after all six own studies finish. Filtered train invocations own disjoint
dataset/model folders; only an explicit report writes the complete registry.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import json
import math
from pathlib import Path
import sys

import torch
import rememtree
from rememtree import baselines
from rememtree.data import load_dataset
from rememtree.train import training_label_mask, validation_minimax_score
from rememtree.utils import sha256, save_json

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_calibration_study as own
from run_suite import read_json, completed_job

DATASETS = own.DATASETS
SEEDS = (20261130, 20261201, 20261202)
MODELS = ('DLinear', 'PatchTST', 'iTransformer', 'TSMixer', 'TimeMixer')
LEARNING_RATES = (0.0001, 0.0003, 0.001, 0.003)
METRIC = 'validation_minimax_mse_mae'
ARCHITECTURE = {'d_model': 64, 'd_ff': 128, 'e_layers': 2, 'n_heads': 4, 'dropout': .1,
                'moving_avg': 25, 'factor': 1, 'top_k': 3, 'num_kernels': 4,
                'decomp_method': 'moving_avg', 'down_sampling_method': 'avg',
                'down_sampling_layers': 3, 'down_sampling_window': 2,
                'channel_independence': 1, 'use_norm': 1}
TRAIN_FILES = ('checkpoint.pt', 'config.json', 'training_summary.json', 'data_manifest.json',
               'train_log.csv', 'reload_check.json', 'environment.json', 'upstream_source.json')
CODE_FILES = tuple(dict.fromkeys((*own.CODE_FILES, 'scripts/run_calibration_baselines.py',
    'src/rememtree/baselines.py', 'src/rememtree/evaluate_baseline.py')))
PROTOCOL = 'docs/CALIBRATION_PROTOCOL.md'
same, immutable_json = own.same, own.immutable_json


def assert_import():
    project = Path(__file__).resolve().parents[1]
    if Path(rememtree.__file__).resolve().parent != project/'src/rememtree':
        raise RuntimeError('Wrong package: set PYTHONPATH to this calibration checkout/src')
    return project


def finite(value, label, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise ValueError('Invalid finite value: '+label)
    return value


def exact_number(actual, expected, label):
    finite(actual, label)
    if actual != expected:
        raise ValueError('Exact numeric mismatch: '+label)


def mask_contract(segment):
    mask = training_label_mask(segment)
    if mask is None:
        return None
    return {'mask_alignment': 'actual observation at origin + horizon; input imputation is not a label',
        'missing_target_coordinates': int((~mask).sum()),
        'all_missing_target_vectors': int((~mask.any(-1)).sum()),
        'loss_normalization': 'mean squared error over all observed target coordinates in the batch',
        'all_missing_batch': 'differentiable zero supervised loss; explicit L2 and optimizer state can still update parameters'}


def build_plan(studies, device='cuda', tslib_root=None):
    """Independently verify six completed own studies and freeze their inputs."""
    project = assert_import(); studies = Path(studies).resolve()
    if device not in {'cpu', 'cuda'}: raise ValueError('Device must be cpu or cuda')
    upstream = Path(tslib_root or baselines.DEFAULT_TSLIB_ROOT).resolve()
    source = baselines.verify_tslib(upstream)
    source_files = {str(upstream/name): digest for name, digest in source['source_file_sha256'].items()}
    source_files[str(upstream/baselines.SOURCE_MANIFEST)] = sha256(upstream/baselines.SOURCE_MANIFEST)
    own_files, data_files, tasks = {}, {}, []
    for dataset in DATASETS:
        root = studies/dataset
        evidence = own.verify_study(root)
        same(evidence['datasets'], [dataset], 'Exactly one own dataset per explicit study root')
        same(evidence['design']['seeds'], list(SEEDS), 'Own seeds')
        same(evidence['report']['status'], 'complete', 'Own completion')
        selected = evidence['selected_checkpoints']
        same([r['seed'] for r in selected], list(SEEDS), 'Own primary selected seeds')
        if len(evidence['selections']) != 1: raise ValueError('Expected one own primary choice')
        choice = evidence['selections'][0]; arm = choice['primary_arm']
        if any(r['dataset'] != dataset or r['arm'] != arm for r in selected):
            raise ValueError('Own selected scope disagrees with primary arm')
        normalizers = read_json(root/dataset/'source_validation/normalizers.json')['selection_normalizers']
        validation_minimax_score(0., 0., normalizers)
        source_cfg = selected[0]['config']; manifest = selected[0]['data_manifest']
        for row in selected:
            same(row['data_manifest'], manifest, 'Own seed input identities')
            for key in ('lookback', 'clip', 'horizon', 'steps', 'validate_every', 'data_root', 'split', 'max_channels'):
                same(row['config'].get(key), source_cfg.get(key), 'Own seed config '+key)
            same(row['config']['selection_mse_normalizer'], normalizers['mse'], 'Fixed source MSE')
            same(row['config']['selection_mae_normalizer'], normalizers['mae'], 'Fixed source MAE')
        same(source_cfg['horizon'], 4, 'Fixed direct horizon')
        same(source_cfg['steps'], 1000 if dataset == 'etth2' else 300, 'Complete task step budget')
        if source_cfg['lookback'] < 16: raise ValueError('All five baselines require history >= 16')
        cfg = {key: source_cfg[key] for key in ('dataset', 'data_root', 'lookback', 'horizon', 'clip', 'steps', 'validate_every')}
        cfg.update(split=source_cfg.get('split', 'ratio'), max_channels=source_cfg.get('max_channels'),
            device=device, debug=True, threads=1, batch_size=256, baseline_batch_size=256,
            baseline_l2=0., eval_batch_size=128, selection_metric=METRIC,
            selection_mse_normalizer=normalizers['mse'], selection_mae_normalizer=normalizers['mae'],
            tslib_root=str(upstream), suite_role='development', **ARCHITECTURE)
        segments, _, current = load_dataset(dataset, cfg['data_root'], cfg['lookback'], 4, cfg['clip'], cfg['max_channels'], cfg['split'])
        same(current, manifest, 'Exact input/mask/scaler identity with primary own model')
        data = Path(cfg['data_root'])/f'{dataset}.csv'
        data_files[str(data.resolve())] = sha256(data)
        if data.with_suffix('.source.json').exists():
            data_files[str(data.with_suffix('.source.json').resolve())] = sha256(data.with_suffix('.source.json'))
        own_files.update(evidence['files_sha256'])
        tasks.append({'dataset': dataset, 'primary_arm': arm, 'config': cfg,
            'selection_normalizers': normalizers, 'data_manifest': manifest,
            'missing_label_training': mask_contract(segments['train']),
            'own_study_root': str(root), 'own_design_sha256': sha256(root/'study_design.json'),
            'own_complete_sha256': sha256(root/'training_complete.json'),
            'own_selection_sha256': sha256(root/dataset/'selection.json'),
            'own_selected_checkpoints': selected})
    return {'schema_version': 1, 'study': 'input_matched_minimax_baselines_v1',
        'studies': str(studies), 'datasets': list(DATASETS), 'models': list(MODELS),
        'seeds': list(SEEDS), 'learning_rates': list(LEARNING_RATES), 'tasks': tasks,
        'device': device, 'tslib_root': str(upstream), 'upstream_source': source,
        'upstream_files_sha256': source_files, 'own_files_sha256': own_files,
        'data_files_sha256': data_files, 'source_hashes': {name: sha256(project/name) for name in CODE_FILES},
        'protocol_path': str(project/PROTOCOL), 'protocol_sha256': sha256(project/PROTOCOL),
        'expected_training_jobs': 180, 'expected_selected_checkpoints': 90,
        'checkpoint_rule': 'Strict earliest minimum of fixed-source validation minimax MSE/MAE.',
        'trial_rule': 'Four ordered first-seed learning rates; strict score ties retain earliest trial. Two fixed-rate repetitions.',
        'scope': 'Exploratory continuation; all six historical test sets were previously observed.',
        'test_predictions_performed': False, 'test_metrics_read': False}


def verify_plan(plan):
    """Read-only frozen dependency and configuration checks, without prediction."""
    project = assert_import()
    for key, value in {'schema_version': 1, 'study': 'input_matched_minimax_baselines_v1',
        'datasets': list(DATASETS), 'models': list(MODELS), 'seeds': list(SEEDS),
        'learning_rates': list(LEARNING_RATES), 'expected_training_jobs': 180,
        'expected_selected_checkpoints': 90, 'test_predictions_performed': False, 'test_metrics_read': False}.items():
        same(plan[key], value, 'Plan '+key)
    same(list(plan['source_hashes']), list(CODE_FILES), 'Complete current source inventory')
    for name, digest in plan['source_hashes'].items(): same(sha256(project/name), digest, 'Current source '+name)
    same(plan['protocol_path'], str(project/PROTOCOL), 'Protocol path')
    same(sha256(project/PROTOCOL), plan['protocol_sha256'], 'Protocol identity')
    for inventory in ('own_files_sha256', 'data_files_sha256', 'upstream_files_sha256'):
        if not plan[inventory]: raise ValueError('Empty frozen dependency inventory: '+inventory)
        for path, digest in plan[inventory].items(): same(sha256(path), digest, 'Frozen dependency '+path)
    same(baselines.verify_tslib(plan['tslib_root']), plan['upstream_source'], 'Pinned official source')
    same([task['dataset'] for task in plan['tasks']], list(DATASETS), 'Task order')
    for task in plan['tasks']:
        cfg = task['config']; dataset = task['dataset']
        own_root = Path(plan['studies'])/dataset
        same(task['own_study_root'], str(own_root), 'Explicit own task root')
        for name, key in [('study_design.json', 'own_design_sha256'), ('training_complete.json', 'own_complete_sha256'),
                          (f'{dataset}/selection.json', 'own_selection_sha256')]:
            same(sha256(own_root/name), task[key], 'Own task binding '+key)
        selected = read_json(own_root/'primary_checkpoint_registry.json')
        same(selected, task['own_selected_checkpoints'], 'Saved own primary weights/gains')
        same(read_json(own_root/dataset/'selection.json')['primary_arm'], task['primary_arm'], 'Saved own arm')
        same(read_json(own_root/dataset/'source_validation/normalizers.json')['selection_normalizers'],
             task['selection_normalizers'], 'Actual fixed source scales')
        same(task['data_manifest'], selected[0]['data_manifest'], 'Primary input manifest')
        for key in ('lookback', 'horizon', 'clip', 'steps', 'validate_every', 'data_root'):
            same(cfg[key], selected[0]['config'][key], 'Matched primary input/budget '+key)
        same(cfg['split'], selected[0]['config'].get('split', 'ratio'), 'Matched split')
        same(cfg['max_channels'], selected[0]['config'].get('max_channels'), 'Matched channels')
        same(cfg['dataset'], dataset, 'Config dataset'); same(cfg['horizon'], 4, 'Config horizon')
        same(cfg['steps'], 1000 if dataset == 'etth2' else 300, 'Task steps')
        same(cfg['device'], plan['device'], 'Device binding')
        same(cfg['tslib_root'], plan['tslib_root'], 'Source binding')
        same(baselines.baseline_selection_normalizers(cfg), task['selection_normalizers'], 'Fixed scales')
        for key, value in {**ARCHITECTURE, 'selection_metric': METRIC, 'debug': True, 'threads': 1,
            'batch_size': 256, 'baseline_batch_size': 256, 'baseline_l2': 0., 'eval_batch_size': 128}.items():
            same(cfg[key], value, 'Explicit baseline setting '+key)
        if not isinstance(cfg['validate_every'], int) or isinstance(cfg['validate_every'], bool) or cfg['validate_every'] < 1:
            raise ValueError('Invalid validation frequency')
        if cfg['lookback'] < 16: raise ValueError('History below supported minimum')
        for name in MODELS: baselines.official_config(cfg, task['data_manifest']['p'], name)
    return plan


def validate_training(folder, config=None, model=None, allow_running=False,
                      expected_manifest=None, expected_missing_info=None):
    """Pure artifact/log verification: no model construction or forward passes."""
    folder = Path(folder)
    if (folder/'failure.json').exists(): raise ValueError('Failed training preserved: '+str(folder))
    status = read_json(folder/'job_status.json') if (folder/'job_status.json').exists() else None
    if status and status.get('status') not in ({'complete', 'running'} if allow_running else {'complete'}):
        raise ValueError('Incomplete training status: '+str(folder))
    for name in TRAIN_FILES:
        if not (folder/name).is_file(): raise ValueError('Incomplete training artifact: '+name)
    summary = read_json(folder/'training_summary.json'); reload = read_json(folder/'reload_check.json')
    payload = torch.load(folder/'checkpoint.pt', map_location='cpu', weights_only=True)
    baselines._validate_minimax_checkpoint(payload)
    saved = payload['training_config']; manifest = payload['data_manifest']; mc = payload['model_config']
    same(saved['selection_metric'], METRIC, 'Mandatory baseline minimax metric')
    same(saved, read_json(folder/'config.json'), 'Saved config equality')
    same(manifest, read_json(folder/'data_manifest.json'), 'Saved data equality')
    if config is not None:
        expected = {**config, 'baseline': model or config['baseline'],
                    'baseline_batch_size': int(config.get('baseline_batch_size', config.get('batch_size', 64))),
                    'baseline_l2': float(config.get('baseline_l2', 0.)),
                    'protocol': baselines.baseline_protocol(config),
                    'selection_normalizers': baselines.baseline_selection_normalizers(config)}
        same(saved, expected, 'Exact trained configuration')
    if expected_manifest is not None: same(manifest, expected_manifest, 'Own-primary manifest equality')
    name = mc['model_name']
    if name not in MODELS or model is not None and name != model: raise ValueError('Baseline model identity mismatch')
    same(saved['baseline'], name, 'Training model identity'); same(summary['model'], name, 'Summary model identity')
    expected_mc = {'model_type': 'tslib_baseline', 'model_name': name, 'p': manifest['p'],
        'lookback': saved['lookback'], 'horizon': saved['horizon'], 'upstream_commit': baselines.TSLIB_COMMIT,
        'official_config': baselines.official_config(saved, manifest['p'], name),
        'protocol': baselines.baseline_protocol(saved), 'selection_metric': METRIC,
        'selection_normalizers': baselines.baseline_selection_normalizers(saved)}
    same(mc, expected_mc, 'Exact architecture metadata')
    upstream = baselines.verify_tslib(saved['tslib_root'])
    same(payload['upstream_source'], upstream, 'Checkpoint pinned source')
    same(read_json(folder/'upstream_source.json'), upstream, 'Saved pinned source')
    same(summary['upstream_commit'], baselines.TSLIB_COMMIT, 'Summary source commit')
    same(payload['environment'], read_json(folder/'environment.json'), 'Environment provenance')
    for key in ('dataset', 'lookback', 'horizon', 'split', 'max_channels'):
        same(manifest[key], saved.get(key, 'ratio' if key == 'split' else None), 'Manifest task '+key)
    same(manifest['scaler']['clip'], saved['clip'], 'Actual input clip')
    data = Path(saved['data_root'])/f'{saved["dataset"]}.csv'
    same(sha256(data), manifest['sha256'], 'Actual data CSV identity')
    sidecar = data.with_suffix('.source.json')
    same(read_json(sidecar) if sidecar.exists() else None, manifest.get('source'), 'Dataset source sidecar')
    if not payload['state_dict'] or any(not torch.isfinite(tensor).all().item() for tensor in payload['state_dict'].values()):
        raise ValueError('Missing/nonfinite saved state')
    if payload.get('format_version') != 1 or not isinstance(payload.get('rng_torch'), torch.Tensor):
        raise ValueError('Missing saved format/RNG state')
    if not isinstance(json.loads(payload['rng_window_json']), dict) or not isinstance(payload.get('rng_cuda'), list):
        raise ValueError('Missing saved sampling/CUDA RNG provenance')
    total, every = saved['steps'], saved['validate_every']
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in (total, every)):
        raise ValueError('Invalid complete step schedule')
    same(summary['total_steps'], total, 'Complete training budget')
    with (folder/'train_log.csv').open(newline='', encoding='utf-8') as handle: rows = list(csv.DictReader(handle))
    same([int(row['step']) for row in rows], list(range(1, total+1)), 'Complete contiguous step log')
    normalizers = baselines.baseline_selection_normalizers(saved)
    expected_steps = {i for i in range(1, total+1) if i == 1 or i % every == 0 or i == total}
    columns = ('val_mse', 'val_selection_mse', 'val_standardized_mse', 'val_standardized_mae', 'val_selection_score')
    for column in columns:
        same({int(row['step']) for row in rows if row.get(column)}, expected_steps, 'Exact validation schedule '+column)
    previous_seconds = -1.
    train_origins = manifest['boundaries'][1]-manifest['boundaries'][0]-saved['horizon']
    for row in rows:
        for key in ('train_loss', 'train_mse', 'grad_norm', 'seconds', 'epoch'): finite(float(row[key]), 'Training '+key)
        exact_number(float(row['lr']), saved['lr'], 'Fixed learning rate')
        exact_number(float(row['epoch']), int(row['step'])*saved['baseline_batch_size']/train_origins, 'Presented training epochs')
        if float(row['seconds']) < previous_seconds: raise ValueError('Nonmonotone training clock')
        previous_seconds = float(row['seconds'])
        if saved['baseline_l2'] == 0: exact_number(float(row['train_loss']), float(row['train_mse']), 'Unchanged MSE training objective')
        if int(row['step']) in expected_steps:
            for key in columns: finite(float(row[key]), key)
            exact_number(float(row['val_selection_mse']), float(row['val_standardized_mse']), 'Actual selection MSE')
            score = validation_minimax_score(float(row['val_standardized_mse']), float(row['val_standardized_mae']), normalizers)
            exact_number(float(row['val_selection_score']), score, 'Scheduled checkpoint minimax score')
    selected = min((r for r in rows if int(r['step']) in expected_steps), key=lambda r: (float(r['val_selection_score']), int(r['step'])))
    step = int(selected['step']); digest = sha256(folder/'checkpoint.pt')
    for record in (summary, payload, reload): same(record['best_step'], step, 'Strict earliest checkpoint step')
    optimizer = payload.get('optimizer_state_dict', {})
    if not optimizer.get('state') or len(optimizer.get('param_groups', [])) != 1:
        raise ValueError('Missing saved optimizer state')
    same(optimizer['param_groups'][0]['lr'], saved['lr'], 'Saved optimizer learning rate')
    for state in optimizer['state'].values():
        exact_number(float(state['step']), step, 'Saved optimizer checkpoint step')
        if any(isinstance(value, torch.Tensor) and not torch.isfinite(value).all().item() for value in state.values()):
            raise ValueError('Nonfinite saved optimizer state')
    for record in (summary, payload):
        same(record['selection_metric'], METRIC, 'Saved selector')
        same(record['selection_normalizers'], normalizers, 'Saved fixed scales')
        for key, column in (('val_standardized_mse', 'val_standardized_mse'), ('val_standardized_mae', 'val_standardized_mae'),
            ('val_selection_score', 'val_selection_score'), ('best_val_selection_score', 'val_selection_score'),
            ('best_val_selection_mse', 'val_standardized_mse')):
            exact_number(record[key], float(selected[column]), 'Selected '+key)
    exact_number(payload['val_mse'], float(selected['val_mse']), 'Selected bounded MSE')
    exact_number(summary['best_val_mse_model_scale'], float(selected['val_mse']), 'Summary bounded MSE')
    same(summary['protocol'], baselines.baseline_protocol(saved), 'Summary selection provenance')
    finite(summary['training_seconds'], 'Complete training seconds')
    if summary['training_seconds'] < previous_seconds: raise ValueError('Training total excludes its final logged step')
    criterion = ('observed-coordinate MSE + explicit baseline_l2 * parameter square sum'
        if payload.get('missing_label_training') is not None
        else 'per-coordinate MSE + explicit baseline_l2 * parameter square sum')
    same(summary['criterion'], criterion, 'Original baseline supervised loss')
    for record in (summary, reload): same(record['checkpoint_sha256'], digest, 'Saved checkpoint hash')
    expected_reload = {'passed': True, 'max_abs_diff': 0., 'rtol': 0, 'atol': 0,
        'checkpoint_sha256': digest, 'verified_on': 'validation; test reload is separate',
        'best_step': step, 'upstream_commit': baselines.TSLIB_COMMIT,
        'predictions_checked': manifest['boundaries'][2]-manifest['boundaries'][1]-saved['horizon']}
    same(reload, expected_reload, 'Complete exact full-validation reload check')
    for key, value in {'training_examples_presented': total*saved['baseline_batch_size'],
        'training_input_values_presented': total*saved['baseline_batch_size']*saved['lookback']*manifest['p'],
        'baseline_l2': saved['baseline_l2'], 'evaluation_batch_size': saved.get('eval_batch_size', 128)}.items():
        same(summary[key], value, 'Training accounting '+key)
    if manifest.get('missing_label_policy') == 'mask_original_missing':
        if expected_missing_info is None:
            segments, _, current = load_dataset(saved['dataset'], saved['data_root'], saved['lookback'], saved['horizon'],
                saved['clip'], saved.get('max_channels'), saved.get('split', 'ratio'))
            same(current, manifest, 'Rebuilt masked manifest'); expected_missing_info = mask_contract(segments['train'])
        for record in (summary, payload): same(record.get('missing_label_training'), expected_missing_info, 'Unchanged missing-label rule')
    elif 'missing_label_training' in payload or 'missing_label_training' in summary:
        raise ValueError('Unexpected missing-label contract')
    files = {name: sha256(folder/name) for name in TRAIN_FILES}
    for name in ('job_status.json', 'stdout.log'):
        if (folder/name).exists(): files[name] = sha256(folder/name)
    return {'config': saved, 'model': name, 'summary': summary, 'data_manifest': manifest,
            'checkpoint_sha256': digest, 'files_sha256': files}


def training_config(task, model, seed, rate):
    if model not in MODELS or seed not in SEEDS or rate not in LEARNING_RATES:
        raise ValueError('Undeclared baseline/model/seed/rate')
    return {**task['config'], 'baseline': model, 'seed': seed, 'lr': rate}


def training_folder(root, dataset, model, seed, trial=None):
    leaf = f'trial{trial}_seed{seed}' if trial is not None else f'seed{seed}'
    return Path(root)/'training'/dataset/model/leaf


def training_row(task, model, seed, rate, folder, trial=None, allow_running=False):
    cfg = training_config(task, model, seed, rate)
    evidence = validate_training(folder, cfg, model, allow_running, task['data_manifest'], task['missing_label_training'])
    summary = evidence['summary']
    return {'dataset': task['dataset'], 'model': model, 'seed': seed, 'horizon': 4,
        'trial': trial, 'learning_rate': rate, 'primary_arm': task['primary_arm'],
        'checkpoint': str(Path(folder)/'checkpoint.pt'), 'checkpoint_sha256': evidence['checkpoint_sha256'],
        'config': evidence['config'], 'data_manifest': evidence['data_manifest'], 'files_sha256': evidence['files_sha256'],
        'validation_mse': summary['val_standardized_mse'], 'validation_mae': summary['val_standardized_mae'],
        'validation_selection_score': summary['best_val_selection_score'], 'best_step': summary['best_step']}


def selection_record(task, model, rows, design_hash):
    same([r['trial'] for r in rows], list(range(4)), 'All four ordered learning-rate candidates')
    same([r['learning_rate'] for r in rows], list(LEARNING_RATES), 'All four learning rates')
    if any(r['seed'] != SEEDS[0] or r['model'] != model or r['dataset'] != task['dataset'] for r in rows):
        raise ValueError('Trial selection identity mismatch')
    for row in rows:
        exact_number(row['validation_selection_score'], validation_minimax_score(row['validation_mse'], row['validation_mae'],
            task['selection_normalizers']), 'Trial selection score')
    winner = min(rows, key=lambda row: (row['validation_selection_score'], row['trial']))
    return {'dataset': task['dataset'], 'model': model, 'horizon': 4, 'selection_metric': METRIC,
        'selection_normalizers': task['selection_normalizers'], 'design_sha256': design_hash,
        'candidates': rows, 'winner': winner, 'test_predictions_performed': False, 'test_metrics_read': False}


@contextlib.contextmanager
def job_lease(group):
    """Reject overlapping workers; a failed lease remains diagnostic evidence."""
    group = Path(group); group.mkdir(parents=True, exist_ok=True); path = group/'worker.lock'
    with path.open('x', encoding='utf-8') as handle:
        handle.write('Exclusive dataset/model training worker; retained on failure.\n')
    yield
    path.unlink()


def train_plan(plan, output, dataset=None, model=None):
    """Execute selected job folders only; never race the global report writer."""
    output = Path(output); verify_plan(plan)
    if dataset is not None and dataset not in DATASETS: raise ValueError('Unknown dataset filter')
    if model is not None and model not in MODELS: raise ValueError('Unknown model filter')
    if (output/'training_complete.json').exists():
        verify_baseline_study(output)
        return {'status': 'already_complete', 'training_jobs': 180, 'test_predictions_performed': False}
    for task in plan['tasks']:
        if dataset is not None and task['dataset'] != dataset: continue
        for name in MODELS:
            if model is not None and name != model: continue
            group = output/'training'/task['dataset']/name; choice_path = group/'selection.json'
            with job_lease(group):
                sealed = choice_path.exists(); rows = []
                for trial, rate in enumerate(LEARNING_RATES):
                    folder = training_folder(output, task['dataset'], name, SEEDS[0], trial)
                    cfg = training_config(task, name, SEEDS[0], rate)
                    if sealed: training_row(task, name, SEEDS[0], rate, folder, trial)
                    completed_job(folder, 'training_summary.json', lambda: baselines.train_baseline(cfg, folder),
                        validator=lambda: validate_training(folder, cfg, name, True, task['data_manifest'], task['missing_label_training']))
                    rows.append(training_row(task, name, SEEDS[0], rate, folder, trial))
                choice = selection_record(task, name, rows, sha256(output/'study_design.json'))
                immutable_json(choice_path, choice); rate = choice['winner']['learning_rate']
                for seed in SEEDS[1:]:
                    folder = training_folder(output, task['dataset'], name, seed); cfg = training_config(task, name, seed, rate)
                    completed_job(folder, 'training_summary.json', lambda: baselines.train_baseline(cfg, folder),
                        validator=lambda: validate_training(folder, cfg, name, True, task['data_manifest'], task['missing_label_training']))
                    training_row(task, name, seed, rate, folder)
    return {'status': 'requested_jobs_complete', 'dataset_filter': dataset, 'model_filter': model,
            'global_completion_claimed': False, 'test_predictions_performed': False}


def report_plan(plan, output, write=False):
    output = Path(output)
    # Any previous global report artifact seals reporting. Missing or corrupted
    # siblings are an incomplete attempt to preserve, never a request to repair.
    if write and any((output/name).exists() for name in (
            'checkpoint_registry.json', 'all_training_jobs.json', 'training_complete.json')):
        return report_plan(plan, output, write=False)
    all_rows = []; selected = []; selections = []; expected_folders = set()
    for task in plan['tasks']:
        for model in MODELS:
            rows = []
            for trial, rate in enumerate(LEARNING_RATES):
                folder = training_folder(output, task['dataset'], model, SEEDS[0], trial)
                expected_folders.add(folder.resolve()); rows.append(training_row(task, model, SEEDS[0], rate, folder, trial))
            choice = selection_record(task, model, rows, sha256(output/'study_design.json'))
            same(read_json(output/'training'/task['dataset']/model/'selection.json'), choice, 'Frozen learning-rate selection')
            selections.append(choice); selected.append(choice['winner']); all_rows.extend(rows)
            for seed in SEEDS[1:]:
                folder = training_folder(output, task['dataset'], model, seed); expected_folders.add(folder.resolve())
                row = training_row(task, model, seed, choice['winner']['learning_rate'], folder)
                all_rows.append(row); selected.append(row)
    same(len(all_rows), 180, 'All complete baseline trainings'); same(len(selected), 90, 'All selected baselines')
    same({p.resolve() for p in (output/'training').glob('*/*/*') if p.is_dir()}, expected_folders, 'Exact training folder inventory')
    same({p.parent.resolve() for p in output.rglob('training_summary.json')}, expected_folders, 'Exact completed training inventory')
    if list(output.rglob('failure.json')): raise ValueError('Retained failed baseline artifacts block completion')
    if list(output.rglob('worker.lock')): raise ValueError('Active or failed worker lease blocks completion')
    for folder in expected_folders:
        same(read_json(folder/'job_status.json')['status'], 'complete', 'Final completed job status')
    registry = output/'checkpoint_registry.json'; all_path = output/'all_training_jobs.json'
    if write:
        immutable_json(registry, selected); immutable_json(all_path, all_rows)
    else:
        same(read_json(registry), selected, 'Selected checkpoint registry'); same(read_json(all_path), all_rows, 'Complete training registry')
    report = {'status': 'complete', 'training_jobs': 180, 'selected_checkpoints': 90,
        'datasets': list(DATASETS), 'models': list(MODELS), 'seeds': list(SEEDS),
        'design_sha256': sha256(output/'study_design.json'), 'registry_sha256': sha256(registry),
        'all_training_sha256': sha256(all_path), 'selections': selections,
        'test_predictions_performed': False, 'test_metrics_read': False}
    if write: immutable_json(output/'training_complete.json', report)
    else: same(read_json(output/'training_complete.json'), report, 'Complete baseline report')
    return report, all_rows, selected


def verify_baseline_study(root):
    """Pure full verification for global freeze; no writing or model forwards."""
    root = Path(root).resolve(); plan = read_json(root/'study_design.json')
    rebuilt = build_plan(plan['studies'], plan['device'], plan['tslib_root'])
    same(plan, rebuilt, 'Independently rebuilt immutable baseline plan'); verify_plan(plan)
    report, rows, selected = report_plan(plan, root, write=False)
    files = {**plan['own_files_sha256'], **plan['data_files_sha256'], **plan['upstream_files_sha256']}
    project = assert_import(); files.update({str(project/name): digest for name, digest in plan['source_hashes'].items()})
    files[plan['protocol_path']] = plan['protocol_sha256']
    for name in ('study_design.json', 'checkpoint_registry.json', 'all_training_jobs.json', 'training_complete.json'):
        files[str(root/name)] = sha256(root/name)
    for row in rows:
        files.update({str(Path(row['checkpoint']).parent/name): digest for name, digest in row['files_sha256'].items()})
    for dataset in DATASETS:
        for model in MODELS:
            path = root/'training'/dataset/model/'selection.json'; files[str(path)] = sha256(path)
    return {'study_root': str(root), 'design': plan, 'report': report, 'training_jobs': 180,
        'selected_count': 90, 'all_training_jobs': rows, 'selected_checkpoints': selected,
        'files_sha256': files, 'test_predictions_performed': False, 'test_metrics_read': False}


def run(studies, output, stage='train', device='cuda', dataset=None, model=None, tslib_root=None):
    if stage not in {'plan', 'train', 'report'}: raise ValueError('Only plan/train/report stages are allowed')
    project = assert_import(); studies = Path(studies).resolve(); output = Path(output).resolve()
    if output == project or output.is_relative_to(studies) or studies.is_relative_to(output):
        raise ValueError('Baseline output must be separate from own studies')
    path = output/'study_design.json'
    if not path.exists():
        if stage != 'plan': raise ValueError('Create the immutable plan before train/report')
        if output.exists() and any(output.iterdir()): raise ValueError('Preserve nonempty output without a design')
        plan = build_plan(studies, device, tslib_root)
        if any(output.is_relative_to(Path(task['config']['data_root']).resolve()) or
               Path(task['config']['data_root']).resolve().is_relative_to(output) for task in plan['tasks']):
            raise ValueError('Baseline output must be separate from data')
        output.mkdir(parents=True, exist_ok=True); immutable_json(path, plan)
    else:
        plan = read_json(path); same(plan['studies'], str(studies), 'Own studies root')
        same(plan['device'], device, 'Frozen device')
        if tslib_root is not None: same(plan['tslib_root'], str(Path(tslib_root).resolve()), 'Frozen source root')
        verify_plan(plan)
    if stage == 'plan': return plan
    if stage == 'train': return train_plan(plan, output, dataset, model)
    if dataset is not None or model is not None: raise ValueError('Final report cannot narrow the registered scope')
    return report_plan(plan, output, write=True)[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studies', required=True); parser.add_argument('--output', required=True)
    parser.add_argument('--stage', choices=['plan', 'train', 'report'], default='train')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda'); parser.add_argument('--tslib-root')
    parser.add_argument('--dataset', choices=DATASETS); parser.add_argument('--model', choices=MODELS)
    args = parser.parse_args()
    result = run(args.studies, args.output, args.stage, args.device, args.dataset, args.model, args.tslib_root)
    print(json.dumps({'status': result.get('status', 'planned'), 'training_jobs': result.get('training_jobs'),
                      'test_predictions_performed': False}))
