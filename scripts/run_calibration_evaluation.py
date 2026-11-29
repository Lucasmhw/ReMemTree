"""Freeze every phase-four training/calibration before any new test prediction.

The six previously seen tasks are development evidence, not confirmation.
This entry neither trains nor selects using test scores. Both arms and every
baseline remain in the fixed inventory, including unfavorable outcomes.
"""
from __future__ import annotations
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_calibration_study as study
from run_suite import read_json, completed_job
from verify_artifacts import verify_evaluation
from rememtree.evaluate import evaluate
from rememtree.evaluate_baseline import evaluate_baseline
from rememtree.utils import sha256

DATASETS, SEEDS = study.DATASETS, study.SEEDS
BASELINES = ('DLinear', 'PatchTST', 'iTransformer', 'TSMixer', 'TimeMixer')
VARIANTS = ('full', 'calibrated', 'base')
SCOPE = 'Continued development on six previously observed test sets; not independent confirmation or a SOTA claim.'


def require(condition, message):
    if not condition: raise ValueError(message)


def source_files(project):
    return {p.relative_to(project).as_posix(): sha256(p)
            for directory in ('src', 'scripts', 'configs', 'tests')
            for p in sorted((project/directory).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in {'.py', '.yaml', '.yml', '.json'}}


def add_evidence(target, sources):
    for path, digest in sources.items():
        key = str(Path(path).resolve())
        require(key not in target or target[key] == digest, 'Conflicting shared evidence hashes')
        require(sha256(key) == digest, 'Evidence changed: '+key)
        target[key] = digest


def own_evidence(studies):
    evidence, children, files = [], [], {}
    for dataset in DATASETS:
        item = study.verify_study(Path(studies)/dataset)
        require(item['dataset'] == dataset and item['datasets'] == [dataset], 'One declared own study per dataset')
        require(item['test_predictions_performed'] is False, 'Own study used test predictions')
        rows = item['all_children']
        require(len(rows) == 6 and {(r['arm'], r['seed']) for r in rows} ==
                {(a, s) for a in study.ARMS for s in SEEDS}, 'Both arms must complete every seed')
        require(len(item['selections']) == 1, 'One primary selection per task')
        selection = item['selections'][0]
        require(selection['primary_arm'] in study.ARMS, 'Invalid primary arm')
        require(len(item['selected_checkpoints']) == 3 and
                {r['seed'] for r in item['selected_checkpoints']} == set(SEEDS), 'Missing primary repetitions')
        for row in rows:
            cfg, manifest = row['config'], row['data_manifest']
            required = {'dataset': dataset, 'horizon': 4, 'seed': row['seed'],
                        'basis': 'complete', 'encoder_init': 'unit_norm', 'readout_mode': 'directional',
                        'selection_metric': study.METRIC, 'device': 'cpu', 'threads': 1, 'debug': True,
                        'steps': 1000 if dataset == 'etth2' else 300}
            require(all(cfg.get(k) == v for k, v in required.items()), 'Own configuration violates declared task')
            require(cfg.get('max_channels') is None, 'All variables are required')
            require(manifest['lookback'] == cfg['lookback'] and manifest['horizon'] == 4, 'Own data/config mismatch')
            require(sha256(row['checkpoint']) == row['checkpoint_sha256'] and
                    sha256(row['parent_checkpoint']) == row['parent_checkpoint_sha256'], 'Parent/child identity mismatch')
            csv_path = Path(cfg['data_root'])/(dataset+'.csv')
            add_evidence(files, {str(csv_path): manifest['sha256']})
        require(item['selected_checkpoints'] == [r for r in rows if r['arm'] == selection['primary_arm']],
                'Primary registry disagrees with first-seed selection')
        add_evidence(files, item['files_sha256']); evidence.append(item); children.extend(rows)
    require(len(children) == 36 and len({r['checkpoint'] for r in children}) == 36 and
            len({r['parent_checkpoint'] for r in children}) == 36, 'Exactly 36 distinct parents and children required')
    return evidence, children, files


def baseline_evidence(root, own, files):
    from run_calibration_baselines import verify_baseline_study
    item = verify_baseline_study(root)
    jobs, selected = item['all_training_jobs'], item['selected_checkpoints']
    require(item['test_predictions_performed'] is False, 'Baseline selection used test predictions')
    require(len(jobs) == 180 and len({r['checkpoint'] for r in jobs}) == 180, 'Exactly 180 distinct baseline trainings')
    require(len(selected) == 90 and {(r['dataset'], r['model'], r['seed']) for r in selected} ==
            {(d, m, s) for d in DATASETS for m in BASELINES for s in SEEDS}, 'Complete 90-checkpoint baseline registry required')
    for row in selected:
        source = next(e for e in own if e['dataset'] == row['dataset'])['selected_checkpoints'][0]
        cfg, ref = row['config'], source['config']
        require(row['data_manifest'] == source['data_manifest'], 'Baseline and primary arm input/data/label identity differ')
        for key in ('lookback', 'clip', 'horizon', 'steps', 'validate_every', 'selection_metric',
                    'selection_mse_normalizer', 'selection_mae_normalizer'):
            require(cfg.get(key) == ref.get(key), 'Unmatched baseline '+key)
        require(cfg['baseline'] == row['model'] and cfg['seed'] == row['seed'], 'Baseline registry/config mismatch')
        require(cfg['debug'] is True and cfg['threads'] == 1 and cfg['device'] == 'cuda', 'Baseline execution protocol mismatch')
    add_evidence(files, item['files_sha256'])
    return item


def expected_evaluations(output, own, baseline):
    records = []
    output = Path(output).resolve()
    for item in own:
        primary = item['selections'][0]['primary_arm']
        for row in item['all_children']:
            cfg = row['config']; arm = row['arm']
            kinds = (*VARIANTS, 'persistence_raw') if arm == 'control' else VARIANTS
            for kind in kinds:
                policy = 'full_retain' if kind in {'full', 'calibrated'} else kind
                checkpoint = row['checkpoint'] if kind == 'calibrated' else row['parent_checkpoint']
                digest = row['checkpoint_sha256'] if kind == 'calibrated' else row['parent_checkpoint_sha256']
                label = f'{arm.title()}/{kind}'
                overrides = {'model_label': label, 'suite_role': 'benchmark', 'analysis_stage': 'post_test_exploration'}
                expected = {'dataset': row['dataset'], 'horizon': 4, 'seed': row['seed'], 'split': 'test',
                            'model': label, 'suite_role': 'benchmark', 'execution_variant': policy,
                            'checkpoint_sha256': digest, 'basis': 'complete', 'encoder_init': 'unit_norm',
                            'readout_mode': 'directional', 'base_mode': cfg['base_mode']}
                records.append({'kind': 'own', 'arm': arm, 'variant': kind,
                    'primary': arm == primary and kind == 'calibrated',
                    'path': str(output/'benchmark'/f"{row['dataset']}_D4_s{row['seed']}"/arm/kind/'metrics.json'),
                    'checkpoint': checkpoint, 'policy': policy, 'overrides': overrides,
                    'expected': expected, 'data_manifest': row['data_manifest'],
                    'calibration_path': row['calibration_path'] if kind == 'calibrated' else None})
    for row in baseline['selected_checkpoints']:
        records.append({'kind': 'baseline', 'arm': None, 'variant': row['model'], 'primary': False,
            'path': str(output/'benchmark'/f"{row['dataset']}_D4_s{row['seed']}"/'baselines'/row['model']/'metrics.json'),
            'checkpoint': row['checkpoint'], 'overrides': {'suite_role': 'benchmark'},
            'expected': {'dataset': row['dataset'], 'horizon': 4, 'seed': row['seed'], 'split': 'test',
                         'model': row['model'], 'model_family': 'TSLib', 'suite_role': 'benchmark',
                         'checkpoint_sha256': row['checkpoint_sha256']},
            'data_manifest': row['data_manifest'], 'calibration_path': None})
    require(len(records) == 216 and len({r['path'] for r in records}) == 216, 'Exactly 216 distinct planned evaluations')
    require(sum(r['primary'] for r in records) == 18, 'Primary alias must cover 18 existing calibrated evaluations')
    return records


def assert_frozen(project, freeze):
    require(source_files(project) == freeze['source_files_sha256'], 'Frozen implementation/config/tests changed')
    require(sha256(project/study.PROTOCOL) == freeze['protocol_sha256'], 'Frozen protocol changed')
    for path, digest in freeze['evidence_files_sha256'].items():
        require(sha256(path) == digest, 'Frozen evidence changed: '+path)


def prepare_freeze(project, studies, baselines, output, require_existing=False):
    output = Path(output); path = output/'pretest_freeze.json'
    if require_existing: require(path.is_file(), 'A pre-existing complete global freeze is required')
    if path.exists(): assert_frozen(project, read_json(path))
    else:
        require(not list(output.rglob('metrics.json')) and not list(output.rglob('predictions.npz')) and
                not any(p.is_file() for p in (output/'benchmark').rglob('*')), 'Test artifacts exist before global freeze')
    own, children, files = own_evidence(studies)
    baseline = baseline_evidence(baselines, own, files)
    records = expected_evaluations(output, own, baseline)
    freeze = {'schema_version': 1, 'experiment': 'reference_calibration_phase4', 'scope': SCOPE,
              'analysis_stage': 'post_test_exploration', 'independent_confirmation': False,
              'datasets': list(DATASETS), 'seeds': list(SEEDS), 'horizon': 4,
              'studies_root': str(Path(studies).resolve()), 'baselines_root': str(Path(baselines).resolve()),
              'output_root': str(output.resolve()), 'training_job_count': 216, 'own_training_job_count': 36,
              'baseline_training_job_count': 180, 'derived_checkpoint_count': 36, 'expected_test_evaluation_count': 216,
              'source_files_sha256': source_files(project), 'protocol_sha256': sha256(project/study.PROTOCOL),
              'evidence_files_sha256': files, 'own_studies': own, 'baseline_study': baseline,
              'expected_test_evaluations': records, 'controller_cost_ranking_performed': False,
              'primary_selection': {e['dataset']: e['selections'][0]['primary_arm'] for e in own},
              'test_predictions_preceded_by_global_freeze': True}
    output.mkdir(parents=True, exist_ok=True); study.immutable_json(path, freeze)
    return freeze


def check_evaluation(record, allow_running=False):
    audit = verify_evaluation(record['path'], record['expected'], record['checkpoint'], allow_running=allow_running)
    require(audit['source_targets_verified'], 'Actual source labels must be verified')
    folder = Path(record['path']).parent
    require(read_json(folder/'data_manifest.json') == record['data_manifest'], 'Evaluation differs from frozen training data')
    if record['calibration_path'] is not None:
        calibration = read_json(record['calibration_path'])
        require(calibration['checkpoint_sha256'] == audit['checkpoint_sha256'], 'Calibrated evaluation child mismatch')
    return audit


def evaluate_frozen(project, output, freeze):
    records = freeze['expected_test_evaluations']; planned = {Path(r['path']).resolve() for r in records}
    require(not {p.resolve() for p in Path(output).rglob('metrics.json')}-planned, 'Unplanned test evaluations')
    for dataset in DATASETS:
        assert_frozen(project, freeze)
        for record in (r for r in records if r['expected']['dataset'] == dataset):
            folder = Path(record['path']).parent
            print(f"Phase4 test: {dataset} seed={record['expected']['seed']} {record['expected']['model']}", flush=True)
            def execute(r=record, f=folder):
                if r['kind'] == 'baseline': return evaluate_baseline(r['checkpoint'], f, 'test', r['overrides'])
                return evaluate(r['checkpoint'], f, r['policy'], 'test', r['overrides'])
            completed_job(folder, 'metrics.json', execute, validator=lambda r=record: check_evaluation(r, True))
            check_evaluation(record)
        assert_frozen(project, freeze)


def report_frozen(project, output, freeze):
    assert_frozen(project, freeze); output = Path(output); records = freeze['expected_test_evaluations']
    require({p.resolve() for p in output.rglob('metrics.json')} == {Path(r['path']).resolve() for r in records},
            'Report requires exactly all 216 planned evaluations')
    audits = [check_evaluation(r) for r in records]; identities = {}
    for record, audit in zip(records, audits, strict=True):
        # Window length may differ for the two retained arms. The labels, scale,
        # dates and origins may never differ; baseline inputs were checked above.
        signature = dict(audit['task_signature']); signature.pop('lookback')
        signature.update({k: audit[k] for k in ('truth_sha256', 'origin_sha256', 'predictions_checked')})
        dataset = record['expected']['dataset']; identities.setdefault(dataset, signature)
        require(identities[dataset] == signature, 'Cross-method target/scaler/origin mismatch')
    verification = {'passed': True, 'count': len(audits), 'checked': audits, 'scope': SCOPE,
                    'heldout_predictions_checked': sum(r['predictions_checked'] for r in audits)}
    study.immutable_json(output/'artifact_verification.json', verification)
    from summarize_results import summarize
    summarize(output, output/'summary', comparison_scope='forecast_task')
    summary_files = {p.relative_to(output).as_posix(): sha256(p) for p in sorted((output/'summary').rglob('*')) if p.is_file()}
    completion = {'status': 'complete', 'scope': SCOPE, 'analysis_stage': 'post_test_exploration',
                  'training_jobs_verified': 216, 'derived_checkpoints_verified': 36, 'evaluations': 216,
                  'primary_selection': freeze['primary_selection'], 'independent_confirmation': False,
                  'test_selection_or_retraining': False, 'controller_cost_ranking_performed': False,
                  'pretest_freeze_sha256': sha256(output/'pretest_freeze.json'),
                  'artifact_verification_sha256': sha256(output/'artifact_verification.json'),
                  'summary_files_sha256': summary_files}
    assert_frozen(project, freeze); study.immutable_json(output/'calibration_evaluation_complete.json', completion)
    return completion


@contextlib.contextmanager
def working_directory(path):
    before = Path.cwd(); os.chdir(path)
    try: yield
    finally: os.chdir(before)


def run(stage='all', studies='results/calibration_study', baselines='results/calibration_baselines', output='results/calibration_evaluation'):
    require(stage in {'freeze', 'evaluate', 'report', 'all'}, 'Invalid stage'); project = study.assert_import()
    with working_directory(project):
        studies, baselines, output = (Path(p).resolve() for p in (studies, baselines, output))
        require(output != project and all(not output.is_relative_to(p) and not p.is_relative_to(output)
                                         for p in (studies, baselines)), 'Separate evaluation and training roots required')
        freeze = prepare_freeze(project, studies, baselines, output, stage in {'evaluate', 'report'})
        if stage == 'freeze': return freeze
        if stage in {'evaluate', 'all'}: evaluate_frozen(project, output, freeze)
        if stage in {'report', 'all'}: return report_frozen(project, output, freeze)
        return {'status': 'evaluated', 'evaluations': 216, 'scope': SCOPE}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studies', default='results/calibration_study')
    parser.add_argument('--baselines', default='results/calibration_baselines')
    parser.add_argument('--output', default='results/calibration_evaluation')
    parser.add_argument('--stage', choices=['freeze', 'evaluate', 'report', 'all'], default='all')
    args = parser.parse_args(); result = run(args.stage, args.studies, args.baselines, args.output)
    print(json.dumps({k: result[k] for k in ('status', 'scope', 'evaluations') if k in result}))
