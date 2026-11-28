"""Frozen 2x2, validation-only representation study in the next worktree.

Reads phase-1 training/selection evidence only. All four candidates train from
scratch; this module never imports the evaluator or predicts on the test split.
The existing data loader still constructs train/val/test arrays, which is
explicitly disclosed and is not a claim that test data were never loaded.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import sys

import rememtree
from rememtree.artifact_paths import load_path_map
from rememtree.train import train
from rememtree.utils import save_json, sha256

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_suite import completed_job, expected_tasks, read_json, selection_score, validate_training

DATASETS = ('etth1', 'exchange_rate', 'illness', 'ecb_fx8', 'weather_clean')
SEED, HORIZON = 20261127, 4
CANDIDATES = (
    {'encoder_init': 'legacy', 'readout_mode': 'shared'},
    {'encoder_init': 'unit_norm', 'readout_mode': 'shared'},
    {'encoder_init': 'legacy', 'readout_mode': 'directional'},
    {'encoder_init': 'unit_norm', 'readout_mode': 'directional'},
)
STAGES = ('plan', 'train', 'report', 'all')
CODE_FILES = ('scripts/run_representation_study.py', 'scripts/run_suite.py',
              'src/rememtree/model.py', 'src/rememtree/train.py', 'src/rememtree/data.py',
              'src/rememtree/tree.py', 'src/rememtree/utils.py')


def assert_next_import():
    root = Path(__file__).resolve().parents[1]
    expected = root / 'src' / 'rememtree'
    actual = Path(rememtree.__file__).resolve()
    if actual.parent != expected.resolve():
        raise RuntimeError(f'Wrong editable/import environment: rememtree loaded from {actual}; '
                           f'expected {expected}. Install this next worktree or set PYTHONPATH to its src.')
    return root


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f'Immutable study evidence changed; use a NEW output root: {path}')
    else:
        save_json(path, value)


def immutable_csv(path, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
    value = stream.getvalue().encode('utf-8')
    path = Path(path)
    if path.exists():
        if path.read_bytes() != value:
            raise ValueError(f'Immutable study CSV changed; use a NEW output root: {path}')
    else:
        path.write_bytes(value)


def _resolve_source(value, phase1_project, mapping):
    resolved = mapping.resolve(value).path
    return (resolved if resolved.is_absolute() else phase1_project / resolved).resolve()


def _source_task(dataset, phase1_results, mapping):
    """Check the selected source against all its predeclared validation trials."""
    project = phase1_results.parent
    suite = phase1_results / ('weather_clean/full_basis' if dataset == 'weather_clean' else 'full_basis_cpu')
    config_path, registry_path = suite / 'suite_config.json', suite / 'checkpoint_registry.json'
    complete_path = suite / 'training_complete.json'
    spec, registry, marker = read_json(config_path), read_json(registry_path), read_json(complete_path)
    if (marker.get('status') != 'complete' or marker.get('selected_checkpoints') != len(registry)
            or marker.get('registry_sha256') != sha256(registry_path)):
        raise ValueError(f'Phase-1 source training incomplete or registry hash changed: {suite}')
    expected = expected_tasks(spec)
    keys = [(r['dataset'], r['horizon'], r['model'], r['seed']) for r in registry]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError(f'Phase-1 registry task coverage/uniqueness mismatch: {suite}')
    if (spec['seeds'][0] != SEED or spec['horizons'] != [HORIZON]
            or dataset not in spec['datasets'] or spec.get('method_prefix') != 'FullBasis/'):
        raise ValueError('Source must be the preselected phase-1 FullBasis D4 first-seed design')
    entry = next(r for r in registry if (r['dataset'], r['horizon'], r['model'], r['seed'])
                 == (dataset, HORIZON, 'ReMemTree', SEED))
    selection_path = suite / 'training' / f'{dataset}_D{HORIZON}' / 'ReMemTree' / 'selection.json'
    choice = read_json(selection_path)
    if any(choice.get(k) != v for k,v in {'dataset':dataset,'horizon':HORIZON,'model':'ReMemTree'}.items()):
        raise ValueError('Source selection task identity mismatch')
    candidates = choice.get('candidates', [])
    if len(candidates) != len(spec['training_candidates']) or not candidates:
        raise ValueError('Source validation candidates differ from their frozen design')
    evidence_by_trial, checked_trials = {}, []
    for index, (candidate, patch) in enumerate(zip(candidates, spec['training_candidates'])):
        checkpoint = selection_path.parent / f'trial{index}_seed{SEED}' / 'checkpoint.pt'
        if (candidate.get('trial') != index or candidate.get('patch') != patch
                or _resolve_source(candidate['checkpoint'], project, mapping) != checkpoint.resolve()):
            raise ValueError('Source candidate identity/path differs from its frozen design')
        cfg = {**spec['defaults'], **spec.get('dataset_overrides', {}).get(dataset, {}),
               'dataset': dataset, 'horizon': HORIZON, **patch, 'seed': SEED, 'suite_role': 'tuning'}
        evidence = validate_training(checkpoint.parent, cfg, 'ReMemTree')
        score = selection_score(evidence['summary'])
        if not math.isfinite(score) or candidate.get('validation_mse') != score:
            raise ValueError('Source candidate validation score disagrees with verified training')
        evidence_by_trial[index] = evidence
        checked_trials.append({'index':index,'checkpoint':str(checkpoint.resolve()),
            'checkpoint_sha256':evidence['checkpoint_sha256'],
            'config_sha256':sha256(checkpoint.parent/'config.json'),
            'training_summary_sha256':sha256(checkpoint.parent/'training_summary.json'),
            'validation_mse':score})
    best = min(candidates, key=lambda c:(c['validation_mse'],c['trial']))
    if choice.get('winner') != best:
        raise ValueError('Source winner is not the validation-only minimum')
    checkpoint = _resolve_source(entry['checkpoint'], project, mapping)
    expected_checkpoint = _resolve_source(best['checkpoint'], project, mapping)
    evidence = evidence_by_trial[best['trial']]
    if (checkpoint != expected_checkpoint or sha256(checkpoint) != entry['checkpoint_sha256']
            or evidence['checkpoint_sha256'] != entry['checkpoint_sha256']):
        raise ValueError('Source registry checkpoint is not the selected actual checkpoint')
    import torch
    source_model_config = torch.load(checkpoint, map_location='cpu', weights_only=True)['model_config']
    if (source_model_config.get('basis') != 'complete'
            or source_model_config.get('encoder_init', 'legacy') != 'legacy'
            or source_model_config.get('readout_mode', 'shared') != 'shared'):
        raise ValueError('Source actual model must be the phase-1 complete/legacy/shared predictor')
    source_cfg = evidence['config']
    if (source_cfg.get('basis') != 'complete'
            or source_cfg.get('selection_metric') != 'standardized_unclipped_mse'
            or source_cfg['dataset'] != dataset or source_cfg['seed'] != SEED):
        raise ValueError('Source must use complete basis and unclipped standardized validation selection')
    data_root = _resolve_source(source_cfg.get('data_root','data'), project, mapping)
    source_csv = data_root / f'{dataset}.csv'
    if not source_csv.is_file() or sha256(source_csv) != evidence['data_manifest']['sha256']:
        raise ValueError('Source training CSV unavailable or bytes changed')
    configs = []
    for index, patch in enumerate(CANDIDATES):
        cfg = dict(source_cfg)
        cfg.update(patch)
        cfg.update(data_root=str(data_root), steps=300, device='cpu', debug=True, threads=1,
                   seed=SEED, suite_role='development', selection_metric='standardized_unclipped_mse')
        configs.append({'index':index,'label':f"{patch['encoder_init']}__{patch['readout_mode']}",
                        'mechanism':dict(patch),'training_config':cfg})
    return {'dataset':dataset,'horizon':HORIZON,'seed':SEED,
            'source_suite':str(suite),'source_suite_config_sha256':sha256(config_path),
            'source_registry_sha256':sha256(registry_path),
            'source_training_complete_sha256':sha256(complete_path),
            'source_selection_path':str(selection_path),'source_selection_sha256':sha256(selection_path),
            'source_checkpoint':str(checkpoint),'source_checkpoint_sha256':entry['checkpoint_sha256'],
            'source_training_config':source_cfg,'source_trials_verified':checked_trials,
            'source_csv':str(source_csv),'source_csv_sha256':sha256(source_csv),
            'data_manifest':evidence['data_manifest'],'candidates':configs}


def build_design(phase1_results, datasets=DATASETS):
    project = assert_next_import()
    names = list(datasets)
    if not names or len(names) != len(set(names)) or set(names) - set(DATASETS):
        raise ValueError(f'Datasets must be a nonempty unique subset of {DATASETS}; raw weather is forbidden')
    names = [name for name in DATASETS if name in names]
    phase1_results = Path(phase1_results).resolve()
    if phase1_results.parent == project:
        raise ValueError('Phase-1 results must belong to the separate original project')
    mapping = load_path_map()
    return {'schema_version':1,'study':'validation_only_representation_2x2_v1',
        'phase1_results_root':str(phase1_results),'next_project_root':str(project),
        'datasets':names,'horizon':HORIZON,'seed':SEED,'suite_role':'development',
        'candidate_order':[dict(patch) for patch in CANDIDATES],
        'source_hashes':{name:sha256(project/name) for name in CODE_FILES},
        'tasks':[_source_task(dataset,phase1_results,mapping) for dataset in names],
        'selection_rule':'Minimum standardized_unclipped_mse validation score; exact ties use smallest declared candidate index.',
        'from_scratch':True,'source_weights_copied':False,'source_test_metrics_read':False,
        'test_predictions_performed':False,'test_evaluator_imported_or_called':False,
        'loader_disclosure':'Existing load_dataset constructs all split arrays. Training/checkpoint selection/reload use train and validation only; no test forward pass or metrics are requested.',
        'allowed_changes':['encoder_init','readout_mode','steps=300','device=cpu','debug=true','threads=1',
                           'suite_role=development','data_root resolved to identical source CSV'],
        'parallelism':'Use one independent output root per dataset/process. Never concurrently mutate one study root.',
        'scientific_scope':'One fixed training seed; phase-1 validation-selected settings reused. Development evidence only, not held-out test generalization or a full HPO comparison.'}


def candidate_folder(output, task, candidate):
    return Path(output) / task['dataset'] / f"candidate{candidate['index']}_{candidate['label']}" / 'training'


def _validate_candidate(folder, task, candidate, allow_running=False):
    import torch
    evidence = validate_training(folder, candidate['training_config'], 'ReMemTree', allow_running)
    if evidence['data_manifest'] != task['data_manifest']:
        raise ValueError('Development candidate changed source data/preprocessing identity')
    score = evidence['summary'].get('best_val_selection_mse')
    if evidence['summary'].get('selection_metric') != 'standardized_unclipped_mse' or not isinstance(score,(int,float)) or not math.isfinite(score):
        raise ValueError('Candidate lacks finite primary unclipped validation score')
    payload = torch.load(Path(folder)/'checkpoint.pt', map_location='cpu', weights_only=True)
    if payload['model_config'].get('basis') != 'complete':
        raise ValueError('Candidate checkpoint changed the fixed complete basis')
    for key, value in candidate['mechanism'].items():
        if payload['model_config'].get(key) != value or evidence['summary'].get(key) != value:
            raise ValueError(f'Candidate actual model mechanism mismatch: {key}')
    return evidence


def _candidate_row(output, task, candidate):
    folder = candidate_folder(output, task, candidate)
    evidence = _validate_candidate(folder, task, candidate)
    return {'dataset':task['dataset'],'horizon':HORIZON,'seed':SEED,
            'candidate_index':candidate['index'],'candidate_label':candidate['label'],
            **candidate['mechanism'],'validation_mse':evidence['summary']['best_val_selection_mse'],
            'bounded_validation_mse':evidence['summary']['best_val_mse_model_scale'],
            'best_step':evidence['summary']['best_step'],'checkpoint':str(folder/'checkpoint.pt'),
            'checkpoint_sha256':evidence['checkpoint_sha256'],
            'config_sha256':sha256(folder/'config.json'),
            'training_summary_sha256':sha256(folder/'training_summary.json'),
            'source_selection_sha256':task['source_selection_sha256'],
            'source_checkpoint_sha256':task['source_checkpoint_sha256'],
            'suite_role':'development','test_predictions_performed':False}


def train_design(design, output):
    output = Path(output)
    for task in design['tasks']:
        sealed = ((output/task['dataset']/'selection.json').exists()
                  or (output/'study_complete.json').exists() or (output/'training_complete.json').exists())
        if sealed:
            for candidate in task['candidates']:
                try:_validate_candidate(candidate_folder(output,task,candidate),task,candidate)
                except (ValueError,FileNotFoundError) as error:
                    raise ValueError('A selected/completed candidate is missing or invalid; do not silently retrain') from error
        for candidate in task['candidates']:
            folder = candidate_folder(output,task,candidate)
            completed_job(folder,'training_summary.json',
                lambda c=candidate,f=folder:train(dict(c['training_config']),f),
                validator=lambda t=task,c=candidate,f=folder:_validate_candidate(f,t,c,allow_running=True))
    rows = [_candidate_row(output,task,candidate) for task in design['tasks'] for candidate in task['candidates']]
    immutable_json(output/'training_complete.json',{'status':'complete','training_jobs':len(rows),
        'design_sha256':sha256(output/'study_design.json'),'candidate_evidence':rows,
        'test_predictions_performed':False})
    return rows


def report_design(design, output):
    output = Path(output)
    complete = read_json(output/'training_complete.json')
    rows = [_candidate_row(output,task,candidate) for task in design['tasks'] for candidate in task['candidates']]
    expected = {'status':'complete','training_jobs':len(rows),'design_sha256':sha256(output/'study_design.json'),
                'candidate_evidence':rows,'test_predictions_performed':False}
    if complete != expected:
        raise ValueError('Training completion differs from actual verified candidates')
    selections=[]
    for task in design['tasks']:
        candidates=[row for row in rows if row['dataset']==task['dataset']]
        winner=min(candidates,key=lambda row:(row['validation_mse'],row['candidate_index']))
        choice={'dataset':task['dataset'],'horizon':HORIZON,'seed':SEED,
                'selection_split':'validation only','selection_metric':'standardized_unclipped_mse',
                'tie_rule':'smallest declared candidate_index','candidates':candidates,'winner':winner,
                'test_predictions_performed':False,'design_sha256':sha256(output/'study_design.json')}
        immutable_json(output/task['dataset']/'selection.json',choice)
        selections.append(choice)
    immutable_csv(output/'representation_study_candidates.csv',rows)
    report={'status':'complete','study_role':'development','datasets':design['datasets'],
            'training_jobs':len(rows),'seed':SEED,'horizon':HORIZON,
            'design_sha256':sha256(output/'study_design.json'),
            'training_complete_sha256':sha256(output/'training_complete.json'),
            'candidates_csv_sha256':sha256(output/'representation_study_candidates.csv'),
            'selections':selections,'source_test_metrics_read':False,'test_predictions_performed':False,
            'scope':'All four prespecified from-scratch candidates on validation only; not test performance.'}
    immutable_json(output/'study_complete.json',report)
    return report


def run(phase1_results, output, datasets=DATASETS, stage='all'):
    if stage not in STAGES:raise ValueError(f'Unknown stage: {stage}')
    next_root=assert_next_import()
    phase1_results, output=Path(phase1_results).resolve(),Path(output).resolve()
    old_project=phase1_results.parent
    if output==next_root or output.is_relative_to(old_project) or old_project.is_relative_to(output):
        raise ValueError('Study output must be separate from original phase-1 project and project roots')
    design=build_design(phase1_results,datasets)
    output.mkdir(parents=True,exist_ok=True)
    design_path=output/'study_design.json'
    if not design_path.exists() and any(output.iterdir()):
        raise ValueError('Nonempty output has no immutable study design; preserve it and choose a new root')
    immutable_json(design_path,design)
    if stage=='plan':return design
    if stage in {'train','all'}:train_design(design,output)
    if stage in {'report','all'}:return report_design(design,output)
    return read_json(output/'training_complete.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase1-results',required=True,help='Original project results root; never a test-score input')
    parser.add_argument('--output',required=True,help='Independent output root; one writer per root')
    parser.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    parser.add_argument('--stage',choices=STAGES,default='all')
    args=parser.parse_args()
    result=run(args.phase1_results,args.output,args.datasets,args.stage)
    print(json.dumps({'stage':args.stage,'datasets':list(args.datasets),
        'status':result.get('status','planned'),'test_predictions_performed':False},ensure_ascii=False))
