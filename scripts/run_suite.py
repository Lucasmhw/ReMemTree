"""Validation-selected, resumable-at-completed-job experiment orchestration.

Failed/incomplete directories are retained and cause a stop; never silently
overwrite a partially trained checkpoint. This is not mid-optimizer resume.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time
import traceback
import yaml
from rememtree.utils import save_json, sha256, environment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_artifacts import verify_evaluation


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def evaluation_scope(spec,exclude_datasets=(),models=None,seeds=None):
    """Explicit dataset-only restriction, preserving every remaining task axis.

    None is the legacy complete scope and adds no fields or design files.
    This helper never validates or filters a checkpoint registry: callers must
    validate the original complete registry before selecting execution entries.
    """
    if isinstance(exclude_datasets,str):
        raise ValueError('Excluded datasets must be a sequence of dataset names, not a string')
    excluded=list(exclude_datasets)
    if not excluded:
        return None
    if any(not isinstance(name,str) for name in excluded) or len(excluded)!=len(set(excluded)):
        raise ValueError('Excluded dataset names must be unique strings')
    unknown=set(excluded)-set(spec['datasets'])
    if unknown:
        raise ValueError(f'Unknown excluded datasets: {sorted(unknown)}')
    included=[name for name in spec['datasets'] if name not in excluded]
    if not included:
        raise ValueError('Evaluation scope excludes all datasets')
    return {'included_datasets':included,
            'excluded_datasets':[name for name in spec['datasets'] if name in excluded],
            'requested_scope':{'datasets':included,'horizons':list(spec['horizons']),
                'models':list(spec['models'] if models is None else models),
                'seeds':list(spec['seeds'] if seeds is None else seeds)},
            'scope_rule':'Explicit dataset exclusions only; retain all declared tasks on the remaining axes',
            'original_full_suite_completion_claimed':False}


def save_scope_design(output,stem,scope,provenance):
    """Supplement immutable original designs without changing their hashes."""
    scope_id=hashlib.sha256(json.dumps(scope,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:12]
    path=Path(output)/f'{stem}_scope_{scope_id}.json'
    design={'format_version':1,**scope,**provenance}
    if path.exists() and read_json(path)!=design:
        raise ValueError('Saved evaluation scope/provenance changed; use a new output directory')
    if not path.exists():
        save_json(path,design)
    return path,scope_id


def selection_score(summary):
    if summary.get('selection_metric','model_scale')=='standardized_unclipped_mse':
        return summary['best_val_selection_mse']
    return summary['best_val_mse_model_scale']


def expected_tasks(spec):
    for key in ('datasets', 'horizons', 'models', 'seeds'):
        if not spec[key] or len(spec[key]) != len(set(spec[key])):
            raise ValueError(f'Suite {key} must be nonempty and unique')
    if not spec.get('training_candidates'):
        raise ValueError('At least one prespecified training candidate is required')
    for patch in spec['training_candidates']:
        if set(patch) & {'dataset', 'horizon', 'seed', 'baseline', 'suite_role', 'selection_metric'}:
            raise ValueError('A training candidate cannot change task identity')
    for patch in [spec.get('controller',{}), *spec.get('sensitivity',{}).values()]:
        if set(patch) & {'dataset','horizon','seed','baseline','suite_role','lookback','split','max_channels','clip'}:
            raise ValueError('An evaluation control patch cannot change the trained task identity')
    if len(spec.get('variants', [])) != len(set(spec.get('variants', []))):
        raise ValueError('Suite variants must be unique')
    return set(itertools.product(spec['datasets'], spec['horizons'], spec['models'], spec['seeds']))


def validate_training(folder, config=None, model=None, allow_running=False):
    """Completion requires full step logs, exact metadata, and a valid saved best checkpoint."""
    import torch
    folder = Path(folder)
    if (folder / 'failure.json').exists():
        raise ValueError(f'Failed training retained: {folder}')
    if (folder / 'job_status.json').exists() and not allow_running:
        if read_json(folder / 'job_status.json').get('status') != 'complete':
            raise ValueError(f'Incomplete training job status: {folder}')
    for filename in ('training_summary.json', 'checkpoint.pt', 'reload_check.json', 'train_log.csv',
                     'config.json', 'data_manifest.json', 'environment.json'):
        if not (folder / filename).is_file():
            raise ValueError(f'Incomplete training artifact {filename}: {folder}')
    summary, reload = read_json(folder / 'training_summary.json'), read_json(folder / 'reload_check.json')
    checkpoint_hash = sha256(folder / 'checkpoint.pt')
    if summary.get('checkpoint_sha256') != checkpoint_hash or reload.get('checkpoint_sha256') != checkpoint_hash:
        raise ValueError(f'Training checkpoint hash mismatch: {folder}')
    if reload.get('passed') is not True or reload.get('max_abs_diff') != 0:
        raise ValueError(f'Training reload failed: {folder}')
    payload = torch.load(folder / 'checkpoint.pt', map_location='cpu', weights_only=True)
    saved = payload['training_config']
    saved_file = read_json(folder / 'config.json')
    if saved != saved_file or payload['data_manifest'] != read_json(folder / 'data_manifest.json'):
        raise ValueError(f'Training metadata disagree: {folder}')
    for key, value in (config or {}).items():
        if saved.get(key) != value:
            raise ValueError(f'Training configuration mismatch {key}: {folder}')
    model_config = payload['model_config']
    actual_model = model_config['model_name'] if model_config.get('model_type') == 'tslib_baseline' else 'ReMemTree'
    if model is not None and model != actual_model:
        raise ValueError(f'Training model identity mismatch: {folder}')
    total = int(saved.get('steps', 400))
    if summary.get('total_steps') != total:
        raise ValueError(f'Incomplete training step budget: {folder}')
    with (folder / 'train_log.csv').open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    if [int(row['step']) for row in rows] != list(range(1, total + 1)):
        raise ValueError(f'Incomplete/noncontiguous training log: {folder}')
    if any(not math.isfinite(float(row[key])) for row in rows
           for key in ('train_loss','train_mse','grad_norm')):
        raise ValueError(f'Nonfinite training log: {folder}')
    check_every = int(saved.get('validate_every',50))
    expected_validation = {step for step in range(1,total+1)
                           if step == 1 or step % check_every == 0 or step == total}
    if {int(row['step']) for row in rows if row.get('val_mse')} != expected_validation:
        raise ValueError(f'Incomplete validation schedule in training log: {folder}')
    selection_metric=saved.get('selection_metric','model_scale')
    selection_column='val_mse' if selection_metric=='model_scale' else 'val_selection_mse'
    if selection_metric not in {'model_scale','standardized_unclipped_mse'}:
        raise ValueError('Unknown validation selection metric')
    if selection_column!='val_mse' and {int(row['step']) for row in rows if row.get(selection_column)}!=expected_validation:
        raise ValueError('Incomplete unclipped validation selection schedule')
    validation = [(float(row[selection_column]), int(row['step'])) for row in rows if row.get(selection_column)]
    if not validation or any(not math.isfinite(value) for value, _ in validation):
        raise ValueError(f'Missing/nonfinite validation scores: {folder}')
    best_score, best_step = min(validation, key=lambda row: (row[0], row[1]))
    if summary.get('best_step') != best_step or payload.get('best_step') != best_step:
        raise ValueError(f'Checkpoint did not use the validation-only best step: {folder}')
    selected_bounded=float(next(row['val_mse'] for row in rows if int(row['step'])==best_step))
    for recorded in (summary.get('best_val_mse_model_scale'), payload.get('val_mse')):
        if recorded is None or not math.isclose(recorded, selected_bounded, rel_tol=1e-12, abs_tol=1e-14):
            raise ValueError(f'Best validation score mismatch: {folder}')
    if selection_metric!='model_scale':
        for recorded in (summary.get('best_val_selection_mse'),payload.get('val_selection_mse')):
            if recorded is None or not math.isclose(recorded,best_score,rel_tol=1e-12,abs_tol=1e-14):
                raise ValueError(f'Unclipped validation selection score mismatch: {folder}')
        if summary.get('selection_metric')!=selection_metric or payload.get('selection_metric')!=selection_metric:
            raise ValueError('Checkpoint selection-metric identity mismatch')
    return {'config': saved, 'model': actual_model, 'summary': summary,
            'data_manifest': payload['data_manifest'], 'checkpoint_sha256': checkpoint_hash}


def validate_selection(spec, root, dataset, horizon, model):
    group = Path(root)/'training'/f'{dataset}_D{horizon}'/model
    choice = read_json(group/'selection.json')
    if any(choice.get(key) != value for key,value in
           {'dataset':dataset,'horizon':horizon,'model':model}.items()):
        raise ValueError('Selection task identity mismatch')
    candidates = choice.get('candidates', [])
    if len(candidates) != len(spec['training_candidates']):
        raise ValueError('Selection has the wrong candidate set')
    for trial, (candidate,patch) in enumerate(zip(candidates,spec['training_candidates'])):
        folder = group/f"trial{trial}_seed{spec['seeds'][0]}"
        if candidate.get('trial') != trial or candidate.get('patch') != patch:
            raise ValueError('Selection candidate differs from the preregistered config')
        if Path(candidate['checkpoint']).resolve() != (folder/'checkpoint.pt').resolve():
            raise ValueError('Selection checkpoint points outside its designated task')
        config = {**spec['defaults'],**spec.get('dataset_overrides',{}).get(dataset,{}),
                  'dataset':dataset,'horizon':horizon,**patch,'seed':spec['seeds'][0],'suite_role':'tuning'}
        if model != 'ReMemTree': config['baseline'] = model
        evidence = validate_training(folder, config, model)
        if candidate.get('validation_mse') != selection_score(evidence['summary']):
            raise ValueError('Selection score differs from actual validation evidence')
    best = min(candidates, key=lambda candidate:(candidate['validation_mse'], candidate['trial']))
    if choice.get('winner') != best:
        raise ValueError('Selection winner is not the validation-only minimum')
    return choice


def validate_registry(spec, registry, root=None):
    expected = expected_tasks(spec)
    keys = [(row['dataset'], row['horizon'], row['model'], row['seed']) for row in registry]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError('Training registry does not contain exactly one checkpoint for every specified task')
    selections = {}
    for row in registry:
        if Path(row['checkpoint']).name != 'checkpoint.pt' or sha256(row['checkpoint']) != row['checkpoint_sha256']:
            raise ValueError('Registry must reference the actual saved checkpoint.pt and its hash')
        evidence = validate_training(Path(row['checkpoint']).parent, model=row['model'])
        if evidence['checkpoint_sha256'] != row['checkpoint_sha256']:
            raise ValueError('Checkpoint registry hash mismatch')
        for key in ('dataset', 'horizon', 'seed'):
            if evidence['config'][key] != row[key]:
                raise ValueError(f'Checkpoint registry task mismatch {key}')
        if root is not None:
            group_key = (row['dataset'],row['horizon'],row['model'])
            if group_key not in selections:
                selections[group_key] = validate_selection(spec, root, *group_key)
            choice = selections[group_key]
            cfg = {**spec['defaults'],**spec.get('dataset_overrides',{}).get(row['dataset'],{}),
                   'dataset':row['dataset'],'horizon':row['horizon'],**choice['winner']['patch'],
                   'seed':row['seed'],'suite_role':'tuning' if row['seed']==spec['seeds'][0] else 'benchmark'}
            if row['model'] != 'ReMemTree': cfg['baseline'] = row['model']
            if any(evidence['config'].get(key) != value for key,value in cfg.items()):
                raise ValueError('Registered checkpoint does not use the validation-selected configuration')
            expected_path = (Path(choice['winner']['checkpoint']) if row['seed']==spec['seeds'][0]
                             else Path(root)/'training'/f"{row['dataset']}_D{row['horizon']}"/row['model']/f"seed{row['seed']}"/'checkpoint.pt')
            if Path(row['checkpoint']).resolve() != expected_path.resolve():
                raise ValueError('Registered checkpoint is not the designated selected run')
    return registry


class Tee:
    def __init__(self, *streams): self.streams=streams
    def write(self,text):
        for stream in self.streams: stream.write(text); stream.flush()
        return len(text)
    def flush(self):
        for stream in self.streams: stream.flush()


def completed_job(folder, completion, function, validator=None, allow_existing_artifacts=False):
    folder=Path(folder)
    status = read_json(folder/'job_status.json') if (folder/'job_status.json').exists() else {}
    if (folder/'failure.json').exists() or (status and status.get('status') != 'complete'):
        raise RuntimeError(f'Failed/incomplete job preserved: {folder}. Use a NEW output root to retry.')
    if (folder/completion).exists():
        if validator is not None: validator()
        print(f'REUSE completed {folder}',flush=True)
        return
    if folder.exists() and any(folder.iterdir()) and not allow_existing_artifacts:
        raise RuntimeError(f'Incomplete job preserved: {folder}. Inspect logs; use a NEW output root to retry.')
    folder.mkdir(parents=True,exist_ok=True)
    save_json(folder/'job_status.json', {'status':'running', 'completion_artifact':completion})
    with (folder/'stdout.log').open('a',encoding='utf-8',buffering=1) as log:
        with contextlib.redirect_stdout(Tee(sys.stdout,log)), contextlib.redirect_stderr(Tee(sys.stderr,log)):
            started=time.time()
            try:
                function()
                if not (folder/completion).exists(): raise RuntimeError('Job omitted completion artifact')
                if validator is not None: validator()
                save_json(folder/'job_status.json',{'status':'complete','completion_artifact':completion,
                                                   'elapsed_seconds':time.time()-started})
            except BaseException as error:
                save_json(folder/'failure.json',{'type':type(error).__name__,'message':str(error)})
                traceback.print_exc()
                raise


def training_job(config,folder,model,require_existing=False):
    from rememtree.train import train
    from rememtree.baselines import train_baseline
    fn=train if model=='ReMemTree' else train_baseline
    config=dict(config)
    if model!='ReMemTree': config['baseline']=model
    if require_existing and not (Path(folder)/'training_summary.json').exists():
        raise ValueError('A previously selected training trial is missing; do not silently retrain after selection')
    completed_job(folder,'training_summary.json',lambda:fn(config,folder),
                  validator=lambda:validate_training(folder,config,model,allow_running=True))
    checkpoint=Path(folder)/'checkpoint.pt'
    summary=json.loads((Path(folder)/'training_summary.json').read_text(encoding='utf-8'))
    if sha256(checkpoint)!=summary['checkpoint_sha256']:
        raise ValueError(f'Completed checkpoint no longer matches its recorded training hash: {checkpoint}')
    return checkpoint


def train_suite(spec,root):
    root=Path(root)
    expected_tasks(spec)
    registry=[]
    seeds=spec['seeds']
    for dataset in spec['datasets']:
        for horizon in spec['horizons']:
            for model in spec['models']:
                group=root/'training'/f'{dataset}_D{horizon}'/model
                selection=group/'selection.json'
                cfg={**spec['defaults'],**spec.get('dataset_overrides',{}).get(dataset,{}),
                     'dataset':dataset,'horizon':horizon,'suite_role':'benchmark'}
                candidates=[]
                for trial,patch in enumerate(spec['training_candidates']):
                    run_cfg={**cfg,**patch,'seed':seeds[0],'suite_role':'tuning'}
                    folder=group/f'trial{trial}_seed{seeds[0]}'
                    checkpoint=training_job(run_cfg,folder,model,require_existing=selection.exists())
                    summary=json.loads((folder/'training_summary.json').read_text())
                    candidates.append({'trial':trial,'patch':patch,'checkpoint':str(checkpoint),
                        'validation_mse':selection_score(summary)})
                best=min(candidates,key=lambda c:(c['validation_mse'],c['trial']))
                choice={'dataset':dataset,'model':model,'horizon':horizon,
                    'selection_split':'validation only; no test predictions yet',
                    'selection_metric':('train-standardized UNCLIPPED validation MSE' if cfg.get('selection_metric')=='standardized_unclipped_mse'
                                        else 'bounded model-scale per-coordinate validation MSE'),
                    'candidates':candidates,'winner':best}
                if selection.exists():
                    if read_json(selection) != choice:
                        raise ValueError(f'Saved selection differs from the validated original trial evidence: {selection}')
                else:
                    save_json(selection,choice)
                for index,seed in enumerate(seeds):
                    if index==0:
                        checkpoint=Path(choice['winner']['checkpoint'])
                    else:
                        final_cfg={**cfg,**choice['winner']['patch'],'seed':seed}
                        checkpoint=training_job(final_cfg,group/f'seed{seed}',model)
                    registry.append({'dataset':dataset,'horizon':horizon,'model':model,'seed':seed,
                                     'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint)})
                save_json(root/'checkpoint_registry.json',registry)
    validate_registry(spec,registry,root)
    save_json(root/'training_complete.json',{'selected_checkpoints':len(registry),'status':'complete',
                                            'registry_sha256':sha256(root/'checkpoint_registry.json')})
    return registry


def evaluate_suite(spec,root,exclude_datasets=()):
    from rememtree.evaluate import evaluate
    from rememtree.evaluate_baseline import evaluate_baseline
    root=Path(root)
    registry=validate_registry(spec,read_json(root/'checkpoint_registry.json'),root)
    marker=read_json(root/'training_complete.json')
    if marker.get('status')!='complete' or marker.get('selected_checkpoints')!=len(registry):
        raise ValueError('Training completion marker does not match the validated registry')
    if marker.get('registry_sha256',sha256(root/'checkpoint_registry.json'))!=sha256(root/'checkpoint_registry.json'):
        raise ValueError('Training completion registry hash mismatch')
    scope=evaluation_scope(spec,exclude_datasets)
    selected=registry if scope is None else [entry for entry in registry if entry['dataset'] in scope['included_datasets']]
    scope_fields={}
    completion_path=root/'suite_complete.json'
    if scope is not None:
        scope_path,scope_id=save_scope_design(root,'suite_evaluation',scope,
            {'registry_sha256':sha256(root/'checkpoint_registry.json'),
             'suite_spec_sha256':hashlib.sha256(json.dumps(spec,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
             'full_validated_training_checkpoint_count':len(registry),
             'included_checkpoints':selected})
        scope_fields={**scope,'scope_design_sha256':sha256(scope_path),
                      'included_trained_checkpoint_count':len(selected)}
        completion_path=root/f'suite_complete_scope_{scope_id}.json'
    evaluated=[]
    def evaluation_job(entry,folder,variant,role,overrides,function):
        expected={key:entry[key] for key in ('dataset','seed','horizon','checkpoint_sha256')}
        expected.update(model=overrides.get('model_label',variant),split='test',suite_role=role,config=overrides)
        validator=lambda:verify_evaluation(folder,expected,entry['checkpoint'],allow_running=True)
        completed_job(folder,'metrics.json',function,validator=validator)
        evaluated.append({'path':str(folder),'role':role,**validator()})
    for entry in selected:
        checkpoint=entry['checkpoint']
        if sha256(checkpoint)!=entry['checkpoint_sha256']: raise ValueError('Checkpoint registry hash mismatch')
        prefix=f"{entry['dataset']}_D{entry['horizon']}_s{entry['seed']}"
        if entry['model']=='ReMemTree':
            for variant in spec['variants']:
                folder=root/'benchmark'/prefix/variant
                overrides={**spec.get('controller',{}),'suite_role':'benchmark'}
                if spec.get('method_prefix'): overrides['model_label']=spec['method_prefix']+variant
                evaluation_job(entry,folder,variant,'benchmark',overrides,
                    lambda:evaluate(checkpoint,folder,variant,'test',overrides))
            if entry['seed']==spec['seeds'][0] and 'adaptive' in spec['variants']:
                from rememtree.diagnostics import generate_theory_checks
                from rememtree.data import load_dataset,Scaler
                from rememtree.train import checkpoint_load
                _,payload=checkpoint_load(checkpoint)
                cfg,info=payload['training_config'],payload['data_manifest']
                segments,_,_=load_dataset(cfg['dataset'],cfg.get('data_root','data'),cfg['lookback'],cfg['horizon'],
                    cfg.get('clip',3),cfg.get('max_channels'),cfg.get('split','ratio'),Scaler.from_dict(info['scaler']))
                folder=root/'benchmark'/prefix/'adaptive'
                completed_job(folder,'diagnostics_summary.json',
                    lambda:generate_theory_checks(checkpoint,segments['test'],folder,12),allow_existing_artifacts=True)
                for label,patch in spec.get('sensitivity',{}).items():
                    folder=root/'sensitivity'/prefix/label
                    overrides={**spec.get('controller',{}),**patch,'suite_role':'sensitivity','sensitivity_label':label}
                    if spec.get('method_prefix'): overrides['model_label']=spec['method_prefix']+'adaptive'
                    evaluation_job(entry,folder,'adaptive','sensitivity',overrides,
                        lambda:evaluate(checkpoint,folder,'adaptive','test',overrides))
        else:
            folder=root/'benchmark'/prefix/entry['model']
            evaluation_job(entry,folder,entry['model'],'benchmark',{'suite_role':'benchmark'},
                lambda:evaluate_baseline(checkpoint,folder,'test',{'suite_role':'benchmark'}))
    save_json(completion_path,{'status':'complete' if scope is None else 'complete_requested_scope',
        'trained_checkpoint_count':len(registry),
        'evaluation_count':sum(row['role']=='benchmark' for row in evaluated),
        'sensitivity_evaluation_count':sum(row['role']=='sensitivity' for row in evaluated),
        'heldout_predictions_checked':sum(row['predictions_checked'] for row in evaluated),
        'evaluations':evaluated,
        'protocol':'fixed suite; training candidates selected exclusively on validation',**scope_fields})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/suite.yaml')
    parser.add_argument('--output',default='results')
    parser.add_argument('--stage',choices=['all','train','evaluate'],default='all')
    parser.add_argument('--exclude-evaluation-datasets',nargs='+',default=[],
                        help='Explicit dataset exclusions for evaluation only; never filters training')
    args=parser.parse_args()
    if args.stage=='train' and args.exclude_evaluation_datasets:
        parser.error('--exclude-evaluation-datasets is not allowed with --stage train')
    spec=yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    evaluation_scope(spec,args.exclude_evaluation_datasets)
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    existing=root/'suite_config.json'
    if existing.exists() and json.loads(existing.read_text())!=spec:
        raise ValueError('Suite config changed; create a new output root')
    expected_tasks(spec)
    save_json(existing,spec)
    if not (root/'suite_environment.json').exists(): save_json(root/'suite_environment.json',environment())
    save_json(root/'suite_last_invocation_environment.json',environment())
    if args.stage in {'all','train'}: train_suite(spec,root)
    if args.stage in {'all','evaluate'}: evaluate_suite(spec,root,args.exclude_evaluation_datasets)

if __name__=='__main__': main()
