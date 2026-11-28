"""Fixed official Chronos-2 suite: two protocols, one inference seed, no training.

Only fully validated completed jobs can be reused. Interrupted or failed output
directories are preserved. No test score is read to select a context or model.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from rememtree.evaluate_foundation import evaluate_foundation
from rememtree.foundation import (PROTOCOLS,SOURCE_ROOT,MODEL_ROOT,SOURCE_COMMIT,MODEL_ID,
    MODEL_REVISION,WEIGHTS_SHA256,verify_source,verify_model)
from rememtree.utils import save_json,sha256
from run_suite import completed_job,read_json
from verify_artifacts import verify_evaluation


PINS={'source_commit':SOURCE_COMMIT,'model_revision':MODEL_REVISION,'weights_sha256':WEIGHTS_SHA256}
EXPECTED_QUANTILES=np.array([.01,*[index/20 for index in range(1,20)],.99])
DEPENDENCY_VERSIONS={'transformers':'4.57.6','accelerate':'1.12.0','safetensors':'0.6.2',
                     'tokenizers':'0.22.2','huggingface-hub':'0.36.2'}


def asset_identity(assets):
    """Compare content identity, not machine-specific retrieval timestamps."""
    return {
        'source':{key:assets['source'][key] for key in
                  ('repository','commit','archive_sha256','files_sha256')},
        'model':{key:assets['model'][key] for key in
                 ('model_id','revision','weights_sha256','weights_bytes','source_commit','files_sha256')},
    }


def current_assets(config):
    return {'source':verify_source(config.get('foundation_source_root',SOURCE_ROOT)),
            'model':verify_model(config.get('foundation_model_root',MODEL_ROOT))}


def effective_config(config,protocol,p):
    cfg=dict(config)
    cfg.setdefault('seed',20261127);cfg.setdefault('lookback',32);cfg.setdefault('clip',3.)
    cfg.setdefault('suite_role','foundation');cfg.setdefault('device','cpu')
    requested=int(cfg.get('foundation_batch_origins',8))
    limit=int(cfg.get('foundation_max_batch_series',128))
    if requested<1 or limit<p: raise ValueError('Invalid foundation batch budget')
    cfg.update(foundation_protocol=protocol,evaluation_split='test',
               foundation_batch_origins_actual=min(requested,max(1,limit//p)))
    return cfg


def verify_foundation_run(folder,config,protocol,assets=None,allow_running=False):
    """Extend the common verifier with foundation source/protocol/quantile identity."""
    folder=Path(folder)
    if protocol not in PROTOCOLS: raise ValueError('Unknown foundation protocol')
    assets=current_assets(config) if assets is None else assets
    metric=read_json(folder/'metrics.json');manifest=read_json(folder/'data_manifest.json')
    cfg=effective_config(config,protocol,len(manifest['columns']))
    expected={'dataset':cfg['dataset'],'horizon':cfg['horizon'],'seed':cfg['seed'],
        'model':PROTOCOLS[protocol]['name'],'model_family':'Foundation','suite_role':cfg['suite_role'],
        'split':'test','config':cfg,'weights_sha256':WEIGHTS_SHA256,'weights_revision':MODEL_REVISION,
        'upstream_commit':SOURCE_COMMIT,'protocol':PROTOCOLS[protocol],
        'training_steps':0,'task_specific_training':False,'pretrained_budget_comparable_to_supervised':False,
        'cross_learning':False,'future_covariates':'none','parameters':119477664}
    audit=verify_evaluation(folder,expected,folder/'checkpoint.pt',allow_running=allow_running)
    if metric['config']!=cfg or read_json(folder/'config.json')!=cfg:
        raise ValueError('Foundation effective configuration changed or contains unrecorded options')
    if Path(metric['checkpoint_path']).resolve()!=(folder/'checkpoint.pt').resolve():
        raise ValueError('Foundation metrics reference a descriptor outside their job directory')
    payload=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
    expected_descriptor={'model_type':'official_chronos2_zero_shot','model_id':MODEL_ID,
        'model_revision':MODEL_REVISION,'source_commit':SOURCE_COMMIT,'weights_sha256':WEIGHTS_SHA256,
        'protocol':protocol,'dtype':cfg.get('foundation_dtype','float32')}
    if (payload.get('foundation_config')!=expected_descriptor or payload.get('evaluation_config')!=cfg
            or payload.get('data_manifest')!=manifest or payload.get('training_steps')!=0):
        raise ValueError('Foundation checkpoint descriptor identity/protocol mismatch')
    recorded_assets=read_json(folder/'foundation_assets.json')
    if asset_identity(recorded_assets)!=asset_identity(assets):
        raise ValueError('Foundation recorded source or weights hashes differ from verified local assets')
    if recorded_assets.get('dtype')!=expected_descriptor['dtype'] or recorded_assets.get('device')!=cfg['device']:
        raise ValueError('Foundation dtype/device provenance mismatch')
    runtime=read_json(folder/'environment.json')
    if runtime.get('foundation_versions')!=DEPENDENCY_VERSIONS:
        raise ValueError('Foundation dependency versions differ from the pinned tested environment')
    reload=read_json(folder/'reload_check.json')
    if reload.get('weights_sha256')!=WEIGHTS_SHA256 or reload.get('quantile_max_abs_diff')!=0:
        raise ValueError('Foundation reload evidence does not certify the official weights/all quantiles')
    with np.load(folder/'predictions.npz',allow_pickle=False) as values:
        required={'quantile_levels','model_quantile_predictions','raw_quantile_predictions',
                  'standardized_quantile_predictions'}
        if not required.issubset(values.files): raise ValueError('Foundation quantile evidence missing')
        if not np.array_equal(values['quantile_levels'],EXPECTED_QUANTILES):
            raise ValueError('Foundation quantile grid differs from the official model')
        shape=(*values['y_pred'].shape,21)
        for key in required-{'quantile_levels'}:
            if values[key].shape!=shape or not np.isfinite(values[key]).all():
                raise ValueError('Foundation quantile arrays are misshaped/nonfinite')
        model_quantiles=values['model_quantile_predictions'];p=shape[1]
        if not np.array_equal(model_quantiles[:,:,10],values['model_y_pred']):
            raise ValueError('Foundation point predictions are not the declared median')
        scale=manifest['scaler']
        standardized=model_quantiles*np.sqrt(p)
        raw=standardized*np.asarray(scale['std'])[None,:,None]+np.asarray(scale['mean'])[None,:,None]
        if (not np.allclose(values['standardized_quantile_predictions'],standardized,rtol=1e-10,atol=1e-12)
                or not np.allclose(values['raw_quantile_predictions'],raw,rtol=1e-10,atol=1e-12)):
            raise ValueError('Foundation quantile evaluation scales disagree')
    audit.update(protocol=protocol,model=PROTOCOLS[protocol]['name'],
                 foundation_assets_sha256=sha256(folder/'foundation_assets.json'),
                 zero_shot=True,weights_sha256=WEIGHTS_SHA256,source_commit=SOURCE_COMMIT,
                 quantiles_checked_per_prediction=21)
    return audit


def validate_spec(spec):
    required={'name','datasets','horizon','seed','protocols','pins','defaults'}
    if set(spec)!=required: raise ValueError(f'Foundation suite keys must be exactly {sorted(required)}')
    if spec['pins']!=PINS: raise ValueError('Foundation suite source/weight pins differ from the implementation')
    if not spec['datasets'] or len(set(spec['datasets']))!=len(spec['datasets']):
        raise ValueError('Foundation datasets must be nonempty and unique')
    if any(not isinstance(name,str) or not name.replace('_','').isalnum() for name in spec['datasets']):
        raise ValueError('Invalid dataset identifier')
    if spec['protocols']!=['matched32','native_raw512']:
        raise ValueError('Both prespecified zero-shot input protocols must be reported in fixed order')
    if spec['horizon']!=4 or spec['seed']!=20261127:
        raise ValueError('This formal foundation suite fixes D=4 and one inference seed=20261127')
    defaults=spec['defaults']
    for key,value in {'suite_role':'benchmark','device':'cuda','foundation_dtype':'float32',
                      'lookback':32,'clip':3.0,'debug':True}.items():
        if defaults.get(key)!=value: raise ValueError(f'This formal foundation suite fixes {key}={value}')
    reserved={'dataset','horizon','seed','foundation_protocol','evaluation_split','foundation_batch_origins_actual'}
    if reserved.intersection(defaults): raise ValueError('Task identity cannot be overridden in defaults')


def run(spec,output,dependency_root=None):
    validate_spec(spec)
    output=Path(output)
    defaults=dict(spec['defaults'])
    if dependency_root is not None: defaults['foundation_dependency_root']=str(dependency_root)
    assets=current_assets(defaults)
    datasets={}
    for name in spec['datasets']:
        path=Path(defaults.get('data_root','data'))/f'{name}.csv'
        digest=sha256(path)
        source=path.with_suffix('.source.json')
        if source.exists() and read_json(source).get('sha256')!=digest:
            raise ValueError(f'Dataset source metadata hash differs: {name}')
        datasets[name]={'csv_sha256':digest,'source_metadata_sha256':sha256(source) if source.exists() else None}
    jobs=[{'dataset':dataset,'horizon':spec['horizon'],'seed':spec['seed'],'protocol':protocol,
           'model':PROTOCOLS[protocol]['name']} for dataset in spec['datasets'] for protocol in spec['protocols']]
    design={'format_version':1,'specification':spec,'effective_defaults':defaults,
        'assets':asset_identity(assets),'datasets':datasets,'jobs':jobs,
        'training_steps_per_job':0,'inference_seed_count':1,'training_seed_replicates':0,
        'protocol_policy':'Both fixed protocols are reported; no test selection and no task-specific fine-tuning',
        'comparison_scope':'matched32 aligns original input values; native_raw512 has different context/preprocessing; neither matches supervised pretraining budget'}
    design_path=output/'foundation_suite_manifest.json'
    if design_path.exists():
        if read_json(design_path)!=design: raise ValueError('Foundation suite/config/assets/data changed; use a new output root')
    elif output.exists() and any(output.iterdir()):
        raise ValueError('Nonempty output root has no matching foundation manifest; do not adopt partial outputs')
    else:
        save_json(design_path,design)
    expected_paths={output/f"{job['dataset']}_D{job['horizon']}_s{job['seed']}"/job['protocol']/'metrics.json'
                    for job in jobs}
    foreign=set(output.rglob('metrics.json'))-expected_paths
    if foreign: raise ValueError('Foundation output root contains unplanned evaluation tasks')
    completed=[]
    for job in jobs:
        cfg={**defaults,'dataset':job['dataset'],'horizon':job['horizon'],'seed':job['seed']}
        folder=output/f"{job['dataset']}_D{job['horizon']}_s{job['seed']}"/job['protocol']
        def validator():
            audit=verify_foundation_run(folder,cfg,job['protocol'],assets,allow_running=True)
            if read_json(folder/'metrics.json')['data_sha256']!=datasets[job['dataset']]['csv_sha256']:
                raise ValueError('Foundation job used a different dataset snapshot')
            return audit
        try:
            completed_job(folder,'metrics.json',
                lambda:evaluate_foundation(cfg,folder,job['protocol'],'test'),validator=validator)
            completed.append({**job,**validator(),'path':str(folder)})
            save_json(output/'foundation_progress.json',{'status':'running','completed':len(completed),
                'expected':len(jobs),'validated_jobs':completed})
        except BaseException as error:
            save_json(output/'foundation_progress.json',{'status':'failed','completed':len(completed),
                'expected':len(jobs),'failed_job':job,'error':str(error),'validated_jobs':completed})
            raise
    if len(completed)!=len(jobs): raise AssertionError('Foundation suite coverage incomplete')
    save_json(output/'foundation_registry.json',completed)
    report={'status':'complete','evaluation_count':len(completed),'expected_evaluation_count':len(jobs),
        'dataset_count':len(spec['datasets']),'protocols':spec['protocols'],'inference_seed_count':1,
        'training_seed_replicates':0,'training_steps_per_job':0,
        'heldout_predictions_checked':sum(row['predictions_checked'] for row in completed),
        'counting_unit':'one output vector at one origin in one protocol evaluation, not distinct raw observations',
        'manifest_sha256':sha256(design_path),'registry_sha256':sha256(output/'foundation_registry.json'),
        'evaluations':completed}
    save_json(output/'foundation_suite_complete.json',report)
    save_json(output/'foundation_progress.json',{'status':'complete','completed':len(completed),'expected':len(jobs)})
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/foundation_suite.yaml')
    parser.add_argument('--output',default='results/foundation')
    parser.add_argument('--dependency-root',help='Optional isolated Linux dependency directory override')
    args=parser.parse_args()
    run(yaml.safe_load(Path(args.config).read_text(encoding='utf-8')),args.output,args.dependency_root)
