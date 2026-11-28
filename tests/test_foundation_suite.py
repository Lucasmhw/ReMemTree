"""Formal orchestration tests use mocked inference, never pretend benchmark scores.

Real official-weight inference is covered by test_foundation.py. The optional
last test rechecks existing genuine local smoke artifacts without modifying them.
"""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from rememtree.data import load_dataset
from rememtree.evaluate_baseline import baseline_metrics
from rememtree.foundation import ROOT,MODEL_ID,MODEL_REVISION,SOURCE_COMMIT,WEIGHTS_SHA256,PROTOCOLS
from rememtree.utils import save_json,sha256

sys.path.insert(0,str(ROOT/'scripts'))
import run_foundation_suite as runner


@pytest.fixture
def prepared(tmp_path,monkeypatch):
    spec=yaml.safe_load((ROOT/'configs/foundation_suite.yaml').read_text())
    data=tmp_path/'data';data.mkdir()
    t=np.arange(60)
    for name in spec['datasets']:
        pd.DataFrame({'date':t.astype(str),'a':np.sin(t/6),'b':np.cos(t/8)}).to_csv(data/f'{name}.csv',index=False)
    spec['defaults']['data_root']=str(data)
    assets={'source':{'repository':'official source mock boundary','commit':SOURCE_COMMIT,
                     'archive_sha256':'a'*64,'files_sha256':{'source.py':'b'*64}},
            'model':{'model_id':MODEL_ID,'revision':MODEL_REVISION,'weights_sha256':WEIGHTS_SHA256,
                     'weights_bytes':477930472,'source_commit':SOURCE_COMMIT,
                     'files_sha256':{'model.safetensors':WEIGHTS_SHA256,'config.json':'c'*64}}}
    monkeypatch.setattr(runner,'current_assets',lambda cfg:copy.deepcopy(assets))
    calls=[]

    def mock_evaluate(config,folder,protocol,split):
        # Deliberately simple fixture predictions test artifact identity only.
        calls.append((config['dataset'],protocol))
        folder=Path(folder)
        segments,scaler,manifest=load_dataset(config['dataset'],config['data_root'],32,4,3.)
        segment=segments['test'];T,p=segment.n_origins,len(scaler.mean)
        cfg=runner.effective_config(config,protocol,p)
        descriptor={'foundation_config':{'model_type':'official_chronos2_zero_shot','model_id':MODEL_ID,
            'model_revision':MODEL_REVISION,'source_commit':SOURCE_COMMIT,'weights_sha256':WEIGHTS_SHA256,
            'protocol':protocol,'dtype':'float32'},'evaluation_config':cfg,'data_manifest':manifest,'training_steps':0}
        torch.save(descriptor,folder/'checkpoint.pt')
        digest=sha256(folder/'checkpoint.pt')
        prediction=np.zeros((T,p));raw_truth=segment.raw[4:]
        standardized_truth=(raw_truth-scaler.mean)/scaler.std
        levels=runner.EXPECTED_QUANTILES
        quantiles=np.zeros((T,p,21))
        raw_quantiles=quantiles*np.sqrt(p)*scaler.std[None,:,None]+scaler.mean[None,:,None]
        origin=np.arange(T)+segment.global_start
        np.savez(folder/'predictions.npz',y_true=standardized_truth,y_pred=prediction*np.sqrt(p),
            model_y_true=segment.y[4:],model_y_pred=prediction,raw_y_true=raw_truth,
            raw_y_pred=scaler.inverse(prediction),origin=origin,target_index=origin+4,
            target_date=segment.dates[4:].astype(str),quantile_levels=levels,
            model_quantile_predictions=quantiles,raw_quantile_predictions=raw_quantiles,
            standardized_quantile_predictions=quantiles*np.sqrt(p))
        metric=baseline_metrics(prediction,segment,scaler)
        metric.update(dataset=cfg['dataset'],horizon=4,seed=20261127,model=PROTOCOLS[protocol]['name'],
            model_family='Foundation',suite_role='benchmark',split='test',config=cfg,n_origins=T,
            column_order=manifest['columns'],data_sha256=manifest['sha256'],
            checkpoint_path=str(folder/'checkpoint.pt'),checkpoint_sha256=digest,
            weights_sha256=WEIGHTS_SHA256,weights_revision=MODEL_REVISION,upstream_commit=SOURCE_COMMIT,
            protocol=PROTOCOLS[protocol],training_steps=0,task_specific_training=False,
            pretrained_budget_comparable_to_supervised=False,cross_learning=False,future_covariates='none',
            parameters=119477664,resource_cost=None,total_objective=None)
        save_json(folder/'metrics.json',metric)
        save_json(folder/'config.json',cfg);save_json(folder/'data_manifest.json',manifest)
        save_json(folder/'foundation_assets.json',{**assets,'dtype':'float32','device':'cuda'})
        save_json(folder/'environment.json',{'foundation_versions':runner.DEPENDENCY_VERSIONS})
        save_json(folder/'reload_check.json',{'passed':True,'max_abs_diff':0,'quantile_max_abs_diff':0,
            'rtol':0,'atol':0,'verified_on':'test','predictions_checked':T,
            'checkpoint_sha256':digest,'weights_sha256':WEIGHTS_SHA256})
        return metric

    monkeypatch.setattr(runner,'evaluate_foundation',mock_evaluate)
    return spec,assets,calls


def test_ten_jobs_one_seed_and_validated_reuse(tmp_path,prepared):
    spec,_,calls=prepared
    output=tmp_path/'suite'
    report=runner.run(spec,output)
    assert len(calls)==report['evaluation_count']==10
    assert report['heldout_predictions_checked']==80
    assert report['inference_seed_count']==1 and report['training_seed_replicates']==0
    assert report['training_steps_per_job']==0
    assert set(calls)=={(name,protocol) for name in spec['datasets'] for protocol in spec['protocols']}
    assert runner.run(spec,output)['evaluation_count']==10
    assert len(calls)==10
    registry=json.loads((output/'foundation_registry.json').read_text())
    assert len(registry)==10 and {row['seed'] for row in registry}=={20261127}
    assert all(row['quantiles_checked_per_prediction']==21 for row in registry)
    with pytest.raises(ValueError,match='suite/config/assets/data changed'):
        runner.run(spec,output,dependency_root='different/dependency/path')
    assert len(calls)==10


def test_failed_partial_output_never_replaced(tmp_path,prepared,monkeypatch):
    spec,_,calls=prepared
    def interrupted(cfg,folder,protocol,split):
        calls.append('interrupted')
        (Path(folder)/'checkpoint.pt').write_bytes(b'interrupted descriptor')
        raise RuntimeError('simulated interruption')
    monkeypatch.setattr(runner,'evaluate_foundation',interrupted)
    output=tmp_path/'suite'
    with pytest.raises(RuntimeError,match='simulated interruption'): runner.run(spec,output)
    assert not (output/'foundation_suite_complete.json').exists()
    assert json.loads((output/'foundation_progress.json').read_text())['status']=='failed'
    with pytest.raises(RuntimeError,match='incomplete job'): runner.run(spec,output)
    assert calls==['interrupted']
    checkpoint=next(output.rglob('checkpoint.pt'))
    assert checkpoint.read_bytes()==b'interrupted descriptor'


@pytest.mark.parametrize('corruption',['protocol','assets','median','dependencies','descriptor'])
def test_completed_jobs_require_full_foundation_identity(tmp_path,prepared,corruption):
    spec,_,calls=prepared
    output=tmp_path/'suite';runner.run(spec,output)
    folder=output/'etth1_D4_s20261127'/'matched32'
    if corruption=='protocol':
        path=folder/'metrics.json';value=json.loads(path.read_text());value['protocol']['context_length']=512
        save_json(path,value)
    elif corruption=='assets':
        path=folder/'foundation_assets.json';value=json.loads(path.read_text());value['source']['files_sha256']['source.py']='changed'
        save_json(path,value)
    elif corruption=='dependencies':
        path=folder/'environment.json';value=json.loads(path.read_text());value['foundation_versions']['transformers']='5.0.0'
        save_json(path,value)
    elif corruption=='descriptor':
        path=folder/'checkpoint.pt';payload=torch.load(path,weights_only=True);payload['training_steps']=1
        torch.save(payload,path)
    else:
        path=folder/'predictions.npz'
        with np.load(path) as data: arrays={key:data[key] for key in data.files}
        arrays['model_quantile_predictions'][:,:,10]=99
        np.savez(path,**arrays)
    with pytest.raises(ValueError): runner.run(spec,output)
    assert len(calls)==10  # Never repair or overwrite a completed result silently.


def test_no_seed_replicates_or_protocol_selection(prepared):
    spec,_,_=prepared
    altered=copy.deepcopy(spec);altered['seeds']=[20261127,20261128]
    with pytest.raises(ValueError,match='keys must'): runner.validate_spec(altered)
    altered=copy.deepcopy(spec);altered['protocols']=['native_raw512']
    with pytest.raises(ValueError,match='Both prespecified'): runner.validate_spec(altered)
    altered=copy.deepcopy(spec);altered['seed']=20261128
    with pytest.raises(ValueError,match='one inference seed'): runner.validate_spec(altered)


@pytest.mark.parametrize('protocol',['matched32','native_raw512'])
def test_optional_genuine_foundation_smoke_artifact_regression(protocol):
    folder=ROOT/'results'/'foundation_debug'/f'illness_{protocol}'
    if not (folder/'metrics.json').exists(): pytest.skip('Local genuine smoke artifact unavailable')
    cfg=json.loads((folder/'config.json').read_text())
    # Old genuine descriptors use repo-relative paths. The test runs at repo cwd.
    report=runner.verify_foundation_run(folder,cfg,protocol)
    assert report['predictions_checked']==190 and report['quantiles_checked_per_prediction']==21
