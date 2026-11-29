"""Opt-in two-metric selection; synthetic fixtures are never benchmark results."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import rememtree.baselines as baselines
from rememtree.data import load_dataset
from rememtree.evaluate_baseline import evaluate_baseline

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from verify_artifacts import verify_evaluation

METRIC='validation_minimax_mse_mae'
SOURCE_ROOT=baselines.DEFAULT_TSLIB_ROOT
if not (SOURCE_ROOT/baselines.SOURCE_MANIFEST).exists():
    SOURCE_ROOT=ROOT.parent/'ReMemTree'/'third_party'/'Time-Series-Library'


@pytest.fixture
def tiny_architecture(monkeypatch):
    """Mock only upstream source/class; real training, serialization and adapter."""
    class TestDouble(nn.Module):
        def __init__(self,cfg):
            super().__init__();self.p=cfg.enc_in
            self.linear=nn.Linear(cfg.seq_len*cfg.enc_in,cfg.enc_in)
        def forward(self,x,*unused):
            return self.linear(x.reshape(len(x),-1)).reshape(len(x),1,self.p)
    monkeypatch.setattr(baselines,'verify_tslib',lambda root:{
        'archive_sha256':'minimax-test-double-source','commit':baselines.TSLIB_COMMIT})
    monkeypatch.setattr(baselines,'_official_model_class',lambda name,root:TestDouble)


@pytest.fixture
def fixture_data(tmp_path):
    values=np.random.default_rng(981).normal(size=(100,2))
    values[70:80]+=12.  # Validation truth is intentionally outside the clip.
    values[80:]+=1000.  # No training/selection forward pass may touch these rows.
    frame=pd.DataFrame(values,columns=['a','b']);frame.insert(0,'date',np.arange(len(values)))
    frame.to_csv(tmp_path/'fixture.csv',index=False)
    cfg={'dataset':'fixture','data_root':str(tmp_path),'lookback':4,'horizon':4,
         'baseline':'DLinear','seed':981,'device':'cpu','debug':True,'threads':1,
         'steps':3,'validate_every':1,'batch_size':4,'eval_batch_size':8}
    segments,scaler,_=load_dataset('fixture',tmp_path,4,4)
    return cfg,segments,scaler


def test_formula_uses_fixed_positive_source_scales_not_the_current_errors():
    config={'selection_metric':METRIC,'selection_mse_normalizer':2.,'selection_mae_normalizer':.25}
    normalizers=baselines.baseline_selection_normalizers(config)
    # MSE prefers the second candidate, but its relative MAE is worse.
    candidates=[(.6,.1),(.4,.2)]
    observed=[baselines.validation_minimax_score(mse,mae,normalizers) for mse,mae in candidates]
    assert observed==[.4,.8]
    assert normalizers=={'mse':2.,'mae':.25}
    assert config=={'selection_metric':METRIC,'selection_mse_normalizer':2.,'selection_mae_normalizer':.25}


@pytest.mark.parametrize('key',['selection_mse_normalizer','selection_mae_normalizer'])
@pytest.mark.parametrize('value',[0.,-1.,float('inf'),float('nan'),True,'1',None])
def test_invalid_scales_fail_before_source_data_or_output(tmp_path,monkeypatch,key,value):
    def forbidden(*args,**kwargs):pytest.fail('Invalid scales must fail before source/data access')
    monkeypatch.setattr(baselines,'load_dataset',forbidden)
    monkeypatch.setattr(baselines,'verify_tslib',forbidden)
    config={'selection_metric':METRIC,'selection_mse_normalizer':1.,'selection_mae_normalizer':1.,key:value}
    with pytest.raises(ValueError,match='Minimax'):
        baselines.train_baseline(config,tmp_path/'not_created')
    assert not (tmp_path/'not_created').exists()


@pytest.mark.parametrize('missing',['selection_mse_normalizer','selection_mae_normalizer'])
def test_missing_fixed_scale_is_not_inferred_from_validation(tmp_path,missing):
    config={'selection_metric':METRIC,'selection_mse_normalizer':1.,'selection_mae_normalizer':1.}
    del config[missing]
    with pytest.raises(ValueError,match='both fixed selection normalizers'):
        baselines.train_baseline(config,tmp_path/'not_created')
    assert not (tmp_path/'not_created').exists()


def test_conflicting_metrics_select_minimax_keep_real_mse_and_earliest_tie(
        tmp_path,fixture_data,tiny_architecture,monkeypatch):
    config,segments,scaler=fixture_data
    truth=(segments['val'].raw[4:]-scaler.mean)/scaler.std
    error0=np.zeros_like(truth);error0.flat[0]=3.
    error1=np.full_like(truth,.5)
    predictions=[(truth+e)/math.sqrt(2) for e in (error0,error1,error0)]
    calls=[]
    def controlled(_model,segment,_batchsize=128):
        assert segment.name=='val'
        index=len(calls) if len(calls)<3 else 0
        calls.append(segment.name)
        return predictions[index].copy()
    monkeypatch.setattr(baselines,'predict_baseline',controlled)
    config.update(selection_metric=METRIC,selection_mse_normalizer=1.,selection_mae_normalizer=.4)
    output=tmp_path/'conflict';path=baselines.train_baseline(config,output)
    _,payload=baselines.checkpoint_load_baseline(path)
    summary=json.loads((output/'training_summary.json').read_text())
    saved=json.loads((output/'config.json').read_text())
    log=pd.read_csv(output/'train_log.csv')
    assert calls==['val']*5
    # Independent errors on the UNCLIPPED standardized truth, not the bounded labels.
    actual_mse=[float(np.mean((p*math.sqrt(2)-truth)**2)) for p in predictions]
    actual_mae=[float(np.mean(np.abs(p*math.sqrt(2)-truth))) for p in predictions]
    scores=[max(mse,mae/.4) for mse,mae in zip(actual_mse,actual_mae)]
    assert actual_mse[1]<actual_mse[0] and actual_mae[1]>actual_mae[0]
    assert scores[0]==scores[2]<scores[1]
    assert summary['best_step']==payload['best_step']==1
    np.testing.assert_allclose(log.val_standardized_mse,actual_mse,rtol=1e-14)
    np.testing.assert_allclose(log.val_standardized_mae,actual_mae,rtol=1e-14)
    np.testing.assert_allclose(log.val_selection_score,scores,rtol=1e-14)
    np.testing.assert_allclose(log.val_selection_mse,actual_mse,rtol=1e-14)
    bounded=float(np.mean((predictions[0]-segments['val'].y[4:])**2))
    assert payload['val_mse']==summary['best_val_mse_model_scale']==bounded
    for artifact in (payload,summary):
        assert artifact['best_val_selection_mse']==artifact['val_standardized_mse']==actual_mse[0]
        assert artifact['best_val_selection_score']==artifact['val_selection_score']==scores[0]
        assert artifact['val_standardized_mae']==actual_mae[0]
        assert artifact['selection_normalizers']=={'mse':1.,'mae':.4}
    assert payload['val_selection_mse']==actual_mse[0]
    assert saved==payload['training_config']
    for artifact in (saved,payload['model_config']):
        assert artifact['selection_metric']==METRIC
        assert artifact['selection_normalizers']=={'mse':1.,'mae':.4}
        assert artifact['protocol']==baselines.baseline_protocol(config)
    reload=json.loads((output/'reload_check.json').read_text())
    assert reload['passed'] and reload['max_abs_diff']==0 and reload['predictions_checked']==len(truth)


@pytest.mark.parametrize('name',baselines.SUPPORTED_BASELINES)
def test_all_adapters_disclose_the_same_fixed_selector(name,tiny_architecture):
    config={'baseline':name,'lookback':64,'horizon':4,'selection_metric':METRIC,
            'selection_mse_normalizer':2.,'selection_mae_normalizer':.3}
    model=baselines.build_baseline(config,3)
    assert model.model_config['selection_metric']==METRIC
    assert model.model_config['selection_normalizers']=={'mse':2.,'mae':.3}
    assert model.model_config['protocol']==baselines.baseline_protocol(config)
    assert 'selection_metric' not in baselines.PROTOCOL


def test_new_selection_leaves_training_and_rng_identical_to_mse_when_winner_agrees(
        tmp_path,fixture_data,tiny_architecture):
    cfg,_,_=fixture_data
    old_path=baselines.train_baseline({**cfg,'selection_metric':'standardized_unclipped_mse'},tmp_path/'mse')
    new_path=baselines.train_baseline({**cfg,'selection_metric':METRIC,
        'selection_mse_normalizer':1.,'selection_mae_normalizer':1e12},tmp_path/'minimax')
    old=baselines.checkpoint_load_baseline(old_path)[1];new=baselines.checkpoint_load_baseline(new_path)[1]
    assert old['best_step']==new['best_step']
    assert old['val_mse']==new['val_mse'] and old['val_selection_mse']==new['val_selection_mse']
    assert old['rng_window_json']==new['rng_window_json']
    assert torch.equal(old['rng_torch'],new['rng_torch'])
    assert all(torch.equal(value,new['state_dict'][key]) for key,value in old['state_dict'].items())
    left=pd.read_csv(old_path.parent/'train_log.csv');right=pd.read_csv(new_path.parent/'train_log.csv')
    original=[column for column in left.columns if column!='seconds']
    pd.testing.assert_frame_equal(left[original],right[original],check_exact=True)
    assert 'best_val_selection_score' not in old
    assert 'selection_normalizers' not in old['training_config']
    assert 'val_standardized_mae' not in left


def test_real_saved_model_reload_evaluation_and_metadata_tamper_rejection(
        tmp_path,fixture_data,tiny_architecture,monkeypatch):
    cfg,segments,scaler=fixture_data
    cfg.update(selection_metric=METRIC,selection_mse_normalizer=2.,selection_mae_normalizer=.3)
    path=baselines.train_baseline(cfg,tmp_path/'real_adapter_flow')
    model,payload=baselines.checkpoint_load_baseline(path)
    prediction=baselines.predict_baseline(model,segments['val'],8)
    fresh=baselines.predict_baseline(baselines.checkpoint_load_baseline(path)[0],segments['val'],8)
    assert np.array_equal(prediction,fresh)
    error=prediction*np.sqrt(2)-(segments['val'].raw[4:]-scaler.mean)/scaler.std
    assert payload['val_standardized_mse']==float(np.mean(error**2))
    assert payload['val_standardized_mae']==float(np.mean(np.abs(error)))
    assert payload['best_val_selection_score']==max(np.mean(error**2)/2.,np.mean(np.abs(error))/.3)
    result=evaluate_baseline(path,tmp_path/'validation_evaluation',split_name='val')
    selection=result['checkpoint_selection']
    assert selection=={'metric':METRIC,'normalizers':{'mse':2.,'mae':.3},
                       'validation_mse':payload['val_standardized_mse'],
                       'validation_mae':payload['val_standardized_mae'],
                       'score':payload['best_val_selection_score'],'best_step':payload['best_step']}
    audit=verify_evaluation(tmp_path/'validation_evaluation/metrics.json',checkpoint=path)
    assert audit['source_targets_verified'] and audit['predictions_checked']==len(error)
    for key in ('selection_metric','selection_mse_normalizer','selection_mae_normalizer','selection_normalizers'):
        with pytest.raises(ValueError,match='cannot change trained task'):
            evaluate_baseline(path,tmp_path/'reject_override',split_name='val',overrides={key:1.})
    # Metadata mismatches must fail before importing a model/source, rather than
    # quietly changing the meaning of an existing validation-selected checkpoint.
    def forbidden(*args,**kwargs):pytest.fail('Corrupt selection metadata must fail before model/source loading')
    monkeypatch.setattr(baselines,'verify_tslib',forbidden)
    mutations=[('best_val_selection_score',7.),('best_val_selection_mse',7.),
               ('val_standardized_mae',700.),('selection_normalizers',{'mse':3.,'mae':.3}),
               ('selection_metric','model_scale')]
    for index,(key,value) in enumerate(mutations):
        changed=deepcopy(payload);changed[key]=value;broken=tmp_path/f'broken{index}.pt';torch.save(changed,broken)
        with pytest.raises(ValueError,match='Minimax checkpoint'):
            baselines.checkpoint_load_baseline(broken)


@pytest.mark.skipif(not (SOURCE_ROOT/baselines.SOURCE_MANIFEST).exists(),reason='Pinned official source unavailable')
def test_actual_official_dlinear_minimax_checkpoint_reload_and_score(tmp_path):
    values=np.random.default_rng(35).normal(size=(140,3));values[98:112]+=5.
    frame=pd.DataFrame(values,columns=['a','b','c']);frame.insert(0,'date',np.arange(len(values)))
    frame.to_csv(tmp_path/'fixture.csv',index=False)
    cfg={'dataset':'fixture','data_root':str(tmp_path),'lookback':64,'horizon':4,'clip':6.,
         'baseline':'DLinear','tslib_root':str(SOURCE_ROOT),'seed':35,'device':'cpu','debug':True,
         'threads':1,'steps':3,'validate_every':1,'batch_size':4,'eval_batch_size':8,
         'selection_metric':METRIC,'selection_mse_normalizer':2.,'selection_mae_normalizer':.4}
    checkpoint=baselines.train_baseline(cfg,tmp_path/'official')
    model,payload=baselines.checkpoint_load_baseline(checkpoint,source_root=SOURCE_ROOT)
    segments,scaler,_=load_dataset('fixture',tmp_path,64,4,6.)
    prediction=baselines.predict_baseline(model,segments['val'],8)
    error=prediction*np.sqrt(3)-(segments['val'].raw[4:]-scaler.mean)/scaler.std
    mse=float(np.mean(error**2));mae=float(np.mean(np.abs(error)))
    assert payload['val_standardized_mse']==mse and payload['val_standardized_mae']==mae
    assert payload['best_val_selection_score']==max(mse/2.,mae/.4)
    log=pd.read_csv(checkpoint.parent/'train_log.csv')
    assert payload['best_step']==int(log.sort_values(['val_selection_score','step']).iloc[0]['step'])
