"""Validation-scale selection tests; synthetic mocks are never benchmark results."""
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

import rememtree.baselines as baselines
from rememtree.data import load_dataset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_suite import validate_training

SOURCE_ROOT=baselines.DEFAULT_TSLIB_ROOT
if not (SOURCE_ROOT/baselines.SOURCE_MANIFEST).exists():
    SOURCE_ROOT=ROOT.parent/'ReMemTree'/'third_party'/'Time-Series-Library'


@pytest.fixture
def fixture_data(tmp_path):
    values=np.random.default_rng(138).normal(size=(100,2))
    values[70:80]=12.  # Raw validation values lie far outside the training clip.
    values[80:]+=1000.  # Never used by a forward pass or checkpoint decision.
    frame=pd.DataFrame(values,columns=['a','b']);frame.insert(0,'date',np.arange(len(values)))
    frame.to_csv(tmp_path/'fixture.csv',index=False)
    segments,scaler,_=load_dataset('fixture',tmp_path,4,4)
    cfg={'dataset':'fixture','data_root':str(tmp_path),'lookback':4,'horizon':4,
         'baseline':'DLinear','seed':138,'device':'cpu','debug':True,'threads':1,
         'steps':2,'validate_every':1,'batch_size':4,'eval_batch_size':8}
    return cfg,segments,scaler


@pytest.fixture
def tiny_architecture(monkeypatch):
    """Only the upstream class/source verifier is mocked; adapter/reload are real.

    This tiny linear module is a control-flow test double, not an implementation
    of DLinear and never presented as an official baseline experimental result.
    """
    class SelectionTestDouble(nn.Module):
        def __init__(self,cfg):
            super().__init__();self.p=cfg.enc_in
            self.linear=nn.Linear(cfg.seq_len*cfg.enc_in,cfg.enc_in)
        def forward(self,x,*unused):
            return self.linear(x.reshape(len(x),-1)).reshape(len(x),1,self.p)
    monkeypatch.setattr(baselines,'verify_tslib',lambda root:{'archive_sha256':'test-double-source',
                                                           'commit':baselines.TSLIB_COMMIT})
    monkeypatch.setattr(baselines,'_official_model_class',lambda name,root:SelectionTestDouble)


@pytest.mark.parametrize('metric,expected_step',[
    ('model_scale',2),('standardized_unclipped_mse',1)])
def test_conflicting_scales_choose_correct_step_and_preserve_selected_bounded_score(
        tmp_path,fixture_data,tiny_architecture,monkeypatch,metric,expected_step):
    cfg,segments,scaler=fixture_data
    bounded=segments['val'].y[4:]
    candidates=[bounded+1.,bounded.copy()]
    calls=[]
    def controlled_prediction(_model,segment,_batchsize=128):
        assert segment.name=='val'
        index=len(calls) if len(calls)<2 else expected_step-1
        calls.append(segment.name)
        return candidates[index].copy()
    monkeypatch.setattr(baselines,'predict_baseline',controlled_prediction)
    config={**cfg,'selection_metric':metric}
    output=tmp_path/metric
    checkpoint=baselines.train_baseline(config,output)
    _,payload=baselines.checkpoint_load_baseline(checkpoint)
    summary=json.loads((output/'training_summary.json').read_text())
    log=pd.read_csv(output/'train_log.csv')
    assert len(calls)==4 and calls==['val']*4
    assert payload['best_step']==summary['best_step']==expected_step
    selected_bounded=float(np.mean((candidates[expected_step-1]-bounded)**2))
    assert payload['val_mse']==summary['best_val_mse_model_scale']==selected_bounded
    # In the unclipped case, the saved bounded score is 1, even though another
    # step achieved bounded score 0. Reporting that other minimum would be false.
    assert list(log.val_mse)==[1.,0.]
    if metric=='standardized_unclipped_mse':
        truth=(segments['val'].raw[4:]-scaler.mean)/scaler.std
        expected=float(np.mean((candidates[0]*np.sqrt(2)-truth)**2))
        assert payload['val_selection_mse']==payload['best_val_selection_mse']==expected
        assert summary['best_val_selection_mse']==expected
        assert payload['selection_metric']==summary['selection_metric']==metric
        assert log.val_selection_mse.iloc[0]<log.val_selection_mse.iloc[1]
        for protocol in (payload['model_config']['protocol'],payload['training_config']['protocol'],summary['protocol']):
            assert protocol['selection_metric']==metric and 'UNCLIPPED' in protocol['validation_selection']
        assert payload['model_config']['selection_metric']==metric
    else:
        assert 'val_selection_mse' not in log.columns
        assert 'selection_metric' not in payload and 'val_selection_mse' not in payload
        assert 'best_val_selection_mse' not in summary
        assert payload['model_config']['protocol']==baselines.PROTOCOL
    assert 'selection_metric' not in baselines.PROTOCOL  # No global protocol mutation.
    assert json.loads((output/'reload_check.json').read_text())['max_abs_diff']==0
    assert validate_training(output,config,'DLinear')['summary']==summary


def test_unclipped_tie_retains_earliest_checkpoint(tmp_path,fixture_data,tiny_architecture,monkeypatch):
    cfg,segments,_=fixture_data
    prediction=segments['val'].y[4:]+1.
    monkeypatch.setattr(baselines,'predict_baseline',lambda model,segment,batchsize:prediction.copy())
    config={**cfg,'selection_metric':'standardized_unclipped_mse'}
    output=tmp_path/'tie'
    path=baselines.train_baseline(config,output)
    payload=baselines.checkpoint_load_baseline(path)[1]
    assert payload['best_step']==1
    assert validate_training(output,config,'DLinear')['summary']['best_step']==1


def test_default_and_explicit_bounded_mode_have_identical_training_and_schema(
        tmp_path,fixture_data,tiny_architecture):
    cfg,_,_=fixture_data
    first=baselines.train_baseline(cfg,tmp_path/'implicit')
    second=baselines.train_baseline({**cfg,'selection_metric':'model_scale'},tmp_path/'explicit')
    a=baselines.checkpoint_load_baseline(first)[1];b=baselines.checkpoint_load_baseline(second)[1]
    assert a['best_step']==b['best_step'] and a['val_mse']==b['val_mse']
    assert a['model_config']==b['model_config']
    assert set(a)==set(b)
    assert all(torch.equal(value,b['state_dict'][name]) for name,value in a['state_dict'].items())
    left=pd.read_csv(first.parent/'train_log.csv');right=pd.read_csv(second.parent/'train_log.csv')
    pd.testing.assert_frame_equal(left.drop(columns='seconds'),right.drop(columns='seconds'),check_exact=True)
    assert 'val_selection_mse' not in left.columns


@pytest.mark.parametrize('name',baselines.SUPPORTED_BASELINES)
def test_selection_disclosure_is_shared_by_every_official_adapter(name,tiny_architecture):
    cfg={'baseline':name,'lookback':64,'horizon':4,'selection_metric':'standardized_unclipped_mse'}
    model=baselines.build_baseline(cfg,3)
    assert model.model_config['selection_metric']=='standardized_unclipped_mse'
    assert model.model_config['protocol']['selection_metric']=='standardized_unclipped_mse'
    assert 'UNCLIPPED' in model.model_config['protocol']['validation_selection']
    assert model.model_config['official_config']['pred_len']==1


@pytest.mark.parametrize('value',['raw_mse','test_mse',None,[],False])
def test_invalid_selection_metric_fails_before_source_or_data_access(tmp_path,monkeypatch,value):
    def forbidden(*args,**kwargs):
        pytest.fail('Invalid selection option must fail before source/data access')
    monkeypatch.setattr(baselines,'verify_tslib',forbidden)
    monkeypatch.setattr(baselines,'load_dataset',forbidden)
    with pytest.raises(ValueError,match='selection_metric must be'):
        baselines.train_baseline({'selection_metric':value},tmp_path/'must-not-exist')
    assert not (tmp_path/'must-not-exist').exists()


@pytest.mark.skipif(not (SOURCE_ROOT/baselines.SOURCE_MANIFEST).exists(),reason='Pinned official source unavailable')
def test_actual_upstream_dlinear_unclipped_selection_and_fresh_reload(tmp_path):
    values=np.random.default_rng(92).normal(size=(140,3))
    values[98:112]+=9.
    frame=pd.DataFrame(values,columns=['a','b','c']);frame.insert(0,'date',np.arange(len(values)))
    frame.to_csv(tmp_path/'fixture.csv',index=False)
    config={'dataset':'fixture','data_root':str(tmp_path),'lookback':64,'horizon':4,'clip':6.,
        'baseline':'DLinear','tslib_root':str(SOURCE_ROOT),'seed':92,'device':'cpu','debug':True,
        'threads':1,'steps':3,'validate_every':1,'batch_size':4,'eval_batch_size':8,
        'selection_metric':'standardized_unclipped_mse'}
    output=tmp_path/'actual_upstream'
    checkpoint=baselines.train_baseline(config,output)
    model,payload=baselines.checkpoint_load_baseline(checkpoint,source_root=SOURCE_ROOT)
    segments,scaler,_=load_dataset('fixture',tmp_path,64,4,6.)
    predictions=baselines.predict_baseline(model,segments['val'],8)
    fresh=baselines.predict_baseline(baselines.checkpoint_load_baseline(checkpoint,source_root=SOURCE_ROOT)[0],segments['val'],8)
    assert np.array_equal(predictions,fresh)
    truth=(segments['val'].raw[4:]-scaler.mean)/scaler.std
    expected=float(np.mean((predictions*np.sqrt(3)-truth)**2))
    bounded=float(np.mean((predictions-segments['val'].y[4:])**2))
    assert payload['val_selection_mse']==pytest.approx(expected,rel=1e-14)
    assert payload['val_mse']==pytest.approx(bounded,rel=1e-14)
    log=pd.read_csv(output/'train_log.csv')
    winner=int(log.sort_values(['val_selection_mse','step']).iloc[0]['step'])
    assert payload['best_step']==winner
    assert validate_training(output,config,'DLinear')['summary']['best_step']==winner
