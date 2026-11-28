"""Causal protocol tests and optional real official-weight integration checks.

The lightweight spy below tests interface wiring only. It is never used as a
benchmark model. The integration tests load the real pinned 478MB checkpoint.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from rememtree.data import Scaler, Segment
from rememtree.foundation import (ROOT,MODEL_ROOT,MODEL_MANIFEST,Chronos2Adapter,build_contexts,
                                 to_model_scale,load_pipeline,verify_model)
from rememtree.evaluate_foundation import evaluate_foundation


def segment_fixture(n=600):
    raw=np.column_stack((np.arange(n,dtype=float),2*np.arange(n,dtype=float)+1))
    scaler=Scaler(np.zeros(2),np.ones(2),clip=3.)
    return Segment('test',scaler.transform(raw),raw,np.arange(n).astype(str),0,32,3),scaler


def test_matched_values_order_padding_and_native_length_are_causal():
    segment,_=segment_fixture()
    matched=build_contexts(segment,[0,3,35],'matched32')
    assert matched[0].shape==(2,32)
    np.testing.assert_array_equal(matched[0][:,:-1],0)
    np.testing.assert_array_equal(matched[1][:,-4:],segment.y[:4].T.astype(np.float32))
    np.testing.assert_array_equal(matched[2],segment.y[4:36].T.astype(np.float32))
    native=build_contexts(segment,[0,3,550],'native_raw512')
    assert native[0].shape==(2,1) and native[1].shape==(2,4) and native[2].shape==(2,512)
    np.testing.assert_array_equal(native[2],segment.raw[39:551].T.astype(np.float32))
    original=build_contexts(segment,[3],'native_raw512')[0]
    segment.raw[4:]+=1e9
    np.testing.assert_array_equal(build_contexts(segment,[3],'native_raw512')[0],original)
    with pytest.raises(ValueError): build_contexts(segment,[segment.n_origins],'matched32')


def test_native_predictions_are_not_clipped_when_converted_for_metrics():
    scaler=Scaler(np.array([10.,20.]),np.array([2.,5.]),clip=3.)
    raw=np.array([[100.,-100.]])
    expected=(raw-scaler.mean)/scaler.std/np.sqrt(2)
    np.testing.assert_array_equal(to_model_scale(raw,scaler,'native_raw512'),expected)
    assert abs(expected).max()>3
    quantiles=np.repeat(raw[:,:,None],3,axis=2)
    np.testing.assert_array_equal(to_model_scale(quantiles,scaler,'native_raw512')[:,:,0],expected)


class PipelineSpy:
    quantiles=[.1,.5,.9]
    model_prediction_length=1024
    def predict(self,contexts,**kwargs):
        self.kwargs=kwargs
        self.contexts=contexts
        horizon=kwargs['prediction_length']
        return [torch.tensor(np.tile(np.arange(horizon,dtype=np.float32),(item.shape[0],3,1)))
                +torch.tensor([10.,20.,30.])[None,:,None] for item in contexts]


def test_adapter_selects_last_step_median_and_forces_separate_groups():
    spy=PipelineSpy();adapter=Chronos2Adapter(spy,'matched32')
    median,quantiles=adapter.predict([np.zeros((2,32),dtype=np.float32)]*3,4)
    np.testing.assert_array_equal(median,np.full((3,2),23.))
    assert quantiles.shape==(3,2,3)
    assert spy.kwargs['prediction_length']==4
    assert spy.kwargs['cross_learning'] is False
    assert spy.kwargs['batch_size']==6
    assert spy.kwargs['limit_prediction_length'] is True
    assert 'future_covariates' not in spy.kwargs


DEPENDENCY_ROOT=ROOT/'third_party'/'foundation-deps'
OFFICIAL_READY=(MODEL_ROOT/MODEL_MANIFEST).exists() and DEPENDENCY_ROOT.exists()


@pytest.mark.skipif(not OFFICIAL_READY,reason='Fetch official Chronos-2 weights and isolated dependencies first')
def test_official_group_mask_blocks_cross_origin_information():
    torch.set_num_threads(2)
    pipeline,_=load_pipeline('cpu',dependency_root=DEPENDENCY_ROOT)
    adapter=Chronos2Adapter(pipeline,'matched32')
    captured=[]
    def inspect(module,args,kwargs):
        captured.append((kwargs['group_ids'].detach().cpu().numpy().copy(),
                         bool(torch.isnan(kwargs['future_covariates']).all())))
    hook=pipeline.model.register_forward_pre_hook(inspect,with_kwargs=True)
    a=np.stack([np.sin(np.arange(32)/5),np.cos(np.arange(32)/7)]).astype(np.float32)
    b=np.stack([np.sin(np.arange(32)/3),np.cos(np.arange(32)/4)]).astype(np.float32)
    first,_=adapter.predict([a,b],4)
    perturbed,_=adapter.predict([a,b+1e6],4)
    hook.remove()
    np.testing.assert_array_equal(first[0],perturbed[0])
    np.testing.assert_array_equal(captured[0][0],[0,0,1,1])
    assert all(missing for _,missing in captured)
    assert sum(parameter.numel() for parameter in pipeline.model.parameters())==119477664
    assert verify_model()['weights_bytes']==477930472


@pytest.mark.skipif(not OFFICIAL_READY,reason='Fetch official Chronos-2 weights and isolated dependencies first')
@pytest.mark.parametrize('protocol',['matched32','native_raw512'])
def test_official_saved_descriptor_reload_and_real_evaluator(tmp_path,protocol):
    data=tmp_path/'data';data.mkdir()
    t=np.arange(50)
    pd.DataFrame({'date':t.astype(str),'a':10+np.sin(t/5),'b':20+np.cos(t/6)}).to_csv(data/'unit.csv',index=False)
    config={'dataset':'unit','data_root':str(data),'lookback':32,'horizon':2,'device':'cpu','threads':2,
            'debug':True,'seed':83,'foundation_dependency_root':str(DEPENDENCY_ROOT),
            'foundation_batch_origins':4}
    output=tmp_path/'evaluation'
    metric=evaluate_foundation(config,output,protocol)
    assert metric['task_specific_training'] is False and metric['training_steps']==0
    assert metric['suite_role']=='foundation' and metric['n_origins']==8
    assert metric['resource_cost'] is None
    assert metric['cross_learning'] is False
    report=json.loads((output/'reload_check.json').read_text())
    assert report['predictions_checked']==8 and report['max_abs_diff']==0
    assert report['quantile_max_abs_diff']==0
    with np.load(output/'predictions.npz') as values:
        assert values['raw_quantile_predictions'].shape==(8,2,21)
        assert metric['mse']==np.mean((values['y_pred']-values['y_true'])**2)
    sys.path.insert(0,str(ROOT/'scripts'))
    from verify_artifacts import verify_evaluation
    assert verify_evaluation(output)['predictions_checked']==8
