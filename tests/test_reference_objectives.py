"""Causal anchored reference, bounded training objectives and dual validation."""
import importlib
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from rememtree.data import load_dataset
from rememtree.evaluate import evaluate
from rememtree.model import ModelConfig,ReMemTree
from rememtree.train import (checkpoint_load,dense_predict,fit_reference,fit_ridge,
                            remem_supervised_loss,validation_minimax_score)


@pytest.mark.parametrize('masked',[False,True])
def test_folded_ridge_equals_ridge_with_persistence_regularization_center(masked):
    rng=np.random.default_rng(83);p,L=3,4
    x=rng.normal(size=(50,p*L));y=rng.normal(size=(50,p));lam=.7
    mask=np.ones_like(y,dtype=bool)
    if masked:
        mask[::3,0]=False;mask[::4,1]=False;y[~mask]=np.nan
    weight=fit_reference(x,y,lam,mask,base_mode='persistence_delta',lookback=L)
    design=np.column_stack([x,np.ones(len(x))])
    prior=np.zeros_like(weight);prior[np.arange(p),np.arange(p)]=math.sqrt(L)
    # Independent normal-equation solution: penalize distance from W0, not W.
    expected=[]
    for j in range(p):
        valid=mask[:,j];matrix=design[valid]
        expected.append(np.linalg.solve(matrix.T@matrix+lam*np.eye(matrix.shape[1]),
                                        matrix.T@y[valid,j]+lam*prior[j]))
    np.testing.assert_allclose(weight,np.array(expected),rtol=2e-13,atol=2e-13)
    delta=fit_ridge(x,y-x[:,:p]*math.sqrt(L),lam,mask)
    np.testing.assert_allclose(design@weight.T,x[:,:p]*math.sqrt(L)+design@delta.T,atol=2e-14)
    assert np.isfinite(weight).all()


def test_current_anchor_uses_past_fill_and_never_missing_future_labels(tmp_path):
    values=np.column_stack([np.arange(80,dtype=float),np.arange(80,dtype=float)*2])
    values[4:7,0]=np.nan;values[7,0]=900
    frame=pd.DataFrame(values,columns=['a','b']);frame.insert(0,'date',np.arange(80))
    path=tmp_path/'weather_clean.csv';frame.to_csv(path,index=False)
    segments,scaler,_=load_dataset('weather_clean',tmp_path,3,2)
    train=segments['train'];x=train.inputs()[:train.n_origins]
    expected_current=scaler.transform(np.array([3.,12.]))
    np.testing.assert_allclose(x[6,:2]*math.sqrt(3),expected_current,rtol=0,atol=1e-15)
    # Targets at origins 2/3/4 refer to unobserved rows 4/5/6 and stay masked.
    mask=train.label_mask[2:]
    assert not mask[2:5,0].any() and train.raw[6,0]==3 and train.raw[7,0]==900
    y=train.y[2:].copy();y[~mask]=np.nan
    a=fit_reference(x,y,.3,mask,base_mode='persistence_delta',lookback=3)
    y[~mask]=1e100
    b=fit_reference(x,y,.3,mask,base_mode='persistence_delta',lookback=3)
    np.testing.assert_array_equal(a,b)
    # Fixed same training scaler: modifying a later raw input cannot alter past input windows.
    frame.loc[7,'a']=-900;frame.to_csv(path,index=False)
    changed,_,_=load_dataset('weather_clean',tmp_path,3,2,scaler=scaler)
    np.testing.assert_array_equal(train.inputs()[:7],changed['train'].inputs()[:7])


def test_base_mode_has_identical_inference_shapes_costs_and_numpy_execution(tmp_path):
    config=dict(p=4,lookback=3,feature_dim=3,state_dim=5,basis='complete',
                encoder_init='unit_norm',readout_mode='directional')
    torch.manual_seed(41);level=ReMemTree(ModelConfig(**config)).double()
    torch.manual_seed(41);anchor=ReMemTree(ModelConfig(**config,base_mode='persistence_delta')).double()
    for name,value in level.state_dict().items():
        torch.testing.assert_close(anchor.state_dict()[name],value,rtol=0,atol=0)
    rng=np.random.default_rng(81);x=rng.normal(size=(40,12));target=rng.normal(size=(40,4))
    weight=fit_reference(x,target,.2,base_mode='persistence_delta',lookback=3)
    level.set_base(weight);anchor.set_base(weight)
    xx=torch.tensor(x[:14].reshape(2,7,12))
    torch.testing.assert_close(anchor(xx),level(xx),rtol=0,atol=0)
    frozen=anchor.export_numpy();old=level.export_numpy()
    assert frozen.cost_model()==old.cost_model()
    assert set(frozen.weights)==set(old.weights)
    for name in frozen.weights:np.testing.assert_array_equal(frozen.weights[name],old.weights[name])
    np.testing.assert_allclose(frozen.base(x),anchor.base(torch.tensor(x)).numpy(),atol=1e-13)
    assert np.all(np.linalg.norm(frozen.base(x*1e6),axis=-1)<=anchor.cfg.r_b+1e-12)
    # Missing new metadata in an old checkpoint must remain a level reference.
    old_config=level.cfg.to_dict();del old_config['base_mode']
    checkpoint=tmp_path/'legacy.pt';torch.save({'model_config':old_config,'state_dict':level.float().state_dict()},checkpoint)
    loaded,_=checkpoint_load(checkpoint)
    assert loaded.cfg.base_mode=='level'
    torch.testing.assert_close(loaded(xx.float()),level(xx.float()),rtol=0,atol=0)


def test_default_reference_and_loss_are_exact_legacy_operations():
    rng=np.random.default_rng(1);x=rng.normal(size=(50,6));y=rng.normal(size=(50,2))
    np.testing.assert_array_equal(fit_reference(x,y,.7),fit_ridge(x,y,.7))
    prediction=torch.tensor(x);target=torch.tensor(rng.normal(size=x.shape))
    supervised,mse=remem_supervised_loss(prediction,target)
    torch.testing.assert_close(supervised,(prediction-target).square().sum(-1).mean(),rtol=0,atol=0)
    torch.testing.assert_close(mse,(prediction-target).square().mean(),rtol=0,atol=0)


def test_mixed_loss_masks_nonfinite_targets_before_square_and_has_correct_gradient():
    prediction=torch.tensor([[.3,.6],[.1,-.2]],dtype=torch.float64,requires_grad=True)
    target=torch.tensor([[float('nan'),1.],[float('inf'),float('nan')]],dtype=torch.float64)
    mask=torch.tensor([[False,True],[False,False]])
    objective,mse=remem_supervised_loss(prediction,target,mask,'mixed_mse_mae')
    error=-.4
    expected=2*(.8*error**2+.2*(math.sqrt(error**2+.01**2)-.01))
    assert float(objective.detach())==pytest.approx(expected,rel=1e-14)
    assert float(mse.detach())==pytest.approx(error**2,rel=1e-14)
    objective.backward()
    gradient=2*(.8*2*error+.2*error/math.sqrt(error**2+.01**2))
    assert prediction.grad[0,1].item()==pytest.approx(gradient,rel=1e-14)
    assert torch.count_nonzero(prediction.grad[~mask])==0 and torch.isfinite(prediction.grad).all()
    prediction.grad=None
    empty,empty_mse=remem_supervised_loss(prediction,target,torch.zeros_like(mask),'mixed_mse_mae')
    assert empty.item()==empty_mse.item()==0
    empty.backward();assert torch.count_nonzero(prediction.grad)==0


@pytest.mark.parametrize('normalizers',[{'mse':0.,'mae':1.},{'mse':1.,'mae':float('inf')},
                                     {'mse':True,'mae':1.},{'mse':1.,'mae':-1.}])
def test_invalid_fixed_selection_normalizers_rejected(normalizers):
    with pytest.raises(ValueError,match='normalizers'):
        validation_minimax_score(.1,.1,normalizers)


def fixture_config(tmp_path):
    values=np.random.default_rng(5).normal(size=(100,3))*.1;values[70:80]=0
    frame=pd.DataFrame(values,columns=['a','b','c']);frame.insert(0,'date',np.arange(100))
    frame.to_csv(tmp_path/'fixture.csv',index=False)
    return {'dataset':'fixture','data_root':str(tmp_path),'lookback':2,'horizon':1,
            'feature_dim':2,'state_dim':3,'device':'cpu','seed':3,'steps':3,
            'validate_every':1,'burn_in':1,'score_length':2,'batch_size':2,
            'basis':'complete','zero_readout_init':True,'encoder_init':'unit_norm','readout_mode':'directional',
            'base_mode':'persistence_delta','training_loss':'mixed_mse_mae',
            'selection_metric':'validation_minimax_mse_mae','selection_mse_normalizer':1.,'selection_mae_normalizer':.4}


def test_minimax_selects_actual_worst_relative_metric_and_preserves_early_tie(tmp_path,monkeypatch):
    module=importlib.import_module('rememtree.train');config=fixture_config(tmp_path)
    segments,scaler,_=load_dataset('fixture',tmp_path,2,1)
    target=segments['val'].y[1:];a=target.copy();a.flat[0]+=3
    b=target+.5
    predictions=[a,b,a];counter=0
    def controlled(_model,_segment):
        nonlocal counter
        i=counter if counter<3 else 0;counter+=1
        return predictions[i].copy()
    monkeypatch.setattr(module,'dense_predict',controlled)
    checkpoint=module.train(config,tmp_path/'run')
    _,payload=checkpoint_load(checkpoint)
    summary=json.loads((tmp_path/'run/training_summary.json').read_text())
    log=pd.read_csv(tmp_path/'run/train_log.csv')
    assert log.val_standardized_mse.iloc[1]<log.val_standardized_mse.iloc[0]
    assert log.val_standardized_mae.iloc[1]>log.val_standardized_mae.iloc[0]
    assert log.val_selection_score.iloc[0]==log.val_selection_score.iloc[2]<log.val_selection_score.iloc[1]
    assert summary['best_step']==payload['best_step']==1
    for artifact in (summary,payload):
        assert artifact['val_selection_score']==artifact['best_val_selection_score']==pytest.approx(log.val_selection_score.iloc[0])
        assert artifact['val_standardized_mse']==artifact['best_val_selection_mse']==pytest.approx(log.val_standardized_mse.iloc[0])
        assert artifact['val_standardized_mae']==pytest.approx(log.val_standardized_mae.iloc[0])
        assert artifact['selection_normalizers']=={'mse':1.,'mae':.4}
    reload=json.loads((tmp_path/'run/reload_check.json').read_text())
    assert reload['predictions_checked']==len(target) and reload['passed']


def test_real_anchor_mixed_training_reload_and_unmodified_inference_accounting(tmp_path):
    module=importlib.import_module('rememtree.train');config=fixture_config(tmp_path)
    checkpoint=module.train(config,tmp_path/'trained')
    model,payload=checkpoint_load(checkpoint)
    segments,scaler,_=load_dataset('fixture',tmp_path,2,1)
    prediction=dense_predict(model,segments['val'])*math.sqrt(3)
    truth=(segments['val'].raw[1:]-scaler.mean)/scaler.std
    mse=float(np.mean((prediction-truth)**2));mae=float(np.mean(np.abs(prediction-truth)))
    assert payload['val_standardized_mse']==pytest.approx(mse,rel=1e-14)
    assert payload['val_standardized_mae']==pytest.approx(mae,rel=1e-14)
    assert payload['best_val_selection_score']==max(mse,mae/.4)
    assert payload['reference_fit_accounting']['additional_inference_operations']==0
    assert payload['reference_fit_accounting']['additional_training_operation_units_upper']>0
    result=evaluate(checkpoint,tmp_path/'val_eval',variant='full_retain',split_name='val')
    assert result['base_mode']=='persistence_delta' and result['checkpoint_reload_test']['passed']
    with pytest.raises(ValueError,match='mechanism'):
        evaluate(checkpoint,tmp_path/'reject',split_name='val',overrides={'base_mode':'level'})
