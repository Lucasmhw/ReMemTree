"""Missing target masks affect supervision, never forecast input availability."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from rememtree.train import (fit_ridge, remem_supervised_loss, training_label_mask,
                            require_observed_heldout, train, checkpoint_load, dense_predict)
from rememtree.baselines import (baseline_supervised_mse, train_baseline,
    checkpoint_load_baseline, predict_baseline, DEFAULT_TSLIB_ROOT, SOURCE_MANIFEST)
from rememtree.data import load_dataset


def _original_ridge(x,y,regularization):
    design=np.concatenate([x,np.ones((len(x),1))],axis=1)
    gram=design.T@design
    gram.flat[::len(gram)+1]+=regularization
    return np.linalg.solve(gram,design.T@y).T


def test_fully_observed_ridge_and_losses_are_bitwise_unchanged():
    rng=np.random.default_rng(902)
    x,y=rng.normal(size=(31,5)),rng.normal(size=(31,4))
    old=_original_ridge(x,y,.07)
    assert np.array_equal(fit_ridge(x,y,.07),old)
    assert np.array_equal(fit_ridge(x,y,.07,np.ones_like(y,dtype=bool)),old)
    prediction=torch.tensor(rng.normal(size=(3,7,4)),dtype=torch.float32,requires_grad=True)
    target=torch.tensor(rng.normal(size=(3,7,4)),dtype=torch.float32)
    old_mse=(prediction-target).square().mean()
    old_supervised=(prediction-target).square().sum(-1).mean()
    old_gradient=torch.autograd.grad(old_supervised,prediction,retain_graph=True)[0]
    for mask in (None,torch.ones_like(prediction,dtype=torch.bool)):
        supervised,mse=remem_supervised_loss(prediction,target,mask)
        assert torch.equal(mse,old_mse) and torch.equal(supervised,old_supervised)
        assert torch.equal(torch.autograd.grad(supervised,prediction,retain_graph=True)[0],old_gradient)
        baseline=baseline_supervised_mse(prediction,target,mask)
        assert torch.equal(baseline,old_mse)


def test_ridge_shares_solve_only_for_identical_masks_and_excludes_missing(monkeypatch):
    rng=np.random.default_rng(43)
    x,y=rng.normal(size=(19,4)),rng.normal(size=(19,5))
    mask=np.ones_like(y,dtype=bool)
    mask[[3,9],:2]=False
    mask[[4,6],2]=False
    expected=np.vstack([_original_ridge(x[mask[:,j]],y[mask[:,j],j:j+1],.3)
                        for j in range(y.shape[1])])
    poisoned=y.copy();poisoned[~mask]=np.nan
    solve=np.linalg.solve;calls=[]
    def counted(a,b):
        calls.append(b.shape[1]);return solve(a,b)
    monkeypatch.setattr(np.linalg,'solve',counted)
    fitted=fit_ridge(x,poisoned,.3,mask)
    assert calls==[2,1,2]
    np.testing.assert_allclose(fitted,expected,rtol=1e-12,atol=1e-12)
    mask[:,3]=False
    with pytest.raises(ValueError,match='no observed training labels'):
        fit_ridge(x,poisoned,.3,mask)


def test_masked_objectives_have_documented_different_normalizations():
    prediction=torch.tensor([[1.,2.,3.],[4.,5.,6.],[7.,8.,9.]],requires_grad=True)
    target=torch.zeros_like(prediction)
    mask=torch.tensor([[True,True,False],[True,False,False],[False,False,False]])
    target[~mask]=float('nan')
    supervised,mse=remem_supervised_loss(prediction,target,mask)
    # (3/2 * (1+4) + 3/1 * 16) / two nonempty vectors.
    assert supervised.item()==27.75 and mse.item()==9.25
    grad=torch.autograd.grad(supervised,prediction,retain_graph=True)[0]
    assert torch.equal(grad,torch.tensor([[1.5,3.,0.],[12.,0.,0.],[0.,0.,0.]]))
    baseline=baseline_supervised_mse(prediction,target,mask)
    assert baseline.item()==7.0  # (1+4+16) / three observed coordinates.
    grad=torch.autograd.grad(baseline,prediction)[0]
    torch.testing.assert_close(grad,torch.tensor([[2/3,4/3,0.],[8/3,0.,0.],[0.,0.,0.]]))


@pytest.mark.parametrize('objective',['remem','baseline'])
def test_empty_batch_is_differentiable_zero_and_regularization_is_separate(objective):
    prediction=torch.tensor([[2.,3.]],requires_grad=True)
    target=torch.full_like(prediction,float('nan'))
    mask=torch.zeros_like(prediction,dtype=torch.bool)
    loss=(remem_supervised_loss(prediction,target,mask)[0] if objective=='remem'
          else baseline_supervised_mse(prediction,target,mask))
    assert loss.item()==0 and loss.requires_grad
    assert torch.equal(torch.autograd.grad(loss,prediction,retain_graph=True)[0],torch.zeros_like(prediction))
    (loss+.1*prediction.square().sum()).backward()
    torch.testing.assert_close(prediction.grad,.2*prediction.detach())


def test_mask_uses_forecast_target_time_and_rejects_missing_heldout_truth():
    observed=np.ones((9,2),dtype=bool);observed[1,0]=False;observed[6,1]=False
    segment=SimpleNamespace(y=np.zeros((9,2)),label_mask=observed,horizon=3,name='val')
    mask=training_label_mask(segment)
    assert mask.shape==(6,2) and not mask[3,1] and mask[0].all()
    with pytest.raises(ValueError,match='missing held-out labels'): require_observed_heldout(segment)
    observed[6,1]=True
    assert training_label_mask(segment) is None  # Missing input-only history is not a target.
    require_observed_heldout(segment)


@pytest.fixture
def masked_loader(tmp_path):
    """Use a real finite causal input array; poison only ignored target entries.

    The real loader/Segment mask derivation has its own data tests. This fixture
    isolates training, including the t+D alignment and saved metadata contract.
    """
    data=tmp_path/'data';data.mkdir()
    t=np.arange(100)
    pd.DataFrame({'date':t.astype(str),'a':np.sin(t/8),'b':np.cos(t/7)}).to_csv(data/'unit.csv',index=False)
    segments,scaler,manifest=load_dataset('unit',data,4,2)
    original=segments['train']
    mask=np.ones_like(original.y,dtype=bool)
    mask[10,0]=False;mask[11,:]=False
    # A cached input array ensures artificial target poisoning is never fed to
    # the encoder; production data instead keeps finite filled placeholders.
    inputs=original.inputs()
    y=original.y.copy();y[~mask]=np.nan
    segments['train']=SimpleNamespace(name='train',y=y,raw=original.raw,dates=original.dates,
        global_start=original.global_start,lookback=4,horizon=2,n_origins=original.n_origins,
        label_mask=mask,inputs=lambda:inputs)
    return segments,scaler,manifest


def _smoke_config():
    return {'dataset':'unit','lookback':4,'horizon':2,'seed':411,'device':'cpu','debug':True,
            'feature_dim':3,'state_dim':4,'burn_in':2,'score_length':3,
            'steps':3,'validate_every':1,'batch_size':32,'eval_batch_size':16}


def test_remem_masked_training_checkpoint_and_reload(monkeypatch,tmp_path,masked_loader):
    import importlib
    module=importlib.import_module('rememtree.train')
    monkeypatch.setattr(module,'load_dataset',lambda *args,**kwargs:masked_loader)
    output=tmp_path/'remem'
    path=train(_smoke_config(),output)
    model,payload=checkpoint_load(path)
    first=dense_predict(model,masked_loader[0]['val'])
    second=dense_predict(checkpoint_load(path)[0],masked_loader[0]['val'])
    assert np.array_equal(first,second) and np.isfinite(first).all()
    summary=json.loads((output/'training_summary.json').read_text())
    assert summary['missing_label_training']['missing_target_coordinates']==3
    assert summary['missing_label_training']['all_missing_target_vectors']==1
    assert payload['missing_label_training']==summary['missing_label_training']
    assert 'sampled_all_missing_batches' in summary
    assert np.isfinite(pd.read_csv(output/'train_log.csv')['train_loss']).all()


@pytest.mark.skipif(not (DEFAULT_TSLIB_ROOT/SOURCE_MANIFEST).exists(),reason='Official TSLib source not downloaded')
def test_official_dlinear_masked_training_checkpoint_and_reload(monkeypatch,tmp_path,masked_loader):
    import rememtree.baselines as module
    monkeypatch.setattr(module,'load_dataset',lambda *args,**kwargs:masked_loader)
    output=tmp_path/'dlinear'
    cfg={**_smoke_config(),'baseline':'DLinear','moving_avg':3}
    path=train_baseline(cfg,output)
    model,payload=checkpoint_load_baseline(path)
    first=predict_baseline(model,masked_loader[0]['val'])
    second=predict_baseline(checkpoint_load_baseline(path)[0],masked_loader[0]['val'])
    assert np.array_equal(first,second) and np.isfinite(first).all()
    summary=json.loads((output/'training_summary.json').read_text())
    assert summary['missing_label_training']['missing_target_coordinates']==3
    assert summary['missing_label_training']['all_missing_target_vectors']==1
    assert payload['missing_label_training']==summary['missing_label_training']
    assert np.isfinite(pd.read_csv(output/'train_log.csv')['train_loss']).all()


@pytest.mark.parametrize('trainer',['remem','baseline'])
def test_training_rejects_missing_validation_before_optimization(monkeypatch,tmp_path,masked_loader,trainer):
    import importlib
    segments,scaler,manifest=masked_loader
    segment=segments['val']
    observed=np.ones_like(segment.y,dtype=bool);observed[-1,0]=False
    segments['val']=SimpleNamespace(name='val',y=segment.y,label_mask=observed,horizon=segment.horizon)
    if trainer=='baseline':
        module=importlib.import_module('rememtree.baselines')
        monkeypatch.setattr(module,'verify_tslib',lambda root:{})
        execute=train_baseline
    else:
        module=importlib.import_module('rememtree.train');execute=train
    monkeypatch.setattr(module,'load_dataset',lambda *args,**kwargs:(segments,scaler,manifest))
    with pytest.raises(ValueError,match='missing held-out labels'):
        execute(_smoke_config(),tmp_path/trainer)
    assert not (tmp_path/trainer/'checkpoint.pt').exists()


@pytest.mark.parametrize('trainer',['remem','baseline'])
def test_real_clean_loader_masks_reach_saved_training_contract(tmp_path,trainer):
    if trainer=='baseline' and not (DEFAULT_TSLIB_ROOT/SOURCE_MANIFEST).exists():
        pytest.skip('Official TSLib source not downloaded')
    data=tmp_path/'data';data.mkdir()
    t=np.arange(100)
    frame=pd.DataFrame({'date':t.astype(str),'a':np.sin(t/8),'b':np.cos(t/7)})
    frame.loc[1,'b']=np.nan  # Before the first forecast label; still affects input/scaler.
    frame.loc[10,'a']=np.nan
    frame.loc[11,['a','b']]=np.nan
    frame.to_csv(data/'weather_clean.csv',index=False)
    config={**_smoke_config(),'dataset':'weather_clean','data_root':str(data),
            'baseline':'DLinear','moving_avg':3}
    output=tmp_path/trainer
    (train if trainer=='remem' else train_baseline)(config,output)
    manifest=json.loads((output/'data_manifest.json').read_text())
    summary=json.loads((output/'training_summary.json').read_text())
    assert manifest['missing_cells_by_split']=={'train':4,'val':0,'test':0}
    assert summary['missing_label_training']['missing_target_coordinates']==3
    assert summary['missing_label_training']['all_missing_target_vectors']==1
    assert summary['sampled_missing_target_coordinates']>0
    assert json.loads((output/'reload_check.json').read_text())['passed'] is True
