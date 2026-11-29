"""Independent masked normal equations and saved fractional-prior provenance."""
import json
import math
import numpy as np
import pandas as pd
import pytest
import torch
from rememtree.model import ModelConfig,ReMemTree
from rememtree.train import fit_reference,fit_ridge,reference_prior_strength,train,checkpoint_load
from rememtree.evaluate import evaluate


@pytest.mark.parametrize('strength',[0.,.25,.5,1.])
@pytest.mark.parametrize('masked',[False,True])
def test_fractional_prior_matches_independent_normal_equations(strength,masked):
    rng=np.random.default_rng(71);p,L,n=3,4,41
    x=rng.normal(size=(n,p*L));y=rng.normal(size=(n,p));mask=np.ones_like(y,dtype=bool)
    if masked:
        mask[::3,0]=False;mask[::4,1]=False;y[~mask]=np.nan
    lam=.7;design=np.column_stack([x,np.ones(n)])
    w=fit_reference(x,y,lam,mask,base_mode='persistence_prior',lookback=L,prior_strength=strength)
    expected=[]
    for j in range(p):
        z=design[mask[:,j]];prior=np.zeros(p*L+1);prior[j]=strength*math.sqrt(L)
        expected.append(np.linalg.solve(z.T@z+lam*np.eye(p*L+1),z.T@y[mask[:,j],j]+lam*prior))
    np.testing.assert_allclose(w,expected,rtol=3e-13,atol=3e-13)
    if strength==0:np.testing.assert_array_equal(w,fit_ridge(x,y,lam,mask))
    if strength==1:np.testing.assert_array_equal(w,fit_reference(x,y,lam,mask,base_mode='persistence_delta',lookback=L))


@pytest.mark.parametrize('value',[None,True,False,-.1,1.1,float('nan'),float('inf'),'0.5'])
def test_fractional_prior_rejects_invalid_strength(value):
    with pytest.raises(ValueError):reference_prior_strength('persistence_prior',value)


def test_legacy_modes_cannot_be_silently_redefined():
    assert reference_prior_strength('level')==0
    assert reference_prior_strength('persistence_delta')==1
    with pytest.raises(ValueError):reference_prior_strength('level',.5)
    with pytest.raises(ValueError):reference_prior_strength('persistence_delta',.5)


def test_fractional_training_save_reload_and_evaluation_provenance(tmp_path):
    data=np.random.default_rng(3).normal(size=(100,3))*.1
    frame=pd.DataFrame(data,columns=['a','b','c']);frame.insert(0,'date',np.arange(100))
    frame.to_csv(tmp_path/'fixture.csv',index=False)
    config={'dataset':'fixture','data_root':str(tmp_path),'lookback':2,'horizon':1,
            'feature_dim':2,'state_dim':3,'device':'cpu','seed':3,'steps':3,
            'validate_every':1,'burn_in':1,'score_length':2,'batch_size':2,
            'basis':'complete','zero_readout_init':True,'encoder_init':'unit_norm','readout_mode':'directional',
            'base_mode':'persistence_prior','reference_prior_strength':.5,
            'selection_metric':'validation_minimax_mse_mae','selection_mse_normalizer':1.,'selection_mae_normalizer':.4}
    checkpoint=train(config,tmp_path/'train');model,payload=checkpoint_load(checkpoint)
    summary=json.loads((tmp_path/'train/training_summary.json').read_text())
    assert payload['reference_prior_strength']==summary['reference_prior_strength']==.5
    assert payload['reference_fit_accounting']['additional_inference_operations']==0
    assert payload['reference_fit_accounting']['additional_inference_parameter_bytes']==0
    old=ReMemTree(ModelConfig(**{**model.cfg.to_dict(),'base_mode':'level'}))
    old.load_state_dict(model.state_dict())
    assert old.export_numpy().cost_model()==model.export_numpy().cost_model()
    sample=torch.randn(2,5,6)
    torch.testing.assert_close(old(sample),model(sample),rtol=0,atol=0)
    result=evaluate(checkpoint,tmp_path/'val',variant='full_retain',split_name='val')
    assert result['config']['reference_prior_strength']==.5
    assert result['checkpoint_reload_test']['passed']
    with pytest.raises(ValueError,match='provenance'):
        evaluate(checkpoint,tmp_path/'invalid',variant='full_retain',split_name='val',overrides={'reference_prior_strength':1.})
