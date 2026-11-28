"""Complete-basis extension invariants; contrast defaults remain unchanged."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from rememtree.data import load_dataset
from rememtree.diagnostics import generate_theory_checks
from rememtree.evaluate import evaluate
from rememtree.executor import FrozenExecutor
from rememtree.model import ModelConfig, ReMemTree
from rememtree.train import checkpoint_load, dense_predict
from rememtree.tree import CompleteHaarTree, HaarTree, make_tree


@pytest.mark.parametrize('p',[2,3,4,5,7,8,13,16])
def test_complete_basis_reconstructs_every_coordinate_and_preserves_old_contrasts(p):
    tree=CompleteHaarTree(p)
    contrast=HaarTree(p)
    directions=tree.directions
    assert tree.N==p and tree.children[0]==(1,None)
    assert tree.max_depth==contrast.max_depth+1
    np.testing.assert_array_equal(tree.parent[1:],contrast.parent+1)
    np.testing.assert_array_equal(directions[1:],contrast.directions)
    np.testing.assert_allclose(directions[0],np.ones(p)/np.sqrt(p),rtol=0,atol=0)
    np.testing.assert_allclose(directions@directions.T,np.eye(p),atol=1e-14)
    np.testing.assert_allclose(directions.T@directions,np.eye(p),atol=1e-14)
    values=np.random.default_rng(3).normal(size=(3,2,p))
    np.testing.assert_allclose(tree.project(values),values@directions.T,atol=1e-14)
    np.testing.assert_allclose(tree.reconstruct(tree.project(values)),values,atol=1e-14)
    assert tree.subtree_sizes[0]==p
    with pytest.raises(ValueError,match='ancestor'):
        tree.validate_config({1:('R',1)})


def test_old_checkpoint_without_basis_and_explicit_contrast_are_identical(tmp_path):
    cfg=ModelConfig(p=5,lookback=3,feature_dim=3,state_dim=4)
    torch.manual_seed(21)
    original=ReMemTree(cfg)
    torch.manual_seed(21)
    explicit=ReMemTree(ModelConfig(**{**cfg.to_dict(),'basis':'contrast'}))
    for name,value in original.state_dict().items():
        torch.testing.assert_close(value,explicit.state_dict()[name],rtol=0,atol=0)
    legacy=cfg.to_dict();del legacy['basis']
    checkpoint=tmp_path/'legacy.pt'
    torch.save({'model_config':legacy,'state_dict':original.state_dict()},checkpoint)
    restored,_=checkpoint_load(checkpoint)
    assert restored.cfg.basis=='contrast' and restored.tree.N==4
    x=torch.randn(2,8,cfg.input_dim)
    torch.testing.assert_close(original(x),restored(x),rtol=0,atol=0)
    assert type(make_tree(5)) is HaarTree


def test_complete_torch_numpy_contraction_and_mean_root_can_change_common_offset():
    torch.manual_seed(6)
    model=ReMemTree(ModelConfig(p=5,lookback=2,feature_dim=3,state_dim=4,basis='complete')).double()
    frozen=model.export_numpy()
    rng=np.random.default_rng(18)
    x=rng.normal(size=(2,model.cfg.input_dim))
    features=frozen.encode(x)
    states=rng.uniform(-1,1,size=(2,5,4))
    other=rng.uniform(-1,1,size=states.shape)
    actual=frozen.update(states,features)
    torch_actual=model.update(torch.tensor(states),model.encode(torch.tensor(x)))
    np.testing.assert_allclose(actual,torch_actual.detach().numpy(),rtol=1e-14,atol=1e-14)
    delta=np.linalg.norm(actual-frozen.update(other,features),axis=-1)
    assert np.all(delta<=frozen.rho*np.linalg.norm(states-other,axis=-1)+1e-13)
    coefficients=frozen.readout(actual,features)
    np.testing.assert_allclose(model.reconstruct(torch.tensor(coefficients)).numpy(),
                               frozen.tree.reconstruct(coefficients),atol=1e-14)
    residual=rng.normal(size=(2,5))
    correction=frozen.tree.reconstruct(coefficients)
    increments=np.sum(coefficients**2-2*coefficients*frozen.tree.project(residual),axis=-1)
    np.testing.assert_allclose(np.sum((residual-correction)**2,axis=-1),
                               np.sum(residual**2,axis=-1)+increments,atol=1e-13)
    model.zero_readout()
    with torch.no_grad():model.beta_h.fill_(.5)
    frozen=model.export_numpy()
    executor=FrozenExecutor(frozen,1,budget=1)
    result=executor.step(1,features[0],{0:('R',1)})
    expected=np.full(5,frozen.amplitude*np.tanh(.5)/np.sqrt(5))
    np.testing.assert_allclose(result.repair,expected,rtol=0,atol=1e-14)
    assert result.repair.mean()>0


def test_zero_readout_is_optional_and_opens_supervised_state_gradients_after_one_step():
    torch.manual_seed(8)
    model=ReMemTree(ModelConfig(p=4,lookback=2,feature_dim=3,state_dim=4,basis='complete')).double()
    original_U=model.U.detach().clone()
    model.zero_readout()
    torch.testing.assert_close(model.U,original_U,rtol=0,atol=0)
    x=torch.randn(2,5,8,dtype=torch.float64)
    target=torch.randn(2,5,4,dtype=torch.float64)
    torch.testing.assert_close(model(x),model.base(x),rtol=0,atol=0)
    optimizer=torch.optim.SGD(model.parameters(),lr=.03)
    ((model(x)-target)**2).sum().backward()
    assert model.bar_v.grad.abs().sum()>0
    for name in ('W_f','W_e','V_e','U','gamma'):
        assert torch.count_nonzero(getattr(model,name).grad)==0
    optimizer.step();optimizer.zero_grad()
    ((model(x)-target)**2).sum().backward()
    for name in ('W_f','W_e','V_e','U','gamma'):
        assert getattr(model,name).grad.abs().sum()>0


def test_complete_checkpoint_runs_delayed_controller_costs_reload_and_diagnostics(tmp_path):
    values=np.random.default_rng(1).normal(size=(100,4))
    frame=pd.DataFrame(values,columns=['a','b','c','d'])
    frame.insert(0,'date',np.arange(100));frame.to_csv(tmp_path/'fixture.csv',index=False)
    segments,_,manifest=load_dataset('fixture',tmp_path,3,2)
    torch.manual_seed(4)
    cfg=ModelConfig(p=4,lookback=3,feature_dim=2,state_dim=4,basis='complete')
    model=ReMemTree(cfg)
    checkpoint=tmp_path/'checkpoint.pt'
    training={'dataset':'fixture','data_root':str(tmp_path),'basis':'complete','lookback':3,
              'horizon':2,'W':4,'H':4,'K':3,'epoch_blocks':4,'seed':4}
    torch.save({'model_config':cfg.to_dict(),'state_dict':model.state_dict(),
                'training_config':training,'data_manifest':manifest},checkpoint)
    adaptive=evaluate(checkpoint,tmp_path/'adaptive',overrides={'model_label':'FullBasis/adaptive'})
    assert adaptive['basis']=='complete' and adaptive['basis_node_count']==4
    assert adaptive['predictor_name']=='ReMemTree-FullBasis'
    assert adaptive['model_variant']=='ReMemTree-FullBasis/adaptive'
    assert adaptive['model']=='FullBasis/adaptive' and adaptive['execution_variant']=='adaptive'
    assert adaptive['config']['variant']=='adaptive'
    assert adaptive['graph_zero_sum'] is False and adaptive['mean_direction_node']==0
    assert adaptive['checkpoint_reload_test']['passed']
    feedback=pd.read_csv(tmp_path/'adaptive'/'feedback.csv')
    real=feedback[~feedback.ghost]
    assert (real.settled_at>=real.label_arrival).all()
    assert adaptive['controller_summary']['pending_blocks']==[]
    full=evaluate(checkpoint,tmp_path/'full','full_retain')
    T=segments['test'].n_origins
    assert full['total_update_calls']==4*T
    loaded,_=checkpoint_load(checkpoint)
    with np.load(tmp_path/'full'/'predictions.npz') as data:
        np.testing.assert_allclose(data['model_y_pred'],dense_predict(loaded,segments['test']),atol=1e-13)
    summary=generate_theory_checks(checkpoint,segments['test'],tmp_path/'checks',3)
    basis=summary['basis']
    assert basis['zero_sum_applicable'] is False and basis['zero_sum_max_abs_error'] is None
    assert basis['reconstruction_target']=='identity'
    assert basis['reconstruction_max_abs_error']<1e-14
    assert basis['mean_direction_max_abs_error']==0
    for kind in ('state','coefficient','loss','contraction'):
        assert summary[kind]['violations']==0
    with pytest.raises(ValueError,match='trained model basis'):
        evaluate(checkpoint,tmp_path/'wrong',overrides={'basis':'contrast'})
