"""Validation-refinement mechanisms; synthetic invariants, not performance claims."""
import importlib
import json
import math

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


def make_model(**options):
    torch.manual_seed(41)
    return ReMemTree(ModelConfig(p=5, lookback=3, feature_dim=4,
                                state_dim=6, basis='complete', **options)).double()


def test_default_initialization_matches_legacy_draws_and_rng_exactly():
    cfg=ModelConfig(p=5,lookback=3,feature_dim=4,state_dim=6,basis='complete')
    torch.manual_seed(41)
    reference={name:torch.empty(shape) for name,shape in {
        'W_f':(4,15),'W_e':(6,4),'V_e':(6,2),'U':(6,6),
        'bar_v':(6,),'a_f':(4,),'a_xi':(2,)}.items()}
    for name in ('W_f','W_e','V_e','U'):
        value=reference[name];value.normal_(0,1/math.sqrt(value.shape[-1]))
    for name in ('bar_v','a_f','a_xi'):
        value=reference[name];value.normal_(0,1/math.sqrt(value.numel()))
    expected_rng=torch.random.get_rng_state().clone()
    torch.manual_seed(41)
    model=ReMemTree(cfg)
    torch.testing.assert_close(expected_rng,torch.random.get_rng_state(),rtol=0,atol=0)
    for name,value in reference.items():
        torch.testing.assert_close(getattr(model,name),value,rtol=0,atol=0)
    torch.manual_seed(41)
    explicit=ReMemTree(ModelConfig(**{**cfg.to_dict(),'encoder_init':'legacy','readout_mode':'shared'}))
    for name,value in model.state_dict().items():
        torch.testing.assert_close(explicit.state_dict()[name],value,rtol=0,atol=0)
    states=torch.randn(2,5,6);features=torch.randn(2,4)
    _,v,_=model.effective_parameters()
    legacy=model.amplitude*torch.tanh(states@v+(features@model.a_f).unsqueeze(-1)
                                    +model.node_codes@model.a_xi+model.beta_h)
    torch.testing.assert_close(model.readout(states,features),legacy,rtol=0,atol=0)
    frozen=model.export_numpy()
    assert frozen.readout_lipschitz==frozen.amplitude*float(np.linalg.norm(frozen.v))


def test_unit_norm_init_only_changes_encoder_gain_and_not_rng():
    torch.manual_seed(9)
    legacy=ReMemTree(ModelConfig(p=5,lookback=3,feature_dim=4,state_dim=6))
    legacy_rng=torch.random.get_rng_state().clone()
    torch.manual_seed(9)
    changed=ReMemTree(ModelConfig(p=5,lookback=3,feature_dim=4,state_dim=6,encoder_init='unit_norm'))
    torch.testing.assert_close(legacy_rng,torch.random.get_rng_state(),rtol=0,atol=0)
    for name,value in legacy.state_dict().items():
        expected=value*math.sqrt(15) if name=='W_f' else value
        torch.testing.assert_close(changed.state_dict()[name],expected,rtol=0,atol=0)
    x=torch.randn(2,15)
    expected=torch.tanh(x@changed.W_f.T+changed.b_f)
    torch.testing.assert_close(changed.encode(x),expected,rtol=0,atol=0)
    assert changed.encode(x).abs().max()<=1


@pytest.mark.parametrize('encoder_init',['legacy','unit_norm'])
@pytest.mark.parametrize('readout_mode',['shared','directional'])
def test_all_options_numpy_torch_batched_subset_dense_and_checkpoint(tmp_path,encoder_init,readout_mode):
    model=make_model(encoder_init=encoder_init,readout_mode=readout_mode)
    model.set_base(torch.randn_like(model.base_weight))
    rng=np.random.default_rng(3)
    x=rng.normal(size=(3,2,model.cfg.input_dim))
    features=model.encode(torch.tensor(x))
    frozen=model.export_numpy()
    ids=[0,2,4]
    states=rng.uniform(-1,1,size=(3,2,len(ids),model.cfg.state_dim))
    expected_update=model.update(torch.tensor(states),features,ids).detach().numpy()
    actual_update=frozen.update(states,frozen.encode(x),ids)
    np.testing.assert_allclose(actual_update,expected_update,rtol=1e-13,atol=1e-13)
    expected_read=model.readout(torch.tensor(actual_update),features,ids).detach().numpy()
    np.testing.assert_allclose(frozen.readout(actual_update,frozen.encode(x),ids),
                               expected_read,rtol=1e-13,atol=1e-13)
    stream=rng.normal(size=(2,11,model.cfg.input_dim))
    state=np.zeros((2,model.tree.N,model.cfg.state_dim))
    predictions=[]
    for t in range(11):
        f=frozen.encode(stream[:,t]);state=frozen.update(state,f)
        predictions.append(frozen.base(stream[:,t])+frozen.tree.reconstruct(frozen.readout(state,f)))
    torch_pred=model.forward_window(torch.tensor(stream),burn_in=3).detach().numpy()
    np.testing.assert_allclose(torch_pred,np.stack(predictions,axis=1)[:,3:],rtol=1e-13,atol=1e-13)
    # Production checkpoint_load builds float32; test the actual saved dtype.
    model=model.float();checkpoint=tmp_path/'checkpoint.pt'
    torch.save({'model_config':model.cfg.to_dict(),'state_dict':model.state_dict()},checkpoint)
    restored,payload=checkpoint_load(checkpoint)
    assert restored.cfg.encoder_init==payload['model_config']['encoder_init']==encoder_init
    assert restored.cfg.readout_mode==payload['model_config']['readout_mode']==readout_mode
    xx=torch.tensor(stream,dtype=torch.float32)
    torch.testing.assert_close(model(xx),restored(xx),rtol=0,atol=0)


def test_old_checkpoint_without_new_options_loads_identically(tmp_path):
    model=make_model().float()
    old_cfg=model.cfg.to_dict()
    for name in ('encoder_init','readout_mode'):del old_cfg[name]
    checkpoint=tmp_path/'old.pt'
    torch.save({'model_config':old_cfg,'state_dict':model.state_dict()},checkpoint)
    restored,_=checkpoint_load(checkpoint)
    assert restored.cfg.encoder_init=='legacy' and restored.cfg.readout_mode=='shared'
    x=torch.randn(2,6,model.cfg.input_dim)
    torch.testing.assert_close(model(x),restored(x),rtol=0,atol=0)


@pytest.mark.parametrize('basis',['contrast','complete'])
def test_directional_bounds_contraction_and_actual_replay_certificate(basis):
    torch.manual_seed(23)
    model=ReMemTree(ModelConfig(p=7,lookback=3,feature_dim=4,state_dim=6,basis=basis,
                               encoder_init='unit_norm',readout_mode='directional')).double()
    _,v,_=model.effective_parameters()
    assert torch.all(torch.linalg.vector_norm(v,dim=-1)<model.cfg.v_max)
    frozen=model.export_numpy();rng=np.random.default_rng(8)
    norms=np.linalg.norm(frozen.v,axis=-1)
    np.testing.assert_allclose(frozen.readout_lipschitz_by_node,frozen.amplitude*norms,rtol=0,atol=0)
    assert frozen.readout_lipschitz==max(frozen.readout_lipschitz_by_node)
    states=rng.uniform(-1,1,size=(5,frozen.tree.N,6));other=rng.uniform(-1,1,size=states.shape)
    features=rng.uniform(-1,1,size=(5,4))
    updated=frozen.update(states,features);updated_other=frozen.update(other,features)
    distance=np.linalg.norm(updated-updated_other,axis=-1)
    assert np.all(distance<=frozen.rho*np.linalg.norm(states-other,axis=-1)+1e-13)
    full=FrozenExecutor(frozen,1)
    replay=FrozenExecutor(frozen,4)
    full_config={i:('R',1) for i in range(frozen.tree.N)}
    replay_config={i:('P',4) for i in range(frozen.tree.N)}
    observed_nonzero_error=False
    for t in range(1,25):
        feature=frozen.encode(rng.normal(size=model.cfg.input_dim))
        truth=full.step(t,feature,full_config);approx=replay.step(t,feature,replay_config)
        assert np.linalg.norm(approx.repair)<=model.cfg.r_c+1e-12
        for node,value in approx.coefficients.items():
            assert abs(value)<=frozen.amplitude
            error=abs(value-truth.coefficients[node])
            bound=approx.node_stats[node]['coefficient_error_bound_real_arithmetic']
            assert error<=bound+1e-12
            observed_nonzero_error |= error>1e-6
    assert observed_nonzero_error
    assert not replay.states and len(full.states)==frozen.tree.N


def test_directional_zero_start_learns_distinct_directions_and_opens_state_gradient():
    model=make_model(readout_mode='directional',encoder_init='unit_norm')
    model.zero_readout()
    x=torch.randn(3,7,model.cfg.input_dim,dtype=torch.float64)
    target_coeff=torch.randn(3,7,model.tree.N,dtype=torch.float64)
    target_coeff[:,:,1]=-2*target_coeff[:,:,0]
    target=model.reconstruct(target_coeff)
    torch.testing.assert_close(model(x),model.base(x),rtol=0,atol=0)
    optimizer=torch.optim.SGD(model.parameters(),lr=.03)
    (model(x)-target).square().sum().backward()
    assert not torch.allclose(model.a_f.grad[0],model.a_f.grad[1])
    assert not torch.allclose(model.bar_v.grad[0],model.bar_v.grad[1])
    for name in ('W_f','W_e','U','gamma'):
        assert torch.count_nonzero(getattr(model,name).grad)==0
    optimizer.step();optimizer.zero_grad()
    (model(x)-target).square().sum().backward()
    for name in ('W_f','W_e','U','gamma'):
        assert getattr(model,name).grad.abs().sum()>0


def test_directional_parameter_tables_and_initialization_are_priced():
    shared=make_model().export_numpy();directional=make_model(readout_mode='directional').export_numpy()
    a,b=shared.cost_model(),directional.cost_model()
    expected_extra=8*(shared.tree.N-1)*(shared.cfg.state_dim+shared.cfg.feature_dim+1)
    assert b['shared_weight_bytes']==sum(v.nbytes for v in directional.weights.values())
    assert b['shared_weight_bytes']-a['shared_weight_bytes']==expected_extra
    assert b['readout_parameter_bytes']-a['readout_parameter_bytes']==expected_extra
    assert b['readout_normalization_units']==a['readout_normalization_units']*shared.tree.N
    # Same scalar products per evaluated node; extra matrices cost real payload.
    assert b['readout_units']==a['readout_units']


def test_real_training_metadata_validation_reload_and_delayed_executor(tmp_path):
    values=np.random.default_rng(19).normal(size=(100,4))
    frame=pd.DataFrame(values,columns=list('abcd'))
    frame.insert(0,'date',np.arange(100));frame.to_csv(tmp_path/'fixture.csv',index=False)
    config={'dataset':'fixture','data_root':str(tmp_path),'lookback':2,'horizon':2,
            'feature_dim':2,'state_dim':3,'device':'cpu','seed':7,'steps':2,
            'validate_every':1,'burn_in':2,'score_length':3,'batch_size':2,
            'basis':'complete','zero_readout_init':True,'encoder_init':'unit_norm',
            'readout_mode':'directional','selection_metric':'standardized_unclipped_mse',
            'W':4,'H':4,'K':3,'epoch_blocks':4}
    module=importlib.import_module('rememtree.train')
    checkpoint=module.train(config,tmp_path/'trained')
    restored,payload=checkpoint_load(checkpoint)
    summary=json.loads((tmp_path/'trained'/'training_summary.json').read_text(encoding='utf-8'))
    for name in ('encoder_init','readout_mode'):
        assert payload[name]==summary[name]==config[name]==getattr(restored.cfg,name)
    segments,scaler,_=load_dataset('fixture',tmp_path,2,2)
    predicted=dense_predict(restored,segments['val'])
    target=(segments['val'].raw[2:]-scaler.mean)/scaler.std
    assert payload['val_selection_mse']==pytest.approx(float(np.mean((predicted*2-target)**2)),rel=1e-14)
    result=evaluate(checkpoint,tmp_path/'evaluation',split_name='val')
    assert result['checkpoint_reload_test']['passed']
    assert result['readout_mode']=='directional' and result['encoder_init']=='unit_norm'
    frozen=restored.export_numpy();ds=frozen.cfg.state_dim;N=frozen.tree.N;p=frozen.cfg.p
    expected=(2*ds**3+4*ds**2+7*ds*N+6*len(frozen.alpha)+4*N+80*p
              +8*sum(a.size for a in frozen.weights.values()))
    assert result['shared_initialization_operation_units']==expected
    generate_theory_checks(checkpoint,segments['val'],tmp_path/'theory',sample_origins=4)
    checks=pd.read_csv(tmp_path/'theory'/'theory_checks.csv')
    assert (checks.coefficient_error<=checks.coefficient_bound+1e-10).all()
    for field,wrong in [('readout_mode','shared'),('encoder_init','legacy')]:
        with pytest.raises(ValueError,match='mechanism'):
            evaluate(checkpoint,tmp_path/f'reject_{field}',split_name='val',overrides={field:wrong})


@pytest.mark.parametrize('option,value',[('encoder_init','wrong'),('readout_mode','wrong')])
def test_invalid_mechanism_rejected(option,value):
    with pytest.raises(ValueError,match=option):
        ModelConfig(p=3,**{option:value})
