"""Integration tests use explicit synthetic fixtures, not scientific results."""
import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from rememtree.data import load_dataset
from rememtree.evaluate import evaluate
from rememtree.model import FrozenModel, ModelConfig, ReMemTree
from rememtree.train import checkpoint_load, dense_predict, fit_ridge


def make_checkpoint(root, values=None, seed=0):
    root.mkdir(parents=True, exist_ok=True)
    if values is None:
        values=np.random.default_rng(14).normal(size=(100,4))
    frame=pd.DataFrame(values,columns=[f'x{i}' for i in range(4)])
    frame.insert(0,'date',pd.date_range('2020-01-01',periods=len(values),freq='h').astype(str))
    frame.to_csv(root/'fixture.csv',index=False)
    segments,scaler,manifest=load_dataset('fixture',root,3,2)
    torch.manual_seed(19)
    model=ReMemTree(ModelConfig(p=4,lookback=3,feature_dim=3,state_dim=5))
    train=segments['train']
    model.set_base(fit_ridge(train.inputs()[:train.n_origins],train.y[train.horizon:],.1))
    config={'dataset':'fixture','data_root':str(root),'lookback':3,'horizon':2,
            'H':4,'W':4,'K':2,'epoch_blocks':4,'seed':seed,'debug':True,
            'lambda_M':1e-6,'lambda_C':1e-8,'suite_role':'unit_test_fixture'}
    checkpoint=root/'checkpoint.pt'
    torch.save({'model_config':model.cfg.to_dict(),'state_dict':model.state_dict(),
                'training_config':config,'data_manifest':manifest},checkpoint)
    return checkpoint,segments,scaler


def test_adaptive_delay_ghost_reloaded_predictions_and_cost_ledger(tmp_path):
    # Last of five length-four blocks has only two real origins. Force a
    # uniformly sampled ghost audit, without changing the production sampler.
    seed=next(seed for seed in range(100) if
              np.random.default_rng(np.random.SeedSequence(seed).spawn(6)[5]).integers(4,size=5)[-1]>=2)
    checkpoint,segments,_=make_checkpoint(tmp_path/'data',seed=seed)
    output=tmp_path/'adaptive'
    metrics=evaluate(checkpoint,output)
    trace=pd.read_csv(output/'trace.csv')
    feedback=pd.read_csv(output/'feedback.csv')
    real=feedback[~feedback.ghost]
    assert len(feedback)==math.ceil(segments['test'].n_origins/4)
    assert feedback.iloc[-1].ghost
    np.testing.assert_array_equal(real.label_arrival,real.audit_origin+2)
    assert (real.settled_at>=real.label_arrival).all()
    assert metrics['controller_summary']['pending_blocks']==[]
    assert metrics['audit_max_records']==2
    assert metrics['suite_role']=='unit_test_fixture'
    assert len(trace)==segments['test'].n_origins
    assert metrics['checkpoint_reload_test']['passed']
    reload=json.loads((output/'reload_check.json').read_text(encoding='utf-8'))
    assert reload['verified_on']=='test' and reload['predictions_checked']==len(trace)
    assert reload['max_abs_diff']==0 and reload['cost_excluded_from_production']
    assert metrics['resource_cost']==pytest.approx(trace.resource_cost.sum()+metrics['initialization_cost']+metrics['cleanup_cost'])
    assert metrics['cleanup_retained_payload_word_steps']==trace.memory_bytes.iloc[-1]/8*2
    assert metrics['shared_initialization_cost']>0
    assert metrics['checkpoint_io_bytes']==checkpoint.stat().st_size
    assert metrics['checkpoint_io_priced'] is False
    assert metrics['cleanup_audit_operation_units']>0


@pytest.mark.parametrize('variant',['full_retain','uniform_4','fixed_subtree'])
def test_counterfactual_memory_variants_have_real_executed_costs(tmp_path,variant):
    checkpoint,segments,_=make_checkpoint(tmp_path/'data')
    output=tmp_path/variant
    metrics=evaluate(checkpoint,output,variant)
    trace=pd.read_csv(output/'trace.csv')
    selected=pd.read_csv(output/'selected.csv')
    T=segments['test'].n_origins
    nodes=2 if variant=='fixed_subtree' else 3
    if variant=='uniform_4':
        expected=nodes*sum(min(4,t) for t in range(1,T+1))
        assert trace.resident_nodes.max()==0
    else:
        expected=nodes*T
        assert (trace.resident_nodes==nodes).all()
    assert metrics['total_update_calls']==expected
    assert metrics['cleanup_cost']==0
    assert metrics['controller_summary'] is None
    assert metrics['adaptive_controller_bound_applicable'] is False
    if variant=='fixed_subtree':
        assert set(selected.node)=={0,1}
        assert metrics['fixed_subtree_node_ids']==[0,1]
    if variant=='full_retain':
        model,_=checkpoint_load(checkpoint)
        expected_predictions=dense_predict(model,segments['test'])
        with np.load(output/'predictions.npz') as result:
            np.testing.assert_allclose(result['model_y_pred'],expected_predictions,atol=1e-14,rtol=1e-14)


def test_raw_persistence_uses_only_current_raw_values_and_no_encoder(tmp_path,monkeypatch):
    values=np.random.default_rng(14).normal(size=(100,4))
    values[84:]+=1000
    checkpoint,segments,_=make_checkpoint(tmp_path/'data',values)
    def forbidden(*_args,**_kwargs):
        raise AssertionError('Persistence must not execute the neural encoder')
    monkeypatch.setattr(FrozenModel,'encode',forbidden)
    output=tmp_path/'raw'
    metrics=evaluate(checkpoint,output,'persistence_raw')
    with np.load(output/'predictions.npz') as result:
        np.testing.assert_allclose(result['raw_y_pred'],segments['test'].raw[:-2],atol=1e-12,rtol=1e-14)
        assert not np.allclose(result['y_pred'],result['persistence'])
    assert metrics['unbounded_persistence_baseline']
    assert not metrics['bounded_model_theory_applies_to_variant']
    assert not metrics['recovery_bound_applicable']
    assert metrics['total_update_calls']==0
    assert metrics['checkpoint_reload_test']['passed']


def test_fixed_uniform_pays_only_for_its_own_replay_buffer(tmp_path):
    checkpoint,_,_=make_checkpoint(tmp_path/'data')
    short=evaluate(checkpoint,tmp_path/'short','uniform_4',overrides={'W':16})
    long=evaluate(checkpoint,tmp_path/'long','uniform_16',overrides={'W':16})
    assert short['requested_config_W']==long['requested_config_W']==16
    assert short['effective_buffer_W']==short['config']['effective_buffer_W']==4
    assert long['effective_buffer_W']==16
    # Only the 12 extra feature slots and their timestamps change peak payload;
    # neither temporary scheme holds any resident states or a controller.
    additional_bytes=12*(3+1)*8
    assert long['peak_algorithm_payload_bytes']-short['peak_algorithm_payload_bytes']==additional_bytes
    a=pd.read_csv(tmp_path/'short'/'trace.csv')
    b=pd.read_csv(tmp_path/'long'/'trace.csv')
    np.testing.assert_array_equal(b.memory_bytes-a.memory_bytes,np.full(len(a),additional_bytes))
    assert short['checkpoint_reload_test']['passed'] and long['checkpoint_reload_test']['passed']


def test_changed_future_cannot_change_any_earlier_forecast_or_configuration(tmp_path):
    values=np.random.default_rng(14).normal(size=(100,4))
    modified=values.copy()
    modified[92:]+=20
    checkpoint_a,_,_=make_checkpoint(tmp_path/'data_a',values,seed=9)
    checkpoint_b,_,_=make_checkpoint(tmp_path/'data_b',modified,seed=9)
    # Each checkpoint pins its exact dataset. Both training slices and trained
    # weights are identical; only the later test suffix differs.
    out_a,out_b=tmp_path/'a',tmp_path/'b'
    evaluate(checkpoint_a,out_a)
    evaluate(checkpoint_b,out_b)
    with np.load(out_a/'predictions.npz') as a,np.load(out_b/'predictions.npz') as b:
        np.testing.assert_array_equal(a['model_y_pred'][:12],b['model_y_pred'][:12])
    a=pd.read_csv(out_a/'selected.csv');b=pd.read_csv(out_b/'selected.csv')
    pd.testing.assert_frame_equal(a[a.origin<92].reset_index(drop=True),b[b.origin<92].reset_index(drop=True))


@pytest.mark.parametrize('overrides',[{'horizon':3},{'lookback':4},{'split':'ett_standard'},{'clip':2}])
def test_task_changing_overrides_are_rejected(tmp_path,overrides):
    checkpoint,_,_=make_checkpoint(tmp_path/'data')
    with pytest.raises(ValueError,match='trained data/task protocol'):
        evaluate(checkpoint,tmp_path/'invalid',overrides=overrides)


def test_changed_checkpoint_data_are_rejected(tmp_path):
    checkpoint,_,_=make_checkpoint(tmp_path/'data')
    path=tmp_path/'data'/'fixture.csv'
    frame=pd.read_csv(path)
    frame.iloc[-1,1]+=100
    frame.to_csv(path,index=False)
    with pytest.raises(ValueError,match='identity/column order'):
        evaluate(checkpoint,tmp_path/'invalid')
