"""Synthetic serial-executor ledger tests; no experiment data or model tuning."""
import importlib
import json

import numpy as np
import pandas as pd
import pytest
import torch

from rememtree.data import load_dataset
from rememtree.model import ModelConfig, ReMemTree
from rememtree.train import checkpoint_load


evaluation=importlib.import_module('rememtree.evaluate')


@pytest.mark.parametrize('ds,df',[(1,1),(5,3),(32,16),(64,16),(3,21)])
def test_shared_bill_is_unchanged_and_directional_gathers_are_real_copies(ds,df):
    shared=ModelConfig(p=4,state_dim=ds,feature_dim=df,readout_mode='shared')
    directional=ModelConfig(p=4,state_dim=ds,feature_dim=df,readout_mode='directional')
    old=evaluation._readout_accounting(shared)
    new=evaluation._readout_accounting(directional)
    assert old['billed_readout_gather_units']==0
    assert old['additional_readout_workspace_words']==0
    # Advanced indexing allocates three real arrays, unlike basic row views.
    sources=[np.zeros((4,ds)),np.zeros((4,df)),np.zeros(4)]
    gathered=[source[np.array([2],dtype=np.int64)] for source in sources]
    assert all(not np.shares_memory(a,b) for a,b in zip(sources,gathered))
    assert sum(a.nbytes for a in gathered)//8==new['billed_readout_gather_units']==ds+df+1
    # Exercise each possible live-expression phase, including the node ID.
    phase_words=[2*ds+1,ds+2,df+3,5,4,3]
    assert new['readout_temporary_words_upper']==max(phase_words)
    assert new['existing_reusable_shared_scratch_words']==5*ds
    assert 5*ds+new['additional_readout_workspace_words']>=max(phase_words)
    if ds>=2 and df<=ds:
        assert new['additional_readout_workspace_words']==0
    if df+3>5*ds:
        assert new['additional_readout_workspace_words']==df+3-5*ds


def _checkpoint(root,mode,ds=3,df=21):
    root.mkdir()
    rng=np.random.default_rng(812)
    frame=pd.DataFrame(rng.normal(size=(100,4)),columns=list('abcd'))
    frame.insert(0,'date',np.arange(len(frame)))
    frame.to_csv(root/'fixture.csv',index=False)
    _,_,manifest=load_dataset('fixture',root,3,2)
    torch.manual_seed(72)
    model=ReMemTree(ModelConfig(p=4,lookback=3,state_dim=ds,feature_dim=df,
                               readout_mode=mode,basis='complete'))
    # Use nonzero frozen outputs, so equal predictions cannot pass by a zero head.
    with torch.no_grad():
        model.beta_h.fill_(.3)
    config={'dataset':'fixture','data_root':str(root),'lookback':3,'horizon':2,
            'H':4,'W':4,'K':3,'epoch_blocks':4,'seed':17,'debug':True,
            'lambda_M':1e-6,'lambda_C':1e-8,'suite_role':'unit_test_fixture'}
    path=root/'checkpoint.pt'
    torch.save({'model_config':model.cfg.to_dict(),'state_dict':model.state_dict(),
                'training_config':config,'data_manifest':manifest},path)
    return path


@pytest.mark.parametrize('mode',['shared','directional'])
def test_cost_only_fix_preserves_fixed_policy_predictions_and_reload(tmp_path,monkeypatch,mode):
    checkpoint=_checkpoint(tmp_path/'data',mode)
    frozen=checkpoint_load(checkpoint)[0].export_numpy()
    accounting=evaluation._readout_accounting(frozen.cfg)
    new=evaluation.evaluate(checkpoint,tmp_path/'new','full_retain',split_name='val')
    original=evaluation._readout_accounting

    def old_ledger(cfg):
        result=original(cfg)
        result['billed_readout_gather_units']=0
        result['additional_readout_workspace_words']=0
        return result

    monkeypatch.setattr(evaluation,'_readout_accounting',old_ledger)
    old=evaluation.evaluate(checkpoint,tmp_path/'old','full_retain',split_name='val')
    a=pd.read_csv(tmp_path/'new'/'trace.csv')
    b=pd.read_csv(tmp_path/'old'/'trace.csv')
    copied=accounting['billed_readout_gather_units']
    scratch=accounting['additional_readout_workspace_words']
    N,T=frozen.tree.N,len(a)
    assert new['work_unit_model']['billed_readout_units']==frozen.cost_model()['readout_units']+10+copied
    assert new['work_unit_model']['G']-old['work_unit_model']['G']==pytest.approx(1e-8*copied)
    np.testing.assert_array_equal(a.operation_units-b.operation_units,np.full(T,N*copied))
    np.testing.assert_array_equal(a.memory_bytes-b.memory_bytes,np.full(T,8*scratch))
    np.testing.assert_allclose(a.node_resource_cost-b.node_resource_cost,N*1e-8*copied,atol=2e-16)
    assert new['resource_cost']-old['resource_cost']==pytest.approx(T*(1e-6*scratch+1e-8*N*copied),abs=2e-16)
    assert new['total_operation_units']-old['total_operation_units']==T*N*copied
    # Only the ledger changes here; fixed issued actions and numerical model do not.
    with np.load(tmp_path/'new'/'predictions.npz') as current,np.load(tmp_path/'old'/'predictions.npz') as previous:
        for name in current.files:
            np.testing.assert_array_equal(current[name],previous[name])
        assert np.any(current['model_y_pred']!=0)
    for result,directory in [(new,'new'),(old,'old')]:
        reload=json.loads((tmp_path/directory/'reload_check.json').read_text(encoding='utf-8'))
        assert reload['passed'] and reload['verified_on']=='val'
        assert reload['predictions_checked']==T and reload['max_abs_diff']==0
        assert result['checkpoint_reload_test']==reload


def test_directional_charge_reaches_node_bills_and_bounded_delayed_feedback(tmp_path,monkeypatch):
    checkpoint=_checkpoint(tmp_path/'data','directional')
    frozen=checkpoint_load(checkpoint)[0].export_numpy()
    observed_feedback=[]
    original=evaluation.TreeController.feedback

    def feedback(self,block,losses):
        observed_feedback.extend(losses.values())
        return original(self,block,losses)

    monkeypatch.setattr(evaluation.TreeController,'feedback',feedback)
    result=evaluation.evaluate(checkpoint,tmp_path/'adaptive',split_name='val')
    trace=pd.read_csv(tmp_path/'adaptive'/'trace.csv')
    costs=result['work_unit_model']
    B=frozen.amplitude
    R=frozen.cfg.r_y+frozen.cfg.r_b
    expected_G=B*B+2*B*R+1e-6*(frozen.cfg.state_dim+4)+1e-8*(costs['billed_update_units']*5+costs['billed_readout_units'])
    assert costs['G']==expected_G
    expected_bill=1e-6*trace.resident_nodes*(frozen.cfg.state_dim+4)+1e-8*(trace.update_calls*costs['billed_update_units']+trace.readout_calls*costs['billed_readout_units'])
    np.testing.assert_allclose(trace.node_resource_cost,expected_bill,atol=2e-16)
    assert costs['additional_readout_workspace_words']==9
    assert observed_feedback and all(np.isfinite(h) and 0<=h<=1 for h in observed_feedback)
    assert result['controller_summary']['pending_blocks']==[]
    assert result['checkpoint_reload_test']['passed']

