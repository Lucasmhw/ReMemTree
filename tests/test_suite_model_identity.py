"""Independent checks of frozen-model identity and conditional audit semantics.

All arrays below are explicitly synthetic unit-test fixtures. These checks do
not establish performance, generalization, or a floating-point theorem.
"""
import copy
import itertools

import numpy as np
import pandas as pd
import pytest
import torch

from rememtree.data import load_dataset
from rememtree.evaluate import evaluate
from rememtree.executor import FrozenExecutor
from rememtree.model import ModelConfig, ReMemTree
from rememtree.train import checkpoint_load
from rememtree.utils import sha256


def test_suite_variants_keep_one_checkpoint_and_cannot_update_learned_weights(tmp_path):
    values=np.random.default_rng(7).normal(size=(80,4))
    frame=pd.DataFrame(values,columns=['a','b','c','d'])
    frame.insert(0,'date',np.arange(len(values)))
    frame.to_csv(tmp_path/'fixture.csv',index=False)
    _,_,manifest=load_dataset('fixture',tmp_path,3,2)
    torch.manual_seed(12)
    model=ReMemTree(ModelConfig(p=4,lookback=3,feature_dim=2,state_dim=3))
    model.set_base(np.random.default_rng(8).normal(0,.1,model.base_weight.shape))
    checkpoint=tmp_path/'checkpoint.pt'
    config={'dataset':'fixture','data_root':str(tmp_path),'lookback':3,'horizon':2,
            'W':4,'H':4,'K':2,'epoch_blocks':4,'seed':33}
    torch.save({'model_config':model.cfg.to_dict(),'state_dict':model.state_dict(),
                'data_manifest':manifest,'training_config':config},checkpoint)
    original_hash=sha256(checkpoint)
    original={name:value.clone() for name,value in model.state_dict().items()}
    for variant in ('adaptive','full_retain','uniform_4','fixed_subtree'):
        metrics=evaluate(checkpoint,tmp_path/variant,variant,overrides={'suite_role':'identity_test'})
        assert metrics['checkpoint_sha256']==original_hash
        assert metrics['checkpoint_reload_test']['checkpoint_sha256']==original_hash
        assert metrics['suite_role']=='identity_test'
        assert sha256(checkpoint)==original_hash
        after,_=checkpoint_load(checkpoint)
        for name,value in after.state_dict().items():
            torch.testing.assert_close(value,original[name],rtol=0,atol=0)


def test_nonzero_base_mean_is_unchanged_in_normalized_not_raw_coordinates():
    torch.manual_seed(2)
    model=ReMemTree(ModelConfig(p=5,lookback=2,feature_dim=3,state_dim=4)).double()
    rng=np.random.default_rng(3)
    model.set_base(rng.normal(0,.2,model.base_weight.shape))
    frozen=model.export_numpy()
    executor=FrozenExecutor(frozen,4,budget=3)
    config={0:('R',1),1:('P',2),2:('R',4)}
    sigma=np.array([.3,.8,2.,5.,9.])
    for t in range(1,9):
        x=rng.normal(size=model.cfg.input_dim)
        base=frozen.base(x)
        result=executor.step(t,frozen.encode(x),config)
        final=base+result.repair
        assert final.mean()==pytest.approx(base.mean(),abs=1e-14)
        raw_correction=result.repair*np.sqrt(5)*sigma
        assert np.sum(raw_correction/sigma)==pytest.approx(0,abs=1e-14)
        target=rng.normal(size=5)
        irreducible_common_error=(np.sum(target-base)/np.sqrt(5))**2
        assert np.sum((final-target)**2)>=irreducible_common_error-1e-13


def test_conditional_mode_trajectories_and_ghost_audit_are_exactly_unbiased():
    """Enumerate all 37 small configurations and all three audit positions.

    Two positions are real and the last is ghost. Actual memory execution is
    used to build node loss/costs. This catches co-activation-dependent states
    and an incorrect ghost/resource normalization, without Monte Carlo error.
    """
    torch.manual_seed(7)
    model=ReMemTree(ModelConfig(p=4,lookback=2,feature_dim=2,state_dim=3)).double()
    frozen=model.export_numpy()
    rng=np.random.default_rng(11)
    features=np.tanh(rng.normal(size=(5,2)))
    targets=rng.uniform(-.4,.4,size=(2,4))
    prototype=FrozenExecutor(frozen,2,budget=2)
    for t in range(1,4):
        prototype.step(t,features[t-1],{0:('R',1)})
    modes=(('R',1),('R',2),('P',1),('P',2))
    configurations=[{}]
    for root_mode in modes:
        configurations.append({0:root_mode})
        for child,child_mode in itertools.product((1,2),modes):
            configurations.append({0:root_mode,child:child_mode})
    assert len(configurations)==37
    atoms=list(itertools.product(range(3),modes))
    index={atom:i for i,atom in enumerate(atoms)}
    probability=np.exp(np.linspace(-1,1,len(configurations)))
    probability/=probability.sum()
    inclusion=np.zeros(len(atoms))
    for q,configuration in zip(probability,configurations):
        for node,mode in configuration.items():
            inclusion[index[node,mode]]+=q
    assert np.all(inclusion>0)
    H,G=3,100.
    target_expectation={}
    estimator_expectation=np.zeros(len(atoms))
    for q,configuration in zip(probability,configurations):
        executor=copy.deepcopy(prototype)
        executor.prepare_block(configuration,4)
        g={node:np.zeros(H) for node in configuration}
        bill={node:0. for node in configuration}
        for offset in range(2):
            step=executor.step(4+offset,features[3+offset])
            projected=frozen.tree.project(targets[offset])
            for node,coefficient in step.coefficients.items():
                g[node][offset]=coefficient**2-2*coefficient*projected[node]
                stat=step.node_stats[node]
                bill[node]+=.01*stat['resident_words']+.001*stat['update_calls']
            explicit=np.sum((step.repair-targets[offset])**2)-np.sum(targets[offset]**2)
            assert sum(g[node][offset] for node in configuration)==pytest.approx(explicit,abs=1e-13)
        for node,mode in configuration.items():
            atom=index[node,mode]
            h=(g[node]+bill[node]/H+G)/(2*G)
            assert h[-1]>.5  # Ghost has zero prediction increment, real bill remains.
            average=float(h.mean())
            if atom in target_expectation:
                assert average==pytest.approx(target_expectation[atom],abs=1e-15)
            target_expectation[atom]=average
            estimator_expectation[atom]+=q*float(np.sum(h))/(H*inclusion[atom])
    np.testing.assert_allclose(estimator_expectation,
                               [target_expectation[i] for i in range(len(atoms))],rtol=1e-14,atol=1e-15)
