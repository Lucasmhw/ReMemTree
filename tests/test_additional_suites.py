"""Execution-only ablations and additional validation-budget selection integrity."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_ablations
import run_control_selection
from run_suite import train_suite
from verify_artifacts import verify_evaluation
from rememtree.utils import save_json, sha256


def tiny_training_suite(root):
    data=root/'data';data.mkdir()
    t=np.arange(100)
    pd.DataFrame({'date':t.astype(str),'a':np.sin(t/7),'b':np.cos(t/8)}).to_csv(data/'unit.csv',index=False)
    spec={'datasets':['unit'],'horizons':[1],'models':['ReMemTree'],'seeds':[61,62],
          'training_candidates':[{'lr':.001}],
          'defaults':{'data_root':str(data),'device':'cpu','debug':True,'threads':1,'lookback':4,
              'feature_dim':4,'state_dim':4,'burn_in':2,'score_length':3,'steps':2,'validate_every':1,
              'batch_size':4,'K':1,'W':2,'H':4,'epoch_blocks':2,'lambda_M':1e-6,'lambda_C':1e-8},
          'variants':['adaptive'],'controller':{},'sensitivity':{}}
    suite=root/'suite'
    save_json(suite/'suite_config.json',spec)
    train_suite(spec,suite)
    return suite


def test_additional_suites_use_bound_registry_and_preserve_selection(tmp_path):
    suite=tiny_training_suite(tmp_path)
    registry=json.loads((suite/'checkpoint_registry.json').read_text())
    original={row['checkpoint']:sha256(row['checkpoint']) for row in registry}
    ablation=tmp_path/'ablations'
    report=run_ablations.run(suite,ablation)
    assert report['evaluation_count']==5
    assert report['heldout_predictions_checked']==5*19
    assert run_ablations.run(suite,ablation)['evaluation_count']==5
    fixed=json.loads(next(ablation.rglob('fixed_subtree/metrics.json')).read_text())
    assert fixed['fixed_subtree_node_ids']==[0]
    assert fixed['suite_role']=='ablation'
    selected=tmp_path/'selected'
    report=run_control_selection.run(suite,selected)
    assert report['validation_evaluation_count']==4
    assert report['test_evaluation_count']==2
    assert report['heldout_predictions_checked']==4*9+2*19
    path=selected/'unit_D1'/'validation_selection.json'
    selection=json.loads(path.read_text())
    winner=min(selection['candidates'],key=lambda row:(row['val_objective'],row['candidate']))
    assert selection['winner']==winner
    for metric_path in sorted((selected/'unit_D1'/'test').rglob('metrics.json')):
        metric=json.loads(metric_path.read_text())
        assert metric['model']=='adaptive_tuned'
        assert metric['execution_variant']=='adaptive'
        assert metric['controller_selection_sha256']==sha256(path)
        assert metric['config']['eta']==winner['patch']['eta']
        assert verify_evaluation(metric_path)['predictions_checked']==19
    assert run_control_selection.run(suite,selected)['test_evaluation_count']==2
    assert {path:sha256(path) for path in original}==original
    # A manually changed winner cannot overwrite the original selection on reuse.
    tampered=json.loads(path.read_text())
    tampered['winner']['val_objective']+=1
    save_json(path,tampered)
    with pytest.raises(ValueError,match='original evidence'):
        run_control_selection.run(suite,selected)
    save_json(path,selection)
    # Missing validation evidence cannot be regenerated after test results exist.
    (selected/'unit_D1'/'validation'/'candidate0'/'metrics.json').unlink()
    with pytest.raises(ValueError,match='evidence is missing'):
        run_control_selection.run(suite,selected)


def test_ablation_design_is_immutable(tmp_path):
    suite=tiny_training_suite(tmp_path)
    output=tmp_path/'ablations'
    save_json(output/'ablation_design.json',{'variants':{'base':'changed design'}})
    with pytest.raises(ValueError,match='design/registry changed'):
        run_ablations.run(suite,output)
