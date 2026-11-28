"""Tiny CPU script tests; no server job or scientific experiment is launched."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_matched_basis
import run_suite
from rememtree.utils import save_json, sha256
from verify_artifacts import verify_evaluation


@pytest.fixture(scope='module')
def completed_matched_fixture(tmp_path_factory):
    root=tmp_path_factory.mktemp('matched_basis_fixture')
    data=root/'data';data.mkdir()
    t=np.arange(100)
    pd.DataFrame({'date':t,'a':np.sin(t/7),'b':np.cos(t/5)}).to_csv(data/'unit.csv',index=False)
    source=root/'full_basis'
    spec={'method_prefix':'FullBasis/','datasets':['unit'],'horizons':[1],
          'models':['ReMemTree'],'seeds':[23,24],
          'training_candidates':[{'lr':.001},{'lr':.0003}],
          'defaults':{'data_root':str(data),'basis':'complete','zero_readout_init':True,
              'selection_metric':'standardized_unclipped_mse','device':'cpu','debug':True,'threads':1,
              'lookback':3,'feature_dim':2,'state_dim':3,'burn_in':2,'score_length':2,
              'steps':2,'validate_every':1,'batch_size':2,'clip':3.,'r_b':3.,'r_c':1.,
              'ridge':.1,'K':2,'W':2,'H':4,'epoch_blocks':2,'eta':.01,'epsilon':.1},
          'controller':{'lambda_M':1e-6,'lambda_C':1e-8},
          'variants':['full_retain','adaptive'],'sensitivity':{}}
    save_json(source/'suite_config.json',spec)
    registry=run_suite.train_suite(spec,source)
    source_hashes={row['checkpoint']:sha256(row['checkpoint']) for row in registry}
    output=root/'matched'
    report=run_matched_basis.run(source,output)
    return {'source':source,'output':output,'report':report,'hashes':source_hashes,'spec':spec}


def test_matched_script_trains_only_first_seed_with_only_basis_semantic_change(completed_matched_fixture):
    fixture=completed_matched_fixture
    output,source=fixture['output'],fixture['source']
    report=fixture['report']
    assert report['training_count']==1 and report['evaluation_count']==2
    assert report['heldout_predictions_checked']==2*19
    assert report['source_test_metrics_read'] is False
    assert report['contrast_independently_hyperparameter_tuned'] is False
    assert not list(source.rglob('metrics.json'))  # No source test runs were needed/read.
    design=json.loads((output/'matched_basis_design.json').read_text(encoding='utf-8'))
    task=design['tasks'][0]
    before,after=task['source_training_config'],task['matched_training_config']
    changed={key for key in before if before[key]!=after[key]}
    assert changed=={'basis','suite_role'} and set(before)==set(after)
    assert after['basis']=='contrast' and after['suite_role']=='ablation'
    assert after['seed']==23 and after['zero_readout_init'] is True
    assert task['source_node_count']==2 and task['matched_node_count']==1
    assert task['source_amplitude']==pytest.approx(1/np.sqrt(2))
    assert task['matched_amplitude']==1
    assert task['source_selection_sha256']==sha256(task['source_selection'])
    for path,digest in fixture['hashes'].items():
        assert sha256(path)==digest
    summary=pd.read_csv(output/'matched_basis_summary.csv')
    assert set(summary.model)=={'ContrastMatched/full_retain','ContrastMatched/adaptive'}
    assert set(summary.suite_role)=={'ablation'} and set(summary.seed)=={23}
    assert set(summary.selection_metric)=={'standardized_unclipped_mse'}
    for path in summary.artifact_path:
        metric=json.loads((Path(path)/'metrics.json').read_text(encoding='utf-8'))
        assert metric['config']['lambda_M']==1e-6
        assert metric['config']['lambda_C']==1e-8
        audit=verify_evaluation(path)
        assert audit['predictions_checked']==19
        assert audit['checkpoint_sha256']!=task['source_checkpoint_sha256']


def test_matched_completed_run_reuses_verified_artifacts(completed_matched_fixture):
    fixture=completed_matched_fixture
    before={path:sha256(path) for path in fixture['output'].rglob('*') if path.is_file()}
    again=run_matched_basis.run(fixture['source'],fixture['output'])
    assert again==fixture['report']
    assert {path:sha256(path) for path in before}==before


def test_matched_source_selection_hash_cannot_change_silently(completed_matched_fixture):
    fixture=completed_matched_fixture
    selection=fixture['source']/'training'/'unit_D1'/'ReMemTree'/'selection.json'
    original=selection.read_bytes()
    value=json.loads(original)
    value['unexpected_annotation']='changed after ablation design'
    try:
        save_json(selection,value)
        with pytest.raises(ValueError,match='ablation evidence changed'):
            run_matched_basis.run(fixture['source'],fixture['output'])
    finally:
        selection.write_bytes(original)


def test_missing_completed_matched_checkpoint_is_not_silently_retrained(completed_matched_fixture):
    fixture=completed_matched_fixture
    summary=fixture['output']/'unit_D1_s23'/'training'/'training_summary.json'
    original=summary.read_bytes()
    try:
        summary.unlink()
        with pytest.raises(ValueError,match='do not silently retrain'):
            run_matched_basis.run(fixture['source'],fixture['output'])
    finally:
        summary.write_bytes(original)


def test_source_must_be_completed_and_output_must_be_separate(tmp_path):
    source=tmp_path/'source'
    save_json(source/'suite_config.json',{'seeds':[1]})
    save_json(source/'checkpoint_registry.json',[])
    save_json(source/'training_complete.json',{'status':'running'})
    with pytest.raises(ValueError,match='source training is incomplete'):
        run_matched_basis.run(source,tmp_path/'output')
    assert not (tmp_path/'output').exists()
    with pytest.raises(ValueError,match='separate'):
        run_matched_basis.run(source,source/'matched')
