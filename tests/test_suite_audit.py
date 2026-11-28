"""Fault injection plus a real tiny train/select/reload/evaluate suite."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_suite
from summarize_results import summarize
from verify_artifacts import verify_evaluation, verify
from rememtree.baselines import DEFAULT_TSLIB_ROOT, SOURCE_MANIFEST
from rememtree.utils import save_json, sha256


def evaluation_fixture(root, model='adaptive', checkpoint=None):
    folder = root / model
    folder.mkdir(parents=True)
    checkpoint = checkpoint or root / 'checkpoint.pt'
    if not checkpoint.exists(): checkpoint.write_bytes(b'fixture checkpoint bytes')
    truth = np.array([[4., 2.], [5., 3.], [6., 4.]])
    prediction = np.zeros_like(truth)
    bounded = np.clip(truth, -3., 3.) / np.sqrt(2)
    cfg = {'dataset':'fixture','horizon':1,'seed':7,'lookback':2,'data_root':str(root/'unavailable_data'),
           'lambda_M':.01,'lambda_C':.02,'K':1,'W':2,'H':2,'epoch_blocks':2,'clip':3.}
    manifest = {'dataset':'fixture','sha256':'fixture-data-hash','columns':['a','b'],
                'boundaries':[0,3,5,9],'lookback':2,'horizon':1,
                'scaler':{'mean':[0.,0.],'std':[1.,1.],'clip':3.}}
    baseline = model == 'DLinear'
    metric = {'dataset':'fixture','model':model,'seed':7,'horizon':1,'split':'test','suite_role':'benchmark',
              'config':cfg,'n_origins':3,'column_order':['a','b'],'checkpoint_path':str(checkpoint),
              'checkpoint_sha256':sha256(checkpoint),'data_sha256':manifest['sha256'],
              'mse':float(np.mean(truth**2)),'mae':float(np.mean(abs(truth))),
              'raw_mse':float(np.mean(truth**2)),'raw_mae':float(np.mean(abs(truth))),
              'model_mse':float(np.mean(bounded**2)),'model_sse_sum':float(np.sum(bounded**2)),
              'resource_cost':None if baseline else 1.,
              'total_objective':None if baseline else float(np.sum(bounded**2)+1),
              'work_unit_model':{'state_update_units':1}}
    if baseline: metric['model_family']='TSLib'
    np.savez(folder/'predictions.npz',y_true=truth,y_pred=prediction,raw_y_true=truth,raw_y_pred=prediction,
             model_y_true=bounded,model_y_pred=prediction,origin=np.arange(5,8),target_index=np.arange(6,9),
             target_date=np.array(['6','7','8']))
    report={'passed':True,'max_abs_diff':0.,'rtol':0,'atol':0,'checkpoint_sha256':sha256(checkpoint),
            'predictions_checked':3,'verified_on':'test'}
    save_json(folder/'metrics.json',metric)
    save_json(folder/'data_manifest.json',manifest)
    save_json(folder/'reload_check.json',report)
    if baseline:
        save_json(folder/'reload_check.json',{**report,'verified_on':'validation; test reload is separate'})
        save_json(folder/'evaluation_reload_check.json',{**report,'split':'test','verified_on':'held-out predictions'})
    return folder


def test_baseline_validation_reload_cannot_certify_test(tmp_path):
    folder=evaluation_fixture(tmp_path,'DLinear')
    evidence=verify_evaluation(folder)
    assert evidence['predictions_checked']==3
    assert evidence['reload_path'].endswith('evaluation_reload_check.json')
    genuine=folder/'evaluation_reload_check.json'
    report=json.loads(genuine.read_text())
    save_json(genuine,{**report,'split':'val'})
    with pytest.raises(ValueError,match='every test prediction'):
        verify_evaluation(folder)
    save_json(genuine,{**report,'predictions_checked':2})
    with pytest.raises(ValueError,match='every test prediction'):
        verify_evaluation(folder)
    genuine.unlink()
    with pytest.raises(FileNotFoundError): verify_evaluation(folder)


def test_corrupt_metrics_and_partial_target_coverage_fail(tmp_path):
    folder=evaluation_fixture(tmp_path)
    metric=json.loads((folder/'metrics.json').read_text())
    save_json(folder/'metrics.json',{**metric,'mse':None})
    with pytest.raises(ValueError,match='Missing/nonfinite mse'): verify_evaluation(folder)
    save_json(folder/'metrics.json',metric)
    with np.load(folder/'predictions.npz') as saved:
        values={key:saved[key] for key in saved.files}
    values['origin']=np.array([5,7,8])
    values['target_index']=np.array([6,8,9])
    np.savez(folder/'predictions.npz',**values)
    with pytest.raises(ValueError,match='noncontiguous'): verify_evaluation(folder)


@pytest.mark.parametrize('marker',[{'status':'running'},{'status':'failed'}])
def test_completion_file_never_overrides_incomplete_job(tmp_path,marker):
    save_json(tmp_path/'training_summary.json',{'total_steps':3})
    save_json(tmp_path/'job_status.json',marker)
    with pytest.raises(RuntimeError,match='incomplete job'):
        run_suite.completed_job(tmp_path,'training_summary.json',lambda:pytest.fail('must not execute'))


def test_failure_file_and_partial_directory_preserved(tmp_path):
    failed=tmp_path/'failed'
    save_json(failed/'training_summary.json',{})
    save_json(failed/'failure.json',{'message':'failed after writing summary'})
    with pytest.raises(RuntimeError): run_suite.completed_job(failed,'training_summary.json',lambda:None)
    partial=tmp_path/'partial'
    partial.mkdir()
    (partial/'stdout.log').write_text('interrupted before first checkpoint')
    with pytest.raises(RuntimeError): run_suite.completed_job(partial,'training_summary.json',lambda:None)
    assert (partial/'stdout.log').read_text()=='interrupted before first checkpoint'


def test_registry_equal_length_with_duplicate_task_is_rejected():
    spec={'datasets':['a'],'horizons':[1],'models':['ReMemTree'],'seeds':[1,2],
          'training_candidates':[{'lr':.001}],'variants':['adaptive']}
    entry={'dataset':'a','horizon':1,'model':'ReMemTree','seed':1,'checkpoint':'unused','checkpoint_sha256':'x'}
    with pytest.raises(ValueError,match='exactly one checkpoint'):
        run_suite.validate_registry(spec,[entry,entry])
    with pytest.raises(ValueError,match='exactly one checkpoint'):
        run_suite.validate_registry(spec,[entry,{**entry,'seed':3}])


def test_cost_pair_requires_same_checkpoint_and_no_zero_imputation(tmp_path):
    adaptive=evaluation_fixture(tmp_path,'adaptive')
    other=tmp_path/'other.pt'
    other.write_bytes(b'other checkpoint')
    evaluation_fixture(tmp_path,'full_retain',other)
    with pytest.raises(ValueError,match='Unmatched checkpoint_sha256'):
        summarize(tmp_path,tmp_path/'report')
    metric=json.loads((adaptive/'metrics.json').read_text())
    save_json(adaptive/'metrics.json',{**metric,'mse':None})
    with pytest.raises(ValueError,match='Missing/nonfinite mse'):
        summarize(tmp_path,tmp_path/'report')


@pytest.mark.skipif(not (DEFAULT_TSLIB_ROOT/SOURCE_MANIFEST).exists(),reason='Fetch pinned official source first')
def test_actual_small_suite_reuse_and_task_identity(tmp_path):
    data=tmp_path/'data';data.mkdir()
    t=np.arange(120)
    pd.DataFrame({'date':t.astype(str),'a':np.sin(t/8),'b':np.cos(t/7)}).to_csv(data/'unit.csv',index=False)
    spec={'datasets':['unit'],'horizons':[1],'models':['ReMemTree','DLinear'],'seeds':[51,52],
          'training_candidates':[{'lr':.001},{'lr':.0003}],
          'defaults':{'data_root':str(data),'device':'cpu','debug':True,'threads':1,'lookback':16,
              'feature_dim':4,'state_dim':4,'burn_in':4,'score_length':4,'steps':2,'validate_every':1,
              'batch_size':4,'baseline_batch_size':8,'K':1,'W':2,'H':4,'epoch_blocks':2,
              'lambda_M':1e-6,'lambda_C':1e-8},
          'variants':['adaptive','full_retain','uniform_1'],'sensitivity':{}}
    output=tmp_path/'suite'
    registry=run_suite.train_suite(spec,output)
    assert len(registry)==4
    original_hashes=[row['checkpoint_sha256'] for row in registry]
    assert [row['checkpoint_sha256'] for row in run_suite.train_suite(spec,output)]==original_hashes
    run_suite.evaluate_suite(spec,output)
    result=verify(output)
    assert result['count']==8
    assert result['heldout_predictions_checked']==8*23
    run_suite.evaluate_suite(spec,output)  # Reuses only fully validated artifacts.
    summary=summarize(output,tmp_path/'report')
    assert len(summary)==8
    baseline=summary[summary.model=='DLinear']
    assert baseline.resource_cost.isna().all()
    wrong=[dict(row) for row in registry]
    wrong[0]['checkpoint']=wrong[1]['checkpoint']
    wrong[0]['checkpoint_sha256']=wrong[1]['checkpoint_sha256']
    with pytest.raises(ValueError,match='task mismatch seed'):
        run_suite.validate_registry(spec,wrong)
    folder=Path(registry[0]['checkpoint']).parent
    lines=(folder/'train_log.csv').read_text().splitlines()
    (folder/'train_log.csv').write_text('\n'.join(lines[:-1])+'\n')
    with pytest.raises(ValueError,match='Incomplete/noncontiguous training log'):
        run_suite.validate_training(folder)
