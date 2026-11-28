"""Fixed-scope reporting tests: synthetic records only, never real score tuning."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
import compare_dataset_refinement as compare
from rememtree.utils import save_json,sha256


def synthetic_rows():
    values={compare.NEW_METHODS[0]:(1.,2.),compare.NEW_METHODS[1]:(.9,1.5),compare.NEW_METHODS[2]:(4.,3.),
            'DLinear':(1.3,1.8),'PatchTST':(.8,1.9),'iTransformer':(1.2,1.6),
            'TSMixer':(1.4,1.7),'TimeMixer':(1.1,1.),compare.FOUNDATION:(.7,.9)}
    return [{'dataset':dataset,'model':model,'seed':seed,'mse':values[model][0],'mae':values[model][1],
             'prediction_array_sha256':model} for dataset in compare.DATASETS for model in compare.ORDER
            for seed in (compare.SEEDS[:1] if model==compare.FOUNDATION else compare.SEEDS)]


def test_reference_paths_have_exact_fixed_scope_and_never_raw_weather(tmp_path):
    first,second=tmp_path/'old/results',tmp_path/'next/results'
    plan=compare.reference_plan(first,second)
    assert len(plan)==96
    assert sum(r['kind']=='foundation' for r in plan)==6
    assert sum(r['kind']=='supervised_baseline' for r in plan)==90
    for record in plan:
        path=record['path'].as_posix(); dataset=record['dataset']; model=record['model']
        assert 'debug' not in path and 'sensitivity' not in path and '/validation/' not in path
        if dataset=='weather_clean': assert '/weather_clean/' in path
        if dataset=='etth2': assert '/next/results/confirmation/' in path
        if model=='TimeMixer' and dataset not in {'weather_clean','etth2'}: assert '/timemixer/benchmark/' in path
        if record['kind']=='foundation': assert '/native_raw512/metrics.json' in path
    assert not any(r['dataset']=='weather' for r in plan)


def test_relative_registry_checkpoint_is_resolved_against_its_original_project(tmp_path,monkeypatch):
    project=tmp_path/'old'; root=project/'results/main'; root.mkdir(parents=True)
    checkpoint=root/'training/checkpoint.pt'; checkpoint.parent.mkdir();checkpoint.write_bytes(b'old selected weights')
    registry=[{'dataset':'etth1','horizon':4,'seed':compare.SEEDS[0],'model':'DLinear',
               'checkpoint':'results/main/training/checkpoint.pt','checkpoint_sha256':sha256(checkpoint)}]
    save_json(root/'checkpoint_registry.json',registry);save_json(root/'suite_config.json',{'fixed':'source'})
    save_json(root/'training_complete.json',{'status':'complete','selected_checkpoints':1,
                                           'registry_sha256':sha256(root/'checkpoint_registry.json')})
    monkeypatch.chdir(tmp_path)
    record={'registry_root':root,'source_project':project,'dataset':'etth1','model':'DLinear','seed':compare.SEEDS[0]}
    path,digest=compare.selected_baseline(record,compare.load_path_map({}),{})
    assert path==checkpoint and digest==sha256(checkpoint)
    registry.append(registry[0]);save_json(root/'checkpoint_registry.json',registry)
    save_json(root/'training_complete.json',{'status':'complete','selected_checkpoints':2,
                                           'registry_sha256':sha256(root/'checkpoint_registry.json')})
    with pytest.raises(ValueError,match='duplicate'):
        compare.selected_baseline(record,compare.load_path_map({}),{})


def test_dual_metric_losses_are_retained_and_metricwise_best_can_differ():
    aggregate=compare.aggregate(synthetic_rows())
    improvements,best=compare.comparisons(aggregate)
    assert len(aggregate)==54 and len(improvements)==48 and len(best)==6
    pair=next(r for r in improvements if r['dataset']=='etth1' and r['reference']=='DLinear')
    assert pair['mse_improvement_percent']>0 and pair['mae_improvement_percent']<0
    assert pair['both_mean_metrics_strictly_improved'] is False
    base=next(r for r in improvements if r['dataset']=='etth1' and r['reference']==compare.NEW_METHODS[1])
    assert base['mse_improvement_percent']<0 and base['mae_improvement_percent']<0
    for row in best:
        assert row['best_supervised_mse_method']=='PatchTST'
        assert row['best_supervised_mae_method']=='TimeMixer'
        assert row['new_mse_improvement_percent']==pytest.approx(-25)
        assert row['new_mae_improvement_percent']==pytest.approx(-100)
    for row in aggregate:
        if row['model'] in (*compare.NEW_METHODS[1:],compare.FOUNDATION):
            assert row['mse_sd'] is None and row['mae_sd'] is None
            assert row['independent_training_replicates']==0


@pytest.mark.parametrize('problem',['missing','duplicate','changed_base'])
def test_aggregation_cannot_hide_missing_runs_or_fake_deterministic_variance(problem):
    rows=synthetic_rows()
    if problem=='missing': rows.pop()
    elif problem=='duplicate': rows.append(rows[0])
    else:
        next(r for r in rows if r['dataset']=='etth1' and r['model']==compare.NEW_METHODS[1])['prediction_array_sha256']='different'
    with pytest.raises(ValueError): compare.aggregate(rows)


def test_zero_reference_metric_is_undefined_not_infinite_or_clipped():
    assert compare.gain(1.,0.) is None
    assert compare.gain(2.,1.)==-100.


def test_actual_prediction_verifier_requires_source_targets_for_comparison(tmp_path):
    from test_suite_audit import evaluation_fixture
    folder=evaluation_fixture(tmp_path,'adaptive')
    record={'path':folder/'metrics.json','dataset':'fixture','seed':7,'model':'adaptive','kind':'new_model',
            'phase':'phase3','expected':{'dataset':'fixture','horizon':1,'seed':7,'model':'adaptive','split':'test','suite_role':'benchmark'},
            'checkpoint':tmp_path/'checkpoint.pt'}
    with pytest.raises(ValueError,match='actual source CSV'):
        compare.load_run(record,compare.load_path_map({}),{})


@pytest.mark.parametrize('bad_identity',[False,True])
def test_orchestration_requires_all_150_compatible_targets_before_writing(tmp_path,monkeypatch,bad_identity):
    rows=synthetic_rows(); by_key={(r['dataset'],r['model'],r['seed']):r for r in rows}
    plan=[{'path':tmp_path/r['dataset']/str(r['seed'])/r['model']/'metrics.json',
           'dataset':r['dataset'],'model':r['model'],'seed':r['seed'],'kind':'new_model'}
          for r in rows if r['model'] in compare.NEW_METHODS]
    source=tmp_path/'input.txt'; source.write_text('immutable source identity')
    def new_plan(*args):
        inputs=args[-1];inputs[str(source)]=sha256(source)
        return plan,{}
    monkeypatch.setattr(compare,'new_plan',new_plan)
    calls=[]
    def load(record,*args):
        key=record['dataset'],record['model'],record['seed'];calls.append(key)
        signature={'source':record['dataset'],'truth':'same','scaler':'same','columns':['a','b']}
        if bad_identity and record['model']=='TimeMixer': signature['truth']='different'
        return deepcopy(by_key[key]),signature,{'verified_synthetic_fixture':True}
    monkeypatch.setattr(compare,'load_run',load)
    output=tmp_path/'report'
    if bad_identity:
        with pytest.raises(ValueError,match='Different source/targets'):
            compare.run(tmp_path/'new',tmp_path/'old/results',tmp_path/'next/results',output)
        assert not output.exists()
    else:
        result=compare.run(tmp_path/'new',tmp_path/'old/results',tmp_path/'next/results',output)
        assert len(calls)==result['total_verified_evaluations']==150
        assert result['sota_claim'] is False and result['independent_confirmation'] is False
        for name,digest in result['output_files_sha256'].items(): assert sha256(output/name)==digest
        assert sha256(source)==result['input_files_sha256'][str(source)]
        assert json.loads((output/'manifest.json').read_text())['fixed_foundation_protocol']=='native_raw512'
        with pytest.raises(ValueError,match='new/empty'):
            compare.run(output=output)
