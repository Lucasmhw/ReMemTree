"""Explicit dataset exclusions preserve training provenance and selected evidence."""
import importlib
import itertools
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_suite
import run_ablations
import run_control_selection
from rememtree.utils import save_json,sha256


@pytest.fixture
def harness(tmp_path,monkeypatch):
    """Mock inference/integrity internals, keeping real orchestration and reuse.

    Full numeric artifact auditing is covered by test_suite_audit; these tests
    isolate task scope and verify that every completed job invokes the auditor.
    """
    root=tmp_path/'suite'
    spec={'datasets':['unit','weather'],'horizons':[1],
          'models':['ReMemTree','DLinear'],'seeds':[11,12],
          'training_candidates':[{}],'defaults':{},'controller':{},'sensitivity':{},
          'variants':['base','uniform_16']}
    registry=[]
    for dataset,horizon,model,seed in itertools.product(spec['datasets'],spec['horizons'],spec['models'],spec['seeds']):
        checkpoint=root/'training'/dataset/model/str(seed)/'checkpoint.pt'
        checkpoint.parent.mkdir(parents=True);checkpoint.write_bytes(f'{dataset}-{model}-{seed}'.encode())
        registry.append(dict(dataset=dataset,horizon=horizon,model=model,seed=seed,
                             checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint)))
    save_json(root/'suite_config.json',spec)
    save_json(root/'checkpoint_registry.json',registry)
    save_json(root/'training_complete.json',{'status':'complete','selected_checkpoints':len(registry),
                                            'registry_sha256':sha256(root/'checkpoint_registry.json')})
    events={'registry':[],'evaluated':[],'audited':[]}
    def validate(full_spec,entries,source=None):
        events['registry'].append([entry['dataset'] for entry in entries])
        keys={(row['dataset'],row['horizon'],row['model'],row['seed']) for row in entries}
        if keys!=run_suite.expected_tasks(full_spec) or len(keys)!=len(entries):
            raise ValueError('Incomplete full training registry')
        return entries
    def evaluate(checkpoint,folder,variant,split,overrides):
        entry=next(row for row in registry if row['checkpoint']==str(checkpoint))
        events['evaluated'].append((entry['dataset'],entry['seed'],variant,split))
        metric={key:entry[key] for key in ('dataset','horizon','seed','checkpoint_sha256')}
        metric.update(model=overrides.get('model_label',variant),split=split,
            suite_role=overrides['suite_role'],config=dict(overrides),mse=1.,
            total_objective=1.+overrides.get('eta',0.)+overrides.get('epoch_blocks',0.)/1000)
        save_json(Path(folder)/'metrics.json',metric)
        return metric
    def baseline(checkpoint,folder,split,overrides):
        entry=next(row for row in registry if row['checkpoint']==str(checkpoint))
        return evaluate(checkpoint,folder,entry['model'],split,overrides)
    def audit(folder,expected=None,checkpoint=None,allow_running=False):
        folder=Path(folder);metric=run_suite.read_json(folder/'metrics.json')
        assert all(metric.get(key)==value for key,value in (expected or {}).items())
        assert sha256(checkpoint)==metric['checkpoint_sha256']
        events['audited'].append((metric['dataset'],metric['seed'],metric['model'],metric['split']))
        return {'predictions_checked':3,'metrics_sha256':sha256(folder/'metrics.json'),
                'predictions_sha256':'mock-predictions','reload_sha256':'mock-reload'}
    for module in (run_suite,run_ablations,run_control_selection):
        monkeypatch.setattr(module,'validate_registry',validate)
        monkeypatch.setattr(module,'verify_evaluation',audit)
    monkeypatch.setattr(importlib.import_module('rememtree.evaluate'),'evaluate',evaluate)
    monkeypatch.setattr(importlib.import_module('rememtree.evaluate_baseline'),'evaluate_baseline',baseline)
    monkeypatch.setattr(run_ablations,'evaluate',evaluate)
    monkeypatch.setattr(run_control_selection,'evaluate',evaluate)
    return root,spec,registry,events


def test_suite_scope_validates_full_registry_and_preserves_excluded_partial(harness):
    root,spec,registry,events=harness
    partial=root/'benchmark'/'weather_D1_s11'/'uniform_16'
    save_json(partial/'job_status.json',{'status':'running'})
    before=sha256(partial/'job_status.json')
    run_suite.evaluate_suite(spec,root,exclude_datasets=['weather'])
    assert events['registry']==[[row['dataset'] for row in registry]]
    assert len(events['evaluated'])==6
    assert {event[0] for event in events['evaluated']}=={'unit'}
    assert {event[1] for event in events['evaluated']}=={11,12}
    report=run_suite.read_json(next(root.glob('suite_complete_scope_*.json')))
    assert report['status']=='complete_requested_scope'
    assert report['included_datasets']==['unit'] and report['excluded_datasets']==['weather']
    assert report['requested_scope']['models']==['ReMemTree','DLinear']
    assert report['trained_checkpoint_count']==8 and report['included_trained_checkpoint_count']==4
    assert report['evaluation_count']==6 and not report['original_full_suite_completion_claimed']
    assert not (root/'suite_complete.json').exists()
    assert sha256(partial/'job_status.json')==before
    before_audits=len(events['audited'])
    run_suite.evaluate_suite(spec,root,['weather'])
    assert len(events['evaluated'])==6 and len(events['audited'])==before_audits+12


def test_default_scope_adds_no_fields_or_files(harness):
    root,spec,_,events=harness
    run_suite.evaluate_suite(spec,root)
    report=run_suite.read_json(root/'suite_complete.json')
    assert report['status']=='complete' and report['evaluation_count']==12
    assert set(report)=={'status','trained_checkpoint_count','evaluation_count',
        'sensitivity_evaluation_count','heldout_predictions_checked','evaluations','protocol'}
    assert len(events['evaluated'])==12 and not list(root.glob('*scope*'))


@pytest.mark.parametrize('runner',['suite','ablations','control'])
def test_exclusion_never_accepts_an_incomplete_training_registry(harness,tmp_path,runner):
    root,spec,registry,events=harness
    save_json(root/'checkpoint_registry.json',[row for row in registry if row['dataset']!='weather'])
    with pytest.raises(ValueError,match='Incomplete full training registry'):
        if runner=='suite': run_suite.evaluate_suite(spec,root,['weather'])
        elif runner=='ablations': run_ablations.run(root,tmp_path/'ablation',['weather'])
        else: run_control_selection.run(root,tmp_path/'control',['weather'])
    assert not events['evaluated']


@pytest.mark.parametrize('runner',['suite','ablations','control'])
def test_unknown_dataset_exclusions_fail_before_evaluation(harness,tmp_path,runner):
    root,spec,_,events=harness
    with pytest.raises(ValueError,match='Unknown excluded datasets'):
        if runner=='suite': run_suite.evaluate_suite(spec,root,['typo'])
        elif runner=='ablations': run_ablations.run(root,tmp_path/'ablation',['typo'])
        else: run_control_selection.run(root,tmp_path/'control',['typo'])
    assert len(events['registry'])==1 and not events['evaluated']


@pytest.mark.parametrize('runner',['ablations','control'])
def test_scoped_reuse_preserves_original_design_and_controller_selection_hashes(harness,tmp_path,runner):
    root,_,registry,events=harness
    output=tmp_path/runner
    module=run_ablations if runner=='ablations' else run_control_selection
    module.run(root,output)
    original_json={path:sha256(path) for path in output.rglob('*.json')}
    count=len(events['evaluated']);audits=len(events['audited'])
    report=module.run(root,output,exclude_datasets=['weather'])
    assert report['status']=='complete_requested_scope' and report['included_datasets']==['unit']
    assert report['excluded_datasets']==['weather']
    assert len(events['evaluated'])==count and len(events['audited'])>audits
    assert {path:sha256(path) for path in original_json}==original_json
    assert events['registry'][-1]==[row['dataset'] for row in registry]
    if runner=='ablations':
        assert report['evaluation_count']==5
        assert report['requested_scope']['seeds']==[11]
    else:
        assert report['validation_evaluation_count']==4 and report['test_evaluation_count']==2
        assert report['requested_scope']['seeds']==[11,12]
        selection=output/'unit_D1'/'validation_selection.json'
        assert sha256(selection)==original_json[selection]


def test_invalid_scopes_and_train_only_cli_rejected_before_writing(tmp_path,monkeypatch):
    spec={'datasets':['a','b'],'horizons':[1],'models':['ReMemTree'],'seeds':[1]}
    for invalid in ('a',['a','a'],['a','b']):
        with pytest.raises(ValueError): run_suite.evaluation_scope(spec,invalid)
    monkeypatch.setattr(sys,'argv',['run_suite.py','--stage','train',
        '--exclude-evaluation-datasets','weather','--output',str(tmp_path/'must-not-exist')])
    with pytest.raises(SystemExit) as error: run_suite.main()
    assert error.value.code==2 and not (tmp_path/'must-not-exist').exists()
