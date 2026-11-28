"""Fast synthetic/mocked orchestration checks; no scientific training is run."""
import json
from pathlib import Path
import shutil
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_representation_study as study
from rememtree.utils import save_json,sha256


def fake_validate(folder, config=None, model=None, allow_running=False):
    folder=Path(folder)
    if (folder/'failure.json').exists():raise ValueError('Failed fixture training')
    status=study.read_json(folder/'job_status.json') if (folder/'job_status.json').exists() else {}
    if status and not allow_running and status.get('status')!='complete':raise ValueError('Incomplete fixture training')
    payload=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True)
    cfg=study.read_json(folder/'config.json');summary=study.read_json(folder/'training_summary.json')
    manifest=study.read_json(folder/'data_manifest.json')
    assert cfg==payload['training_config']
    if any(cfg.get(k)!=v for k,v in (config or {}).items()):raise ValueError('Fixture config mismatch')
    if summary['checkpoint_sha256']!=sha256(folder/'checkpoint.pt'):raise ValueError('Fixture checkpoint hash mismatch')
    return {'config':cfg,'summary':summary,'data_manifest':manifest,'model':'ReMemTree',
            'checkpoint_sha256':sha256(folder/'checkpoint.pt')}


def artifact(folder,cfg,manifest,score,mechanisms=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    model_config={'basis':'complete',**(mechanisms or {})}
    torch.save({'training_config':cfg,'model_config':model_config},folder/'checkpoint.pt')
    save_json(folder/'config.json',cfg);save_json(folder/'data_manifest.json',manifest)
    save_json(folder/'training_summary.json',{'selection_metric':'standardized_unclipped_mse',
        'best_val_selection_mse':score,'best_val_mse_model_scale':score/3,
        'best_step':250,'total_steps':300,'checkpoint_sha256':sha256(folder/'checkpoint.pt'),**(mechanisms or {})})
    return folder/'checkpoint.pt'


@pytest.fixture
def phase1(tmp_path,monkeypatch):
    old=tmp_path/'original';results=old/'results';data=old/'data';data.mkdir(parents=True)
    for ds in (*study.DATASETS,'weather'):(data/f'{ds}.csv').write_text('date,a,b\n0,1,2\n',encoding='utf-8')
    for clean in (False,True):
        datasets=['weather_clean'] if clean else ['etth1','exchange_rate','illness','weather','ecb_fx8']
        suite=results/('weather_clean/full_basis' if clean else 'full_basis_cpu')
        defaults={'data_root':'data','basis':'complete','selection_metric':'standardized_unclipped_mse',
            'steps':300,'device':'cpu','debug':True,'threads':1,'lookback':32,'clip':3.,'zero_readout_init':True}
        patches=[{'lr':.001},{'lr':.0003},{'lr':.0001},{'lr':.00003}]
        spec={'method_prefix':'FullBasis/','datasets':datasets,'horizons':[4],
            'models':['ReMemTree'],'seeds':[study.SEED], 'training_candidates':patches,'defaults':defaults,
            'variants':[],'sensitivity':{}}
        save_json(suite/'suite_config.json',spec)
        registry=[]
        for ds in datasets:
            choices=[];manifest={'dataset':ds,'sha256':sha256(data/f'{ds}.csv'),'columns':['a','b'],
                'scaler':{'mean':[0.,0.],'std':[1.,1.],'clip':3.}}
            group=suite/'training'/f'{ds}_D4'/'ReMemTree'
            for i,patch in enumerate(patches):
                cfg={**defaults,'dataset':ds,'horizon':4,**patch,'seed':study.SEED,'suite_role':'tuning'}
                checkpoint=artifact(group/f'trial{i}_seed{study.SEED}',cfg,manifest,[.4,.2,.3,.5][i])
                choices.append({'trial':i,'patch':patch,'checkpoint':checkpoint.relative_to(old).as_posix(),
                                'validation_mse':[.4,.2,.3,.5][i]})
            save_json(group/'selection.json',{'dataset':ds,'horizon':4,'model':'ReMemTree',
                'candidates':choices,'winner':choices[1]})
            winner=old/choices[1]['checkpoint']
            registry.append({'dataset':ds,'horizon':4,'model':'ReMemTree','seed':study.SEED,
                'checkpoint':choices[1]['checkpoint'],'checkpoint_sha256':sha256(winner)})
        save_json(suite/'checkpoint_registry.json',registry)
        save_json(suite/'training_complete.json',{'status':'complete','selected_checkpoints':len(registry),
            'registry_sha256':sha256(suite/'checkpoint_registry.json')})
    monkeypatch.setattr(study,'validate_training',fake_validate)
    # Any attempt to read a test metric is a hard failure, even if it exists.
    read=study.read_json
    def guarded(path):
        assert Path(path).name!='metrics.json','Test metric read is forbidden'
        return read(path)
    monkeypatch.setattr(study,'read_json',guarded)
    calls=[]
    def trainer(cfg,folder):
        index=next(i for i,p in enumerate(study.CANDIDATES) if all(cfg[k]==v for k,v in p.items()))
        ds=cfg['dataset'];suite=results/('weather_clean/full_basis' if ds=='weather_clean' else 'full_basis_cpu')
        manifest=read(suite/'training'/f'{ds}_D4'/'ReMemTree'/f'trial1_seed{study.SEED}'/'data_manifest.json')
        calls.append(dict(cfg))
        return artifact(folder,cfg,manifest,[.3,.1,.1,.25][index],study.CANDIDATES[index])
    monkeypatch.setattr(study,'train',trainer)
    return results,calls


def test_all_twenty_jobs_copy_selected_configs_and_tie_by_candidate_index(phase1,tmp_path):
    source,calls=phase1
    before={str(p):sha256(p) for p in source.rglob('*') if p.is_file()}
    report=study.run(source,tmp_path/'next_output')
    assert report['training_jobs']==20 and len(calls)==20
    assert report['datasets']==list(study.DATASETS)
    assert all(choice['winner']['candidate_index']==1 for choice in report['selections'])
    assert all(len(choice['candidates'])==4 for choice in report['selections'])
    for cfg in calls:
        assert cfg['seed']==study.SEED and cfg['steps']==300 and cfg['device']=='cpu'
        assert cfg['threads']==1 and cfg['debug'] and cfg['suite_role']=='development'
        assert cfg['lr']==.0003 and cfg['lookback']==32 and cfg['basis']=='complete'
        assert Path(cfg['data_root']).is_absolute() and cfg['dataset']!='weather'
    assert not report['source_test_metrics_read'] and not report['test_predictions_performed']
    design=study.read_json(tmp_path/'next_output'/'study_design.json')
    assert not design['source_weights_copied'] and 'constructs all split arrays' in design['loader_disclosure']
    assert all(sha256(p)==h for p,h in before.items())
    assert not list((tmp_path/'next_output').rglob('metrics.json'))


def test_plan_train_report_are_separate_and_completed_resume_does_not_retrain(phase1,tmp_path):
    source,calls=phase1;output=tmp_path/'study'
    study.run(source,output,['etth1'],stage='plan');assert calls==[]
    study.run(source,output,['etth1'],stage='train');assert len(calls)==4
    assert not (output/'study_complete.json').exists()
    report=study.run(source,output,['etth1'],stage='report');assert len(calls)==4
    hashes={str(p):sha256(p) for p in output.rglob('*') if p.is_file()}
    again=study.run(source,output,['etth1']);assert again==report and len(calls)==4
    assert all(sha256(p)==h for p,h in hashes.items())


def test_report_without_completed_training_cannot_run_any_training(phase1,tmp_path):
    source,calls=phase1
    with pytest.raises(FileNotFoundError):study.run(source,tmp_path/'study',['etth1'],stage='report')
    assert calls==[]


def test_separate_dataset_roots_support_parallel_scope_without_global_manifest(phase1,tmp_path):
    source,calls=phase1
    a=study.run(source,tmp_path/'etth1',['etth1'])
    b=study.run(source,tmp_path/'weather_clean',['weather_clean'])
    assert a['datasets']==['etth1'] and b['datasets']==['weather_clean'] and len(calls)==8
    with pytest.raises(ValueError,match='Immutable study evidence changed'):
        study.run(source,tmp_path/'etth1',['etth1','weather_clean'])
    assert len(calls)==8


def test_failed_partial_job_is_preserved_without_automatic_retry(phase1,tmp_path,monkeypatch):
    source,calls=phase1;output=tmp_path/'study'
    def fail(cfg,folder):
        Path(folder,'partial.txt').write_text('partial state')
        raise RuntimeError('injected candidate failure')
    monkeypatch.setattr(study,'train',fail)
    with pytest.raises(RuntimeError,match='injected'):study.run(source,output,['etth1'])
    failures=list(output.rglob('failure.json'));assert len(failures)==1
    before=failures[0].read_bytes()
    with pytest.raises(RuntimeError,match='Failed/incomplete job preserved'):
        study.run(source,output,['etth1'])
    assert failures[0].read_bytes()==before and not (output/'study_complete.json').exists()


def test_deleted_previously_completed_candidate_is_not_retrained(phase1,tmp_path):
    source,calls=phase1;output=tmp_path/'study'
    study.run(source,output,['etth1'],stage='train');assert len(calls)==4
    shutil.rmtree(output/'etth1'/'candidate1_unit_norm__shared')
    with pytest.raises(ValueError,match='do not silently retrain'):
        study.run(source,output,['etth1'])
    assert len(calls)==4


@pytest.mark.parametrize('change',['selection_annotation','checkpoint','source_csv'])
def test_source_identity_changes_fail_closed_after_design(phase1,tmp_path,change):
    source,calls=phase1;output=tmp_path/'study'
    study.run(source,output,['etth1'],stage='plan')
    group=source/'full_basis_cpu'/'training'/'etth1_D4'/'ReMemTree'
    if change=='selection_annotation':
        value=study.read_json(group/'selection.json');value['annotation']='changed'
        save_json(group/'selection.json',value)
    elif change=='checkpoint':
        (group/f'trial1_seed{study.SEED}'/'checkpoint.pt').write_bytes(b'corrupt')
    else:(source.parent/'data'/'etth1.csv').write_text('changed source')
    with pytest.raises(Exception):study.run(source,output,['etth1'])
    assert calls==[]


def test_wrong_source_winner_rejected_before_any_output(phase1,tmp_path):
    source,calls=phase1
    path=source/'full_basis_cpu'/'training'/'etth1_D4'/'ReMemTree'/'selection.json'
    value=study.read_json(path);value['winner']=value['candidates'][0];save_json(path,value)
    with pytest.raises(ValueError,match='validation-only minimum'):
        study.run(source,tmp_path/'study',['etth1'])
    assert not (tmp_path/'study').exists() and calls==[]


def test_actual_model_mechanism_must_match_config_and_summary(phase1,tmp_path,monkeypatch):
    source,calls=phase1;original=study.train
    def wrong(cfg,folder):
        checkpoint=original(cfg,folder)
        payload=torch.load(checkpoint,weights_only=True)
        payload['model_config']['readout_mode']='wrong';torch.save(payload,checkpoint)
        summary=study.read_json(Path(folder)/'training_summary.json');summary['checkpoint_sha256']=sha256(checkpoint)
        save_json(Path(folder)/'training_summary.json',summary)
    monkeypatch.setattr(study,'train',wrong)
    with pytest.raises(ValueError,match='actual model mechanism mismatch'):
        study.run(source,tmp_path/'study',['etth1'])


def test_import_guard_rejects_old_editable_package(monkeypatch,tmp_path):
    monkeypatch.setattr(study.rememtree,'__file__',str(tmp_path/'old'/'rememtree'/'__init__.py'))
    with pytest.raises(RuntimeError,match='Wrong editable/import environment'):study.assert_next_import()


@pytest.mark.parametrize('datasets',[[],['weather'],['etth1','etth1'],['unknown']])
def test_dataset_scope_is_predeclared_and_excludes_raw_weather(phase1,tmp_path,datasets):
    source,calls=phase1
    with pytest.raises(ValueError,match='nonempty unique subset'):
        study.run(source,tmp_path/'study',datasets)
    assert calls==[]


def test_output_can_never_write_into_original_project(phase1):
    source,calls=phase1
    with pytest.raises(ValueError,match='separate from original'):
        study.run(source,source/'illegal_study',['etth1'])
    assert calls==[] and not (source/'illegal_study').exists()


def test_source_actual_basis_cannot_disagree_with_its_training_config(phase1,tmp_path):
    source,calls=phase1;suite=source/'full_basis_cpu'
    checkpoint=suite/'training'/'etth1_D4'/'ReMemTree'/f'trial1_seed{study.SEED}'/'checkpoint.pt'
    payload=torch.load(checkpoint,weights_only=True);payload['model_config']['basis']='contrast'
    torch.save(payload,checkpoint);digest=sha256(checkpoint)
    summary=study.read_json(checkpoint.parent/'training_summary.json');summary['checkpoint_sha256']=digest
    save_json(checkpoint.parent/'training_summary.json',summary)
    registry=study.read_json(suite/'checkpoint_registry.json')
    next(row for row in registry if row['dataset']=='etth1')['checkpoint_sha256']=digest
    save_json(suite/'checkpoint_registry.json',registry)
    complete=study.read_json(suite/'training_complete.json');complete['registry_sha256']=sha256(suite/'checkpoint_registry.json')
    save_json(suite/'training_complete.json',complete)
    with pytest.raises(ValueError,match='Source actual model must be'):
        study.run(source,tmp_path/'study',['etth1'])
    assert calls==[] and not (tmp_path/'study').exists()
