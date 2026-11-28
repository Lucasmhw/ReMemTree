"""Synthetic orchestration checks; no scientific training or test scores."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).parents[1]/'scripts'))
import run_dataset_evaluation as runner
from rememtree.utils import save_json,sha256


@pytest.fixture
def studies(tmp_path,monkeypatch):
    project=tmp_path/'dataset'; project.mkdir()
    (project/'docs').mkdir(); (project/'docs/DATASET_REFINEMENT_PROTOCOL.md').write_text('Frozen synthetic protocol')
    (project/'scripts').mkdir(); (project/'scripts/frozen.py').write_text('FROZEN=True\n')
    (project/'data').mkdir()
    studies_root=project/'results/dataset_refinement'; output=project/'results/dataset_evaluation'
    evidence={}
    for dataset in runner.DATASETS:
        root=studies_root/dataset; root.mkdir(parents=True)
        csv=project/'data'/f'{dataset}.csv'; csv.write_text(f'Synthetic source identity for {dataset}\n')
        source=root/'source.pt'; source.write_text('Synthetic source weights')
        normalizer=root/'normalizers.json'; save_json(normalizer,{'mse':2.,'mae':1.})
        files={str(p):sha256(p) for p in (csv,source,normalizer)}
        manifest={'dataset':dataset,'sha256':sha256(csv),'horizon':4,'p':2,'columns':['a','b'],
                  'lookback':8,'scaler':{'clip':3.,'mean':[0.,0.],'std':[1.,1.]},
                  'boundaries':[0,70,80,100],'split':'ratio'}
        choice={'winner':{'candidate_index':3,'base_mode':'persistence_delta','training_loss':'mixed_mse_mae'}}
        jobs=[]
        for index,seed in [(i,runner.SEEDS[0]) for i in range(4)]+[(3,s) for s in runner.SEEDS[1:]]:
            folder=root/f'candidate{index}_seed{seed}'; folder.mkdir()
            path=folder/'checkpoint.pt'; path.write_text(f'{dataset} candidate {index} seed {seed}')
            mode,loss=runner.study.CANDIDATES[index].values()
            config={'dataset':dataset,'horizon':4,'seed':seed,'steps':1000 if dataset=='etth2' else 300,
                    'lookback':8,'clip':3.,'basis':'complete','encoder_init':'unit_norm','readout_mode':'directional',
                    'base_mode':mode,'training_loss':loss,'selection_metric':runner.SELECTION,
                    'selection_mse_normalizer':2.,'selection_mae_normalizer':1.,'data_root':str(project/'data'),
                    'device':'cpu','debug':True,'threads':1}
            save_json(folder/'config.json',config)
            files.update({str(p):sha256(p) for p in (path,folder/'config.json')})
            jobs.append({'dataset':dataset,'seed':seed,'candidate_index':index,'folder':str(folder),
                         'checkpoint':str(path),'checkpoint_sha256':sha256(path),'config':config})
        selected=[{**j,'data_manifest':manifest} for j in jobs if j['candidate_index']==3]
        marker=root/'training_complete.json'; save_json(marker,{'status':'complete','training_jobs':6})
        files[str(marker)]=sha256(marker)
        evidence[dataset]={'dataset':dataset,'datasets':[dataset],'training_jobs':jobs,'selected_checkpoints':selected,
                           'selection':choice,'files_sha256':files,'test_predictions_performed':False}
    verified=[]
    def verify(root):
        dataset=Path(root).name; verified.append(dataset)
        if not (Path(root)/'training_complete.json').is_file(): raise ValueError('Missing actual runner-validated training evidence')
        return deepcopy(evidence[dataset])
    monkeypatch.setattr(runner,'project_root',lambda:project)
    monkeypatch.setattr(runner.study,'verify_study',verify)
    return project,studies_root,output,evidence,verified


def test_freeze_revalidates_all_36_trainings_and_seals_exact_54_scope(studies,monkeypatch):
    project,roots,output,evidence,verified=studies
    monkeypatch.setattr(runner,'evaluate',lambda *_:pytest.fail('Freeze must not predict'))
    frozen=runner.run('freeze',roots,output)
    assert verified==list(runner.DATASETS)
    assert frozen['training_job_count']==36 and len(frozen['training_jobs'])==36
    assert len(frozen['selected_checkpoints'])==18 and len(frozen['expected_test_evaluations'])==54
    assert frozen['analysis_stage']=='post_test_exploration' and frozen['independent_confirmation'] is False
    assert frozen['controller_cost_ranking_performed'] is False
    for record in frozen['expected_test_evaluations']:
        assert record['variant'] in runner.VARIANTS
        assert record['expected']['config']['base_mode']=='persistence_delta'
        assert record['expected']['config']['training_loss']=='mixed_mse_mae'
        assert record['expected']['config']['selection_metric']==runner.SELECTION
        assert record['expected']['checkpoint_sha256']==sha256(record['checkpoint'])
    before=(output/'pretest_freeze.json').read_bytes()
    assert runner.run('freeze',roots,output)==frozen
    assert (output/'pretest_freeze.json').read_bytes()==before


def test_evaluate_needs_prior_freeze_and_does_not_adopt_partial_outputs(studies,monkeypatch):
    _,roots,output,_,verified=studies
    monkeypatch.setattr(runner,'evaluate',lambda *_:pytest.fail('No inference'))
    with pytest.raises(ValueError,match='pre-existing complete global freeze'):
        runner.run('evaluate',roots,output)
    assert verified==[]
    folder=output/'benchmark'/'partial'; folder.mkdir(parents=True)
    (folder/'stdout.log').write_text('partial failed job')
    with pytest.raises(ValueError,match='Partial test artifacts'):
        runner.run('all',roots,output)
    assert not (output/'pretest_freeze.json').exists()


@pytest.mark.parametrize('corruption',['missing_task','missing_seed','duplicate_job','wrong_head','wrong_loss'])
def test_incomplete_or_substituted_training_cannot_freeze(studies,corruption):
    _,roots,output,evidence,_=studies
    item=evidence['etth2']
    if corruption=='missing_task': (roots/'etth2/training_complete.json').unlink()
    elif corruption=='missing_seed': item['selected_checkpoints'].pop()
    elif corruption=='duplicate_job': item['training_jobs'][-1]=item['training_jobs'][0]
    elif corruption=='wrong_head': item['selected_checkpoints'][0]['config']['readout_mode']='shared'
    else: item['selected_checkpoints'][0]['config']['training_loss']='mse'
    with pytest.raises(ValueError): runner.run('freeze',roots,output)
    assert not (output/'pretest_freeze.json').exists()


@pytest.mark.parametrize('change',['source','checkpoint','normalizer','csv'])
def test_frozen_evidence_changes_stop_before_inference(studies,monkeypatch,change):
    project,roots,output,evidence,_=studies
    runner.run('freeze',roots,output)
    paths={'source':project/'scripts/frozen.py','checkpoint':Path(evidence['etth1']['selected_checkpoints'][0]['checkpoint']),
           'normalizer':roots/'etth1/normalizers.json','csv':project/'data/etth1.csv'}
    paths[change].write_text('Changed after freeze')
    monkeypatch.setattr(runner,'evaluate',lambda *_:pytest.fail('Changed frozen evidence must not infer'))
    with pytest.raises(ValueError,match='changed'):
        runner.run('evaluate',roots,output)


def install_fake_evaluator(monkeypatch,frozen):
    records={r['checkpoint']+r['variant']:r for r in frozen['expected_test_evaluations']}
    calls=[]
    def evaluate(checkpoint,folder,variant,split,overrides):
        assert split=='test' and variant in runner.VARIANTS
        record=records[checkpoint+variant]
        calls.append((record['expected']['dataset'],record['expected']['seed'],variant))
        save_json(folder/'metrics.json',record['expected'])
        save_json(folder/'data_manifest.json',record['data_manifest'])
    def verify(path,expected,checkpoint,allow_running=False):
        metric=runner.read_json(path)
        if metric!=expected: raise ValueError('Synthetic evaluation identity mismatch')
        status=runner.read_json(Path(path).parent/'job_status.json')['status']
        assert allow_running or status=='complete'
        return {'metrics':str(path),'metrics_sha256':sha256(path),'checkpoint_sha256':sha256(checkpoint),
                'source_targets_verified':True,'predictions_checked':16,'truth_sha256':expected['dataset'],
                'origin_sha256':'same origins','task_signature':{'fixture':'same task'},
                'reload_verified_on':'test','reload_check':{'passed':True,'max_abs_diff':0}}
    monkeypatch.setattr(runner,'evaluate',evaluate)
    monkeypatch.setattr(runner,'verify_evaluation',verify)
    return calls


def test_evaluations_are_serial_fixed_order_reused_and_reported_only_when_complete(studies,monkeypatch):
    _,roots,output,_,_=studies
    frozen=runner.run('freeze',roots,output)
    calls=install_fake_evaluator(monkeypatch,frozen)
    import summarize_results
    summaries=[]
    def summarize(root,target,comparison_scope):
        assert comparison_scope=='forecast_task' and len(list(Path(root).rglob('metrics.json')))==54
        summaries.append(str(target)); save_json(Path(target)/'fixture_summary.json',{'all_54':True})
    monkeypatch.setattr(summarize_results,'summarize',summarize)
    with pytest.raises(ValueError,match='exact complete 54'):
        runner.run('report',roots,output)
    assert summaries==[]
    result=runner.run('all',roots,output)
    assert calls==[(d,s,v) for d in runner.DATASETS for s in runner.SEEDS for v in runner.VARIANTS]
    assert result['evaluations']==54 and result['training_jobs_verified']==36
    assert result['analysis_stage']=='post_test_exploration'
    assert result['selected_mechanisms']['etth2']['training_loss']=='mixed_mse_mae'
    assert (output/'dataset_evaluation_complete.json').is_file()
    runner.run('evaluate',roots,output)
    assert len(calls)==54
    assert runner.run('report',roots,output)==result
    first=Path(frozen['expected_test_evaluations'][0]['path'])
    first.write_text('{}')
    with pytest.raises(ValueError,match='identity mismatch'):
        runner.run('evaluate',roots,output)
    assert len(calls)==54


def test_foreign_targets_or_missing_source_verification_block_completion(studies,monkeypatch):
    _,roots,output,_,_=studies
    frozen=runner.run('freeze',roots,output)
    install_fake_evaluator(monkeypatch,frozen)
    runner.run('evaluate',roots,output)
    original=runner.verify_evaluation
    monkeypatch.setattr(runner,'verify_evaluation',lambda *a,**k:{**original(*a,**k),'source_targets_verified':False})
    with pytest.raises(ValueError,match='actual source CSV'):
        runner.run('report',roots,output)
    assert not (output/'dataset_evaluation_complete.json').exists()


def test_actual_new_objective_checkpoint_has_exact_test_reload_for_all_three_policies(tmp_path):
    from test_reference_objectives import fixture_config
    from rememtree.train import train,checkpoint_load
    config=fixture_config(tmp_path)
    config.update(horizon=4,H=4,W=4,K=3,seed=runner.SEEDS[0],debug=True,threads=1)
    checkpoint=train(config,tmp_path/'trained')
    payload=checkpoint_load(checkpoint)[1]
    manifest=payload['data_manifest']
    audits=[]
    for variant in runner.VARIANTS:
        folder=tmp_path/'evaluations'/variant
        overrides={'model_label':runner.PREFIX+variant,'suite_role':'benchmark',
                   'analysis_stage':'post_test_exploration','primary_prediction_variant':'full_retain'}
        identity={key:config[key] for key in ('dataset','horizon','seed','lookback','base_mode','training_loss',
                     'selection_metric','selection_mse_normalizer','selection_mae_normalizer','encoder_init','readout_mode')}
        identity.update(overrides)
        expected={'dataset':'fixture','horizon':4,'seed':runner.SEEDS[0],'model':runner.PREFIX+variant,
                  'execution_variant':variant,'suite_role':'benchmark','split':'test','checkpoint_sha256':sha256(checkpoint),
                  'base_mode':'persistence_delta','basis':'complete','encoder_init':'unit_norm','readout_mode':'directional',
                  'config':identity}
        record={'path':str(folder/'metrics.json'),'checkpoint':str(checkpoint),'expected':expected,'data_manifest':manifest}
        runner.completed_job(folder,'metrics.json',lambda:runner.evaluate(checkpoint,folder,variant,'test',overrides),
                             validator=lambda:runner.check_evaluation(record,allow_running=True))
        audit=runner.check_evaluation(record); audits.append(audit)
        assert audit['source_targets_verified'] and audit['predictions_checked']==16
        assert audit['reload_verified_on']=='test' and audit['reload_check']['max_abs_diff']==0
        assert audit['reload_check']['passed']
    assert len({a['truth_sha256'] for a in audits})==len({a['origin_sha256'] for a in audits})==1
