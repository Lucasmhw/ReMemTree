"""Plot protocol checks use only explicitly synthetic artifact fixtures."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def module():
    path=Path(__file__).parents[1]/'scripts/plot_refinement.py'
    spec=importlib.util.spec_from_file_location('refinement_plot_test',path)
    loaded=importlib.util.module_from_spec(spec); spec.loader.exec_module(loaded)
    return loaded


def test_validation_only_never_loads_confirmation_and_seals_hashes(tmp_path,monkeypatch):
    plot=module(); studies=tmp_path/'studies'; studies.mkdir()
    (studies/'global_selection.json').write_text('{}',encoding='utf-8')
    rows=[{'dataset':d,'candidate_index':i,'validation_mse':1+.2*i+.1*j}
          for j,d in enumerate(plot.study.DATASETS) for i in range(4)]
    monkeypatch.setattr(plot,'load_studies',lambda *_:(pd.DataFrame(rows),{}))
    monkeypatch.setattr(plot,'load_confirmation',lambda *_:pytest.fail('Validation-only read test artifacts'))
    report=plot.run(tmp_path/'forbidden_test',studies,tmp_path/'figures',True)
    assert report['test_records_verified']==0 and list(report['figure_types'])==['R01','R02']
    assert len(report['artifacts_sha256'])==4
    for name,digest in report['artifacts_sha256'].items():
        assert plot.sha256(tmp_path/'figures'/name)==digest
    with pytest.raises(ValueError,match='new/empty'):
        plot.run(tmp_path/'forbidden_test',studies,tmp_path/'figures',True)


def test_fixed_primary_seed_coverage_rejects_omissions_and_duplicates():
    plot=module()
    rows=[{'model':label,'seed':seed} for label in plot.PRIMARY
          for seed in (plot.SEEDS[:1] if label==plot.PRIMARY[-1] else plot.SEEDS)]
    assert [len(g) for g in plot.primary_groups(list(reversed(rows)))]==[3]*8+[1]
    for broken in (rows[:-1],rows+[rows[0]]):
        with pytest.raises(ValueError,match='Incomplete/duplicate'):
            plot.primary_groups(broken)


def test_all_confirmation_plot_types_render_from_synthetic_arrays(tmp_path):
    plot=module(); metrics=[]; jobs=[]
    labels=[family+'/'+policy for family in ('Control','Refined')
            for policy in (*plot.POLICIES,'base','persistence_raw')]+list(plot.PRIMARY[2:7])+[plot.PRIMARY[-1]]
    for label in labels:
        for seed in (plot.SEEDS[:1] if label==plot.PRIMARY[-1] else plot.SEEDS):
            folder=tmp_path/label/str(seed); folder.mkdir(parents=True)
            truth=np.arange(35,dtype=float).reshape(5,7)/100
            np.savez(folder/'predictions.npz',origin=np.arange(5),target_index=np.arange(5)+4,
                     y_true=truth,y_pred=truth+.2)
            metrics.append({'model':label,'seed':seed,'mse':.04,'mae':.2,'resource_cost':.5,
                            'n_origins':5,'checkpoint_sha256':f'{label.split("/")[0]}_{seed}',
                            '_path':str(folder/'metrics.json'),'column_order':list('abcdefg')})
    assert len(metrics)==52
    for suite,model in [('control','ReMemTree'),('refined','ReMemTree')]+[('baselines',m) for m in plot.PRIMARY[2:7]]:
        for i,lr in enumerate((.0001,.0003,.001,.003)):
            folder=tmp_path/'training'/suite/model/str(i); folder.mkdir(parents=True)
            (folder/'config.json').write_text(json.dumps({'lr':lr}),encoding='utf-8')
            pd.DataFrame({'step':[1,50,1000],'val_selection_mse':[.7,.5,.3]}).to_csv(folder/'train_log.csv',index=False)
            jobs.append({'suite':suite,'model':model,'trial_index':i,'folder':str(folder)})
    output=tmp_path/'rendered'; output.mkdir(); artifacts={}
    plot.plot_confirmation(metrics,{'training_jobs':jobs},plot.load_path_map({}),output,artifacts)
    assert set(artifacts)=={f'R0{i}.{ext}' for i in range(3,7) for ext in ('png','pdf')}
    assert all((output/name).stat().st_size>1000 for name in artifacts)


def test_completed_audit_hash_and_unique_coverage_are_required(tmp_path):
    plot=module()
    path=tmp_path/'artifact_verification.json'
    content={'passed':True,'count':52,'checked':[{'metrics':str(tmp_path/str(i)/'metrics.json')}
                                              for i in range(52)]}
    plot.save_json(path,content)
    complete={'artifact_verification_sha256':plot.sha256(path)}
    assert len(plot.completion_audit(tmp_path,complete,plot.load_path_map({}),{}))==52
    content['checked'][-1]=content['checked'][0]
    plot.save_json(path,content)
    with pytest.raises(ValueError,match='Artifact hash mismatch'):
        plot.completion_audit(tmp_path,complete,plot.load_path_map({}),{})
    complete['artifact_verification_sha256']=plot.sha256(path)
    with pytest.raises(ValueError,match='duplicate evaluation'):
        plot.completion_audit(tmp_path,complete,plot.load_path_map({}),{})


@pytest.mark.parametrize('corruption',[None,'null','zero'])
def test_real_cost_reaudit_requires_18_pairs_and_rejects_missing_or_false_costs(tmp_path,corruption):
    from test_execution_cost_report import cost_fixture
    plot=module(); victim=None
    root=tmp_path/'results'
    for family in ('Control','Refined'):
        for seed in plot.SEEDS:
            for policy in plot.POLICIES:
                folder=cost_fixture(root/family,family+'/'+policy,seed,cheap=policy=='adaptive')
                if family=='Refined' and seed==plot.SEEDS[0] and policy=='adaptive': victim=folder
    sentinel=tmp_path/'existing_reports.json'
    sentinel.write_text('preserve sealed reports',encoding='utf-8')
    before={str(p):plot.sha256(p) for p in root.rglob('*') if p.is_file()}
    if corruption:
        metric=plot.read_json(victim/'metrics.json')
        metric['resource_cost']=None if corruption=='null' else 0.
        metric['total_objective']=None if corruption=='null' else metric['model_sse_sum']
        plot.save_json(victim/'metrics.json',metric)
        with pytest.raises(ValueError,match='all 18 valid seed pairs|ledger does not reconstruct'):
            plot.verify_cost_scope(root,{'execution_cost_pairs':18,'execution_cost_complete_groups':6})
    else:
        plot.verify_cost_scope(root,{'execution_cost_pairs':18,'execution_cost_complete_groups':6})
        assert {str(p):plot.sha256(p) for p in root.rglob('*') if p.is_file()}==before
    assert sentinel.read_text(encoding='utf-8')=='preserve sealed reports'
    assert not list(root.rglob('execution_cost_report.json'))
