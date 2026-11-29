import csv,importlib.util,sys
from pathlib import Path
import numpy as np
import pytest
from rememtree.utils import save_json,sha256

scripts=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(scripts))
import evaluate_context_study as evaluation

def test_evaluation_recomputes_saved_metrics_and_hashes(tmp_path):
    entry={'dataset':'synthetic','seed':17};prediction=np.array([[1.,2.],[0.,0.]])
    truth=np.array([[0.,2.],[1.,0.]])
    path=tmp_path/'predictions.npz';np.savez_compressed(path,prediction=prediction,truth=truth)
    record={'entry':entry,'predictions_sha256':sha256(path),'metrics':{'mse':.5,'mae':.5}}
    save_json(tmp_path/'metrics.json',record);assert evaluation.completed(tmp_path,entry)==record
    record['metrics']['mse']=.4;save_json(tmp_path/'metrics.json',record)
    with pytest.raises(ValueError,match='reproduce'):evaluation.completed(tmp_path,entry)

def test_evaluation_rejects_incomplete_and_wrong_selected_logs(tmp_path):
    fields=['step','train_loss','train_mse','grad_norm','val_selection_score']
    rows=[{'step':i,'val_selection_score':str(s)} for i,s in [(0,1.),(1,.8),(2,.8)]]
    def write():
        with (tmp_path/'train_log.csv').open('w',newline='') as handle:
            w=csv.DictWriter(handle,fieldnames=fields);w.writeheader();w.writerows(rows)
    write();summary={'best_val_selection_score':.8,'best_step':1}
    evaluation.validate_log(tmp_path,{'steps':2},summary,True)
    with pytest.raises(ValueError,match='earliest'):evaluation.validate_log(tmp_path,{'steps':2},{**summary,'best_step':2},True)
    rows.pop();write()
    with pytest.raises(ValueError,match='coverage'):evaluation.validate_log(tmp_path,{'steps':2},summary,True)

def test_report_averages_seed_metrics_and_keeps_stronger_historical_baselines(tmp_path,monkeypatch):
    entries=[]
    for ds in evaluation.study.DATASETS:
        for model in ['full','reference','stateless',*evaluation.study.MODELS]:
            for seed,error in zip(evaluation.study.SEEDS,[-1.,1.,2.] if model=='full' else [2.,2.,2.]):
                entry={'dataset':ds,'variant':model,'seed':seed,'output_key':f'{ds}/{model}/{seed}',
                       'checkpoint_sha256':'fixture','config':{'lookback':2}}
                entries.append(entry);folder=tmp_path/'predictions'/entry['output_key'];folder.mkdir(parents=True)
                p=np.full((3,2),error);y=np.zeros_like(p);np.savez_compressed(folder/'predictions.npz',prediction=p,truth=y)
                save_json(folder/'metrics.json',{'entry':entry,'metrics':evaluation.scores(p,y),
                    'predictions_sha256':sha256(folder/'predictions.npz')})
    historical=tmp_path/'historical.csv'
    with historical.open('w',newline='') as handle:
        w=csv.DictWriter(handle,fieldnames=['dataset','method','metric','mean']);w.writeheader()
        for ds in evaluation.study.DATASETS:
            for method in ['Primary',*evaluation.study.MODELS]:
                for metric in ['mse','mae']:w.writerow({'dataset':ds,'method':method,'metric':metric,'mean':1.5})
    plan={'entries':entries,'historical_summary':str(historical)};save_json(tmp_path/'plan.json',plan)
    save_json(tmp_path/'complete.json',{'completed':96,'plan_sha256':sha256(tmp_path/'plan.json')})
    monkeypatch.setattr(evaluation,'verify_evaluation_plan',lambda *args:plan)
    table,comparisons=evaluation.report(tmp_path)
    own=next(r for r in table if r['model']=='full')
    assert own['mse']==2.;assert own['mae']==pytest.approx(4/3)
    history=evaluation.study.read(tmp_path/'historical_comparison.json')
    patch=next(r for r in history if r['phase4_method']=='PatchTST')
    assert patch['mse_improvement_vs_stronger_baseline_percent']<0
    assert len(evaluation.study.read(tmp_path/'per_seed.json'))==96
    regions=evaluation.study.read(tmp_path/'boundary_diagnostics.json')
    assert len(regions)==192;assert sum(r['origins'] for r in regions)==96*3
