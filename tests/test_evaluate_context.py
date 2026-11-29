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
