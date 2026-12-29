import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from rememtree.context import ContextConfig
from rememtree.train_context import train_context

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from predict_context import predict
from verify_context_artifacts import relocate

def test_portable_saved_model_prediction_has_correct_raw_future_labels(tmp_path):
    root=tmp_path/'data';root.mkdir();t=np.arange(60,dtype=float)
    values=np.column_stack((np.sin(t/3)+t/30,np.cos(t/5)))
    frame=pd.DataFrame({'date':t.astype(int),'a':values[:,0],'b':values[:,1]})
    frame.to_csv(root/'illness.csv',index=False)
    cfg={'dataset':'illness','data_root':str(root),'lookback':4,'horizon':2,'clip':1000.,'split':'ratio',
        'context':ContextConfig(mode='revin').to_dict(),'selection_normalizers':{'mse':2.,'mae':1.},
        'seed':17,'debug':True,'threads':1,'reference':{'ridge':1.,'coupling':'diagonal','loss':'huber'},
        'training_loss':'balanced','feature_dim':4,'state_dim':4,'steps':2,'validate_every':1,'burn_in':2,
        'score_length':3,'batch_size':2}
    checkpoint=train_context(cfg,tmp_path/'training')
    predict(checkpoint,root,'test',tmp_path/'prediction')
    with np.load(tmp_path/'prediction'/'predictions.npz') as a:
        np.testing.assert_allclose(a['raw_truth'],values[50:],atol=1e-12)
        np.testing.assert_allclose(a['truth'],(values[50:]-values[:42].mean(0))/values[:42].std(0),atol=1e-12)
        assert np.isfinite(a['prediction']).all()
    with pytest.raises(FileExistsError):predict(checkpoint,root,'test',tmp_path/'prediction')
    frame.loc[0,'a']+=1.;frame.to_csv(root/'illness.csv',index=False)
    with pytest.raises(ValueError,match='Data mismatch'):predict(checkpoint,root,'test',tmp_path/'altered')

def test_artifact_mapping_respects_directory_boundaries():
    mapping={'/root/run':'C:/copy','/root/run/results':'D:/results'}
    assert relocate('/root/run/results/a.json',mapping)==Path('D:/results/a.json')
    assert relocate('/root/run/src/a.py',mapping)==Path('C:/copy/src/a.py')
    assert relocate('/root/runner/file',mapping)==Path('/root/runner/file')
