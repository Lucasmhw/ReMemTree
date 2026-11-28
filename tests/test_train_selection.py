"""Selection-metric control-flow tests with explicitly synthetic fixtures."""
import importlib
import json

import numpy as np
import pandas as pd
import pytest

from rememtree.data import load_dataset
from rememtree.train import checkpoint_load


@pytest.mark.parametrize('selection_metric,expected_step',[
    ('model_scale',2),('standardized_unclipped_mse',1)])
def test_selected_checkpoint_uses_declared_validation_metric(tmp_path,monkeypatch,selection_metric,expected_step):
    training_module=importlib.import_module('rememtree.train')
    values=np.random.default_rng(5).normal(size=(80,2))
    values[56:64]=10  # Deliberate out-of-training-range validation fixture.
    frame=pd.DataFrame(values,columns=['a','b'])
    frame.insert(0,'date',np.arange(80));frame.to_csv(tmp_path/'fixture.csv',index=False)
    segments,scaler,_=load_dataset('fixture',tmp_path,2,1)
    bounded=segments['val'].y[1:]
    predictions=[bounded+1,bounded.copy()]
    call_count=0
    def controlled_validation(_model,_segment):
        nonlocal call_count
        # The first two calls deliberately reverse bounded/unclipped ordering.
        # Remaining calls stand in for the two equal reload checks only.
        index=call_count if call_count<2 else expected_step-1
        call_count+=1
        return predictions[index].copy()
    monkeypatch.setattr(training_module,'dense_predict',controlled_validation)
    config={'dataset':'fixture','data_root':str(tmp_path),'lookback':2,'horizon':1,
            'feature_dim':2,'state_dim':3,'device':'cpu','seed':3,'steps':2,
            'validate_every':1,'burn_in':1,'score_length':2,'batch_size':2,
            'basis':'complete','zero_readout_init':True,'selection_metric':selection_metric}
    checkpoint=training_module.train(config,tmp_path/'run')
    model,payload=checkpoint_load(checkpoint)
    summary=json.loads((tmp_path/'run'/'training_summary.json').read_text(encoding='utf-8'))
    assert payload['best_step']==summary['best_step']==expected_step
    assert model.cfg.basis=='complete'
    assert payload['selection_metric']==summary['selection_metric']==selection_metric
    assert summary['zero_readout_init'] is True
    selected=predictions[expected_step-1]
    selected_model_mse=float(np.mean((selected-bounded)**2))
    raw_truth=(segments['val'].raw[1:]-scaler.mean)/scaler.std
    expected_selection=(selected_model_mse if selection_metric=='model_scale' else
                        float(np.mean((selected*np.sqrt(2)-raw_truth)**2)))
    assert summary['best_val_mse_model_scale']==pytest.approx(selected_model_mse)
    assert summary['best_val_selection_mse']==pytest.approx(expected_selection)
    assert payload['best_val_selection_mse']==pytest.approx(expected_selection)
    assert payload['val_selection_mse']==pytest.approx(expected_selection)
    assert payload['val_mse']==pytest.approx(selected_model_mse)
    log=pd.read_csv(tmp_path/'run'/'train_log.csv')
    assert ('val_selection_mse' in log.columns)==(selection_metric!='model_scale')
    if selection_metric!='model_scale':
        assert log.val_selection_mse.iloc[0]<log.val_selection_mse.iloc[1]
    assert log.val_mse.iloc[0]>log.val_mse.iloc[1]


def test_real_full_basis_training_reload_matches_selected_validation_score(tmp_path):
    """Actual two-step training, not the mocked ordering test above."""
    training_module=importlib.import_module('rememtree.train')
    values=np.random.default_rng(17).normal(size=(80,4))
    values[56:64]+=5
    frame=pd.DataFrame(values,columns=['a','b','c','d'])
    frame.insert(0,'date',np.arange(80));frame.to_csv(tmp_path/'fixture.csv',index=False)
    config={'dataset':'fixture','data_root':str(tmp_path),'lookback':2,'horizon':1,
            'feature_dim':2,'state_dim':3,'device':'cpu','seed':7,'steps':2,
            'validate_every':1,'burn_in':2,'score_length':3,'batch_size':2,
            'basis':'complete','zero_readout_init':True,
            'selection_metric':'standardized_unclipped_mse'}
    checkpoint=training_module.train(config,tmp_path/'actual_training')
    restored,payload=checkpoint_load(checkpoint)
    segments,scaler,_=load_dataset('fixture',tmp_path,2,1)
    predicted=training_module.dense_predict(restored,segments['val'])
    target=(segments['val'].raw[1:]-scaler.mean)/scaler.std
    selected_score=float(np.mean((predicted*np.sqrt(4)-target)**2))
    assert np.isfinite(predicted).all()
    assert payload['val_selection_mse']==pytest.approx(selected_score,rel=1e-14)
    assert payload['val_mse']==pytest.approx(float(np.mean((predicted-segments['val'].y[1:])**2)),rel=1e-14)
    report=json.loads((tmp_path/'actual_training'/'reload_check.json').read_text(encoding='utf-8'))
    assert report['passed'] is True and report['max_abs_diff']==0
