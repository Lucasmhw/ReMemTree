import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('context_study',Path(__file__).resolve().parents[1]/'scripts/run_context_study.py')
study=importlib.util.module_from_spec(spec);spec.loader.exec_module(study)

def test_reference_selection_uses_only_score_and_distinct_mode_history():
    rows=[{'score':.9,'lookback':16,'candidate':0,'mode':'last'},
          {'score':.8,'lookback':16,'candidate':2,'mode':'last'},
          {'score':.8,'lookback':16,'candidate':1,'mode':'last'},
          {'score':.8,'lookback':32,'candidate':0,'mode':'identity'}]
    assert [r['candidate'] for r in study.choose_references(rows)]==[1,0]
    assert [r['lookback'] for r in study.choose_references(rows)]==[16,32]

def test_frozen_json_cannot_be_overwritten(tmp_path):
    path=tmp_path/'plan.json';study.immutable(path,{'a':1});study.immutable(path,{'a':1})
    with pytest.raises(ValueError):study.immutable(path,{'a':2})

def test_baseline_inputs_and_scales_match_selected_own():
    cfg={'dataset':'illness','data_root':'data','horizon':4,'lookback':32,'split':'ratio','clip':1000.,
         'steps':600,'validate_every':50,'seed':17,'selection_normalizers':{'mse':2.,'mae':1.}}
    out=study.baseline_config({'baseline_device':'cuda'},{'config':cfg},'TimeMixer')
    for key in ['dataset','data_root','lookback','horizon','clip','steps','seed']:assert out[key]==cfg[key]
    assert out['selection_mse_normalizer']==2.;assert out['selection_mae_normalizer']==1.
    assert out['baseline']=='TimeMixer'
