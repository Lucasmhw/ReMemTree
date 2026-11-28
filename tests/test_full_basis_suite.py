"""An extension suite must select across clipping bounds on a comparable scale."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_suite import train_suite,evaluate_suite,validate_registry
from run_control_selection import run as control_selection
from rememtree.utils import save_json


def test_full_basis_suite_primary_selection_and_method_identity(tmp_path):
    data=tmp_path/'data';data.mkdir()
    t=np.arange(100)
    pd.DataFrame({'date':t.astype(str),'a':t/20+np.sin(t/7),'b':t/18+np.cos(t/9)}).to_csv(data/'fixture.csv',index=False)
    spec={'method_prefix':'FullBasis/','datasets':['fixture'],'horizons':[1],
        'models':['ReMemTree'],'seeds':[7],
        'training_candidates':[{'clip':2.,'r_b':2.,'r_c':1.},{'clip':6.,'r_b':6.,'r_c':1.}],
        'defaults':{'basis':'complete','zero_readout_init':True,'selection_metric':'standardized_unclipped_mse',
            'data_root':str(data),'lookback':4,'feature_dim':3,'state_dim':4,'burn_in':2,'score_length':2,
            'batch_size':2,'steps':2,'validate_every':1,'device':'cpu','debug':True,'threads':1,
            'K':2,'W':2,'H':4,'epoch_blocks':2,'lambda_M':1e-6,'lambda_C':1e-8},
        'variants':['adaptive','full_retain'],'sensitivity':{}}
    root=tmp_path/'suite';save_json(root/'suite_config.json',spec)
    registry=train_suite(spec,root)
    validate_registry(spec,registry,root)
    group=root/'training/fixture_D1/ReMemTree'
    selection=json.loads((group/'selection.json').read_text())
    assert selection['selection_metric']=='train-standardized UNCLIPPED validation MSE'
    for candidate in selection['candidates']:
        summary=json.loads((Path(candidate['checkpoint']).parent/'training_summary.json').read_text())
        assert candidate['validation_mse']==summary['best_val_selection_mse']
    evaluate_suite(spec,root)
    for variant in spec['variants']:
        metric=json.loads((root/f'benchmark/fixture_D1_s7/{variant}/metrics.json').read_text())
        assert metric['model']==f'FullBasis/{variant}'
        assert metric['basis']=='complete' and metric['graph_zero_sum'] is False
    report=control_selection(root,tmp_path/'control')
    assert report['test_evaluation_count']==1
    metric=json.loads((tmp_path/'control/fixture_D1/test/seed7/metrics.json').read_text())
    assert metric['model']=='FullBasis/adaptive_tuned'
