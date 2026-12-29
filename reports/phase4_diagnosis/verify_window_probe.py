"""Independently refit the six declared winners with original dense operators."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import json,math,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import reference_probe as first
import reference_window_probe as extension
from rememtree.train import fit_ridge

def main():
    root=HERE/'reference_window_probe_v1';complete=first.read(root/'complete.json');plan=first.read(root/'design.json')
    assert complete['candidate_count']==270 and complete['reused']==72 and complete['new_candidate_grid_points']==198
    for name,digest in complete['output_files_sha256'].items():assert first.sha(root/name)==digest
    checks=[];all_reused=0
    for task,summary in zip(plan['tasks'],complete['summaries'],strict=True):
        assert task['dataset']==summary['dataset'];dataset=task['dataset'];cfg=task['selected_config'];winner=summary['descriptive_winner'];L=winner['lookback']
        scaler=first.Scaler.from_dict(task['numerical_manifest']['scaler'])
        segments,_,manifest=first.load_dataset(dataset,first.DATA,L,4,cfg['clip'],cfg.get('max_channels'),cfg['split'],scaler)
        train,val=segments['train'],segments['val'];del segments
        x=train.inputs()[:train.n_origins];xv=val.inputs()[:val.n_origins];p=manifest['p']
        for start in [0,1,L-1,L+2,max(0,train.n_origins-5)]:
            stop=min(start+5,train.n_origins)
            block=extension.design_rows(train,start,stop,L)
            assert np.array_equal(block[:,:-1],x[start:stop]) and np.array_equal(block[:,-1],np.ones(stop-start))
        a=winner['prior_strength'];current=x[:,:p]*math.sqrt(L)
        weight=fit_ridge(x,train.y[4:]-a*current,winner['ridge'],first.training_label_mask(train))
        weight[np.arange(p),np.arange(p)]+=a*math.sqrt(L)
        stored64=weight.astype(np.float32).astype(np.float64)
        with np.load(root/(dataset+'_weights.npz'),allow_pickle=False) as z:probe=z['candidate'+str(winner['candidate_index'])]
        delta=float(np.max(np.abs(stored64-probe)))
        assert np.allclose(stored64,probe,rtol=1e-5,atol=1e-6),(dataset,delta)
        original_prediction,_=first.predict(xv,stored64,cfg['r_b']);probe_prediction,_=first.predict(xv,probe,cfg['r_b'])
        exact_probe=first.score(probe_prediction,val,scaler,None);independent=first.score(original_prediction,val,scaler,None)
        for metric in ['mse','mae']:
            assert math.isclose(exact_probe[metric],winner['validation_'+metric],rel_tol=1e-11,abs_tol=1e-13),(dataset,metric)
            assert math.isclose(independent[metric],winner['validation_'+metric],rel_tol=1e-6,abs_tol=1e-8),(dataset,metric)
        old=first.read(HERE/'reference_probe_v1'/(dataset+'.json'))
        for row in summary['all_candidates']:
            if not row['reused']:continue
            old_row=old['all_candidates'][row['reuse_source_candidate_index']]
            for field in ['ridge','prior_strength','train_mse','train_mae','validation_mse','validation_mae','train_projection_rate','validation_projection_rate']:
                assert row[field]==old_row[field],(dataset,field)
            all_reused+=1
        feasible=[r for r in summary['all_candidates'] if r['jointly_nonworse_than_current_reference']]
        rebuilt=min(feasible,key=lambda r:(r['validation_minimax_vs_current_reference'],not r['is_original_tuple'],r['lookback'],-r['ridge'],r['prior_strength'],r['candidate_index']))
        assert rebuilt==winner
        checks.append({'dataset':dataset,'input_blocks_bitwise_equal_to_original_Segment_inputs':True,
          'max_abs_saved_weight_difference':delta,'max_abs_prediction_difference':float(np.max(np.abs(original_prediction-probe_prediction))),
          'independent_original_operator_validation_mse':independent['mse'],'independent_original_operator_validation_mae':independent['mae'],
          'probe_validation_mse':winner['validation_mse'],'probe_validation_mae':winner['validation_mae'],'selection_rebuilt_exactly':True})
        print(json.dumps(checks[-1]),flush=True)
    assert all_reused==72
    output=HERE/'reference_window_probe_verification.json'
    first.write_new(output,{'passed':True,'candidate_count':270,'reused_records_verified_exactly':72,'independent_winner_refits':6,
      'test_predictions_performed':False,'complete_sha256':first.sha(root/'complete.json'),'checks':checks})
    print(json.dumps({'passed':True,'winner_refits':6,'reused_records_verified':72,'report':str(output)}),flush=True)
if __name__=='__main__':main()
