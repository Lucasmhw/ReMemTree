"""Independent small-matrix checks and inventory audit for the completed probe."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import hashlib,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import reference_probe as probe

rng=np.random.default_rng(20261129);p,L,T=3,4,37
x=rng.normal(size=(T,p*L));y=rng.normal(size=(T,p));mask=np.ones_like(y,dtype=bool)
mask[[0,2,8,13],0]=False;mask[[1,8,20],1]=False
results=[]
for observed in [None,mask]:
    candidates,endpoints,_=probe.fixed_candidates(x,y,observed,L)
    design=np.column_stack((x,np.ones(T)))
    prior=np.zeros((p,design.shape[1]));prior[np.arange(p),np.arange(p)]=np.sqrt(L)
    for lam,a,weight in candidates:
        direct=np.empty_like(weight)
        for j in range(p):
            rows=np.ones(T,dtype=bool) if observed is None else observed[:,j]
            xx=design[rows];yy=y[rows,j]
            gram=xx.T@xx+lam*np.eye(design.shape[1])
            direct[j]=np.linalg.solve(gram,xx.T@yy+lam*a*prior[j])
        error=float(np.max(np.abs(direct.astype(np.float32).astype(np.float64)-weight)))
        assert np.allclose(direct,weight,rtol=1e-6,atol=1e-7)
        endpoint=((1-a)*endpoints[lam][0]+a*endpoints[lam][1])
        normal_error=float(np.max(np.abs(direct-endpoint)))
        assert normal_error<1e-11
        prediction,rate=probe.predict(x,weight,.7)
        assert np.max(np.linalg.norm(prediction,axis=-1))<=.7+1e-14
        results.append({'masked':observed is not None,'ridge':lam,'prior_strength':a,
                        'direct_normal_equation_max_abs_error_float64':normal_error,
                        'max_abs_weight_error_after_float32':error,'projected_norm_bound_passed':True})
folder=HERE/'reference_probe_v1';complete=probe.read(folder/'complete.json')
assert complete['candidate_count']==72 and complete['dataset_count']==6
for name,digest in complete['output_files_sha256'].items():assert probe.sha(folder/name)==digest,name
assert all(s['saved_base_weight_max_abs_difference']==0 and s['saved_base_prediction_max_abs_difference']==0 for s in complete['summaries'])
output=HERE/'reference_probe_verification.json'
probe.write_new(output,{'passed':True,'synthetic_direct_equation_cases':len(results),'actual_candidates':72,
  'complete_sha256':probe.sha(folder/'complete.json'),'all_original_source_hashes_unchanged':True,
  'all_six_current_checkpoint_base_weights_and_predictions_exact':True,'cases':results})
print(json.dumps({'passed':True,'synthetic_cases':len(results),'actual_candidates':72,'report':str(output)}))
