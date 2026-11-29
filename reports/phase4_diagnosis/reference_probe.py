"""Fixed 72-candidate TRAIN/VALIDATION-only ridge-prior diagnostic.

This script writes only beside itself, never into a frozen experimental repo.
No neural training or test prediction is performed. All candidates are retained.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
from pathlib import Path
import csv,datetime,hashlib,json,math,sys,time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parents[1]
SOURCE=WORKSPACE/'ReMemTree-dataset'
DATA=WORKSPACE/'ReMemTree/data'
sys.path.insert(0,str(SOURCE/'src'))
from rememtree.data import load_dataset,Scaler
from rememtree.train import fit_reference,training_label_mask
torch.set_num_threads(1)
DATASETS=('etth1','exchange_rate','illness','ecb_fx8','weather_clean','etth2')
LAMBDAS=(0.01,0.1,1.0,10.0)
ANCHORS=(0.0,0.5,1.0)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write_new(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)
def local_source(path):
    prefix='/root/autodl-tmp/ReMemTree-dataset/'
    if not str(path).startswith(prefix):raise ValueError('Unexpected source path')
    output=SOURCE/str(path)[len(prefix):]
    if not output.resolve().is_relative_to(SOURCE.resolve()):raise ValueError('Unsafe source path')
    return output

def build_design():
    tasks=[]
    for dataset in DATASETS:
        study=SOURCE/'results/dataset_refinement'/dataset
        registry=read(study/'checkpoint_registry.json')
        selected=next(r for r in registry if r['seed']==20261127)
        checkpoint=local_source(selected['checkpoint']);folder=checkpoint.parent
        cfg=read(folder/'config.json');manifest=read(folder/'data_manifest.json')
        assert sha(checkpoint)==selected['checkpoint_sha256']
        assert cfg['horizon']==4 and cfg['ridge'] in LAMBDAS
        assert sha(DATA/(dataset+'.csv'))==manifest['sha256']
        tasks.append({'dataset':dataset,'selected_config':cfg,'selected_training_folder':str(folder),
          'selected_checkpoint_sha256':sha(checkpoint),'selected_registry_entry':selected,
          'numerical_manifest':{k:manifest[k] for k in ('scaler','columns','boundaries','sha256','p')},
          'source_files_sha256':{str(p):sha(p) for p in
              [study/'checkpoint_registry.json',folder/'config.json',folder/'data_manifest.json',
               folder/'training_summary.json',checkpoint,DATA/(dataset+'.csv'),DATA/(dataset+'.source.json')]}})
    return {'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'purpose':'Exploratory linear-reference diagnosis before any new neural training; validation only.',
      'datasets':list(DATASETS),'ridge_lambdas':list(LAMBDAS),'persistence_prior_coefficients':list(ANCHORS),
      'candidate_count':72,'candidate_order':'dataset order, ascending lambda, ascending anchor',
      'objective':'For each output j, sum over genuinely observed training labels (X_aug W_j - Y_j)^2 + lambda ||W_j - a W0_j||^2. The intercept is penalized; W0 has sqrt(L) I in current columns and zeros elsewhere.',
      'prediction':'Round fitted W to float32 as the checkpoint does; convert back to float64 for deployment x @ W + intercept; project to the original r_b Euclidean ball; multiply by sqrt(p) for standardized metrics.',
      'selection_rule':'Descriptive only. Mark candidates jointly nonworse than the current selected reference on full validation MSE/MAE. Among feasible candidates report min max(MSE/base_MSE,MAE/base_MAE), exact ties use candidate index. Retain current base if none improves. Do not use test outcomes.',
      'test_predictions_performed':False,'test_metrics_read':False,
      'data_access_note':'The unmodified loader reads the pinned CSV and materializes all splits, including its existing validity checks; only training and validation arrays are accessed by this probe, and the test segment is immediately discarded. No test score or forecast is computed.',
      'source_code_sha256':{str(SOURCE/p):sha(SOURCE/p) for p in ['src/rememtree/data.py','src/rememtree/model.py','src/rememtree/train.py']},
      'probe_script_sha256':sha(__file__),'threads':1,'tasks':tasks}

def fixed_candidates(x,y,mask,lookback):
    """Reuse group Gram matrices, solve two RHS endpoint problems per lambda."""
    design=np.concatenate([x,np.ones((len(x),1))],axis=1)
    p=y.shape[1];current=x[:,:p]*math.sqrt(lookback)
    observed=np.ones_like(y,dtype=bool) if mask is None else mask
    groups={}
    for j in range(p):groups.setdefault(np.packbits(observed[:,j]).tobytes(),[]).append(j)
    endpoints={lam:np.empty((2,p,design.shape[1]),dtype=np.float64) for lam in LAMBDAS}
    for columns in groups.values():
        rows=observed[:,columns[0]];xx=design if rows.all() else design[rows]
        yy=y[:,columns] if rows.all() else y[np.ix_(rows,columns)]
        cc=current[:,columns] if rows.all() else current[np.ix_(rows,columns)]
        gram=xx.T@xx;rhs=np.concatenate((xx.T@yy,xx.T@(yy-cc)),axis=1)
        n=len(columns)
        for lam in LAMBDAS:
            regularized=gram.copy();regularized.flat[::len(gram)+1]+=lam
            solution=np.linalg.solve(regularized,rhs).T
            endpoints[lam][0,columns]=solution[:n]
            endpoints[lam][1,columns]=solution[n:]
        del xx,yy,cc,gram,rhs
    for pair in endpoints.values():pair[1,np.arange(p),np.arange(p)]+=math.sqrt(lookback)
    candidates=[]
    for lam,pair in endpoints.items():
        for anchor in ANCHORS:
            weight=pair[0].copy() if anchor==0 else pair[1].copy() if anchor==1 else (pair[0]+pair[1])*.5
            candidates.append((lam,anchor,weight.astype(np.float32).astype(np.float64)))
    return candidates,endpoints,len(groups)

def predict(x,weight,radius):
    before=x@weight[:,:-1].T+weight[:,-1]
    norms=np.linalg.norm(before,axis=-1,keepdims=True)
    return before/np.maximum(1,norms/radius),float(np.mean(norms[:,0]>radius))

def score(prediction,segment,scaler,mask):
    truth=(segment.raw[segment.horizon:]-scaler.mean)/scaler.std
    error=prediction*math.sqrt(truth.shape[1])-truth
    valid=np.ones_like(error,dtype=bool) if mask is None else mask
    e=error[valid]
    counts=valid.sum(axis=1);nonempty=counts>0
    vector_sse=np.where(valid,error**2,0).sum(1)
    vector_abs=np.where(valid,np.abs(error),0).sum(1)
    return {'mse':float(np.mean(e**2)),'mae':float(np.mean(np.abs(e))),
      'per_nonempty_vector_coordinate_mse':float(np.mean(vector_sse[nonempty]/counts[nonempty])),
      'per_nonempty_vector_coordinate_mae':float(np.mean(vector_abs[nonempty]/counts[nonempty])),
      'valid_target_cells':int(valid.sum()),'missing_target_cells':int((~valid).sum()),'origins':len(error)}

def main():
    output=HERE/'reference_probe_v1';output.mkdir(exist_ok=False)
    design=build_design();write_new(output/'design.json',design)
    results=[];summaries=[]
    started=time.perf_counter()
    for task in design['tasks']:
        clock=time.perf_counter();dataset=task['dataset'];cfg=task['selected_config']
        scaler=Scaler.from_dict(task['numerical_manifest']['scaler'])
        segments,loaded_scaler,manifest=load_dataset(dataset,DATA,cfg['lookback'],4,cfg['clip'],cfg.get('max_channels'),cfg['split'],scaler)
        train,val=segments['train'],segments['val'];del segments
        for key in ('columns','boundaries','sha256','p','scaler'):
            assert manifest[key]==task['numerical_manifest'][key],(dataset,key)
        x=train.inputs()[:train.n_origins];y=train.y[4:];xv=val.inputs()[:val.n_origins]
        mask=training_label_mask(train);valmask=training_label_mask(val);assert valmask is None
        print(json.dumps({'dataset':dataset,'phase':'fit','input_shape':list(x.shape)}),flush=True)
        candidates,endpoints,groups=fixed_candidates(x,y,mask,cfg['lookback'])
        equivalence=[]
        for anchor,mode in [(0,'level'),(1,'persistence_delta')]:
            actual=fit_reference(x,y,1.,mask,base_mode=mode,lookback=cfg['lookback'])
            max_error=float(np.max(np.abs(actual-endpoints[1.][anchor])))
            assert np.allclose(actual,endpoints[1.][anchor],rtol=1e-10,atol=1e-11),(dataset,mode,max_error)
            equivalence.append({'base_mode':mode,'lambda':1.,'max_abs_weight_error':max_error,'rtol':1e-10,'atol':1e-11,'passed':True})
        payload=torch.load(Path(task['selected_training_folder'])/'checkpoint.pt',map_location='cpu',weights_only=True)
        stored=payload['state_dict']['base_weight'].detach().cpu().numpy().astype(np.float64)
        control_anchor=0 if cfg['base_mode']=='level' else 1
        control=next(w for lam,a,w in candidates if lam==cfg['ridge'] and a==control_anchor)
        weight_error=float(np.max(np.abs(stored-control)))
        assert np.allclose(stored,control,rtol=1e-5,atol=1e-6),(dataset,'saved reference differs',weight_error)
        original_pred,_=predict(xv,stored,cfg['r_b']);original=score(original_pred,val,scaler,None)
        current_pred,_=predict(xv,control,cfg['r_b']);current=score(current_pred,val,scaler,None)
        per_dataset=[];weights=[]
        for index,(lam,anchor,weight) in enumerate(candidates):
            pt,rate_t=predict(x,weight,cfg['r_b']);pv,rate_v=predict(xv,weight,cfg['r_b'])
            ts=score(pt,train,scaler,mask);vs=score(pv,val,scaler,None)
            row={'dataset':dataset,'candidate_index':index,'ridge':lam,'prior_strength':anchor,
              'lookback':cfg['lookback'],'clip':cfg['clip'],'r_b':cfg['r_b'],'train_mse':ts['mse'],'train_mae':ts['mae'],
              'validation_mse':vs['mse'],'validation_mae':vs['mae'],'validation_mse_relative_to_current_reference':vs['mse']/current['mse'],
              'validation_mae_relative_to_current_reference':vs['mae']/current['mae'],
              'validation_mse_relative_to_saved_full':vs['mse']/task['selected_registry_entry']['validation_mse'],
              'validation_mae_relative_to_saved_full':vs['mae']/task['selected_registry_entry']['validation_mae'],
              'train_projection_rate':rate_t,'validation_projection_rate':rate_v,
              'train_missing_target_cells':ts['missing_target_cells'],'validation_missing_target_cells':0}
            row['jointly_nonworse_than_current_reference']=vs['mse']<=current['mse'] and vs['mae']<=current['mae']
            row['validation_minimax_vs_current_reference']=max(row['validation_mse_relative_to_current_reference'],row['validation_mae_relative_to_current_reference'])
            per_dataset.append(row);results.append(row);weights.append(weight)
        feasible=[r for r in per_dataset if r['jointly_nonworse_than_current_reference']]
        selected=min(feasible,key=lambda r:(r['validation_minimax_vs_current_reference'],r['candidate_index']))
        saved=output/(dataset+'_weights.npz');np.savez_compressed(saved,weights=np.stack(weights))
        task_report={'dataset':dataset,'candidate_count':12,'selected_descriptive_candidate':selected,
          'current_base_mode':cfg['base_mode'],'current_reference_validation':current,'saved_checkpoint_reference_validation':original,
          'saved_base_weight_max_abs_difference':weight_error,'saved_base_prediction_max_abs_difference':float(np.max(np.abs(original_pred-current_pred))),
          'old_full_validation':{k:task['selected_registry_entry'][k] for k in ['validation_mse','validation_mae']},
          'mask_groups':groups,'fit_reference_equivalence':equivalence,'weights_archive_sha256':sha(saved),
          'elapsed_seconds':time.perf_counter()-clock,'training_targets':int(len(y)),
          'validation_targets':int(val.n_origins),'all_candidates':per_dataset,
          'fitted_reference_mask_policy':'Per-output genuinely observed label cells only; no filled target is supervision.',
          'training_metric_policy':'Primary train diagnostics average observed coordinate cells. The neural training objective instead averages per-nonempty-vector observed-coordinate sums times p/count; validation is fully observed.'}
        write_new(output/(dataset+'.json'),task_report);summaries.append(task_report)
        print(json.dumps({'dataset':dataset,'phase':'complete','selected_ridge':selected['ridge'],'selected_prior_strength':selected['prior_strength'],
          'val_relative_mse':selected['validation_mse_relative_to_current_reference'],'val_relative_mae':selected['validation_mae_relative_to_current_reference'],
          'seconds':task_report['elapsed_seconds']}),flush=True)
        del x,y,xv,candidates,endpoints,payload,stored,control,weights
    with (output/'all_candidates.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    assert len(results)==72 and len(summaries)==6
    for path,digest in design['source_code_sha256'].items():assert sha(path)==digest
    for task in design['tasks']:
        for path,digest in task['source_files_sha256'].items():assert sha(path)==digest
    write_new(output/'complete.json',{'status':'complete','test_predictions_performed':False,'test_metrics_read':False,'neural_training_performed':False,
      'design_sha256':sha(output/'design.json'),'script_sha256':sha(__file__),'candidate_count':72,'dataset_count':6,
      'elapsed_seconds':time.perf_counter()-started,'summaries':summaries,'output_files_sha256':{p.name:sha(p) for p in sorted(output.iterdir()) if p.is_file()}})
    print(json.dumps({'status':'complete','candidate_count':72,'output':str(output),'elapsed_seconds':time.perf_counter()-started}),flush=True)
if __name__=='__main__':main()
