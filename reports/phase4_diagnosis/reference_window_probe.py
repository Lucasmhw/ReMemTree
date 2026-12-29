"""Prespecified 270-point train/validation window/ridge/prior extension.

Uses bounded-memory block products and retains the first 72 exact records.
No test prediction, neural training, or frozen-repository mutation occurs.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import csv,datetime,json,math,sys,time
import numpy as np
from scipy.linalg import cho_factor,cho_solve
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import reference_probe as first
LAMBDAS=(.01,.1,1.,10.,100.)
ANCHORS=(0.,.5,1.)
BLOCK=2048

def design_rows(segment,start,stop,lookback):
    p=segment.y.shape[1];count=stop-start
    x=np.zeros((count,p*lookback+1),dtype=np.float64)
    for lag in range(lookback):
        begin=max(start,lag)
        if begin<stop:x[begin-start:,lag*p:(lag+1)*p]=segment.y[begin-lag:stop-lag]/math.sqrt(lookback)
    x[:,-1]=1.
    return x

def selected_rows(segment,indices,lookback):
    p=segment.y.shape[1];x=np.zeros((len(indices),p*lookback+1),dtype=np.float64)
    for lag in range(lookback):
        keep=indices>=lag
        x[keep,lag*p:(lag+1)*p]=segment.y[indices[keep]-lag]/math.sqrt(lookback)
    x[:,-1]=1.
    return x

def fit_grid(segment,lookback,lambdas):
    p=segment.y.shape[1];d=p*lookback+1;n=segment.n_origins
    gram=np.zeros((d,d));rhs=np.zeros((d,p));current_rhs=np.zeros((d,p))
    for begin in range(0,n,BLOCK):
        end=min(begin+BLOCK,n);x=design_rows(segment,begin,end,lookback)
        gram+=x.T@x;rhs+=x.T@segment.y[begin+4:end+4];current_rhs+=x.T@segment.y[begin:end]
    masks=segment.label_mask[4:];groups={}
    for j in range(p):groups.setdefault(np.packbits(masks[:,j]).tobytes(),[]).append(j)
    endpoints={lam:np.empty((2,p,d)) for lam in lambdas};residuals=[]
    for columns in groups.values():
        bad=np.flatnonzero(~masks[:,columns[0]])
        gg=gram.copy();yy=rhs[:,columns].copy();cc=current_rhs[:,columns].copy()
        if len(bad):
            xb=selected_rows(segment,bad,lookback)
            gg-=xb.T@xb;yy-=xb.T@segment.y[np.ix_(bad+4,columns)];cc-=xb.T@segment.y[np.ix_(bad,columns)]
        gg=(gg+gg.T)*.5
        both=np.concatenate([yy,yy-cc],axis=1)
        for lam in lambdas:
            a=gg.copy();a.flat[::len(a)+1]+=lam
            factor=cho_factor(a,lower=True,overwrite_a=False,check_finite=False)
            solution=cho_solve(factor,both,check_finite=False)
            relative=float(np.max(np.abs(a@solution-both))/max(1.,float(np.max(np.abs(both)))))
            assert relative<1e-8,(lookback,lam,columns,relative)
            residuals.append({'ridge':lam,'columns':columns,'missing_rows':len(bad),'normal_equation_relative_max_residual':relative})
            endpoints[lam][0,columns]=solution[:,:len(columns)].T
            endpoints[lam][1,columns]=solution[:,len(columns):].T
    for pair in endpoints.values():pair[1,np.arange(p),np.arange(p)]+=math.sqrt(lookback)
    weights={}
    for lam,pair in endpoints.items():
        for a in ANCHORS:weights[(lam,a)]=((1-a)*pair[0]+a*pair[1]).astype(np.float32).astype(np.float64)
    return weights,residuals

def score_grid(segment,scaler,lookback,radius,weights):
    keys=list(weights);p=segment.y.shape[1];n=segment.n_origins
    matrix=np.concatenate([weights[k].T for k in keys],axis=1)
    sums=np.zeros((len(keys),2));projected=np.zeros(len(keys),dtype=np.int64);valid_count=0
    for begin in range(0,n,BLOCK):
        end=min(begin+BLOCK,n);x=design_rows(segment,begin,end,lookback)
        prediction=(x@matrix).reshape(end-begin,len(keys),p)
        norm=np.linalg.norm(prediction,axis=-1,keepdims=True)
        projected+=(norm[:,:,0]>radius).sum(0)
        prediction/=np.maximum(1,norm/radius)
        truth=(segment.raw[begin+4:end+4]-scaler.mean)/scaler.std
        mask=segment.label_mask[begin+4:end+4];error=prediction*math.sqrt(p)-truth[:,None,:]
        masked=np.where(mask[:,None,:],error,0.)
        sums[:,0]+=(masked**2).sum((0,2));sums[:,1]+=np.abs(masked).sum((0,2));valid_count+=int(mask.sum())
    return {key:{'mse':float(sums[i,0]/valid_count),'mae':float(sums[i,1]/valid_count),
                 'projection_rate':float(projected[i]/n),'valid_target_cells':valid_count,
                 'missing_target_cells':int(n*p-valid_count),'origins':n} for i,key in enumerate(keys)}

def make_plan(old_complete):
    old_design=first.read(HERE/'reference_probe_v1/design.json')
    tasks=[]
    for task in old_design['tasks']:
        cfg=task['selected_config'];length=cfg['lookback'];old=next(s for s in old_complete['summaries'] if s['dataset']==task['dataset'])
        tasks.append({**task,'lookbacks':[length//2,length,length*2],
          'control':{'lookback':length,'ridge':cfg['ridge'],'prior_strength':0. if cfg['base_mode']=='level' else 1.,
                     'validation_mse':old['current_reference_validation']['mse'],'validation_mae':old['current_reference_validation']['mae']}})
    return {'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'candidate_count':270,
      'ridge_lambdas':list(LAMBDAS),'prior_strengths':list(ANCHORS),'lookback_rule':'[current/2,current,2*current] for every task',
      'block_rows':BLOCK,'threads':1,'old_candidate_records_reused':72,'new_candidate_grid_points':198,
      'selection_rule':'Both full-validation metrics <= the exact current reference. Minimize max(MSE/control_MSE,MAE/control_MAE). For exact score ties prefer the exact original tuple, then shorter lookback, then larger ridge, then smaller prior_strength, then candidate index.',
      'numeric_policy':'New fits use blocked Gram products, observed-output mask groups, Cholesky solves, float32 stored weights and float64 bounded deployment. The 72 identical first-probe configurations reuse their exact recorded weights and metrics, including the current reference.',
      'test_predictions_performed':False,'test_metrics_read':False,'neural_training_performed':False,
      'previous_complete_sha256':first.sha(HERE/'reference_probe_v1/complete.json'),
      'previous_source_sha256':old_design['probe_script_sha256'],'script_sha256':first.sha(__file__),
      'source_code_sha256':old_design['source_code_sha256'],'tasks':tasks}

def main():
    old_complete=first.read(HERE/'reference_probe_v1/complete.json')
    for name,digest in old_complete['output_files_sha256'].items():assert first.sha(HERE/'reference_probe_v1'/name)==digest
    output=HERE/'reference_window_probe_v1';output.mkdir(exist_ok=False)
    plan=make_plan(old_complete);first.write_new(output/'design.json',plan)
    all_rows=[];summaries=[];started=time.perf_counter()
    for task in plan['tasks']:
        clock=time.perf_counter();dataset=task['dataset'];cfg=task['selected_config'];control=task['control']
        old=next(s for s in old_complete['summaries'] if s['dataset']==dataset)
        scaler=first.Scaler.from_dict(task['numerical_manifest']['scaler'])
        segments,_,manifest=first.load_dataset(dataset,first.DATA,cfg['lookback'],4,cfg['clip'],cfg.get('max_channels'),cfg['split'],scaler)
        train,val=segments['train'],segments['val'];del segments
        assert first.training_label_mask(val) is None
        for key in ('columns','boundaries','sha256','p','scaler'):assert manifest[key]==task['numerical_manifest'][key]
        rows=[];saved_weights={};solver_checks=[]
        with np.load(HERE/'reference_probe_v1'/(dataset+'_weights.npz'),allow_pickle=False) as z:old_weights=z['weights'].copy()
        for length in task['lookbacks']:
            print(json.dumps({'dataset':dataset,'lookback':length,'phase':'fit','design_width':length*manifest['p']+1}),flush=True)
            new_lambdas=(100.,) if length==cfg['lookback'] else LAMBDAS
            weights,checks=fit_grid(train,length,new_lambdas);solver_checks.extend([dict(c,lookback=length) for c in checks])
            train_scores=score_grid(train,scaler,length,cfg['r_b'],weights);val_scores=score_grid(val,scaler,length,cfg['r_b'],weights)
            for lam in LAMBDAS:
                for a in ANCHORS:
                    key=(lam,a);index=len(rows)
                    if length==cfg['lookback'] and lam in first.LAMBDAS:
                        previous=next(r for r in old['all_candidates'] if r['ridge']==lam and r['prior_strength']==a)
                        r={k:previous[k] for k in ['train_mse','train_mae','validation_mse','validation_mae','train_projection_rate','validation_projection_rate','train_missing_target_cells','validation_missing_target_cells']}
                        weight=old_weights[previous['candidate_index']]
                        provenance={'reused':True,'source':'../reference_probe_v1/'+dataset+'.json','source_sha256':first.sha(HERE/'reference_probe_v1'/(dataset+'.json')),'source_candidate_index':previous['candidate_index']}
                    else:
                        t,v=train_scores[key],val_scores[key];weight=weights[key]
                        r={'train_mse':t['mse'],'train_mae':t['mae'],'validation_mse':v['mse'],'validation_mae':v['mae'],
                           'train_projection_rate':t['projection_rate'],'validation_projection_rate':v['projection_rate'],
                           'train_missing_target_cells':t['missing_target_cells'],'validation_missing_target_cells':v['missing_target_cells']}
                        provenance={'reused':False}
                    r.update(dataset=dataset,candidate_index=index,lookback=length,ridge=lam,prior_strength=a,
                             is_original_tuple=(length==control['lookback'] and lam==control['ridge'] and a==control['prior_strength']),
                             reused=provenance['reused'],clip=cfg['clip'],r_b=cfg['r_b'])
                    r['validation_mse_relative_to_current_reference']=r['validation_mse']/control['validation_mse']
                    r['validation_mae_relative_to_current_reference']=r['validation_mae']/control['validation_mae']
                    r['validation_minimax_vs_current_reference']=max(r['validation_mse_relative_to_current_reference'],r['validation_mae_relative_to_current_reference'])
                    r['jointly_nonworse_than_current_reference']=r['validation_mse']<=control['validation_mse'] and r['validation_mae']<=control['validation_mae']
                    r['validation_mse_relative_to_saved_full']=r['validation_mse']/task['selected_registry_entry']['validation_mse']
                    r['validation_mae_relative_to_saved_full']=r['validation_mae']/task['selected_registry_entry']['validation_mae']
                    rows.append(r);saved_weights['candidate'+str(index)]=weight
                    if provenance['reused']:r['reuse_source_candidate_index']=provenance['source_candidate_index']
            print(json.dumps({'dataset':dataset,'lookback':length,'phase':'complete','completed_candidates':len(rows)}),flush=True)
        feasible=[r for r in rows if r['jointly_nonworse_than_current_reference']]
        winner=min(feasible,key=lambda r:(r['validation_minimax_vs_current_reference'],not r['is_original_tuple'],r['lookback'],-r['ridge'],r['prior_strength'],r['candidate_index']))
        weights_file=output/(dataset+'_weights.npz');np.savez_compressed(weights_file,**saved_weights)
        record={'dataset':dataset,'candidate_count':45,'reused_candidates':12,'new_candidate_grid_points':33,
          'control':control,'descriptive_winner':winner,'all_candidates':rows,'normal_equation_checks':solver_checks,
          'weights_sha256':first.sha(weights_file),'elapsed_seconds':time.perf_counter()-clock}
        first.write_new(output/(dataset+'.json'),record);summaries.append(record);all_rows.extend(rows)
        print(json.dumps({'dataset':dataset,'phase':'complete','winner':{k:winner[k] for k in ['lookback','ridge','prior_strength','validation_mse_relative_to_current_reference','validation_mae_relative_to_current_reference']},'seconds':record['elapsed_seconds']}),flush=True)
    assert len(all_rows)==270 and sum(r['reused'] for r in all_rows)==72
    fields=sorted(set().union(*(set(r) for r in all_rows)))
    with (output/'all_candidates.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(all_rows)
    for path,digest in plan['source_code_sha256'].items():assert first.sha(path)==digest
    for task in plan['tasks']:
        for path,digest in task['source_files_sha256'].items():assert first.sha(path)==digest
    first.write_new(output/'complete.json',{'status':'complete','candidate_count':270,'reused':72,'new_candidate_grid_points':198,
      'test_predictions_performed':False,'test_metrics_read':False,'neural_training_performed':False,
      'design_sha256':first.sha(output/'design.json'),'script_sha256':first.sha(__file__),'elapsed_seconds':time.perf_counter()-started,
      'summaries':summaries,'output_files_sha256':{p.name:first.sha(p) for p in sorted(output.iterdir()) if p.is_file()}})
    print(json.dumps({'status':'complete','candidates':270,'elapsed_seconds':time.perf_counter()-started}),flush=True)
if __name__=='__main__':main()
