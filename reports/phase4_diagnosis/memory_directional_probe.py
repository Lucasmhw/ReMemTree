"""Fixed-budget direction-gain convex diagnostic on validation data only."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys,json,math,time,datetime,hashlib
BASE=Path(__file__).resolve().parents[2];ROOT=BASE/'ReMemTree-dataset';OUT=BASE/'work/phase4_diagnosis'
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import torch,scipy
from scipy.optimize import minimize
from rememtree.train import checkpoint_load
from rememtree.data import load_dataset,Scaler
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')
def metrics(pred,truth):return {'mse':float(np.mean((pred-truth)**2)),'mae':float(np.mean(abs(pred-truth)))}
def finite_json(value):
    if isinstance(value,np.ndarray):return finite_json(value.tolist())
    if isinstance(value,(list,tuple)):return [finite_json(v) for v in value]
    if isinstance(value,dict):return {str(k):finite_json(v) for k,v in value.items()}
    if isinstance(value,(float,np.floating)):return float(value) if math.isfinite(value) else None
    if isinstance(value,np.integer):return int(value)
    return value

def run():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    prior=read(OUT/'memory_results.json');assert prior['status']=='complete'
    destination=OUT/'memory_directional_results.json'
    if destination.exists():raise FileExistsError('Preserve existing completed probe')
    plan={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_global_probe_sha256':sha(OUT/'memory_results.json'),
          'script_sha256':sha(__file__),'solver':'scipy.optimize.minimize(method=SLSQP)','scipy_version':scipy.__version__,
          'solver_options':{'maxiter':300,'ftol':1e-10},'initializations':['all gains 1, q=1','existing fixed-global-grid validation winner, q=its recomputed objective'],
          'objective':'min q; 0<=g_j<=1, 0<=q<=1; MSE(g)/MSE_full<=q and exact MAE(g)/MAE_full<=q',
          'derivatives':'Analytic squared-loss gradient and deterministic sign-residual MAE subgradient; no smoothing.',
          'selection':'Require solver.success, finite bounded gains/q, exact recomputed MSE<=original full MSE and MAE<=original full MAE, and q-constraint violation<=1e-8. If no eligible solver result, use original full g=1. Include original full as a fallback candidate. Among eligible candidates choose smaller exact max relative error, then smaller squared distance to all-ones gain, then lower start index.',
          'number_checkpoints':18,'maximum_solver_calls':36,'max_iterations_per_call':300,
          'only_validation':True,'test_predictions_performed':False,'new_training_performed':False,
          'optimality_claim':'Convex mathematical objective, but SLSQP termination is not a certificate of exact/global optimum.',
          'prediction_arrays_sha256':{p.name:sha(p) for p in sorted(OUT.glob('memory_validation_*.npz'))}}
    assert len(plan['prediction_arrays_sha256'])==18
    plan_path=OUT/'memory_directional_plan.json'
    if plan_path.exists():raise FileExistsError('Preserve declared plan')
    save(plan_path,plan)
    result=[];started=time.perf_counter()
    for source in prior['records']:
        start=time.perf_counter();cfg=source['config'];checkpoint=Path(source['checkpoint'])
        assert sha(checkpoint)==source['checkpoint_sha256']
        model,payload=checkpoint_load(checkpoint);frozen=model.export_numpy();p,N=frozen.cfg.p,frozen.tree.N
        segments,scaler,manifest=load_dataset(source['dataset'],BASE/'ReMemTree/data',cfg['lookback'],cfg['horizon'],cfg['clip'],
            cfg.get('max_channels'),cfg.get('split','ratio'),Scaler.from_dict(payload['data_manifest']['scaler']))
        segment=segments['val'];del segments
        x=segment.inputs()[:segment.n_origins];features=frozen.encode(x);base=frozen.base(x)*math.sqrt(p)
        state=np.zeros((N,frozen.cfg.state_dim));coeff=np.empty((len(x),N))
        for i,f in enumerate(features):state=frozen.update(state,f);coeff[i]=frozen.readout(state,f)*math.sqrt(p)
        truth=(segment.raw[segment.horizon:]-scaler.mean)/scaler.std
        correction=frozen.tree.reconstruct(coeff);full=base+correction
        values=np.load(OUT/f"memory_validation_{source['dataset']}_s{source['seed']}.npz",allow_pickle=False)
        assert np.array_equal(truth,values['y_true']) and np.array_equal(base,values['base'])
        assert np.allclose(correction,values['correction'],rtol=1e-12,atol=1e-14)
        # Preserve original full metric arithmetic for the strict nonworse test.
        original_full=values['base']+values['correction'];normal=metrics(original_full,truth)
        assert normal=={k:source['full'][k] for k in ['mse','mae']}
        C=frozen.tree.directions;assert C.shape==(N,p)
        assert np.allclose(C@C.T,np.eye(N),rtol=1e-12,atol=1e-14)
        matrix=(coeff[:,None,:]*C.T[None,:,:]).reshape(-1,N)
        assert np.allclose((matrix@np.ones(N)).reshape(truth.shape),correction,rtol=1e-12,atol=1e-14)
        residual=(base-truth).ravel();count=len(residual)
        cache={}
        def evaluate(z):
            g=z[:-1]
            if 'g' not in cache or not np.array_equal(cache['g'],g):
                error=residual+matrix@g
                m=float(np.mean(error**2));a=float(np.mean(abs(error)))
                cache.update(g=g.copy(),metrics=np.array([m/normal['mse'],a/normal['mae']]),
                    jacobian=np.stack((2*(matrix.T@error)/(count*normal['mse']),
                                       (matrix.T@np.sign(error))/(count*normal['mae']))))
            return cache['metrics'],cache['jacobian']
        def constraints(z):return z[-1]-evaluate(z)[0]
        def constraint_jac(z):return np.column_stack((-evaluate(z)[1],np.ones(2)))
        def objective_jac(z):return np.concatenate((np.zeros(N),np.ones(1)))
        global_gain=source['validation_grid_winner']['gain']
        initial=[np.ones(N+1),np.r_[np.full(N,global_gain),source['validation_grid_winner']['score']]]
        candidates=[]
        eligible=[{'start_index':-1,'gain':np.ones(N).tolist(),'q':1.,'score':1.,'metrics':normal,
                   'distance_to_full':0.,'source':'original_full_fallback','eligible':True}]
        for index,z0 in enumerate(initial):
            t=time.perf_counter()
            solved=minimize(lambda z:z[-1],z0,jac=objective_jac,method='SLSQP',bounds=[(0.,1.)]*(N+1),
                constraints=[{'type':'ineq','fun':constraints,'jac':constraint_jac}],options={'maxiter':300,'ftol':1e-10,'disp':False})
            z=np.asarray(solved.x);finite=bool(np.isfinite(z).all());box=finite and bool((z>=0).all() and (z<=1).all())
            g=z[:-1];actual=metrics(base+frozen.tree.reconstruct(coeff*g),truth) if finite else {'mse':float('inf'),'mae':float('inf')}
            score=max(actual[k]/normal[k] for k in ['mse','mae'])
            nonworse=actual['mse']<=normal['mse'] and actual['mae']<=normal['mae']
            violation=max(0.,score-z[-1]) if finite else float('inf')
            valid=bool(solved.success and finite and box and nonworse and violation<=1e-8)
            candidate={'start_index':index,'initial_gain':initial[index][:-1].tolist(),'initial_q':float(initial[index][-1]),
                'gain':g.tolist(),'q':float(z[-1]),'score':score,'metrics':actual,'distance_to_full':float(np.sum((g-1)**2)),
                'source':'SLSQP','eligible':valid,'solver_success':bool(solved.success),'solver_status':int(solved.status),
                'solver_message':str(solved.message),'iterations':int(solved.nit),'function_evaluations':int(solved.nfev),
                'gradient_evaluations':int(solved.njev),'finite':finite,'box_exact':bool(box),'both_metrics_exact_nonworse':bool(nonworse),
                'q_constraint_violation':violation,'elapsed_seconds':time.perf_counter()-t}
            candidates.append(candidate)
            if valid:eligible.append(candidate)
        winner=min(eligible,key=lambda a:(a['score'],a['distance_to_full'],a['start_index']))
        row={'dataset':source['dataset'],'seed':source['seed'],'checkpoint_sha256':source['checkpoint_sha256'],
             'validation_vectors':len(x),'nodes':N,'node_ids':list(range(N)),'node_start':frozen.tree.start.tolist(),
             'node_mid':frozen.tree.mid.tolist(),'node_stop':frozen.tree.stop.tolist(),'node_depth':frozen.tree.depth.tolist(),
             'full':normal,'global_gain':global_gain,'global':{k:source['validation_grid_winner'][k] for k in ['mse','mae','score']},
             'solver_candidates':candidates,'selected':winner,'used_full_fallback':winner['start_index']==-1,
             'maximum_design_array_bytes':matrix.nbytes,'elapsed_seconds':time.perf_counter()-start}
        result.append(row)
        print(json.dumps(finite_json({'dataset':row['dataset'],'seed':row['seed'],'full':normal,'global':row['global'],
            'directional':winner['metrics'],'fallback':row['used_full_fallback'],'success':[c['solver_success'] for c in candidates],
            'iterations':[c['iterations'] for c in candidates],'seconds':row['elapsed_seconds']})),flush=True)
        del matrix,values,x,features
    for name,digest in plan['prediction_arrays_sha256'].items():assert sha(OUT/name)==digest
    save(destination,finite_json({'status':'complete','plan_sha256':sha(plan_path),'rows':result,
        'solver_calls':36,'total_iterations':sum(c['iterations'] for r in result for c in r['solver_candidates']),
        'test_predictions_performed':False,'training_performed':False,'seconds':time.perf_counter()-started}))

if __name__=='__main__':run()
