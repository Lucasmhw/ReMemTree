"""Read-only validation memory-calibration diagnostic; never accesses test scores."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys,json,math,time,hashlib,csv,datetime
BASE=Path(__file__).resolve().parents[2]
REPO=BASE/'ReMemTree-dataset';OUT=BASE/'work/phase4_diagnosis'
sys.path.insert(0,str(REPO/'src'))
import numpy as np
import torch
from rememtree.train import checkpoint_load
from rememtree.data import load_dataset,Scaler

DATASETS=('etth1','exchange_rate','illness','ecb_fx8','weather_clean','etth2')
GAINS=(0.,.25,.5,.75,1.)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,value):Path(p).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
def path_of(saved):
    prefix='/root/autodl-tmp/ReMemTree-dataset/'
    assert saved.startswith(prefix)
    path=REPO/saved[len(prefix):]
    assert path.resolve().is_relative_to(REPO.resolve())
    return path
def errors(pred,true):
    e=pred-true
    return {'mse':float(np.mean(e**2)),'mae':float(np.mean(np.abs(e))),
            'bias':np.mean(e,axis=0).tolist(),'mse_by_channel':np.mean(e**2,axis=0).tolist(),
            'mae_by_channel':np.mean(np.abs(e),axis=0).tolist()}

def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'memory_results.json').exists():raise FileExistsError('Preserve completed diagnostic')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    sources=[]
    for dataset in DATASETS:
        registry=REPO/'results/dataset_refinement'/dataset/'checkpoint_registry.json'
        rows=read(registry)
        assert len(rows)==3
        for entry in rows:
            checkpoint=path_of(entry['checkpoint']);assert sha(checkpoint)==entry['checkpoint_sha256']
            sources.append({'dataset':dataset,'seed':entry['seed'],'checkpoint':str(checkpoint),
                            'checkpoint_sha256':entry['checkpoint_sha256'],'registry_sha256':sha(registry),
                            'config_sha256':sha(checkpoint.parent/'config.json')})
    plan={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'script_sha256':sha(__file__),
          'datasets':list(DATASETS),'sources':sources,'gain_grid':list(GAINS),'prediction_split':'val only',
          'selection_rule':'Within each existing checkpoint, allow only grid candidates with both validation MSE and MAE <= its full g=1 metrics. Minimize max(MSE/MSE_full, MAE/MAE_full); exact ties prefer larger gain.',
          'purpose':'Exploratory diagnosis only; no model/checkpoint modification, no new neural training, no test predictions or test metrics read.',
          'zero_gain_interpretation':'Reference-only control, never evidence that memory contributes positively.',
          'data_loading_scope':'Existing loader materializes chronological segments; this script reads and predicts only val segment. Source CSV identity can cover all rows but no test error is used.'}
    plan_path=OUT/'memory_plan.json'
    if plan_path.exists():
        old=read(plan_path);assert all(old[k]==plan[k] for k in plan if k!='created_utc')
    else:save(plan_path,plan)
    records=[];started=time.perf_counter()
    for source in sources:
        now=time.perf_counter();checkpoint=Path(source['checkpoint']);cfg=read(checkpoint.parent/'config.json')
        model,payload=checkpoint_load(checkpoint);frozen=model.export_numpy()
        segments,scaler,manifest=load_dataset(source['dataset'],BASE/'ReMemTree/data',cfg['lookback'],cfg['horizon'],
            cfg['clip'],cfg.get('max_channels'),cfg.get('split','ratio'),Scaler.from_dict(payload['data_manifest']['scaler']))
        segment=segments['val'];del segments
        assert manifest['sha256']==payload['data_manifest']['sha256']
        assert segment.label_mask is None or segment.label_mask[segment.horizon:].all()
        p=frozen.cfg.p;x=segment.inputs()[:segment.n_origins];features=frozen.encode(x)
        base=frozen.base(x);correction=np.empty_like(base);state=np.zeros((frozen.tree.N,frozen.cfg.state_dim))
        coeff=np.empty((len(x),frozen.tree.N))
        for i,f in enumerate(features):
            state=frozen.update(state,f);coeff[i]=frozen.readout(state,f)
            correction[i]=frozen.tree.reconstruct(coeff[i])
        truth=(segment.raw[segment.horizon:]-scaler.mean)/scaler.std
        b,c=base*math.sqrt(p),correction*math.sqrt(p)
        baseline=errors(b,truth);full=errors(b+c,truth)
        for key,expected in [('mse',payload['best_val_selection_mse']),('mae',payload['val_standardized_mae'])]:
            assert math.isclose(full[key],expected,rel_tol=1e-8,abs_tol=1e-10),(source['dataset'],key,full[key],expected)
        grid=[]
        for gain in GAINS:
            metric=errors(b+gain*c,truth)
            row={'gain':gain,**metric,'mse_ratio_to_full':metric['mse']/full['mse'],
                 'mae_ratio_to_full':metric['mae']/full['mae']}
            row['score']=max(row['mse_ratio_to_full'],row['mae_ratio_to_full'])
            row['feasible']=metric['mse']<=full['mse'] and metric['mae']<=full['mae']
            grid.append(row)
        winner=min((r for r in grid if r['feasible']),key=lambda r:(r['score'],-r['gain']))
        residual=truth-b;alignment=float(np.mean(residual*c));energy=float(np.mean(c**2))
        mse_optimum=float(np.clip(alignment/energy,0,1)) if energy else 1.
        identity=baseline['mse']-2*alignment+energy
        assert math.isclose(identity,full['mse'],rel_tol=1e-12,abs_tol=1e-14)
        normal_base=b/ math.sqrt(p)
        unprojected=x@frozen.base_weight[:,:-1].T+frozen.base_weight[:,-1]
        # Pointwise theory upper bound for burn-in recovery against arbitrary
        # full-history states, at the first scored training position.
        rho=frozen.rho;w=cfg['burn_in']+1
        bound=2*math.sqrt(frozen.cfg.state_dim)*rho**w*frozen.readout_lipschitz_by_node
        log=list(csv.DictReader((checkpoint.parent/'train_log.csv').open(encoding='utf-8')))
        last=log[-1];valid=[r for r in log if r.get('val_selection_score')]
        item={**source,'config':cfg,'best_step':payload['best_step'],'planned_steps':cfg['steps'],
              'last_validation_score':float(valid[-1]['val_selection_score']),
              'best_validation_score':payload['best_val_selection_score'],
              'logged_final_effective_scored_epoch':float(last['epoch']),
              'columns':manifest['columns'],'validation_vectors':len(x),'base':baseline,'full':full,
              'gain_candidates':grid,'validation_grid_winner':winner,
              'residual_alignment_a':alignment,'correction_energy_b':energy,'full_mse_identity':identity,
              'unconstrained_scalar_mse_optimum_clipped_0_1_diagnostic_only':mse_optimum,
              'correction_bias':np.mean(c,axis=0).tolist(),'correction_rms':math.sqrt(energy),
              'mean_absolute_correction':float(np.mean(np.abs(c))),
              'rho_min':float(np.min(rho)),'rho_max':float(np.max(rho)),
              'burn_in_initial_scored_recovery_coefficient_bound_model_units':bound.tolist(),
              'burn_in_initial_scored_recovery_l2_bound_standardized':float(math.sqrt(p)*np.linalg.norm(bound)),
              'reference_projection_rate':float(np.mean(np.linalg.norm(unprojected,axis=1)>frozen.cfg.r_b)),
              'readout_saturation_fraction_abs_tanh_above_099':float(np.mean(np.abs(coeff/frozen.amplitude)>.99)),
              'elapsed_seconds':time.perf_counter()-now,'source_csv_sha256':manifest['sha256']}
        records.append(item)
        # Prediction archive deliberately only contains validation origins.
        np.savez_compressed(OUT/f"memory_validation_{source['dataset']}_s{source['seed']}.npz",
            base=b,correction=c,y_true=truth,origin=np.arange(segment.global_start,segment.global_start+len(x)),
            target_index=np.arange(segment.global_start+segment.horizon,segment.global_start+len(x)+segment.horizon),
            target_date=segment.dates[segment.horizon:].astype(str))
        print(json.dumps({'dataset':source['dataset'],'seed':source['seed'],'full':{k:full[k] for k in ['mse','mae']},
                          'base':{k:baseline[k] for k in ['mse','mae']},'gain':winner['gain'],'seconds':item['elapsed_seconds']}),flush=True)
    for source in sources:assert sha(source['checkpoint'])==source['checkpoint_sha256']
    save(OUT/'memory_results.json',{'status':'complete','plan_sha256':sha(plan_path),'records':records,
                                  'test_predictions_performed':False,'training_performed':False,
                                  'checkpoint_mutations':False,'seconds':time.perf_counter()-started})
    fields=['dataset','seed','gain','mse','mae','mse_ratio_to_full','mae_ratio_to_full','score','feasible']
    with (OUT/'memory_gain_grid.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for item in records:
            for row in item['gain_candidates']:writer.writerow({**{k:item[k] for k in ['dataset','seed']},**{k:row[k] for k in fields if k not in ['dataset','seed']}})

if __name__=='__main__':main()
