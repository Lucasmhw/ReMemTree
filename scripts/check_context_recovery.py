"""Validation-only finite checks of the restored-coordinate replay error bound."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
from rememtree.context import ContextConfig,make_context_frame
from rememtree.train_context import checkpoint_load_context
from rememtree.data import load_dataset,Scaler
from rememtree.utils import save_json,sha256,seed_everything
import run_context_study as study

def check(root,output):
    root=Path(root).resolve();output=Path(output).resolve();plan=study.verify(root)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):raise FileExistsError('Fresh recovery-check directory required')
    seed_everything(17,True,1);lengths=[8,16,32,64,128]
    design={'split':'val','lengths':lengths,'origins':'nine equally spaced indices including endpoints',
        'bound':'sqrt(p)*max(current_scale)*norm(2*sqrt(state_dim)*node_readout_Lipschitz*rho**K); zero for a complete zero-reset prefix',
        'rho':'1-alpha_depth*(1-kappa)','comparison_tolerance':{'atol':1e-10,'rtol':1e-8},
        'source_sha256':sha256(__file__),'scope':'Finite numerical checks of a real-arithmetic sensitivity bound; no controller cost or regret claim'}
    save_json(output/'plan.json',design);rows=[];models=[]
    for ds in plan['datasets']:
        selected=study.read(root/'selection'/f'own_{ds}.json')
        for choice in selected['selected']:
            checkpoint=root/'training'/choice['key']/'checkpoint.pt'
            if sha256(checkpoint)!=choice['summary']['checkpoint_sha256']:raise ValueError('Checkpoint changed')
            model,payload=checkpoint_load_context(checkpoint);frozen=model.export_numpy();cfg=payload['training_config']
            segments,scaler,_=load_dataset(ds,cfg['data_root'],cfg['lookback'],cfg['horizon'],cfg['clip'],
                split=cfg['split'],scaler=Scaler.from_dict(payload['data_manifest']['scaler']))
            frame=make_context_frame(segments['val'],scaler,ContextConfig(**payload['context_config']))
            features=frozen.encode(frame.x);indices=sorted(set(np.linspace(0,len(features)-1,9,dtype=int).tolist()))
            state=np.zeros((frozen.tree.N,frozen.cfg.state_dim));saved={}
            for t,feature in enumerate(features):
                state=frozen.update(state,feature)
                if t in indices:saved[t]=state.copy()
            opnorm=float(np.linalg.norm(frozen.A_s,ord=2));lip=frozen.readout_lipschitz_by_node
            if opnorm>frozen.cfg.kappa+1e-7 or np.any(frozen.alpha<frozen.cfg.alpha_min-1e-7) or np.any(frozen.alpha>frozen.cfg.alpha_max+1e-7):
                raise AssertionError('Saved parameters violate the declared bounds')
            models.append({'dataset':ds,'seed':choice['seed'],'checkpoint_sha256':sha256(checkpoint),
                'spectral_norm':opnorm,'alpha_by_depth':frozen.alpha.tolist(),'rho_by_node':frozen.rho.tolist(),
                'readout_lipschitz_by_node':lip.tolist(),'context_mode':cfg['context']['mode']})
            for t in indices:
                full=frozen.readout(saved[t],features[t])
                for requested in lengths:
                    effective=min(requested,t+1);replayed=np.zeros_like(state)
                    for feature in features[t-effective+1:t+1]:replayed=frozen.update(replayed,feature)
                    coefficient_difference=full-frozen.readout(replayed,features[t])
                    actual=float(np.linalg.norm(frame.scale[t]*math.sqrt(frozen.cfg.p)*frozen.tree.reconstruct(coefficient_difference)))
                    bound=(0. if effective==t+1 else float(math.sqrt(frozen.cfg.p)*max(frame.scale[t])*
                        np.linalg.norm(2*math.sqrt(frozen.cfg.state_dim)*lip*frozen.rho**effective)))
                    if actual>bound*(1+1e-8)+1e-10:raise AssertionError('Replay prediction difference exceeds numerical bound')
                    rows.append({'dataset':ds,'seed':choice['seed'],'origin':t,'requested_updates':requested,
                        'effective_updates':effective,'full_prefix':effective==t+1,'prediction_error_l2_std':actual,
                        'bound_l2_std':bound,'max_current_scale':float(max(frame.scale[t]))})
    with (output/'checks.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result={'passed':True,'models':models,'checks':rows,'count':len(rows),'test_predictions':False,
        'plan_sha256':sha256(output/'plan.json'),'checks_csv_sha256':sha256(output/'checks.csv')}
    save_json(output/'complete.json',result)
    print(json.dumps({'passed':True,'models':len(models),'replay_checks':len(rows),'test_predictions':False}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--study',required=True);parser.add_argument('--output',required=True)
    a=parser.parse_args();check(a.study,a.output)
