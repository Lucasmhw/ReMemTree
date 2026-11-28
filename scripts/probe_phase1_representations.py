"""Recompute phase-1 TRAIN/VAL representation evidence from verified artifacts.

Hashes cover full CSV bytes for source identity. Only train/val rows are parsed;
no test prediction, metric, selection or fitting is performed.
"""
from pathlib import Path, PureWindowsPath
import argparse
import hashlib
import json
import sys

REPOSITORY=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPOSITORY/'src'))
import rememtree
import numpy as np
import pandas as pd
import torch
from rememtree.data import Scaler,Segment
from rememtree.model import ModelConfig,ReMemTree
from rememtree.train import checkpoint_load,remem_supervised_loss

DATASETS=('etth1','exchange_rate','illness','ecb_fx8','weather_clean')
REGISTRIES=('results/full_basis_cpu/checkpoint_registry.json',
            'results/weather_clean/full_basis/checkpoint_registry.json')
SEED,HORIZON=20261127,4


def hash_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def within(root,relative):
    """Reject traversal/absolute paths and symlink escapes in artifact metadata."""
    root=Path(root).resolve()
    if not isinstance(relative,str) or not relative:
        raise ValueError('Artifact path must be a nonempty relative string')
    path=Path(relative);windows=PureWindowsPath(relative)
    if path.anchor or windows.anchor or windows.drive or '..' in windows.parts or '..' in path.parts:
        raise ValueError(f'Artifact path must stay within phase-1 root: {relative}')
    resolved=(root/path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f'Artifact path escapes phase-1 root: {relative}')
    return resolved


def discover_checkpoints(root):
    selected={}
    for relative in REGISTRIES:
        path=within(root,relative)
        registry=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(registry,list):raise ValueError('Expected list registry')
        expected={'weather_clean'} if 'weather_clean' in relative else set(DATASETS)-{'weather_clean'}
        for entry in registry:
            dataset=entry.get('dataset')
            if dataset not in expected or entry.get('seed')!=SEED or entry.get('horizon')!=HORIZON or entry.get('model')!='ReMemTree':
                continue
            if dataset in selected:raise ValueError(f'Duplicate selected checkpoint: {dataset}')
            within(root,entry['checkpoint'])
            selected[dataset]={**entry,'_registry':relative,'_registry_sha256':hash_file(path)}
    if set(selected)!=set(DATASETS):
        raise ValueError(f'Require exactly the five clean primary datasets: found {sorted(selected)}')
    return [selected[dataset] for dataset in DATASETS]


def load_verified_checkpoint(root,entry):
    path=within(root,entry['checkpoint'])
    if hash_file(path)!=entry['checkpoint_sha256']:
        raise ValueError(f'Checkpoint SHA mismatch: {entry["dataset"]}')
    model,payload=checkpoint_load(path)
    config=payload['training_config'];info=payload['data_manifest']
    for field in ('dataset','seed','horizon'):
        if config.get(field)!=entry[field]:
            raise ValueError(f'Checkpoint/registry identity mismatch: {field}')
    if (info.get('dataset')!=entry['dataset'] or info.get('horizon')!=HORIZON
            or model.cfg.lookback!=config['lookback'] or info.get('lookback')!=config['lookback']
            or model.cfg.p!=info.get('p') or model.cfg.r_y!=info['scaler']['clip']):
        raise ValueError('Checkpoint model/data protocol mismatch')
    if (model.cfg.basis!='complete' or model.cfg.readout_mode!='shared' or model.cfg.encoder_init!='legacy'
            or config.get('basis')!='complete' or config.get('readout_mode','shared')!='shared'
            or config.get('encoder_init','legacy')!='legacy'):
        raise ValueError('Diagnostic requires phase-1 complete/shared/legacy checkpoints')
    if config.get('selection_metric')!='standardized_unclipped_mse':
        raise ValueError('Diagnostic requires the original unclipped validation selection metric')
    return path,model,payload


def load_verified_prefix(root,payload,model_config):
    """Hash identity first; parse only the training/validation prefix."""
    config=payload['training_config'];info=payload['data_manifest'];name=config['dataset']
    data_root=within(root,config.get('data_root','data'))
    csv_path=within(root,(data_root/ f'{name}.csv').relative_to(Path(root).resolve()).as_posix())
    source_path=csv_path.with_suffix('.source.json')
    if not source_path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('Source metadata escapes phase-1 root')
    source=json.loads(source_path.read_text(encoding='utf-8'))
    checksum=hash_file(csv_path)
    if checksum!=info['sha256'] or checksum!=source.get('sha256'):
        raise ValueError('Dataset SHA mismatch')
    for field in ('dataset','sha256','columns','rows'):
        if info.get('source',{}).get(field)!=source.get(field):
            raise ValueError(f'Dataset source identity mismatch: {field}')
    if source.get('dataset')!=name or source.get('columns',[None])[1:]!=info['columns']:
        raise ValueError('Dataset/column identity mismatch')
    cuts=info['boundaries']
    n=source['rows']
    if (config.get('split','ratio')!='ratio' or info.get('split')!='ratio'
            or cuts!=[0,int(n*.7),int(n*.8),n] or config.get('max_channels') is not None):
        raise ValueError('This diagnostic requires the original all-column ratio protocol')
    train_end,val_end=cuts[1:3]
    frame=pd.read_csv(csv_path,nrows=val_end)
    if len(frame)!=val_end or list(frame.columns)!=source['columns']:
        raise ValueError('Parsed prefix length or column order differs from source identity')
    raw=frame[info['columns']].replace([np.inf,-np.inf],np.nan)
    observed=raw.notna().to_numpy()
    if name!='weather_clean' and not observed.all():
        raise ValueError('Unexpected missing rows require an explicit prefix mapping audit')
    if not observed[train_end:].all():
        raise ValueError('Validation diagnostic requires genuine observed labels')
    values=raw.ffill().fillna(0).to_numpy(dtype=float)
    scaler=Scaler.from_dict(info['scaler']);scaled=scaler.transform(values)
    segments={label:Segment(label,scaled[a:b],values[a:b],frame.iloc[a:b,0].to_numpy(),a,
                           model_config.lookback,config['horizon'],observed[a:b])
              for label,a,b in [('train',0,train_end),('val',train_end,val_end)]}
    evidence={'dataset_sha256':checksum,'source_metadata_sha256':hash_file(source_path),
              'csv_relative_path':csv_path.relative_to(Path(root).resolve()).as_posix(),
              'parsed_nrows':val_end,'train_end':train_end,'column_order':info['columns'],
              'read_policy':'Hash complete CSV bytes for identity; parse only train/validation prefix via nrows.'}
    return segments,scaler,evidence


def correlation(a,b):
    aa=a-a.mean(0);bb=b-b.mean(0)
    return np.sum(aa*bb,axis=0)/np.maximum(np.linalg.norm(aa,axis=0)*np.linalg.norm(bb,axis=0),1e-30)


def probe_segment(model,segment,scaler):
    frozen=model.export_numpy();T=segment.n_origins
    x=segment.inputs()[:T];pre=x@frozen.W_f.T+frozen.b_f
    f=np.tanh(pre);base=frozen.base(x)
    state=np.zeros((frozen.tree.N,model.cfg.state_dim))
    coefficient=np.empty((T,frozen.tree.N));memory=np.empty_like(coefficient)
    for t in range(T):
        state=frozen.update(state,f[t]);memory[t]=state@frozen.v
        coefficient[t]=frozen.readout(state,f[t])
    direct=f@frozen.a_f
    static=frozen.tree.node_codes@frozen.a_xi+frozen.beta_h
    projected=frozen.tree.project(segment.y[segment.horizon:]-base)
    valid=segment.label_mask[segment.horizon:].all(-1)
    valid_coeff=coefficient[valid];centered=valid_coeff-valid_coeff.mean(0)
    singular=np.linalg.svd(centered,compute_uv=False)
    corr=np.corrcoef(valid_coeff.T);np.fill_diagonal(corr,np.nan)
    result={
        'n_origins':T,'complete_label_vectors':int(valid.sum()),'excluded_incomplete_vectors':int((~valid).sum()),
        'preactivation_temporal_std_mean':float(pre.std(0).mean()),
        'preactivation_abs_above_2_fraction':float((np.abs(pre)>2).mean()),
        'coefficient_temporal_std_mean':float(valid_coeff.std(0).mean()),
        'coefficient_crossnode_absolute_correlation_mean':float(np.nanmean(np.abs(corr))),
        'coefficient_first_centered_singular_energy_fraction':float(singular[0]**2/np.sum(singular**2)),
        'coefficient_target_correlation_median':float(np.median(correlation(valid_coeff,projected[valid]))),
        'memory_argument_temporal_std_mean':float(memory.std(0).mean()),
        'direct_argument_temporal_std':float(direct.std()),
    }
    if segment.name=='val':
        assert valid.all()
        truth=(segment.raw[segment.horizon:]-scaler.mean)/scaler.std
        variants={
            'full':coefficient,'base':np.zeros_like(coefficient),
            'no_memory_readout':frozen.amplitude*np.tanh(direct[:,None]+static),
            'no_direct_readout':frozen.amplitude*np.tanh(memory+static),
            'static_only':np.broadcast_to(frozen.amplitude*np.tanh(static),coefficient.shape),
        }
        result['frozen_readout_ablation_standardized_unclipped_mse']={
            name:float(np.mean(((base+frozen.tree.reconstruct(c))*np.sqrt(model.cfg.p)-truth)**2))
            for name,c in variants.items()}
        selected=np.unique(np.linspace(0,T-1,min(T,512),dtype=int))
        replay={}
        for width in [1,4,16,32]:
            s=np.zeros((len(selected),frozen.tree.N,model.cfg.state_dim))
            for offset in range(width-1,-1,-1):
                row=selected-offset;ok=row>=0
                s[ok]=frozen.update(s[ok],f[row[ok]])
            approx=frozen.readout(s,f[selected])
            replay[str(width)]=float(np.sqrt(np.mean((approx-coefficient[selected])**2)))
        result['zero_suffix_coefficient_rmse_on_sampled_origins']=replay
        result['replay_sampled_origins']=len(selected)
    return result


def run(phase1_root,output):
    torch.set_num_threads(1)
    root=Path(phase1_root).resolve()
    output=Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError('Output must not mutate the read-only phase-1 source tree')
    if Path(rememtree.__file__).resolve().parent != (REPOSITORY/'src'/'rememtree').resolve():
        raise RuntimeError('The diagnostic must import this next repository')
    records=[]
    entries=discover_checkpoints(root)
    for entry in entries:
        path,model,payload=load_verified_checkpoint(root,entry)
        config=payload['training_config'];name=config['dataset']
        segments,scaler,source_evidence=load_verified_prefix(root,payload,model.cfg)
        frozen=model.export_numpy()
        torch.manual_seed(config['seed'])
        initial=ReMemTree(ModelConfig(**payload['model_config'])).export_numpy()
        sample=segments['train'].inputs()[:512]
        pre=sample@initial.W_f.T+initial.b_f;feature=np.tanh(pre)
        drive=feature@initial.W_e.T;static=initial.tree.node_codes@initial.V_e.T
        init={
            'sample':'first 512 training origins before optimization',
            'preactivation_temporal_std_mean':float(pre.std(0).mean()),
            'tanh_relative_distance_from_linear':float(np.linalg.norm(feature-pre)/max(np.linalg.norm(pre),1e-30)),
            'dynamic_drive_temporal_std_mean':float(drive.std(0).mean()),
            'static_position_drive_rms':float(np.sqrt(np.mean(static**2))),
        }
        record={
            'dataset':name,'checkpoint_relative_path':path.relative_to(root).as_posix(),
            'source_evidence':source_evidence,'registry_relative_path':entry['_registry'],
            'registry_sha256':entry['_registry_sha256'],
            'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'model_config':payload['model_config'],'best_step':payload['best_step'],
            'training_config':{k:config[k] for k in ['seed','steps','burn_in','score_length','batch_size','l2']},
            'initial_probe':init,'weights':{
                'v_norm':float(np.linalg.norm(frozen.v)),'a_f_norm':float(np.linalg.norm(frozen.a_f)),
                'A_s_operator_norm':float(np.linalg.norm(frozen.A_s,ord=2)),
                'alpha_layer':frozen.alpha.tolist(),'rho_by_node':frozen.rho.tolist()},
        }
        for split,segment in segments.items():
            record[split]=probe_segment(model,segment,scaler)
        score=record['val']['frozen_readout_ablation_standardized_unclipped_mse']['full']
        record['recomputed_validation_selection_mse']=score
        record['saved_validation_selection_mse']=payload['val_selection_mse']
        record['validation_selection_abs_difference']=abs(score-payload['val_selection_mse'])
        assert abs(score-payload['val_selection_mse'])<1e-12
        # One deterministic gradient probe; not the global training objective.
        train=segments['train'];xx=train.inputs()[:train.n_origins]
        length=config['burn_in']+config['score_length']
        starts=np.unique(np.linspace(0,len(xx)-length,16,dtype=int))
        indices=starts[:,None]+np.arange(length)
        target_indices=indices[:,config['burn_in']:]+train.horizon
        x_tensor=torch.tensor(xx[indices],dtype=torch.float32)
        y_tensor=torch.tensor(train.y[target_indices],dtype=torch.float32)
        mask=torch.tensor(train.label_mask[target_indices])
        model.zero_grad(set_to_none=True)
        pred=model.forward_window(x_tensor,burn_in=config['burn_in'])
        remem_supervised_loss(pred,y_tensor,mask)[0].backward()
        record['gradient_probe']={
            'sampling':'16 evenly spaced training windows; actual missing-label mask',
            'supervised_gradient_l2':{n:float(p.grad.norm()) for n,p in model.named_parameters()},
            'explicit_l2_gradient_l2':{n:float((2*config['l2']*p.detach()).norm()) for n,p in model.named_parameters()},
        }
        records.append(record)
        print(name,'validation score reproduced',score,flush=True)
    result={
        'scope':'Five phase-1 selected FullBasis checkpoints; seed 20261127, horizon 4. Train/val rows only; no test prediction or score.',
        'phase1_root':str(root),'diagnostic_script_sha256':hash_file(Path(__file__)),
        'identity_policy':'Full CSV bytes are hashed, including test-period bytes, solely to verify identity. Only nrows=validation_end rows are parsed.',
        'implementation_repository':str(REPOSITORY),'imported_model_source':str(Path(rememtree.__file__).resolve().parent/'model.py'),
        'readout_ablations':'Frozen trained weights/states with a term zeroed; not retrained models or independent benchmark candidates.',
        'missing_label_diagnostic':'Correlation/SVD use fully observed target vectors only; actual training uses per-coordinate mask.',
        'bounds':'Finite probes are diagnostic observations, not theorem verification or evidence of future improvement.',
        'records':records,
    }
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(output)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase1-root',type=Path,default=Path('../ReMemTree'))
    parser.add_argument('--output',type=Path,default=Path('reports/phase1_representation_diagnosis.json'))
    args=parser.parse_args()
    run(args.phase1_root,args.output)


if __name__=='__main__':main()
