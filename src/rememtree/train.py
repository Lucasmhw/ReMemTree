"""Offline supervised dense-memory training; save, reconstruct, and verify checkpoints."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import math
import time
import numpy as np
import torch
from .data import load_dataset, Scaler
from .model import ModelConfig, ReMemTree
from .utils import seed_everything, save_json, sha256, environment, CSVLogger


def fit_ridge(x, y, regularization, label_mask=None):
    """SUM squared loss + lambda||weight||_F^2, with a penalized intercept.

    A missing target is excluded only from its output's regression. Columns
    with identical observation patterns share one Gram solve. The fully
    observed branch retains the original operation order bit for bit.
    """
    design=np.concatenate([x,np.ones((len(x),1))],axis=1)
    if label_mask is not None:
        label_mask=np.asarray(label_mask)
        if label_mask.shape!=y.shape or label_mask.dtype!=np.bool_:
            raise ValueError('Ridge label_mask must be boolean and match targets')
        if not label_mask.all():
            if not label_mask.any(axis=0).all():
                raise ValueError('Cannot fit ridge output with no observed training labels')
            groups={}
            for column in range(y.shape[1]):
                groups.setdefault(np.packbits(label_mask[:,column]).tobytes(),[]).append(column)
            weights=np.empty((y.shape[1],design.shape[1]),dtype=np.float64)
            for columns in groups.values():
                rows=label_mask[:,columns[0]]
                observed_design=design[rows]
                gram=observed_design.T@observed_design
                gram.flat[::len(gram)+1]+=regularization
                weights[columns]=np.linalg.solve(gram,observed_design.T@y[np.ix_(rows,columns)]).T
            return weights
    gram=design.T@design
    gram.flat[::len(gram)+1]+=regularization
    return np.linalg.solve(gram,design.T@y).T


def remem_supervised_loss(prediction, target, label_mask=None):
    """Return (sum-per-vector objective, per-vector coordinate-average MSE).

    For p outputs and n observed targets in a vector, its contribution is
    (p/n) * observed SSE. Average only vectors with n > 0. An all-missing
    batch contributes differentiable zero; the caller's L2 remains separate.
    All-observed calls execute exactly the historical two reductions.
    """
    if prediction.shape!=target.shape:
        raise ValueError('Prediction and target shapes differ')
    if label_mask is not None:
        if label_mask.shape!=target.shape or label_mask.dtype!=torch.bool:
            raise ValueError('Training label_mask must be boolean and match targets')
        if not bool(label_mask.all()):
            counts=label_mask.sum(-1)
            nonempty=counts>0
            if not bool(nonempty.any()):
                zero=prediction.reshape(-1)[:0].sum()
                return zero,zero
            # Mask BEFORE squaring: even a NaN/Inf missing placeholder must
            # contribute neither a numerical value nor a gradient.
            error=torch.where(label_mask,prediction-target,torch.zeros_like(prediction))
            supervised=(error.square().sum(-1)[nonempty]*(prediction.shape[-1]/counts[nonempty])).mean()
            return supervised,supervised/prediction.shape[-1]
    mse=(prediction-target).square().mean()
    supervised=(prediction-target).square().sum(-1).mean()
    return supervised,mse


def training_label_mask(segment):
    """Align actual-observation flags to forecast labels at origin + horizon."""
    observed=getattr(segment,'label_mask',None)
    if observed is None:
        return None
    observed=np.asarray(observed)
    if observed.dtype!=np.bool_ or observed.shape!=segment.y.shape:
        raise ValueError('Segment label_mask must be boolean and match y')
    targets=observed[segment.horizon:]
    return None if targets.all() else targets


def require_observed_heldout(segment):
    """Filled input values must never silently stand in for held-out truth."""
    if training_label_mask(segment) is not None:
        raise ValueError(f'{segment.name} contains missing held-out labels; masked evaluation is unsupported')


def dense_predict(model, segment):
    frozen=model.export_numpy() if isinstance(model,ReMemTree) else model
    x=segment.inputs()[:segment.n_origins]
    features=frozen.encode(x)
    base=frozen.base(x)
    state=np.zeros((frozen.tree.N,frozen.cfg.state_dim))
    pred=np.empty_like(base)
    for k,f in enumerate(features):
        state=frozen.update(state,f)
        pred[k]=base[k]+frozen.tree.reconstruct(frozen.readout(state,f))
    return pred


def checkpoint_load(path, device='cpu'):
    # Only self-produced weights/primitive metadata, with the restricted loader.
    payload=torch.load(path,map_location='cpu',weights_only=True)
    model=ReMemTree(ModelConfig(**payload['model_config']))
    model.load_state_dict(payload['state_dict'],strict=True)
    model.to(device).eval()
    return model,payload


def train(config, output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if (output/'checkpoint.pt').exists():
        raise FileExistsError(f'Refusing to overwrite trained checkpoint: {output}')
    save_json(output/'config.json',config)
    rngs=seed_everything(config['seed'],config.get('debug',True),config.get('threads',1))
    segments,scaler,data_info=load_dataset(config['dataset'],config.get('data_root','data'),
        config.get('lookback',32),config['horizon'],config.get('clip',3.0),config.get('max_channels'),
        config.get('split','ratio'))
    train_seg,val_seg=segments['train'],segments['val']
    require_observed_heldout(val_seg)
    require_observed_heldout(segments['test'])
    model_cfg=ModelConfig(p=data_info['p'],lookback=config.get('lookback',32),
        feature_dim=config.get('feature_dim',8),state_dim=config.get('state_dim',32),
        kappa=config.get('kappa',0.5),alpha_min=config.get('alpha_min',.05),
        alpha_max=config.get('alpha_max',.5),v_max=config.get('v_max',1.0),
        r_y=config.get('clip',3.0),r_b=config.get('r_b',3.0),r_c=config.get('r_c',6.0),
        basis=config.get('basis','contrast'),encoder_init=config.get('encoder_init','legacy'),
        readout_mode=config.get('readout_mode','shared'))
    device=config.get('device','cuda' if torch.cuda.is_available() else 'cpu')
    model=ReMemTree(model_cfg).to(device)
    zero_readout_init=config.get('zero_readout_init',False)
    if not isinstance(zero_readout_init,bool):
        raise ValueError('zero_readout_init must be a boolean')
    if zero_readout_init:
        model.zero_readout()
    x=train_seg.inputs()[:train_seg.n_origins]
    y=train_seg.y[train_seg.horizon:]
    label_mask=training_label_mask(train_seg)
    model.set_base(fit_ridge(x,y,config.get('ridge',1e-3),label_mask))
    tx=torch.as_tensor(x,dtype=torch.float32,device=device)
    ty=torch.as_tensor(y,dtype=torch.float32,device=device)
    target_mask=None if label_mask is None else torch.as_tensor(label_mask,dtype=torch.bool,device=device)
    missing_info={} if label_mask is None else {'missing_label_training':{
        'mask_alignment':'actual observation at origin + horizon; input imputation is not a label',
        'missing_target_coordinates':int((~label_mask).sum()),
        'all_missing_target_vectors':int((~label_mask.any(-1)).sum()),
        'ridge_normalization':'per output: sum of observed squared errors + ridge * penalized weights including intercept',
        'loss_normalization':'mean over nonempty vectors of p / observed_count * observed squared-error sum; train_mse = supervised / p',
        'all_missing_batch':'differentiable zero supervised loss; explicit L2 and optimizer state can still update parameters'}}
    sampled_empty_vectors=0
    sampled_empty_batches=0
    sampled_missing_coordinates=0
    burn=int(config.get('burn_in',64))
    score=int(config.get('score_length',32))
    length=burn+score
    if length>len(x): raise ValueError('Training segment is shorter than burn-in + scored window')
    optimizer=torch.optim.Adam(model.parameters(),lr=config.get('lr',1e-3),betas=(.9,.999),eps=1e-8)
    selection_metric=config.get('selection_metric','model_scale')
    if selection_metric not in {'model_scale','standardized_unclipped_mse'}:
        raise ValueError('selection_metric must be model_scale or standardized_unclipped_mse')
    log_fields=['step','epoch','train_loss','train_mse','val_mse','lr','grad_norm','seconds']
    if selection_metric!='model_scale':
        log_fields.append('val_selection_mse')
    logger=CSVLogger(output/'train_log.csv',log_fields)
    save_json(output/'data_manifest.json',data_info)
    save_json(output/'environment.json',environment())
    best=float('inf')
    best_model_mse=float('inf')
    best_step=0
    start=time.perf_counter()
    iterations=config.get('steps',400)
    check_every=config.get('validate_every',50)
    for step in range(1,iterations+1):
        model.train()
        starts=rngs[1].integers(0,len(x)-length+1,size=config.get('batch_size',16))
        indices=torch.as_tensor(starts[:,None]+np.arange(length)[None,:],device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autograd.set_detect_anomaly(bool(config.get('debug',True))):
            prediction=model.forward_window(tx[indices],burn)
            target=ty[indices[:,burn:]]
            scored_mask=None if target_mask is None else target_mask[indices[:,burn:]]
            supervised,mse=remem_supervised_loss(prediction,target,scored_mask)
            if scored_mask is not None:
                nonempty=scored_mask.any(-1)
                sampled_missing_coordinates+=int((~scored_mask).sum().item())
                sampled_empty_vectors+=int((~nonempty).sum().item())
                sampled_empty_batches+=int(not bool(nonempty.any()))
            loss=supervised+config.get('l2',1e-5)*model.free_parameter_penalty()
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            grads=[p.grad for p in model.parameters() if p.grad is not None]
            if not all(torch.isfinite(g).all() for g in grads): raise FloatingPointError('Nonfinite gradient')
            grad_norm=float(torch.sqrt(sum(g.square().sum() for g in grads)).detach().cpu())
            # The strict reference does not add undocumented gradient clipping.
            optimizer.step()
        row={'step':step,'epoch':step*config.get('batch_size',16)*score/len(x),
             'train_loss':float(loss.detach().cpu()),'train_mse':float(mse.detach().cpu()),
             'lr':optimizer.param_groups[0]['lr'],'grad_norm':grad_norm,'seconds':time.perf_counter()-start}
        if step==1 or step%check_every==0 or step==iterations:
            model.eval()
            with torch.no_grad():
                val_pred=dense_predict(model,val_seg)
            val_mse=float(np.mean((val_pred-val_seg.y[val_seg.horizon:])**2))
            row['val_mse']=val_mse
            val_selection_mse=val_mse
            if selection_metric=='standardized_unclipped_mse':
                unbounded_truth=(val_seg.raw[val_seg.horizon:]-scaler.mean)/scaler.std
                val_selection_mse=float(np.mean((val_pred*math.sqrt(model_cfg.p)-unbounded_truth)**2))
                row['val_selection_mse']=val_selection_mse
            progress={'step':step,'train_loss':row['train_loss'],'val_mse':val_mse,
                      'seconds':row['seconds']}
            if selection_metric!='model_scale':
                progress['val_selection_mse']=val_selection_mse
            print(json.dumps(progress),flush=True)
            if val_selection_mse<best:
                best,best_model_mse,best_step=val_selection_mse,val_mse,step
                payload={'format_version':1,'model_config':asdict(model_cfg),
                         'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                         'training_config':config,'data_manifest':data_info,'best_step':step,'val_mse':val_mse,
                         'val_selection_mse':val_selection_mse,
                         'best_val_selection_mse':best,'selection_metric':selection_metric,
                         'zero_readout_init':zero_readout_init,
                         'encoder_init':model_cfg.encoder_init,'readout_mode':model_cfg.readout_mode,
                         'optimizer_state_dict':optimizer.state_dict(),
                         'rng_torch':torch.random.get_rng_state(), 'rng_window_json':json.dumps(rngs[1].bit_generator.state),
                         'environment':environment(),**missing_info}
                torch.save(payload,output/'checkpoint.pt.tmp')
                (output/'checkpoint.pt.tmp').replace(output/'checkpoint.pt')
        logger.write(row)
    logger.close()
    # Reload twice into new model instances, never test the last in-memory training weights.
    first,payload=checkpoint_load(output/'checkpoint.pt')
    second,_=checkpoint_load(output/'checkpoint.pt')
    a=dense_predict(first,val_seg)
    b=dense_predict(second,val_seg)
    delta=float(np.max(np.abs(a-b),initial=0))
    if not np.array_equal(a,b): raise AssertionError('Same-host checkpoint reload is not identical')
    save_json(output/'reload_check.json',{'passed':True,'max_abs_diff':delta,'rtol':0,'atol':0,
        'checkpoint_sha256':sha256(output/'checkpoint.pt'),'verified_on':'validation; test reload is separate',
        'best_step':best_step})
    save_json(output/'training_summary.json',{'best_val_mse_model_scale':best_model_mse,'best_step':best_step,
        'best_val_selection_mse':best,'selection_metric':selection_metric,'zero_readout_init':zero_readout_init,
        'predictor_name':model_cfg.model_name,'basis':model_cfg.basis,
        'encoder_init':model_cfg.encoder_init,'readout_mode':model_cfg.readout_mode,
        'total_steps':iterations,'training_seconds':time.perf_counter()-start,'checkpoint_sha256':sha256(output/'checkpoint.pt'),
        'parameters':sum(p.numel() for p in model.parameters()),'seed_stream_states':
        [json.dumps(r.bit_generator.state) for r in rngs],**missing_info,
        **({'sampled_all_missing_target_vectors':sampled_empty_vectors,
            'sampled_all_missing_batches':sampled_empty_batches,
            'sampled_missing_target_coordinates':sampled_missing_coordinates} if label_mask is not None else {})})
    return output/'checkpoint.pt'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    import yaml
    config=yaml.safe_load(Path(a.config).read_text(encoding='utf-8'))
    train(config,a.output)
if __name__=='__main__':main()
