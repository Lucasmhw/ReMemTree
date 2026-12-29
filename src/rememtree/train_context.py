"""Separate full-retention context model: physical-space supervised training.

This is not a sparse-controller experiment and does not inherit its additive
orthogonal loss theorem after channelwise rescaling. No online weight updates.
"""
from dataclasses import asdict
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch
from .context import ContextConfig,make_context_frame,fit_context_reference,scores
from .data import load_dataset
from .model import ModelConfig,ReMemTree
from .train import validation_minimax_score,require_observed_heldout
from .utils import seed_everything,save_json,sha256,environment,CSVLogger


def physical_loss(prediction,target,mask,kind,normalizers):
    """Mean over observed coordinates; mask before nonlinear arithmetic."""
    if prediction.shape!=target.shape or mask.shape!=target.shape or mask.dtype!=torch.bool:
        raise ValueError('Loss shapes/mask differ')
    if kind not in {'mse','balanced'}: raise ValueError('Unknown loss')
    if any(not math.isfinite(v) or v<=0 for v in normalizers.values()):
        raise ValueError('Positive finite loss normalizers required')
    if not bool(mask.any()):
        zero=prediction.reshape(-1)[:0].sum();return zero,zero
    error=(prediction-target)[mask]
    mse=error.square().mean()
    if kind=='mse':return mse/normalizers['mse'],mse
    smooth=(torch.sqrt(error.square()+.01**2)-.01).mean()
    return .5*mse/normalizers['mse']+.5*smooth/normalizers['mae'],mse


def predict_context(model,frame,variant='full'):
    if variant not in {'full','reference','stateless'}: raise ValueError('Unknown ablation')
    frozen=model.export_numpy() if isinstance(model,ReMemTree) else model
    base=frozen.base(frame.x)
    if variant=='reference':return frame.restore(base)
    features=frozen.encode(frame.x)
    state=np.zeros((frozen.tree.N,frozen.cfg.state_dim))
    result=np.empty_like(base)
    for t,feature in enumerate(features):
        if variant=='stateless':state.fill(0.)
        state=frozen.update(state,feature)
        result[t]=base[t]+frozen.tree.reconstruct(frozen.readout(state,feature))
    return frame.restore(result)


def checkpoint_load_context(path,device='cpu'):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('format_version')!=2 or payload.get('model_type')!='rememtree_context_full_retention':
        raise ValueError('Not a context forecasting checkpoint')
    context=ContextConfig(**payload['context_config'])
    if payload['training_config']['context']!=asdict(context):raise ValueError('Context metadata differs')
    model=ReMemTree(ModelConfig(**payload['model_config']))
    if model.cfg.r_b!=context.base_radius:raise ValueError('Reference radius differs')
    model.load_state_dict(payload['state_dict'],strict=True)
    model.to(device).eval()
    return model,payload


def train_context(config,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):raise FileExistsError('Training requires an empty output directory')
    save_json(output/'config.json',config)
    context=ContextConfig(**config['context'])
    if config.get('clip')!=context.input_clip:raise ValueError('Input bounds differ')
    normalizers=config['selection_normalizers'];validation_minimax_score(0.,0.,normalizers)
    rngs=seed_everything(config['seed'],config.get('debug',True),config.get('threads',1))
    segments,scaler,data_info=load_dataset(config['dataset'],config['data_root'],config['lookback'],
        config['horizon'],context.input_clip,split=config.get('split','ratio'))
    require_observed_heldout(segments['val'])
    train=make_context_frame(segments['train'],scaler,context)
    validation=make_context_frame(segments['val'],scaler,context)
    p=data_info['p']
    model_cfg=ModelConfig(p=p,lookback=config['lookback'],feature_dim=config.get('feature_dim',16),
        state_dim=config.get('state_dim',32),kappa=.5,alpha_min=.05,alpha_max=.5,
        r_y=context.feature_clip,r_b=context.base_radius,r_c=config.get('r_c',2.),
        basis='complete',encoder_init='unit_norm',readout_mode='directional',base_mode='persistence_delta')
    device=config.get('device','cpu');model=ReMemTree(model_cfg).to(device);model.zero_readout()
    reference_start=time.perf_counter()
    spec=config['reference']
    model.set_base(fit_context_reference(train,spec['ridge'],spec['coupling'],spec['loss']))
    reference_seconds=time.perf_counter()-reference_start
    persistence=(segments['train'].raw[:-config['horizon']]-scaler.mean)/scaler.std
    loss_normalizers=scores(persistence,train.truth,train.label_mask)
    loss_normalizers={k:max(v,1e-12) for k,v in loss_normalizers.items()}
    save_json(output/'data_manifest.json',data_info);save_json(output/'environment.json',environment())
    save_json(output/'loss_definition.json',{'kind':config['training_loss'],'normalizers':loss_normalizers,
        'normalizer_source':'training persistence residuals, observed targets only',
        'formula':'MSE / train_persistence_MSE' if config['training_loss']=='mse' else
                  '0.5*MSE/train_persistence_MSE + 0.5*mean(sqrt(error^2+0.01^2)-0.01)/train_persistence_MAE',
        'scale':'unclipped train-standardized physical output',
        'l2':config.get('l2',1e-6),'reference_fit_seconds':reference_seconds})
    arrays=[train.x,train.offset,train.scale,train.truth]
    tx,offset,scale,truth=[torch.as_tensor(a,dtype=torch.float32,device=device) for a in arrays]
    mask=torch.as_tensor(train.label_mask,dtype=torch.bool,device=device)
    burn=config.get('burn_in',32);length=burn+config.get('score_length',32)
    steps=config.get('steps',600);batchsize=config.get('batch_size',8);check=config.get('validate_every',50)
    if min(burn,steps,batchsize,check)<1 or length>len(tx):raise ValueError('Invalid training budget/window')
    optimizer=torch.optim.Adam(model.parameters(),lr=config.get('lr',.001),betas=(.9,.999),eps=1e-8)
    fields=['step','train_loss','train_mse','grad_norm','val_standardized_mse','val_standardized_mae','val_selection_score','seconds']
    logger=CSVLogger(output/'train_log.csv',fields)
    best=math.inf;best_step=None;start=time.perf_counter()
    source_files=['src/rememtree/context.py','src/rememtree/train_context.py','src/rememtree/model.py',
                  'src/rememtree/tree.py','src/rememtree/data.py','src/rememtree/train.py','src/rememtree/utils.py']
    project=Path(__file__).resolve().parents[2]
    source_hashes={name:sha256(project/name) for name in source_files}
    missing_count=0
    try:
        for step in range(steps+1):
            row={'step':step}
            if step:
                model.train();indices_np=rngs[1].integers(0,len(tx)-length+1,size=batchsize)[:,None]+np.arange(length)[None,:]
                indices=torch.as_tensor(indices_np,device=device);scored=indices[:,burn:]
                optimizer.zero_grad(set_to_none=True)
                with torch.autograd.set_detect_anomaly(config.get('debug',True)):
                    local=model.forward_window(tx[indices],burn)
                    prediction=offset[scored]+scale[scored]*local*math.sqrt(p)
                    supervised,mse=physical_loss(prediction,truth[scored],mask[scored],config['training_loss'],loss_normalizers)
                    loss=supervised+config.get('l2',1e-6)*model.free_parameter_penalty()
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                    loss.backward();grads=[v.grad for v in model.parameters() if v.grad is not None]
                    if not all(torch.isfinite(g).all() for g in grads):raise FloatingPointError('Nonfinite gradient')
                    norm=float(torch.sqrt(sum(g.square().sum() for g in grads)).detach().cpu())
                    optimizer.step()
                row.update(train_loss=float(loss.detach().cpu()),train_mse=float(mse.detach().cpu()),grad_norm=norm)
                missing_count+=int((~mask[scored]).sum().item())
            row['seconds']=time.perf_counter()-start
            if step in {0,1,steps} or step%check==0:
                model.eval();prediction=predict_context(model,validation);metrics=scores(prediction,validation.truth)
                selection=validation_minimax_score(metrics['mse'],metrics['mae'],normalizers)
                row.update(val_standardized_mse=metrics['mse'],val_standardized_mae=metrics['mae'],val_selection_score=selection)
                print(json.dumps(row),flush=True)
                if selection<best:
                    best,best_step=selection,step
                    payload={'format_version':2,'model_type':'rememtree_context_full_retention',
                        'model_config':asdict(model_cfg),'context_config':asdict(context),
                        'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                        'training_config':config,'data_manifest':data_info,'best_step':step,
                        'validation':metrics,'best_val_selection_score':best,'selection_normalizers':normalizers,
                        'loss_normalizers':loss_normalizers,'optimizer_state_dict':optimizer.state_dict(),
                        'rng_torch':torch.random.get_rng_state(),'rng_window_json':json.dumps(rngs[1].bit_generator.state),
                        'source_sha256':source_hashes,'environment':environment()}
                    torch.save(payload,output/'checkpoint.pt.tmp');(output/'checkpoint.pt.tmp').replace(output/'checkpoint.pt')
            logger.write(row)
    finally:logger.close()
    first,payload=checkpoint_load_context(output/'checkpoint.pt');second,_=checkpoint_load_context(output/'checkpoint.pt')
    a=predict_context(first,validation);b=predict_context(second,validation)
    if not np.array_equal(a,b):raise AssertionError('Reload mismatch')
    reproduced=scores(a,validation.truth)
    if reproduced!=payload['validation']:raise AssertionError('Saved validation metrics mismatch')
    np.savez_compressed(output/'validation_predictions.npz',prediction=a,truth=validation.truth,
        reference=predict_context(first,validation,'reference'))
    save_json(output/'reload_check.json',{'passed':True,'max_abs_diff':0.,'checkpoint_sha256':sha256(output/'checkpoint.pt'),
        'predictions_checked':len(a),'verified_on':'validation; two fresh CPU instances'})
    save_json(output/'training_summary.json',{'model':'ReMemTree-Context','best_step':best_step,
        'total_steps':steps,'best_val_selection_score':best,'validation':reproduced,
        'training_seconds':time.perf_counter()-start,'reference_fit_seconds':reference_seconds,
        'checkpoint_sha256':sha256(output/'checkpoint.pt'),'source_sha256':source_hashes,
        'parameters':sum(v.numel() for v in model.parameters()),'sampled_missing_target_coordinates':missing_count,
        'scored_training_origins':steps*batchsize*(length-burn),
        'training_input_values_presented':steps*batchsize*length*model.cfg.input_dim,
        'scope':'Full-retention forecasting extension; not a controller or new-theorem verification',
        'reference_only_selected':best_step==0})
    return output/'checkpoint.pt'


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();train_context(json.loads(Path(args.config).read_text()),args.output)
