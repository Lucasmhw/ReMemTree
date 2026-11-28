"""Evaluate fixed official Chronos-2 weights under two explicit zero-shot protocols."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import time
from importlib.metadata import version

import numpy as np
import psutil
import torch

from .data import load_dataset, Scaler
from .evaluate_baseline import baseline_metrics
from .foundation import (Chronos2Adapter, PROTOCOLS, SOURCE_ROOT, MODEL_ROOT, SOURCE_COMMIT,
                         MODEL_ID, MODEL_REVISION, WEIGHTS_SHA256, load_pipeline, build_contexts, to_model_scale)
from .utils import CSVLogger, environment, save_json, seed_everything, sha256


def _sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)


def checkpoint_load_foundation(path, device=None, dependency_root=None):
    """Reload a run descriptor and the separately hash-verified official weights."""
    payload=torch.load(path,map_location='cpu',weights_only=True)
    spec=payload['foundation_config']
    if spec.get('model_type')!='official_chronos2_zero_shot': raise ValueError('Not a foundation descriptor')
    if (spec['source_commit'],spec['model_revision'],spec['weights_sha256'])!=(SOURCE_COMMIT,MODEL_REVISION,WEIGHTS_SHA256):
        raise ValueError('Foundation descriptor does not match pinned official assets')
    cfg=payload['evaluation_config']
    pipeline,assets=load_pipeline(device or cfg.get('device','cpu'),spec['dtype'],
        cfg.get('foundation_source_root',SOURCE_ROOT),cfg.get('foundation_model_root',MODEL_ROOT),
        dependency_root or cfg.get('foundation_dependency_root'))
    return Chronos2Adapter(pipeline,spec['protocol']),payload,assets


def _predict_pass(adapter,segment,scaler,batch_origins,device,collect_trace=False):
    T,p=segment.n_origins,len(scaler.mean)
    prediction=np.empty((T,p),dtype=np.float64)
    quantiles=np.empty((T,p,len(adapter.quantile_levels)),dtype=np.float64)
    process=psutil.Process();peak_rss=process.memory_info().rss
    rows=[];tick=time.perf_counter()
    for batch_id,start in enumerate(range(0,T,batch_origins)):
        stop=min(start+batch_origins,T)
        _sync(device);batch_start=time.perf_counter()
        contexts=build_contexts(segment,range(start,stop),adapter.protocol)
        median,forecast=adapter.predict(contexts,segment.horizon)
        prediction[start:stop]=to_model_scale(median,scaler,adapter.protocol)
        quantiles[start:stop]=to_model_scale(forecast,scaler,adapter.protocol)
        _sync(device);elapsed=time.perf_counter()-batch_start
        rss=process.memory_info().rss;peak_rss=max(peak_rss,rss)
        if collect_trace:
            rows.append({'batch_id':batch_id,'origin_start':start+segment.global_start,
                'origin_stop_exclusive':stop+segment.global_start,'n_origins':stop-start,
                'group_count':stop-start,'variates_per_group':p,
                'max_available_history':max(context.shape[1] for context in contexts),
                'batch_seconds':elapsed,'amortized_ms_per_origin':1000*elapsed/(stop-start),
                'process_rss_bytes':rss})
            if batch_id%20==0 or stop==T:
                print(json.dumps({'protocol':adapter.protocol,'processed_origins':stop,'total_origins':T,
                                  'elapsed_seconds':time.perf_counter()-tick}),flush=True)
    return prediction,quantiles,rows,time.perf_counter()-tick,peak_rss


def evaluate_foundation(config,output,protocol='matched32',split_name='test'):
    if protocol not in PROTOCOLS: raise ValueError('Unknown fixed zero-shot protocol')
    if split_name not in {'val','test'}: raise ValueError('Only validation/test are supported')
    cfg=dict(config)
    cfg.setdefault('seed',20261127);cfg.setdefault('lookback',32);cfg.setdefault('clip',3.)
    cfg.setdefault('suite_role','foundation');cfg.setdefault('device','cpu')
    cfg.update(foundation_protocol=protocol,evaluation_split=split_name)
    if protocol=='matched32' and cfg['lookback']!=32: raise ValueError('matched32 requires lookback=32')
    output=Path(output)
    if (output/'metrics.json').exists() or (output/'checkpoint.pt').exists():
        raise FileExistsError('Foundation evaluation artifacts already exist; use a new directory')
    output.mkdir(parents=True,exist_ok=True)
    seed_everything(int(cfg['seed']),bool(cfg.get('debug',True)),int(cfg.get('threads',1)))
    segments,scaler,manifest=load_dataset(cfg['dataset'],cfg.get('data_root','data'),cfg['lookback'],
        cfg['horizon'],cfg['clip'],cfg.get('max_channels'),cfg.get('split','ratio'))
    segment=segments[split_name];p=len(scaler.mean);T=segment.n_origins
    dtype=cfg.get('foundation_dtype','float32')
    device=torch.device(cfg['device'])
    requested_batch=int(cfg.get('foundation_batch_origins',8))
    max_series=int(cfg.get('foundation_max_batch_series',128))
    if requested_batch<1 or max_series<1: raise ValueError('Foundation batch sizes must be positive')
    if p>max_series: raise ValueError('One multivariate group exceeds foundation_max_batch_series; increase the explicit limit without splitting variables')
    batch_origins=min(requested_batch,max(1,max_series//p))
    cfg['foundation_batch_origins_actual']=batch_origins
    descriptor={'format_version':1,'foundation_config':{
        'model_type':'official_chronos2_zero_shot','model_id':MODEL_ID,'model_revision':MODEL_REVISION,
        'source_commit':SOURCE_COMMIT,'weights_sha256':WEIGHTS_SHA256,'protocol':protocol,'dtype':dtype},
        'evaluation_config':cfg,'data_manifest':manifest,
        'training_steps':0,'weights_location':'External pinned official safetensors; descriptor does not duplicate 478MB weights'}
    checkpoint=output/'checkpoint.pt'
    torch.save(descriptor,checkpoint)
    initialization_start=time.perf_counter()
    adapter,payload,assets=checkpoint_load_foundation(checkpoint)
    parameters=sum(parameter.numel() for parameter in adapter.pipeline.model.parameters())
    parameter_bytes=sum(parameter.numel()*parameter.element_size() for parameter in adapter.pipeline.model.parameters())
    quantile_levels=adapter.quantile_levels.copy()
    actual_attention=adapter.pipeline.model.config._attn_implementation
    _sync(device)
    initialization_seconds=time.perf_counter()-initialization_start
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    prediction,quantiles,batches,inference_seconds,peak_rss=_predict_pass(
        adapter,segment,scaler,batch_origins,device,collect_trace=True)
    cuda_allocated=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None
    cuda_reserved=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None
    del adapter;gc.collect()
    # A fresh pipeline is reconstructed from disk, not the previously used object.
    reload_start=time.perf_counter()
    reloaded,_,_=checkpoint_load_foundation(checkpoint)
    repeated,repeated_quantiles,_,_,_=_predict_pass(reloaded,segment,scaler,batch_origins,device)
    delta=float(np.max(np.abs(prediction-repeated),initial=0))
    quantile_delta=float(np.max(np.abs(quantiles-repeated_quantiles),initial=0))
    if not np.array_equal(prediction,repeated) or not np.array_equal(quantiles,repeated_quantiles):
        raise AssertionError('Independent official foundation reload changed held-out forecasts')
    reload_seconds=time.perf_counter()-reload_start
    del reloaded,repeated,repeated_quantiles;gc.collect()
    save_json(output/'reload_check.json',{'passed':True,'max_abs_diff':delta,'quantile_max_abs_diff':quantile_delta,
        'rtol':0,'atol':0,'verified_on':split_name,'predictions_checked':T,
        'checkpoint_sha256':sha256(checkpoint),'weights_sha256':WEIGHTS_SHA256,
        'method':'Fresh official pipeline loaded from pinned local safetensors; repeat every origin and every quantile',
        'cost_excluded_from_production':True,'seconds':reload_seconds})
    D=segment.horizon;origin=np.arange(T)+segment.global_start
    standardized_prediction=prediction*np.sqrt(p)
    raw_prediction=scaler.inverse(prediction)
    raw_truth=segment.raw[D:]
    standardized_truth=(raw_truth-scaler.mean)/scaler.std
    raw_quantiles=quantiles*np.sqrt(p)*scaler.std[None,:,None]+scaler.mean[None,:,None]
    np.savez_compressed(output/'predictions.npz',y_true=standardized_truth,y_pred=standardized_prediction,
        model_y_true=segment.y[D:],model_y_pred=prediction,raw_y_true=raw_truth,raw_y_pred=raw_prediction,
        persistence=segment.y[:T]*np.sqrt(p),origin=origin,target_index=origin+D,
        target_date=segment.dates[D:].astype(str),quantile_levels=quantile_levels,
        model_quantile_predictions=quantiles,raw_quantile_predictions=raw_quantiles,
        standardized_quantile_predictions=quantiles*np.sqrt(p))
    logger=CSVLogger(output/'batch_trace.csv',list(batches[0]))
    for row in batches: logger.write(row)
    logger.close()
    trace=CSVLogger(output/'trace.csv',['origin','target_index','loss','standardized_loss','batch_id',
                                    'batch_size','amortized_batch_ms_per_origin','process_rss_bytes'])
    for index in range(T):
        batch=batches[index//batch_origins]
        trace.write({'origin':int(origin[index]),'target_index':int(origin[index]+D),
            'loss':float(np.sum((prediction[index]-segment.y[index+D])**2)),
            'standardized_loss':float(np.mean((standardized_prediction[index]-standardized_truth[index])**2)),
            'batch_id':batch['batch_id'],'batch_size':batch['n_origins'],
            'amortized_batch_ms_per_origin':batch['amortized_ms_per_origin'],
            'process_rss_bytes':batch['process_rss_bytes']})
    trace.close()
    save_json(output/'config.json',cfg);save_json(output/'data_manifest.json',manifest)
    save_json(output/'foundation_assets.json',assets)
    runtime=environment()
    runtime['foundation_versions']={name:version(name) for name in
        ('transformers','accelerate','safetensors','tokenizers','huggingface-hub')}
    save_json(output/'environment.json',runtime)
    metric=baseline_metrics(prediction,segment,scaler)
    metric.update(dataset=cfg['dataset'],model=PROTOCOLS[protocol]['name'],model_family='Foundation',
        seed=cfg['seed'],horizon=D,split=split_name,suite_role=cfg['suite_role'],config=cfg,n_origins=T,
        parameters=parameters,parameter_bytes=parameter_bytes,checkpoint_path=str(checkpoint),
        checkpoint_sha256=sha256(checkpoint),weights_sha256=WEIGHTS_SHA256,
        data_sha256=manifest['sha256'],column_order=manifest['columns'],
        clipping_fraction=manifest['clipped_fraction_by_split'][split_name],
        upstream_commit=SOURCE_COMMIT,weights_revision=MODEL_REVISION,
        prediction_statistic='0.5 quantile / median, also used as upstream point forecast; not a conditional mean',
        training_steps=0,task_specific_training=False,protocol=PROTOCOLS[protocol],
        pretrained_data_overlap='Unresolved for individual evaluation series; real-world Chronos and GiftEvalPretrain data plus synthetic data. Not certified contamination-free.',
        cross_learning=False,multivariate_group='one synchronized p-variable context per forecast origin; no cross-origin attention',
        future_covariates='none',forecast_selection='Forecast steps 1..D from past only; score step D; no ground-truth intermediate values',
        context_selection='Fixed named protocol; never selected using test error',
        pretrained_budget_comparable_to_supervised=False,
        wall_seconds=inference_seconds,initialization_seconds=initialization_seconds,
        checkpoint_reload_verification_seconds=reload_seconds,
        amortized_inference_ms_per_origin=1000*inference_seconds/T,
        actual_batch_size=batch_origins,requested_batch_size=requested_batch,attention_implementation=actual_attention,
        peak_process_rss_bytes=peak_rss,peak_cuda_allocated_bytes=cuda_allocated,peak_cuda_reserved_bytes=cuda_reserved,
        resource_cost=None,total_objective=None,peak_algorithm_payload_bytes=None,total_operation_units=None,
        cost_caveat='No calibrated common complete-cost kernel; unknown costs are null, not zero. Parameter bytes exclude activations/runtime; RSS includes offline arrays and interpreter.',
        timing_definition='First batched inference loop including causal context construction, transfers and output conversion; loading and second independent reload excluded. Amortized throughput is not single-origin online latency.',
        checkpoint_reload_test={'passed':True,'predictions_checked':T,'max_abs_diff':delta})
    save_json(output/'metrics.json',metric)
    print(json.dumps({'model':metric['model'],'dataset':cfg['dataset'],'mse':metric['mse'],
                      'n_origins':T,'reload_identical':True,'training_steps':0}),flush=True)
    return metric


def main():
    import yaml
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--protocol',choices=tuple(PROTOCOLS),default='matched32')
    parser.add_argument('--split',choices=('val','test'),default='test')
    parser.add_argument('--dependency-root',help='Optional isolated local --target dependency directory')
    args=parser.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if args.dependency_root: cfg['foundation_dependency_root']=args.dependency_root
    evaluate_foundation(cfg,args.output,args.protocol,args.split)


if __name__=='__main__': main()
