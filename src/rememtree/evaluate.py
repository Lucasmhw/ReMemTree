"""Frozen online evaluation with delayed labels and fully recorded cost accounting.

The evaluator may store full predictions for research. The ONLINE controller only
receives one sampled issued forecast per block after its real label has arrived.
Evaluation logs, diagnostics and process RSS are explicitly distinct from the
algorithm's numeric-payload cost model; none is silently claimed to be free.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import shutil
import time
import numpy as np
import psutil
from .data import load_dataset, Scaler
from .train import checkpoint_load
from .executor import FrozenExecutor
from .controller import TreeController
from .utils import CSVLogger, environment, save_json, sha256

TRACE_FIELDS=['origin','target_index','block','loss','standardized_loss','baseline_loss',
    'active_nodes','resident_nodes','update_calls','readout_calls','replayed_steps','rebuilds','carries','deletes',
    'state_error_bound','coefficient_error_bound','memory_bytes','controller_bytes','archive_bytes',
    'wall_ms','controller_ms','replay_length_mean','operation_units','node_resource_cost',
    'resource_cost','process_rss_bytes','time_partition_depth']


def _metrics(pred,segment,scaler):
    truth=segment.y[segment.horizon:]
    raw_truth=segment.raw[segment.horizon:]
    raw_pred=scaler.inverse(pred)
    standardized_truth=(raw_truth-scaler.mean)/scaler.std
    standardized_pred=pred*np.sqrt(pred.shape[1])
    return {'mse':float(np.mean((standardized_pred-standardized_truth)**2)),
            'mae':float(np.mean(np.abs(standardized_pred-standardized_truth))),
            'model_mse':float(np.mean((pred-truth)**2)),
            'model_sse_sum':float(np.sum((pred-truth)**2)),
            'raw_mse':float(np.mean((raw_pred-raw_truth)**2)),
            'raw_mae':float(np.mean(np.abs(raw_pred-raw_truth))),
            'per_channel_mse':np.mean((standardized_pred-standardized_truth)**2,axis=0).tolist(),
            'metric_definition':'mse/mae: train-standardized UNCLIPPED target; model_mse: clipped/sqrt(p); raw: original raw targets'}


def evaluate(checkpoint,output,variant='adaptive',split_name='test',overrides=None):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if (output/'metrics.json').exists(): raise FileExistsError(f'Completed evaluation exists: {output}')
    model,payload=checkpoint_load(checkpoint)
    cfg=dict(payload['training_config'])
    cfg.update(overrides or {})
    data_manifest=payload['data_manifest']
    scaler=Scaler.from_dict(data_manifest['scaler'])
    segments,_,current_data=load_dataset(cfg['dataset'],cfg.get('data_root','data'),
        model.cfg.lookback,cfg['horizon'],model.cfg.r_y,cfg.get('max_channels'),cfg.get('split','ratio'),scaler=scaler)
    if current_data['sha256']!=data_manifest['sha256'] or current_data['columns']!=data_manifest['columns']:
        raise ValueError('Checkpoint dataset identity/column order differs from evaluation data')
    segment=segments[split_name]
    frozen=model.export_numpy()
    del model,payload
    N,p=frozen.tree.N,frozen.cfg.p
    D,H=segment.horizon,max(segment.horizon,int(cfg.get('H',16)))
    W=int(cfg.get('W',16))
    K=min(N,int(cfg.get('K',max(4,frozen.tree.max_depth+1))))
    if K<frozen.tree.max_depth+1: raise ValueError('K cannot cover every ancestor chain')
    T=segment.n_origins
    J=math.ceil(T/H)
    eta=float(cfg.get('eta',1/math.sqrt(J)))
    epsilon=float(cfg.get('epsilon',min(.5,1/math.sqrt(J))))
    lm,lc=float(cfg.get('lambda_M',1e-6)),float(cfg.get('lambda_C',1e-8))
    rng=np.random.default_rng(np.random.SeedSequence(cfg['seed']).spawn(6)[5])
    control=None
    if variant=='adaptive':
        control=TreeController(frozen.tree.children,K,W,H,D,int(cfg.get('epoch_blocks',8)),eta,epsilon,cfg['seed'],True)
        executor=FrozenExecutor(frozen,W,K)
    elif variant=='full_retain': executor=FrozenExecutor(frozen,1,N)
    elif variant.startswith('uniform_'):
        width=int(variant.split('_')[-1])
        executor=FrozenExecutor(frozen,max(W,width),N)
    elif variant in {'base','persistence'}: executor=None
    else: raise ValueError(f'Unknown evaluator variant: {variant}')
    cost=frozen.cost_model()
    # Additional explicitly priced bookkeeping/copy units; not measured hardware FLOPs.
    cF=int(cost['state_update_units'])+8*frozen.cfg.state_dim+32
    ch=int(cost['readout_units'])+10
    bs=frozen.cfg.state_dim+4
    common_ops=(int(cost['encoder_units'])+int(cost['base_units'])+2*int(cost['haar_transform_units_upper'])
                +frozen.cfg.input_dim+frozen.cfg.feature_dim+8*frozen.cfg.state_dim+4*p+32)
    shared_bytes=(int(cost['shared_weight_bytes'])+int(cost['tree_metadata_bytes'])
        +8*(frozen.cfg.input_dim+5*frozen.cfg.state_dim+4*p+frozen.cfg.feature_dim))
    B=frozen.amplitude
    R=frozen.cfg.r_y+frozen.cfg.r_b
    G=B*B+2*B*R+lm*bs+lc*(cF*(W+1)+ch)
    if G<=0: raise ValueError('Audit normalization must be positive')
    cfg.update(K=K,W=W,H=H,D=D,eta=eta,epsilon=epsilon,epoch_blocks=int(cfg.get('epoch_blocks',8)),
        kappa=frozen.cfg.kappa,d_s=frozen.cfg.state_dim,variant=variant)
    save_json(output/'config.json',cfg)
    save_json(output/'data_manifest.json',current_data)
    save_json(output/'environment.json',environment())
    # Heavy offline evaluation arrays below are not online algorithm storage.
    x=segment.inputs()
    pred=np.zeros((T,p)); base=np.zeros((T,p)); records=[]
    selected=CSVLogger(output/'selected.csv',['origin','block','node','mode','w','coefficient','pi','age','rho','exact'])
    events=CSVLogger(output/'feedback.csv',['block','audit_origin','label_arrival','settled_at','ghost','selected_count','max_h','max_importance'])
    archives={}
    chosen={}
    probabilities={}
    meta={}
    total_ctl_ops=0
    total_ctl_seconds=0.0
    init_seconds=0.0 if control is None else control.initialization_seconds
    init_ops=0 if control is None else control.initialization_operation_count
    start=time.perf_counter()
    process=psutil.Process()
    peak_rss=process.memory_info().rss
    logging_seconds=0.0
    dynamic_common_bytes=0

    def mature(i):
        """Called ONLY when observed timestamp i has arrived (no access to i+1)."""
        nonlocal dynamic_common_bytes
        for arc in archives.values():
            if not arc['ghost'] and arc.get('g') is None and arc['target']==i:
                if arc.get('coefs') is None: raise AssertionError('Label arrived before issued audit record')
                projected=frozen.tree.project(segment.y[i])
                arc['g']={node:coef*coef-2*coef*(projected[node]-arc['base_proj'][node])
                          for node,coef in arc['coefs'].items()}
                arc['label_arrival']=i
                # Release old issuance scalar payload after converting to g, not an ever-growing queue.
                arc['coefs']=None;arc['base_proj']=None

    def settle(block_id,observed_through):
        nonlocal total_ctl_ops,total_ctl_seconds
        arc=archives[block_id]
        if not arc['finished'] or arc['g'] is None: raise AssertionError('Feedback not mature')
        if not arc['ghost'] and arc['target']>observed_through: raise AssertionError('Future feedback leakage')
        h={n:(arc['g'][n]+arc['bill'][n]/H+G)/(2*G) for n in arc['nodes']}
        if any(v<0 or v>1 or not np.isfinite(v) for v in h.values()):
            raise AssertionError(f'Audit normalization exceeded bound: {h}')
        stats=control.feedback(block_id,h)
        total_ctl_ops+=stats['operation_count'];total_ctl_seconds+=stats['elapsed_seconds']
        events.write({'block':block_id,'audit_origin':arc['audit'],'label_arrival':arc.get('label_arrival',-1),
            'settled_at':observed_through,'ghost':arc['ghost'],'selected_count':len(h),
            'max_h':max(h.values(),default=0),'max_importance':stats['max_importance_estimate']})
        del archives[block_id]
        return stats

    for i in range(T):
        tick=time.perf_counter();block=i//H;offset=i%H
        ctl_ops=0;ctl_ms=0.0
        if offset==0 and control is not None and block>=control.q:
            stats=settle(block-control.q,i-1)
            ctl_ops+=stats['operation_count'];ctl_ms+=stats['elapsed_seconds']*1000
        # Observation i can label an older prediction, but it is not used by the just-settled lane.
        mature(i)
        feature=frozen.encode(x[i]) if executor is not None else None
        if variant!='persistence': base[i]=frozen.base(x[i])
        if offset==0:
            if control is not None:
                chosen,meta=control.choose(block)
                probabilities=meta['selected_probabilities']
                ctl_ops+=meta['operation_count'];ctl_ms+=meta['elapsed_seconds']*1000
                total_ctl_ops+=meta['operation_count'];total_ctl_seconds+=meta['elapsed_seconds']
                # Discard full mixture marginals from persistent run state immediately.
                del meta['marginals']
                audit=block*H+int(rng.integers(H))
                ghost=audit>=T
                archives[block]={'audit':audit,'target':audit+D,'nodes':list(chosen),'ghost':ghost,
                    'g':{n:0.0 for n in chosen} if ghost else None,'bill':{n:0.0 for n in chosen},
                    'finished':False,'coefs':None,'base_proj':None}
            elif variant=='full_retain': chosen={n:('R',1) for n in range(N)}
            elif variant.startswith('uniform_'): chosen={n:('P',int(variant.split('_')[-1])) for n in range(N)}
            else: chosen={}
            if executor is not None: executor.prepare_block(chosen,i+1)
        if executor is not None:
            step=executor.step(i+1,feature)
            pred[i]=base[i]+step.repair
            node_stats=step.node_stats; totals=step.totals
        else:
            pred[i]=base[i] if variant=='base' else segment.y[i]
            node_stats={};totals={'active_nodes':0,'resident_nodes':0,'update_calls':0,'readout_calls':0,
                'rebuild':0,'carry':0,'deletes':0,'resident_words':0,'shared_buffer_bytes':0,'buffer_timestamp_bytes':0,'workspace_words':0}
        node_cost=0.0
        for node,stat in node_stats.items():
            charge=lm*stat['resident_words']+lc*(stat['update_calls']*cF+ch)
            node_cost+=charge
            if control is not None: archives[block]['bill'][node]+=charge
        if control is not None and i==archives[block]['audit']:
            arc=archives[block]
            bp=frozen.tree.project(base[i])
            arc['coefs']=dict(step.coefficients)
            arc['base_proj']={n:float(bp[n]) for n in chosen}
        if control is not None and (offset==H-1 or i==T-1): archives[block]['finished']=True
        if control is not None and len(archives)>control.q: raise AssertionError('Delayed archive exceeded q records')
        controller_bytes=0 if control is None else control.controller_array_bytes+control.spatial.peak_workspace_array_bytes
        archive_bytes=0 if control is None else control.archive_array_bytes+sum(8*(6*len(a['nodes'])+8) for a in archives.values())
        if executor is not None:
            memory=shared_bytes+totals['resident_words']*8+totals['shared_buffer_bytes']+totals['buffer_timestamp_bytes']+totals['workspace_words']*8
            operations=common_ops+totals['update_calls']*cF+totals['readout_calls']*ch+totals['deletes']*(frozen.cfg.state_dim+4)
        elif variant=='base':
            memory=frozen.base_weight.nbytes+8*(frozen.cfg.input_dim+3*p)
            operations=int(cost['base_units'])+frozen.cfg.input_dim
        else:
            memory=8*2*p;operations=2*p
        memory+=controller_bytes+archive_bytes
        operations+=ctl_ops
        resource=lm*(memory/8)+lc*operations
        peak_rss=max(peak_rss,process.memory_info().rss)
        state_bound=sum(s['state_error_bound_real_arithmetic'] for s in node_stats.values())
        coefficient_bound=sum(s['coefficient_error_bound_real_arithmetic'] for s in node_stats.values())
        row={'origin':i+segment.global_start,'target_index':i+D+segment.global_start,'block':block,
            'active_nodes':totals['active_nodes'],'resident_nodes':totals['resident_nodes'],
            'update_calls':totals['update_calls'],'readout_calls':totals['readout_calls'],
            'replayed_steps':sum(s['update_calls'] for s in node_stats.values() if s['rebuild']),
            'rebuilds':totals['rebuild'],'carries':totals['carry'],'deletes':totals['deletes'],
            'state_error_bound':state_bound,'coefficient_error_bound':coefficient_bound,
            'memory_bytes':memory,'controller_bytes':controller_bytes,'archive_bytes':archive_bytes,
            'controller_ms':ctl_ms,'replay_length_mean':float(np.mean([v[1] for v in chosen.values()])) if chosen else 0,
            'operation_units':operations,'node_resource_cost':node_cost,'resource_cost':resource,
            'process_rss_bytes':peak_rss,'time_partition_depth':len(meta.get('temporal_weights',[]))}
        beforelog=time.perf_counter()
        for node,stat in node_stats.items():
            selected.write({'origin':i+segment.global_start,'block':block,'node':node,'mode':stat['mode'],'w':stat['w'],
                'coefficient':step.coefficients[node],'pi':probabilities.get(node,1.0),
                'age':stat['age'],'rho':float(frozen.rho[node]),'exact':stat['exact_prefix']})
        logging_seconds+=time.perf_counter()-beforelog
        row['wall_ms']=(time.perf_counter()-tick)*1000
        records.append(row)
    # Real tail observations provide final labels; no phantom forecasts/state updates.
    tail_start=time.perf_counter()
    tail_archive_word_steps=0
    pre_tail_ops=total_ctl_ops
    for i in range(T,len(segment.y)):
        tail_archive_word_steps+=sum(6*len(a['nodes'])+8 for a in archives.values())
        mature(i)
    if control is not None:
        for block in list(sorted(archives)): settle(block,len(segment.y)-1)
    cleanup_cost=lm*tail_archive_word_steps+lc*(total_ctl_ops-pre_tail_ops)
    cleanup_seconds=time.perf_counter()-tail_start
    selected.close();events.close()
    if variant=='persistence':
        # Baseline curve for offline figures only; outside persistence timed online path.
        base[:]=frozen.base(x[:T])
    model_truth=segment.y[D:]
    standardized_truth=(segment.raw[D:]-scaler.mean)/scaler.std
    perloss=np.sum((pred-model_truth)**2,axis=1)
    baseline_loss=np.sum((base-model_truth)**2,axis=1)
    standard_loss=np.mean((pred*np.sqrt(p)-standardized_truth)**2,axis=1)
    trace=CSVLogger(output/'trace.csv',TRACE_FIELDS)
    for i,row in enumerate(records):
        row.update(loss=float(perloss[i]),baseline_loss=float(baseline_loss[i]),standardized_loss=float(standard_loss[i]))
        trace.write(row)
    trace.close()
    np.savez_compressed(output/'predictions.npz',y_true=standardized_truth,y_pred=pred*np.sqrt(p),
        baseline=base*np.sqrt(p),persistence=segment.y[:T]*np.sqrt(p),
        model_y_true=model_truth,model_y_pred=pred,raw_y_true=segment.raw[D:],raw_y_pred=scaler.inverse(pred),
        origin=np.arange(T)+segment.global_start,target_index=np.arange(T)+D+segment.global_start,
        target_date=segment.dates[D:].astype(str))
    metric=_metrics(pred,segment,scaler)
    init_cost=lc*init_ops
    resources=sum(r['resource_cost'] for r in records)+init_cost+cleanup_cost
    elapsed=time.perf_counter()-start
    metric.update(dataset=cfg['dataset'],model=variant,seed=cfg['seed'],horizon=D,split=split_name,
        config=cfg,n_origins=T,resource_cost=resources,node_resource_cost=sum(r['node_resource_cost'] for r in records),
        total_objective=metric['model_sse_sum']+resources,
        wall_seconds=elapsed,controller_seconds=total_ctl_seconds,initialization_seconds=init_seconds,
        initialization_cost=init_cost,cleanup_cost=cleanup_cost,cleanup_seconds=cleanup_seconds,
        evaluation_logging_seconds= logging_seconds,peak_process_rss_bytes=peak_rss,
        peak_algorithm_payload_bytes=max(r['memory_bytes'] for r in records),
        total_update_calls=sum(r['update_calls'] for r in records),
        total_operation_units=sum(r['operation_units'] for r in records)+init_ops+(total_ctl_ops-pre_tail_ops),
        checkpoint_sha256=sha256(checkpoint),checkpoint_path=str(checkpoint),training_run=str(Path(checkpoint).parent),
        data_sha256=data_manifest['sha256'],column_order=data_manifest['columns'],
        clipping_fraction=current_data['clipped_fraction_by_split'][split_name],
        cost_caveat='Numeric payload+declared scalar work proxy; not total physical RAM/FLOPs. Evaluation data, arrays and logs excluded from online payload and reported separately.',
        rho_by_node=frozen.rho.tolist(),amplitude=frozen.amplitude,graph_zero_sum=True,
        audit_max_records=0 if control is None else control.q,controller_summary=None if control is None else control.diagnostic_state(),
        work_unit_model={**cost,'billed_update_units':cF,'billed_readout_units':ch,'G':G})
    metrics_files=sum(f.stat().st_size for f in output.iterdir() if f.is_file())
    metric['evaluation_artifact_bytes_before_metrics']=metrics_files
    save_json(output/'metrics.json',metric)
    for filename in ['train_log.csv','reload_check.json']:
        source=Path(checkpoint).parent/filename
        if source.exists(): shutil.copy2(source,output/filename)
    print(json.dumps({'dataset':cfg['dataset'],'variant':variant,'mse':metric['mse'],
                      'model_mse':metric['model_mse'],'resource_cost':resources,'seconds':elapsed}),flush=True)
    return metric


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--variant',default='adaptive');parser.add_argument('--split',default='test',choices=['val','test'])
    parser.add_argument('--overrides',default='{}',help='JSON object; select these on validation, never test')
    args=parser.parse_args()
    evaluate(args.checkpoint,args.output,args.variant,args.split,json.loads(args.overrides))
if __name__=='__main__':main()
