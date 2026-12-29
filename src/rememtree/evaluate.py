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


def _readout_accounting(cfg):
    """Additional copies and reusable scratch for the SERIAL one-node readout.

    The model's readout_units count arithmetic, including the directional
    multiply/reduction. Advanced indexing additionally copies v[node] (ds),
    a_f[node] (df) and beta_h[node] (one) scalars; price each copied scalar once.
    Shared parameter arrays and their initialization are billed elsewhere.

    At the API-visible NumPy-array level, successive directional expression
    peaks, excluding already billed state/feature inputs, are: v gather plus
    product (2*ds); preceding scalar plus a_f gather plus dot output (df+2);
    preceding scalar plus two node codes plus dot output (4). One int64 node
    ID remains live throughout. Validation and final scalar ufunc temporaries
    fit these bounds. Shared readout needs at most five words by the same
    calculation. The state update has returned before readout, so the existing
    5*ds shared scratch reserve is reusable; charge only a possible excess.

    This is a declared serial array-payload bound, not RSS, native BLAS scratch,
    allocator/Python overhead, or the offline batched validation/reload memory.
    """
    ds,df=cfg.state_dim,cfg.feature_dim
    directional=cfg.readout_mode=='directional'
    gained=cfg.readout_gain_mode=='directional'
    temporary_words=max(2*ds,df+2,4)+1 if directional else 5
    if gained:
        # One original coefficient, one gathered gain, one product and the
        # already-live node ID. This stage follows the original readout.
        temporary_words=max(temporary_words,4)
    shared_scratch_words=5*ds
    return {
        'billed_readout_gather_units':(ds+df+1 if directional else 0)+int(gained),
        'readout_temporary_words_upper':temporary_words,
        'existing_reusable_shared_scratch_words':shared_scratch_words,
        'additional_readout_workspace_words':max(0,temporary_words-shared_scratch_words),
        'readout_copy_unit_definition':'one unit per additionally gathered scalar; arithmetic outputs already in readout_units',
        'readout_workspace_scope':'serial one-node API-visible array payload including node ID; reusable after update; not native allocator/BLAS/Python RSS',
    }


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


def _make_executor(frozen, variant, W, K):
    if variant == 'adaptive':
        return FrozenExecutor(frozen, W, K)
    if variant == 'full_retain':
        return FrozenExecutor(frozen, 1, frozen.tree.N)
    if variant == 'fixed_subtree':
        return FrozenExecutor(frozen, 1, K)
    if variant.startswith('uniform_'):
        width = int(variant.split('_')[-1])
        # A fixed-width reference never needs the adaptive candidate's larger
        # feature history. Charge/store exactly its own declared width.
        return FrozenExecutor(frozen, width, frozen.tree.N)
    if variant in {'base', 'persistence', 'persistence_raw'}:
        return None
    raise ValueError(f'Unknown evaluator variant: {variant}')


def _reloaded_prediction_check(checkpoint, checkpoint_hash, segment, scaler, x,
                               expected, variant, configs, H, W, K):
    """Extra OFFLINE pass: fresh weights, fresh zero states, issued configurations.

    Reuses only the already issued configuration history, not future targets or
    new controller decisions. It checks model-save/load/test-inference identity.
    Recomputing a second complete controller history is a separate policy test.
    """
    started = time.perf_counter()
    if sha256(checkpoint) != checkpoint_hash:
        raise ValueError('Checkpoint changed while the evaluation was running')
    fresh, _ = checkpoint_load(checkpoint)
    frozen = fresh.export_numpy()
    del fresh
    executor = _make_executor(frozen, variant, W, K)
    max_difference = 0.0
    exactly_equal = True
    update_calls = 0
    for i in range(len(expected)):
        if variant == 'persistence_raw':
            current = (segment.raw[i] - scaler.mean) / scaler.std / math.sqrt(frozen.cfg.p)
        elif variant == 'persistence':
            current = segment.y[i]
        else:
            current = frozen.base(x[i])
            if executor is not None:
                if i % H == 0:
                    executor.prepare_block(configs[i // H], i + 1)
                step = executor.step(i + 1, frozen.encode(x[i]))
                current = current + step.repair
                update_calls += step.totals['update_calls']
        exactly_equal = exactly_equal and bool(np.array_equal(current, expected[i]))
        max_difference = max(max_difference, float(np.max(np.abs(current - expected[i]), initial=0)))
    report = {'passed': exactly_equal, 'max_abs_diff': max_difference, 'rtol': 0, 'atol': 0,
              'checkpoint_sha256': checkpoint_hash, 'verified_on': segment.name,
              'predictions_checked': len(expected),
              'method': 'independent checkpoint reload; zero-state replay of issued configurations',
              'cost_excluded_from_production': True,
              'offline_verification_update_calls': update_calls,
              'offline_verification_seconds': time.perf_counter() - started}
    if not exactly_equal:
        raise AssertionError(f'Loaded-checkpoint predictions are not identical: {report}')
    return report


def evaluate(checkpoint,output,variant='adaptive',split_name='test',overrides=None):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if (output/'metrics.json').exists(): raise FileExistsError(f'Completed evaluation exists: {output}')
    if split_name not in {'val', 'test'}:
        raise ValueError('Evaluation split must be val or test')
    checkpoint_hash = sha256(checkpoint)
    loading_started=time.perf_counter()
    model,payload=checkpoint_load(checkpoint)
    checkpoint_loading_seconds=time.perf_counter()-loading_started
    cfg=dict(payload['training_config'])
    if overrides and 'basis' in overrides and overrides['basis'] != model.cfg.basis:
        raise ValueError('Override changes the trained model basis')
    for field in ('encoder_init','readout_mode','base_mode','readout_gain_mode'):
        if overrides and field in overrides and overrides[field] != getattr(model.cfg,field):
            raise ValueError(f'Override changes the trained model mechanism: {field}')
    provenance_defaults={'training_loss':'mse','selection_metric':'model_scale'}
    for field in ('training_loss','selection_metric','selection_mse_normalizer','selection_mae_normalizer',
                  'reference_prior_strength'):
        if overrides and field in overrides and overrides[field] != cfg.get(field,provenance_defaults.get(field)):
            raise ValueError(f'Override changes the recorded training/selection provenance: {field}')
    # Resource controls can be selected on validation. Changing the supervised
    # task or the split of an existing checkpoint is not a resource override.
    for field in ('dataset', 'horizon', 'lookback', 'max_channels', 'split', 'clip'):
        if overrides and field in overrides and overrides[field] != cfg.get(field):
            raise ValueError(f'Override changes the trained data/task protocol: {field}')
    cfg.update(overrides or {})
    data_manifest=payload['data_manifest']
    scaler=Scaler.from_dict(data_manifest['scaler'])
    segments,_,current_data=load_dataset(cfg['dataset'],cfg.get('data_root','data'),
        model.cfg.lookback,cfg['horizon'],model.cfg.r_y,cfg.get('max_channels'),cfg.get('split','ratio'),scaler=scaler)
    if current_data['sha256']!=data_manifest['sha256'] or current_data['columns']!=data_manifest['columns']:
        raise ValueError('Checkpoint dataset identity/column order differs from evaluation data')
    for field in ('boundaries', 'lookback', 'horizon', 'split', 'max_channels', 'scaler'):
        if field in data_manifest and current_data[field] != data_manifest[field]:
            raise ValueError(f'Checkpoint data protocol differs: {field}')
    segment=segments[split_name]
    freezing_started=time.perf_counter()
    frozen=model.export_numpy()
    shared_freezing_seconds=time.perf_counter()-freezing_started
    deployment_calibration=payload.get('deployment_calibration')
    del model,payload
    N,p=frozen.tree.N,frozen.cfg.p
    D,H=segment.horizon,max(segment.horizon,int(cfg.get('H',16)))
    W=int(cfg.get('W',16))
    K=min(N,int(cfg.get('K',max(4,frozen.tree.max_depth+1))))
    if not 1 <= K <= N: raise ValueError('K must lie between 1 and the number of tree nodes')
    if variant == 'adaptive' and K<frozen.tree.max_depth+1:
        raise ValueError('K cannot cover every ancestor chain')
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
    else: executor=_make_executor(frozen,variant,W,K)
    effective_buffer_W=0 if executor is None else executor.W
    cost=frozen.cost_model()
    ds=frozen.cfg.state_dim
    # A declared arithmetic-and-array-copy proxy, not measured hardware FLOPs.
    # Loading/deserializing this research checkpoint is reported separately.
    if executor is not None:
        shared_init_ops=(2*ds**3+4*ds**2+int(cost['readout_normalization_units'])+6*len(frozen.alpha)+4*N
                         +80*p+8*sum(a.size for a in frozen.weights.values())
                         +int(cost.get('gain_initialization_units',0)))
    elif variant=='base':
        shared_init_ops=4*frozen.base_weight.size+2*p
    else:
        shared_init_ops=6*p if variant=='persistence' else 4*p
    # Additional explicitly priced bookkeeping/copy units; not measured hardware FLOPs.
    cF=int(cost['state_update_units'])+8*frozen.cfg.state_dim+32
    readout_accounting=_readout_accounting(frozen.cfg)
    ch=int(cost['readout_units'])+10+readout_accounting['billed_readout_gather_units']
    bs=frozen.cfg.state_dim+4
    common_ops=(int(cost['encoder_units'])+int(cost['base_units'])+2*int(cost['haar_transform_units_upper'])
                +frozen.cfg.input_dim+frozen.cfg.feature_dim+8*frozen.cfg.state_dim+4*p+32)
    shared_bytes=(int(cost['shared_weight_bytes'])+int(cost['tree_metadata_bytes'])
        +frozen.rho.nbytes
        +8*(frozen.cfg.input_dim+5*frozen.cfg.state_dim+4*p+frozen.cfg.feature_dim
            +readout_accounting['additional_readout_workspace_words']))
    B=frozen.amplitude
    R=frozen.cfg.r_y+frozen.cfg.r_b
    G=B*B+2*B*R+lm*bs+lc*(cF*(W+1)+ch)
    if G<=0: raise ValueError('Audit normalization must be positive')
    cfg.update(K=K,W=W,H=H,D=D,eta=eta,epsilon=epsilon,epoch_blocks=int(cfg.get('epoch_blocks',8)),
        kappa=frozen.cfg.kappa,d_s=frozen.cfg.state_dim,variant=variant,
        requested_config_W=W,effective_buffer_W=effective_buffer_W,
        basis=frozen.cfg.basis,predictor_name=frozen.cfg.model_name,
        encoder_init=frozen.cfg.encoder_init,readout_mode=frozen.cfg.readout_mode,base_mode=frozen.cfg.base_mode,
        **({'readout_gain_mode':frozen.cfg.readout_gain_mode,'deployment_calibration':deployment_calibration}
           if frozen.cfg.readout_gain_mode!='none' else {}))
    save_json(output/'config.json',cfg)
    save_json(output/'data_manifest.json',current_data)
    save_json(output/'environment.json',environment())
    # Heavy offline evaluation arrays below are not online algorithm storage.
    x=segment.inputs()
    pred=np.zeros((T,p)); base=np.zeros((T,p)); records=[]
    issued_configs=[]  # OFFLINE replay-verification log, not an online archive.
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
    audit_operation_units=0

    def mature(i):
        """Called ONLY when observed timestamp i has arrived (no access to i+1)."""
        nonlocal audit_operation_units
        work=4*len(archives)
        for arc in archives.values():
            if not arc['ghost'] and arc.get('g') is None and arc['target']==i:
                if arc.get('coefs') is None: raise AssertionError('Label arrived before issued audit record')
                projected=frozen.tree.project(segment.y[i])
                arc['g']={node:coef*coef-2*coef*(projected[node]-arc['base_proj'][node])
                          for node,coef in arc['coefs'].items()}
                arc['label_arrival']=i
                # Release old issuance scalar payload after converting to g, not an ever-growing queue.
                arc['coefs']=None;arc['base_proj']=None
                work+=int(cost['haar_transform_units_upper'])+6*len(arc['nodes'])
        audit_operation_units+=work
        return work

    def settle(block_id,observed_through):
        nonlocal total_ctl_ops,total_ctl_seconds,logging_seconds
        started=time.perf_counter()
        arc=archives[block_id]
        if not arc['finished'] or arc['g'] is None: raise AssertionError('Feedback not mature')
        if not arc['ghost'] and arc['target']>observed_through: raise AssertionError('Future feedback leakage')
        h={n:(arc['g'][n]+arc['bill'][n]/H+G)/(2*G) for n in arc['nodes']}
        if any(v<0 or v>1 or not np.isfinite(v) for v in h.values()):
            raise AssertionError(f'Audit normalization exceeded bound: {h}')
        stats=control.feedback(block_id,h)
        # Include runner-side normalization/bookkeeping, not only the DP kernel.
        stats['operation_count']+=8+6*len(h)
        stats['elapsed_seconds']=time.perf_counter()-started
        total_ctl_ops+=stats['operation_count'];total_ctl_seconds+=stats['elapsed_seconds']
        log_started=time.perf_counter()
        events.write({'block':block_id,'audit_origin':arc['audit'],'label_arrival':arc.get('label_arrival',-1),
            'settled_at':observed_through,'ghost':arc['ghost'],'selected_count':len(h),
            'max_h':max(h.values(),default=0),'max_importance':stats['max_importance_estimate']})
        logging_seconds+=time.perf_counter()-log_started
        del archives[block_id]
        return stats

    for i in range(T):
        tick=time.perf_counter();block=i//H;offset=i%H
        ctl_ops=0;ctl_ms=0.0
        if offset==0 and control is not None and block>=control.q:
            stats=settle(block-control.q,i-1)
            ctl_ops+=stats['operation_count'];ctl_ms+=stats['elapsed_seconds']*1000
        # Observation i can label an older prediction, but it is not used by the just-settled lane.
        audit_ops=mature(i)
        feature=frozen.encode(x[i]) if executor is not None else None
        if variant not in {'persistence','persistence_raw'}: base[i]=frozen.base(x[i])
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
            elif variant=='fixed_subtree':
                # BFS IDs have parent < child, hence every prefix is closed.
                chosen={n:('R',1) for n in range(K)}
                if any(frozen.tree.parent[n] >= 0 and int(frozen.tree.parent[n]) not in chosen
                       for n in chosen):
                    raise AssertionError('Fixed subtree must be ancestor-closed')
            elif variant.startswith('uniform_'): chosen={n:('P',int(variant.split('_')[-1])) for n in range(N)}
            else: chosen={}
            issued_configs.append(dict(chosen))
            if executor is not None: executor.prepare_block(chosen,i+1)
        if executor is not None:
            step=executor.step(i+1,feature)
            pred[i]=base[i]+step.repair
            node_stats=step.node_stats; totals=step.totals
        else:
            if variant=='base': pred[i]=base[i]
            elif variant=='persistence_raw': pred[i]=(segment.raw[i]-scaler.mean)/scaler.std/math.sqrt(p)
            else: pred[i]=segment.y[i]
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
        runner_metadata_words=3*len(chosen)
        if control is not None:
            # Issued configuration IDs/modes/windows, selected probabilities,
            # mode indices and temporal mixture metadata retained by this runner.
            runner_metadata_words+=5*len(chosen)+3*len(meta.get('temporal_weights',[]))+8
        controller_bytes=8*runner_metadata_words
        if control is not None:
            controller_bytes+=max(
                control.controller_array_bytes+control.spatial.peak_workspace_array_bytes,
                control.peak_live_array_bytes-control.archive_array_bytes)
        archive_bytes=0 if control is None else control.archive_array_bytes+sum(8*(6*len(a['nodes'])+8) for a in archives.values())
        if executor is not None:
            memory=shared_bytes+totals['resident_words']*8+totals['shared_buffer_bytes']+totals['buffer_timestamp_bytes']+totals['workspace_words']*8
            # Allocation/copy/release allowance is already in each billed update.
            # Charge it once, rather than inventing an off-action cost outside
            # the node losses optimized by the controller.
            operations=common_ops+totals['update_calls']*cF+totals['readout_calls']*ch
        elif variant=='base':
            memory=frozen.base_weight.nbytes+8*(frozen.cfg.input_dim+3*p)
            operations=int(cost['base_units'])+frozen.cfg.input_dim
        else:
            memory=8*(4*p if variant=='persistence_raw' else 2*p)
            operations=4*p if variant=='persistence_raw' else 2*p
        memory+=controller_bytes+archive_bytes
        operations+=ctl_ops+audit_ops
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
    tail_payload_word_steps=0
    tail_audit_ops=0
    pre_tail_ops=total_ctl_ops
    for i in range(T,len(segment.y)):
        if control is not None:
            # This implementation retains its numerical prediction/controller
            # payload while awaiting the final labels. Charge ALL of it, not
            # only the audit records. Releasing unused predictor memory early
            # would be a separately reported optimization.
            tail_payload_word_steps+=records[-1]['memory_bytes']/8
        tail_audit_ops+=mature(i)
    if control is not None:
        for block in list(sorted(archives)): settle(block,len(segment.y)-1)
    cleanup_cost=lm*tail_payload_word_steps+lc*(total_ctl_ops-pre_tail_ops+tail_audit_ops)
    cleanup_seconds=time.perf_counter()-tail_start
    selected.close();events.close()
    if variant in {'persistence','persistence_raw'}:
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
    evaluation_end=time.perf_counter()
    reload_report=_reloaded_prediction_check(checkpoint,checkpoint_hash,segment,scaler,x,pred,
        variant,issued_configs,H,W,K)
    save_json(output/'reload_check.json',reload_report)
    metric=_metrics(pred,segment,scaler)
    shared_init_cost=lc*shared_init_ops
    init_cost=lc*init_ops+shared_init_cost
    resources=sum(r['resource_cost'] for r in records)+init_cost+cleanup_cost
    elapsed=evaluation_end-start
    metric.update(dataset=cfg['dataset'],model=cfg.get('model_label',variant),execution_variant=variant,
        seed=cfg['seed'],horizon=D,split=split_name,
        basis=frozen.cfg.basis,predictor_name=frozen.cfg.model_name,model_family=frozen.cfg.model_name,
        encoder_init=frozen.cfg.encoder_init,readout_mode=frozen.cfg.readout_mode,base_mode=frozen.cfg.base_mode,
        **({'readout_gain_mode':frozen.cfg.readout_gain_mode,'deployment_calibration':deployment_calibration}
           if frozen.cfg.readout_gain_mode!='none' else {}),
        model_variant=f'{frozen.cfg.model_name}/{variant}',
        config=cfg,suite_role=cfg.get('suite_role','unspecified'),n_origins=T,resource_cost=resources,node_resource_cost=sum(r['node_resource_cost'] for r in records),
        requested_config_W=W,effective_buffer_W=effective_buffer_W,
        total_objective=metric['model_sse_sum']+resources,
        wall_seconds=elapsed,controller_seconds=total_ctl_seconds,initialization_seconds=init_seconds,
        initialization_cost=init_cost,cleanup_cost=cleanup_cost,cleanup_seconds=cleanup_seconds,
        shared_initialization_cost=shared_init_cost,shared_initialization_operation_units=shared_init_ops,
        controller_initialization_operation_units=init_ops,
        shared_initialization_seconds=checkpoint_loading_seconds+shared_freezing_seconds,
        shared_freezing_seconds=shared_freezing_seconds,checkpoint_loading_seconds=checkpoint_loading_seconds,
        checkpoint_io_bytes=Path(checkpoint).stat().st_size,checkpoint_io_words=math.ceil(Path(checkpoint).stat().st_size/8),
        checkpoint_io_priced=False,
        initialization_caveat='Resource objective includes declared minimal-deployment shared initialization arithmetic/copy units plus controller initialization. This research harness loads/freezes the entire checkpoint even for base/persistence; its loader I/O, framework deserialization, filesystem time and Python object overhead are measured/reported but not priced. This is not a complete physical cost_T_all.',
        cleanup_retained_payload_word_steps=tail_payload_word_steps,cleanup_audit_operation_units=tail_audit_ops,
        evaluation_logging_seconds= logging_seconds,peak_process_rss_bytes=peak_rss,
        peak_algorithm_payload_bytes=max(r['memory_bytes'] for r in records),
        total_update_calls=sum(r['update_calls'] for r in records),
        total_operation_units=sum(r['operation_units'] for r in records)+init_ops+shared_init_ops+(total_ctl_ops-pre_tail_ops)+tail_audit_ops,
        checkpoint_sha256=checkpoint_hash,checkpoint_path=str(checkpoint),training_run=str(Path(checkpoint).parent),
        data_sha256=data_manifest['sha256'],column_order=data_manifest['columns'],
        clipping_fraction=current_data['clipped_fraction_by_split'][split_name],
        cost_caveat='Numeric payload+declared scalar work proxy; not total physical RAM/FLOPs. Evaluation data, arrays and logs excluded from online payload and reported separately.',
        checkpoint_reload_test=reload_report,
        unbounded_persistence_baseline=variant=='persistence_raw',
        bounded_model_theory_applies_to_variant=variant!='persistence_raw',
        recovery_bound_applicable=executor is not None,
        adaptive_controller_bound_applicable=variant=='adaptive',
        fixed_subtree_node_ids=list(range(K)) if variant=='fixed_subtree' else None,
        offline_primary_array_bytes=x.nbytes+pred.nbytes+base.nbytes,
        state_deletion_allowance_in_update_units=True,
        rho_by_node=frozen.rho.tolist(),amplitude=frozen.amplitude,
        graph_zero_sum=not frozen.tree.has_mean_direction,
        mean_direction_node=frozen.tree.mean_node,basis_node_count=N,
        audit_max_records=0 if control is None else control.q,controller_summary=None if control is None else control.diagnostic_state(),
        work_unit_model={**cost,**readout_accounting,'billed_update_units':cF,'billed_readout_units':ch,'G':G})
    metrics_files=sum(f.stat().st_size for f in output.iterdir() if f.is_file())
    metric['evaluation_artifact_bytes_before_metrics']=metrics_files
    save_json(output/'metrics.json',metric)
    for filename in ['train_log.csv']:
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
