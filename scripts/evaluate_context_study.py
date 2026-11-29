"""Freeze selected checkpoints, then reload and test without changing selection."""
import argparse,csv,json,math,time
from pathlib import Path
import numpy as np
import torch
from rememtree.context import ContextConfig,make_context_frame,scores
from rememtree.train_context import checkpoint_load_context,predict_context
from rememtree.baselines import checkpoint_load_baseline,predict_baseline
from rememtree.data import load_dataset,Scaler
from rememtree.train import require_observed_heldout
from rememtree.utils import save_json,sha256,seed_everything,environment
import run_context_study as study

def validate_log(directory,config,summary,own):
    with (Path(directory)/'train_log.csv').open(newline='',encoding='utf-8') as handle:rows=list(csv.DictReader(handle))
    expected=list(range(0 if own else 1,config['steps']+1))
    if [int(r['step']) for r in rows]!=expected:raise ValueError('Training log step coverage differs')
    validations=[]
    for row in rows:
        for key in ['train_loss','train_mse','grad_norm','val_selection_score']:
            if row.get(key) and not math.isfinite(float(row[key])):raise ValueError('Nonfinite training log')
        if row.get('val_selection_score'):validations.append((float(row['val_selection_score']),int(row['step'])))
    if min(validations)!=(summary['best_val_selection_score'],summary['best_step']):
        raise ValueError('Checkpoint is not earliest best validation score')

def evaluation_plan(root,output):
    root=Path(root).resolve();output=Path(output).resolve();plan=study.verify(root)
    if (output/'plan.json').exists():raise FileExistsError('Evaluation already frozen')
    complete=study.read(root/'all_complete.json')
    if complete['state']!='complete' or complete['plan_sha256']!=sha256(root/'plan.json'):
        raise ValueError('Training study incomplete')
    entries=[];files={str(root/'plan.json'):sha256(root/'plan.json')}
    statuses=list((root/'status').rglob('*.json'))
    if len(statuses)!=160 or any(study.read(p)['state']!='complete' for p in statuses):
        raise ValueError('Expected all 160 complete training runs')
    for dataset in study.DATASETS:
        own=study.read(root/'selection'/f'own_{dataset}.json')
        for model in ('own',)+study.MODELS:
            selection_path=root/'selection'/f'{model}_{dataset}.json';selection=study.read(selection_path)
            files[str(selection_path)]=sha256(selection_path)
            candidates=selection['candidates']
            winner=min(candidates,key=lambda r:(r['score'],r['candidate']))
            if any(r['candidate']!=winner['candidate'] for r in selection['selected']):
                raise ValueError('Candidate selection differs from validation rule')
            if [r['seed'] for r in selection['selected']]!=list(study.SEEDS):raise ValueError('Seed coverage differs')
            for row in candidates:
                job=root/'training'/row['key']
                cfg=(plan['tasks'][dataset]['candidates'][row['candidate']] if model=='own' else
                     {**study.baseline_config(plan,own,model),'lr':study.RATES[row['candidate']]})
                actual=study.validate_job(job,cfg,model!='own')
                if row['summary']!=actual or row['score']!=actual['best_val_selection_score']:
                    raise ValueError('Candidate score differs from completed run')
                validate_log(job,cfg,actual,model=='own')
            for row in selection['selected']:
                directory=root/'training'/row['key'];checkpoint=directory/'checkpoint.pt'
                cfg=({**plan['tasks'][dataset]['candidates'][winner['candidate']],'seed':row['seed']} if model=='own' else
                     {**study.baseline_config(plan,own,model),'lr':winner['lr'],'seed':row['seed']})
                actual=study.validate_job(directory,cfg,model!='own')
                if row['summary']!=actual:raise ValueError('Selected training summary differs')
                validate_log(directory,cfg,actual,model=='own')
                if cfg['lookback']!=own['config']['lookback'] or cfg['clip']!=own['config']['clip']:
                    raise ValueError('Baseline inputs not matched')
                files[str(checkpoint)]=sha256(checkpoint)
                for variant in ('full','reference','stateless') if model=='own' else (model,):
                    entries.append({'dataset':dataset,'model':model,'variant':variant,'seed':row['seed'],
                        'checkpoint':str(checkpoint),'checkpoint_sha256':sha256(checkpoint),
                        'config':cfg,'output_key':f"{dataset}/{variant}/{row['seed']}"})
    historical=study.PROJECT/'reports/calibration_results/all_method_summary.csv'
    files[str(historical)]=sha256(historical)
    recovery=root.parent/'recovery'
    recovery_report=study.read(recovery/'complete.json')
    if not recovery_report['passed'] or recovery_report['count']!=540 or recovery_report['test_predictions']:
        raise ValueError('Expected completed validation replay checks before test freeze')
    for name in ['plan.json','complete.json','checks.csv']:files[str(recovery/name)]=sha256(recovery/name)
    result={'study_root':str(root),'training_plan_sha256':sha256(root/'plan.json'),'entries':entries,
        'files_sha256':files,'source_sha256':sha256(__file__),'expected_model_evaluations':96,
        'historical_summary':str(historical),'historical_rule':'Also report phase-four means and a metricwise stronger old/new baseline envelope; never use it for model selection',
        'test_scope':'continued development; historical tests observed in prior phases',
        'primary_model':'full; reference/stateless are diagnostics only',
        'metric':'mean over all origins and channels of unclipped train-standardized errors',
        'seed_aggregation':'arithmetic mean of per-seed metrics; no prediction ensembling',
        'statistical_claim':'No independent confirmation or seed-based significance claim'}
    if len(entries)!=96:raise AssertionError('Evaluation inventory differs')
    study.immutable(output/'plan.json',result);return result

def verify_evaluation_plan(output):
    plan=study.read(Path(output)/'plan.json');study.verify(plan['study_root'])
    if sha256(__file__)!=plan['source_sha256']:raise ValueError('Frozen evaluation source changed')
    for path,digest in plan['files_sha256'].items():
        if sha256(path)!=digest:raise ValueError('Frozen evaluation dependency changed: '+path)
    return plan

def completed(directory,entry):
    directory=Path(directory);row=study.read(directory/'metrics.json')
    if row['entry']!=entry or row['predictions_sha256']!=sha256(directory/'predictions.npz'):
        raise ValueError('Evaluation identity differs')
    with np.load(directory/'predictions.npz') as arrays:
        if scores(arrays['prediction'],arrays['truth'])!=row['metrics']:
            raise ValueError('Saved predictions do not reproduce metrics')
    return row

def evaluate_entry(entry,output):
    directory=Path(output)/entry['output_key']
    if (directory/'metrics.json').exists():return completed(directory,entry)
    if directory.exists() and any(directory.iterdir()):raise RuntimeError('Partial evaluation retained')
    cfg=entry['config'];seed_everything(entry['seed'],True,1);started=time.perf_counter()
    checkpoint=entry['checkpoint']
    if sha256(checkpoint)!=entry['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    if entry['model']=='own':model,payload=checkpoint_load_context(checkpoint)
    else:model,payload=checkpoint_load_baseline(checkpoint,'cuda')
    saved=payload['data_manifest'];scaler=Scaler.from_dict(saved['scaler'])
    segments,_,manifest=load_dataset(cfg['dataset'],cfg['data_root'],cfg['lookback'],cfg['horizon'],
        cfg['clip'],split=cfg['split'],scaler=scaler)
    for key in ['sha256','columns','boundaries','lookback','horizon','scaler']:
        if manifest[key]!=saved[key]:raise ValueError('Evaluation data changed: '+key)
    segment=segments['test'];require_observed_heldout(segment)
    truth=(segment.raw[cfg['horizon']:]-scaler.mean)/scaler.std
    if entry['model']=='own':
        frame=make_context_frame(segment,scaler,ContextConfig(**payload['context_config']))
        prediction=predict_context(model,frame,entry['variant'])
        del model
        fresh,_=checkpoint_load_context(checkpoint);again=predict_context(fresh,frame,entry['variant'])
    else:
        prediction=predict_baseline(model,segment,128)*math.sqrt(manifest['p'])
        del model
        fresh,_=checkpoint_load_baseline(checkpoint,'cuda');again=predict_baseline(fresh,segment,128)*math.sqrt(manifest['p'])
    if not np.array_equal(prediction,again):raise AssertionError('Test reload predictions differ')
    directory.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(directory/'predictions.npz',prediction=prediction,truth=truth,
        raw_prediction=prediction*scaler.std+scaler.mean,raw_truth=segment.raw[cfg['horizon']:],
        origin_index=np.arange(len(prediction)),target_dates=segment.dates[cfg['horizon']:].astype(str))
    error=prediction-truth
    row={'entry':entry,'metrics':scores(prediction,truth),'per_channel_mse':np.mean(error**2,axis=0).tolist(),
        'per_channel_mae':np.mean(np.abs(error),axis=0).tolist(),'origins':len(prediction),'channels':manifest['columns'],
        'test_reload':{'passed':True,'max_abs_diff':0.,'instances':2},'environment':environment(),
        'seconds_including_load_two_predictions':time.perf_counter()-started,
        'predictions_sha256':sha256(directory/'predictions.npz'),'data_manifest':manifest}
    save_json(directory/'metrics.json',row);return completed(directory,entry)

def evaluate(output):
    output=Path(output).resolve();plan=verify_evaluation_plan(output);rows=[]
    for entry in plan['entries']:
        rows.append(evaluate_entry(entry,output/'predictions'))
        save_json(output/'progress.json',{'completed':len(rows),'expected':len(plan['entries'])})
        print(json.dumps({'completed':len(rows),'dataset':entry['dataset'],'model':entry['variant']}),flush=True)
    persistence=[]
    for dataset in study.DATASETS:
        entry=next(r for r in plan['entries'] if r['dataset']==dataset);cfg=entry['config']
        segments,scaler,manifest=load_dataset(dataset,cfg['data_root'],cfg['lookback'],cfg['horizon'],cfg['clip'],split=cfg['split'])
        segment=segments['test'];truth=(segment.raw[cfg['horizon']:]-scaler.mean)/scaler.std
        prediction=(segment.raw[:-cfg['horizon']]-scaler.mean)/scaler.std
        persistence.append({'dataset':dataset,**scores(prediction,truth)})
    save_json(output/'persistence.json',persistence)
    save_json(output/'complete.json',{'completed':len(rows),'plan_sha256':sha256(output/'plan.json'),
        'metric_files':{str((output/'predictions'/r['entry']['output_key']/'metrics.json').relative_to(output)):
                        sha256(output/'predictions'/r['entry']['output_key']/'metrics.json') for r in rows}})
    return rows

def report(output):
    output=Path(output).resolve();plan=verify_evaluation_plan(output);completion=study.read(output/'complete.json')
    if completion['plan_sha256']!=sha256(output/'plan.json') or completion['completed']!=96:raise ValueError('Evaluation incomplete')
    rows=[completed(output/'predictions'/e['output_key'],e) for e in plan['entries']]
    table=[]
    for ds in study.DATASETS:
        for variant in ['full','reference','stateless',*study.MODELS]:
            chosen=[r for r in rows if r['entry']['dataset']==ds and r['entry']['variant']==variant]
            if len(chosen)!=3:raise ValueError('Incomplete seed group')
            entry={'dataset':ds,'model':variant}
            for metric in ['mse','mae']:
                values=[r['metrics'][metric] for r in chosen]
                entry[metric]=float(np.mean(values));entry[metric+'_std']=float(np.std(values,ddof=1))
            table.append(entry)
    comparisons=[]
    for ds in study.DATASETS:
        own=next(r for r in table if r['dataset']==ds and r['model']=='full')
        for baseline in study.MODELS:
            other=next(r for r in table if r['dataset']==ds and r['model']==baseline)
            comparisons.append({'dataset':ds,'baseline':baseline,
                'mse_improvement_percent':100*(1-own['mse']/other['mse']),
                'mae_improvement_percent':100*(1-own['mae']/other['mae']),
                'both_lower_mean':own['mse']<other['mse'] and own['mae']<other['mae']})
    per_seed=[{'dataset':r['entry']['dataset'],'model':r['entry']['variant'],'seed':r['entry']['seed'],
               **r['metrics'],'checkpoint_sha256':r['entry']['checkpoint_sha256']} for r in rows]
    boundary=[]
    for row in rows:
        entry=row['entry'];cut=entry['config']['lookback']-1
        with np.load(output/'predictions'/entry['output_key']/'predictions.npz') as arrays:
            for region,start,stop in [('initial_padding',0,cut),('after_window_fill',cut,len(arrays['truth']))]:
                if stop<=start:continue
                boundary.append({'dataset':entry['dataset'],'model':entry['variant'],'seed':entry['seed'],
                    'region':region,'origins':stop-start,**scores(arrays['prediction'][start:stop],arrays['truth'][start:stop])})
    with Path(plan['historical_summary']).open(newline='',encoding='utf-8') as handle:historical=list(csv.DictReader(handle))
    old={(r['dataset'],r['method'],r['metric']):float(r['mean']) for r in historical}
    historical_comparison=[]
    for ds in study.DATASETS:
        ours=next(r for r in table if r['dataset']==ds and r['model']=='full')
        for method in ['Primary',*study.MODELS]:
            row={'dataset':ds,'phase4_method':method}
            current=ours if method=='Primary' else next(r for r in table if r['dataset']==ds and r['model']==method)
            for metric in ['mse','mae']:
                previous=old[ds,method,metric]
                row['phase4_'+metric]=previous;row['phase5_'+metric]=current[metric];row['own_phase5_'+metric]=ours[metric]
                row[metric+'_improvement_vs_phase4_percent']=100*(1-ours[metric]/previous)
                if method!='Primary':row[metric+'_improvement_vs_stronger_baseline_percent']=100*(1-ours[metric]/min(previous,current[metric]))
            historical_comparison.append(row)
    for name,items in [('aggregate',table),('comparisons',comparisons),('per_seed',per_seed),('boundary_diagnostics',boundary),('historical_comparison',historical_comparison)]:
        save_json(output/(name+'.json'),items)
        with (output/(name+'.csv')).open('w',newline='',encoding='utf-8') as handle:
            columns=list(dict.fromkeys(key for item in items for key in item))
            writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader();writer.writerows(items)
    return table,comparisons

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['plan','evaluate','report'])
    parser.add_argument('--study');parser.add_argument('--output',required=True);args=parser.parse_args()
    if args.action=='plan':evaluation_plan(args.study,args.output)
    elif args.action=='evaluate':evaluate(args.output)
    else:report(args.output)
