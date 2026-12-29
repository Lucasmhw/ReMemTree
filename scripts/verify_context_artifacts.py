"""Read-only independent checks of phase-five files, true labels and aggregates.

Supports an explicit prefix map when verifying unmodified server artifacts on
another host. Never rewrites archived JSON or regenerates a missing experiment.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd
from rememtree.utils import sha256,save_json

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def relocate(path,mapping):
    raw=str(path).replace('\\','/')
    for old,new in sorted(mapping.items(),key=lambda item:-len(item[0])):
        old=old.replace('\\','/').rstrip('/')
        if raw==old or raw.startswith(old+'/'):
            return Path(new)/raw[len(old):].lstrip('/')
    return Path(path)

def close(a,b,label):
    if not np.allclose(a,b,rtol=1e-12,atol=1e-14,equal_nan=False):raise ValueError('Numeric mismatch: '+label)

def verify(project,phase_root,mapping):
    project,phase_root=Path(project),Path(phase_root);study=phase_root/'study';evaluation=phase_root/'evaluation'
    plan=read(study/'plan.json');ep=read(evaluation/'plan.json');complete=read(evaluation/'complete.json')
    for name,digest in plan['source_sha256'].items():
        if sha256(project/name)!=digest:raise ValueError('Training source changed: '+name)
    if sha256(project/'scripts/evaluate_context_study.py')!=ep['source_sha256']:raise ValueError('Evaluation source changed')
    for inventory in [plan['evidence_sha256'],ep['files_sha256']]:
        for path,digest in inventory.items():
            if sha256(relocate(path,mapping))!=digest:raise ValueError('Evidence changed: '+path)
    if complete['completed']!=96 or complete['plan_sha256']!=sha256(evaluation/'plan.json'):raise ValueError('Completion identity differs')
    for name,digest in complete['metric_files'].items():
        if sha256(evaluation/name)!=digest:raise ValueError('Completed metric file changed: '+name)
    training_summaries=list((study/'training').rglob('training_summary.json'))
    if len(training_summaries)!=160:raise ValueError('Expected 160 complete optimizer runs')
    for summary_path in training_summaries:
        summary=read(summary_path);folder=summary_path.parent
        if sha256(folder/'checkpoint.pt')!=summary['checkpoint_sha256']:raise ValueError('Unselected or selected checkpoint changed')
        cfg=read(folder/'config.json');log=pd.read_csv(folder/'train_log.csv',float_precision='round_trip')
        start=0 if 'context' in cfg else 1
        if list(log['step'])!=list(range(start,cfg['steps']+1)):raise ValueError('Incomplete training log')
        choices=log.loc[log['val_selection_score'].notna()]
        best=choices.loc[choices['val_selection_score'].idxmin()]
        close(best['val_selection_score'],summary['best_val_selection_score'],'minimum validation')
        if int(best['step'])!=summary['best_step']:raise ValueError('Selected step differs')
    truth_cache={};records=[];total=0
    for entry in ep['entries']:
        folder=evaluation/'predictions'/entry['output_key'];record=read(folder/'metrics.json')
        if record['entry']!=entry or sha256(folder/'predictions.npz')!=record['predictions_sha256']:raise ValueError('Prediction identity differs')
        ds=entry['dataset'];manifest=record['data_manifest'];cfg=entry['config']
        if ds not in truth_cache:
            path=relocate(Path(cfg['data_root'])/(ds+'.csv'),mapping)
            if sha256(path)!=manifest['sha256']:raise ValueError('Raw CSV differs')
            raw=pd.read_csv(path);columns=manifest['columns']
            if list(raw.columns[1:])!=columns:raise ValueError('Channel order differs')
            cuts=[0,int(len(raw)*.7),int(len(raw)*.8),len(raw)]
            if cuts!=manifest['boundaries']:raise ValueError('Chronological split changed')
            raw_truth=raw.iloc[cuts[2]+cfg['horizon']:cuts[3],1:].to_numpy(dtype=np.float64)
            if not np.isfinite(raw_truth).all():raise ValueError('Unobserved test truth')
            mean=np.array(manifest['scaler']['mean']);std=np.array(manifest['scaler']['std'])
            training_values=raw.iloc[:cuts[1],1:].to_numpy(dtype=np.float64)
            if ds!='weather_clean' and not np.isfinite(training_values).all():raise ValueError('Unexpected missing training input')
            close(np.nanmean(training_values,axis=0),mean,'training-only scaler mean')
            close(np.maximum(np.nanstd(training_values,axis=0),1e-6),std,'training-only scaler std')
            if ds=='weather_clean' and int(np.isnan(training_values).sum())!=81:raise ValueError('Weather missing-mask count differs')
            truth=(raw_truth-mean)/std
            dates=raw.iloc[cuts[2]+cfg['horizon']:cuts[3],0].astype(str).to_numpy()
            truth_cache[ds]=(truth,raw_truth,dates,mean,std)
        truth,raw_truth,dates,mean,std=truth_cache[ds]
        with np.load(folder/'predictions.npz',allow_pickle=False) as a:
            close(a['truth'],truth,'true standardized labels');close(a['raw_truth'],raw_truth,'true raw labels')
            if not np.array_equal(a['target_dates'],dates):raise ValueError('Target dates differ')
            if not np.array_equal(a['origin_index'],np.arange(len(truth))):raise ValueError('Origin order differs')
            if a['prediction'].shape!=truth.shape:raise ValueError('Forecast shape differs')
            close(a['raw_prediction'],a['prediction']*std+mean,'raw restoration')
            error=a['prediction']-truth
            close(np.mean(error**2),record['metrics']['mse'],'MSE')
            close(np.mean(np.abs(error)),record['metrics']['mae'],'MAE')
            close(np.mean(error**2,axis=0),record['per_channel_mse'],'channel MSE')
            close(np.mean(np.abs(error),axis=0),record['per_channel_mae'],'channel MAE')
        total+=len(truth);records.append(record)
    for row in read(evaluation/'aggregate.json'):
        items=[r for r in records if r['entry']['dataset']==row['dataset'] and r['entry']['variant']==row['model']]
        if sorted(r['entry']['seed'] for r in items)!=[20261130,20261201,20261202]:raise ValueError('Seed coverage differs')
        for metric in ['mse','mae']:
            values=[r['metrics'][metric] for r in items]
            close(np.mean(values),row[metric],'mean '+metric);close(np.std(values,ddof=1),row[metric+'_std'],'SD '+metric)
    return {'passed':True,'training_runs':len(training_summaries),'model_evaluations':len(records),'forecast_vectors':total,
        'datasets':list(truth_cache),'raw_labels_dates_and_order_checked':True,'training_only_scalers_checked':True,
        'training_plan_sha256':sha256(study/'plan.json'),'evaluation_plan_sha256':sha256(evaluation/'plan.json'),
        'numeric_tolerance':{'rtol':1e-12,'atol':1e-14},'path_mapping':mapping,'verifier_sha256':sha256(__file__)}

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--project',required=True);parser.add_argument('--phase-root',required=True)
    parser.add_argument('--path-map');parser.add_argument('--receipt',required=True);a=parser.parse_args()
    mapping=read(a.path_map) if a.path_map else {};result=verify(a.project,a.phase_root,mapping)
    if Path(a.receipt).exists():raise FileExistsError('Do not overwrite a verification receipt')
    save_json(a.receipt,result);print(json.dumps(result,indent=2))
