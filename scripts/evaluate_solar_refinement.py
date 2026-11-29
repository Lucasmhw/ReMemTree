"""Freeze new Solar tests and apply identical output constraints to all comparators."""
import argparse
from pathlib import Path
import numpy as np
from rememtree.context import ContextConfig,make_context_frame,scores
from rememtree.data import load_dataset,Scaler
from rememtree.solar_refinement import load,forecast,nonnegative
from rememtree.utils import sha256,seed_everything
from audit_solar_refinement import audit
from evaluate_spectrum_study import write_csv
from run_solar_study import read,immutable,MODELS

PROJECT=Path(__file__).resolve().parents[1]
VARIANTS=('full','reference','instant','unprojected_full')


def frame_for(payload,data_root,split='test'):
    cfg=payload['training_config']; scaler=Scaler.from_dict(payload['data_manifest']['scaler'])
    segments,_,info=load_dataset('solar_energy',data_root,64,4,1000.,scaler=scaler)
    if any(info[k]!=payload['data_manifest'][k] for k in ('sha256','scaler','columns','boundaries')): raise ValueError('Data changed')
    segment=segments[split]; frame=make_context_frame(segment,scaler,ContextConfig(**cfg['context']))
    return frame,scaler,segment


def freeze(root,output):
    root,output=Path(root).resolve(),Path(output).resolve()
    if output.exists(): raise FileExistsError('Prior evaluation preserved')
    plan=read(root/'plan.json'); result,selected=audit(PROJECT,root,plan['data_root'])
    immutable(output/'training_audit.json',result); entries=[]
    files={str(p):sha256(p) for p in root.rglob('*') if p.is_file()}
    for row in selected:
        cp=root/'training'/row['key']/'checkpoint.pt'
        for variant in VARIANTS:
            entries.append(dict(model='Spectrum-refined',variant=variant,seed=row['seed'],checkpoint=str(cp),checkpoint_sha256=sha256(cp),config=row['config'],output_key=f"own/{variant}/{row['seed']}"))
    derived=[]; previous=read(PROJECT/'results/phase9/evaluation/plan.json')
    for row in previous['entries']:
        if row['model']=='Spectrum' and row['variant']!='full': continue
        source=PROJECT/'results/phase9/evaluation'/row['output_key']/'predictions.npz'
        for variant in ('raw','nonnegative'):
            derived.append(dict(model='Spectrum-parent' if row['model']=='Spectrum' else row['model'],variant=variant,seed=row['seed'],
                source=str(source),source_sha256=sha256(source),checkpoint=row['checkpoint'],checkpoint_sha256=row['checkpoint_sha256']))
        files[str(source)]=sha256(source)
    if len(entries)!=12 or len(derived)!=36: raise ValueError('Evaluation/derivation coverage differs')
    for name in ('scripts/evaluate_solar_refinement.py','scripts/audit_solar_refinement.py','src/rememtree/solar_refinement.py',
                 'results/phase9/independent_verification.json','results/phase9/evaluation/plan.json'):
        files[str(PROJECT/name)]=sha256(PROJECT/name)
    immutable(output/'plan.json',dict(study_root=str(root),data_root=plan['data_root'],entries=entries,derived=derived,files_sha256=files,
        new_checkpoint_evaluations=12,derived_comparator_records=36,selected_before_test=True,training_plan_sha256=sha256(root/'plan.json'),
        scope='Previously observed test; baseline predictions/checkpoints are frozen phase-nine outputs. Identical physical projection applied to every comparator.'))
    print(dict(frozen_new_tests=12,frozen_derived_comparators=36,training_audit=result),flush=True)


def verify(output):
    plan=read(Path(output)/'plan.json')
    for path,expected in plan['files_sha256'].items():
        if sha256(path)!=expected: raise ValueError('Frozen test input changed: '+path)
    return plan


def compare(aggregate):
    own=next(r for r in aggregate if r['model']=='Spectrum-refined' and r['variant']=='full'); result=[]
    for baseline in aggregate:
        if baseline['model']=='Spectrum-refined': continue
        a,b,x,y=(float(own['mse']),float(own['mae']),float(baseline['mse']),float(baseline['mae']))
        result.append(dict(comparator=baseline['model'],variant=baseline['variant'],own_mse=a,own_mae=b,comparator_mse=x,comparator_mae=y,
            mse_improvement_percent=100*(x-a)/x,mae_improvement_percent=100*(y-b)/y,both_lower=a<x and b<y))
    return result


def run(output):
    output=Path(output).resolve(); plan=verify(output); seed_everything(17,True,1)
    if (output/'complete.json').exists(): raise FileExistsError('Completed results preserved')
    results=[]
    for entry in plan['entries']:
        directory=output/entry['output_key']
        if directory.exists(): raise FileExistsError('Prior test preserved')
        model,payload=load(entry['checkpoint'],double=True); frame,scaler,segment=frame_for(payload,plan['data_root'])
        variant='full' if entry['variant']=='unprojected_full' else entry['variant']; projected=False if entry['variant']=='unprojected_full' else None
        predicted=forecast(model,payload,frame,scaler,variant,projected)
        fresh,p=load(entry['checkpoint'],double=True); again=forecast(fresh,p,frame,scaler,variant,projected)
        np.testing.assert_array_equal(predicted,again); directory.mkdir(parents=True)
        np.savez_compressed(directory/'predictions.npz',prediction=predicted,truth=frame.truth,label_mask=frame.label_mask,
            origin_dates=segment.dates[:-4].astype(str),target_dates=segment.dates[4:].astype(str))
        metric=scores(predicted,frame.truth)
        immutable(directory/'metrics.json',dict(entry=entry,metrics=metric,reload_max_abs_difference=0.,predictions_sha256=sha256(directory/'predictions.npz')))
        row=dict(model=entry['model'],variant=entry['variant'],seed=entry['seed'],**metric); results.append(row); print(row,flush=True)
    derived=[]
    for entry in plan['derived']:
        with np.load(entry['source']) as a:
            predicted=a['prediction'] if entry['model']=='Spectrum-parent' else a['y_pred']
            truth=a['truth'] if entry['model']=='Spectrum-parent' else a['y_true']
            np.testing.assert_allclose(truth,frame.truth,rtol=1e-12,atol=1e-14)
            if entry['variant']=='nonnegative': predicted=nonnegative(predicted,scaler.mean,scaler.std)
            metric=scores(predicted,truth)
        row=dict(model=entry['model'],variant=entry['variant'],seed=entry['seed'],**metric)
        results.append(row); derived.append(dict(entry=entry,metrics=metric))
    immutable(output/'derived_comparators.json',dict(rows=derived,note='Derived from already reloaded frozen phase-nine predictions; no new baseline training/inference'))
    aggregate=[]
    for model,variant in dict.fromkeys((r['model'],r['variant']) for r in results):
        group=[r for r in results if (r['model'],r['variant'])==(model,variant)]
        if len(group)!=3: raise ValueError('All three seeds required')
        row=dict(model=model,variant=variant)
        for k in ('mse','mae'):
            row[k]=float(np.mean([r[k] for r in group])); row[k+'_sd']=float(np.std([r[k] for r in group],ddof=1))
        aggregate.append(row)
    compared=compare(aggregate)
    write_csv(output/'per_seed.csv',results); write_csv(output/'aggregate.csv',aggregate); write_csv(output/'comparisons.csv',compared)
    immutable(output/'complete.json',dict(passed=True,new_checkpoint_evaluations=12,derived_comparator_records=36,plan_sha256=sha256(output/'plan.json'),aggregate_sha256=sha256(output/'aggregate.csv'),comparisons=compared))
    print(compared,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=('plan','run','verify')); p.add_argument('--root'); p.add_argument('--output',required=True); a=p.parse_args()
    if a.action=='plan': freeze(a.root,a.output)
    elif a.action=='run': run(a.output)
    else: verify(a.output)
