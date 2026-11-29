"""Portable full-data, causal-prefix and checkpoint checks for feedback extensions."""
import argparse
import copy
from pathlib import Path
import numpy as np
from rememtree.context import scores
from rememtree.utils import sha256, save_json, environment
from audit_exchange_innovation import data
from audit_exchange_readout import local_path
from evaluate_exchange_readout import comparisons
from evaluate_exchange_pooling import rows
from run_solar_study import read


def verify(project, data_root, phase, output):
    project,output=Path(project).resolve(),Path(output).resolve()
    if output.exists(): raise FileExistsError(output)
    if phase==13:
        from audit_exchange_innovation import audit
        from rememtree.innovation import load, forecast
        variants=('full','reference','no_feedback','instant_feedback')
        def predict(m,p,f,o,v): return forecast(m,p,f,o,v),None
    elif phase==15:
        from audit_exchange_feedback_gate import audit
        from rememtree.feedback_gate import load, forecast as predict
        variants=('full','reference','static_parent')
    else: raise ValueError('Unsupported feedback phase')
    root=project/f'results/phase{phase}'; result=audit(project,root/'study',data_root)
    test=read(root/'evaluation/plan.json'); selected=read(root/'study/complete.json')['selected']
    if not test['selected_before_test'] or test['training_plan_sha256']!=sha256(root/'study/plan.json'): raise ValueError('Test plan differs')
    for path,digest in test['files_sha256'].items():
        if sha256(local_path(project,path))!=digest: raise ValueError('Frozen test input changed: '+path)
    expected={(v,s) for v in variants for s in (20261130,20261201,20261202)}
    if len(test['entries'])!=len(expected) or {(e['variant'],e['seed']) for e in test['entries']}!=expected: raise ValueError('Test coverage differs')
    actual_rows=[]; vectors=0; maximum=0.; prefix_checked=False
    for entry in test['entries']:
        row=next(r for r in selected if r['seed']==entry['seed']); checkpoint=local_path(project,entry['checkpoint'])
        if row['checkpoint_sha256']!=entry['checkpoint_sha256'] or sha256(checkpoint)!=entry['checkpoint_sha256']: raise ValueError('Checkpoint selection differs')
        model,payload=load(checkpoint); frames,observed,segments=data(payload,data_root,('test',)); frame=frames['test']
        directory=root/'evaluation'/entry['output_key']; saved=read(directory/'metrics.json')
        if saved['entry']!=entry or saved['reload_max_abs_difference']!=0. or saved['predictions_sha256']!=sha256(directory/'predictions.npz'): raise ValueError('Prediction identity differs')
        fresh,trace=predict(model,payload,frame,observed['test'],entry['variant'])
        with np.load(directory/'predictions.npz') as a:
            if a['prediction'].shape!=(1514,8): raise ValueError('Incomplete test')
            np.testing.assert_allclose(a['truth'],frame.truth,rtol=1e-12,atol=1e-14)
            for name,wanted in [('label_mask',frame.label_mask),('origin_dates',segments['test'].dates[:-4].astype(str)),('target_dates',segments['test'].dates[4:].astype(str))]: np.testing.assert_array_equal(a[name],wanted)
            metric=scores(a['prediction'],a['truth'])
            if metric!=saved['metrics']: raise ValueError('Metric arithmetic differs')
            np.testing.assert_allclose(fresh,a['prediction'],rtol=1e-6,atol=1e-7)
            maximum=max(maximum,float(np.max(np.abs(fresh-a['prediction']))))
            if entry['variant']=='reference':
                with np.load(project/'results/phase10/evaluation/Spectrum-pooled/reference/20261130/predictions.npz') as old:
                    np.testing.assert_array_equal(a['prediction'],old['prediction']); np.testing.assert_array_equal(a['truth'],old['truth'])
            if trace is not None:
                np.testing.assert_array_equal(a['feedback_origin'],np.arange(1514)-4)
                np.testing.assert_allclose(a['multiplier'],trace['multiplier'],rtol=1e-8,atol=1e-10)
                np.testing.assert_allclose(a['weights'],trace['weights'],rtol=1e-8,atol=1e-10)
                if np.max(np.abs(a['multiplier']))>1.: raise ValueError('Correction bound violated')
            actual_rows.append(dict(variant=entry['variant'],seed=entry['seed'],**metric)); vectors+=len(fresh)
        if not prefix_checked and entry['variant']=='full':
            changed=copy.deepcopy(frame); changed.truth[:]=1e10; changed.target[:]=-1e10
            same,_=predict(model,payload,changed,observed['test'],'full'); np.testing.assert_array_equal(same,fresh)
            cut=len(fresh)//2; changed.x[cut:]+=500.; future=observed['test'].copy(); future[cut:]+=500.
            altered,_=predict(model,payload,changed,future,'full'); np.testing.assert_array_equal(altered[:cut],fresh[:cut]); prefix_checked=True
    evaluation=root/'evaluation'
    if rows(evaluation/'per_seed.csv')!=[{k:str(v) for k,v in r.items()} for r in actual_rows]: raise ValueError('Seed table differs')
    aggregate=rows(evaluation/'aggregate.csv')
    if len(aggregate)!=len(variants): raise ValueError('Aggregate coverage differs')
    for row in aggregate:
        group=[r for r in actual_rows if r['variant']==row['variant']]
        for k in ('mse','mae'):
            if float(row[k])!=float(np.mean([r[k] for r in group])) or float(row[k+'_sd'])!=float(np.std([r[k] for r in group],ddof=1)): raise ValueError('Aggregate arithmetic differs')
    compared=comparisons(project,aggregate)
    if rows(evaluation/'comparisons.csv')!=[{k:str(v) for k,v in r.items()} for r in compared]: raise ValueError('Comparisons differ')
    if read(evaluation/'complete.json')!=dict(passed=True,evaluations=len(expected),plan_sha256=sha256(evaluation/'plan.json'),aggregate_sha256=sha256(evaluation/'aggregate.csv'),comparisons=compared,reference_identical_to_parent=True): raise ValueError('Completion identity differs')
    result.update(phase=phase,evaluations=len(expected),forecast_vectors=vectors,channels=8,fresh_prediction_max_abs_difference=maximum,
        real_test_prefix_invariance_passed=prefix_checked,evaluation_plan_sha256=sha256(evaluation/'plan.json'),verifier_sha256=sha256(__file__),environment=environment())
    save_json(output,result); print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--project',default='.'); p.add_argument('--data-root',required=True)
    p.add_argument('--phase',type=int,required=True); p.add_argument('--output',required=True); a=p.parse_args()
    verify(a.project,a.data_root,a.phase,a.output)
