"""Six predeclared refinement figures; validation-only mode never reads test results.

Run from the project root. Output must be new or empty; partial figures are never
silently overwritten. Cross-machine audits use REMEMTREE_ARTIFACT_PATH_MAP.
The plots make no SOTA/significance claim and never select a method using test.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import tempfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_representation_study as study
from select_representation import aggregate_candidates, REPORT_FILES
from run_suite import read_json, validate_training
from verify_artifacts import verify_evaluation
from rememtree.artifact_paths import load_path_map
from rememtree.utils import sha256, save_json

PRIMARY=('Control/full_retain','Refined/full_retain','DLinear','PatchTST',
         'iTransformer','TSMixer','TimeMixer','Control/persistence_raw','Chronos2ZS_native_raw512')
DISPLAY=('Control/full','Refined/full','DLinear','PatchTST','iTransformer',
         'TSMixer','TimeMixer','Raw persistence','Chronos-2 native512')
SEEDS=(20261127,20261128,20261129)
POLICIES=('full_retain','adaptive','uniform_4','uniform_16')
FIGURES={'R01':'All twenty validation candidates: MSE and control ratio',
         'R02':'Per-task validation improvement of all four candidates',
         'R03':'Fixed-order confirmation MSE and MAE; sample seed SD',
         'R04':'Within-checkpoint execution error versus charged resource cost',
         'R05':'Complete validation learning curves for seven models and four LRs',
         'R06':'All-variable standardized MAE profiles in fixed model order'}


def require(condition,message):
    if not condition: raise ValueError(message)


def checked_file(path,digest,inputs):
    path=Path(path)
    actual=sha256(path)
    require(actual==digest,f'Artifact hash mismatch: {path}')
    inputs[str(path.resolve())]=actual
    return path


def load_studies(root,mapping,inputs):
    global_path=Path(root)/'global_selection.json'
    choice=read_json(global_path)
    inputs[str(global_path.resolve())]=sha256(global_path)
    require(choice.get('status')=='complete' and choice.get('training_jobs_verified')==20,
            'All twenty development training jobs must be complete')
    require(choice.get('datasets')==list(study.DATASETS) and choice.get('test_predictions_performed') is False
            and choice.get('source_test_metrics_read') is False,'Wrong development scope')
    selections=[]
    for reference in choice['study_evidence']:
        dataset=reference['dataset']; local=mapping.resolve(reference['study_root']).path
        require(set(reference['artifacts_sha256'])=={*REPORT_FILES,f'{dataset}/selection.json'},'Incomplete study hash coverage')
        for name,digest in reference['artifacts_sha256'].items(): checked_file(local/name,digest,inputs)
        design=read_json(local/'study_design.json')
        require(design['source_hashes']==choice['source_hashes'],'Study implementation identities differ')
        selected=read_json(local/dataset/'selection.json')
        require(len(design['tasks'])==1 and design['tasks'][0]['dataset']==dataset,'Unexpected study task')
        for candidate,row in zip(design['tasks'][0]['candidates'],selected['candidates'],strict=True):
            folder=study.candidate_folder(local,design['tasks'][0],candidate)
            evidence=study._validate_candidate(folder,design['tasks'][0],candidate)
            require(evidence['checkpoint_sha256']==row['checkpoint_sha256'] and
                    evidence['summary']['best_val_selection_mse']==row['validation_mse'],
                    'Study score/checkpoint binding differs')
            for name,key in [('checkpoint.pt','checkpoint_sha256'),('config.json','config_sha256'),
                             ('training_summary.json','training_summary_sha256')]:
                checked_file(folder/name,row[key],inputs)
        selections.append(selected)
    summaries,winner,rows=aggregate_candidates(selections)
    require(summaries==choice['candidate_summaries'] and winner==choice['winner']
            and rows==choice['candidate_evidence'],'Global selection cannot be reconstructed')
    return pd.DataFrame(rows),choice


def completion_audit(root,complete,mapping,inputs):
    path=checked_file(Path(root)/'artifact_verification.json',complete['artifact_verification_sha256'],inputs)
    audit=read_json(path)
    require(audit.get('passed') is True and audit.get('count')==52 and len(audit.get('checked',[]))==52,
            'Completed artifact audit must cover all 52 evaluations')
    records={mapping.resolve(row['metrics']).path.resolve():row for row in audit['checked']}
    require(len(records)==52,'Completed artifact audit contains duplicate evaluation paths')
    return records


def verify_cost_scope(root,complete):
    """Rebuild actual ledgers; temporary reports cannot overwrite sealed reports."""
    from run_confirmation_evaluation import execution_report
    require(complete.get('execution_cost_pairs')==18 and complete.get('execution_cost_complete_groups')==6,
            'Completed confirmation must declare 18 cost pairs and six complete groups')
    with tempfile.TemporaryDirectory(prefix='rememtree_plot_cost_audit_') as temporary:
        report=execution_report(root,Path(temporary))
        require(report.get('pair_rows')==18 and report.get('matched_pair_rows')==18
                and report.get('complete_groups')==6,'Actual cost ledgers are incomplete')


def load_confirmation(root,choice,mapping,inputs):
    root=Path(root); freeze_path=root/'pretest_freeze.json'
    freeze=read_json(freeze_path); complete=read_json(root/'confirmation_complete.json')
    checked_file(freeze_path,complete['pretest_freeze_sha256'],inputs)
    inputs[str((root/'confirmation_complete.json').resolve())]=sha256(root/'confirmation_complete.json')
    require(complete.get('status')=='complete' and complete.get('evaluations')==52 and
            complete.get('training_jobs_verified')==42,'Require complete 52-record, 42-training-job confirmation')
    require(freeze.get('expected_test_evaluation_count')==52 and len(freeze['expected_test_evaluations'])==52,
            'Expected confirmation scope is exactly 52 records')
    require(len(freeze['training_jobs'])==42 and freeze.get('training_job_count')==42,'Incomplete frozen training scope')
    sealed_audit=completion_audit(root,complete,mapping,inputs)
    global_path=mapping.resolve(freeze['mechanism_selection']['path']).path
    checked_file(global_path,freeze['mechanism_selection']['sha256'],inputs)
    require(read_json(global_path)==choice,'Confirmation used a different global validation choice')
    project=Path(__file__).resolve().parents[1]
    for name,digest in freeze['source_files_sha256'].items(): checked_file(project/name,digest,inputs)
    for job in freeze['training_jobs']:
        folder=mapping.resolve(job['folder']).path
        for name,digest in job['files_sha256'].items(): checked_file(folder/name,digest,inputs)
        evidence=validate_training(folder,model=job['model'])
        require(evidence['summary']['total_steps']==1000,'Incomplete confirmation training budget')
    expected={mapping.resolve(row['path']).path.resolve() for row in freeze['expected_test_evaluations']}
    require({p.resolve() for p in root.rglob('metrics.json')}==expected,'Missing or extra confirmation metrics')
    require(set(sealed_audit)==expected,'Completed audit differs from frozen evaluation coverage')
    metrics=[]
    for row in freeze['expected_test_evaluations']:
        path=mapping.resolve(row['path']).path
        audited=verify_evaluation(path,{k:v for k,v in row.items() if k!='path'},path_map=mapping)
        require(audited['source_targets_verified'],'Source targets must be verified before plotting')
        for field in ('metrics_sha256','predictions_sha256','reload_sha256','checkpoint_sha256',
                      'truth_sha256','origin_sha256','predictions_checked','reload_verified_on','source_targets_verified'):
            require(audited[field]==sealed_audit[path.resolve()].get(field),
                    f'Evaluation changed since completion audit: {field}: {path}')
        metric=read_json(path); metric['_path']=str(path)
        metrics.append(metric)
        for name in ('metrics.json','predictions.npz','data_manifest.json'):
            item=path.parent/name; inputs[str(item.resolve())]=sha256(item)
        inputs[str(Path(audited['reload_path']).resolve())]=audited['reload_sha256']
    # Missing/null costs, zero substituted for a real bill, changed prices, or
    # incomplete seed pairs are rejected before any figure is created.
    verify_cost_scope(root,complete)
    return metrics,freeze


def primary_groups(metrics):
    groups=[]
    for label in PRIMARY:
        rows=sorted((r for r in metrics if r['model']==label),key=lambda r:r['seed'])
        seeds=[r['seed'] for r in rows]
        require(seeds==([SEEDS[0]] if label==PRIMARY[-1] else list(SEEDS)),f'Incomplete/duplicate primary method: {label}')
        groups.append(rows)
    return groups


def save_figure(fig,key,output,artifacts):
    fig.text(.5,.005,'Predeclared order; no test selection. No SOTA or statistical-significance claim.',
             ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.025,1,1))
    for ext in ('png','pdf'):
        path=output/f'{key}.{ext}'
        fig.savefig(path,dpi=220,bbox_inches='tight')
        artifacts[path.name]=sha256(path)
    plt.close(fig)


def annotation_color(image,value):
    red,green,blue,_=image.cmap(image.norm(value))
    return 'black' if .2126*red+.7152*green+.0722*blue>.5 else 'white'


def plot_validation(frame,output,artifacts):
    matrix=np.array([[frame[(frame.dataset==d)&(frame.candidate_index==i)].iloc[0].validation_mse
                      for i in range(4)] for d in study.DATASETS])
    ratios=matrix/matrix[:,[0]]
    labels=['legacy/shared','unit_norm/shared','legacy/directional','unit_norm/directional']
    fig,ax=plt.subplots(figsize=(11,5))
    image=ax.imshow(ratios,cmap='viridis_r',aspect='auto')
    for y in range(5):
        for x in range(4): ax.text(x,y,f'{matrix[y,x]:.4g}\n{ratios[y,x]:.3f}x',ha='center',va='center',fontsize=9,color=annotation_color(image,ratios[y,x]))
    ax.set(xticks=range(4),xticklabels=labels,yticks=range(5),yticklabels=study.DATASETS,
           title='R01 | Validation only: MSE (top) and ratio to control (bottom)')
    fig.colorbar(image,ax=ax,label='Validation MSE / same-task control MSE')
    save_figure(fig,'R01',output,artifacts)
    fig,ax=plt.subplots(figsize=(11,5)); x=np.arange(5)
    for i,label in enumerate(labels): ax.bar(x+(i-1.5)*.2,100*(1-ratios[:,i]),width=.2,label=label)
    ax.axhline(0,color='black',linewidth=.8)
    ax.set(xticks=x,xticklabels=study.DATASETS,ylabel='Validation MSE reduction versus control (%)',
           title='R02 | Validation only: all candidates, including regressions')
    ax.legend(fontsize=8,ncol=2)
    save_figure(fig,'R02',output,artifacts)


def plot_confirmation(metrics,freeze,mapping,output,artifacts):
    groups=primary_groups(metrics)
    fig,axes=plt.subplots(1,2,figsize=(14,6))
    for ax,field in zip(axes,('mse','mae')):
        means=[]; deviations=[]
        for i,rows in enumerate(groups):
            values=np.array([r[field] for r in rows]); means.append(values.mean())
            if i==7: require(np.all(values==values[0]),'Raw persistence repetitions differ')
            deviations.append(values.std(ddof=1) if i<7 else 0.)
        ax.bar(range(9),means)
        # No zero-length SD marker/cap for the deterministic rule or n=1 model.
        ax.errorbar(range(7),means[:7],yerr=deviations[:7],fmt='none',ecolor='black',capsize=3)
        ax.set(xticks=range(9),xticklabels=DISPLAY,ylabel=f'Train-standardized {field.upper()}',
               title=f'R03 | Test {field.upper()}: mean + sample seed SD')
        ax.tick_params(axis='x',rotation=65)
    fig.suptitle('Seven supervised methods: n=3 seeds; persistence: one deterministic rule; Chronos: one zero-shot run')
    save_figure(fig,'R03',output,artifacts)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,family in zip(axes,('Control','Refined')):
        reference={r['seed']:r['checkpoint_sha256'] for r in metrics if r['model']==family+'/full_retain'}
        for policy in POLICIES:
            rows=sorted((r for r in metrics if r['model']==family+'/'+policy),key=lambda r:r['seed'])
            require([r['seed'] for r in rows]==list(SEEDS),'Incomplete execution policy')
            require(all(r['checkpoint_sha256']==reference[r['seed']] for r in rows),'Execution policies changed frozen weights')
            xs=np.array([r['resource_cost']/r['n_origins'] for r in rows]); ys=np.array([r['mse'] for r in rows])
            ax.errorbar(xs.mean(),ys.mean(),xerr=xs.std(ddof=1),yerr=ys.std(ddof=1),fmt='o',capsize=3,label=policy)
        ax.set(xlabel='Total charged resource cost / forecast origin',ylabel='Test standardized MSE',
               title=f'R04 | {family}: same checkpoint within each seed')
        ax.legend(fontsize=8)
    save_figure(fig,'R04',output,artifacts)
    fig,axes=plt.subplots(2,4,figsize=(16,8)); models=[('control','ReMemTree'),('refined','ReMemTree')]+[('baselines',m) for m in PRIMARY[2:7]]
    for ax,(suite,model) in zip(axes.flat,models):
        jobs=sorted((j for j in freeze['training_jobs'] if j['suite']==suite and j['model']==model and j['trial_index'] is not None),key=lambda j:j['trial_index'])
        require([j['trial_index'] for j in jobs]==list(range(4)),'Missing LR learning curve')
        for job in jobs:
            folder=mapping.resolve(job['folder']).path
            log=pd.read_csv(folder/'train_log.csv'); cfg=read_json(folder/'config.json')
            valid=log.dropna(subset=['val_selection_mse'])
            ax.plot(valid.step,valid.val_selection_mse,label=f"lr={cfg['lr']:g}")
        ax.set(title=f'{suite}/{model}',xlabel='Optimization step',ylabel='Unclipped validation MSE')
        ax.legend(fontsize=7)
    axes.flat[-1].axis('off'); fig.suptitle('R05 | All four learning rates; every scheduled validation point; first seed only')
    save_figure(fig,'R05',output,artifacts)
    profiles=[]; reference=None; columns=None
    for rows in groups:
        values=[]
        for row in rows:
            with np.load(Path(row['_path']).parent/'predictions.npz',allow_pickle=False) as data:
                identity=(data['origin'],data['target_index'],data['y_true'])
                if reference is None: reference=tuple(a.copy() for a in identity); columns=row['column_order']
                require(row['column_order']==columns and all(np.array_equal(a,b) for a,b in zip(identity,reference)),
                        'Per-variable plot requires identical origins, targets and column order')
                values.append(np.abs(data['y_pred']-data['y_true']).mean(axis=0))
        profiles.append(np.mean(values,axis=0))
    fig,ax=plt.subplots(figsize=(10,7)); data=np.array(profiles)
    image=ax.imshow(data,aspect='auto',cmap='magma_r')
    for y in range(9):
        for x in range(len(columns)): ax.text(x,y,f'{data[y,x]:.3f}',ha='center',va='center',fontsize=8,color=annotation_color(image,data[y,x]))
    ax.set(xticks=range(len(columns)),xticklabels=columns,yticks=range(9),yticklabels=DISPLAY,
           title='R06 | Every variable: standardized test MAE, averaged over declared runs')
    fig.colorbar(image,ax=ax,label='MAE'); save_figure(fig,'R06',output,artifacts)


def run(results,studies,output,validation_only=False):
    output=Path(output)
    require(not output.exists() or not any(output.iterdir()),'Output must be new/empty; preserve earlier/partial figures')
    mapping=load_path_map(); inputs={}
    frame,choice=load_studies(studies,mapping,inputs)
    metrics,freeze=(None,None) if validation_only else load_confirmation(results,choice,mapping,inputs)
    output.mkdir(parents=True,exist_ok=True); artifacts={}
    plot_validation(frame,output,artifacts)
    if not validation_only: plot_confirmation(metrics,freeze,mapping,output,artifacts)
    # Recheck every consumed evidence file before sealing the figure manifest.
    for path,digest in inputs.items(): require(sha256(path)==digest,f'Input changed during plotting: {path}')
    manifest={'schema_version':1,'status':'complete','validation_only':validation_only,
              'test_records_verified':0 if validation_only else len(metrics),'development_candidates':20,
              'execution_cost_pairs_reverified':0 if validation_only else 18,
              'execution_cost_complete_groups_reverified':0 if validation_only else 6,
              'figure_types':{k:v for k,v in FIGURES.items() if not validation_only or k in ('R01','R02')},
              'primary_fixed_order':list(PRIMARY),'global_selection_sha256':sha256(Path(studies)/'global_selection.json'),
              'script_sha256':sha256(Path(__file__)),'input_sha256':inputs,'artifacts_sha256':artifacts,
              'scope':'Validation development is exploratory. Confirmation is one ETTh2 task. Seed SD is not a confidence interval; persistence and foundation have no replicate SD. No test selection, SOTA claim or significance claim.',
              'foundation_caveat':'Native raw512 is external-pretrained zero-shot, different context/pretraining budget; training overlap unknown.',
              'cost_caveat':'R04 uses recorded declared resource costs, including initialization and cleanup; not physical FLOPs/RAM, and no cross-family bounded objective comparison.'}
    save_json(output/'manifest.json',manifest)
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',default='results/confirmation')
    parser.add_argument('--studies',default='results/representation_study')
    parser.add_argument('--output',default='figures/refinement')
    parser.add_argument('--validation-only',action='store_true')
    args=parser.parse_args()
    report=run(args.results,args.studies,args.output,args.validation_only)
    print(json.dumps({'status':report['status'],'figures':list(report['figure_types']),'test_records_verified':report['test_records_verified']}))
