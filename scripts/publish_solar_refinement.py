"""Publish every comparator and physical-projection diagnostic after verification."""
import argparse
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rememtree.solar_refinement import nonnegative
from rememtree.utils import sha256,save_json
from audit_exchange_readout import local_path
from evaluate_exchange_pooling import rows
from run_solar_study import read,SEEDS,MODELS
from publish_exchange_feedback import bootstrap


def publish(project):
    project=Path(project).resolve(); root=project/'results/phase14'; evaluation=root/'evaluation'
    audit=read(root/'independent_verification.json')
    if not audit['passed'] or audit['new_checkpoint_evaluations']!=12 or audit['derived_comparator_records']!=36:
        raise ValueError('Complete verification required')
    report=project/'reports/solar_refinement'; assets=project/'docs/assets/phase14'
    if report.exists() or assets.exists(): raise FileExistsError('Prior publication preserved')
    report.mkdir(parents=True); assets.mkdir(parents=True)
    for name in ('aggregate.csv','per_seed.csv','comparisons.csv','complete.json','plan.json','training_audit.json','derived_comparators.json'):
        shutil.copy2(evaluation/name,report/name)
    for source,target in [('study/plan.json','training_plan.json'),('independent_verification.json','independent_verification.json')]:
        shutil.copy2(root/source,report/target)
    shutil.copytree(root/'study/selections',report/'selections')
    aggregate=rows(evaluation/'aggregate.csv'); compared=rows(evaluation/'comparisons.csv'); seed_rows=rows(evaluation/'per_seed.csv')
    lookup={(r['model'],r['variant']):r for r in aggregate}; test=read(evaluation/'plan.json'); plan=read(root/'study/plan.json')
    selected=read(root/'study/selections/own.json'); choice=selected['selected'][0]['config']
    import torch
    payload=torch.load(root/'study/training'/selected['selected'][0]['key']/'checkpoint.pt',map_location='cpu',weights_only=True)
    scaler=payload['data_manifest']['scaler']; prediction={}; error={}
    for variant in ('full','reference','instant','unprojected_full'):
        values=[]
        for seed in SEEDS:
            with np.load(evaluation/f'own/{variant}/{seed}/predictions.npz') as a:
                values.append(a['prediction']); truth=a['truth'].copy()
        prediction[('Spectrum-refined',variant)]=np.stack(values)
    for model in ('Spectrum-parent',*MODELS):
        values=[]
        for seed in SEEDS:
            entry=next(r for r in test['derived'] if r['model']==model and r['seed']==seed and r['variant']=='raw')
            with np.load(local_path(project,entry['source'])) as a: values.append(a['prediction'] if model=='Spectrum-parent' else a['y_pred'])
        prediction[(model,'raw')]=np.stack(values)
        prediction[(model,'nonnegative')]=nonnegative(prediction[(model,'raw')],scaler['mean'],scaler['std'])
    for key,value in prediction.items(): error[key]=value-truth
    files=[]
    def save(fig,name,caption):
        fig.tight_layout()
        for extension in ('png','pdf'):
            path=assets/(name+'.'+extension); fig.savefig(path,dpi=170,bbox_inches='tight')
            files.append(dict(file=path.name,sha256=sha256(path),caption=caption))
        plt.close(fig)
    own=lookup['Spectrum-refined','full']; baseline=lookup['TSMixer','nonnegative']
    models=('Spectrum-refined','Spectrum-parent',*MODELS)
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for ax,metric in zip(axes,('mse','mae')):
        x=np.arange(len(models)); raw=[float(lookup[m,'unprojected_full' if m=='Spectrum-refined' else 'raw'][metric]) for m in models]
        bounded=[float(lookup[m,'full' if m=='Spectrum-refined' else 'nonnegative'][metric]) for m in models]
        ax.bar(x-.18,raw,.36,label='Raw');ax.bar(x+.18,bounded,.36,label='Nonnegative')
        ax.set_xticks(x,models,rotation=30,ha='right');ax.set_ylabel(metric.upper());ax.legend()
    save(fig,'01_all_comparators','Three-seed means for all models, before and after the same physical-output projection.')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,metric in zip(axes,('mse','mae')):
        group=[r for r in compared if r['variant']=='nonnegative']; values=[float(r[metric+'_improvement_percent']) for r in group]
        ax.barh([r['comparator'] for r in group],values,color=['#258b79' if v>0 else '#c06944' for v in values]);ax.axvline(0,color='black',lw=.8);ax.set_xlabel(metric.upper()+' reduction (%)')
    save(fig,'02_paired_constraints','Positive values favor the selected refinement; all comparators receive the identical nonnegative constraint.')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,metric in zip(axes,('mse','mae')):
        for model,variant in [('Spectrum-refined','full'),('Spectrum-parent','nonnegative'),('TSMixer','nonnegative')]:
            group=[r for r in seed_rows if (r['model'],r['variant'])==(model,variant)]
            ax.plot(range(3),[float(r[metric]) for r in group],'o-',label=model)
        ax.set_xticks(range(3),[str(s) for s in SEEDS]);ax.set_ylabel(metric.upper());ax.legend()
    save(fig,'03_all_seeds','Individual trained seeds are retained; a mean advantage does not imply that every seed wins.')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for row in read(root/'study/selections/stage2.json')['candidates']:
        log=rows(root/'study/training'/row['key']/'train_log.csv');log=[r for r in log if r['val_mse']]
        for ax,metric in zip(axes,('mse','mae')):
            ax.plot([int(r['step']) for r in log],[float(r['val_'+metric]) for r in log],label='Candidate '+str(row['candidate']))
            ax.axhline(plan['selection_normalizers'][metric],color='gray',ls='--');ax.set_xlabel('Fine-tuning step');ax.set_ylabel('Validation '+metric.upper());ax.legend()
    save(fig,'04_validation_learning','Full-data candidate validation curves. Dashed lines are fixed, projected TSMixer validation means, not test values.')
    screen=read(root/'study/selections/stage1.json')['candidates'];fig,ax=plt.subplots(figsize=(9,4))
    ax.bar([str(r['candidate']) for r in screen],[r['score'] for r in screen]);ax.axhline(1.,color='gray',ls='--');ax.set_xlabel('Predeclared candidate ID');ax.set_ylabel('Validation minimax ratio')
    save(fig,'05_screening','All eight low-cost screening runs are shown; parents had already been trained on the complete training history.')
    fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True)
    for ax,power,metric in zip(axes,(2,1),('MSE','MAE')):
        delta=(np.abs(error['Spectrum-refined','full'])**power-np.abs(error['TSMixer','nonnegative'])**power).mean((0,1))
        ax.bar(np.arange(137),delta,color=np.where(delta<0,'#258b79','#c06944'));ax.axhline(0,color='black',lw=.7);ax.set_ylabel('Own − TSMixer '+metric)
    axes[-1].set_xlabel('Original plant column index')
    save(fig,'06_every_plant','Every plant in original column order; negative differences favor the refinement. No plant is excluded.')
    fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True);intervals=[]
    for ax,power,metric in zip(axes,(2,1),('mse','mae')):
        delta=(np.abs(error['Spectrum-refined','full'])**power-np.abs(error['TSMixer','nonnegative'])**power).mean((0,2))
        ax.plot(np.cumsum(delta)/np.arange(1,len(delta)+1));ax.axhline(0,color='black',lw=.7);ax.set_ylabel('Cumulative '+metric.upper()+' difference')
        for length in (144,288):intervals.append(dict(metric=metric,**bootstrap(delta,length,repetitions=2000)))
    axes[-1].set_xlabel('Complete chronological test origin')
    save(fig,'07_chronological_error','Cumulative paired error difference versus projected TSMixer, including every test origin.')
    save_json(report/'paired_block_diagnostics.json',dict(rows=intervals,scope='Conditional circular-block bootstrap, 144/288 origins, 2000 repetitions. Does not account for training uncertainty or repeated test development; no confirmatory significance claim.'))
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    lower=-np.asarray(scaler['mean'])/np.asarray(scaler['std']);negative=[]
    for model in models:negative.append(float((prediction[model,'unprojected_full' if model=='Spectrum-refined' else 'raw']<lower).mean()*100))
    axes[0].barh(models,negative);axes[0].set_xlabel('Raw predictions below zero physical power (%)')
    for metric in ('mse','mae'):
        reduction=[100*(float(lookup[m,'unprojected_full' if m=='Spectrum-refined' else 'raw'][metric])-float(lookup[m,'full' if m=='Spectrum-refined' else 'nonnegative'][metric]))/float(lookup[m,'unprojected_full' if m=='Spectrum-refined' else 'raw'][metric]) for m in models]
        axes[1].plot(reduction,range(len(models)),'o-',label=metric.upper())
    axes[1].set_yticks(range(len(models)),models);axes[1].set_xlabel('Projection error reduction (%)');axes[1].legend()
    save(fig,'08_physical_projection','Constraint benefit is measured for every method; it is not an architecture-exclusive advantage.')
    # Regimes use the observed target only for retrospective diagnostics, never prediction or selection.
    physical=truth*np.asarray(scaler['std'])+np.asarray(scaler['mean']);zero=np.isclose(physical,0.,atol=1e-10,rtol=0.)
    fig,axes=plt.subplots(1,2,figsize=(11,4));regimes=[]
    for ax,power,metric in zip(axes,(2,1),('MSE','MAE')):
        for i,key in enumerate([('Spectrum-refined','full'),('TSMixer','nonnegative')]):
            values=[float((np.abs(error[key])**power)[:,mask].mean()) for mask in (zero,~zero)]
            ax.bar(np.arange(2)+(i-.5)*.34,values,.34,label=key[0]);regimes.append(dict(model=key[0],metric=metric,zero_power=values[0],positive_power=values[1]))
        ax.set_xticks(range(2),['Zero target power','Positive target power']);ax.set_ylabel(metric);ax.legend()
    save(fig,'09_power_regimes','Retrospective zero/positive-power target cells; zero observations are retained throughout training and testing.')
    save_json(report/'power_regimes.json',dict(rows=regimes,zero_cells=int(zero.sum()),positive_cells=int((~zero).sum())))
    fig,axes=plt.subplots(3,1,figsize=(12,7))
    for ax,channel in zip(axes,(0,68,136)):
        ax.plot(truth[:288,channel],color='black',label='Truth')
        for key in [('Spectrum-refined','full'),('TSMixer','nonnegative')]:ax.plot(prediction[key][0,:288,channel],alpha=.8,label=key[0])
        ax.set_ylabel('Plant '+str(channel));ax.legend(loc='upper right')
    axes[-1].set_xlabel('First 288 test origins; first predeclared training seed')
    save(fig,'10_fixed_forecast_examples','First two nominal days and fixed plant indices 0, 68, 136; windows were not selected by performance.')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    variants=('full','reference','instant','unprojected_full')
    for ax,metric in zip(axes,('mse','mae')):
        ax.bar(variants,[float(lookup['Spectrum-refined',v][metric]) for v in variants]);ax.tick_params(axis='x',rotation=25);ax.set_ylabel(metric.upper())
    save(fig,'11_fixed_checkpoint_interventions','Same trained checkpoint with output projection, reference-only, current-state substitution, and projection removed. These are not independently retrained ablations.')
    fig,axes=plt.subplots(1,2,figsize=(11,4));cost=[]
    for stage in ('stage1','stage2','replicate'):
        logs=[p for p in (root/'study/training').rglob('train_log.csv') if (stage in p.parent.as_posix())]
        seconds=sum(float(rows(p)[-1]['seconds']) for p in logs);cost.append(dict(stage=stage,runs=len(logs),summed_training_seconds=seconds))
    axes[0].bar([r['stage'] for r in cost],[r['runs'] for r in cost]);axes[0].set_ylabel('Training run count')
    axes[1].bar([r['stage'] for r in cost],[r['summed_training_seconds']/60 for r in cost]);axes[1].set_ylabel('Summed logged training minutes')
    save(fig,'12_search_cost','Added fine-tuning cost only. Summed job training time is not parallel wall time, total historical compute, or deployment latency.')
    save_json(report/'search_cost.json',dict(rows=cost,scope='Added optimizer/validation intervals from train_log; excludes prior fits, process setup, archive and inference overhead.'))
    save_json(assets/'manifest.json',dict(figure_families=12,files=files))
    primary=[r for r in compared if r['variant']=='nonnegative' and r['comparator'] in MODELS];wins=[r['comparator'] for r in primary if r['both_lower']=='True']
    lines=['# Solar physical-output refinement results','',f'The selected refinement has lower three-seed mean MSE and MAE than {len(wins)} of the five equally constrained baseline configurations. Every comparator and unsuccessful screen is retained.','',
        'This is continued development on a previously observed test. The task is the single future vector at t+4, 64 input steps, all 137 plants and all 10,508 test origins. Zero-power observations remain present. Training-only standardization and the original chronological split are unchanged.','',
        '## Identical nonnegative-output constraint','', '| Model | MSE mean ± seed SD | MAE mean ± seed SD |','|---|---:|---:|']
    for model in models:
        r=lookup[model,'full' if model=='Spectrum-refined' else 'nonnegative']
        lines.append(f"| {model} | {float(r['mse']):.9f} ± {float(r['mse_sd']):.9f} | {float(r['mae']):.9f} ± {float(r['mae_sd']):.9f} |")
    lines+=['','| Comparator | MSE reduction | MAE reduction | Both lower? |','|---|---:|---:|---|']
    for r in primary:lines.append(f"| {r['comparator']} | {float(r['mse_improvement_percent']):+.4f}% | {float(r['mae_improvement_percent']):+.4f}% | {r['both_lower']} |")
    lines+=['','Positive reductions favor the refinement. Original raw comparisons and every seed are in the linked tables; the figures below show both forms.','',
        '## What changed and why','',f"Eight fine-tuning settings varied learning rate, MSE versus mixed loss, and projection. The selected setting is candidate {selected['winner']}, loss `{choice['training_loss']}`, learning rate {choice['lr']}, nonnegative output `{choice['nonnegative_output']}`. All runs start from the matching original Solar checkpoint; only existing encoder/readout parameters train. Reference weights, tree, contextual preprocessing and memory-update rates remain fixed. AdamW is restarted. No test label enters training or selection.", '',
        'Validation selection uses the worse of MSE and MAE ratios to fixed projected TSMixer validation means. Stage one uses 25% of training origins for 256 steps; its parent was already trained on all origins. The two best distinct loss/constraint families run 1,200 full-data steps, then the winner is repeated for the other two seeds. Step-zero checkpoints remain eligible. All twelve optimizer runs and all checkpoint decisions are retained.','',
        'For standardized prediction z, training mean m and positive standard deviation s, zero physical power corresponds to −m/s. The output is max(z, −m/s) independently for each channel. If the true physical power y is nonnegative, projecting a negative prediction to zero weakly reduces both its absolute and squared error; nonnegative predictions are unchanged. This pointwise fact applies to every predictor, so the same projection is applied to all baselines. It does not establish a model-specific superiority theorem.','',
        'Twelve new checkpoint tests (four interventions, three seeds) were independently recomputed and freshly reloaded. Thirty-six comparator records are raw/projected transformations of the exact frozen original Solar test arrays, not new baseline training or inference. Total search budgets differ: the own method received these additional twelve fine-tuning runs. These comparisons do not establish significance, a universal SOTA claim, or a resource saving.','',
        '## Reproduction and evidence','',
        'Use [SOLAR_REFINEMENT_REPRODUCTION.md](SOLAR_REFINEMENT_REPRODUCTION.md), the [frozen protocol](SOLAR_REFINEMENT_PROTOCOL.md), and [all result tables](../reports/solar_refinement). The [original study](SOLAR_RESULTS.md) remains unchanged. Full retention and fixed timescales remain in use; this experiment is not a sparse-controller evaluation.','']
    for item in files:
        if item['file'].endswith('.png'):lines += [f"![{item['caption']}](assets/phase14/{item['file']})",'',item['caption'],'']
    target=project/'docs/SOLAR_REFINEMENT_RESULTS.md';target.write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    save_json(report/'publication.json',dict(passed=True,training_jobs=12,new_checkpoint_evaluations=12,derived_comparator_records=36,primary_baselines_both_lower=wins,figure_families=12,report_sha256=sha256(target),producer_sha256=sha256(__file__)))
    print(dict(published=str(target),both_lower=wins),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');a=p.parse_args();publish(a.project)
