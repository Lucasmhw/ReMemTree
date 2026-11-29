"""Thirteen reproducible figure families for completed phase-five results."""
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from rememtree.utils import save_json,sha256
from verify_context_artifacts import relocate

DATASETS=['illness','weather_clean','etth1','exchange_rate']
LABELS={'illness':'ILI','weather_clean':'Weather (clean)','etth1':'ETTh1','exchange_rate':'Exchange Rate'}
MODELS=['full','PatchTST','TimeMixer','DLinear','iTransformer','TSMixer']
COLORS={'full':'#12617a','PatchTST':'#de763d','TimeMixer':'#945caa','DLinear':'#548c51','iTransformer':'#b9a744','TSMixer':'#788795',
        'reference':'#a9b7bd','stateless':'#d7ae88'}

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def label(model):return 'ReMemTree-Context' if model=='full' else model

def make_plots(evaluation,study,output,path_map=None):
    evaluation,study,output=map(Path,[evaluation,study,output]);output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):raise FileExistsError('Fresh figure output required')
    complete=read(evaluation/'complete.json');plan=read(evaluation/'plan.json')
    if complete['completed']!=96 or complete['plan_sha256']!=sha256(evaluation/'plan.json'):raise ValueError('Incomplete evaluation')
    rows=[read(evaluation/'predictions'/e['output_key']/'metrics.json') for e in plan['entries']]
    aggregate=read(evaluation/'aggregate.json');comparison=read(evaluation/'comparisons.json')
    lookup={(r['dataset'],r['model']):r for r in aggregate}
    predictions={}
    for entry in plan['entries']:
        path=evaluation/'predictions'/entry['output_key']/'predictions.npz'
        with np.load(path) as a:predictions[(entry['dataset'],entry['variant'],entry['seed'])]=(a['prediction'],a['truth'])
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130,'savefig.dpi':180})
    manifest=[]
    def save(fig,name,caption):
        fig.suptitle(caption,fontsize=12)
        fig.tight_layout(rect=(0,0,1,.96))
        for ext in ['png','pdf']:
            path=output/f'{name}.{ext}';fig.savefig(path,bbox_inches='tight')
            manifest.append({'path':path.name,'sha256':sha256(path),'caption':caption})
        plt.close(fig)
    def errors(ds,model,kind):
        arrays=[predictions[(ds,model,s)] for s in [20261130,20261201,20261202]]
        return np.mean([np.mean((p-y)**2 if kind=='mse' else np.abs(p-y),axis=1) for p,y in arrays],axis=0)

    fig,axes=plt.subplots(4,2,figsize=(11,12))
    for i,ds in enumerate(DATASETS):
        for j,metric in enumerate(['mse','mae']):
            ax=axes[i,j];values=[lookup[ds,m][metric] for m in MODELS];std=[lookup[ds,m][metric+'_std'] for m in MODELS]
            ax.bar(range(6),values,yerr=std,color=[COLORS[m] for m in MODELS],capsize=3)
            ax.set_xticks(range(6),[label(m) for m in MODELS],rotation=35,ha='right');ax.set_title(LABELS[ds]+' / '+metric.upper())
    save(fig,'01_metric_comparison','Test error: mean and sample SD across three seeds (lower is better)')

    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,metric in zip(axes,['mse','mae']):
        values=np.array([[next(r for r in comparison if r['dataset']==ds and r['baseline']==m)[metric+'_improvement_percent'] for m in MODELS[1:]] for ds in DATASETS])
        limit=max(1.,float(np.max(np.abs(values))));im=ax.imshow(values,cmap='RdBu',vmin=-limit,vmax=limit)
        ax.set_xticks(range(5),MODELS[1:],rotation=25,ha='right');ax.set_yticks(range(4),[LABELS[d] for d in DATASETS]);ax.set_title(metric.upper())
        for i in range(4):
            for j in range(5):ax.text(j,i,f'{values[i,j]:+.1f}%',ha='center',va='center',color='white' if abs(values[i,j])>.6*limit else 'black')
        fig.colorbar(im,ax=ax,shrink=.7)
    save(fig,'02_baseline_improvement','Relative error reduction vs each baseline; positive favors ReMemTree-Context')

    fig,axes=plt.subplots(4,2,figsize=(11,11))
    for i,ds in enumerate(DATASETS):
        for j,metric in enumerate(['mse','mae']):
            ax=axes[i,j]
            for k,m in enumerate(MODELS):
                chosen=[r['metrics'][metric] for r in rows if r['entry']['dataset']==ds and r['entry']['variant']==m]
                ax.scatter(k+np.array([-.12,0,.12]),chosen,color=COLORS[m],s=25)
            ax.set_xticks(range(6),[label(m) for m in MODELS],rotation=35,ha='right');ax.set_title(LABELS[ds]+' / '+metric.upper())
    save(fig,'03_seed_variability','Every predeclared seed; no seed is removed')

    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for ax,ds in zip(axes.flat,DATASETS):
        selected=read(study/'selection'/f'own_{ds}.json')
        groups={}
        for r in selected['candidates']:
            v=r['summary']['validation'];key=(round(v['mse'],12),round(v['mae'],12))
            groups.setdefault(key,[]).append(str(r['candidate']))
        for point,names in groups.items():
            ax.scatter(*point,c=COLORS['full'])
            ax.annotate(', '.join(names),point,xytext=(6,-12 if '1' in names else 6),
                textcoords='offset points',fontsize=8,
                arrowprops={'arrowstyle':'-','lw':.4,'color':'gray'})
        win=selected['selected'][0]['summary']['validation'];ax.scatter(win['mse'],win['mae'],s=130,facecolors='none',edgecolors='black')
        ax.set_xlabel('Validation MSE');ax.set_ylabel('Validation MAE');ax.set_title(LABELS[ds])
        ax.margins(x=.1,y=.15);ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.ticklabel_format(axis='x',style='sci',scilimits=(-2,2),useOffset=False)
    save(fig,'04_candidate_tradeoffs','Eight neural candidates; circle marks the validation-selected first seed')

    fig,axes=plt.subplots(4,2,figsize=(11,10))
    for i,ds in enumerate(DATASETS):
        selected=read(study/'selection'/f'own_{ds}.json')
        for seed_index,item in enumerate(selected['selected']):
            with (study/'training'/item['key']/'train_log.csv').open(newline='') as handle:logs=list(csv.DictReader(handle))
            logs=[r for r in logs if r.get('val_selection_score')]
            for j,metric in enumerate(['mse','mae']):
                axes[i,j].plot([int(r['step']) for r in logs],[float(r['val_standardized_'+metric]) for r in logs],label=str(item['seed']))
                axes[i,j].set_title(LABELS[ds]+' / validation '+metric.upper());axes[i,j].set_xlabel('Optimizer step')
        axes[i,0].legend(fontsize=7)
    save(fig,'05_learning_curves','Validation histories of the selected configuration, including reference-only step zero')

    fig,axes=plt.subplots(4,2,figsize=(12,12))
    for i,ds in enumerate(DATASETS):
        for j,metric in enumerate(['mse','mae']):
            ax=axes[i,j];base=[]
            for m in ['full','PatchTST','TimeMixer']:
                base.append(np.mean([r['per_channel_'+metric] for r in rows if r['entry']['dataset']==ds and r['entry']['variant']==m],axis=0))
            for k,m in enumerate(['PatchTST','TimeMixer']):
                delta=base[k+1]-base[0];ax.bar(np.arange(len(delta))+(k-.5)*.35,delta,width=.35,color=COLORS[m],label=m)
            ax.axhline(0,color='black',lw=.6);ax.set_title(LABELS[ds]+' / '+metric.upper()+' reduction');ax.set_xlabel('Channel index in saved manifest')
        axes[i,0].legend(fontsize=7)
    save(fig,'06_channel_differences','Per-channel baseline error minus full-model error; positive favors full model')

    fig,axes=plt.subplots(4,2,figsize=(12,10))
    for i,ds in enumerate(DATASETS):
        for j,metric in enumerate(['mse','mae']):
            for m in ['full','PatchTST','TimeMixer']:
                e=errors(ds,m,metric);window=min(64,max(1,len(e)//10));smooth=np.convolve(e,np.ones(window)/window,'valid')
                axes[i,j].plot(np.arange(len(smooth))+window-1,smooth,color=COLORS[m],label=label(m))
            axes[i,j].set_title(LABELS[ds]+' / rolling '+metric.upper());axes[i,j].set_xlabel('Test origin index')
        axes[i,0].legend(fontsize=7)
    save(fig,'07_error_over_time','Chronological error, averaged across seeds and trailing windows')

    fig,axes=plt.subplots(4,1,figsize=(12,10))
    for ax,ds in zip(axes,DATASETS):
        _,truth=predictions[ds,'full',20261130];n=min(200,len(truth));ax.plot(truth[:n,0],color='black',label='Observed target',lw=1.5)
        for m in ['full','PatchTST','TimeMixer']:
            p,_=predictions[ds,m,20261130];ax.plot(p[:n,0],label=label(m),color=COLORS[m],alpha=.8)
        ax.set_title(LABELS[ds]+' / first channel, first test origins, fixed first seed');ax.set_ylabel('Train-standardized value')
    axes[0].legend(ncol=4,fontsize=8)
    save(fig,'08_forecast_examples','Fixed examples: no channel, period or seed chosen by test performance')

    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,metric in zip(axes,['mse','mae']):
        values=np.array([[100*(1-lookup[ds,'full'][metric]/lookup[ds,m][metric]) for m in ['reference','stateless']] for ds in DATASETS])
        limit=max(1.,float(np.max(abs(values))));im=ax.imshow(values,cmap='RdBu',vmin=-limit,vmax=limit,aspect='auto')
        ax.set_xticks([0,1],['Reference\nonly','Reset state\nat each origin']);ax.set_yticks(range(4),[LABELS[d] for d in DATASETS]);ax.set_title(metric.upper())
        for i in range(4):
            for j in range(2):ax.text(j,i,f'{values[i,j]:+.2f}%',ha='center',va='center',color='white' if abs(values[i,j])>.6*limit else 'black')
        fig.colorbar(im,ax=ax,shrink=.7)
    save(fig,'09_memory_ablation','Full model error reduction vs same-checkpoint ablations; negative results retained')

    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for ax,ds in zip(axes.flat,DATASETS):
        own=read(study/'selection'/f'own_{ds}.json');scores=[r['score'] for r in own['candidates']]
        ax.plot(np.arange(1,9),np.minimum.accumulate(scores),marker='o',color=COLORS['full'])
        ax.scatter(np.arange(1,9),scores,color='gray',s=15);ax.set_title(LABELS[ds]);ax.set_xlabel('Neural candidate order');ax.set_ylabel('Validation minimax score')
    save(fig,'10_search_progress','Recorded candidate budget and best-so-far validation score (lower is better)')

    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ax,ds in zip(axes.flat,DATASETS):
        selected=read(study/'selection'/f'own_{ds}.json');ref=read(study/'plan.json')['tasks'][ds]['references'][0]
        probe=read(relocate(ref['probe_root'],path_map or {})/'complete.json');values=np.array([r['score'] for r in probe['candidates']]).reshape(4,9)
        im=ax.imshow(values,aspect='auto',cmap='viridis_r');ax.set_yticks(range(4),['identity','last','mean','revin']);ax.set_xticks(range(9),['F/.1','F/10','F/1k','D/.1','D/10','D/1k','H/.1','H/10','H/1k'],rotation=35,ha='right')
        ax.set_title(LABELS[ds]+f" / reference lookback {ref['lookback']}");fig.colorbar(im,ax=ax,shrink=.7)
    save(fig,'11_reference_diagnostic','Validation grid: F=full MSE, D=diagonal MSE, H=diagonal Huber; suffix=ridge')

    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ax,ds in zip(axes.flat,DATASETS):
        for m in MODELS:
            r=lookup[ds,m];ax.errorbar(r['mse'],r['mae'],xerr=r['mse_std'],yerr=r['mae_std'],fmt='o',color=COLORS[m],label=label(m),capsize=2)
        ax.set_title(LABELS[ds]);ax.set_xlabel('Test MSE');ax.set_ylabel('Test MAE')
    axes[0,0].legend(fontsize=7)
    save(fig,'12_joint_metrics','MSE/MAE tradeoff with three-seed sample SD; lower-left is better')
    recovery=read(study.parent/'recovery/complete.json')
    if not recovery['passed'] or recovery['count']!=540:raise ValueError('Incomplete recovery checks')
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for ax,ds in zip(axes.flat,DATASETS):
        lengths=[8,16,32,64,128]
        for key,title,color in [('prediction_error_l2_std','Observed difference',COLORS['full']),('bound_l2_std','Mathematical upper bound','#de763d')]:
            values=[max(r[key] for r in recovery['checks'] if r['dataset']==ds and r['requested_updates']==k) for k in lengths]
            ax.plot(lengths,np.maximum(values,1e-16),marker='o',label=title,color=color)
        ax.set_yscale('log');ax.set_title(LABELS[ds]);ax.set_xlabel('Requested suffix updates');ax.set_ylabel('L2 forecast difference / bound')
        ax.legend(fontsize=7)
    save(fig,'13_replay_sensitivity','Validation replay checks: maxima across seeds/origins; exact zeros shown at 1e-16')
    save_json(output/'manifest.json',{'figures':manifest,'source_sha256':sha256(__file__),
        'evaluation_plan_sha256':sha256(evaluation/'plan.json'),'scope':'Descriptive development results, not theorem proofs'})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--evaluation',required=True);parser.add_argument('--study',required=True);parser.add_argument('--output',required=True);parser.add_argument('--path-map')
    args=parser.parse_args();make_plots(args.evaluation,args.study,args.output,read(args.path_map) if args.path_map else None)
