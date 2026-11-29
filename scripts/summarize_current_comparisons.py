"""Recompute the explicitly scoped six-task, five-baseline mean comparison."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def summarize(project):
    project=Path(project).resolve()
    names=('weather_clean','etth1','etth2','ecb_fx8','exchange_rate','solar_energy')
    models=('DLinear','PatchTST','iTransformer','TSMixer','TimeMixer')
    paths=('reports/fidelity_results/aggregate.csv','reports/fidelity_results/comparisons.csv',
           'reports/exchange_feedback_phase15/aggregate.csv','reports/solar_refinement/aggregate.csv')
    tables=[]
    for name in paths:
        with (project/name).open(newline='',encoding='utf-8') as f: tables.append(list(csv.DictReader(f)))
    historic,compared,exchange,solar=tables
    output=project/'reports/current_comparison_audit.json'; csv_path=project/'reports/current_comparisons.csv'
    if output.exists() or csv_path.exists(): raise FileExistsError('Existing summary evidence preserved')
    actual=[]
    for dataset in names:
        if dataset=='solar_energy': own=next(r for r in solar if (r['model'],r['variant'])==('Spectrum-refined','full'))
        elif dataset=='exchange_rate': own=next(r for r in exchange if r['variant']=='full')
        else: own=next(r for r in historic if r['dataset']==dataset and r['model']=='full')
        for model in models:
            if dataset=='solar_energy':
                comparator=next(r for r in solar if (r['model'],r['variant'])==(model,'nonnegative'))
                baseline={k:float(comparator[k]) for k in ('mse','mae')}; scope='Frozen Solar baseline with identical nonnegative projection'
            else:
                matches=[r for r in compared if r['dataset']==dataset and r['comparator']==model]
                if len(matches)!=1: raise ValueError('Historical baseline identity differs')
                comparator=matches[0]; baseline={k:float(comparator['previous_'+k]) for k in ('mse','mae')}
                scope='Frozen official baseline from historical phase '+comparator['historical_phase']
                if dataset!='exchange_rate' and any(float(own[k])!=float(comparator['new_'+k]) for k in ('mse','mae')):
                    raise ValueError('Historical own-model means differ')
            row=dict(dataset=dataset,comparator=model,scope=scope)
            for k in ('mse','mae'):
                value=float(own[k]); reference=baseline[k]
                if not math.isfinite(value) or not math.isfinite(reference) or value<0 or reference<=0: raise ValueError('Invalid metric')
                row['own_'+k]=value;row['comparator_'+k]=reference;row[k+'_reduction_percent']=100*(reference-value)/reference
            row['both_lower']=row['own_mse']<row['comparator_mse'] and row['own_mae']<row['comparator_mae'];actual.append(row)
    if len(actual)!=30 or len({(r['dataset'],r['comparator']) for r in actual})!=30: raise ValueError('Comparison matrix incomplete')
    with csv_path.open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(actual[0]),lineterminator='\n');writer.writeheader();writer.writerows(actual)
    digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    result=dict(passed=True,datasets=list(names),baselines=list(models),comparisons=30,metric_comparisons=60,
        both_lower_count=sum(r['both_lower'] for r in actual),all_current_mean_comparisons_lower=all(r['both_lower'] for r in actual),
        task='Single vector at t+4; three-seed means, full chronological test origins; task-specific documented extensions',
        scope='Current named tasks and frozen configured baselines only. Not all historical tasks, seeds, channels, horizons or original-paper protocols; not a SOTA percentage or significance claim. Tests previously observed; tuning budgets differ.',
        source_sha256={name:digest(project/name) for name in paths},table_sha256=digest(csv_path),producer_sha256=digest(__file__))
    with output.open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,indent=2)
    print({k:v for k,v in result.items() if k!='source_sha256'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',default='.');a=p.parse_args();summarize(a.project)
