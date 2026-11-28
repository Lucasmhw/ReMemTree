"""Fixed six-task comparison: 54 new runs, 90 supervised baselines, 6 native Chronos.

Read-only source audit. No search across result folders, no test-based protocol
selection, no cross-model bounded-objective ranking. All six tests were already
used in development: this report is exploratory, not independent confirmation.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_dataset_evaluation as stage
from run_suite import read_json
from summarize_results import comparison_identity
from verify_artifacts import verify_evaluation
from rememtree.artifact_paths import load_path_map
from rememtree.utils import save_json,sha256

DATASETS=stage.DATASETS
SEEDS=stage.SEEDS
BASELINES=('DLinear','PatchTST','iTransformer','TSMixer','TimeMixer')
NEW_METHODS=tuple(stage.PREFIX+v for v in stage.VARIANTS)
FOUNDATION='Chronos2ZS_native_raw512'
ORDER=(*NEW_METHODS,*BASELINES,FOUNDATION)
AUDIT_KEYS=('metrics_sha256','predictions_sha256','reload_sha256','checkpoint_sha256',
            'truth_sha256','origin_sha256','predictions_checked','reload_verified_on','source_targets_verified')


def require(condition,message):
    if not condition: raise ValueError(message)


def remember(inputs,path,digest=None):
    path=Path(path).resolve(); actual=sha256(path)
    require(digest is None or actual==digest,f'Artifact hash mismatch: {path}')
    require(str(path) not in inputs or inputs[str(path)]==actual,f'Input changed while reading: {path}')
    inputs[str(path)]=actual
    return path


def reference_plan(phase1,phase2):
    """Exact declared locations; never fall back to a convenient matching score."""
    phase1,phase2=Path(phase1),Path(phase2); records=[]
    for dataset in DATASETS:
        for model in BASELINES:
            if dataset=='etth2': root=phase2/'confirmation/baselines'
            elif dataset=='weather_clean': root=phase1/'weather_clean/baselines'
            elif model=='TimeMixer': root=phase1/'timemixer'
            elif dataset=='ecb_fx8': root=phase1/'ecb'
            else: root=phase1/'main'
            for seed in SEEDS:
                records.append({'path':root/'benchmark'/f'{dataset}_D4_s{seed}'/model/'metrics.json',
                                'dataset':dataset,'seed':seed,'model':model,'kind':'supervised_baseline',
                                'registry_root':root,'source_project':phase2.parent if dataset=='etth2' else phase1.parent,
                                'phase':'phase2' if dataset=='etth2' else 'phase1'})
        if dataset=='etth2': path=phase2/'confirmation/foundation/native_raw512/metrics.json'
        else:
            root=phase1/'weather_clean/foundation' if dataset=='weather_clean' else phase1/'foundation_nonweather'
            path=root/f'{dataset}_D4_s{SEEDS[0]}'/'native_raw512/metrics.json'
        records.append({'path':path,'dataset':dataset,'seed':SEEDS[0],'model':FOUNDATION,
                        'kind':'foundation','source_project':phase2.parent if dataset=='etth2' else phase1.parent,
                        'phase':'phase2' if dataset=='etth2' else 'phase1'})
    require(len(records)==96 and len({str(r['path']) for r in records})==96,'Reference scope must contain exactly 96 unique fixed jobs')
    return records


def new_plan(results,mapping,inputs):
    root=Path(results); complete=read_json(root/'dataset_evaluation_complete.json')
    remember(inputs,root/'dataset_evaluation_complete.json')
    require(complete.get('status')=='complete' and complete.get('evaluations')==54
            and complete.get('training_jobs_verified')==36 and complete.get('selected_checkpoints')==18,
            'New stage requires complete 36-training/18-checkpoint/54-evaluation evidence')
    require(complete.get('analysis_stage')=='post_test_exploration' and complete.get('independent_confirmation') is False,
            'New stage must disclose post-test exploration')
    freeze_path=remember(inputs,root/'pretest_freeze.json',complete['pretest_freeze_sha256'])
    freeze=read_json(freeze_path)
    require(freeze.get('datasets')==list(DATASETS) and freeze.get('seeds')==list(SEEDS)
            and freeze.get('variants')==list(stage.VARIANTS) and freeze.get('expected_test_evaluation_count')==54,
            'Frozen evaluation scope differs from six-task protocol')
    project=Path(__file__).resolve().parents[1]
    require(stage.source_files(project)==freeze['source_files_sha256'],'Current source differs from pretest freeze')
    for name,digest in freeze['source_files_sha256'].items(): remember(inputs,project/name,digest)
    remember(inputs,project/'docs/DATASET_REFINEMENT_PROTOCOL.md',freeze['protocol_sha256'])
    for path,digest in freeze['evidence_files_sha256'].items(): remember(inputs,mapping.resolve(path).path,digest)
    audit_path=remember(inputs,root/'artifact_verification.json',complete['artifact_verification_sha256'])
    audit=read_json(audit_path)
    require(audit.get('passed') is True and audit.get('count')==54 and len(audit.get('checked',[]))==54,
            'Sealed new-stage artifact verification is incomplete')
    sealed={mapping.resolve(a['metrics']).path.resolve():a for a in audit['checked']}
    records=[]
    for record in freeze['expected_test_evaluations']:
        expected=record['expected']; path=mapping.resolve(record['path']).path.resolve()
        records.append({'path':path,'dataset':expected['dataset'],'seed':expected['seed'],'model':expected['model'],
                        'kind':'new_model','phase':'phase3','expected':expected,
                        'checkpoint':mapping.resolve(record['checkpoint']).path,
                        'data_manifest':record['data_manifest']})
    keys={(r['dataset'],r['seed'],r['model']) for r in records}
    require(len(records)==54 and len(keys)==54 and keys=={(d,s,m) for d in DATASETS for s in SEEDS for m in NEW_METHODS},
            'Incomplete/duplicate or substituted new method scope')
    paths={r['path'] for r in records}
    require(len(sealed)==54 and set(sealed)==paths and {p.resolve() for p in root.rglob('metrics.json')}==paths,
            'New actual/sealed/frozen evaluation paths differ')
    return records,sealed


def source_path(value,record,mapping):
    path=mapping.resolve(value).path
    return (path if path.is_absolute() else Path(record['source_project'])/path).resolve()


def selected_baseline(record,mapping,inputs):
    root=Path(record['registry_root'])
    complete=read_json(remember(inputs,root/'training_complete.json'))
    registry_path=remember(inputs,root/'checkpoint_registry.json',complete['registry_sha256'])
    registry=read_json(registry_path)
    remember(inputs,root/'suite_config.json')
    require(complete.get('status')=='complete' and complete.get('selected_checkpoints')==len(registry),
            'Baseline source training registry is incomplete')
    selected=[r for r in registry if (r['dataset'],r['horizon'],r['seed'],r['model'])==
              (record['dataset'],4,record['seed'],record['model'])]
    require(len(selected)==1,'Missing or duplicate validation-selected baseline checkpoint')
    value=selected[0]; checkpoint=source_path(value['checkpoint'],record,mapping)
    remember(inputs,checkpoint,value['checkpoint_sha256'])
    return checkpoint,value['checkpoint_sha256']


def load_run(record,mapping,inputs,sealed=None):
    path=Path(record['path']).resolve()
    expected=record.get('expected') or {'dataset':record['dataset'],'horizon':4,'seed':record['seed'],
                                       'model':record['model'],'suite_role':'benchmark','split':'test'}
    checkpoint=record.get('checkpoint')
    if record['kind']=='supervised_baseline':
        checkpoint,digest=selected_baseline(record,mapping,inputs)
        expected={**expected,'checkpoint_sha256':digest,'model_family':'TSLib'}
    elif record['kind']=='foundation':
        expected={**expected,'model_family':'Foundation','task_specific_training':False}
        checkpoint=source_path(read_json(path)['checkpoint_path'],record,mapping)
    audit=verify_evaluation(path,expected,checkpoint=checkpoint,path_map=mapping)
    require(audit['source_targets_verified'],'Comparison requires actual source CSV and complete target verification')
    if sealed is not None:
        for key in AUDIT_KEYS: require(audit[key]==sealed.get(key),f'New artifact changed after stage completion: {key}')
    metric=read_json(path); manifest=read_json(path.parent/'data_manifest.json')
    if 'data_manifest' in record: require(manifest==record['data_manifest'],'New data identity differs from frozen training')
    if record['kind']=='foundation':
        require(metric.get('protocol',{}).get('context_length')==512 and metric.get('protocol',{}).get('input_scale')=='raw',
                'Foundation reference must be the fixed native_raw512 protocol')
    task,_,disclosure=comparison_identity(path,metric,audit)
    for name in ('metrics.json','predictions.npz','data_manifest.json','config.json','environment.json'):
        remember(inputs,path.parent/name)
    remember(inputs,audit['reload_path'],audit['reload_sha256'])
    remember(inputs,audit['path_resolution']['checkpoint']['actual_path'],audit['checkpoint_sha256'])
    remember(inputs,audit['path_resolution']['source_csv_actual_path'],metric['data_sha256'])
    with np.load(path.parent/'predictions.npz',allow_pickle=False) as arrays:
        # Numerical payload hash, not ZIP timestamps. Detect fake repeated base SD.
        prediction_hash=hashlib.sha256(np.ascontiguousarray(arrays['y_pred'],dtype='<f8').tobytes()).hexdigest()
    cfg=metric['config']; is_raw=record['model']==NEW_METHODS[2]; is_base=record['model']==NEW_METHODS[1]
    if record['kind']=='supervised_baseline':
        candidates=read_json(Path(record['registry_root'])/'suite_config.json')['training_candidates']
    elif record['kind']=='new_model': candidates=list(stage.study.CANDIDATES)
    else: candidates=[]
    row={'dataset':record['dataset'],'horizon':4,'model':record['model'],'seed':record['seed'],
         'phase':record['phase'],'source_kind':record['kind'],'mse':metric['mse'],'mae':metric['mae'],
         'n_origins':metric['n_origins'],'metrics_path':str(path),'checkpoint_sha256':metric['checkpoint_sha256'],
         'prediction_array_sha256':prediction_hash,**disclosure,
         'base_mode':cfg.get('base_mode','level') if record['kind']=='new_model' else 'not_applicable',
         'checkpoint_training_loss':cfg.get('training_loss','mse') if record['kind']!='foundation' else 'external_pretraining_not_matched',
         'checkpoint_training_steps':cfg.get('steps') if record['kind']!='foundation' else None,
         'source_checkpoint_candidate_count':len(candidates),
         'source_checkpoint_candidate_grid':json.dumps(candidates,sort_keys=True),
         'source_checkpoint_training_seed_count':3 if record['kind']!='foundation' else 0,
         'gradient_training_steps_of_plotted_predictor':0 if is_raw or is_base or record['kind']=='foundation' else cfg.get('steps'),
         'fit_disclosure':('fixed last raw observation; no independent training' if is_raw else
                           'ridge reference branch of selected checkpoint; no separate base validation selection' if is_base else
                           'external pretrained zero-shot; not matched training budget' if record['kind']=='foundation' else
                           'trained predictor selected only by its recorded validation protocol'),
         'selection_mse_normalizer':cfg.get('selection_mse_normalizer'),
         'selection_mae_normalizer':cfg.get('selection_mae_normalizer'),
         'ridge':cfg.get('ridge') if is_base or record['kind']=='new_model' else None,
         'development_scope':'Post-test exploratory development; not independent confirmation',
         'budget_comparison':('ETTh2 sources use closer common L64/clip6/1000-step settings, but new loss, selection and added development differ.'
                              if record['dataset']=='etth2' else
                              'Old five-task baselines and new development can differ in lookback, clip, candidate budgets and objectives; not equal-budget architecture isolation.')}
    return row,task,audit


def aggregate(rows):
    summaries=[]
    for dataset in DATASETS:
        for model in ORDER:
            group=sorted([r for r in rows if r['dataset']==dataset and r['model']==model],key=lambda r:r['seed'])
            require([r['seed'] for r in group]==([SEEDS[0]] if model==FOUNDATION else list(SEEDS)),
                    f'Incomplete/duplicate fixed model/seed scope: {dataset}/{model}')
            deterministic=model in NEW_METHODS[1:]
            if deterministic:
                require(len({r['prediction_array_sha256'] for r in group})==1,'Base/raw reference differs across selected seeds; do not label it deterministic')
            row={'dataset':dataset,'horizon':4,'model':model,'recorded_seed_labels':len(group),
                 'independent_training_replicates':3 if not deterministic and model!=FOUNDATION else 0,
                 'deterministic_reference':deterministic,'zero_shot':model==FOUNDATION,
                 'sd_definition':'sample SD across three training seeds' if not deterministic and model!=FOUNDATION else 'not estimated; deterministic reference or single pretrained run'}
            for field in ('mse','mae'):
                values=[float(r[field]) for r in group]
                require(all(math.isfinite(v) and v>=0 for v in values),'Invalid primary error metric')
                row[field+'_mean']=math.fsum(values)/len(values)
                row[field+'_sd']=statistics.stdev(values) if not deterministic and model!=FOUNDATION else None
            summaries.append(row)
    return summaries


def gain(subject,reference):
    return 100*(1-subject/reference) if reference>0 else None


def comparisons(summaries):
    by={(r['dataset'],r['model']):r for r in summaries}; improvements=[]; best=[]
    for dataset in DATASETS:
        current=by[dataset,NEW_METHODS[0]]
        for model in ORDER[1:]:
            reference=by[dataset,model]
            improvements.append({'dataset':dataset,'subject':NEW_METHODS[0],'reference':model,
                'mse_improvement_percent':gain(current['mse_mean'],reference['mse_mean']),
                'mae_improvement_percent':gain(current['mae_mean'],reference['mae_mean']),
                'both_mean_metrics_strictly_improved':current['mse_mean']<reference['mse_mean'] and current['mae_mean']<reference['mae_mean'],
                'both_mean_metrics_nonworse':current['mse_mean']<=reference['mse_mean'] and current['mae_mean']<=reference['mae_mean'],
                'definition':'100*(1-subject_mean/reference_mean); positive=better; negative=worse; null if zero reference error'})
        lowest={field:min(BASELINES,key=lambda model:(by[dataset,model][field+'_mean'],BASELINES.index(model))) for field in ('mse','mae')}
        best.append({'dataset':dataset,'best_supervised_mse_method':lowest['mse'],'best_supervised_mae_method':lowest['mae'],
                     'best_supervised_mse':by[dataset,lowest['mse']]['mse_mean'],
                     'best_supervised_mae':by[dataset,lowest['mae']]['mae_mean'],
                     'new_mse_improvement_percent':gain(current['mse_mean'],by[dataset,lowest['mse']]['mse_mean']),
                     'new_mae_improvement_percent':gain(current['mae_mean'],by[dataset,lowest['mae']]['mae_mean']),
                     'scope':'Descriptive metric-wise lower envelope of five fixed baselines; methods may differ; not a deployable test-selected model'})
    return improvements,best


def write_csv(path,rows):
    with Path(path).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def report_text(summaries,improvements,best):
    lines=['# 六任务后续探索：固定来源的双指标比较','',
           '这是六个已查看过测试成绩任务上的追加研发，不是独立确认，也不是等训练预算排名或SOTA证明。全部负结果保留。',
           '主方法固定 DatasetRefined/full_retain；base用于识别参考预测器贡献；raw persistence是固定规则。五个监督基线采用预声明来源，Chronos只采用native_raw512补充协议，不按测试分数挑协议。',
           '所有比较已核验相同源CSV、变量顺序、训练mean/std、未裁剪标准化/原始目标、起点及目标时间。不同历史长度和clip允许作为已披露的任务性能比较，不能解释成隔离架构影响。',
           '原五任务的新研发与旧基线窗口/裁剪/候选预算可能不同。ETTh2来源的L64/clip6/1000步更接近，但本轮损失、双指标选模和追加研发预算不同。Chronos有外部预训练及最多512原始历史，数据重叠风险未知。',
           '样本SD仅用于三次神经训练；base/raw跨seed数值预测一致后不估计SD，Chronos单次不估计SD。SD不是时间序列置信区间，不作显著性结论。','']
    fmt=lambda value:'—' if value is None else f'{value:.9f}'
    for dataset in DATASETS:
        lines += [f'## {dataset} / D=4','', '| 方法 | MSE均值 | MSE样本SD | MAE均值 | MAE样本SD |','|---|---:|---:|---:|---:|']
        for row in [r for r in summaries if r['dataset']==dataset]:
            lines.append('| '+' | '.join([row['model'],*[fmt(row[k]) for k in ('mse_mean','mse_sd','mae_mean','mae_sd')]])+' |')
        lines += ['', '相对每个参照的收益=100×(1−新主方法均值/参照均值)，正为改善、负为退步。', '',
                  '| 参照 | MSE收益% | MAE收益% | 两项均严格改善 |','|---|---:|---:|---|']
        for row in [r for r in improvements if r['dataset']==dataset]:
            lines.append(f"| {row['reference']} | {fmt(row['mse_improvement_percent'])} | {fmt(row['mae_improvement_percent'])} | {row['both_mean_metrics_strictly_improved']} |")
        row=next(r for r in best if r['dataset']==dataset)
        lines += ['', f"五个监督基线的描述性最低MSE来自 **{row['best_supervised_mse_method']}**，最低MAE来自 **{row['best_supervised_mae_method']}**。二者可以不是同一个方法；这个逐指标下界不是部署时可用的测试选模器。",'']
    lines += ['逐运行及实际协议见 `run_metrics.csv`；均值/SD见 `aggregate_metrics.csv`；完整双指标收益见 `improvement_percentages.csv`；逐指标基线最低值见 `best_supervised_by_metric.csv`。',
              '输入原文件与全部输出哈希、固定路径计划、验证记录见 `manifest.json`。本程序只读源实验，不修改模型、旧产物或选择规则。']
    return '\n'.join(lines)+'\n'


def run(results='results/dataset_evaluation',phase1_results='../ReMemTree/results',
        phase2_results='../ReMemTree-next/results',output='reports/dataset_comparison'):
    output=Path(output).resolve()
    require(not output.exists() or not any(output.iterdir()),'Output must be new/empty; preserve earlier or partial comparisons')
    mapping=load_path_map(); inputs={}; rows=[]; audits=[]; tasks={}
    new,sealed=new_plan(Path(results).resolve(),mapping,inputs)
    plan=new+reference_plan(Path(phase1_results).resolve(),Path(phase2_results).resolve())
    require(len(plan)==150,'Fixed comparison must contain exactly 150 input runs')
    for record in plan:
        path=Path(record['path']).resolve()
        row,identity,audit=load_run(record,mapping,inputs,sealed.get(path))
        dataset=row['dataset']; tasks.setdefault(dataset,identity)
        require(tasks[dataset]==identity,f'Different source/targets/scaler/origins within dataset: {dataset}')
        rows.append(row); audits.append(audit)
    require(len({(r['dataset'],r['model'],r['seed']) for r in rows})==150,'Duplicate comparison keys')
    summaries=aggregate(rows); improvements,best=comparisons(summaries)
    # Validate every input before opening any output, and recheck before sealing.
    output.mkdir(parents=True,exist_ok=True)
    for name,table in [('run_metrics.csv',rows),('aggregate_metrics.csv',summaries),
                       ('improvement_percentages.csv',improvements),('best_supervised_by_metric.csv',best)]:
        write_csv(output/name,table)
    (output/'RESULTS.md').write_text(report_text(summaries,improvements,best),encoding='utf-8')
    for path,digest in inputs.items(): require(sha256(path)==digest,f'Input changed during comparison: {path}')
    outputs={p.name:sha256(p) for p in output.iterdir() if p.is_file()}
    manifest={'schema_version':1,'status':'complete','analysis_stage':'post_test_exploration',
              'datasets':list(DATASETS),'horizon':4,'new_evaluations':54,'supervised_baseline_evaluations':90,
              'foundation_evaluations':6,'total_verified_evaluations':150,'fixed_method_order':list(ORDER),
              'primary_prediction_method':NEW_METHODS[0],'fixed_foundation_protocol':'native_raw512',
              'input_files_sha256':inputs,'output_files_sha256':outputs,'script_sha256':sha256(Path(__file__)),
              'source_plan':[{**r,'path':str(r['path']),'registry_root':str(r.get('registry_root','')),
                              'source_project':str(r.get('source_project','')),
                              'checkpoint':str(r.get('checkpoint',''))} for r in plan],
              'evaluation_audits':audits,'forecast_task_signatures':tasks,
              'no_test_protocol_selection':True,'no_negative_result_exclusion':True,
              'independent_confirmation':False,'equal_budget_claim':False,'sota_claim':False,
              'scope':'All six task tests previously observed; old-five baseline protocols/budgets may differ; ETTh2 settings closer but additional development/loss/selection differ. Foundation external pretraining/context is unmatched.'}
    save_json(output/'manifest.json',manifest)
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',default='results/dataset_evaluation')
    parser.add_argument('--phase1-results',default='../ReMemTree/results')
    parser.add_argument('--phase2-results',default='../ReMemTree-next/results')
    parser.add_argument('--output',default='reports/dataset_comparison')
    args=parser.parse_args(); result=run(args.results,args.phase1_results,args.phase2_results,args.output)
    print(json.dumps({'status':result['status'],'verified_evaluations':result['total_verified_evaluations'],
                      'independent_confirmation':False,'output':args.output}))
