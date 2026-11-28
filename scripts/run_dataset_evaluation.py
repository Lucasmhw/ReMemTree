"""Freeze 36 completed development trainings, then evaluate exactly 54 runs.

This is post-test exploration on six previously observed tasks, NOT independent
confirmation. The fixed primary policy is full_retain; base and persistence_raw
are attribution references. No training or controller-cost ranking is performed.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_dataset_refinement as study
from run_suite import completed_job, read_json
from verify_artifacts import verify_evaluation
from rememtree.evaluate import evaluate
from rememtree.utils import sha256, save_json, environment

DATASETS=('etth1','exchange_rate','illness','ecb_fx8','weather_clean','etth2')
SEEDS=(20261127,20261128,20261129)
VARIANTS=('full_retain','base','persistence_raw')
PREFIX='DatasetRefined/'
SELECTION='validation_minimax_mse_mae'
SCOPE='Post-test exploration: all six tasks were observed in earlier phases; not independent confirmation or a SOTA claim.'


def require(condition,message):
    if not condition: raise ValueError(message)


def project_root(): return study.assert_dataset_import()


def source_files(project):
    return {p.relative_to(project).as_posix():sha256(p)
            for directory in ('src','scripts','configs','tests')
            for p in sorted((project/directory).rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in {'.py','.yaml','.yml'}}


def add_evidence(target,source):
    for path,digest in source.items():
        actual=str(Path(path).resolve())
        require(actual not in target or target[actual]==digest,'Conflicting hashes for shared source evidence')
        require(sha256(actual)==digest,f'Frozen evidence hash mismatch: {actual}')
        target[actual]=digest


def training_evidence(studies):
    """The runner revalidates sources, normalizers, every log and Pareto choice."""
    evidence=[]; files={}; jobs=[]; selected=[]
    for dataset in DATASETS:
        item=study.verify_study(Path(studies)/dataset)
        require(item['dataset']==dataset and item['datasets']==[dataset],'Each dataset must have its own declared study root')
        require(item['test_predictions_performed'] is False,'Study evidence contains test prediction selection')
        require(len(item['training_jobs'])==6 and len(item['selected_checkpoints'])==3,'Exactly six training jobs and three selected checkpoints per task are required')
        winner=item['selection']['winner']
        candidate=winner['candidate_index']
        require(candidate in range(4),'Invalid selected candidate index')
        required={(SEEDS[0],i) for i in range(4)}|{(s,candidate) for s in SEEDS[1:]}
        actual=[(j['seed'],j['candidate_index']) for j in item['training_jobs']]
        require(len(set(actual))==6 and set(actual)==required,'Missing, duplicate or substituted training candidate/seed')
        require([j['seed'] for j in item['selected_checkpoints']]==list(SEEDS),'Selected checkpoint seeds are incomplete or reordered')
        identity=None
        for entry in item['selected_checkpoints']:
            cfg,manifest=entry['config'],entry['data_manifest']
            require(entry['dataset']==dataset and entry['candidate_index']==candidate,'Selected registry differs from Pareto choice')
            expected={'dataset':dataset,'horizon':4,'seed':entry['seed'],'steps':1000 if dataset=='etth2' else 300,
                      'basis':'complete','encoder_init':'unit_norm','readout_mode':'directional',
                      'base_mode':winner['base_mode'],'training_loss':winner['training_loss'],
                      'selection_metric':SELECTION,'device':'cpu','debug':True,'threads':1}
            require(all(cfg.get(k)==v for k,v in expected.items()),'Selected training config violates frozen per-task protocol')
            require(cfg.get('max_channels') is None,'This stage requires all dataset variables')
            for field in ('selection_mse_normalizer','selection_mae_normalizer'):
                value=cfg.get(field)
                require(isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>0,'Missing positive fixed validation normalizer')
            require(manifest['dataset']==dataset and manifest['horizon']==4 and manifest['p']==len(manifest['columns']),
                    'Selected data task identity mismatch')
            require(manifest['lookback']==cfg['lookback'] and manifest['scaler']['clip']==cfg.get('clip',3.),
                    'Selected input/scaler protocol mismatch')
            if identity is None: identity=manifest
            require(manifest==identity,'Selected seeds changed source data/scaler/missing-value protocol')
            require(sha256(entry['checkpoint'])==entry['checkpoint_sha256'],'Selected checkpoint identity mismatch')
            csv_path=(Path(cfg.get('data_root','data'))/f'{dataset}.csv').resolve()
            require(sha256(csv_path)==manifest['sha256'],'Actual selected dataset snapshot mismatch')
            add_evidence(files,{str(csv_path):manifest['sha256']})
        add_evidence(files,item['files_sha256'])
        evidence.append(item); jobs.extend(item['training_jobs']); selected.extend(item['selected_checkpoints'])
    require(len(jobs)==36 and len({str(Path(j['checkpoint']).resolve()) for j in jobs})==36,'Exactly 36 distinct complete trainings are required')
    require(len(selected)==18 and len({str(Path(j['checkpoint']).resolve()) for j in selected})==18,'Exactly 18 distinct selected checkpoints are required')
    return evidence,jobs,selected,files


def expected_evaluations(output,selected):
    records=[]
    for entry in selected:
        cfg=entry['config']
        for variant in VARIANTS:
            overrides={'model_label':PREFIX+variant,'suite_role':'benchmark',
                       'analysis_stage':'post_test_exploration','primary_prediction_variant':'full_retain'}
            identity={key:cfg[key] for key in ('dataset','horizon','seed','lookback','base_mode','training_loss',
                       'selection_metric','selection_mse_normalizer','selection_mae_normalizer','encoder_init','readout_mode')}
            identity.update(overrides)
            expected={'dataset':entry['dataset'],'horizon':4,'seed':entry['seed'],'model':PREFIX+variant,
                      'execution_variant':variant,'suite_role':'benchmark','split':'test',
                      'checkpoint_sha256':entry['checkpoint_sha256'],'base_mode':cfg['base_mode'],
                      'basis':'complete','encoder_init':'unit_norm','readout_mode':'directional','config':identity}
            path=Path(output)/'benchmark'/f"{entry['dataset']}_D4_s{entry['seed']}"/variant/'metrics.json'
            records.append({'path':str(path),'checkpoint':entry['checkpoint'],'variant':variant,
                            'overrides':overrides,'expected':expected,'data_manifest':entry['data_manifest']})
    require(len(records)==54 and len({r['path'] for r in records})==54,'Expected exactly 54 distinct planned test runs')
    return records


def assert_frozen(project,freeze):
    require(source_files(project)==freeze['source_files_sha256'],'Frozen source/config/test set changed')
    require(sha256(project/'docs/DATASET_REFINEMENT_PROTOCOL.md')==freeze['protocol_sha256'],'Frozen exploration protocol changed')
    for path,digest in freeze['evidence_files_sha256'].items():
        require(sha256(path)==digest,f'Frozen training/data/selection evidence changed: {path}')


def prepare_freeze(project,studies,output,require_existing=False):
    output=Path(output); path=output/'pretest_freeze.json'
    if require_existing:
        require(path.is_file(),'Evaluation/report requires a pre-existing complete global freeze')
    if path.exists():
        existing=read_json(path); assert_frozen(project,existing)
    else:
        require(not list(output.rglob('metrics.json')) and not list(output.rglob('predictions.npz')),
                'Test artifacts exist before the global freeze; retrospective adoption is forbidden')
        require(not any(p.is_file() for p in (output/'benchmark').rglob('*')),
                'Partial test artifacts exist before the global freeze')
    evidence,jobs,selected,files=training_evidence(studies)
    expected=expected_evaluations(output,selected)
    freeze={'schema_version':1,'experiment':'dataset_refinement_phase3','analysis_stage':'post_test_exploration',
            'scope':SCOPE,'test_tasks_previously_observed':True,'independent_confirmation':False,
            'studies_root':str(Path(studies).resolve()),'output_root':str(output.resolve()),
            'datasets':list(DATASETS),'horizon':4,'seeds':list(SEEDS),'variants':list(VARIANTS),
            'primary_prediction_variant':'full_retain','training_job_count':36,'selected_checkpoint_count':18,
            'expected_test_evaluation_count':54,'source_files_sha256':source_files(project),
            'protocol_sha256':sha256(project/'docs/DATASET_REFINEMENT_PROTOCOL.md'),
            'evidence_files_sha256':files,'studies':evidence,'training_jobs':jobs,
            'selected_checkpoints':selected,'expected_test_evaluations':expected,
            'selection_metric':SELECTION,'candidate_selection_rule':'Both validation metrics nonworse than candidate0; minimize max relative MSE/MAE; exact ties use smallest candidate index.',
            'checkpoint_selection_rule':'Minimize max validation MSE/frozen source MSE and validation MAE/frozen source MAE; exact ties use earliest step.',
            'controller_cost_ranking_performed':False,'test_predictions_preceded_by_global_freeze':True}
    output.mkdir(parents=True,exist_ok=True)
    study.immutable_json(path,freeze)
    return freeze


def check_evaluation(record,allow_running=False):
    audit=verify_evaluation(record['path'],record['expected'],record['checkpoint'],allow_running=allow_running)
    require(audit['source_targets_verified'],'Every test evaluation requires verification against its actual source CSV')
    require(read_json(Path(record['path']).parent/'data_manifest.json')==record['data_manifest'],
            'Evaluation data/scaler/labels differ from selected training identity')
    return audit


def evaluate_frozen(project,output,freeze):
    require(read_json(Path(output)/'pretest_freeze.json')==freeze,'On-disk global freeze differs')
    expected=freeze['expected_test_evaluations']
    planned={Path(r['path']).resolve() for r in expected}
    require(not {p.resolve() for p in Path(output).rglob('metrics.json')}-planned,'Unplanned evaluation metrics in output scope')
    for dataset in DATASETS:
        assert_frozen(project,freeze)
        for record in [r for r in expected if r['expected']['dataset']==dataset]:
            folder=Path(record['path']).parent
            print(f"Exploratory test: {dataset} seed={record['expected']['seed']} policy={record['variant']}",flush=True)
            completed_job(folder,'metrics.json',
                lambda r=record,f=folder:evaluate(r['checkpoint'],f,r['variant'],'test',r['overrides']),
                validator=lambda r=record:check_evaluation(r,allow_running=True))
            check_evaluation(record)
        assert_frozen(project,freeze)


def report_frozen(project,output,freeze):
    assert_frozen(project,freeze); output=Path(output)
    records=freeze['expected_test_evaluations']
    require({p.resolve() for p in output.rglob('metrics.json')}=={Path(r['path']).resolve() for r in records},
            'Reporting requires exact complete 54-evaluation coverage')
    audits=[check_evaluation(record) for record in records]
    require(len(audits)==54,'All 54 evaluations must pass actual prediction/source/reload verification')
    task_identity={}
    for record,audit in zip(records,audits):
        dataset=record['expected']['dataset']
        signature={key:audit[key] for key in ('truth_sha256','origin_sha256','task_signature','predictions_checked')}
        task_identity.setdefault(dataset,signature)
        require(signature==task_identity[dataset],'Policies/seeds changed test targets or origin coverage')
    verification={'passed':True,'count':54,'checked':audits,
                  'heldout_predictions_checked':sum(a['predictions_checked'] for a in audits),
                  'analysis_stage':'post_test_exploration','scope':SCOPE}
    study.immutable_json(output/'artifact_verification.json',verification)
    # Existing summary reports both primary metrics; no new controller ranking.
    from summarize_results import summarize
    summarize(output,output/'summary',comparison_scope='forecast_task')
    summary_files={str(p.relative_to(output)):sha256(p) for p in sorted((output/'summary').rglob('*')) if p.is_file()}
    completion={'status':'complete','analysis_stage':'post_test_exploration','scope':SCOPE,
                'independent_confirmation':False,'test_tasks_previously_observed':True,
                'datasets':list(DATASETS),'training_jobs_verified':36,'selected_checkpoints':18,'evaluations':54,
                'primary_prediction_variant':'full_retain','variants':list(VARIANTS),
                'pretest_freeze_sha256':sha256(output/'pretest_freeze.json'),
                'artifact_verification_sha256':sha256(output/'artifact_verification.json'),
                'summary_files_sha256':summary_files,'selected_mechanisms':{
                    item['dataset']:{key:item['selection']['winner'][key] for key in ('candidate_index','base_mode','training_loss')}
                    for item in freeze['studies']},
                'controller_cost_ranking_performed':False,'test_selection_or_retraining':False}
    assert_frozen(project,freeze)
    study.immutable_json(output/'dataset_evaluation_complete.json',completion)
    return completion


@contextlib.contextmanager
def working_directory(path):
    previous=Path.cwd(); os.chdir(path)
    try: yield
    finally: os.chdir(previous)


def run(stage='all',studies='results/dataset_refinement',output='results/dataset_evaluation'):
    require(stage in {'freeze','evaluate','report','all'},'Unknown evaluation stage')
    project=project_root()
    with working_directory(project):
        studies,output=Path(studies).resolve(),Path(output).resolve()
        require(output!=project and not output.is_relative_to(studies) and not studies.is_relative_to(output),
                'Evaluation output must be separate from training studies and project roots')
        freeze=prepare_freeze(project,studies,output,require_existing=stage in {'evaluate','report'})
        if stage=='freeze': return freeze
        if stage in {'evaluate','all'}: evaluate_frozen(project,output,freeze)
        if stage in {'report','all'}: return report_frozen(project,output,freeze)
        return {'status':'evaluated','evaluations':54,'analysis_stage':'post_test_exploration','scope':SCOPE}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studies',default='results/dataset_refinement')
    parser.add_argument('--output',default='results/dataset_evaluation')
    parser.add_argument('--stage',choices=['freeze','evaluate','report','all'],default='all')
    args=parser.parse_args(); result=run(args.stage,args.studies,args.output)
    print(json.dumps({'status':result.get('status','frozen'),'training_jobs':result.get('training_jobs_verified',result.get('training_job_count',36)),
                      'evaluations':result.get('evaluations',result.get('expected_test_evaluation_count',54)),
                      'scope':SCOPE},ensure_ascii=False))
