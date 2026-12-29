"""Frozen phase-five train/validation study. No test prediction in this file."""
import argparse,concurrent.futures,itertools,json,os,subprocess,sys,time
from pathlib import Path
from rememtree.context import ContextConfig
from rememtree.utils import save_json,sha256
from rememtree.baselines import verify_tslib,TSLIB_COMMIT

PROJECT=Path(__file__).resolve().parents[1]
DATASETS=('illness','weather_clean','etth1','exchange_rate')
SEEDS=(20261130,20261201,20261202)
MODELS=('PatchTST','TimeMixer','DLinear','iTransformer','TSMixer')
RATES=(.0001,.0003,.001,.003)
CODE=('src/rememtree/context.py','src/rememtree/train_context.py','src/rememtree/model.py',
      'src/rememtree/tree.py','src/rememtree/data.py','src/rememtree/train.py','src/rememtree/utils.py',
      'src/rememtree/baselines.py','scripts/run_context_study.py','docs/CONTEXT_PROTOCOL.md')
ARCHITECTURE={'d_model':64,'d_ff':128,'e_layers':2,'n_heads':4,'dropout':.1,
    'moving_avg':25,'factor':1,'top_k':3,'num_kernels':4,'decomp_method':'moving_avg',
    'down_sampling_method':'avg','down_sampling_layers':3,'down_sampling_window':2,
    'channel_independence':1,'use_norm':1}

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def immutable(path,value):
    path=Path(path)
    if path.exists():
        if read(path)!=value:raise ValueError('Frozen JSON differs: '+str(path))
    else:save_json(path,value)

def choose_references(rows):
    ordered=sorted(rows,key=lambda r:(r['score'],r['lookback'],r['candidate']))
    chosen=[];seen=set()
    for row in ordered:
        key=(row['mode'],row['lookback'])
        if key not in seen:chosen.append(row);seen.add(key)
        if len(chosen)==2:return chosen
    raise ValueError('Need two distinct context/history specifications')

def build(root,probe_root,data_root):
    root=Path(root).resolve();probes=Path(probe_root).resolve();data=Path(data_root).resolve()
    if (root/'plan.json').exists():raise FileExistsError('Study plan already exists')
    upstream=verify_tslib();tasks={};evidence={}
    for dataset in DATASETS:
        inputs=[probes/'probes'/dataset]
        if dataset=='illness':inputs += [probes/'ili_history'/f'L{n}' for n in (32,64,128)]
        rows=[];normalizers=None
        for directory in inputs:
            report=read(directory/'complete.json');plan=read(directory/'plan.json')
            if report['dataset']!=dataset or report['test_predictions'] or plan['horizon']!=4:
                raise ValueError('Unexpected diagnostic scope')
            if report['plan_sha256']!=sha256(directory/'plan.json'):raise ValueError('Probe plan changed')
            for name in ['complete.json','plan.json','data_manifest.json']:
                evidence[str(directory/name)]=sha256(directory/name)
            if normalizers is None:normalizers=report['normalizers']
            elif normalizers!=report['normalizers']:raise ValueError('Validation scales changed with lookback')
            for row in report['candidates']:
                artifact=directory/f"candidate_{row['candidate']:02d}.npz"
                if sha256(artifact)!=row['artifact_sha256']:raise ValueError('Probe weights changed')
                rows.append({**row,'lookback':plan['lookback'],'probe_root':str(directory)})
        references=choose_references(rows);configs=[]
        for ref,feature_dim,loss in itertools.product(references,[16,64],['mse','balanced']):
            configs.append({'dataset':dataset,'data_root':str(data),'horizon':4,'lookback':ref['lookback'],
                'split':'ratio','clip':1000.,'context':ContextConfig(mode=ref['mode']).to_dict(),
                'reference':{k:ref[k] for k in ['ridge','coupling','loss']},
                'feature_dim':feature_dim,'state_dim':32,'r_c':2.,'training_loss':loss,
                'selection_normalizers':normalizers,'seed':SEEDS[0],'steps':600,'validate_every':50,
                'burn_in':32,'score_length':32,'batch_size':8,'lr':.001,'l2':1e-6,
                'device':'cpu','threads':1,'debug':True,'suite_role':'continued_development'})
        tasks[dataset]={'references':references,'candidates':configs,'normalizers':normalizers}
        evidence[str(data/f'{dataset}.csv')]=sha256(data/f'{dataset}.csv')
        evidence[str(data/f'{dataset}.source.json')]=sha256(data/f'{dataset}.source.json')
    plan={'study':'context_forecasting_v1','tasks':tasks,'datasets':list(DATASETS),'seeds':list(SEEDS),
        'models':list(MODELS),'baseline_rates':list(RATES),'baseline_architecture':ARCHITECTURE,
        'baseline_device':'cuda','baseline_steps':600,'baseline_batch_size':256,
        'source_sha256':{name:sha256(PROJECT/name) for name in CODE},'evidence_sha256':evidence,
        'upstream_commit':TSLIB_COMMIT,'upstream_source':upstream,
        'expected_own_training_jobs':40,'expected_baseline_training_jobs':120,
        'selection':'strict minimum validation max(MSE/persistence_MSE,MAE/persistence_MAE); ordered trial then step tie',
        'scope':'Continued development on previously observed historical tests; not independent confirmation',
        'test_predictions':False,'baseline_input_rule':'same selected own lookback, global input cap, raw data and chronological split'}
    immutable(root/'plan.json',plan);return plan

def verify(root):
    plan=read(Path(root)/'plan.json')
    for name,digest in plan['source_sha256'].items():
        if sha256(PROJECT/name)!=digest:raise ValueError('Frozen training source changed: '+name)
    for path,digest in plan['evidence_sha256'].items():
        if sha256(path)!=digest:raise ValueError('Frozen evidence changed: '+path)
    if verify_tslib()!=plan['upstream_source']:raise ValueError('Official baseline source changed')
    return plan

def validate_job(output,config,baseline=False):
    output=Path(output);summary=read(output/'training_summary.json');saved=read(output/'config.json')
    for key,value in config.items():
        if saved.get(key)!=value:raise ValueError('Job config differs: '+key)
    if summary['checkpoint_sha256']!=sha256(output/'checkpoint.pt'):raise ValueError('Checkpoint hash differs')
    if summary['total_steps']!=config['steps']:raise ValueError('Incomplete optimizer budget')
    reload=read(output/'reload_check.json')
    if not reload['passed'] or reload['checkpoint_sha256']!=summary['checkpoint_sha256']:
        raise ValueError('Unverified reload')
    return summary

def job(root,key,config,baseline=False):
    output=Path(root)/'training'/key
    if (output/'training_summary.json').exists():return validate_job(output,config,baseline)
    if output.exists() and any(output.iterdir()):raise RuntimeError('Partial/failed run retained: '+str(output))
    config_path=Path(root)/'configs'/Path(key).with_suffix('.json');immutable(config_path,config)
    log=Path(root)/'logs'/Path(key).with_suffix('.log');log.parent.mkdir(parents=True,exist_ok=True)
    status=Path(root)/'status'/Path(key).with_suffix('.json')
    if status.exists():raise RuntimeError('Previous run status retained: '+str(status))
    save_json(status,{'state':'running','key':str(key),'started_unix':time.time()})
    env=dict(os.environ,PYTHONPATH=str(PROJECT/'src'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',CUDA_LAUNCH_BLOCKING='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    command=[sys.executable,'-u','-m','rememtree.baselines' if baseline else 'rememtree.train_context',
             '--config',str(config_path),'--output',str(output)]
    with log.open('w',encoding='utf-8') as handle:
        result=subprocess.run(command,cwd=PROJECT,env=env,stdout=handle,stderr=subprocess.STDOUT)
    if result.returncode:
        save_json(status,{'state':'failed','returncode':result.returncode,'key':str(key)})
        raise RuntimeError('Training failed; see '+str(log))
    summary=validate_job(output,config,baseline)
    save_json(status,{'state':'complete','key':str(key),'checkpoint_sha256':summary['checkpoint_sha256']})
    return summary

def train_own(root,dataset):
    root=Path(root).resolve();plan=verify(root);task=plan['tasks'][dataset];rows=[]
    for i,config in enumerate(task['candidates']):
        key=f'own/{dataset}/candidate_{i:02d}'
        summary=job(root,key,config)
        rows.append({'candidate':i,'score':summary['best_val_selection_score'],'key':key,'summary':summary})
        save_json(root/'progress'/f'own_{dataset}.json',{'completed_candidates':len(rows),'rows':rows})
    winner=min(rows,key=lambda r:(r['score'],r['candidate']))
    config=task['candidates'][winner['candidate']];selected=[{**winner,'seed':SEEDS[0]}]
    immutable(root/'selection'/f'own_{dataset}_choice.json',{'winner':winner,'config':config,'candidates':rows})
    for seed in SEEDS[1:]:
        key=f'own/{dataset}/replicate_{seed}';summary=job(root,key,{**config,'seed':seed})
        selected.append({'candidate':winner['candidate'],'score':summary['best_val_selection_score'],
                         'key':key,'summary':summary,'seed':seed})
    immutable(root/'selection'/f'own_{dataset}.json',{'config':config,'selected':selected,'candidates':rows})
    return dataset

def baseline_config(plan,own,model):
    cfg=own['config'];n=cfg['selection_normalizers']
    return {key:cfg[key] for key in ('dataset','data_root','horizon','lookback','split','clip','steps','validate_every','seed')} | {
        **ARCHITECTURE,'baseline':model,'device':plan['baseline_device'],'threads':1,'debug':True,
        'batch_size':256,'baseline_batch_size':256,'baseline_l2':0.,'eval_batch_size':128,
        'selection_metric':'validation_minimax_mse_mae','selection_mse_normalizer':n['mse'],
        'selection_mae_normalizer':n['mae'],'suite_role':'continued_development'}

def train_baseline_group(root,dataset,model):
    root=Path(root).resolve();plan=verify(root);own=read(root/'selection'/f'own_{dataset}.json')
    cfg=baseline_config(plan,own,model);rows=[]
    for i,rate in enumerate(RATES):
        key=f'baseline/{dataset}/{model}/candidate_{i:02d}';summary=job(root,key,{**cfg,'lr':rate},True)
        rows.append({'candidate':i,'lr':rate,'score':summary['best_val_selection_score'],'key':key,'summary':summary})
    winner=min(rows,key=lambda r:(r['score'],r['candidate']));selected=[{**winner,'seed':SEEDS[0]}]
    immutable(root/'selection'/f'{model}_{dataset}_choice.json',{'winner':winner,'candidates':rows})
    for seed in SEEDS[1:]:
        key=f'baseline/{dataset}/{model}/replicate_{seed}';summary=job(root,key,{**cfg,'lr':winner['lr'],'seed':seed},True)
        selected.append({'candidate':winner['candidate'],'lr':winner['lr'],'score':summary['best_val_selection_score'],
                         'key':key,'summary':summary,'seed':seed})
    immutable(root/'selection'/f'{model}_{dataset}.json',{'config':{**cfg,'lr':winner['lr']},'selected':selected,'candidates':rows})
    return dataset,model

def run_parallel(function,items,workers):
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(function,*item) for item in items]
        for future in concurrent.futures.as_completed(futures):print(json.dumps({'completed':future.result()}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['plan','own','baselines','all','verify'])
    parser.add_argument('--root',required=True);parser.add_argument('--probe-root');parser.add_argument('--data-root',default='data')
    args=parser.parse_args();root=Path(args.root).resolve()
    if args.action=='plan':build(root,args.probe_root,args.data_root)
    elif args.action=='verify':verify(root)
    else:
        if args.action in {'own','all'}:run_parallel(train_own,[(root,ds) for ds in DATASETS],4)
        if args.action in {'baselines','all'}:run_parallel(train_baseline_group,[(root,ds,m) for m in MODELS for ds in DATASETS],2)
        save_json(root/(args.action+'_complete.json'),{'state':'complete','plan_sha256':sha256(root/'plan.json'),'test_predictions':False})
