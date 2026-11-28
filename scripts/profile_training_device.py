"""Serial CPU/CUDA x debug training timing for one fixed ETTh1 configuration.

Run only after the formal experiment pipeline has finished. This script never
evaluates test predictions and does not benchmark the NumPy online executor.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import psutil

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from rememtree.utils import save_json,sha256

THREAD_ENV=('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS')
EXPERIMENT_SCRIPTS={'run_suite.py','run_ablations.py','run_control_selection.py',
    'run_foundation_suite.py','run_matched_basis.py','profile_training_device.py'}
EXPERIMENT_MODULES={'rememtree.train','rememtree.baselines','rememtree.evaluate',
    'rememtree.evaluate_baseline','rememtree.evaluate_foundation'}
CONDITIONS=(('cpu',True),('cuda',True),('cpu',False),('cuda',False))
ETTH1_SHA256='f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fixed_config(data_root,steps=20):
    if steps not in (20,30):
        raise ValueError('The declared timing protocol supports exactly 20 or 30 steps')
    return {'dataset':'etth1','data_root':str(Path(data_root).resolve()),'split':'ratio',
        'horizon':4,'lookback':32,'feature_dim':8,'state_dim':32,'clip':3.,'r_b':3.,'r_c':1.,
        'ridge':.1,'lr':.001,'basis':'complete','zero_readout_init':True,
        'selection_metric':'standardized_unclipped_mse','seed':20261127,
        'burn_in':32,'score_length':16,'batch_size':16,'steps':steps,'validate_every':25,
        'l2':1e-5,'threads':1,'K':6,'W':16,'H':64,'epoch_blocks':128,'eta':.01,
        'epsilon':.1,'lambda_M':1e-6,'lambda_C':1e-8,'suite_role':'hardware_debug'}


def worker_environment(debug):
    env=os.environ.copy()
    for name in THREAD_ENV:
        env[name]='1'
    env['CUDA_LAUNCH_BLOCKING']='1' if debug else '0'
    env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    env['PYTHONHASHSEED']='20261127'
    env['PYTHONPATH']=str(ROOT/'src')+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    return env


def source_identity():
    paths=[*sorted((ROOT/'src'/'rememtree').glob('*.py')),Path(__file__).resolve(),ROOT/'scripts'/'run_suite.py']
    return {path.relative_to(ROOT).as_posix():sha256(path) for path in paths}


def inspect_idle():
    """Read-only boundary snapshots, not a claim of complete host isolation."""
    processes=[];unreadable=0
    for process in psutil.process_iter(['pid','name','cmdline']):
        try:
            if process.info['pid']==os.getpid():
                continue
            args=process.info['cmdline'] or []
            matches=[arg for arg in args if Path(arg).name in EXPERIMENT_SCRIPTS or arg in EXPERIMENT_MODULES]
            if matches:
                # Record only recognized entry points, not potentially private full argv.
                processes.append({'pid':process.info['pid'],'name':process.info['name'],
                                  'entry_points':[Path(arg).name for arg in matches]})
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            unreadable+=1
    gpu={'available':False,'processes':[],'reason':None}
    try:
        result=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory',
                               '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=20)
        if result.returncode==0:
            gpu['available']=True
            for row in csv.reader(result.stdout.splitlines()):
                if row and row[0].strip().isdigit():
                    gpu['processes'].append({'pid':int(row[0]),'name':row[1].strip() if len(row)>1 else '',
                                             'used_memory_mib':row[2].strip() if len(row)>2 else None})
        else:
            gpu['reason']=f'nvidia-smi returned {result.returncode}'
    except (OSError,subprocess.TimeoutExpired) as error:
        gpu['reason']=type(error).__name__
    return {'utc':datetime.now(timezone.utc).isoformat(),'experiment_processes':processes,
            'unreadable_process_count':unreadable,'gpu_compute_query':gpu,
            'coverage':'Known repository experiment entry points and all NVIDIA compute processes at job boundaries; ordinary OS load and activity between snapshots are not excluded.'}


def assert_idle(snapshot,cuda_available=False):
    if snapshot['experiment_processes'] or snapshot['gpu_compute_query']['processes']:
        raise RuntimeError('Other experiment/GPU compute processes detected; profile only after they finish')
    if cuda_available and not snapshot['gpu_compute_query']['available']:
        raise RuntimeError('CUDA is available but GPU process inspection failed; cannot establish the requested idle boundary')


def probe_cuda():
    # A separate process avoids retaining a CUDA context in the orchestrator.
    code='''import json,torch
report={"available":False,"torch_version":torch.__version__,"torch_cuda":torch.version.cuda}
try:
    if torch.cuda.is_available():
        value=torch.ones(1,device="cuda")
        torch.cuda.synchronize()
        report.update(available=True,name=torch.cuda.get_device_name(0),device_count=torch.cuda.device_count())
    else: report["reason"]="torch.cuda.is_available() is false"
except Exception as error:
    report["reason"]=type(error).__name__+": "+str(error)
print(json.dumps(report))'''
    result=subprocess.run([sys.executable,'-c',code],cwd=ROOT,env=worker_environment(False),
                          capture_output=True,text=True,timeout=120)
    if result.returncode:
        raise RuntimeError('PyTorch/CUDA capability probe failed; see the interpreter/environment before profiling')
    return json.loads(result.stdout.strip().splitlines()[-1])


def step_interval_estimate(log_path,warmup_steps=3):
    """Optional host-wall approximation; seconds are stamped BEFORE validation.

    Therefore delta[i] contains validation/logging after row i-1 plus training
    i. Discard intervals adjacent to validation and the initial warmup region.
    This is neither a CUDA-event kernel time nor online forecasting latency.
    """
    with Path(log_path).open(newline='',encoding='utf-8') as handle:
        rows=list(csv.DictReader(handle))
    if not rows or not {'step','seconds','val_mse'}.issubset(rows[0]):
        raise ValueError('Timing approximation requires step, seconds and val_mse columns')
    steps=[int(row['step']) for row in rows]
    elapsed=[float(row['seconds']) for row in rows]
    if steps!=list(range(1,len(rows)+1)) or not all(math.isfinite(t) and t>=0 for t in elapsed):
        raise ValueError('Training timing log is noncontiguous or nonfinite')
    if any(right<left for left,right in zip(elapsed,elapsed[1:])):
        raise ValueError('Training cumulative seconds decreased')
    values=[];indices=[]
    for previous,current,delta in zip(rows,rows[1:],[b-a for a,b in zip(elapsed,elapsed[1:])]):
        if int(current['step'])<=warmup_steps or previous['val_mse'] or current['val_mse']:
            continue
        values.append(delta);indices.append(int(current['step']))
    return {'included_steps':indices,'seconds':values,'median_seconds':statistics.median(values) if values else None,
            'warmup_steps_excluded':warmup_steps,
            'interpretation':'Approximate training host-wall intervals excluding both endpoints with validation; includes Python, transfers, optimizer and preceding log overhead. Not kernel throughput.'}


def run_worker(config_path,output):
    import torch
    from rememtree.train import train
    from rememtree.utils import environment
    config=read_json(config_path);output=Path(output)
    expected_blocking='1' if config['debug'] else '0'
    if os.getenv('CUDA_LAUNCH_BLOCKING')!=expected_blocking or any(os.getenv(key)!='1' for key in THREAD_ENV):
        raise ValueError('Worker launch/debug/thread environment is not the declared protocol')
    if config['device']=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA worker has no CUDA device; no CPU fallback')
    torch.set_num_interop_threads(1)
    started=time.perf_counter()
    try:
        checkpoint=train(config,output/'training')
        if config['device']=='cuda':
            torch.cuda.synchronize()
        elapsed=time.perf_counter()-started
        save_json(output/'worker_timing.json',{'train_call_wall_seconds':elapsed,
            'checkpoint_sha256':sha256(checkpoint),'environment':environment(),
            'torch_interop_threads':torch.get_num_interop_threads(),
            'measurement':'Existing train call plus final device synchronization; includes loading/scaling, ridge, optimizer steps, validation, checkpoint saves and two validation reload predictions. Excludes interpreter imports.'})
    except BaseException as error:
        save_json(output/'worker_failure.json',{'type':type(error).__name__,'message':str(error)})
        raise


def launch_job(folder,config):
    folder=Path(folder)
    if folder.exists():
        raise FileExistsError(f'Refusing to overwrite profile job: {folder}')
    folder.mkdir(parents=True)
    save_json(folder/'requested_config.json',config)
    save_json(folder/'job_status.json',{'status':'running'})
    env=worker_environment(config['debug'])
    save_json(folder/'launch_environment.json',{key:env.get(key) for key in
        (*THREAD_ENV,'CUDA_LAUNCH_BLOCKING','CUBLAS_WORKSPACE_CONFIG','CUDA_VISIBLE_DEVICES','PYTHONHASHSEED')})
    command=[sys.executable,str(Path(__file__).resolve()),'--worker-config',str(folder/'requested_config.json'),
             '--worker-output',str(folder)]
    started=time.perf_counter()
    with (folder/'stdout_stderr.log').open('w',encoding='utf-8',buffering=1) as log:
        process=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    elapsed=time.perf_counter()-started
    save_json(folder/'process_timing.json',{'process_wall_seconds':elapsed,'returncode':process.returncode,
        'measurement':'Full fresh child process from launch to exit, including imports, full train workflow, validation and reload. No test inference.'})
    if process.returncode:
        save_json(folder/'job_status.json',{'status':'failed','returncode':process.returncode})
        raise RuntimeError(f'Training worker failed; preserved logs/partial artifacts: {folder}')


def validate_job(folder,config):
    from run_suite import validate_training
    folder=Path(folder)
    evidence=validate_training(folder/'training',config,'ReMemTree')
    timing=read_json(folder/'process_timing.json');worker=read_json(folder/'worker_timing.json')
    if timing['returncode']!=0 or worker['checkpoint_sha256']!=evidence['checkpoint_sha256']:
        raise ValueError('Profile timing/checkpoint identity mismatch')
    for value in (timing['process_wall_seconds'],worker['train_call_wall_seconds']):
        if not math.isfinite(value) or value<=0:
            raise ValueError('Missing/nonfinite profile timing')
    if worker['train_call_wall_seconds']>timing['process_wall_seconds']:
        raise ValueError('Train-call timing exceeds its containing process')
    env=worker['environment']
    if env['cuda_launch_blocking']!=('1' if config['debug'] else '0') or env['threads']!=1:
        raise ValueError('Profile worker debug/thread environment differs')
    if worker['torch_interop_threads']!=1 or env['cublas_workspace_config']!=':4096:8' or any(
        env['blas_thread_environment'].get(key)!='1' for key in THREAD_ENV[:4]):
        raise ValueError('Profile worker deterministic/thread policy differs')
    if config['device']=='cuda' and not env['cuda_available']:
        raise ValueError('CUDA timing was not measured on an available CUDA device')
    return {'process_wall_seconds':timing['process_wall_seconds'],
        'train_call_wall_seconds':worker['train_call_wall_seconds'],
        'checkpoint_sha256':evidence['checkpoint_sha256'],
        'step_interval_estimate':step_interval_estimate(folder/'training'/'train_log.csv')}


def summarize(records):
    conditions=[]
    for device,debug in CONDITIONS:
        rows=[row for row in records if row['device']==device and row['debug']==debug]
        complete=[row for row in rows if row['status']=='complete']
        conditions.append({'device':device,'debug':debug,'completed_repeats':len(complete),
            'skipped_repeats':len(rows)-len(complete),
            'process_wall_seconds':[row['process_wall_seconds'] for row in complete],
            'median_process_wall_seconds':statistics.median([row['process_wall_seconds'] for row in complete]) if complete else None,
            'train_call_wall_seconds':[row['train_call_wall_seconds'] for row in complete],
            'median_train_call_wall_seconds':statistics.median([row['train_call_wall_seconds'] for row in complete]) if complete else None})
    return conditions


def run_profile(output='results/device_profile',data_root='data',steps=20,repeats=3):
    output=Path(output).resolve();base=fixed_config(data_root,steps)
    if not isinstance(repeats,int) or isinstance(repeats,bool) or repeats<1:
        raise ValueError('repeats must be a positive integer')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Nonempty profile output is preserved; choose a NEW output directory')
    data_path=Path(base['data_root'])/'etth1.csv'
    if not data_path.is_file():
        raise FileNotFoundError('Fetch the real ETTh1 source before profiling; no automatic dataset substitution')
    data_hash=sha256(data_path)
    if data_hash!=ETTH1_SHA256:
        raise ValueError('ETTh1 CSV differs from the fixed official snapshot for this timing protocol')
    first_idle=inspect_idle();assert_idle(first_idle)
    cuda=probe_cuda();assert_idle(inspect_idle(),cuda['available'])
    source=source_identity()
    output.mkdir(parents=True,exist_ok=True)
    manifest={'format_version':1,'base_config':base,'repeats':repeats,'conditions':[
        {'device':device,'debug':debug} for device,debug in CONDITIONS],
        'cuda_probe':cuda,'source_sha256':source,'dataset_sha256':data_hash,'initial_idle_snapshot':first_idle,
        'host':{'platform':platform.platform(),'logical_cpus':psutil.cpu_count(),
                'physical_cpus':psutil.cpu_count(logical=False),'ram_bytes':psutil.virtual_memory().total},
        'order':'For repeat r rotate the four-condition list left by r mod 4; all child jobs are strictly sequential.',
        'same_seed_every_repeat':True,'primary_metric':'Full fresh-process wall seconds, not kernel throughput',
        'debug_meaning':'debug changes autograd anomaly detection and CUDA_LAUNCH_BLOCKING. Deterministic algorithms, cuDNN determinism and CUBLAS workspace policy stay enabled in both modes.',
        'test_policy':'Existing loader reads the complete CSV and constructs/checks split masks; no test forward pass, test loss, test checkpoint selection or test scoring is called.',
        'scope':'One ETTh1 FullBasis candidate0 configuration only. Not a comparison with TimeMixer, all datasets, all sizes, or the NumPy CPU online executor.'}
    save_json(output/'profile_manifest.json',manifest)
    save_json(output/'profile_status.json',{'status':'running'})
    records=[]
    try:
        for repeat in range(repeats):
            order=CONDITIONS[repeat%4:]+CONDITIONS[:repeat%4]
            for device,debug in order:
                name=f'repeat{repeat+1:02d}_{device}_debug_{"on" if debug else "off"}'
                identity={'repeat':repeat+1,'device':device,'debug':debug,'job':name}
                if device=='cuda' and not cuda['available']:
                    records.append({**identity,'status':'skipped','reason':cuda.get('reason','CUDA unavailable')})
                    save_json(output/'profile_progress.json',records)
                    continue
                before=inspect_idle();assert_idle(before,cuda['available'])
                folder=output/'runs'/name
                config={**base,'device':device,'debug':debug}
                print(json.dumps({'status':'starting',**identity}),flush=True)
                launch_job(folder,config)
                after=inspect_idle()
                save_json(folder/'idle_snapshots.json',{'before':before,'after':after})
                assert_idle(after,cuda['available'])
                record={**identity,'status':'complete',**validate_job(folder,config)}
                save_json(folder/'job_status.json',{'status':'complete'})
                records.append(record)
                save_json(output/'profile_progress.json',records)
        if source_identity()!=source or sha256(data_path)!=data_hash:
            raise ValueError('Source or dataset changed during the profile')
        report={'status':'complete','manifest_sha256':sha256(output/'profile_manifest.json'),
            'requested_jobs':4*repeats,'completed_jobs':sum(row['status']=='complete' for row in records),
            'skipped_jobs':sum(row['status']=='skipped' for row in records),'conditions':summarize(records),
            'runs':records,'interpretation':manifest['scope'],
            'isolation_limit':first_idle['coverage'],'test_predictions_produced':False}
        with (output/'profile_runs.csv').open('w',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=['repeat','device','debug','status',
                'process_wall_seconds','train_call_wall_seconds','reason'],extrasaction='ignore')
            writer.writeheader();writer.writerows(records)
        save_json(output/'profile_summary.json',report)
        save_json(output/'profile_status.json',{'status':'complete','summary_sha256':sha256(output/'profile_summary.json')})
        return report
    except BaseException as error:
        save_json(output/'profile_status.json',{'status':'failed','type':type(error).__name__,'message':str(error)})
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='results/device_profile')
    parser.add_argument('--data-root',default='data')
    parser.add_argument('--steps',type=int,choices=[20,30],default=20)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--worker-config',help=argparse.SUPPRESS)
    parser.add_argument('--worker-output',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker_config or args.worker_output:
        if not (args.worker_config and args.worker_output):
            parser.error('Both internal worker arguments are required')
        run_worker(args.worker_config,args.worker_output)
    else:
        report=run_profile(args.output,args.data_root,args.steps,args.repeats)
        print(json.dumps({'status':report['status'],'conditions':report['conditions']},indent=2))


if __name__=='__main__':
    main()
