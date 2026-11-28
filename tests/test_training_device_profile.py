"""No hardware benchmarking here: mocked workers test timing protocol integrity."""
import csv
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import profile_training_device as profile
from rememtree.utils import save_json,sha256


def idle_snapshot():
    return {'experiment_processes':[],'gpu_compute_query':{'available':True,'processes':[]},
            'coverage':'mock boundary inspection, not host-wide isolation'}


def test_fixed_config_matches_declared_candidate0_and_forces_debug_environment(tmp_path,monkeypatch):
    spec=yaml.safe_load((ROOT/'configs'/'full_basis_suite.yaml').read_text())
    candidate={**spec['defaults'],**spec['training_candidates'][0]}
    config=profile.fixed_config(tmp_path)
    for key,value in candidate.items():
        if key not in {'data_root','device','debug','steps'}:
            assert config[key]==value
    assert config['steps']==20 and config['seed']==20261127 and config['suite_role']=='hardware_debug'
    monkeypatch.setenv('CUDA_LAUNCH_BLOCKING','1')
    off=profile.worker_environment(False);on=profile.worker_environment(True)
    assert off['CUDA_LAUNCH_BLOCKING']=='0' and on['CUDA_LAUNCH_BLOCKING']=='1'
    assert all(off[key]==on[key]=='1' for key in profile.THREAD_ENV)
    assert off['CUBLAS_WORKSPACE_CONFIG']==on['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    with pytest.raises(ValueError): profile.fixed_config(tmp_path,15)


def test_step_deltas_exclude_previous_validation_not_just_current(tmp_path):
    log=tmp_path/'train_log.csv'
    # Timestamp is taken before validation: the 100 seconds occur in delta 2.
    with log.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=['step','seconds','val_mse'])
        writer.writeheader()
        for step,seconds in enumerate([1.,102.,103.,104.,105.,156.,157.],1):
            writer.writerow({'step':step,'seconds':seconds,'val_mse':1. if step in (1,5) else ''})
    report=profile.step_interval_estimate(log,warmup_steps=0)
    assert report['included_steps']==[3,4,7]
    assert report['seconds']==[1.,1.,1.] and report['median_seconds']==1.
    log.write_text('step,seconds,val_mse\n1,2,1\n2,1,\n')
    with pytest.raises(ValueError,match='decreased'): profile.step_interval_estimate(log)
    log.write_text('step,seconds\n1,1\n')
    with pytest.raises(ValueError,match='columns'): profile.step_interval_estimate(log)


def test_idle_gate_refuses_other_experiments_or_compute_processes():
    for key in ('experiment_processes','gpu_compute_query'):
        snapshot=idle_snapshot()
        if key=='experiment_processes': snapshot[key]=[{'pid':42}]
        else: snapshot[key]['processes']=[{'pid':43}]
        with pytest.raises(RuntimeError,match='Other experiment'): profile.assert_idle(snapshot)
    snapshot=idle_snapshot();snapshot['gpu_compute_query']['available']=False
    profile.assert_idle(snapshot,cuda_available=False)
    with pytest.raises(RuntimeError,match='inspection failed'): profile.assert_idle(snapshot,cuda_available=True)


@pytest.fixture
def mocked_profile(tmp_path,monkeypatch):
    data=tmp_path/'data';data.mkdir();(data/'etth1.csv').write_text('mock-source-not-a-benchmark')
    monkeypatch.setattr(profile,'ETTH1_SHA256',sha256(data/'etth1.csv'))
    monkeypatch.setattr(profile,'inspect_idle',idle_snapshot)
    monkeypatch.setattr(profile,'source_identity',lambda:{'fixed.py':'fixed-hash'})
    monkeypatch.setattr(profile,'probe_cuda',lambda:{'available':True,'name':'mock CUDA, no real run'})
    calls=[]
    def launch(folder,config):
        assert not folder.exists()
        folder.mkdir(parents=True)
        calls.append(dict(config))
        save_json(folder/'requested_config.json',config)
    def validate(folder,config):
        assert profile.read_json(folder/'requested_config.json')==config
        return {'process_wall_seconds':10. if config['device']=='cpu' else 12.,
                'train_call_wall_seconds':9. if config['device']=='cpu' else 11.,
                'checkpoint_sha256':'mock-only','step_interval_estimate':{'median_seconds':None}}
    monkeypatch.setattr(profile,'launch_job',launch)
    monkeypatch.setattr(profile,'validate_job',validate)
    return data,tmp_path/'profile',calls


def test_all_four_conditions_are_serial_same_seed_and_summarized(mocked_profile):
    data,output,calls=mocked_profile
    report=profile.run_profile(output,data)
    assert report['requested_jobs']==report['completed_jobs']==12 and report['skipped_jobs']==0
    assert report['test_predictions_produced'] is False
    assert len(calls)==12
    for config in calls:
        assert {key:value for key,value in config.items() if key not in {'device','debug'}}==profile.fixed_config(data)
    expected=[]
    for repeat in range(3):
        expected.extend(profile.CONDITIONS[repeat:]+profile.CONDITIONS[:repeat])
    assert [(cfg['device'],cfg['debug']) for cfg in calls]==expected
    assert all(condition['completed_repeats']==3 for condition in report['conditions'])
    assert [condition['median_process_wall_seconds'] for condition in report['conditions']]==[10.,12.,10.,12.]
    assert profile.read_json(output/'profile_status.json')['status']=='complete'
    before=sha256(output/'profile_summary.json')
    with pytest.raises(FileExistsError,match='NEW output'): profile.run_profile(output,data)
    assert sha256(output/'profile_summary.json')==before


def test_unavailable_cuda_is_explicitly_skipped_never_replaced(mocked_profile,monkeypatch):
    data,output,calls=mocked_profile
    monkeypatch.setattr(profile,'probe_cuda',lambda:{'available':False,'reason':'CPU-only mock interpreter'})
    report=profile.run_profile(output,data)
    assert report['completed_jobs']==report['skipped_jobs']==6
    assert len(calls)==6 and {cfg['device'] for cfg in calls}=={'cpu'}
    for condition in report['conditions']:
        if condition['device']=='cuda':
            assert condition['median_process_wall_seconds'] is None
            assert condition['process_wall_seconds']==[] and condition['skipped_repeats']==3


def test_failure_preserves_partial_and_never_emits_completion(mocked_profile,monkeypatch):
    data,output,_=mocked_profile
    def fail(folder,config):
        folder.mkdir(parents=True);(folder/'stdout_stderr.log').write_text('partial evidence')
        raise RuntimeError('mock training failure')
    monkeypatch.setattr(profile,'launch_job',fail)
    with pytest.raises(RuntimeError,match='mock training failure'): profile.run_profile(output,data)
    assert profile.read_json(output/'profile_status.json')['status']=='failed'
    assert not (output/'profile_summary.json').exists()
    assert next(output.rglob('stdout_stderr.log')).read_text()=='partial evidence'


def test_source_changed_mid_profile_is_not_reported_complete(mocked_profile,monkeypatch):
    data,output,_=mocked_profile
    calls=iter([{'source':'before'},{'source':'after'}])
    monkeypatch.setattr(profile,'source_identity',lambda:next(calls))
    with pytest.raises(ValueError,match='changed during'): profile.run_profile(output,data,repeats=1)
    assert profile.read_json(output/'profile_status.json')['status']=='failed'
    assert not (output/'profile_summary.json').exists()


def test_process_launcher_uses_fresh_interpreter_and_retains_failure(tmp_path,monkeypatch):
    captured=[]
    def fake_run(command,**kwargs):
        captured.append((command,kwargs['env']))
        kwargs['stdout'].write('mock worker error\n')
        return SimpleNamespace(returncode=3)
    monkeypatch.setattr(profile.subprocess,'run',fake_run)
    folder=tmp_path/'one';config={**profile.fixed_config(tmp_path),'device':'cuda','debug':False}
    with pytest.raises(RuntimeError,match='preserved logs'): profile.launch_job(folder,config)
    command,env=captured[0]
    assert command[0]==sys.executable and '--worker-config' in command
    assert env['CUDA_LAUNCH_BLOCKING']=='0'
    assert profile.read_json(folder/'job_status.json')['status']=='failed'
    assert profile.read_json(folder/'process_timing.json')['returncode']==3
    assert 'mock worker error' in (folder/'stdout_stderr.log').read_text()
    with pytest.raises(FileExistsError): profile.launch_job(folder,config)


def test_worker_calls_only_existing_train_and_records_complete_call_timer(tmp_path,monkeypatch):
    import importlib
    import torch
    training=importlib.import_module('rememtree.train')
    utils=importlib.import_module('rememtree.utils')
    config={**profile.fixed_config(tmp_path),'device':'cpu','debug':False}
    config_path=tmp_path/'config.json';save_json(config_path,config)
    for key,value in profile.worker_environment(False).items():
        if key in profile.THREAD_ENV or key=='CUDA_LAUNCH_BLOCKING':
            monkeypatch.setenv(key,value)
    calls=[]
    def fake_train(received,output):
        calls.append((received,output));output.mkdir(parents=True)
        checkpoint=output/'checkpoint.pt';checkpoint.write_bytes(b'mock checkpoint')
        return checkpoint
    monkeypatch.setattr(training,'train',fake_train)
    monkeypatch.setattr(torch,'set_num_interop_threads',lambda value:None)
    monkeypatch.setattr(torch,'get_num_interop_threads',lambda:1)
    monkeypatch.setattr(utils,'environment',lambda:{'test_environment':True})
    output=tmp_path/'worker'
    profile.run_worker(config_path,output)
    assert calls==[(config,output/'training')]
    report=profile.read_json(output/'worker_timing.json')
    assert report['train_call_wall_seconds']>0
    assert report['checkpoint_sha256']==sha256(output/'training'/'checkpoint.pt')
    assert report['torch_interop_threads']==1
    assert not list(output.rglob('predictions.npz'))


def test_completed_job_validation_binds_timing_checkpoint_and_environment(tmp_path,monkeypatch):
    import run_suite
    config={**profile.fixed_config(tmp_path),'device':'cpu','debug':False}
    calls=[]
    def fake_validate(folder,requested,model):
        calls.append((folder,requested,model));return {'checkpoint_sha256':'fixed-checkpoint'}
    monkeypatch.setattr(run_suite,'validate_training',fake_validate)
    save_json(tmp_path/'process_timing.json',{'returncode':0,'process_wall_seconds':10.})
    worker={'train_call_wall_seconds':9.,'checkpoint_sha256':'fixed-checkpoint','torch_interop_threads':1,
        'environment':{'cuda_launch_blocking':'0','threads':1,'cublas_workspace_config':':4096:8',
                       'blas_thread_environment':{key:'1' for key in profile.THREAD_ENV[:4]}}}
    save_json(tmp_path/'worker_timing.json',worker)
    (tmp_path/'training').mkdir()
    (tmp_path/'training'/'train_log.csv').write_text('step,seconds,val_mse\n1,1,2\n2,2,\n3,3,1\n')
    evidence=profile.validate_job(tmp_path,config)
    assert calls==[(tmp_path/'training',config,'ReMemTree')]
    assert evidence['process_wall_seconds']==10. and evidence['checkpoint_sha256']=='fixed-checkpoint'
    assert evidence['step_interval_estimate']['median_seconds'] is None
    worker['environment']['cuda_launch_blocking']='1';save_json(tmp_path/'worker_timing.json',worker)
    with pytest.raises(ValueError,match='debug/thread'): profile.validate_job(tmp_path,config)
    worker['environment']['cuda_launch_blocking']='0';worker['checkpoint_sha256']='wrong'
    save_json(tmp_path/'worker_timing.json',worker)
    with pytest.raises(ValueError,match='identity'): profile.validate_job(tmp_path,config)
