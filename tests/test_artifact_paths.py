"""Read-only cross-machine audit mapping, with unchanged provenance and hashes."""
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest

from rememtree.artifact_paths import ArtifactPathMap,ENVIRONMENT_VARIABLE,load_path_map
from rememtree.data import load_dataset
from rememtree.evaluate_baseline import baseline_metrics
from rememtree.utils import save_json,sha256

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from verify_artifacts import verify_evaluation
from summarize_results import summarize


def test_component_boundaries_longest_prefix_and_foreign_syntax(tmp_path):
    root=tmp_path/'copy';data=tmp_path/'data elsewhere'
    mapping=ArtifactPathMap({'/server/repo':str(root),'/server/repo/data':str(data)})
    assert mapping.resolve('/server/repo/results/a/checkpoint.pt').path==root/'results/a/checkpoint.pt'
    assert mapping.resolve('/server/repo/data/unit.csv').path==data/'unit.csv'
    assert not mapping.resolve('/server/repository/file').mapping_applied
    assert not mapping.resolve('/SERVER/repo/file').mapping_applied
    windows=ArtifactPathMap({r'Z:\Server\Repo':str(root)})
    assert windows.resolve('z:/server/REPO/results/checkpoint.pt').path==root/'results/checkpoint.pt'
    assert not windows.resolve('Z:/Server/Repository/checkpoint.pt').mapping_applied
    relative=ArtifactPathMap({'results':str(root)})
    assert relative.resolve(r'results\train\checkpoint.pt').path==root/'train/checkpoint.pt'


def test_invalid_or_escaping_maps_fail(tmp_path):
    with pytest.raises(ValueError,match='absolute'):
        ArtifactPathMap({'/server/repo':'relative/destination'})
    with pytest.raises(ValueError,match='Duplicate normalized'):
        ArtifactPathMap({'/server/repo':str(tmp_path),'/server/repo/':str(tmp_path)})
    with pytest.raises(ValueError,match='Duplicate artifact'):
        ArtifactPathMap.from_json('{"a":"/x","a":"/y"}')
    with pytest.raises(ValueError,match='JSON object'): ArtifactPathMap.from_json('[]')
    with pytest.raises(ValueError,match='parent traversal'):
        ArtifactPathMap({'/server/repo':str(tmp_path)}).resolve('/server/repo/../private/checkpoint.pt')
    with pytest.raises(ValueError,match='Drive-relative'):
        ArtifactPathMap({r'C:relative':str(tmp_path)})


def test_mapped_symlink_cannot_escape_destination(tmp_path):
    target=tmp_path/'copy';target.mkdir()
    outside=tmp_path/'outside';outside.mkdir()
    try: (target/'link').symlink_to(outside,target_is_directory=True)
    except OSError: pytest.skip('Host does not permit creating a directory symlink')
    with pytest.raises(ValueError,match='escaped'):
        ArtifactPathMap({'/server/repo':str(target)}).resolve('/server/repo/link/checkpoint.pt')


@pytest.fixture
def copied_artifacts(tmp_path):
    local=tmp_path/'copied repository';data=local/'data';data.mkdir(parents=True)
    t=np.arange(50)
    pd.DataFrame({'date':t.astype(str),'a':np.sin(t/5),'b':np.cos(t/6)}).to_csv(data/'unit.csv',index=False)
    segments,scaler,manifest=load_dataset('unit',data,32,2)
    segment=segments['test'];T=segment.n_origins;p=2
    folder=local/'results'/'evaluation';folder.mkdir(parents=True)
    checkpoint=local/'results'/'train'/'checkpoint.pt';checkpoint.parent.mkdir()
    checkpoint.write_bytes(b'checkpoint-content-identity-for-path-audit-fixture')
    # Keep a foreign POSIX absolute source on every host, without traversing
    # /root (which unprivileged Linux CI cannot stat). Never create this path.
    old=f'/rememtree-missing-artifact-{uuid4().hex}'
    assert not Path(old).exists()
    cfg={'dataset':'unit','seed':17,'horizon':2,'lookback':32,'data_root':old+'/data'}
    prediction=np.zeros((T,p));truth=segment.raw[2:]
    origins=np.arange(T)+segment.global_start
    np.savez(folder/'predictions.npz',y_true=(truth-scaler.mean)/scaler.std,y_pred=prediction*np.sqrt(p),
        raw_y_true=truth,raw_y_pred=scaler.inverse(prediction),model_y_true=segment.y[2:],model_y_pred=prediction,
        origin=origins,target_index=origins+2,target_date=segment.dates[2:].astype(str))
    metric=baseline_metrics(prediction,segment,scaler)
    metric.update(dataset='unit',seed=17,horizon=2,model='adaptive',split='test',suite_role='benchmark',
        config=cfg,n_origins=T,column_order=manifest['columns'],data_sha256=manifest['sha256'],
        checkpoint_path=old+'/results/train/checkpoint.pt',checkpoint_sha256=sha256(checkpoint),
        resource_cost=1.,total_objective=metric['model_sse_sum']+1.)
    save_json(folder/'metrics.json',metric);save_json(folder/'data_manifest.json',manifest)
    save_json(folder/'config.json',cfg)
    save_json(folder/'reload_check.json',{'passed':True,'max_abs_diff':0,'rtol':0,'atol':0,
        'verified_on':'test','predictions_checked':T,'checkpoint_sha256':sha256(checkpoint)})
    return local,folder,checkpoint,old


def test_no_mapping_preserves_existing_failure_and_optional_source_behavior(copied_artifacts,monkeypatch):
    _,folder,checkpoint,_=copied_artifacts
    monkeypatch.delenv(ENVIRONMENT_VARIABLE,raising=False)
    assert not load_path_map().enabled
    raw='/unavailable/source/checkpoint.pt'
    assert ArtifactPathMap().resolve(raw).path==Path(raw)
    with pytest.raises(ValueError,match='checkpoint unavailable'): verify_evaluation(folder)
    # Legacy no-map behavior: an explicit local checkpoint is accepted while an
    # unavailable source CSV remains explicitly unverified, never marked true.
    report=verify_evaluation(folder,checkpoint=checkpoint)
    assert report['source_targets_verified'] is False


def test_migration_and_summarizer_inherit_env_without_rewriting_json(copied_artifacts,monkeypatch,tmp_path):
    local,folder,_,old=copied_artifacts
    originals={path:sha256(path) for path in folder.glob('*.json')}
    monkeypatch.setenv(ENVIRONMENT_VARIABLE,json.dumps({old:str(local)}))
    report=verify_evaluation(folder)
    assert report['source_targets_verified'] is True
    assert report['path_resolution']['checkpoint']['mapping_applied'] is True
    assert report['path_resolution']['checkpoint']['recorded'].startswith(old)
    assert report['path_resolution']['data_root']['actual_path']==str(local/'data')
    assert report['path_resolution']['recorded_checkpoint_path']==old+'/results/train/checkpoint.pt'
    table=summarize(local/'results',tmp_path/'summary')
    assert len(table)==1
    evidence=json.loads((tmp_path/'summary'/'evidence_manifest.json').read_text())
    assert evidence['evaluations'][0]['source_targets_verified'] is True
    assert {path:sha256(path) for path in originals}==originals


def test_mapping_never_bypasses_checkpoint_or_source_integrity(copied_artifacts,monkeypatch):
    local,folder,checkpoint,old=copied_artifacts
    monkeypatch.setenv(ENVIRONMENT_VARIABLE,json.dumps({old:str(local)}))
    original=checkpoint.read_bytes();checkpoint.write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError,match='Checkpoint hash mismatch'): verify_evaluation(folder)
    checkpoint.write_bytes(original)
    csv=local/'data'/'unit.csv';csv.write_bytes(csv.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='Source CSV hash mismatch'): verify_evaluation(folder)
    csv.unlink()
    with pytest.raises(ValueError,match='requires source CSV verification'): verify_evaluation(folder)


def test_unmatched_mapping_cannot_fall_back_to_basename(copied_artifacts,monkeypatch):
    local,folder,checkpoint,_=copied_artifacts
    monkeypatch.setenv(ENVIRONMENT_VARIABLE,json.dumps({'/some/other/root':str(local)}))
    with pytest.raises(ValueError,match='checkpoint unavailable'): verify_evaluation(folder)
    with pytest.raises(ValueError,match='requires source CSV verification'):
        verify_evaluation(folder,checkpoint=checkpoint)


def test_cli_map_file_does_not_require_shell_json_escaping(copied_artifacts,tmp_path,monkeypatch):
    local,folder,_,old=copied_artifacts
    monkeypatch.delenv(ENVIRONMENT_VARIABLE,raising=False)
    mapping_file=tmp_path/'map.json'
    mapping_file.write_text(json.dumps({old:str(local)}),encoding='utf-8-sig')
    before=sha256(folder/'metrics.json')
    environment=dict(os.environ);environment['PYTHONPATH']=str(ROOT/'src')
    result=subprocess.run([sys.executable,str(ROOT/'scripts'/'verify_artifacts.py'),
        '--results',str(local/'results'),'--path-map-file',str(mapping_file)],
        capture_output=True,text=True,env=environment,check=True)
    assert 'Verified 1 evaluations' in result.stdout
    assert sha256(folder/'metrics.json')==before
