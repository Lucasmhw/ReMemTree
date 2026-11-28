"""Source identity and chronological read boundaries of the offline probe."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from rememtree.model import ModelConfig,ReMemTree

spec=importlib.util.spec_from_file_location('phase1_probe',Path(__file__).parents[1]/'scripts/probe_phase1_representations.py')
probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)


def fixture_payload(root):
    data=root/'data';data.mkdir()
    values=np.arange(80,dtype=float).reshape(40,2)
    frame=pd.DataFrame(values,columns=['a','b'])
    frame.insert(0,'date',np.arange(40));frame.to_csv(data/'etth1.csv',index=False)
    source={'dataset':'etth1','sha256':probe.hash_file(data/'etth1.csv'),
            'columns':['date','a','b'],'rows':40}
    (data/'etth1.source.json').write_text(json.dumps(source),encoding='utf-8')
    config={'dataset':'etth1','seed':probe.SEED,'horizon':4,'lookback':2,'data_root':'data',
            'basis':'complete','selection_metric':'standardized_unclipped_mse','split':'ratio'}
    model=ReMemTree(ModelConfig(p=2,lookback=2,feature_dim=3,state_dim=4,basis='complete',r_y=6))
    info={'dataset':'etth1','sha256':source['sha256'],'columns':['a','b'],'p':2,
          'split':'ratio','boundaries':[0,28,32,40],'lookback':2,'horizon':4,'source':copy.deepcopy(source),
          'scaler':{'mean':values[:28].mean(0).tolist(),'std':values[:28].std(0).tolist(),'clip':6}}
    payload={'model_config':model.cfg.to_dict(),'state_dict':model.state_dict(),
             'training_config':config,'data_manifest':info}
    path=root/'selected.pt';torch.save(payload,path)
    entry={'dataset':'etth1','horizon':4,'seed':probe.SEED,'model':'ReMemTree',
           'checkpoint':'selected.pt','checkpoint_sha256':probe.hash_file(path)}
    return payload,model.cfg,entry


def test_verified_prefix_parses_no_test_rows_and_preserves_origin_alignment(tmp_path,monkeypatch):
    payload,cfg,_=fixture_payload(tmp_path)
    # Test-period values are deliberately nonnumeric; parsing them as labels
    # would fail. Re-pin identity as this is a wholly synthetic fixture.
    csv_path=tmp_path/'data/etth1.csv'
    lines=csv_path.read_text().splitlines()
    for row in range(32,40):lines[row+1]=f'{row},UNREAD_TEST,UNREAD_TEST'
    csv_path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    checksum=probe.hash_file(csv_path)
    payload['data_manifest']['sha256']=checksum
    payload['data_manifest']['source']['sha256']=checksum
    (tmp_path/'data/etth1.source.json').write_text(json.dumps(payload['data_manifest']['source']),encoding='utf-8')
    actual_read=pd.read_csv;calls=[]
    def read_prefix(*args,**kwargs):
        calls.append(kwargs.get('nrows'));return actual_read(*args,**kwargs)
    monkeypatch.setattr(probe.pd,'read_csv',read_prefix)
    segments,scaler,evidence=probe.load_verified_prefix(tmp_path,payload,cfg)
    assert calls==[32] and set(segments)=={'train','val'}
    assert len(segments['train'].y)==28 and len(segments['val'].y)==4
    assert segments['val'].global_start==28 and evidence['parsed_nrows']==32
    assert np.array_equal(segments['train'].raw[4],np.array([8.,9.]))
    np.testing.assert_array_equal(segments['train'].y[4],scaler.transform(np.array([8.,9.])))
    assert np.isfinite(segments['train'].y).all()


@pytest.mark.parametrize('relative',['../escape.pt','nested/../../escape.pt','/escape.pt',
                                     r'C:\escape.pt',r'..\escape.pt'])
def test_artifact_paths_cannot_escape_phase1_root(tmp_path,relative):
    with pytest.raises(ValueError,match='within'):
        probe.within(tmp_path,relative)


def test_checkpoint_sha_is_verified_before_deserialization(tmp_path,monkeypatch):
    _,_,entry=fixture_payload(tmp_path)
    with (tmp_path/'selected.pt').open('ab') as stream:stream.write(b'changed')
    def forbidden_load(_path):raise AssertionError('Do not deserialize before checking identity')
    monkeypatch.setattr(probe,'checkpoint_load',forbidden_load)
    with pytest.raises(ValueError,match='Checkpoint SHA'):
        probe.load_verified_checkpoint(tmp_path,entry)


@pytest.mark.parametrize('field,value',[('readout_mode','directional'),('encoder_init','unit_norm')])
def test_checkpoint_mechanism_mismatch_rejected(tmp_path,field,value):
    payload,cfg,entry=fixture_payload(tmp_path)
    changed=ReMemTree(ModelConfig(**{**cfg.to_dict(),field:value}))
    payload['model_config']=changed.cfg.to_dict();payload['state_dict']=changed.state_dict()
    torch.save(payload,tmp_path/'selected.pt');entry['checkpoint_sha256']=probe.hash_file(tmp_path/'selected.pt')
    with pytest.raises(ValueError,match='complete/shared/legacy'):
        probe.load_verified_checkpoint(tmp_path,entry)


@pytest.mark.parametrize('field,value',[('dataset','weather_clean'),('columns',['date','b','a']),('rows',41)])
def test_source_identity_cannot_silently_change(tmp_path,field,value):
    payload,cfg,_=fixture_payload(tmp_path)
    source=copy.deepcopy(payload['data_manifest']['source']);source[field]=value
    (tmp_path/'data/etth1.source.json').write_text(json.dumps(source),encoding='utf-8')
    with pytest.raises(ValueError,match='source identity'):
        probe.load_verified_prefix(tmp_path,payload,cfg)


def test_registry_discovery_requires_five_unique_first_seed_clean_sources(tmp_path):
    rows=[]
    for dataset in probe.DATASETS:
        rows.append({'dataset':dataset,'model':'ReMemTree','seed':probe.SEED,'horizon':4,
                     'checkpoint':f'results/{dataset}/checkpoint.pt','checkpoint_sha256':'unused'})
    first=tmp_path/probe.REGISTRIES[0];second=tmp_path/probe.REGISTRIES[1]
    first.parent.mkdir(parents=True);second.parent.mkdir(parents=True)
    raw={'dataset':'weather','model':'ReMemTree','seed':probe.SEED,'horizon':4,
         'checkpoint':'../must_not_be_used.pt'}
    first.write_text(json.dumps(rows[:-1]+[raw]),encoding='utf-8')
    second.write_text(json.dumps(rows[-1:]),encoding='utf-8')
    assert [r['dataset'] for r in probe.discover_checkpoints(tmp_path)]==list(probe.DATASETS)
    first.write_text(json.dumps(rows[:-1]+[rows[0]]),encoding='utf-8')
    with pytest.raises(ValueError,match='Duplicate'):
        probe.discover_checkpoints(tmp_path)


def test_output_cannot_overwrite_phase1_artifacts(tmp_path):
    with pytest.raises(ValueError,match='read-only'):
        probe.run(tmp_path,tmp_path/'reports/diagnosis.json')
