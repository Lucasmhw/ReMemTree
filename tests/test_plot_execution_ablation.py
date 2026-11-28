"""Synthetic plotting records: structural and execution ablations stay distinct."""
from pathlib import Path

import pytest

from rememtree.plots import generate_all
from rememtree.utils import save_json, sha256


def record(root, model, label, checkpoint='same-trained-checkpoint', data='same-data', seed=20261127):
    folder=root/model
    save_json(folder/'metrics.json',{'dataset':'fixture','horizon':4,'seed':seed,
        'model':model,'suite_role':'ablation','mse':1.0,
        'checkpoint_sha256':checkpoint,'data_sha256':data,'config':{'ablation':label}})
    return folder


def execution_records(root):
    for model in ('adaptive','fixed_subtree','full_retain','uniform_16','base'):
        record(root,model,model)


def test_unlabelled_retrained_rows_do_not_change_valid_execution_figure(tmp_path):
    root=tmp_path/'results'
    execution_records(root)
    before=generate_all(root,tmp_path/'before',only={'F43'},strict=True)
    assert before['counts']=={'generated':1,'skipped':0,'error':0}
    # These have the same dataset/seed, but were independently retrained.
    record(root,'ContrastMatched/full_retain',None,checkpoint='new-structural-checkpoint')
    record(root,'ContrastMatched/adaptive',None,checkpoint='new-structural-checkpoint')
    after=generate_all(root,tmp_path/'after',only={'F43'},strict=True)
    assert after['counts']=={'generated':1,'skipped':0,'error':0}
    assert any('Excluded 2 unlabelled' in note for note in after['figures'][0]['notes'])
    old_png=next(path for path in before['figures'][0]['outputs'] if path.endswith('.png'))
    new_png=next(path for path in after['figures'][0]['outputs'] if path.endswith('.png'))
    assert sha256(Path(old_png))==sha256(Path(new_png))


@pytest.mark.parametrize('mutation',[
    {'checkpoint':'different-trained-checkpoint'}, {'data':'different-data'},
])
def test_labelled_mismatched_identity_still_skips(tmp_path,mutation):
    root=tmp_path/'results'
    execution_records(root)
    record(root,'bad_labelled_variant','new execution label',**mutation)
    manifest=generate_all(root,tmp_path/'figures',only={'F43'},strict=True)
    assert manifest['counts']=={'generated':0,'skipped':1,'error':0}
    assert 'must share checkpoint and data hashes' in manifest['figures'][0]['reason']


def test_no_labelled_execution_variants_cannot_manufacture_a_plot(tmp_path):
    root=tmp_path/'results'
    record(root,'ContrastMatched/full_retain',None)
    record(root,'ContrastMatched/adaptive',None)
    manifest=generate_all(root,tmp_path/'figures',only={'F43'},strict=True)
    assert manifest['counts']=={'generated':0,'skipped':1,'error':0}
    assert 'at least two recorded ablation labels' in manifest['figures'][0]['reason']
