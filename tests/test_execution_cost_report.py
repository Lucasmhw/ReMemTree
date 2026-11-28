"""Accounting/rejection tests; synthetic fixtures are not research evidence."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from compare_execution_costs import compare
from test_suite_audit import evaluation_fixture
from test_summary_scopes import rewrite_consistent
from rememtree.utils import save_json


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def cost_fixture(root, model, seed, *, clip=3., lm=.01, lc=.02, cheap=False):
    folder = evaluation_fixture(root / f'seed{seed}', model)
    metric = read(folder / 'metrics.json')
    metric['seed'] = metric['config']['seed'] = seed
    metric['basis'] = metric['config']['basis'] = 'complete' if model.startswith('FullBasis/') else 'contrast'
    metric['config'].update(lambda_M=lm, lambda_C=lc, eta=.01,
                            epoch_blocks=128 if model.endswith('adaptive_tuned') else 8)
    metric.update(checkpoint_io_priced=False, state_deletion_allowance_in_update_units=True,
        cost_caveat='fixture numerical payload only', initialization_caveat='fixture init/tail included',
        work_unit_model={'unit_definition':'float64_word=8_bytes; scalar_unit=1',
                         'state_update_units':2, 'G':200 if model.endswith('adaptive_tuned') else 100},
        cleanup_retained_payload_word_steps=2., total_operation_units=10. if cheap else 20.)
    memory = np.full(3, 8. if cheap else 16.)
    metric['resource_cost'] = lm * (memory.sum()/8 + 2) + lc * metric['total_operation_units']
    metric['total_objective'] = metric['model_sse_sum'] + metric['resource_cost']
    save_json(folder / 'metrics.json', metric)
    pd.DataFrame({'origin':[5,6,7], 'memory_bytes':memory}).to_csv(folder / 'trace.csv', index=False)
    if clip != 3:
        rewrite_consistent(folder, clip=clip)
        metric = read(folder / 'metrics.json')
        metric['basis'] = metric['config']['basis']
        save_json(folder / 'metrics.json', metric)
    return folder


def complete_family(root, prefix='', seeds=(7,8,9), clip=3.):
    folders = {}
    for seed in seeds:
        for name in ('adaptive','adaptive_tuned','full_retain','uniform_4','uniform_16'):
            model = prefix + name
            folders[model,seed] = cost_fixture(root, model, seed, clip=clip,
                                              cheap=name in ('adaptive','adaptive_tuned'))
    return folders


def get_group(report, model='adaptive', reference='full_retain'):
    return next(g for g in report['groups'] if g['model']==model and g['reference']==reference)


def test_all_original_and_fullbasis_pairs_complete_without_cross_clip_mixing(tmp_path):
    complete_family(tmp_path / 'original')
    complete_family(tmp_path / 'full', prefix='FullBasis/', clip=6.)
    report = compare(tmp_path, tmp_path / 'report', expected_seeds=(7,8,9))
    assert report['evaluations_verified'] == 30
    assert report['complete_groups'] == 12
    assert report['matched_pair_rows'] == 36
    old = get_group(report)['aggregation']
    new = get_group(report,'FullBasis/adaptive','FullBasis/full_retain')['aggregation']
    assert old['clip'] == 3 and new['clip'] == 6
    assert old['mean_loss_delta'] == 0
    assert old['mean_memory_bill_delta'] == pytest.approx(-.03)
    assert old['mean_work_bill_delta'] == pytest.approx(-.2)
    assert old['mean_resource_cost_delta'] == pytest.approx(-.23)
    assert old['mean_total_objective_delta'] == pytest.approx(-.23)
    assert old['mean_total_objective_ratio'] < 1
    # E and G differ for tuned, but neither changes the unit billing definition.
    assert get_group(report,'adaptive_tuned')['complete']
    assert get_group(report,'FullBasis/adaptive_tuned','FullBasis/full_retain')['complete']
    table = pd.read_csv(tmp_path / 'report' / 'execution_cost_pairs.csv')
    assert len(table) == 36 and set(table.status) == {'paired'}
    text = (tmp_path / 'report' / 'EXECUTION_COSTS.md').read_text(encoding='utf-8')
    assert '不是完整硬件' in text and 'FullBasis/adaptive_tuned' in text


def test_both_sides_missing_same_seed_must_not_become_complete(tmp_path):
    complete_family(tmp_path, seeds=(7,8))
    report = compare(tmp_path, tmp_path / 'report', expected_seeds=(7,8,9))
    assert report['complete_groups'] == 0
    group = get_group(report)
    assert group['paired_seeds'] == [7,8]
    assert group['aggregation'] is None and 'missing' in group['reason']


def test_unexpected_extra_seed_not_silently_selected_away(tmp_path):
    complete_family(tmp_path, seeds=(7,8,9,10))
    report = compare(tmp_path, tmp_path / 'report', expected_seeds=(7,8,9))
    assert report['complete_groups'] == 0
    assert get_group(report)['aggregation'] is None


def test_null_cost_marks_pair_unavailable_and_blocks_partial_seed_average(tmp_path):
    folders = complete_family(tmp_path)
    folder = folders['adaptive',8]
    metric = read(folder / 'metrics.json')
    metric['resource_cost'] = metric['total_objective'] = None
    save_json(folder / 'metrics.json', metric)
    report = compare(tmp_path, tmp_path / 'report', expected_seeds=(7,8,9))
    group = get_group(report)
    assert not group['complete'] and group['aggregation'] is None
    assert group['paired_seeds'] == [7,9]
    assert 'missing/null' in group['reason']
    assert get_group(report,'adaptive_tuned')['complete']


@pytest.mark.parametrize('field',['checkpoint','price','billing','target','date','clip','columns'])
def test_pair_identity_and_billing_mismatch_never_reported_as_paired(tmp_path, field):
    folders = complete_family(tmp_path)
    folder = folders['full_retain',7]
    metric = read(folder / 'metrics.json')
    if field == 'checkpoint':
        from rememtree.utils import sha256
        checkpoint = tmp_path / 'another.pt'
        checkpoint.write_bytes(b'different fixture checkpoint')
        metric['checkpoint_path'], metric['checkpoint_sha256'] = str(checkpoint), sha256(checkpoint)
        check = read(folder / 'reload_check.json')
        check['checkpoint_sha256'] = sha256(checkpoint)
        save_json(folder / 'reload_check.json',check)
    elif field == 'price':
        metric['config']['lambda_C'] *= 2
        metric['resource_cost'] += .02 * metric['total_operation_units']
        metric['total_objective'] = metric['model_sse_sum'] + metric['resource_cost']
    elif field == 'billing':
        metric['work_unit_model']['state_update_units'] += 1
    save_json(folder / 'metrics.json',metric)
    if field in ('target','date','clip','columns'):
        kwargs = {'target':{'reverse_labels':True}, 'date':{'different_dates':True},
                  'clip':{'clip':6.}, 'columns':{'different_columns':True}}[field]
        rewrite_consistent(folder, **kwargs)
        metric = read(folder / 'metrics.json')
        metric['basis'] = 'contrast'
        save_json(folder / 'metrics.json',metric)
    report = compare(tmp_path, tmp_path / 'report', expected_seeds=(7,8,9))
    group = get_group(report)
    assert not group['complete'] and group['aggregation'] is None
    assert group['paired_seeds'] == [8,9]
    assert 'mismatch' in group['reason']


def test_each_seed_can_be_valid_but_different_clip_seeds_never_averaged(tmp_path):
    for seed in (7,8,9):
        complete_family(tmp_path, seeds=(seed,), clip=6. if seed==9 else 3.)
    report = compare(tmp_path, tmp_path / 'report', expected_seeds=(7,8,9))
    group = get_group(report)
    assert group['paired_seeds'] == [7,8,9]
    assert group['aggregation'] is None
    assert 'no cross-protocol average' in group['reason']


def test_corrupt_ledger_is_error_not_a_missing_cost_or_false_gain(tmp_path):
    folders = complete_family(tmp_path)
    folder = folders['adaptive',7]
    trace = pd.read_csv(folder / 'trace.csv')
    trace['memory_bytes'] *= 5
    trace.to_csv(folder / 'trace.csv',index=False)
    with pytest.raises(ValueError,match='ledger does not reconstruct'):
        compare(tmp_path,tmp_path/'report',expected_seeds=(7,8,9))


@pytest.mark.parametrize('missing',['trace','cleanup_retained_payload_word_steps','work_unit_model'])
def test_missing_ledger_material_is_explicitly_unpaired(tmp_path,missing):
    folders=complete_family(tmp_path)
    folder=folders['adaptive',8]
    if missing=='trace':
        (folder/'trace.csv').unlink()
    else:
        metric=read(folder/'metrics.json')
        metric[missing]=None
        save_json(folder/'metrics.json',metric)
    report=compare(tmp_path,tmp_path/'report',expected_seeds=(7,8,9))
    group=get_group(report)
    assert group['paired_seeds']==[7,9]
    assert group['aggregation'] is None and 'missing' in group['reason']


def test_ledger_origin_must_match_every_prediction_origin(tmp_path):
    folders=complete_family(tmp_path)
    path=folders['adaptive',7]/'trace.csv'
    trace=pd.read_csv(path)
    trace['origin']+=1
    trace.to_csv(path,index=False)
    with pytest.raises(ValueError,match='exact prediction origins'):
        compare(tmp_path,tmp_path/'report',expected_seeds=(7,8,9))


def test_every_benchmark_verified_even_if_not_an_execution_comparison(tmp_path):
    complete_family(tmp_path)
    folder = evaluation_fixture(tmp_path/'external','DLinear')
    metric = read(folder/'metrics.json')
    metric['mse'] = -1
    save_json(folder/'metrics.json',metric)
    with pytest.raises(ValueError,match='disagree with mse'):
        compare(tmp_path,tmp_path/'report',expected_seeds=(7,8,9))


def test_zero_price_ratio_is_null_not_false_infinite_improvement(tmp_path):
    for seed in (7,8,9):
        for model in ('adaptive','full_retain'):
            cost_fixture(tmp_path,model,seed,lm=0.,lc=0.)
    report = compare(tmp_path,tmp_path/'report',expected_seeds=(7,8,9))
    group = get_group(report)
    assert group['complete']
    assert group['aggregation']['mean_resource_ratio'] is None
    assert group['aggregation']['mean_total_objective_ratio'] == 1.


def test_real_tiny_train_reload_execution_artifacts_reconstruct_costs(tmp_path):
    from rememtree.train import train
    from rememtree.evaluate import evaluate
    data = tmp_path/'data'
    data.mkdir()
    t = np.arange(120)
    pd.DataFrame({'date':t.astype(str),'a':np.sin(t/8),'b':np.cos(t/7)}).to_csv(data/'unit.csv',index=False)
    results = tmp_path/'runs'
    for basis,prefix in [('contrast',''),('complete','FullBasis/')]:
        config = {'dataset':'unit','data_root':str(data),'device':'cpu','debug':True,'threads':1,
            'seed':51,'horizon':1,'lookback':4,'feature_dim':4,'state_dim':4,'burn_in':4,
            'score_length':4,'steps':1,'validate_every':1,'batch_size':2,'basis':basis,
            'K':1 if basis=='contrast' else 2,'W':16,'H':4,'epoch_blocks':2,
            'lambda_M':1e-6,'lambda_C':1e-8}
        checkpoint = train(config,tmp_path/basis/'training')
        for variant in ('adaptive','adaptive_tuned','full_retain','uniform_4','uniform_16'):
            runtime = {'suite_role':'benchmark','model_label':prefix+variant}
            if variant=='adaptive_tuned':
                runtime.update(epoch_blocks=4,eta=.02)
            evaluate(checkpoint,results/basis/variant,'adaptive' if variant=='adaptive_tuned' else variant,
                     'test',runtime)
    report = compare(results,tmp_path/'report',expected_seeds=(51,))
    assert report['complete_groups'] == 12
    assert report['matched_pair_rows'] == 12
    assert report['evaluations_verified'] == 10
