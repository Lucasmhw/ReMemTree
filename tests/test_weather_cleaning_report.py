"""Synthetic audited artifacts only: never use real test scores to choose scope."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from compare_weather_cleaning import compare, load_run, paired_rows
from rememtree.data import load_dataset
from rememtree.utils import save_json, sha256


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def fixture(root, dataset, seed=7, model='adaptive', error=(1., 10.), *,
            origin_date_changed=False, target_date_changed=False, raw_truth_changed=False,
            columns_changed=False, n=50, role='benchmark'):
    # File-backed synthetic weather data exercise the actual loader and auditor.
    source = root / 'data' / f'{dataset}_{model.replace("/", "_")}_{seed}'
    source.mkdir(parents=True)
    frame = pd.DataFrame({'date': [f'day-{i:03}' for i in range(n)],
                          'temperature': np.arange(n, dtype=float) + 10,
                          'pressure': np.arange(n, dtype=float) * 10 + 1000})
    frame.loc[2, 'temperature'] = -9999 if dataset == 'weather' else np.nan
    start = int(n * .8)
    if origin_date_changed: frame.loc[start, 'date'] = 'different-origin-date'
    if target_date_changed: frame.loc[n-1, 'date'] = 'different-target-date'
    if raw_truth_changed: frame.loc[n-1, 'temperature'] += 1
    if columns_changed: frame = frame[['date', 'pressure', 'temperature']]
    frame.to_csv(source / f'{dataset}.csv', index=False)
    clean = dataset == 'weather_clean'
    lookback, clip = (4, 6.) if clean else (2, 3.)
    segments, scaler, manifest = load_dataset(dataset, source, lookback, 1, clip)
    segment = segments['test']
    truth = segment.raw[1:]
    prediction = truth + np.asarray(error)
    standardized_truth = (truth - scaler.mean) / scaler.std
    standardized_prediction = (prediction - scaler.mean) / scaler.std
    bounded_truth = np.clip(standardized_truth, -clip, clip) / np.sqrt(2)
    bounded_prediction = standardized_prediction / np.sqrt(2)
    training = root / 'training' / dataset / model / f'seed{seed}'
    training.mkdir(parents=True)
    checkpoint = training / 'checkpoint.pt'
    checkpoint.write_bytes(f'synthetic checkpoint {dataset}/{model}/{seed}'.encode())
    cfg = {'dataset': dataset, 'seed': seed, 'horizon': 1, 'data_root': str(source),
           'device': 'cpu' if clean else 'cuda', 'lookback': lookback, 'clip': clip,
           'selection_metric': 'standardized_unclipped_mse' if clean else 'model_scale',
           'steps': 300, 'lr': .0003 if clean else .001}
    save_json(training / 'config.json', cfg)
    save_json(training / 'training_summary.json', {'best_step': 250 if clean else 200,
        'selection_metric': cfg['selection_metric'], 'checkpoint_sha256': sha256(checkpoint)})
    folder = root / 'evaluations' / dataset / model / f'seed{seed}'
    folder.mkdir(parents=True)
    metric = {'dataset': dataset, 'model': model, 'seed': seed, 'horizon': 1, 'split': 'test',
              'suite_role': role, 'config': cfg, 'n_origins': len(truth),
              'column_order': manifest['columns'], 'checkpoint_path': str(checkpoint),
              'checkpoint_sha256': sha256(checkpoint), 'data_sha256': manifest['sha256'],
              'resource_cost': None, 'total_objective': None}
    for prefix, a, b in [('', standardized_truth, standardized_prediction),
                         ('raw_', truth, prediction), ('model_', bounded_truth, bounded_prediction)]:
        metric[prefix + 'mse'] = float(np.mean((a-b)**2))
        metric[prefix + 'mae'] = float(np.mean(abs(a-b)))
    metric['model_sse_sum'] = float(np.sum((bounded_truth-bounded_prediction)**2))
    np.savez(folder / 'predictions.npz', y_true=standardized_truth, y_pred=standardized_prediction,
             model_y_true=bounded_truth, model_y_pred=bounded_prediction,
             raw_y_true=truth, raw_y_pred=prediction,
             origin=np.arange(start, n-1), target_index=np.arange(start+1, n),
             target_date=segment.dates[1:].astype(str))
    reload = {'passed': True, 'max_abs_diff': 0., 'rtol': 0, 'atol': 0,
              'checkpoint_sha256': sha256(checkpoint), 'predictions_checked': len(truth), 'verified_on': 'test'}
    if model in {'DLinear', 'TimeMixer'}:
        metric['model_family'] = 'TSLib'
        save_json(folder / 'evaluation_reload_check.json', {**reload, 'split': 'test'})
    save_json(folder / 'reload_check.json', reload)
    save_json(folder / 'metrics.json', metric)
    save_json(folder / 'data_manifest.json', manifest)
    return folder


def test_per_variable_only_retains_adverse_seed_and_records_changed_protocols(tmp_path):
    root = tmp_path / 'results'
    before = {}
    for seed, error in [(7, (1., 10.)), (8, (1., 10.)), (9, (1., 10.))]:
        fixture(root, 'weather', seed, error=error)
        # seed 9 is deliberately worse, and must not be selected away.
        fixture(root, 'weather_clean', seed, error=(2., 20.) if seed==9 else (.5, 5.))
    for path in root.rglob('*'):
        if path.is_file(): before[str(path)] = sha256(path)
    report = compare(root, tmp_path / 'report', expected_seeds=(7,8,9))
    assert report['paired_count'] == 3 and report['evaluations_verified'] == 6
    assert report['groups'][0]['paired_seeds'] == [7,8,9]
    assert report['groups'][0]['complete']
    values = pd.read_csv(tmp_path/'report'/'weather_cleaning_per_variable.csv')
    assert len(values) == 6 and set(values.seed) == {7,8,9}
    t = values[values.variable == 'temperature']
    assert t.raw_mse.tolist() == pytest.approx([1,1,1])
    assert t.clean_mse.tolist() == pytest.approx([.25,.25,4])
    aggregate = pd.read_csv(tmp_path/'report'/'weather_cleaning_aggregate.csv')
    assert aggregate[aggregate.variable=='temperature'].mse_delta_mean.iloc[0] == pytest.approx(.5)
    assert not report['standardized_errors_compared']
    assert not report['overall_mixed_unit_improvement_computed']
    evidence = report['paired_evidence'][0]
    assert evidence['raw']['training_settings']['device'] == 'cuda'
    assert evidence['clean']['training_settings']['device'] == 'cpu'
    assert evidence['raw']['checkpoint_sha256'] != evidence['clean']['checkpoint_sha256']
    assert {'training_settings','scaler','best_step'}.issubset(evidence['protocol_differences'])
    assert '标准化 MSE 不可直接比较' in (tmp_path/'report'/'WEATHER_CLEANING.md').read_text(encoding='utf-8')
    assert all(sha256(path) == digest for path,digest in before.items())


def test_missing_method_and_seed_kept_no_partial_means(tmp_path):
    root=tmp_path/'results'
    for seed in (7,8,9): fixture(root,'weather_clean',seed)
    for seed in (7,8): fixture(root,'weather',seed)
    fixture(root,'weather_clean',7,model='TimeMixer')
    report=compare(root,tmp_path/'report',expected_seeds=(7,8,9))
    assert report['paired_count']==2
    adaptive=next(g for g in report['groups'] if g['model']=='adaptive')
    assert adaptive['paired_seeds']==[7,8] and adaptive['missing_expected_raw_seeds']==[9]
    assert not adaptive['complete']
    assert len(pd.read_csv(tmp_path/'report'/'weather_cleaning_aggregate.csv'))==0
    pairs=pd.read_csv(tmp_path/'report'/'weather_cleaning_pairs.csv')
    assert len(pairs)==6 and len(pairs[pairs.status=='unpaired'])==4
    assert 'TimeMixer' in (tmp_path/'report'/'WEATHER_CLEANING.md').read_text(encoding='utf-8')


def test_both_sides_same_missing_seed_still_no_aggregate(tmp_path):
    for dataset in ('weather','weather_clean'):
        for seed in (7,8): fixture(tmp_path/'results',dataset,seed)
    report=compare(tmp_path/'results',tmp_path/'report',expected_seeds=(7,8,9))
    group=report['groups'][0]
    assert group['all_available_seeds_paired'] and not group['complete']
    assert group['missing_expected_raw_seeds']==group['missing_expected_clean_seeds']==[9]
    assert len(pd.read_csv(tmp_path/'report'/'weather_cleaning_aggregate.csv'))==0


def test_extra_seed_retained_and_disallows_cherry_picked_three_seed_mean(tmp_path):
    for dataset in ('weather','weather_clean'):
        for seed in (7,8,9,10): fixture(tmp_path/'results',dataset,seed)
    report=compare(tmp_path/'results',tmp_path/'report',expected_seeds=(7,8,9))
    assert report['paired_count']==4 and not report['groups'][0]['complete']
    assert report['groups'][0]['extra_clean_seeds']==[10]
    assert len(pd.read_csv(tmp_path/'report'/'weather_cleaning_per_variable.csv'))==8
    assert len(pd.read_csv(tmp_path/'report'/'weather_cleaning_aggregate.csv'))==0


@pytest.mark.parametrize('mutation,match',[
    ({'origin_date_changed':True},'origin_date'),
    ({'target_date_changed':True},'target_date'),
    ({'raw_truth_changed':True},'raw_y_true'),
    ({'columns_changed':True},'columns'),
    ({'n':60},'origin'),
])
def test_individually_valid_wrong_pairs_rejected(tmp_path,mutation,match):
    fixture(tmp_path/'results','weather')
    fixture(tmp_path/'results','weather_clean',**mutation)
    with pytest.raises(ValueError,match='Weather pair identity mismatch.*'+match):
        compare(tmp_path/'results',tmp_path/'report',expected_seeds=(7,))
    assert not (tmp_path/'report').exists()


def test_saved_origin_index_and_target_index_must_both_match(tmp_path):
    raw=load_run(fixture(tmp_path/'results','weather')/'metrics.json')
    clean=load_run(fixture(tmp_path/'results','weather_clean')/'metrics.json')
    clean.arrays['origin']=clean.arrays['origin']+1
    clean.arrays['target_index']=clean.arrays['target_index']+1
    with pytest.raises(ValueError,match='origin, target_index'):
        paired_rows(raw,clean)


def test_duplicate_completed_identity_is_error(tmp_path):
    folder=fixture(tmp_path/'results','weather')
    shutil.copytree(folder,tmp_path/'results'/'duplicate')
    with pytest.raises(ValueError,match='Duplicate Weather'):
        compare(tmp_path/'results',tmp_path/'report',expected_seeds=(7,))


def test_corrupt_metric_is_not_hidden_as_unpaired(tmp_path):
    folder=fixture(tmp_path/'results','weather')
    metric=read(folder/'metrics.json');metric['raw_mse']+=1
    save_json(folder/'metrics.json',metric)
    with pytest.raises(ValueError,match='disagree with raw_mse'):
        compare(tmp_path/'results',tmp_path/'report',expected_seeds=(7,))


def test_nonbenchmark_is_explicitly_skipped_not_an_extra_seed(tmp_path):
    fixture(tmp_path/'results','weather')
    fixture(tmp_path/'results','weather_clean')
    fixture(tmp_path/'results','weather_clean',8,role='debug')
    report=compare(tmp_path/'results',tmp_path/'report',expected_seeds=(7,))
    assert report['paired_count']==1 and len(report['skipped_nonbenchmark'])==1
    assert report['groups'][0]['complete']


def test_mapped_checkpoint_data_and_training_metadata_are_verified(tmp_path,monkeypatch):
    root=tmp_path/'results'
    for dataset in ('weather','weather_clean'):
        folder=fixture(root,dataset)
        metric=read(folder/'metrics.json')
        metric['checkpoint_path']='/old-server/repo/'+Path(metric['checkpoint_path']).relative_to(root).as_posix()
        metric['config']['data_root']='/old-server/repo/'+Path(metric['config']['data_root']).relative_to(root).as_posix()
        save_json(folder/'metrics.json',metric)
    monkeypatch.setenv('REMEMTREE_ARTIFACT_PATH_MAP',json.dumps({'/old-server/repo':str(root)}))
    report=compare(root,tmp_path/'report',expected_seeds=(7,))
    assert report['paired_count']==1
    assert all(e['path_resolution']['mapping_enabled'] for e in report['evaluations'])
    assert report['paired_evidence'][0]['raw']['training_settings']['device']=='cuda'


def test_missing_source_dates_are_not_inferred_from_target_dates(tmp_path):
    folder=fixture(tmp_path/'results','weather')
    metric=read(folder/'metrics.json')
    Path(metric['config']['data_root'],'weather.csv').unlink()
    with pytest.raises(ValueError,match='Source CSV required'):
        compare(tmp_path/'results',tmp_path/'report',expected_seeds=(7,))


def test_missing_training_metadata_does_not_guess_device_from_evaluation(tmp_path):
    for dataset in ('weather','weather_clean'):
        folder=fixture(tmp_path/'results',dataset)
        metric=read(folder/'metrics.json')
        Path(metric['checkpoint_path']).parent.joinpath('config.json').unlink()
    report=compare(tmp_path/'results',tmp_path/'report',expected_seeds=(7,))
    assert report['paired_evidence'][0]['raw']['training_settings']['device'] is None
    assert 'Missing training config' in report['paired_evidence'][0]['raw']['training_metadata_note']


def test_explicit_single_seed_foundation_does_not_fake_training_replicates(tmp_path):
    for dataset in ('weather','weather_clean'):
        folder=fixture(tmp_path/'results',dataset,model='Chronos2ZS_matched32')
        metric=read(folder/'metrics.json');metric.update(task_specific_training=False,
            model_family='Foundation',weights_sha256='same-fixed-weight-hash',
            protocol={'context_length':32},pretrained_data_overlap='Unknown')
        save_json(folder/'metrics.json',metric)
    report=compare(tmp_path/'results',tmp_path/'report',expected_seeds=(7,))
    assert report['groups'][0]['complete']
    assert report['paired_evidence'][0]['raw']['training_settings'] is None
    assert not report['paired_evidence'][0]['raw']['task_specific_training']


@pytest.mark.parametrize('seeds',[(),(7,7)])
def test_expected_seed_set_must_be_explicit_and_unambiguous(tmp_path,seeds):
    with pytest.raises(ValueError,match='nonempty unique'):
        compare(tmp_path,tmp_path/'report',expected_seeds=seeds)


def test_each_pair_valid_but_different_raw_targets_across_seeds_blocks_average(tmp_path):
    for dataset in ('weather','weather_clean'):
        fixture(tmp_path/'results',dataset,7)
        fixture(tmp_path/'results',dataset,8,raw_truth_changed=True)
    with pytest.raises(ValueError,match='raw target task differs across common seeds'):
        compare(tmp_path/'results',tmp_path/'report',expected_seeds=(7,8))
    assert not (tmp_path/'report').exists()


def test_failed_benchmark_cannot_be_hidden_as_missing_counterpart(tmp_path):
    folder=fixture(tmp_path/'results','weather')
    save_json(folder/'job_status.json',{'status':'running'})
    with pytest.raises(ValueError,match='Incomplete evaluation job'):
        compare(tmp_path/'results',tmp_path/'report',expected_seeds=(7,))
