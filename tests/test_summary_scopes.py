"""Cross-protocol reporting checks using self-consistent synthetic artifacts.

These fixtures exercise audit rejection paths; they are not experimental data.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from summarize_results import summarize
from verify_artifacts import verify_evaluation
from rememtree.utils import save_json
from test_suite_audit import evaluation_fixture


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rewrite_consistent(folder, *, clip=None, lookback=None, std=None, mean=None,
                       raw_delta=0., time_shift=0, different_dates=False,
                       different_columns=False, different_hash=False, foundation=False,
                       reverse_labels=False):
    metric = read(folder / 'metrics.json')
    manifest = read(folder / 'data_manifest.json')
    with np.load(folder / 'predictions.npz', allow_pickle=False) as saved:
        values = {key: saved[key] for key in saved.files}
    if clip is not None:
        manifest['scaler']['clip'] = metric['config']['clip'] = clip
    if lookback is not None:
        manifest['lookback'] = metric['config']['lookback'] = lookback
    if std is not None:
        manifest['scaler']['std'] = std
    if mean is not None:
        manifest['scaler']['mean'] = mean
    values['raw_y_true'] = values['raw_y_true'] + raw_delta
    if reverse_labels:
        values['raw_y_true'] = values['raw_y_true'][::-1].copy()
    mean_array = np.asarray(manifest['scaler']['mean'])
    std_array = np.asarray(manifest['scaler']['std'])
    p = len(mean_array)
    values['y_true'] = (values['raw_y_true'] - mean_array) / std_array
    values['raw_y_pred'] = values['y_pred'] * std_array + mean_array
    values['model_y_true'] = np.clip(values['y_true'], -manifest['scaler']['clip'],
                                     manifest['scaler']['clip']) / np.sqrt(p)
    values['model_y_pred'] = values['y_pred'] / np.sqrt(p)
    if time_shift:
        manifest['boundaries'][2] += time_shift
        manifest['boundaries'][3] += time_shift
        values['origin'] += time_shift
        values['target_index'] += time_shift
    if different_dates:
        values['target_date'] = np.array(['different-6', 'different-7', 'different-8'])
    if different_columns:
        manifest['columns'] = metric['column_order'] = ['b', 'a']
    if different_hash:
        manifest['sha256'] = metric['data_sha256'] = 'different-source-hash'
    metric['basis'] = 'complete'
    if foundation:
        metric.update(model_family='Foundation', task_specific_training=False, training_steps=0,
            protocol={'input_scale':'raw', 'context_length':512},
            pretrained_budget_comparable_to_supervised=False,
            pretrained_data_overlap='Unknown pretraining overlap: fixture disclosure')
        metric['basis'] = 'not_applicable'
        metric['resource_cost'] = metric['total_objective'] = None
    error = values['y_pred'] - values['y_true']
    raw_error = values['raw_y_pred'] - values['raw_y_true']
    bounded_error = values['model_y_pred'] - values['model_y_true']
    metric.update(mse=float(np.mean(error**2)), mae=float(np.mean(abs(error))),
        raw_mse=float(np.mean(raw_error**2)), raw_mae=float(np.mean(abs(raw_error))),
        model_mse=float(np.mean(bounded_error**2)), model_sse_sum=float(np.sum(bounded_error**2)))
    metric['total_objective'] = (None if metric['resource_cost'] is None else
                                  metric['model_sse_sum'] + metric['resource_cost'])
    np.savez(folder / 'predictions.npz', **values)
    save_json(folder / 'metrics.json', metric)
    save_json(folder / 'data_manifest.json', manifest)
    verify_evaluation(folder)  # Every fixture is internally valid before pooling.


def test_default_preserves_strict_inputs_but_explicit_forecast_allows_clip_and_window(tmp_path):
    first = evaluation_fixture(tmp_path, 'adaptive')
    other = evaluation_fixture(tmp_path, 'FullBasis/adaptive')
    rewrite_consistent(other, clip=6., lookback=4)
    with pytest.raises(ValueError, match='matched_inputs'):
        summarize(tmp_path, tmp_path / 'strict')
    output = tmp_path / 'forecast'
    frame = summarize(tmp_path, output, comparison_scope='forecast_task')
    assert len(frame) == 2
    assert frame.mse.nunique() == 1  # Same raw/unclipped target despite bounded-loss change.
    assert frame.model_mse.nunique() == 2
    assert set(frame['clip']) == {3., 6.}
    assert set(frame.lookback) == {2, 4}
    assert set(frame.comparison_scope) == {'forecast_task'}
    assert set(frame.metric_scale) == {'train_standardized_unclipped_per_coordinate'}
    aggregate = pd.read_csv(output / 'aggregate_metrics.csv')
    assert 'objective_mean' not in aggregate
    csv = pd.read_csv(output / 'run_metrics.csv')
    assert {'clip','input_clip','lookback','context_length','basis','zero_shot'}.issubset(csv.columns)
    report = (output / 'RESULTS.md').read_text(encoding='utf-8')
    assert '不是隔离架构影响的因果实验' in report
    assert 'complete' in report and 'zero-shot' in report
    evidence = read(output / 'evidence_manifest.json')
    assert evidence['comparison_scope'] == 'forecast_task'
    assert not evidence['paired_objective_comparisons']  # No cross-basis cost mixing.
    identity = [item['forecast_task_signature'] for item in evidence['evaluations']]
    assert identity[0] == identity[1]


@pytest.mark.parametrize('mutation',[
    {'std':[2.,1.]}, {'mean':[1.,0.]}, {'raw_delta':.25},
    {'time_shift':1}, {'different_dates':True}, {'different_columns':True}, {'different_hash':True},
    {'reverse_labels':True},
])
def test_forecast_scope_rejects_different_scaler_labels_times_columns_or_source(tmp_path, mutation):
    evaluation_fixture(tmp_path, 'adaptive')
    other = evaluation_fixture(tmp_path, 'Other')
    rewrite_consistent(other, **mutation)
    with pytest.raises(ValueError, match='forecast target/data/normalization'):
        summarize(tmp_path, tmp_path / 'report', comparison_scope='forecast_task')


def test_raw512_actual_context_and_zero_shot_are_disclosed_not_hidden_by_manifest(tmp_path):
    evaluation_fixture(tmp_path, 'adaptive')
    other = evaluation_fixture(tmp_path, 'Chronos2ZS_native_raw512')
    # Keep manifest lookback identical. Only the actual predictor protocol differs.
    rewrite_consistent(other, foundation=True)
    with pytest.raises(ValueError, match='matched_inputs'):
        summarize(tmp_path, tmp_path / 'strict')
    frame = summarize(tmp_path, tmp_path / 'report', comparison_scope='forecast_task')
    row = frame.loc[frame.model == 'Chronos2ZS_native_raw512'].iloc[0]
    assert row.context_length == 512 and row.lookback == 2
    assert row.zero_shot and pd.isna(row.input_clip)
    assert row['clip'] == 3 and row.input_scale == 'raw'
    assert pd.isna(row.resource_cost) and pd.isna(row.total_objective)
    text = (tmp_path / 'report' / 'RESULTS.md').read_text(encoding='utf-8')
    assert '512' in text and '3 / 无' in text
    assert 'Unknown pretraining overlap' in text


def test_forecast_scope_does_not_relax_same_checkpoint_resource_pair(tmp_path):
    evaluation_fixture(tmp_path, 'adaptive')
    other = evaluation_fixture(tmp_path, 'full_retain')
    rewrite_consistent(other, clip=6.)
    metric = read(other / 'metrics.json')
    metric.pop('basis')  # Keep architecture metadata identical; reject clip itself.
    save_json(other / 'metrics.json', metric)
    with pytest.raises(ValueError, match='Unmatched (input/basis|cost/configuration)'):
        summarize(tmp_path, tmp_path / 'report', comparison_scope='forecast_task')


def test_no_partial_cost_average_after_missing_numeric_cost(tmp_path):
    evaluation_fixture(tmp_path, 'adaptive')
    other = evaluation_fixture(tmp_path, 'full_retain')
    metric = read(other / 'metrics.json')
    metric['resource_cost'] = metric['total_objective'] = None
    save_json(other / 'metrics.json', metric)
    verify_evaluation(other)
    with pytest.raises(ValueError, match='Incomplete numeric cost evidence'):
        summarize(tmp_path, tmp_path / 'report', comparison_scope='forecast_task')


def test_default_retains_bounded_objective_for_identical_input_protocols(tmp_path):
    evaluation_fixture(tmp_path, 'adaptive')
    evaluation_fixture(tmp_path, 'full_retain')
    summarize(tmp_path, tmp_path / 'report')
    aggregate = pd.read_csv(tmp_path / 'report' / 'aggregate_metrics.csv')
    assert 'objective_mean' in aggregate
    report = read(tmp_path / 'report' / 'evidence_manifest.json')
    assert report['comparison_scope'] == 'matched_inputs'
    assert report['paired_objective_comparisons'][0]['mean_paired_objective_ratio'] == 1.


def test_mismatched_primary_metric_scale_is_not_authorized_by_forecast_scope(tmp_path):
    evaluation_fixture(tmp_path, 'adaptive')
    other = evaluation_fixture(tmp_path, 'Other')
    metric = read(other / 'metrics.json')
    metric['mse'] = metric['model_mse']
    save_json(other / 'metrics.json', metric)
    with pytest.raises(ValueError, match='Saved predictions disagree with mse'):
        summarize(tmp_path, tmp_path / 'report', comparison_scope='forecast_task')


def test_unknown_scope_cannot_accidentally_weaken_checks(tmp_path):
    with pytest.raises(ValueError, match='Unknown comparison scope'):
        summarize(tmp_path, tmp_path / 'report', comparison_scope='anything')


@pytest.mark.parametrize('label,raw',[
    ('persistence',False),('persistence_raw',True),
    ('FullBasis/persistence',False),('FullBasis/persistence_raw',True),
])
def test_fixed_persistence_discloses_actual_one_observation_input(tmp_path,label,raw):
    folder=evaluation_fixture(tmp_path,label)
    rewrite_consistent(folder,lookback=64,clip=6.)
    metric=read(folder/'metrics.json')
    metric['config']['selection_metric']='standardized_unclipped_mse'
    save_json(folder/'metrics.json',metric)
    frame=summarize(tmp_path,tmp_path/'report',comparison_scope='forecast_task')
    row=frame.iloc[0]
    assert row.context_length==1 and row.lookback==row.checkpoint_lookback==64
    assert row.input_scale==('raw' if raw else 'bounded')
    assert pd.isna(row.input_clip) if raw else row.input_clip==6.
    assert row['clip']==6.  # Bounded audit label metadata remains unchanged.
    assert row.input_padding=='none_current_observation'
    assert row.fixed_rule and not row.zero_shot
    assert row.selection_metric=='none_fixed_rule'
    assert row.checkpoint_selection_metric=='standardized_unclipped_mse'
    assert row.basis=='not_applicable_fixed_rule' and row.checkpoint_basis=='complete'
    text=(tmp_path/'report'/'RESULTS.md').read_text(encoding='utf-8')
    assert '不是两个独立预测方法' in text
    assert 'none_fixed_rule' in text and '来源 lookback' in text


def test_fixed_reference_and_neural_window_require_explicit_forecast_scope(tmp_path):
    evaluation_fixture(tmp_path,'adaptive')
    evaluation_fixture(tmp_path,'persistence_raw')
    with pytest.raises(ValueError,match='matched_inputs'):
        summarize(tmp_path,tmp_path/'strict')
    result=summarize(tmp_path,tmp_path/'forecast',comparison_scope='forecast_task')
    assert set(result.context_length)=={1,2}
    assert result.loc[result.model=='persistence_raw','prediction_rule'].iloc[0]=='last_raw_observation'


@pytest.mark.parametrize('label',[
    'MyModel/persistence_raw','persistence_raw_variant','FancyFullBasis/persistence',
])
def test_arbitrary_names_are_not_classified_by_suffix(tmp_path,label):
    evaluation_fixture(tmp_path,label)
    frame=summarize(tmp_path,tmp_path/'report')
    row=frame.iloc[0]
    assert not row.fixed_rule and row.context_length==2
    assert row.input_clip==3. and row.selection_metric=='model_scale'


def test_explicit_execution_variant_overrides_custom_display_label(tmp_path):
    folder=evaluation_fixture(tmp_path,'CustomReportingLabel')
    metric=read(folder/'metrics.json');metric['execution_variant']='persistence_raw'
    save_json(folder/'metrics.json',metric)
    frame=summarize(tmp_path,tmp_path/'report')
    assert frame.iloc[0].fixed_rule and frame.iloc[0].context_length==1
    assert pd.isna(frame.iloc[0].input_clip)


def test_explicit_nonfixed_variant_cannot_be_overridden_by_legacy_label(tmp_path):
    folder=evaluation_fixture(tmp_path,'persistence_raw')
    metric=read(folder/'metrics.json');metric['execution_variant']='adaptive'
    save_json(folder/'metrics.json',metric)
    frame=summarize(tmp_path,tmp_path/'report')
    assert not frame.iloc[0].fixed_rule and frame.iloc[0].context_length==2


def test_forecast_scope_with_fixed_rule_still_rejects_different_truth(tmp_path):
    evaluation_fixture(tmp_path,'adaptive')
    folder=evaluation_fixture(tmp_path,'persistence_raw')
    rewrite_consistent(folder,raw_delta=.25)
    with pytest.raises(ValueError,match='forecast target/data/normalization'):
        summarize(tmp_path,tmp_path/'report',comparison_scope='forecast_task')
