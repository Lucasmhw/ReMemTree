"""Reporting-only exclusions keep raw archives intact and cleaned tasks visible."""
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from summarize_results import summarize
from compare_execution_costs import compare
from rememtree.plots import generate_all
from rememtree.utils import save_json,sha256
from test_execution_cost_report import cost_fixture


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


@pytest.fixture
def versions(tmp_path):
    root=tmp_path/'artifacts'
    for dataset in ('weather','weather_clean'):
        for model in ('adaptive','full_retain'):
            folder=cost_fixture(root/dataset,model,7,cheap=model=='adaptive')
            metric=read(folder/'metrics.json')
            metric['dataset']=metric['config']['dataset']=dataset
            metric['data_sha256']=dataset+'-fixture-hash'
            manifest=read(folder/'data_manifest.json')
            manifest['dataset']=dataset
            manifest['sha256']=metric['data_sha256']
            save_json(folder/'metrics.json',metric)
            save_json(folder/'data_manifest.json',manifest)
    return root


def test_summary_default_unchanged_clean_retained_exclusion_audited(versions,tmp_path):
    original_hashes={str(p):sha256(p) for p in versions.rglob('metrics.json')}
    default=summarize(versions,tmp_path/'default')
    explicit=summarize(versions,tmp_path/'empty',exclude_datasets=())
    pd.testing.assert_frame_equal(default,explicit)
    assert set(default.dataset)=={'weather','weather_clean'}
    clean=summarize(versions,tmp_path/'clean',exclude_datasets=['weather'])
    assert set(clean.dataset)=={'weather_clean'}
    manifest=read(tmp_path/'clean'/'evidence_manifest.json')
    exclusion=manifest['dataset_exclusion']
    assert exclusion['datasets']==['weather'] and exclusion['run_count']==2
    assert len(manifest['excluded_benchmark_evaluations'])==2
    assert manifest['verified_benchmark_count_including_excluded']==4
    assert 'user-requested Weather cleaning' in exclusion['reason']
    assert all(Path(row['metrics']).is_file() for row in exclusion['runs'])
    assert '展示排除' in (tmp_path/'clean'/'RESULTS.md').read_text(encoding='utf-8')
    assert {str(p):sha256(p) for p in versions.rglob('metrics.json')}==original_hashes


def test_cost_default_and_filtered_reports_disclose_all_sources(versions,tmp_path):
    default=compare(versions,tmp_path/'default',expected_seeds=(7,))
    assert {group['dataset'] for group in default['groups']}=={'weather','weather_clean'}
    assert default['dataset_exclusion']['run_count']==0
    clean=compare(versions,tmp_path/'clean',expected_seeds=(7,),exclude_datasets=['weather'],
                  exclusion_reason='Explicit user correction; original snapshot archived')
    assert {group['dataset'] for group in clean['groups']}=={'weather_clean'}
    assert clean['dataset_exclusion']['run_count']==2
    assert clean['evaluations_verified_including_excluded']==4
    assert clean['evaluations_verified']==2
    assert len(clean['excluded_benchmark_evaluations'])==2
    assert 'Explicit user correction' in (tmp_path/'clean'/'EXECUTION_COSTS.md').read_text(encoding='utf-8')
    assert set(pd.read_csv(tmp_path/'clean'/'execution_cost_pairs.csv').dataset)=={'weather_clean'}


def test_plot_scope_records_excluded_paths_but_figures_only_use_clean(versions,tmp_path):
    default=generate_all(versions,tmp_path/'default',only={'F01','F03'},strict=True)
    assert default['run_count']==4 and default['dataset_exclusion']['datasets']==[]
    clean=generate_all(versions,tmp_path/'clean',only={'F01','F03'},strict=True,exclude_datasets=['weather'])
    assert clean['counts']=={'generated':2,'skipped':0,'error':0}
    assert clean['source_run_count']==4 and clean['run_count']==2
    assert clean['dataset_exclusion']['run_count']==2
    excluded_paths={row['metrics'] for row in clean['dataset_exclusion']['runs']}
    used={row['path'] for figure in clean['figures'] for row in figure['sources']}
    assert excluded_paths.isdisjoint(used)
    assert all('weather_clean' in path for path in used)
    assert all(any('Explicit presentation exclusion' in note for note in figure['notes'])
               for figure in clean['figures'])


@pytest.mark.parametrize('entry',['summary','cost','plots'])
def test_unknown_dataset_exclusion_rejected_in_all_entry_points(versions,tmp_path,entry):
    with pytest.raises(ValueError,match='Unknown excluded dataset'):
        if entry=='summary':summarize(versions,tmp_path/'report',exclude_datasets=['weathre'])
        elif entry=='cost':compare(versions,tmp_path/'report',exclude_datasets=['weathre'])
        else:generate_all(versions,tmp_path/'report',only={'F01'},exclude_datasets=['weathre'])


@pytest.mark.parametrize('entry',['summary','cost'])
def test_excluding_old_weather_does_not_hide_invalid_archived_benchmark(versions,tmp_path,entry):
    path=next((versions/'weather').rglob('metrics.json'))
    metric=read(path)
    metric['mse']+=1
    save_json(path,metric)
    with pytest.raises(ValueError,match='disagree with mse'):
        if entry=='summary':summarize(versions,tmp_path/'report',exclude_datasets=['weather'])
        else:compare(versions,tmp_path/'report',exclude_datasets=['weather'])
