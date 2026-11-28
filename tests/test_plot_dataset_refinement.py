"""Synthetic, fixed-scope evidence tests; never load real held-out experiments."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / 'scripts'))
import plot_dataset_refinement as plot
from test_dataset_evaluation import studies
from rememtree.utils import save_json, sha256


@pytest.fixture
def sealed(studies, monkeypatch):
    project, roots, results, evidence, verified = studies
    for dataset, item in evidence.items():
        candidates = []
        for index, (mse, mae) in enumerate(((1., 1.), (.8, .9), (.7, 1.1), (.7, .8))):
            candidates.append({'candidate_index': index, 'validation_mse': mse, 'validation_mae': mae,
                               **plot.evaluation.study.CANDIDATES[index]})
        item['selection'] = plot.evaluation.study.select_candidates(candidates)
        for job in item['training_jobs']:
            cfg = job['config']; count = cfg['steps']; index = job['candidate_index']
            cfg['validate_every'] = 50
            path = Path(job['folder']) / 'train_log.csv'
            rows = []
            for step in range(1, count + 1):
                row = {'step': step}
                if step == 1 or step % 50 == 0 or step == count:
                    mse = candidates[index]['validation_mse'] + .2 * (count - step) / count
                    mae = candidates[index]['validation_mae'] + .1 * (count - step) / count
                    row.update(val_standardized_mse=mse, val_standardized_mae=mae,
                               val_selection_score=max(mse / 2., mae))
                rows.append(row)
            pd.DataFrame(rows).to_csv(path, index=False)
            job['best_step'] = count
            job['files_sha256'] = {'train_log.csv': sha256(path)}
            item['files_sha256'][str(path)] = sha256(path)
    freeze = plot.evaluation.run('freeze', roots, results)
    calls = []

    def verify(path, expected, checkpoint, allow_running=False):
        calls.append(str(path)); folder = Path(path).parent
        metric = plot.read_json(path)
        for key, value in expected.items():
            assert metric[key] == value
        return {'metrics': str(path), 'metrics_sha256': sha256(path),
                'predictions_sha256': sha256(folder / 'predictions.npz'),
                'reload_path': str(folder / 'reload_check.json'), 'reload_sha256': sha256(folder / 'reload_check.json'),
                'checkpoint_sha256': sha256(checkpoint), 'source_targets_verified': True,
                'predictions_checked': 16, 'truth_sha256': expected['dataset'], 'origin_sha256': 'same origins',
                'task_signature': {'synthetic_fixture': 'same task'}, 'reload_verified_on': 'test',
                'reload_check': {'passed': True, 'max_abs_diff': 0}}

    monkeypatch.setattr(plot.evaluation, 'verify_evaluation', verify)
    for record in freeze['expected_test_evaluations']:
        folder = Path(record['path']).parent; folder.mkdir(parents=True)
        index = plot.SEEDS.index(record['expected']['seed'])
        error = .2 + index * .01 if record['variant'] == 'full_retain' else .3
        metric = {**record['expected'], 'mse': error ** 2, 'mae': error}
        save_json(folder / 'metrics.json', metric)
        save_json(folder / 'data_manifest.json', record['data_manifest'])
        save_json(folder / 'reload_check.json', {'synthetic_fixture': True})
        save_json(folder / 'job_status.json', {'status': 'complete'})
        np.savez(folder / 'predictions.npz', y_pred=np.full((16, 2), error))
    import summarize_results

    def summarize(root, output, comparison_scope):
        save_json(output / 'synthetic_summary.json', {'synthetic_fixture': True})

    monkeypatch.setattr(summarize_results, 'summarize', summarize)
    plot.evaluation.report_frozen(project, results, freeze)
    calls.clear()
    return project, roots, results, freeze, calls


def test_completion_gate_precedes_every_test_prediction_read(tmp_path, monkeypatch):
    monkeypatch.setattr(plot.evaluation, 'assert_frozen', lambda *_: pytest.fail('Incomplete scope read frozen evidence'))
    monkeypatch.setattr(plot.evaluation, 'check_evaluation', lambda *_: pytest.fail('Incomplete scope read test predictions'))
    monkeypatch.setattr(plot.np, 'load', lambda *_args, **_kwargs: pytest.fail('Incomplete scope opened prediction arrays'))
    with pytest.raises(ValueError, match='54 evaluations must be complete'):
        plot.load_verified(tmp_path / 'studies', tmp_path / 'results', tmp_path)


def test_full_readonly_audit_preserves_all_evidence_and_covers_every_record(sealed):
    project, roots, results, freeze, calls = sealed
    before = {str(p): sha256(p) for p in project.rglob('*') if p.is_file()}
    data = plot.load_verified(roots, results, project)
    assert calls == [r['path'] for r in freeze['expected_test_evaluations']]
    assert len(data['metrics']) == 54 and len(data['candidates']) == len(data['curves']) == 24
    assert data['test_predictions_checked'] == 54 * 16
    assert data['choices'] == dict.fromkeys(plot.DATASETS, 3)
    assert {str(p): sha256(p) for p in project.rglob('*') if p.is_file()} == before
    assert all(Path(p).is_file() and sha256(p) == h for p, h in data['inputs_sha256'].items())


@pytest.mark.parametrize('tamper', ['predictions', 'metric', 'reload', 'training', 'summary', 'extra_test', 'audit'])
def test_postcompletion_tampering_fails_closed(sealed, tamper):
    project, roots, results, freeze, _ = sealed
    folder = Path(freeze['expected_test_evaluations'][0]['path']).parent
    paths = {'predictions': folder / 'predictions.npz', 'metric': folder / 'metrics.json',
             'reload': folder / 'reload_check.json', 'training': Path(freeze['training_jobs'][0]['folder']) / 'train_log.csv',
             'summary': results / 'summary/synthetic_summary.json', 'audit': results / 'artifact_verification.json'}
    if tamper == 'extra_test':
        save_json(results / 'unplanned/metrics.json', {})
    elif tamper == 'predictions':
        np.savez(paths[tamper], y_pred=np.zeros((16, 2)))
    elif tamper == 'metric':
        metric = plot.read_json(paths[tamper]); metric['mse'] += 1; save_json(paths[tamper], metric)
    else:
        paths[tamper].write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError):
        plot.load_verified(roots, results, project)


@pytest.mark.parametrize('change', ['missing', 'duplicate', 'reordered'])
def test_fixed_test_scope_rejects_missing_duplicate_and_reordered_rows(change):
    records = [{'expected': {'dataset': d, 'seed': s}, 'variant': v, 'path': f'{d}/{s}/{v}'}
               for d in plot.DATASETS for s in plot.SEEDS for v in plot.VARIANTS]
    plot.exact_test_scope(records)
    if change == 'missing': records.pop()
    elif change == 'duplicate': records[-1] = records[0]
    else: records[0], records[1] = records[1], records[0]
    with pytest.raises(ValueError, match='54-evaluation scope'):
        plot.exact_test_scope(records)


def test_deterministic_references_have_no_fabricated_seed_sd_and_pairs_are_exact(sealed):
    project, roots, results, _, _ = sealed
    data = plot.load_verified(roots, results, project)
    groups = plot.policy_groups(data['metrics'], 'etth1')
    assert [g['display_seed_sd'] for g in groups] == [True, False, False]
    assert [g['identical_predictions'] for g in groups] == [False, True, True]
    corrupt = deepcopy(data['metrics'])
    corrupt[1]['checkpoint_sha256'] = 'foreign checkpoint'
    with pytest.raises(ValueError, match='same checkpoint'):
        plot.policy_groups(corrupt, 'etth1')
    corrupt = deepcopy(data['metrics'])
    corrupt[2]['_prediction_sha256'] = 'foreign persistence prediction'
    with pytest.raises(ValueError, match='identical across training seeds'):
        plot.policy_groups(corrupt, 'etth1')


def test_test_plot_limits_include_later_worse_policies(sealed, monkeypatch, tmp_path):
    project, roots, results, _, _ = sealed
    data = plot.load_verified(roots, results, project)
    seen = []
    def inspect(fig, key, output, artifacts):
        assert key == 'S02'
        for index, axis in enumerate(fig.axes):
            metric = 'mse' if index < 6 else 'mae'
            dataset = plot.DATASETS[index % 6]
            maximum = max(m[metric] for m in data['metrics'] if m['dataset'] == dataset)
            assert axis.get_ylim()[0] == 0 and axis.get_ylim()[1] > maximum
            assert len(axis.patches) == 3
        seen.append(key); plot.plt.close(fig)
    monkeypatch.setattr(plot, 'save_figure', inspect)
    plot.plot_test_metrics(data, tmp_path, {})
    assert seen == ['S02']


@pytest.mark.parametrize('corruption', ['truncate', 'skip_point', 'wrong_score', 'later_tie'])
def test_curves_require_full_budget_schedule_actual_score_and_earliest_checkpoint(sealed, corruption):
    _, _, _, freeze, _ = sealed
    job = deepcopy(freeze['training_jobs'][0]); path = Path(job['folder']) / 'train_log.csv'
    frame = pd.read_csv(path)
    if corruption == 'truncate': frame = frame.iloc[:-1]
    elif corruption == 'skip_point': frame.loc[frame.step == 50, 'val_selection_score'] = np.nan
    elif corruption == 'wrong_score': frame.loc[frame.step == 50, 'val_selection_score'] = .001
    else:
        last = frame.iloc[-1]
        for key in ('val_standardized_mse', 'val_standardized_mae', 'val_selection_score'):
            frame.loc[frame.step == 50, key] = last[key]
    frame.to_csv(path, index=False); job['files_sha256']['train_log.csv'] = sha256(path)
    with pytest.raises(ValueError):
        plot.validation_curve(job, {})


def test_four_fixed_figures_render_and_manifest_rejects_existing_output(sealed):
    project, roots, results, _, _ = sealed
    output = project / 'figures/dataset_refinement'
    report = plot.run(roots, results, output)
    assert report['validation_candidates'] == 24 and report['test_evaluations_verified'] == 54
    assert report['independent_confirmation'] is False
    assert set(report['artifacts_sha256']) == {f'S0{i}.{suffix}' for i in range(1, 5) for suffix in ('png', 'pdf')}
    assert len(report['same_checkpoint_contributions']) == 36
    for name, digest in report['artifacts_sha256'].items():
        assert (output / name).stat().st_size > 1000 and sha256(output / name) == digest
    assert all(not row['base']['seed_sd_displayed'] and not row['persistence_raw']['seed_sd_displayed']
               for row in report['seed_variability_evidence'].values())
    with pytest.raises(ValueError, match='new/empty'):
        plot.run(roots, results, output)


def test_changed_evidence_during_render_is_not_sealed(sealed, monkeypatch):
    project, roots, results, _, _ = sealed
    original = plot.plot_curves
    def change_after_render(data, output, artifacts):
        original(data, output, artifacts)
        (results / 'dataset_evaluation_complete.json').write_text('{}', encoding='utf-8')
    monkeypatch.setattr(plot, 'plot_curves', change_after_render)
    output = project / 'figures/concurrent_change'
    with pytest.raises(ValueError, match='Input changed during rendering'):
        plot.run(roots, results, output)
    assert not (output / 'figure_manifest.json').exists()
