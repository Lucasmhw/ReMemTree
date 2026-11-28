"""Synthetic evidence tests: no real experiment scores or training are read/run."""
from copy import deepcopy
import csv
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import select_representation as selector
from test_representation_study import phase1, study
from rememtree.utils import save_json, sha256


def selections_with_scores(scores=None):
    scores = scores or [[3., 1., 1., 2.5]] * 5
    selections = []
    for dataset, values in zip(study.DATASETS, scores):
        candidates = [{'dataset': dataset, 'horizon': study.HORIZON, 'seed': study.SEED,
                       'candidate_index': i, 'candidate_label': '__'.join(mechanism.values()),
                       **mechanism, 'validation_mse': values[i], 'suite_role': 'development',
                       'test_predictions_performed': False} for i, mechanism in enumerate(study.CANDIDATES)]
        selections.append({'dataset': dataset, 'seed': study.SEED, 'horizon': study.HORIZON,
                           'selection_metric': 'standardized_unclipped_mse',
                           'selection_split': 'validation only',
                           'test_predictions_performed': False, 'candidates': candidates})
    return selections


@pytest.fixture
def completed(phase1, tmp_path, monkeypatch, request):
    source, calls = phase1
    root = tmp_path / 'representation_study'
    if getattr(request, 'param', None) == 'control':
        original_train = study.train
        def control_scores(config, folder):
            checkpoint = original_train(config, folder)
            index = next(i for i, mechanism in enumerate(study.CANDIDATES)
                         if all(config[k] == v for k, v in mechanism.items()))
            path = Path(folder) / 'training_summary.json'
            summary = study.read_json(path)
            summary['best_val_selection_mse'] = [.1, .1, .2, .3][index]
            summary['best_val_mse_model_scale'] = summary['best_val_selection_mse'] / 3
            save_json(path, summary)
            return checkpoint
        monkeypatch.setattr(study, 'train', control_scores)
    for dataset in study.DATASETS:
        study.run(source, root / dataset, [dataset])
    assert len(calls) == 20
    def forbidden(*args, **kwargs):
        raise AssertionError('A global report must never invoke training')
    monkeypatch.setattr(study, 'train', forbidden)
    return root, source, calls


def test_complete_report_revalidates_all_twenty_preserves_evidence_and_is_immutable(completed, monkeypatch):
    root, _, calls = completed
    before = {path: sha256(path) for path in root.rglob('*') if path.is_file()}
    original = study._validate_candidate
    checked = []
    def record(folder, task, candidate, allow_running=False):
        checked.append((task['dataset'], candidate['index']))
        return original(folder, task, candidate, allow_running)
    monkeypatch.setattr(study, '_validate_candidate', record)
    result = selector.run(root)
    assert len(checked) == 20 and len(set(checked)) == 20
    assert len(calls) == 20 and result['training_jobs_verified'] == 20
    assert result['winner']['candidate_index'] == 1
    assert result['winner']['mean_relative_validation_mse'] == pytest.approx(1/3)
    assert len(result['candidate_evidence']) == 20 and len(result['study_evidence']) == 5
    assert len(result['candidate_summaries']) == 4
    assert not result['source_test_metrics_read'] and not result['test_predictions_performed']
    assert not result['confirmation_config_created'] and not result['confirmation_jobs_launched']
    assert all(sha256(path) == digest for path, digest in before.items())
    with (root / 'global_selection_candidates.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 20 and sum(row['globally_selected'] == 'True' for row in rows) == 5
    sealed = {path: sha256(path) for path in root.rglob('*') if path.is_file()}
    assert selector.run(root) == result
    assert all(sha256(path) == digest for path, digest in sealed.items())


def test_equal_task_relative_error_does_not_pool_raw_mse_and_ties_are_fixed():
    # Huge-valued first dataset would reverse a pooled-raw-MSE comparison.
    values = [[10000., 100., 100., 20000.]] + [[1., 2., 2., .1]] * 4
    summaries, winner, rows = selector.aggregate_candidates(selections_with_scores(values))
    assert winner['candidate_index'] == 3
    assert summaries[1]['mean_relative_validation_mse'] == pytest.approx(1.602)
    assert summaries[3]['mean_relative_validation_mse'] == pytest.approx(.48)
    assert len(rows) == 20
    _, tied, _ = selector.aggregate_candidates(selections_with_scores())
    assert tied['candidate_index'] == 1


@pytest.mark.parametrize('completed', ['control'], indirect=True)
def test_control_winner_must_be_disclosed_as_duplicate_without_confirmation(completed):
    root, _, _ = completed
    result = selector.run(root)
    assert result['duplicate_of_legacy_shared_control']
    assert 'do not launch a separate Refined duplicate' in result['confirmation_disposition']
    assert not result['confirmation_config_created'] and not result['confirmation_jobs_launched']
    assert result['winner']['candidate_index'] == 0


@pytest.mark.parametrize('score,match', [(float('nan'), 'finite'), (float('inf'), 'finite'),
                                       (-1., 'nonnegative'), (True, 'finite')])
def test_invalid_candidate_score_fails_closed(score, match):
    selections = selections_with_scores()
    selections[2]['candidates'][3]['validation_mse'] = score
    with pytest.raises(ValueError, match=match):
        selector.aggregate_candidates(selections)


def test_zero_control_rejected_but_exact_zero_candidate_is_valid_protocol_value():
    selections = selections_with_scores()
    selections[0]['candidates'][0]['validation_mse'] = 0.
    with pytest.raises(ValueError, match='strictly positive'):
        selector.aggregate_candidates(selections)
    selections = selections_with_scores([[1., 0., 1., 2.]] * 5)
    _, winner, _ = selector.aggregate_candidates(selections)
    assert winner['candidate_index'] == 1 and winner['mean_relative_validation_mse'] == 0.


def test_exact_five_tasks_and_four_candidates_are_required():
    selections = selections_with_scores()
    with pytest.raises(ValueError, match='Exactly five'):
        selector.aggregate_candidates(selections[:-1])
    repeated = deepcopy(selections); repeated[-1] = repeated[0]
    with pytest.raises(ValueError, match='exactly'):
        selector.aggregate_candidates(repeated)
    selections[1]['candidates'].pop()
    with pytest.raises(ValueError, match='exactly four'):
        selector.aggregate_candidates(selections)


def test_missing_dataset_preflight_cannot_create_outputs(completed):
    root, _, calls = completed
    (root / 'illness').rename(root.parent / 'moved_illness')
    with pytest.raises(ValueError, match='five dataset directories'):
        selector.run(root)
    assert len(calls) == 20 and not (root / 'global_selection.json').exists()


def test_missing_report_does_not_trigger_training_or_recreate_report(completed):
    root, _, calls = completed
    path = root / 'illness' / 'study_complete.json'
    path.unlink()
    with pytest.raises(FileNotFoundError, match='Completed study evidence missing'):
        selector.run(root)
    assert not path.exists() and len(calls) == 20
    assert not (root / 'global_selection.json').exists()


@pytest.mark.parametrize('change', ['source_hash', 'steps', 'seed'])
def test_changed_source_or_frozen_training_identity_rejected(completed, change):
    root, _, _ = completed
    path = root / 'ecb_fx8' / 'study_design.json'
    design = study.read_json(path)
    if change == 'source_hash':
        design['source_hashes']['src/rememtree/model.py'] = '0' * 64
    elif change == 'steps':
        design['tasks'][0]['candidates'][2]['training_config']['steps'] = 301
    else:
        design['seed'] += 1
    save_json(path, design)
    with pytest.raises(ValueError, match='identity|configuration'):
        selector.run(root)
    assert not (root / 'global_selection.json').exists()


def test_changed_original_source_is_rechecked_not_just_saved_report(completed):
    root, source, _ = completed
    (source.parent / 'data' / 'etth1.csv').write_text('corrupted source', encoding='utf-8')
    with pytest.raises(ValueError):
        selector.run(root)
    assert not (root / 'global_selection.json').exists()


def test_nonwinning_checkpoint_corruption_is_rejected(completed):
    root, _, _ = completed
    checkpoint = root / 'etth1' / 'etth1' / 'candidate3_unit_norm__directional' / 'training' / 'checkpoint.pt'
    checkpoint.write_bytes(b'corrupt')
    with pytest.raises(Exception):
        selector.run(root)
    assert not (root / 'global_selection.json').exists()


def test_sealed_global_choice_cannot_be_overwritten(completed):
    root, _, _ = completed
    result = selector.run(root)
    path = root / 'global_selection.json'
    result['winner']['candidate_index'] = 3
    save_json(path, result)
    before = path.read_bytes()
    with pytest.raises(ValueError, match='Immutable global selection changed'):
        selector.run(root)
    assert path.read_bytes() == before
