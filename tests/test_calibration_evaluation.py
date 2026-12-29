"""Adversarial freeze/inventory checks and a real derived-checkpoint smoke."""
from copy import deepcopy
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]/'scripts'))
import run_calibration_evaluation as runner
from rememtree.utils import save_json, sha256


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    project = tmp_path/'project'; project.mkdir(); (project/'docs').mkdir(); (project/'src').mkdir()
    (project/runner.study.PROTOCOL).write_text('Synthetic frozen protocol')
    (project/'src/frozen.py').write_text('FROZEN = True\n')
    own, baseline = [], {'training_jobs': [], 'selected_checkpoints': [], 'files_sha256': {}, 'test_predictions_performed': False}
    files = {}
    for dataset in runner.DATASETS:
        rows = []
        for seed in runner.SEEDS:
            for arm in runner.study.ARMS:
                folder = project/dataset/str(seed)/arm; folder.mkdir(parents=True)
                parent, child = folder/'parent.pt', folder/'child.pt'
                parent.write_text(f'{dataset} {seed} {arm} parent'); child.write_text(f'{dataset} {seed} {arm} child')
                save_json(folder/'calibration.json', {'checkpoint_sha256': sha256(child)})
                manifest = {'dataset': dataset, 'lookback': 16 if arm == 'control' else 32}
                rows.append({'dataset': dataset, 'seed': seed, 'arm': arm, 'data_manifest': manifest,
                    'config': {'base_mode': 'persistence_prior'}, 'parent_checkpoint': str(parent),
                    'parent_checkpoint_sha256': sha256(parent), 'checkpoint': str(child),
                    'checkpoint_sha256': sha256(child), 'calibration_path': str(folder/'calibration.json')})
                for p in (parent, child, folder/'calibration.json'): files[str(p)] = sha256(p)
        own.append({'dataset': dataset, 'all_children': rows, 'selections': [{'primary_arm': 'refined'}]})
        for seed in runner.SEEDS:
            for model in runner.BASELINES:
                folder = project/dataset/str(seed)/model; folder.mkdir(parents=True)
                checkpoint = folder/'checkpoint.pt'; checkpoint.write_text(f'{dataset} {seed} {model}')
                baseline['selected_checkpoints'].append({'dataset': dataset, 'model': model, 'seed': seed,
                    'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
                    'data_manifest': {'dataset': dataset, 'lookback': 32}})
                files[str(checkpoint)] = sha256(checkpoint)
    monkeypatch.setattr(runner.study, 'assert_import', lambda: project)
    monkeypatch.setattr(runner, 'own_evidence', lambda _: (deepcopy(own), [r for x in own for r in x['all_children']], dict(files)))
    monkeypatch.setattr(runner, 'baseline_evidence', lambda *_: deepcopy(baseline))
    return project, own, baseline, project/'results/evaluation'


def test_exact_216_inventory_primary_is_alias_and_persistence_once(evidence):
    project, own, baseline, output = evidence
    records = runner.expected_evaluations(output, own, baseline)
    assert len(records) == 216 and len({r['path'] for r in records}) == 216
    assert sum(r['primary'] for r in records) == 18
    assert sum(r['variant'] == 'persistence_raw' for r in records) == 18
    assert sum(r['kind'] == 'baseline' for r in records) == 90
    for r in records:
        assert sha256(r['checkpoint']) == r['expected']['checkpoint_sha256']
        assert not r['primary'] or (r['arm'] == 'refined' and r['variant'] == 'calibrated')
    damaged = deepcopy(own); damaged[-1]['all_children'].pop()
    with pytest.raises(ValueError, match='216'): runner.expected_evaluations(output, damaged, baseline)


def test_freeze_is_immutable_no_prediction_before_complete_evidence(evidence, monkeypatch):
    project, own, baseline, output = evidence
    monkeypatch.setattr(runner, 'evaluate', lambda *_: pytest.fail('No prediction before freeze'))
    with pytest.raises(ValueError, match='pre-existing'): runner.run('evaluate', 'own', 'baselines', output)
    frozen = runner.run('freeze', 'own', 'baselines', output)
    assert frozen['training_job_count'] == 216 and frozen['derived_checkpoint_count'] == 36
    assert frozen['independent_confirmation'] is False
    before = (output/'pretest_freeze.json').read_bytes()
    assert runner.run('freeze', 'own', 'baselines', output) == frozen
    assert (output/'pretest_freeze.json').read_bytes() == before
    Path(own[0]['all_children'][0]['checkpoint']).write_text('Substituted weights')
    with pytest.raises(ValueError, match='changed'): runner.run('evaluate', 'own', 'baselines', output)


def test_partial_test_directory_is_never_adopted(evidence):
    _, _, _, output = evidence
    folder = output/'benchmark/partial'; folder.mkdir(parents=True)
    (folder/'stdout.log').write_text('incomplete test')
    with pytest.raises(ValueError, match='before global freeze'): runner.run('freeze', 'own', 'baselines', output)
    assert not (output/'pretest_freeze.json').exists()


def test_serial_execution_report_checks_all_targets_and_completed_jobs(evidence, monkeypatch):
    _, _, _, output = evidence
    freeze = runner.run('freeze', 'own', 'baselines', output)
    records = {str(Path(r['path']).parent): r for r in freeze['expected_test_evaluations']}; calls = []
    def simulate(folder):
        r = records[str(folder)]; calls.append(str(folder))
        save_json(folder/'metrics.json', r['expected']); save_json(folder/'data_manifest.json', r['data_manifest'])
    monkeypatch.setattr(runner, 'evaluate', lambda cp, f, policy, split, overrides: simulate(f))
    monkeypatch.setattr(runner, 'evaluate_baseline', lambda cp, f, split, overrides: simulate(f))
    def verify(path, expected, checkpoint, allow_running=False):
        assert runner.read_json(path) == expected
        assert allow_running or runner.read_json(Path(path).parent/'job_status.json')['status'] == 'complete'
        return {'source_targets_verified': True, 'checkpoint_sha256': sha256(checkpoint), 'predictions_checked': 20,
                'truth_sha256': expected['dataset'], 'origin_sha256': 'same',
                'task_signature': {'lookback': records[str(Path(path).parent)]['data_manifest']['lookback']}}
    monkeypatch.setattr(runner, 'verify_evaluation', verify)
    import summarize_results
    monkeypatch.setattr(summarize_results, 'summarize', lambda root, target, comparison_scope:
                        save_json(target/'summary.json', {'count': 216}))
    with pytest.raises(ValueError, match='all 216'): runner.run('report', 'own', 'baselines', output)
    report = runner.run('all', 'own', 'baselines', output)
    assert len(calls) == 216 and report['evaluations'] == 216
    runner.run('evaluate', 'own', 'baselines', output); assert len(calls) == 216
    assert runner.run('report', 'own', 'baselines', output) == report


def test_actual_calibrated_checkpoint_has_exact_full_test_reload(tmp_path):
    from test_reference_objectives import fixture_config
    from rememtree.train import train, checkpoint_load
    from rememtree.calibration import calibrate_checkpoint
    cfg = fixture_config(tmp_path)
    cfg.update(horizon=4, H=4, W=4, K=3, debug=True, threads=1)
    parent = train(cfg, tmp_path/'parent')
    child = calibrate_checkpoint(parent, tmp_path/'child')
    payload = checkpoint_load(child)[1]
    folder = tmp_path/'test'; label = 'Control/calibrated'
    expected = {'dataset': 'fixture', 'horizon': 4, 'seed': cfg['seed'], 'model': label,
                'execution_variant': 'full_retain', 'split': 'test', 'suite_role': 'benchmark',
                'checkpoint_sha256': sha256(child)}
    record = {'path': str(folder/'metrics.json'), 'expected': expected, 'checkpoint': str(child),
              'data_manifest': payload['data_manifest'], 'calibration_path': str(tmp_path/'child/calibration.json')}
    runner.completed_job(folder, 'metrics.json',
        lambda: runner.evaluate(child, folder, 'full_retain', 'test', {'model_label': label, 'suite_role': 'benchmark'}),
        validator=lambda: runner.check_evaluation(record, True))
    audit = runner.check_evaluation(record)
    assert audit['reload_verified_on'] == 'test' and audit['reload_check']['max_abs_diff'] == 0
    assert audit['source_targets_verified'] and audit['predictions_checked'] == 16
