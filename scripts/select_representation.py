"""Verify five completed validation-only studies and select one shared mechanism.

This script never trains, evaluates test data, or creates a confirmation job. It
reuses only the study runner's report-only verification path. Run one writer at
a time after all five independent dataset study roots are complete.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_representation_study as study
from rememtree.utils import sha256


REPORT_FILES = ('study_design.json', 'training_complete.json',
                'study_complete.json', 'representation_study_candidates.csv')


def aggregate_candidates(selections):
    """Apply the predeclared equal-task relative-MSE rule, with exact ties."""
    if len(selections) != len(study.DATASETS):
        raise ValueError('Exactly five dataset selections are required')
    by_dataset = {item['dataset']: item for item in selections}
    if len(by_dataset) != len(selections) or set(by_dataset) != set(study.DATASETS):
        raise ValueError('Dataset selections must match the five predeclared tasks exactly')
    ratios = [[] for _ in study.CANDIDATES]
    rows = []
    for dataset in study.DATASETS:
        selection = by_dataset[dataset]
        if (selection.get('seed') != study.SEED or selection.get('horizon') != study.HORIZON
                or selection.get('selection_metric') != 'standardized_unclipped_mse'
                or selection.get('selection_split') != 'validation only'
                or selection.get('test_predictions_performed') is not False):
            raise ValueError(f'{dataset}: validation selection identity differs')
        candidates = selection['candidates']
        if len(candidates) != 4 or [r.get('candidate_index') for r in candidates] != list(range(4)):
            raise ValueError(f'{dataset}: exactly four candidates in declared order are required')
        for index, candidate in enumerate(candidates):
            if (candidate.get('dataset') != dataset or candidate.get('seed') != study.SEED
                    or candidate.get('horizon') != study.HORIZON
                    or candidate.get('suite_role') != 'development'
                    or candidate.get('test_predictions_performed') is not False
                    or any(candidate.get(k) != v for k, v in study.CANDIDATES[index].items())):
                raise ValueError(f'{dataset}: candidate identity/mechanism differs')
            score = candidate.get('validation_mse')
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or score < 0:
                raise ValueError(f'{dataset}: validation MSE must be finite and nonnegative')
        control = candidates[0]['validation_mse']
        if control <= 0:
            raise ValueError(f'{dataset}: control validation MSE must be strictly positive')
        for index, candidate in enumerate(candidates):
            ratio = candidate['validation_mse'] / control
            if not math.isfinite(ratio):
                raise ValueError(f'{dataset}: relative validation MSE is not finite')
            ratios[index].append(ratio)
            rows.append({**candidate, 'control_validation_mse': control,
                         'relative_validation_mse': ratio})
    summaries = []
    for index, mechanism in enumerate(study.CANDIDATES):
        # Divide before fsum to avoid overflowing the sum of finite ratios.
        mean = math.fsum(value / len(study.DATASETS) for value in ratios[index])
        if not math.isfinite(mean):
            raise ValueError('Mean relative validation MSE is not finite')
        summaries.append({'candidate_index': index,
                          'candidate_label': '__'.join(mechanism.values()), **mechanism,
                          'mean_relative_validation_mse': mean,
                          'dataset_ratios': dict(zip(study.DATASETS, ratios[index]))})
    winner = min(summaries, key=lambda r: (r['mean_relative_validation_mse'], r['candidate_index']))
    for row in rows:
        row['mean_relative_validation_mse'] = summaries[row['candidate_index']]['mean_relative_validation_mse']
        row['globally_selected'] = row['candidate_index'] == winner['candidate_index']
    return summaries, winner, rows


def _preflight(studies):
    if not studies.is_dir():
        raise FileNotFoundError(f'Study root does not exist: {studies}')
    directories = {path.name for path in studies.iterdir() if path.is_dir()}
    if directories != set(study.DATASETS):
        raise ValueError(f'Exactly the five dataset directories are required; missing={sorted(set(study.DATASETS)-directories)}, extra={sorted(directories-set(study.DATASETS))}')
    designs = {}
    for dataset in study.DATASETS:
        root = studies / dataset
        for name in (*REPORT_FILES, f'{dataset}/selection.json'):
            if not (root / name).is_file():
                raise FileNotFoundError(f'Completed study evidence missing: {root / name}')
        design = study.read_json(root / 'study_design.json')
        if (design.get('datasets') != [dataset] or design.get('seed') != study.SEED
                or design.get('horizon') != study.HORIZON or design.get('suite_role') != 'development'
                or design.get('candidate_order') != list(study.CANDIDATES)
                or design.get('from_scratch') is not True
                or design.get('source_weights_copied') is not False
                or design.get('source_test_metrics_read') is not False
                or design.get('test_predictions_performed') is not False):
            raise ValueError(f'{dataset}: study design identity differs')
        tasks = design.get('tasks', [])
        if len(tasks) != 1 or tasks[0].get('dataset') != dataset:
            raise ValueError(f'{dataset}: expected exactly one matching task')
        candidates = tasks[0].get('candidates', [])
        if len(candidates) != 4 or [c.get('index') for c in candidates] != list(range(4)):
            raise ValueError(f'{dataset}: expected four design candidates')
        for index, candidate in enumerate(candidates):
            config = candidate.get('training_config', {})
            required = {'dataset': dataset, 'horizon': study.HORIZON, 'seed': study.SEED,
                        'steps': 300, 'device': 'cpu', 'debug': True, 'threads': 1,
                        'basis': 'complete', 'suite_role': 'development',
                        'selection_metric': 'standardized_unclipped_mse', **study.CANDIDATES[index]}
            if candidate.get('mechanism') != study.CANDIDATES[index] or any(config.get(k) != v for k, v in required.items()):
                raise ValueError(f'{dataset}: candidate configuration differs from frozen protocol')
        designs[dataset] = design
    first = designs[study.DATASETS[0]]
    for dataset, design in designs.items():
        for key in ('phase1_results_root', 'next_project_root', 'source_hashes'):
            if design.get(key) != first.get(key):
                raise ValueError(f'{dataset}: inconsistent study source identity ({key})')
    if set(first.get('source_hashes', {})) != set(study.CODE_FILES):
        raise ValueError('Study source hashes do not cover the frozen code files')
    return designs


def _csv_text(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def run(studies):
    project = study.assert_next_import()
    studies = Path(studies).resolve()
    designs = _preflight(studies)
    selections, evidence = [], []
    for dataset in study.DATASETS:
        root = studies / dataset
        # stage='report' rebuilds the original source/config identities and
        # revalidates ALL four checkpoint artifacts. No training branch runs.
        report = study.run(designs[dataset]['phase1_results_root'], root, [dataset], stage='report')
        if report.get('status') != 'complete' or report.get('training_jobs') != 4 or len(report['selections']) != 1:
            raise ValueError(f'{dataset}: report is not a complete four-candidate study')
        selections.append(report['selections'][0])
        evidence.append({'dataset': dataset, 'study_root': str(root),
                         'artifacts_sha256': {name: sha256(root/name) for name in (*REPORT_FILES, f'{dataset}/selection.json')}})
    summaries, winner, rows = aggregate_candidates(selections)
    duplicate = winner['candidate_index'] == 0
    protocol = project / 'docs/REFINEMENT_PROTOCOL.md'
    if not protocol.is_file():
        raise FileNotFoundError('The predeclared refinement protocol must exist')
    payload = {'schema_version': 1, 'status': 'complete',
               'study': 'global_validation_only_representation_selection_v1',
               'datasets': list(study.DATASETS), 'seed': study.SEED, 'horizon': study.HORIZON,
               'training_steps_per_candidate': 300, 'candidate_count': 4, 'training_jobs_verified': 20,
               'selection_split': 'validation only', 'selection_metric': 'standardized_unclipped_mse',
               'aggregation': 'Equal-weight arithmetic mean across the five tasks of candidate validation MSE / that task legacy/shared validation MSE.',
               'tie_rule': 'Smallest declared candidate_index on exact equality; no tolerance-based tie.',
               'candidate_summaries': summaries, 'winner': winner, 'candidate_evidence': rows,
               'phase1_results_root': designs[study.DATASETS[0]]['phase1_results_root'],
               'source_hashes': designs[study.DATASETS[0]]['source_hashes'],
               'study_evidence': evidence, 'protocol_path': str(protocol), 'protocol_sha256': sha256(protocol),
               'selector_sha256': sha256(Path(__file__)),
               'duplicate_of_legacy_shared_control': duplicate,
               'confirmation_config_created': False, 'confirmation_jobs_launched': False,
               'confirmation_disposition': ('Winner duplicates the legacy/shared control. Train and report the ETTh2 control only once; do not launch a separate Refined duplicate.' if duplicate else
                                            'One non-default mechanism is selected. Bind the frozen ETTh2 confirmation template explicitly to this evidence; this script does not create or launch it.'),
               'source_test_metrics_read': False, 'test_predictions_performed': False,
               'loader_disclosure': designs[study.DATASETS[0]]['loader_disclosure'],
               'scope': 'One seed on five development validation tasks. This is neither held-out test evidence nor a claim of universal improvement.'}
    target = studies / 'global_selection.json'
    csv_target = studies / 'global_selection_candidates.csv'
    # Check both destinations before writing either, preserving sealed results.
    if target.exists() and study.read_json(target) != payload:
        raise ValueError('Immutable global selection changed; preserve the existing report')
    if csv_target.exists() and csv_target.read_bytes() != _csv_text(rows).encode('utf-8'):
        raise ValueError('Immutable global selection CSV changed; preserve the existing report')
    study.immutable_csv(csv_target, rows)
    study.immutable_json(target, payload)
    return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studies', default='results/representation_study',
                        help='Root containing exactly the five completed dataset study directories')
    args = parser.parse_args()
    result = run(args.studies)
    print(json.dumps({'status': result['status'], 'winner': result['winner'],
                      'duplicate_of_legacy_shared_control': result['duplicate_of_legacy_shared_control'],
                      'confirmation_jobs_launched': False, 'test_predictions_performed': False}, ensure_ascii=False))
