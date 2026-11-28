"""Four fixed phase-3 figures, only after all 54 evaluations are sealed.

Run in the original frozen workspace; this command never repairs reports, trains,
selects on test, or silently remaps recorded absolute paths. PNG/PDF output must
be new or empty. All tasks were observed previously: this is exploration, not
independent confirmation. Seed SD is descriptive, not a confidence interval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_dataset_evaluation as evaluation
from rememtree.utils import sha256, save_json

DATASETS = evaluation.DATASETS
SEEDS = evaluation.SEEDS
VARIANTS = evaluation.VARIANTS
NAMES = {'etth1': 'ETTh1', 'exchange_rate': 'ExchangeRate', 'illness': 'ILI',
         'ecb_fx8': 'ECB FX8', 'weather_clean': 'Weather clean', 'etth2': 'ETTh2'}
METHODS = {'full_retain': 'Full tree', 'base': 'Same-checkpoint reference',
           'persistence_raw': 'Raw persistence'}
CANDIDATE_NAMES = ('0: level / MSE', '1: delta prior / MSE',
                   '2: level / mixed', '3: delta prior / mixed')
COLORS = ('#304C89', '#D17A22', '#5D9167', '#A3488D')
FIGURES = {'S01': 'All 24 validation candidates: MSE/MAE relative to new control',
           'S02': 'Six tasks, three prediction policies: test MSE/MAE and seed variation',
           'S03': 'Within-checkpoint full-tree contribution over its reference, by seed',
           'S04': 'Complete validation minimax curves for all 24 candidates'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_file(path, digest, inputs):
    path = Path(path).resolve()
    require(path.is_file() and sha256(path) == digest, f'Artifact hash mismatch: {path}')
    require(str(path) not in inputs or inputs[str(path)] == digest, 'Conflicting input hashes')
    inputs[str(path)] = digest
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def exact_test_scope(records):
    keys = [(r['expected']['dataset'], r['expected']['seed'], r['variant']) for r in records]
    expected = [(d, s, v) for d in DATASETS for s in SEEDS for v in VARIANTS]
    require(keys == expected and len({str(Path(r['path']).resolve()) for r in records}) == 54,
            'Incomplete, duplicated or reordered 54-evaluation scope')


def validation_curve(job, inputs):
    """Retain every scheduled point, even when a candidate regresses."""
    path = Path(job['folder']) / 'train_log.csv'
    checked_file(path, job['files_sha256']['train_log.csv'], inputs)
    # Python float() round-trips serialized binary64 scores and avoids depending
    # on pandas' version-specific/default fast decimal parser for exact ties.
    log = pd.read_csv(path, converters={name: lambda value: float(value) if value else np.nan
                     for name in ('val_standardized_mse', 'val_standardized_mae', 'val_selection_score')})
    cfg = job['config']
    require(log['step'].tolist() == list(range(1, cfg['steps'] + 1)), 'Incomplete training curve')
    expected = [s for s in range(1, cfg['steps'] + 1)
                if s == 1 or s % cfg.get('validate_every', 50) == 0 or s == cfg['steps']]
    points = log.loc[log['val_selection_score'].notna()]
    require(points['step'].tolist() == expected, 'Missing or extra scheduled validation point')
    values = points[['val_standardized_mse', 'val_standardized_mae', 'val_selection_score']].to_numpy()
    require(np.isfinite(values).all() and (values >= 0).all(), 'Invalid validation curve values')
    scores = np.maximum(values[:, 0] / cfg['selection_mse_normalizer'],
                        values[:, 1] / cfg['selection_mae_normalizer'])
    require(np.allclose(scores, values[:, 2], rtol=1e-12, atol=1e-12), 'Validation minimax score mismatch')
    # Checkpoint ties were resolved on the logged binary64 score, not on a
    # newly rounded division of the two separately serialized component metrics.
    best = int(np.argmin(values[:, 2]))
    require(int(points.iloc[best]['step']) == job['best_step'], 'Curve checkpoint is not earliest minimax optimum')
    return {'dataset': job['dataset'], 'candidate_index': job['candidate_index'],
            'steps': points['step'].astype(int).tolist(), 'scores': values[:, 2].tolist(),
            'best_step': job['best_step'], 'budget': cfg['steps']}


def load_verified(studies, results, project):
    """Read-only re-audit. The completion gate precedes every test prediction read."""
    studies, results, project = Path(studies).resolve(), Path(results).resolve(), Path(project).resolve()
    inputs = {}
    marker = results / 'dataset_evaluation_complete.json'
    require(marker.is_file(), 'All 54 evaluations must be complete before plotting')
    checked_file(marker, sha256(marker), inputs)
    complete = read_json(marker)
    require(complete.get('status') == 'complete' and complete.get('evaluations') == 54
            and complete.get('training_jobs_verified') == 36 and complete.get('selected_checkpoints') == 18,
            'Completion marker must cover 36 trainings and 54 evaluations')
    require(complete.get('datasets') == list(DATASETS) and complete.get('variants') == list(VARIANTS)
            and complete.get('primary_prediction_variant') == 'full_retain'
            and complete.get('analysis_stage') == 'post_test_exploration'
            and complete.get('independent_confirmation') is False
            and complete.get('test_tasks_previously_observed') is True
            and complete.get('test_selection_or_retraining') is False,
            'Completion scope differs from the exploratory fixed protocol')
    freeze_path = checked_file(results / 'pretest_freeze.json', complete['pretest_freeze_sha256'], inputs)
    freeze = read_json(freeze_path)
    require(Path(freeze['studies_root']).resolve() == studies and Path(freeze['output_root']).resolve() == results,
            'Run in the original frozen workspace; recorded roots do not match')
    require(freeze['datasets'] == list(DATASETS) and freeze['seeds'] == list(SEEDS)
            and freeze['variants'] == list(VARIANTS) and freeze['training_job_count'] == 36
            and freeze['selected_checkpoint_count'] == 18 and freeze['expected_test_evaluation_count'] == 54,
            'Frozen training/evaluation scope is incomplete')
    evaluation.assert_frozen(project, freeze)
    for name, digest in freeze['source_files_sha256'].items():
        checked_file(project / name, digest, inputs)
    checked_file(project / 'docs/DATASET_REFINEMENT_PROTOCOL.md', freeze['protocol_sha256'], inputs)
    for path, digest in freeze['evidence_files_sha256'].items():
        checked_file(path, digest, inputs)
    for name, digest in complete['summary_files_sha256'].items():
        target = (results / name).resolve()
        require(target.is_relative_to(results / 'summary'), 'Summary path escapes frozen summary directory')
        checked_file(target, digest, inputs)

    # Independently reconstruct all candidate selection and full-budget training
    # evidence, without calling prepare_freeze/report_frozen (both can write).
    evidence, jobs, selected, files = evaluation.training_evidence(studies)
    require(evidence == freeze['studies'] and jobs == freeze['training_jobs']
            and selected == freeze['selected_checkpoints'] and files == freeze['evidence_files_sha256'],
            'Current complete training evidence differs from the pretest freeze')
    records = freeze['expected_test_evaluations']
    require(records == evaluation.expected_evaluations(results, selected), 'Evaluation checkpoint/policy binding changed')
    exact_test_scope(records)
    require({p.resolve() for p in results.rglob('metrics.json')} == {Path(r['path']).resolve() for r in records},
            'Missing or unplanned test evaluation metrics')
    audit_path = checked_file(results / 'artifact_verification.json', complete['artifact_verification_sha256'], inputs)
    sealed = read_json(audit_path)
    require(sealed.get('passed') is True and sealed.get('count') == 54 and len(sealed.get('checked', [])) == 54,
            'Sealed actual prediction/reload audit must cover all 54 evaluations')
    require([str(Path(a['metrics']).resolve()) for a in sealed['checked']]
            == [str(Path(r['path']).resolve()) for r in records], 'Sealed audit paths differ from fixed evaluation scope')

    candidates, curves, choices = [], [], {}
    for item in evidence:
        dataset, choice = item['dataset'], item['selection']
        choices[dataset] = choice['winner']['candidate_index']
        mechanism = {k: choice['winner'][k] for k in ('candidate_index', 'base_mode', 'training_loss')}
        require(complete['selected_mechanisms'][dataset] == mechanism, 'Completion selection identity differs')
        require([r['candidate_index'] for r in choice['candidates']] == list(range(4)), 'All four candidates are required')
        candidates.extend({**r, 'dataset': dataset} for r in choice['candidates'])
        first_seed = sorted((j for j in item['training_jobs'] if j['seed'] == SEEDS[0]),
                            key=lambda j: j['candidate_index'])
        require([j['candidate_index'] for j in first_seed] == list(range(4)), 'Missing first-seed candidate curve')
        curves.extend(validation_curve(job, inputs) for job in first_seed)

    metrics, task_identity = [], {}
    for record, saved in zip(records, sealed['checked'], strict=True):
        actual = evaluation.check_evaluation(record)
        require(actual == saved, 'Actual source/prediction/reload evidence changed after completion')
        dataset = record['expected']['dataset']
        signature = {k: actual[k] for k in ('truth_sha256', 'origin_sha256', 'task_signature', 'predictions_checked')}
        task_identity.setdefault(dataset, signature)
        require(signature == task_identity[dataset], 'Policies/seeds differ in actual test targets or coverage')
        folder = Path(record['path']).parent
        for name, digest in [('metrics.json', actual['metrics_sha256']), ('predictions.npz', actual['predictions_sha256']),
                             ('reload_check.json', actual['reload_sha256'])]:
            checked_file(folder / name, digest, inputs)
        for name in ('data_manifest.json', 'job_status.json'):
            checked_file(folder / name, sha256(folder / name), inputs)
        metric = read_json(record['path'])
        with np.load(folder / 'predictions.npz', allow_pickle=False) as data:
            prediction_hash = hashlib.sha256(np.asarray(data['y_pred'], dtype='<f8').tobytes()).hexdigest()
        metrics.append({**metric, '_prediction_sha256': prediction_hash})
    require(sum(a['predictions_checked'] for a in sealed['checked']) == sealed['heldout_predictions_checked'],
            'Sealed held-out prediction total is inconsistent')
    return {'candidates': candidates, 'curves': curves, 'choices': choices, 'metrics': metrics,
            'inputs_sha256': inputs, 'test_predictions_checked': sealed['heldout_predictions_checked']}


def policy_groups(metrics, dataset):
    groups = []
    for variant in VARIANTS:
        rows = sorted((m for m in metrics if m['dataset'] == dataset and m['execution_variant'] == variant),
                      key=lambda m: m['seed'])
        require([m['seed'] for m in rows] == list(SEEDS), 'Incomplete or duplicate policy seed coverage')
        require(all(np.isfinite(m[k]) and m[k] >= 0 for m in rows for k in ('mse', 'mae')),
                'Nonfinite or negative primary metric')
        identical = len({m['_prediction_sha256'] for m in rows}) == 1
        if variant == 'persistence_raw':
            require(identical, 'Raw persistence predictions must be identical across training seeds')
        if identical:
            require(all(m[k] == rows[0][k] for m in rows for k in ('mse', 'mae')),
                    'Identical forecasts have inconsistent metric values')
        groups.append({'variant': variant, 'rows': rows, 'identical_predictions': identical,
                       'display_seed_sd': variant == 'full_retain' or not identical})
    for values in zip(*(g['rows'] for g in groups), strict=True):
        require(len({m['checkpoint_sha256'] for m in values}) == 1,
                'Full/reference/persistence rows must use the same checkpoint per seed')
    return groups


def save_figure(fig, key, output, artifacts):
    for extension in ('png', 'pdf'):
        path = output / f'{key}.{extension}'
        fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
        artifacts[path.name] = sha256(path)
    plt.close(fig)


def plot_candidates(data, output, artifacts):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2), constrained_layout=True)
    for axis, dataset in zip(axes.flat, DATASETS, strict=True):
        rows = sorted((r for r in data['candidates'] if r['dataset'] == dataset), key=lambda r: r['candidate_index'])
        require([r['candidate_index'] for r in rows] == list(range(4)), 'All four validation candidates must be shown')
        x = np.asarray([r['mse_ratio_to_new_control'] for r in rows])
        y = np.asarray([r['mae_ratio_to_new_control'] for r in rows])
        require(np.isfinite(x).all() and np.isfinite(y).all(), 'Invalid validation ratios')
        axis.axvline(1, color='.65', linewidth=1, linestyle='--'); axis.axhline(1, color='.65', linewidth=1, linestyle='--')
        for i in range(4):
            selected = i == data['choices'][dataset]
            axis.scatter(x[i], y[i], c=COLORS[i], s=170 if selected else 62, marker='*' if selected else 'o',
                         edgecolor='black' if selected else 'white', linewidth=.65, zorder=4)
            # Fixed offsets keep ties visible without moving the plotted data.
            axis.annotate(str(i), (x[i], y[i]), xytext=((8, 8), (8, -14), (-14, 8), (-14, -14))[i],
                          textcoords='offset points', fontsize=10, color=COLORS[i], weight='bold')
        axis.set_title(NAMES[dataset]); axis.set_xlabel('Validation MSE / new control MSE')
        axis.set_ylabel('Validation MAE / new control MAE'); axis.grid(alpha=.16); axis.margins(.22)
    handles = [plt.Line2D([], [], marker='o', linestyle='', color=COLORS[i], label=CANDIDATE_NAMES[i]) for i in range(4)]
    handles.append(plt.Line2D([], [], marker='*', linestyle='', color='black', markersize=11, label='Validation-selected candidate'))
    fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False)
    fig.suptitle('S01  All validation candidates, including regressions\nLower left is better; dashed lines mark candidate 0; one development seed', fontsize=13)
    save_figure(fig, 'S01', output, artifacts)


def plot_test_metrics(data, output, artifacts):
    fig, axes = plt.subplots(2, 6, figsize=(21, 8), constrained_layout=True)
    seed_evidence = {}
    for column, dataset in enumerate(DATASETS):
        groups = policy_groups(data['metrics'], dataset)
        seed_evidence[dataset] = {}
        for position, group in enumerate(groups):
            rows, variant = group['rows'], group['variant']
            seed_evidence[dataset][variant] = {'seed_count': 3, 'identical_predictions': group['identical_predictions'],
                                              'seed_sd_displayed': group['display_seed_sd']}
            for metric_index, key in enumerate(('mse', 'mae')):
                axis = axes[metric_index, column]
                values = np.asarray([r[key] for r in rows])
                axis.bar(position, values.mean(), width=.65, color=COLORS[position], alpha=.68)
                if group['display_seed_sd']:
                    axis.errorbar(position, values.mean(), yerr=values.std(ddof=1), color='black', capsize=4, linewidth=1)
                    axis.scatter(position + np.linspace(-.14, .14, 3), values, c=COLORS[position], edgecolors='black', s=24, zorder=3)
                else:
                    axis.scatter(position, values[0], marker='D', color='black', s=25, zorder=3)
                axis.set_xticks(range(3), ['Full', 'Reference', 'Persistence'], rotation=30, ha='right')
                axis.set_title(NAMES[dataset] if metric_index == 0 else '')
                axis.set_ylabel(key.upper() + ' (standardized)'); axis.grid(axis='y', alpha=.15)
        # Setting a manual lower limit disables autoscaling. Do it only after
        # every policy is added, otherwise later (possibly worse) bars clip.
        for axis in axes[:, column]:
            axis.set_ylim(bottom=0)
    fig.suptitle('S02  All six exploratory test tasks: fixed prediction policies\nBars: seed mean; dots: trained seeds; whiskers: sample SD (not confidence intervals); diamond: identical forecasts collapsed', fontsize=13)
    save_figure(fig, 'S02', output, artifacts)
    return seed_evidence


def plot_contributions(data, output, artifacts):
    fig, axes = plt.subplots(2, 6, figsize=(21, 7.5), constrained_layout=True)
    pairs = []
    for column, dataset in enumerate(DATASETS):
        full, reference, _ = policy_groups(data['metrics'], dataset)
        for metric_index, key in enumerate(('mse', 'mae')):
            axis = axes[metric_index, column]
            values = []
            for a, b in zip(full['rows'], reference['rows'], strict=True):
                difference = b[key] - a[key]
                values.append(difference)
                pairs.append({'dataset': dataset, 'seed': a['seed'], 'metric': key,
                              'reference_minus_full': difference, 'checkpoint_sha256': a['checkpoint_sha256']})
            axis.axhline(0, color='.45', linewidth=1)
            axis.scatter(range(3), values, c=[COLORS[0] if v >= 0 else '#BD4932' for v in values], s=48, zorder=3)
            axis.set_xticks(range(3), ['seed 1', 'seed 2', 'seed 3'], rotation=30)
            axis.set_title(NAMES[dataset] if metric_index == 0 else '')
            axis.set_ylabel('Reference ' + key.upper() + ' - full ' + key.upper())
            axis.grid(axis='y', alpha=.15); axis.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3))
    fig.suptitle('S03  Tree contribution with the reference held fixed within each checkpoint\nPositive values improve prediction; negative values worsen it; three paired seeds, no test-based filtering', fontsize=13)
    save_figure(fig, 'S03', output, artifacts)
    return pairs


def plot_curves(data, output, artifacts):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.3), constrained_layout=True)
    for axis, dataset in zip(axes.flat, DATASETS, strict=True):
        curves = sorted((r for r in data['curves'] if r['dataset'] == dataset), key=lambda r: r['candidate_index'])
        require([r['candidate_index'] for r in curves] == list(range(4)), 'All four complete learning curves are required')
        for curve in curves:
            i = curve['candidate_index']; selected = i == data['choices'][dataset]
            axis.plot(curve['steps'], curve['scores'], color=COLORS[i], marker='.', markersize=3,
                      linewidth=2.5 if selected else 1.2, alpha=1 if selected else .8)
            at = curve['steps'].index(curve['best_step'])
            axis.scatter(curve['best_step'], curve['scores'][at], color=COLORS[i],
                         marker='*' if selected else 'o', s=130 if selected else 40, edgecolor='black', linewidth=.5, zorder=3)
        axis.axhline(1, color='.65', linestyle='--', linewidth=.8)
        axis.set_xlim(0, 1.03 * max(c['budget'] for c in curves)); axis.set_title(NAMES[dataset])
        axis.set_xlabel('Training step (entire declared budget)')
        axis.set_ylabel('max(MSE / source MSE, MAE / source MAE)'); axis.grid(alpha=.15)
    handles = [plt.Line2D([], [], color=COLORS[i], label=CANDIDATE_NAMES[i]) for i in range(4)]
    fig.legend(handles=handles, loc='outside lower center', ncol=4, frameon=False)
    fig.suptitle('S04  Every scheduled validation point of all 24 candidates\nSource normalizers fixed before training; circle: checkpoint; star/bold: selected candidate; no curve truncation', fontsize=13)
    save_figure(fig, 'S04', output, artifacts)


def run(studies='results/dataset_refinement', results='results/dataset_evaluation',
        output='figures/dataset_refinement'):
    project = evaluation.project_root()
    with evaluation.working_directory(project):
        studies, results, output = Path(studies).resolve(), Path(results).resolve(), Path(output).resolve()
        require(not output.exists() or (output.is_dir() and not any(output.iterdir())), 'Figure output must be new/empty')
        require(not output.is_relative_to(studies) and not output.is_relative_to(results)
                and not studies.is_relative_to(output) and not results.is_relative_to(output),
                'Figure output must be separate from sealed evidence')
        data = load_verified(studies, results, project)
        output.mkdir(parents=True, exist_ok=True)
        artifacts = {}
        plot_candidates(data, output, artifacts)
        variability = plot_test_metrics(data, output, artifacts)
        contributions = plot_contributions(data, output, artifacts)
        plot_curves(data, output, artifacts)
        # Detect concurrent edits before sealing the figures; no stale source
        # report can silently become a figure manifest.
        for path, digest in data['inputs_sha256'].items():
            require(sha256(path) == digest, f'Input changed during rendering: {path}')
        report = {'status': 'complete', 'analysis_stage': 'post_test_exploration',
                  'independent_confirmation': False, 'scope': evaluation.SCOPE,
                  'datasets': list(DATASETS), 'seeds': list(SEEDS), 'policies': list(VARIANTS),
                  'test_evaluations_verified': 54, 'training_jobs_verified': 36,
                  'validation_candidates': 24, 'validation_curve_count': 24,
                  'test_predictions_checked': data['test_predictions_checked'],
                  'figure_types': FIGURES, 'source_files_sha256': data['inputs_sha256'],
                  'artifacts_sha256': artifacts, 'seed_variability_evidence': variability,
                  'same_checkpoint_contributions': contributions,
                  'interpretation': ['Primary metrics use uncropped standardized true targets.',
                    'New control has one development seed unless it was selected; no unmeasured three-seed control comparison is shown.',
                    'Identical reference/persistence forecasts are collapsed, without fabricated training variability.',
                    'Seed SD describes three trained models, not uncertainty over time or datasets.',
                    'S03 attributes only full-minus-reference differences within a checkpoint, not gains due to the reference prior.',
                    'S01 uses new-control ratios; S04 uses the separately frozen source-checkpoint normalizers.',
                    'No significance, universal superiority, SOTA, or controller-efficiency claim is made.']}
        save_json(output / 'figure_manifest.json', report)
        return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studies', default='results/dataset_refinement')
    parser.add_argument('--results', default='results/dataset_evaluation')
    parser.add_argument('--output', default='figures/dataset_refinement')
    args = parser.parse_args()
    result = run(args.studies, args.results, args.output)
    print(json.dumps({'status': result['status'], 'figure_types': list(result['figure_types']),
                      'test_evaluations_verified': result['test_evaluations_verified']}, ensure_ascii=False))
