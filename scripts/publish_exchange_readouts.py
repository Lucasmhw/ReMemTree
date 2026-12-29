"""Retain both readout studies, including tradeoffs and paired time-block diagnostics."""
import argparse
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rememtree.utils import save_json, sha256
from evaluate_exchange_pooling import rows
from run_solar_study import read


def bootstrap(delta, length, seed=19, repetitions=2000):
    rng = np.random.default_rng(seed); n = len(delta); means = []
    for _ in range(repetitions):
        starts = rng.integers(0, n, size=(n+length-1)//length)
        indexes = ((starts[:, None]+np.arange(length)) % n).reshape(-1)[:n]
        means.append(float(delta[indexes].mean()))
    lo, hi = np.quantile(means, [.025, .975])
    return dict(block_length=length, replicates=repetitions, mean=float(delta.mean()), lower=float(lo), upper=float(hi))


def publish(project, phase):
    project = Path(project); root = project/f'results/phase{phase}'; evaluation = root/'evaluation'
    audit = read(root/'independent_verification.json')
    if not audit['passed'] or audit['evaluations'] != 9: raise ValueError('Complete verification required')
    report = project/f'reports/exchange_readout_phase{phase}'; assets = project/f'docs/assets/phase{phase}'
    if report.exists() or assets.exists(): raise FileExistsError('Prior publication preserved')
    report.mkdir(parents=True); assets.mkdir(parents=True)
    for name in ('aggregate.csv', 'comparisons.csv', 'per_seed.csv', 'plan.json', 'complete.json', 'validation_audit.json'):
        shutil.copy2(evaluation/name, report/name)
    for src, dst in [('study/plan.json', 'training_plan.json'), ('study/candidate_rows.json', 'all_validation_choices.json'),
                     ('study/complete.json', 'selection.json'), ('independent_verification.json', 'independent_verification.json')]:
        shutil.copy2(root/src, report/dst)
    aggregate = rows(evaluation/'aggregate.csv'); compared = rows(evaluation/'comparisons.csv')
    all_choices = read(root/'study/candidate_rows.json'); winner = all_choices['selected']
    per_seed = rows(evaluation/'per_seed.csv'); errors = {}; predictions = {}
    for variant in ('full', 'reference', 'instant'):
        values = []; forecasts = []
        for seed in (20261130, 20261201, 20261202):
            with np.load(evaluation/variant/str(seed)/'predictions.npz') as a:
                values.append(a['prediction']-a['truth']); forecasts.append(a['prediction'])
                truth = a['truth'].copy()
        errors[variant] = np.stack(values); predictions[variant] = np.stack(forecasts)
    intervals = []
    for comparator in ('reference', 'instant'):
        for power, metric in ((2, 'mse'), (1, 'mae')):
            delta = (np.abs(errors['full'])**power-np.abs(errors[comparator])**power).mean((0, 2))
            for length in (32, 64): intervals.append(dict(comparator=comparator, metric=metric, **bootstrap(delta, length)))
    save_json(report/'paired_block_diagnostics.json', dict(rows=intervals, scope='Descriptive conditional circular-block bootstrap on this observed test; not independent confirmation. Training uncertainty and repeated research selection are not covered.'))
    files = []
    def save(fig, name, caption):
        fig.tight_layout()
        for suffix in ('png', 'pdf'):
            target = assets/f'{name}.{suffix}'; fig.savefig(target, dpi=170, bbox_inches='tight')
            files.append(dict(file=target.name, sha256=sha256(target), caption=caption))
        plt.close(fig)
    def two(): return plt.subplots(1, 2, figsize=(11, 3.7))
    fig, axs = two()
    display = [(r['variant'], float(r['mse']), float(r['mae'])) for r in aggregate]
    display += [(r['comparator'], float(r['comparator_mse']), float(r['comparator_mae'])) for r in compared if r['comparator'].startswith('DLinear')]
    for i, ax in enumerate(axs):
        ax.bar(np.arange(len(display)), [r[i+1] for r in display]); ax.set_ylabel(('MSE', 'MAE')[i])
        ax.set_xticks(np.arange(len(display)), [r[0] for r in display], rotation=25, ha='right')
    save(fig, '01_all_metrics', 'Three-seed metric means. Historical and fresh DLinear retain their previously frozen checkpoints.')
    fig, axs = two()
    for ax, metric in zip(axs, ('mse', 'mae')):
        vals = [float(r[metric+'_improvement_percent']) for r in compared]
        ax.barh([r['comparator'] for r in compared], vals, color=['#286ba6' if v >= 0 else '#b25740' for v in vals]); ax.axvline(0, color='black', lw=.7)
        ax.set_xlabel(metric.upper()+' reduction (%)')
    save(fig, '02_complete_comparisons', 'Positive values favor full readout refinement; negative values retain every unfavorable comparison.')
    fig, axs = two()
    choices = all_choices['rows']
    for ax, metric in zip(axs, ('mse', 'mae')):
        x = [r['candidate'] for r in choices]; y = [r['mean_validation'][metric]/r['reference_validation'][metric] for r in choices]
        ax.scatter(x, y, s=9, alpha=.6); ax.scatter(winner['candidate'], winner['mean_validation'][metric]/winner['reference_validation'][metric], s=65, marker='*', color='red', label='Validation winner')
        ax.axhline(1, color='black', lw=.7); ax.set_xlabel('Every frozen candidate ID'); ax.set_ylabel('Validation '+metric.upper()+' / reference'); ax.legend(fontsize=8)
    save(fig, '03_all_validation_candidates', 'All candidates, including controls and worse configurations. No test metric enters the selection score.')
    fig, axs = two()
    for ax, power, metric in zip(axs, (2, 1), ('MSE', 'MAE')):
        delta = (np.abs(errors['full'])**power-np.abs(errors['reference'])**power).mean((0, 2))
        ax.plot(np.cumsum(delta)/np.arange(1, len(delta)+1)); ax.axhline(0, color='black', lw=.7)
        ax.set_xlabel('Complete test origin offset'); ax.set_ylabel('Running excess '+metric)
    save(fig, '04_cumulative_excess_error', 'All test origins contribute. Negative values favor full over the byte-identical fixed reference.')
    fig, axs = two()
    for ax, power, metric in zip(axs, (2, 1), ('MSE', 'MAE')):
        delta = (np.abs(errors['full'])**power-np.abs(errors['reference'])**power).mean((0, 1))
        ax.bar(np.arange(8), delta); ax.axhline(0, color='black', lw=.7); ax.set_xticks(np.arange(8))
        ax.set_xlabel('All original channel indexes'); ax.set_ylabel('Full minus reference '+metric)
    save(fig, '05_all_channel_effects', 'The eight original currencies are all retained; aggregate improvement need not hold for each currency.')
    fig, axs = two()
    for ax, metric in zip(axs, ('mse', 'mae')):
        for variant in ('full', 'instant'):
            group = [r for r in per_seed if r['variant'] == variant]
            ref = next(float(r[metric]) for r in per_seed if r['variant'] == 'reference')
            ax.plot(np.arange(3), [float(r[metric])-ref for r in group], 'o-', label=variant)
        ax.axhline(0, color='black', lw=.7); ax.set_xticks(np.arange(3), ['20261130', '20261201', '20261202'])
        ax.set_ylabel(metric.upper()+' minus fixed reference'); ax.legend()
    save(fig, '06_seed_and_memory_interventions', 'Full and instant share the selected weights. Removing memory can change performance; no universal memory benefit is presumed.')
    fig, axs = two()
    for ax, metric in zip(axs, ('mse', 'mae')):
        group = [r for r in intervals if r['metric'] == metric]; positions = np.arange(len(group))
        for i, r in enumerate(group): ax.plot([r['lower'], r['upper']], [i, i], color='#286ba6'); ax.scatter(r['mean'], i, color='#286ba6')
        ax.axvline(0, color='black', lw=.7); ax.set_yticks(positions, [r['comparator']+f" / block {r['block_length']}" for r in group])
        ax.set_xlabel('Excess '+metric.upper()+'; descriptive 95% interval')
    save(fig, '07_time_block_uncertainty', 'Circular-block bootstrap sensitivity at lengths 32 and 64. These intervals do not account for research-selection bias or training uncertainty.')
    fig, axs = plt.subplots(2, 2, figsize=(11, 6)); n = len(truth)
    for ax, start in zip(axs.flat, (0, n//4, n//2, 3*n//4)):
        end = min(n, start+80); x = np.arange(start, end)
        ax.plot(x, truth[start:end, 0], label='truth'); ax.plot(x, predictions['reference'][0, start:end, 0], label='reference', alpha=.8)
        ax.plot(x, predictions['full'][0, start:end, 0], label='full', alpha=.8)
        ax.set_xlabel('Test origin offset'); ax.set_ylabel('Channel 0, standardized'); ax.legend(fontsize=7)
    save(fig, '08_fixed_location_forecasts', 'First predeclared seed and channel zero at four fixed quarter-start locations; these traces are not selected for visual superiority.')
    if phase == 12 and winner['config']['kind'] == 'robust_refit':
        fig, axs = two()
        for seed in (20261130, 20261201, 20261202):
            row = read(root/f'study/seed_{seed}_summary.json')['rows'][winner['candidate']]
            t = row['surrogate_certificate']['trajectory']
            axs[0].plot([r['iteration'] for r in t], [r['objective'] for r in t], label=str(seed))
            axs[1].semilogy([r['iteration'] for r in t], [max(r['objective_gap_upper_bound'], 1e-30) for r in t], label=str(seed))
        for ax in axs: ax.set_xlabel('IRLS iteration'); ax.legend(fontsize=8)
        axs[0].set_ylabel('Convex surrogate objective'); axs[1].set_ylabel('Certified surrogate gap upper bound')
        save(fig, '09_surrogate_convergence', 'Strong-convexity certificate applies to the linear surrogate, not the deployed nonlinear model or generalization.')
    save_json(assets/'manifest.json', dict(families=len(files)//2, files=files, producer_sha256=sha256(__file__)))
    ref = next(r for r in compared if r['comparator'] == 'Fixed-reference')
    success = ref['both_lower'] == 'True'
    lines = [f'# Exchange Rate readout study: phase {phase}', '',
        'The validation-selected full model '+('has lower test mean MSE and MAE than the fixed reference.' if success else 'does not beat the fixed reference on both test mean metrics.'), '',
        '| Variant | MSE mean | MSE sample SD | MAE mean | MAE sample SD |', '|---|---:|---:|---:|---:|']
    for r in aggregate: lines.append(f"| {r['variant']} | {float(r['mse']):.12f} | {float(r['mse_sd']):.9g} | {float(r['mae']):.12f} | {float(r['mae_sd']):.9g} |")
    lines += ['', '| Comparator | MSE reduction | MAE reduction | Both lower? |', '|---|---:|---:|---|']
    for r in compared: lines.append(f"| {r['comparator']} | {float(r['mse_improvement_percent']):+.6f}% | {float(r['mae_improvement_percent']):+.6f}% | {r['both_lower']} |")
    lines += ['', f"Selected candidate: {winner['candidate']}; settings: `{winner['config']}`.", '',
        'The mean is the arithmetic mean of three independently trained parent encoders, each with its own refitted head; it is not a prediction ensemble. All references, preprocessing, clipping, memory update rules and encoder parameters are unchanged. Fixed-reference test predictions are byte-identical as arrays to phase ten. All 1,514 test origins and eight channels are scored.', '',
        'These are supervised training/validation refinements on a previously observed historical test, with a fixed single-vector t+4 forecasting task. Neither a small mean improvement nor the descriptive conditional bootstrap establishes statistical significance, general SOTA, zero-shot transfer, or the original adaptive-controller theorem.', '',
        f"Verification covers {audit['seed_candidate_artifacts']} seed/candidate validation artifacts and nine saved-checkpoint test evaluations. Every intervention is retained, including instant-memory. Raw selected weights are preserved; sealed checkpoints move stale optimizer metadata into explicitly labeled parent provenance without altering any parameter.", '',
        'Reproduce with [the readout commands](EXCHANGE_READOUT_REPRODUCTION.md). Full numeric tables and all choices are in '+f'[the report directory](../reports/exchange_readout_phase{phase}).', '']
    for item in files:
        if item['file'].endswith('.png'): lines += [f"![{item['caption']}](assets/phase{phase}/{item['file']})", '', item['caption'], '']
    target = project/f'docs/EXCHANGE_READOUT_PHASE{phase}_RESULTS.md'; target.write_text('\n'.join(lines).rstrip()+'\n', encoding='utf-8')
    save_json(report/'publication.json', dict(passed=True, figure_families=len(files)//2, report_sha256=sha256(target), producer_sha256=sha256(__file__)))
    print(dict(phase=phase, both_metrics_lower_than_reference=success, figure_families=len(files)//2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); p.add_argument('--phase', required=True, type=int)
    a = p.parse_args(); publish(a.project, a.phase)
