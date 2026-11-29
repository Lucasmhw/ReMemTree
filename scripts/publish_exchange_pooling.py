"""Publish complete Exchange outcomes and six diagnostic figure families."""
import argparse
from pathlib import Path
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rememtree.utils import save_json, sha256
from evaluate_exchange_pooling import rows
from run_exchange_pooling import read


def run(project):
    project = Path(project); phase = project/'results/phase10'; study = phase/'study'; evaluation = phase/'evaluation'
    audit = read(phase/'independent_verification.json')
    if not audit['passed'] or audit['training_runs'] != 23 or audit['evaluations'] != 12: raise ValueError('Complete verification required')
    report, assets = project/'reports/exchange_pooling', project/'docs/assets/phase10'
    if report.exists() or assets.exists(): raise FileExistsError('Prior publication preserved')
    report.mkdir(parents=True); assets.mkdir(parents=True)
    for name in ('aggregate.csv', 'comparisons.csv', 'per_seed.csv', 'plan.json', 'complete.json'): shutil.copy2(evaluation/name, report/name)
    shutil.copy2(study/'plan.json', report/'training_plan.json'); shutil.copy2(phase/'independent_verification.json', report/'independent_verification.json')
    shutil.copy2(phase/'probe/complete.json', report/'reference_search.json')
    shutil.copy2(phase/'reference_diagnostics.json', report/'reference_diagnostics.json')
    persistence = read(phase/'reference_diagnostics.json')['persistence_metrics']
    (report/'selections').mkdir()
    for p in (study/'selections').glob('*.json'): shutil.copy2(p, report/'selections'/p.name)
    aggregate, comparisons = rows(evaluation/'aggregate.csv'), rows(evaluation/'comparisons.csv')
    own = next(r for r in aggregate if r['variant'] == 'full'); fresh = next(r for r in aggregate if r['variant'] == 'primary')
    historical = next(r for r in comparisons if r['comparator'] == 'DLinear-historical')
    previous = next(r for r in comparisons if r['comparator'] == 'Spectrum-previous')
    manifest = []
    def save(fig, name, caption):
        for extension in ('png', 'pdf'):
            p = assets/f'{name}.{extension}'; fig.savefig(p, dpi=170, bbox_inches='tight')
            manifest.append(dict(file=p.name, sha256=sha256(p), caption=caption))
        plt.close(fig)
    def axes(nrows=1, ncols=1, width=12, height=4): return plt.subplots(nrows, ncols, figsize=(width, height), layout='constrained')
    fig, axs = axes(1, 2)
    names = ['Spectrum previous', 'Spectrum refined', 'DLinear historical', 'DLinear fresh']
    for ax, metric in zip(axs, ('mse', 'mae')):
        values = [float(previous['comparator_'+metric]), float(own[metric]), float(historical['comparator_'+metric]), float(fresh[metric])]
        ax.bar(np.arange(4), values, color=['#a4a4a4', '#237697', '#ad7777', '#d5914a'])
        ax.set_xticks(np.arange(4), names, rotation=20); ax.set_ylabel(metric.upper()); ax.set_title('Three-seed means; complete test')
    save(fig, '01_all_comparisons', 'Both the harder historical DLinear result and the fresh matched-lookback search are retained.')
    diagnostic = read(phase/'probe/complete.json'); chosen = diagnostic['selected']
    fig, axs = axes(1, 2, width=13)
    all_scores = np.array([[f['score'] for f in r['folds']] for r in diagnostic['candidates']])
    art = axs[0].imshow(all_scores, aspect='auto', cmap='viridis'); fig.colorbar(art, ax=axs[0], label='Error ratio, lower is better')
    axs[0].set_xlabel('Historical validation fold'); axs[0].set_ylabel('All 256 candidate IDs')
    for row in chosen: axs[1].plot(np.arange(4), [f['score'] for f in row['folds']], 'o-', label='Candidate '+str(row['candidate']))
    axs[1].plot(np.arange(4), [f['score'] for f in diagnostic['reference_control']], 'x--', label='Prior reference')
    axs[1].axhline(1., color='black', lw=.7); axs[1].set_xticks(np.arange(4)); axs[1].set_xlabel('Historical validation fold')
    axs[1].set_ylabel('Max of normalized MSE and MAE'); axs[1].legend(fontsize=8)
    save(fig, '02_rolling_validation', 'Every reference candidate is retained. Each fold uses its own preceding training prefix and scaler.')
    fig, axs = axes(1, 2)
    for ax, model in zip(axs, ('own', 'DLinear')):
        for selected in read(study/'selections'/f'{model}.json')['selected']:
            log = rows(study/'training'/selected['key']/'train_log.csv'); key = 'selection_score' if model == 'own' else 'val_selection_score'
            log = [r for r in log if r.get(key)]
            ax.plot([int(r['step']) for r in log], [float(r[key]) for r in log], label=str(selected['seed']))
        ax.set_title('Spectrum refined' if model == 'own' else 'DLinear fresh'); ax.set_xlabel('Optimizer step')
        ax.set_ylabel('Validation minimax score'); ax.legend(fontsize=8)
    save(fig, '03_learning_curves', 'All selected seed trajectories, including step-zero reference eligibility and later overfitting.')
    fig, axs = axes(1, 2)
    for ax, metric in zip(axs, ('mse', 'mae')):
        variants = [r for r in aggregate if r['model'] == 'Spectrum-pooled']
        ax.bar(np.arange(3), [float(r[metric]) for r in variants], yerr=[float(r[metric+'_sd']) for r in variants], capsize=4)
        ax.set_xticks(np.arange(3), [r['variant'] for r in variants]); ax.set_ylabel(metric.upper())
    save(fig, '04_memory_interventions', 'The reference-only intervention is slightly better here. The measured improvement is not evidence of a memory-specific gain.')
    errors = {}
    for model, variant in [('Spectrum-pooled', 'full'), ('DLinear-fresh', 'primary')]:
        values = []
        for seed in (20261130, 20261201, 20261202):
            with np.load(evaluation/model/variant/str(seed)/'predictions.npz') as a:
                values.append(a['prediction']-a['truth'] if model == 'Spectrum-pooled' else a['y_pred']-a['y_true'])
        errors[model] = np.stack(values)
    fig, axs = axes(1, 2)
    for ax, power, metric in zip(axs, (2, 1), ('MSE', 'MAE')):
        own_errors = (np.abs(errors['Spectrum-pooled'])**power).mean((0, 2))
        baseline_errors = (np.abs(errors['DLinear-fresh'])**power).mean((0, 2))
        ax.plot(np.cumsum(own_errors-baseline_errors)/np.arange(1, len(own_errors)+1)); ax.axhline(0, color='black', lw=.7)
        ax.set_xlabel('Complete test origin offset'); ax.set_ylabel('Running excess '+metric)
    save(fig, '05_temporal_errors', 'Negative values favor refined Spectrum relative to fresh DLinear. No test interval is omitted.')
    fig, axs = axes(1, 2)
    for ax, power, metric in zip(axs, (2, 1), ('MSE', 'MAE')):
        for i, model in enumerate(errors):
            ax.bar(np.arange(8)+(i-.5)*.35, (np.abs(errors[model])**power).mean((0, 1)), width=.35, label=model)
        ax.set_xticks(np.arange(8)); ax.set_xlabel('Original channel index'); ax.set_ylabel(metric); ax.legend(fontsize=8)
    save(fig, '06_all_channels', 'All eight exchange-rate channels in their original order, using every test origin and all three seeds.')
    save_json(assets/'manifest.json', dict(families=6, files=manifest, source_sha256=sha256(__file__)))
    lines = ['# Exchange Rate refinement results', '',
        'The pooled physical-reference Spectrum configuration has lower three-seed mean MSE and MAE than both the historical DLinear comparator and the fresh matched-lookback DLinear search in this completed study.', '',
        '| Method | MSE | MAE |', '|---|---:|---:|',
        f"| Previous Spectrum | {float(previous['comparator_mse']):.9f} | {float(previous['comparator_mae']):.9f} |",
        f"| Refined Spectrum | {float(own['mse']):.9f} | {float(own['mae']):.9f} |",
        f"| Historical DLinear | {float(historical['comparator_mse']):.9f} | {float(historical['comparator_mae']):.9f} |",
        f"| Fresh DLinear | {float(fresh['mse']):.9f} | {float(fresh['mae']):.9f} |",
        f"| Raw persistence (fixed rule) | {persistence['mse']:.9f} | {persistence['mae']:.9f} |", '',
        '| Comparator | MSE reduction | MAE reduction | Both lower? |', '|---|---:|---:|---|']
    for row in comparisons: lines.append(f"| {row['comparator']} | {float(row['mse_improvement_percent']):+.3f}% | {float(row['mae_improvement_percent']):+.3f}% | {row['both_lower']} |")
    lines += ['', 'Positive reductions favor the refined model. This is continued development on an already-observed test, not an independent confirmation or significance claim. The target is the single vector at t+4 under the existing chronological split, not the standard long-horizon benchmark.', '',
        'The change fits the reference in standardized physical error units and shrinks the lag coefficients. Rolling validation selected strong regularization. The full model retains the same Spectrum memory and correction architecture; the reference-only intervention is slightly better on this task, so the gains must not be attributed to memory. Ridge minimizes the documented unprojected linear objective; the existing radius projection is subsequently applied for prediction.', '',
        'Raw persistence repeats the last unclipped observed vector and requires no learned weights. It is retained as a separate fixed-rule diagnostic; outperforming the compared learned baselines does not imply outperforming this simple financial forecasting rule.', '',
        f"Independent verification checked 256 reference candidates, 23 training runs, all 17 refitted sampled references and 12 test evaluations ({audit['forecast_vectors']:,} forecast vectors). Every selected test checkpoint was independently loaded twice. Every candidate, unfavorable intervention and training log remains in the artifact archive.", '',
        'DLinear was retrained from pinned official source with the selected 64-step lookback, four learning rates, 800 steps and three final seeds. The historical 32-step DLinear result remains the harder comparator. Objectives, reference fitting, parameter counts and total search budgets differ; this does not isolate an architectural causal effect.', '',
        'Follow [the fixed protocol](EXCHANGE_POOLING_PROTOCOL.md) and [reproduction commands](EXCHANGE_POOLING_REPRODUCTION.md). Exact seed scores and decisions are in [the report directory](../reports/exchange_pooling).', '']
    for item in manifest:
        if item['file'].endswith('.png'): lines += [f"![{item['caption']}](assets/phase10/{item['file']})", '', item['caption'], '']
    target = project/'docs/EXCHANGE_POOLING_RESULTS.md'
    if target.exists(): raise FileExistsError(target)
    target.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    save_json(report/'publication.json', dict(passed=True, figure_families=6, report_sha256=sha256(target), producer_sha256=sha256(__file__)))
    print({'published': str(target), 'figures': 6})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); a = p.parse_args(); run(a.project)
