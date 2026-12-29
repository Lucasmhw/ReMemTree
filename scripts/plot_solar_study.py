"""Thirteen reproducible Solar diagnostics; every model and seed is retained."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rememtree.utils import sha256

MODELS = ('Spectrum', 'DLinear', 'PatchTST', 'iTransformer', 'TSMixer', 'TimeMixer')
SEEDS = (20261130, 20261201, 20261202)
COLORS = dict(zip(MODELS, plt.get_cmap('tab10').colors[:6]))


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def csv_rows(path):
    with Path(path).open(newline='', encoding='utf-8') as handle: return list(csv.DictReader(handle))


def run(project, output):
    project, output = Path(project), Path(output)
    if output.exists(): raise FileExistsError(output)
    output.mkdir(parents=True)
    study, evaluation = project/'results/phase9/study', project/'results/phase9/evaluation'
    plan = read(evaluation/'plan.json')
    if not read(evaluation/'complete.json')['passed']: raise ValueError('Complete tests required')
    errors, predictions, variants = {}, {}, {}
    truth = None
    for model in MODELS:
        group, pred = [], []
        for seed in SEEDS:
            key = f'own/full/{seed}' if model == 'Spectrum' else f'baselines/{model}/{seed}'
            with np.load(evaluation/key/'predictions.npz') as arrays:
                y = arrays['truth' if model == 'Spectrum' else 'y_true'].copy()
                p = arrays['prediction' if model == 'Spectrum' else 'y_pred'].copy()
                if truth is None: truth = y
                np.testing.assert_array_equal(y, truth)
                group.append(p-y); pred.append(p)
        errors[model] = np.stack(group); predictions[model] = np.stack(pred)
    for variant in ('reference', 'instant'):
        group = []
        for seed in SEEDS:
            with np.load(evaluation/f'own/{variant}/{seed}/predictions.npz') as arrays:
                np.testing.assert_array_equal(arrays['truth'], truth)
                group.append(arrays['prediction']-truth)
        variants[variant] = np.stack(group)
    with np.load(evaluation/'own/full/20261130/predictions.npz') as arrays: raw_truth = arrays['raw_truth'].copy()
    manifest = []

    def save(fig, name, caption):
        for extension in ('png', 'pdf'):
            path = output/f'{name}.{extension}'
            fig.savefig(path, dpi=170, bbox_inches='tight')
            manifest.append({'file': path.name, 'sha256': sha256(path), 'caption': caption})
        plt.close(fig)

    def measure(error, metric): return error**2 if metric == 'MSE' else np.abs(error)
    def axes(nrows=1, ncols=1, width=12, height=4): return plt.subplots(nrows, ncols, figsize=(width, height), layout='constrained')

    fig, axs = axes(1, 2)
    for ax, metric in zip(axs, ('MSE', 'MAE')):
        seed_scores = [measure(errors[m], metric).mean((1, 2)) for m in MODELS]
        ax.bar(np.arange(6), [v.mean() for v in seed_scores], yerr=[v.std(ddof=1) for v in seed_scores],
               capsize=4, color=[COLORS[m] for m in MODELS])
        ax.set_xticks(np.arange(6), MODELS, rotation=25); ax.set_ylabel(metric); ax.set_title('Three-seed mean ± sample SD')
    save(fig, '01_primary_scores', 'All six primary methods, complete test split and all channels; seed SD is not a confidence interval.')

    fig, axs = axes(2, 3, height=7)
    for ax, model in zip(axs.flat, MODELS):
        selected = read(study/'selections'/f"{'own' if model == 'Spectrum' else model}.json")['selected']
        for row in selected:
            records = csv_rows(study/'training'/row['key']/'train_log.csv')
            field = 'selection_score' if model == 'Spectrum' else 'val_selection_score'
            records = [r for r in records if r.get(field)]
            ax.plot([int(r['step']) for r in records], [float(r[field]) for r in records], label=str(row['seed']))
        ax.set_title(model); ax.set_xlabel('Optimizer step'); ax.set_ylabel('Validation minimax score'); ax.legend(fontsize=7)
    save(fig, '02_validation_learning', 'Every selected full-data seed, including late-step behavior and validation minima.')

    fig, axs = axes(1, 2)
    for ax, metric in zip(axs, ('MSE', 'MAE')):
        own = measure(errors['Spectrum'], metric).mean((0, 2))
        for model in MODELS[1:]:
            delta = own-measure(errors[model], metric).mean((0, 2))
            ax.plot(np.cumsum(delta)/np.arange(1, len(delta)+1), label=model, color=COLORS[model])
        ax.axhline(0, color='black', lw=.8); ax.set_xlabel('Test origin offset'); ax.set_ylabel('Running mean excess '+metric)
        ax.legend(fontsize=8)
    save(fig, '03_temporal_excess_error', 'Negative values favor Spectrum; all five comparators are shown over the complete test timeline.')

    fig, axs = axes(2, 1, width=14, height=7)
    for ax, metric in zip(axs, ('MSE', 'MAE')):
        own = measure(errors['Spectrum'], metric).mean((0, 1))
        relative = np.stack([100*(measure(errors[m], metric).mean((0, 1))-own)/np.maximum(measure(errors[m], metric).mean((0, 1)), 1e-15)
                             for m in MODELS[1:]])
        limit = max(1., float(np.max(np.abs(relative))))
        art = ax.imshow(relative, aspect='auto', cmap='RdBu', vmin=-limit, vmax=limit)
        ax.set_yticks(np.arange(5), MODELS[1:]); ax.set_xlabel('Original plant column index'); ax.set_title(metric+' relative reduction (%)')
        fig.colorbar(art, ax=ax, label='Positive favors Spectrum')
    save(fig, '04_all_channel_comparisons', 'All 137 channels in original order, no channel selection; each metric uses its full color range.')

    fig, axs = axes(1, 2)
    masks = [raw_truth == 0, raw_truth > 0]
    for ax, metric in zip(axs, ('MSE', 'MAE')):
        for i, model in enumerate(MODELS):
            data = measure(errors[model], metric).mean(0)
            ax.bar(np.arange(2)+(i-2.5)*.13, [data[m].mean() for m in masks], width=.13, color=COLORS[model], label=model)
        ax.set_xticks([0, 1], ['True power = 0', 'True power > 0']); ax.set_ylabel(metric); ax.legend(fontsize=7)
    save(fig, '05_power_regimes', 'Descriptive strata use actual future power for evaluation only; zero-power cells are retained in the primary metrics.')

    fig, axs = axes(1, 2)
    names = ['Full', 'Reference only', 'Instant memory']
    data = [errors['Spectrum'], variants['reference'], variants['instant']]
    for ax, metric in zip(axs, ('MSE', 'MAE')):
        values = [measure(e, metric).mean((1, 2)) for e in data]
        ax.bar(np.arange(3), [v.mean() for v in values], yerr=[v.std(ddof=1) for v in values], capsize=4)
        ax.set_xticks(np.arange(3), names, rotation=15); ax.set_ylabel(metric)
    save(fig, '06_memory_interventions', 'Fixed-checkpoint interventions; instant memory retains the 64-step input window. These are not retrained ablations.')

    fig, ax = axes(width=8, height=6)
    for model in MODELS:
        x = (errors[model]**2).mean((1, 2)); y = np.abs(errors[model]).mean((1, 2))
        ax.scatter(x, y, color=COLORS[model], alpha=.5)
        ax.scatter([x.mean()], [y.mean()], color=COLORS[model], marker='X', s=100, label=model)
    ax.set_xlabel('MSE'); ax.set_ylabel('MAE'); ax.legend(); ax.set_title('Dots: seeds; crosses: means; lower left is better')
    save(fig, '07_metric_tradeoffs', 'Joint error objectives without hiding tradeoffs; no significance interpretation of marker separation.')

    phases = (np.arange(len(truth))+42048+4) % 144
    fig, axs = axes(1, 2)
    for ax, metric in zip(axs, ('MSE', 'MAE')):
        for model in MODELS:
            data = measure(errors[model], metric).mean((0, 2))
            ax.plot([data[phases == i].mean() for i in range(144)], label=model, color=COLORS[model])
        ax.set_xlabel('Phase index within 144 consecutive samples'); ax.set_ylabel(metric); ax.legend(fontsize=7)
    save(fig, '08_cycle_phase_error', 'Relative 144-sample phase at the stated ten-minute frequency; not asserted civil time or timezone.')

    fig, axs = axes(3, 1, width=13, height=8)
    for ax, channel in zip(axs, (0, 68, 136)):
        ax.plot(truth[:720, channel], color='black', lw=1.5, label='Actual')
        for model in MODELS:
            # Average prediction shown only for readability; primary scores above are not ensemble scores.
            ax.plot(predictions[model].mean(0)[:720, channel], color=COLORS[model], alpha=.75, lw=.8, label=model)
        ax.set_title(f'Prespecified plant column {channel}'); ax.set_xlabel('First 720 test-origin offsets'); ax.set_ylabel('Standardized power')
    axs[0].legend(ncols=4, fontsize=8)
    save(fig, '09_prediction_examples', 'Fixed plant indices 0, 68, 136 and first 720 test origins; displayed seed-average predictions are not used for primary scoring.')

    selection = read(study/'selections/own.json')
    fig, axs = axes(1, 3, width=13)
    first, second, final = selection['stage1'], selection['stage2'], selection['selected']
    axs[0].scatter([r['candidate'] for r in first], [r['score'] for r in first]); axs[0].set_xlabel('Candidate ID'); axs[0].set_title('12.5% / 128 steps')
    axs[1].errorbar(np.arange(2), [np.mean([x['score'] for x in r['replicas']]) for r in second],
                    yerr=[np.std([x['score'] for x in r['replicas']], ddof=1) for r in second], fmt='o', capsize=5)
    axs[1].set_xticks([0, 1], [r['candidate'] for r in second]); axs[1].set_xlabel('Candidate ID'); axs[1].set_title('25% / 256 steps; mean ± SD')
    axs[2].scatter(np.arange(3), [r['score'] for r in final]); axs[2].set_xticks(np.arange(3), SEEDS, rotation=25); axs[2].set_title('100% / 800 steps')
    for ax in axs: ax.set_ylabel('Validation minimax score')
    save(fig, '10_screening_decisions', 'Complete early grid, both survivors and all full-data seeds; full-data performance of pruned candidates is unknown.')

    fig, ax = axes(width=9, height=5)
    quantiles = 1-np.geomspace(1e-4, .5, 200)
    for model in MODELS:
        per_cell = np.abs(errors[model]).mean(0)
        ax.plot(1-quantiles, np.quantile(per_cell, quantiles), color=COLORS[model], label=model)
    ax.set_xscale('log'); ax.set_xlabel('Upper-tail probability'); ax.set_ylabel('Quantile of seed-mean absolute error'); ax.legend()
    save(fig, '11_error_tails', 'Distribution over every test origin/channel; seed-average absolute losses, not errors of averaged predictions.')

    fig, axs = axes(1, 3, width=14)
    times, params, sizes = [], [], []
    for model in MODELS:
        prefix = 'own' if model == 'Spectrum' else f'baselines/{model}'
        durations = [read(p)['wall_seconds'] for p in (study/'status'/prefix).rglob('*.json')]
        selection = read(study/'selections'/f"{'own' if model == 'Spectrum' else model}.json")
        chosen = selection['selected']
        times.append(sum(durations)/60)
        params.append(np.mean([r['summary']['parameters'] for r in chosen]))
        sizes.append(np.mean([(study/'training'/r['key']/'checkpoint.pt').stat().st_size for r in chosen])/2**20)
    for ax, values, title in zip(axs, (times, params, sizes), ('Sum of search job minutes', 'Trainable neural parameters', 'Selected checkpoint MiB')):
        ax.bar(np.arange(6), values, color=[COLORS[m] for m in MODELS]); ax.set_xticks(np.arange(6), MODELS, rotation=30); ax.set_title(title)
    fig.suptitle('Different devices and search budgets; job times overlap and are not end-to-end speed ratios')
    save(fig, '12_execution_accounting', 'Own jobs use CPU, baselines CUDA. Checkpoint sizes include frozen reference and optimizer state; parameter counts exclude frozen buffers.')

    recovery = read(project/'results/phase9/recovery.json')
    fig, axs = axes(1, 2)
    for row in recovery['rows']:
        axs[0].scatter(row['suffix'], max(row['forecast_difference_norm'], 1e-14), color='#237697', alpha=.2)
        axs[1].scatter(max(row['forecast_bound'], 1e-14), max(row['forecast_difference_norm'], 1e-14), color='#237697', alpha=.2)
    for ax in axs: ax.set_xscale('log'); ax.set_yscale('log')
    axs[0].set_xlabel('Replayed suffix length'); axs[0].set_ylabel('Forecast difference norm')
    maximum = max(1e-14, max(r['forecast_bound'] for r in recovery['rows']))
    axs[1].plot([1e-14, maximum], [1e-14, maximum], '--', color='black'); axs[1].set_xlabel('Conservative bound'); axs[1].set_ylabel('Observed difference')
    fig.suptitle('135 float64 validation examples; numerical sensitivity checks, not an accuracy guarantee')
    save(fig, '13_replay_diagnostics', 'The deterministic memory identity and forecast perturbation bound are checked on validation inputs; zeros use a 1e-14 display floor.')

    (output/'manifest.json').write_text(json.dumps({'families': 13, 'files': manifest,
        'plotter_sha256': sha256(__file__), 'evaluation_plan_sha256': sha256(evaluation/'plan.json')}, indent=2)+'\n', encoding='utf-8')
    print({'families': 13, 'files': len(manifest)})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); p.add_argument('--output', required=True)
    a = p.parse_args(); run(a.project, a.output)
