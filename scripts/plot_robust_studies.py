"""Eight figure families from the completed CPU multi-fidelity study."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from rememtree.utils import save_json, sha256

DATASETS = ('illness', 'weather_clean', 'etth1', 'exchange_rate', 'ecb_fx8', 'etth2')
NAMES = ('ILI', 'Weather', 'ETTh1', 'Exchange Rate', 'ECB FX8', 'ETTh2')
COLORS = {8: '#296c8e'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def run(project, output):
    project, output = Path(project), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError('Use a fresh figure directory')
    complete = {p: read(project/f'results/phase{p}/evaluation/complete.json') for p in (8,)}
    assert all(c['evaluations'] == 54 for c in complete.values())
    lookup = {(p, r['dataset'], r['model']): r for p, c in complete.items() for r in c['aggregate']}
    manifests = []
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 110, 'savefig.dpi': 160})

    def save(fig, name, caption):
        fig.suptitle(caption, fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, .96))
        for extension in ('png', 'pdf'):
            path = output/f'{name}.{extension}'
            fig.savefig(path, bbox_inches='tight')
            manifests.append({'file': path.name, 'sha256': sha256(path), 'caption': caption})
        plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    for ax, ds, label in zip(axes.flat, DATASETS, NAMES):
        rows = {r['comparator']: r for r in complete[8]['comparisons'] if r['dataset'] == ds}
        names = [n for n in ('previous_own', 'PatchTST', 'TimeMixer', 'DLinear') if n in rows]
        at = np.arange(len(names))
        ax.bar(at-.18, [rows[n]['mse_improvement_percent'] for n in names], .35, label='MSE')
        ax.bar(at+.18, [rows[n]['mae_improvement_percent'] for n in names], .35, label='MAE')
        ax.axhline(0, color='#444', lw=.8)
        ax.set_xticks(at, names, rotation=20, ha='right')
        ax.set_title(label)
        ax.set_ylabel('Relative reduction (%)')
        ax.legend(fontsize=8)
    save(fig, '01_historical_comparison', 'Full-data winners after screening vs historical comparators; negative means worse')

    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    for ax, ds, label in zip(axes.flat, DATASETS, NAMES):
        choice = read(project/f'results/phase8/study/selections/{ds}.json')
        for r in choice['stage1']:
            ax.scatter(1, r['score'], s=35, alpha=.8)
            ax.annotate(str(r['candidate']), (1, r['score']), xytext=(-16, 0), textcoords='offset points')
        for r in choice['stage2']:
            start = next(q['score'] for q in choice['stage1'] if q['candidate'] == r['candidate'])
            ax.plot([1, 2], [start, r['mean_score']], alpha=.6)
            ax.errorbar(2, r['mean_score'], yerr=r['sample_score_sd'], fmt='o', capsize=4)
            ax.annotate(str(r['candidate']), (2, r['mean_score']), xytext=(8, 0), textcoords='offset points')
        ax.scatter(np.full(3, 3), [r['score'] for r in choice['selected']], color=COLORS[8])
        ax.set_xticks([1, 2, 3], ['12.5% / 128', '25% / 256', '100% / 800'])
        ax.set_title(label)
        ax.set_ylabel('Validation minimax score')
    save(fig, '02_screening_trajectories', 'Candidate IDs and validation outcomes; pruned trials remain visible')

    fig, axes = plt.subplots(6, 1, figsize=(12, 10))
    for ax, ds, label in zip(axes, DATASETS, NAMES):
        choice = read(project/f'results/phase8/study/selections/{ds}.json')
        paths = [choice['stage1'][0]['key']] + [r['key'] for r in choice['stage2'][0]['replicas']]
        for level, key in enumerate(paths):
            directory = project/'results/phase8/study/training'/key
            ids = np.load(directory/'training_origin_ids.npy')
            total = read(directory/'sample_coverage.json')['origins']
            # Plot actual indices; no artificial adjacency across omitted time.
            ax.scatter(ids/total, np.full(len(ids), level), s=2, marker='|')
        ax.set_yticks([0, 1, 2], ['12.5%', '25% draw A', '25% draw B'])
        ax.set_title(label, loc='left')
        ax.set_xlim(0, 1)
    axes[-1].set_xlabel('Position within the complete training-origin timeline')
    save(fig, '03_sampled_origins', 'Temporal block samples select supervision; complete input histories remain available')

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    plan = read(project/'results/phase8/study/plan.json')
    axes[0].bar(['Flat budget', 'Staged budget'], [plan['flat_seven_candidates_plus_two_replicas_steps'], plan['total_optimizer_steps']])
    axes[0].set_ylabel('Planned optimizer steps')
    axes[1].bar(['Flat budget', 'Staged budget'], [plan['flat_origin_presentations'], plan['scored_origin_presentations']])
    axes[1].set_ylabel('Planned scored origin presentations')
    times = {1: 0., 2: 0., 3: 0.}
    for path in (project/'results/phase8/study/status').rglob('*.json'):
        stage = int(path.parent.name[-1])
        times[stage] += read(path)['wall_seconds_including_startup']
    axes[2].bar(['Small', 'Medium', 'Full'], [times[k]/60 for k in (1, 2, 3)])
    axes[2].set_ylabel('Sum of measured job minutes (overlaps included)')
    save(fig, '04_screening_cost', 'Budget savings and measured staged-job time; flat-budget runtime was not measured')

    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    for ax, ds, label in zip(axes.flat, DATASETS, NAMES):
        for phase in (8,):
            choice = read(project/f'results/phase{phase}/study/selections/{ds}.json')
            for i, row in enumerate(choice['selected']):
                with (project/f'results/phase{phase}/study/training'/row['key']/'train_log.csv').open(newline='', encoding='utf-8') as handle:
                    data = [r for r in csv.DictReader(handle) if r['selection_score']]
                ax.plot([int(r['step']) for r in data], [float(r['selection_score']) for r in data],
                        color=COLORS[phase], alpha=.6, label=f'Phase {phase}' if i == 0 else None)
        ax.set_title(label)
        ax.set_xlabel('Optimizer step')
        ax.set_ylabel('Full validation minimax')
        ax.legend()
    save(fig, '05_selected_learning_curves', 'Every selected full-data seed; lower validation score is better')

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), squeeze=False)
    for i, phase in enumerate((8,)):
        for j, metric in enumerate(('mse', 'mae')):
            ax = axes[i, j]
            for k, comparator in enumerate(('reference', 'instant')):
                vals = [100*(1-lookup[phase, ds, 'full'][metric]/lookup[phase, ds, comparator][metric]) for ds in DATASETS]
                ax.bar(np.arange(6)+(k-.5)*.35, vals, width=.35, label=comparator)
            ax.axhline(0, color='#555', lw=.8)
            ax.set_xticks(range(6), NAMES, rotation=25, ha='right')
            ax.set_title(f'Phase {phase} / {metric.upper()}')
            ax.set_ylabel('Full model reduction (%)')
            ax.legend()
    save(fig, '06_memory_contributions', 'Reference and instant-memory interventions; negative means the full model is worse')

    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    for ax, ds, label in zip(axes.flat, DATASETS, NAMES):
        for phase in (8,):
            errors = []
            for seed in (20261130, 20261201, 20261202):
                with np.load(project/f'results/phase{phase}/evaluation/{ds}/full/{seed}/predictions.npz') as a:
                    errors.append(np.abs(a['prediction']-a['truth']).mean(axis=0))
            ax.plot(np.mean(errors, axis=0), marker='o', color=COLORS[phase], label=f'Phase {phase}')
        ax.set_title(label)
        ax.set_xlabel('Original channel index')
        ax.set_ylabel('Mean absolute standardized error')
        ax.legend()
    save(fig, '07_channel_errors', 'Errors in every original channel; all channels retain their dataset order')

    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    for ax, ds, label in zip(axes.flat, DATASETS, NAMES):
        for phase in (8,):
            r = read(project/f'results/phase{phase}/recovery.json')['rows']
            for suffix in (1, 4, 16, 64, 256):
                group = [x for x in r if x['dataset'] == ds and x['suffix'] == suffix]
                ax.scatter(np.full(len(group), suffix), [max(x['forecast_difference_norm'], 1e-14) for x in group],
                           s=12, alpha=.3, color=COLORS[phase])
            upper = [max(x['forecast_bound'] for x in r if x['dataset'] == ds and x['suffix'] == suffix) for suffix in (1, 4, 16, 64, 256)]
            ax.plot([1, 4, 16, 64, 256], np.maximum(upper, 1e-14), '--', color=COLORS[phase], label=f'Phase {phase} bound max')
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_title(label)
        ax.set_xlabel('Replayed suffix length')
        ax.set_ylabel('Prediction difference norm')
        ax.legend(fontsize=7)
    save(fig, '08_replay_sensitivity', 'Validation replay differences and conservative sensitivity bounds; no accuracy guarantee')
    save_json(output/'manifest.json', {'families': 8, 'files': manifests, 'scope': 'All six tasks in the CPU multi-fidelity study; earlier GPU attempts are retained separately'})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--project', default='.')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    run(a.project, a.output)
