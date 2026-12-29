"""Legible companion to the sealed screening plot; preserve original figure bytes."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(project, output):
    project, output = Path(project), Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    datasets = [('illness', 'ILI'), ('weather_clean', 'Weather-clean'), ('etth1', 'ETTh1'),
                ('exchange_rate', 'Exchange Rate'), ('ecb_fx8', 'ECB FX8'), ('etth2', 'ETTh2')]
    fig, axes = plt.subplots(6, 3, figsize=(15, 18), layout='constrained')
    for row, (ds, label) in enumerate(datasets):
        selection = json.loads((project/'reports/fidelity_results/selections'/f'{ds}.json').read_text())
        first, second, third = selection['stage1'], selection['stage2'], selection['selected']
        for col, records in enumerate((first, second, third)):
            ax = axes[row, col]
            if col == 0:
                xs = np.arange(len(records)); ys = [r['score'] for r in records]
                labels = [str(r['candidate']) for r in records]
                ax.scatter(xs, ys, c=xs, cmap='tab10', vmin=0, vmax=9, s=50)
            elif col == 1:
                xs = np.arange(len(records))
                groups = [[s['score'] for s in r['replicas']] for r in records]
                ys = [np.mean(g) for g in groups]
                ax.errorbar(xs, ys, yerr=[np.std(g, ddof=1) for g in groups], fmt='o', capsize=5)
                labels = [str(r['candidate']) for r in records]
                chosen = min(range(len(records)), key=lambda i: (records[i]['score'], records[i]['candidate']))
                ax.scatter([chosen], [ys[chosen]], marker='*', s=170, color='#d94b26', zorder=5)
            else:
                xs = np.arange(len(records)); ys = [r['summary']['best_val_selection_score'] for r in records]
                labels = [str(r['seed']) for r in records]
                ax.scatter(xs, ys, color='#237697', s=55)
            ax.set_xticks(xs, labels, rotation=15 if col == 2 else 0)
            ax.set_xlim(-.6, len(records)-.4)
            ax.ticklabel_format(axis='y', useOffset=False)
            ax.grid(axis='y', alpha=.2)
            ax.set_xlabel('Candidate ID' if col < 2 else 'Model seed')
            ax.set_ylabel(f'{label}\nValidation minimax score' if col == 0 else 'Validation minimax score')
            if row == 0:
                ax.set_title(('12.5% labels / 128 steps', '25% labels / 256 steps', '100% labels / 800 steps')[col])
    fig.suptitle('Separate fidelity panels: lower is better\nMiddle panels: two-draw mean ± sample SD; star marks selection by mean + 0.25 SD', fontsize=13)
    for extension in ('png', 'pdf'):
        fig.savefig(output/f'screening_detail.{extension}', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); p.add_argument('--output', required=True)
    a = p.parse_args(); plot(a.project, a.output)
