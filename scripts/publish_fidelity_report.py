"""Publish completed CPU-search outcomes, including all regressions and costs."""
import argparse
import csv
import shutil
from pathlib import Path
import numpy as np
from rememtree.utils import save_json, sha256
from run_spectrum_study import read

DATASETS = ('illness', 'weather_clean', 'etth1', 'exchange_rate', 'ecb_fx8', 'etth2')
NAMES = ('ILI', 'Weather-clean', 'ETTh1', 'Exchange Rate', 'ECB FX8', 'ETTh2')


def run(project):
    project = Path(project)
    phase = project/'results/phase8'
    complete = read(phase/'evaluation/complete.json')
    if complete['evaluations'] != 54 or not complete['all_reload_checks_passed']:
        raise ValueError('Incomplete test evaluation')
    report = project/'reports/fidelity_results'
    assets = project/'docs/assets/phase8'
    if report.exists() or assets.exists():
        raise FileExistsError('Publication outputs already exist')
    report.mkdir(parents=True)
    assets.mkdir(parents=True)
    for name in ('aggregate.csv', 'per_seed.csv', 'comparisons.csv', 'complete.json', 'plan.json'):
        shutil.copy2(phase/'evaluation'/name, report/name)
    shutil.copy2(phase/'study/plan.json', report/'training_plan.json')
    shutil.copy2(phase/'recovery.json', report/'recovery.json')
    shutil.copy2(project/'results/cpu_execution_amendment.json', report/'cpu_execution_amendment.json')
    for path in (phase/'study/selections').glob('*.json'):
        (report/'selections').mkdir(exist_ok=True)
        shutil.copy2(path, report/'selections'/path.name)
    for path in (project/'figures/phase8').iterdir():
        if path.is_file(): shutil.copy2(path, assets/path.name)
    lookup = {(r['dataset'], r['model']): r for r in complete['aggregate']}
    comparisons = {(r['dataset'], r['comparator']): r for r in complete['comparisons']}
    lines = ['# CPU multi-fidelity forecasting results', '',
        'The staged search completed 84 training jobs across all six tasks. All seven early candidates, both medium-sample survivors and all three full-data winner seeds are retained. Only full-data winners were tested: 54 evaluations including reference and instant-memory ablations, each with two fresh checkpoint loads. The validation recovery diagnostic contains 810 numerical checks.', '',
        'These are continued-development results on previously observed test splits. They are not independent confirmation or a SOTA claim. Historical official baseline runs retain their original tuning budgets. A lower three-seed mean is not evidence of statistical significance.', '',
        'The task is the single vector at t+4, using a training-only scaler and the unchanged 70/10/20 chronological split. All test origins and channels are scored; the future truth is not clipped. Weather missing training labels are masked.', '',
        '## Every task', '',
        '| Dataset | MSE mean +/- seed SD | MAE mean +/- seed SD | Change vs previous own MSE / MAE | Both below PatchTST and TimeMixer? |',
        '|---|---:|---:|---:|---|']
    win_count = 0
    for ds, name in zip(DATASETS, NAMES):
        r = lookup[ds, 'full']
        previous = comparisons[ds, 'previous_own']
        win = all(comparisons[ds, model]['both_lower'] for model in ('PatchTST', 'TimeMixer'))
        win_count += int(win)
        lines.append(f"| {name} | {r['mse']:.9f} +/- {r['mse_sd']:.9f} | {r['mae']:.9f} +/- {r['mae_sd']:.9f} | {previous['mse_improvement_percent']:+.3f}% / {previous['mae_improvement_percent']:+.3f}% | {'Yes' if win else 'No'} |")
    lines += ['', f'The full-data winners have both mean metrics below both named historical baselines on {win_count}/6 tasks. Positive changes in the table mean lower error; negative changes are regressions. No losing task is removed.', '',
              '![Historical comparisons](assets/phase8/01_historical_comparison.png)', '', '## Validation-selected configurations', '',
              '| Dataset | Candidate | View | Width | Learning rate | Half-lives | Context / history |', '|---|---|---|---:|---:|---|---|']
    for ds, name in zip(DATASETS, NAMES):
        choice = read(phase/f'study/selections/{ds}.json')
        cfg = choice['config']
        lines.append(f"| {name} | {cfg['name']} | {cfg['view']} | {cfg['width']} | {cfg['lr']} | {cfg['half_lives']} | {cfg['context']['mode']} / {cfg['lookback']} |")
    lines += ['', 'Candidate IDs: 0 anchor; 1 width 32; 2 width 128; 3 learning rate 0.0003; 4 learning rate 0.003; 5 tree feature view; 6 additional half-life 256. The medium-stage selector is mean validation minimax score plus 0.25 times the two-draw sample SD. It is a heuristic, not a confidence bound.', '',
              '![Screening outcomes](assets/phase8/02_screening_trajectories.png)', '',
              'The same samples are used for candidate comparisons. Only supervised origins are sampled; complete causal input histories and memory states remain intact. Small samples can miss rare regimes. This study does not show that every pruned candidate would lose after full training, nor that the search found a global optimum.', '',
              '![Sample coverage](assets/phase8/03_sampled_origins.png)', '',
              '## Contributions and limitations', '',
              '| Dataset | Full MSE / MAE | Reference-only MSE / MAE | Instant-memory MSE / MAE |', '|---|---:|---:|---:|']
    for ds, name in zip(DATASETS, NAMES):
        cols = [f"{lookup[ds, model]['mse']:.6f} / {lookup[ds, model]['mae']:.6f}" for model in ('full', 'reference', 'instant')]
        lines.append('| '+name+' | '+' | '.join(cols)+' |')
    lines += ['', 'Instant memory replaces every exponential average with the current observation; the L-step input window remains. These are fixed-checkpoint interventions, not separately retrained ablations. A win over a baseline cannot automatically be attributed to memory. The model is a full-retention forecasting extension and does not inherit the old sparse-controller resource theorem.', '',
              '![Ablations](assets/phase8/06_memory_contributions.png)', '',
              '## Computation and retained operational attempts', '',
              'The CPU search uses 25,920 optimizer steps and 5,160,960 scored-origin presentations. The specified flat seven-candidate-plus-two-replicate budget would use 43,200 and 11,059,200, respectively: planned reductions of 40% and 53.33%. A matched flat-budget wall-time experiment was not run, so these percentages are not measured speedups.', '']
    stage_times = {1: 0., 2: 0., 3: 0.}
    for path in (phase/'study/status').rglob('*.json'):
        stage_times[int(path.parent.name[-1])] += read(path)['wall_seconds_including_startup']
    lines.append('Measured sums of individual job minutes (including startup and overlapping workers): '+', '.join(f'stage {s}: {v/60:.2f}' for s, v in stage_times.items())+'. They are not elapsed wall time because jobs ran concurrently.')
    amendment = read(project/'results/cpu_execution_amendment.json')
    previous = [r for r in amendment['records'] if 'completed_trainings' in r]
    lines += ['', 'GPU studies were stopped after a debug-workload timing comparison favored CPU under concurrent load. Retained completed GPU trainings: '+', '.join(f"phase {r['phase']}: {r['completed_trainings']}" for r in previous)+'. Interrupted checkpoints/logs also remain. Neither study had started test evaluation at the amendment. Their expense is additional development cost, not erased by the planned CPU-search saving.', '',
              '![Cost accounting](assets/phase8/04_screening_cost.png)', '',
              '## More diagnostics', '',
              '![Selected learning curves](assets/phase8/05_selected_learning_curves.png)', '',
              '![Per-channel errors](assets/phase8/07_channel_errors.png)', '',
              '![Replay sensitivity](assets/phase8/08_replay_sensitivity.png)', '',
              'The replay inequalities concern sensitivity to state restoration with identical inputs. They do not prove prediction superiority. The diagnostic uses float64 features; production feature caches use float32. Complete artifact verification separately checks real labels, dates, checkpoint identities and metric arithmetic.', '',
              'See [the reproduction guide](FIDELITY_REPRODUCTION.md), [the sampling protocol](FIDELITY_PROTOCOL.md), [the CPU amendment](FIDELITY_CPU_PROTOCOL.md), and [the architecture specification](SPECTRUM_PROTOCOL.md).']
    (project/'docs/FIDELITY_RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8', newline='\n')
    save_json(report/'publication.json', {'test_evaluations': 54, 'training_jobs': 84, 'baseline_pair_both_metric_wins': win_count,
                                         'scope': 'continued development; all outcomes retained', 'report_sha256': sha256(project/'docs/FIDELITY_RESULTS.md')})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--project', default='.')
    run(p.parse_args().project)
