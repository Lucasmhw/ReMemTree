"""Publish the complete Solar comparison and every diagnostic after verification."""
import argparse
import csv
import shutil
from pathlib import Path
from rememtree.utils import save_json, sha256
from run_solar_study import read, MODELS


def run(project):
    project = Path(project); phase = project/'results/phase9'
    audit = read(phase/'independent_verification.json')
    if not audit['passed'] or audit['training_runs'] != 46 or audit['evaluations'] != 24:
        raise ValueError('Complete independent verification required')
    report, assets = project/'reports/solar_results', project/'docs/assets/phase9'
    if report.exists() or assets.exists(): raise FileExistsError('Keep prior publication intact')
    report.mkdir(parents=True); assets.mkdir(parents=True)
    for name in ('aggregate.csv', 'per_seed.csv', 'comparisons.csv', 'complete.json', 'plan.json'):
        shutil.copy2(phase/'evaluation'/name, report/name)
    shutil.copy2(phase/'study/plan.json', report/'training_plan.json')
    for name in ('recovery.json', 'independent_verification.json'):
        shutil.copy2(phase/name, report/name)
    (report/'selections').mkdir()
    for p in (phase/'study/selections').glob('*.json'): shutil.copy2(p, report/'selections'/p.name)
    for p in (project/'figures/phase9').iterdir():
        if p.is_file(): shutil.copy2(p, assets/p.name)
    with (report/'aggregate.csv').open(newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle))
    with (report/'comparisons.csv').open(newline='', encoding='utf-8') as handle:
        comparisons = list(csv.DictReader(handle))
    lookup = {(r['model'], r['variant']): r for r in rows}
    both = [r['comparator'] for r in comparisons if r['both_lower'] == 'True']
    lines = ['# Solar Energy forecasting results', '',
        f'The completed study contains 46 training jobs and 24 saved-checkpoint test evaluations. Spectrum has lower three-seed mean MSE and MAE than {len(both)} of the five official baseline configurations in this experiment.', '',
        'The data contain 52,560 ordered observations and all 137 plants. Every zero-power cell is retained. The target is the single vector at t+4 (40 minutes on the stated ten-minute grid), with a 64-step window, the 70/10/20 chronological split, and training-only scaling. Each test contains 10,508 origins and every channel. This is not the standard long-horizon benchmark.', '',
        '## Primary outcomes', '', '| Model | MSE mean ± seed SD | MAE mean ± seed SD |', '|---|---:|---:|']
    for model in ('Spectrum', *MODELS):
        row = lookup[(model, 'full' if model == 'Spectrum' else 'primary')]
        lines.append(f"| {model} | {float(row['mse']):.9f} ± {float(row['mse_sd']):.9f} | {float(row['mae']):.9f} ± {float(row['mae_sd']):.9f} |")
    lines += ['', '| Comparator | MSE reduction | MAE reduction | Both lower? |', '|---|---:|---:|---|']
    for row in comparisons:
        lines.append(f"| {row['comparator']} | {float(row['mse_improvement_percent']):+.3f}% | {float(row['mae_improvement_percent']):+.3f}% | {row['both_lower']} |")
    lines += ['', 'Positive reductions favor Spectrum. These are means over three trained seeds, not ensemble metrics or a statistical-significance claim. No comparison is dropped from this report.', '',
        '## What the comparison controls', '',
        'Each official baseline was freshly trained from pinned source with four learning rates and two additional seeds for its validation winner. The own method used nine small-sample candidates, two medium-stage survivors on two sample draws, and three full-data winner seeds. All final trainings used 800 optimizer steps and batch 128. Every hyperparameter and checkpoint choice used validation, and the test plan was frozen after all 46 jobs completed.', '',
        'The methods share observations, nominal input-window length, target alignment and scoring. They do not share effective memory length: Spectrum retains exponential state beyond the window. Objectives, fitted reference predictors, parameter counts, devices and total search budgets also differ. Baseline MSE training uses the existing standardized/sqrt(channel-count) adapter; Spectrum uses its documented local-coordinate balanced loss. These results compare configured forecasting packages, not an isolated causal effect of one module or a general SOTA percentage.', '',
        '## Memory interventions', '', '| Variant | MSE | MAE |', '|---|---:|---:|']
    for variant in ('full', 'reference', 'instant'):
        row = lookup['Spectrum', variant]
        lines.append(f"| {variant} | {float(row['mse']):.9f} | {float(row['mae']):.9f} |")
    lines += ['', 'The interventions use the same selected checkpoints. Reference-only suppresses the learned correction; instant memory replaces the exponential states with current observations while keeping the complete input window. They are not separately retrained ablations. The model is a full-retention Spectrum extension and does not inherit a sparse-controller resource theorem.', '',
        f"The independent verifier checked {audit['forecast_vectors']:,} forecast vectors against the real CSV labels, dates and training-only scaler. Every test checkpoint was loaded twice. The recovery diagnostic passed 135 float64 examples on validation inputs; these are finite checks of a conditional mathematical bound, not theorem proofs or guarantees of forecast superiority.", '',
        '## Reproduction and complete figures', '',
        'Follow [SOLAR_REPRODUCTION.md](SOLAR_REPRODUCTION.md) and the frozen [SOLAR_PROTOCOL.md](SOLAR_PROTOCOL.md). Exact configurations, seeds, all candidates and verification evidence are in [the report directory](../reports/solar_results).', '']
    manifest = read(assets/'manifest.json')
    for item in manifest['files']:
        if item['file'].endswith('.png'):
            lines += [f"![{item['caption']}](assets/phase9/{item['file']})", '', item['caption'], '']
    target = project/'docs/SOLAR_RESULTS.md'
    if target.exists(): raise FileExistsError(target)
    target.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    save_json(report/'publication.json', {'passed': True, 'training_jobs': 46, 'evaluations': 24,
        'primary_baselines_both_lower': both, 'figure_families': 13, 'report_sha256': sha256(target), 'producer_sha256': sha256(__file__)})
    print({'published': str(target), 'both_lower': both})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); a = p.parse_args(); run(a.project)
