"""Publish verified phase-five tables/figures without editing source evidence."""
import argparse,json,shutil
from pathlib import Path
from rememtree.utils import save_json,sha256

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def cell(value):return f'{value:.6f}'
def percent(value):return f'{value:+.2f}%'
LABEL={'illness':'ILI','weather_clean':'Weather-clean','etth1':'ETTh1','exchange_rate':'Exchange Rate'}

def publish(project,phase_root,figures,verification):
    project,phase_root,figures=map(Path,[project,phase_root,figures]);evaluation=phase_root/'evaluation';study=phase_root/'study'
    receipt=read(verification)
    if not receipt['passed'] or receipt['evaluation_plan_sha256']!=sha256(evaluation/'plan.json'):
        raise ValueError('Require successful independent verification of this evaluation')
    table=read(evaluation/'aggregate.json');history=read(evaluation/'historical_comparison.json')
    compared=read(evaluation/'comparisons.json');plan=read(study/'plan.json');complete=read(evaluation/'complete.json')
    if complete['completed']!=96:raise ValueError('Incomplete study')
    copies=[];destination=project/'reports/context_results';assets=project/'docs/assets/phase5'
    if destination.exists() and any(destination.iterdir()):raise FileExistsError('Published report directory already exists')
    def copy(source,target):
        source,target=Path(source),Path(target);target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and sha256(target)!=sha256(source):raise FileExistsError('Different published file exists: '+str(target))
        shutil.copyfile(source,target);copies.append({'source':str(source.resolve()),'destination':str(target.relative_to(project)),
            'sha256':sha256(target),'bytes':target.stat().st_size})
    for name in ['aggregate','comparisons','per_seed','boundary_diagnostics','historical_comparison']:
        for extension in ['csv','json']:copy(evaluation/f'{name}.{extension}',destination/f'{name}.{extension}')
    for source,target in [(study/'plan.json',destination/'training_plan.json'),(evaluation/'plan.json',destination/'evaluation_plan.json'),
                          (evaluation/'complete.json',destination/'evaluation_complete.json'),(verification,destination/'independent_verification.json')]:copy(source,target)
    for selection in sorted((study/'selection').glob('*.json')):copy(selection,destination/'selections'/selection.name)
    for name in ['plan.json','checks.csv','complete.json']:copy(phase_root/'recovery'/name,destination/'recovery'/name)
    figure_manifest=read(figures/'manifest.json')
    if len(figure_manifest['figures'])!=26:raise ValueError('Expected thirteen PNG/PDF figure pairs')
    for item in figure_manifest['figures']:
        source=figures/item['path']
        if sha256(source)!=item['sha256']:raise ValueError('Figure changed')
        copy(source,assets/item['path'])
    copy(figures/'manifest.json',assets/'manifest.json')
    lookup={(r['dataset'],r['model']):r for r in table}
    lines=['# Phase-five context forecasting results','',
        'The completed study contains **40 own-model trainings, 120 official-baseline trainings, 252 reference diagnostics, and 96 test model evaluations**. Each optimizer training runs all 600 steps. Four persistence scores are also retained. Every test model is loaded twice from disk to verify identical same-host predictions.','',
        'This is continued development on previously observed historical tests, not independent confirmation or a SOTA claim. The direct label is the multivariate vector at t+4, using chronological 70/10/20 splits. Main MSE and MAE use unclipped, train-standardized truth and every eligible test origin/channel. Means and sample SDs use all three predeclared seeds; predictions are not ensembled.','',
        'See the [reproduction guide](CONTEXT_REPRODUCTION.md), [frozen protocol](CONTEXT_PROTOCOL.md), [model definition and theorem limits](CONTEXT_MODEL.md), and [complete per-seed table](../reports/context_results/per_seed.csv). ECB FX8 and ETTh2 were not retrained in this targeted round; their previous results remain in the [phase-four report](CALIBRATION_RESULTS.md).','',
        '## Main results against newly trained, input-matched baselines','',
        '| Dataset | Our MSE (mean ± SD) | Best baseline MSE | MSE reduction | Our MAE (mean ± SD) | Best baseline MAE | MAE reduction |',
        '|---|---:|---|---:|---:|---|---:|']
    both=0
    for ds in plan['datasets']:
        ours=lookup[ds,'full'];others=[lookup[ds,m] for m in plan['models']]
        bm=min(others,key=lambda r:r['mse']);ba=min(others,key=lambda r:r['mae'])
        im=100*(1-ours['mse']/bm['mse']);ia=100*(1-ours['mae']/ba['mae']);both+=int(im>0 and ia>0)
        lines.append(f"| {LABEL[ds]} | {cell(ours['mse'])} ± {ours['mse_std']:.3g} | {bm['model']}: {cell(bm['mse'])} | {percent(im)} | {cell(ours['mae'])} ± {ours['mae_std']:.3g} | {ba['model']}: {cell(ba['mae'])} | {percent(ia)} |")
    lines += ['',f'Both mean metrics are lower than every newly trained baseline on **{both}/4** tasks. Best-baseline columns are metricwise descriptive minima and need not represent the same model. A positive reduction favors our method; negative reductions are retained. Three seeds do not establish statistical significance.','',
        '![All model means and SDs](assets/phase5/01_metric_comparison.png)','',
        '## PatchTST and TimeMixer, including stronger historical results','',
        'For each metric, the next table compares against the smaller error from that baseline\'s phase-four and phase-five means. This prevents a weaker retrained baseline from being counted as a new advance. The envelope can combine different versions across metrics; it is a conservative descriptive comparison, not one deployable model or a selection rule. Clipping and training budgets differ between phases.','',
        '| Dataset | Comparator | MSE reduction vs stronger old/new mean | MAE reduction vs stronger old/new mean |','|---|---|---:|---:|']
    for ds in plan['datasets']:
        for method in ['PatchTST','TimeMixer']:
            r=next(r for r in history if r['dataset']==ds and r['phase4_method']==method)
            lines.append(f"| {LABEL[ds]} | {method} | {percent(r['mse_improvement_vs_stronger_baseline_percent'])} | {percent(r['mae_improvement_vs_stronger_baseline_percent'])} |")
    lines += ['', 'All five current comparisons are in [comparisons.csv](../reports/context_results/comparisons.csv); exact cross-phase values are in [historical_comparison.csv](../reports/context_results/historical_comparison.csv).','',
        '## Change from the previous own model','', '| Dataset | Previous MSE | Current MSE | MSE reduction | Previous MAE | Current MAE | MAE reduction |','|---|---:|---:|---:|---:|---:|---:|']
    for ds in plan['datasets']:
        r=next(r for r in history if r['dataset']==ds and r['phase4_method']=='Primary')
        lines.append(f"| {LABEL[ds]} | {cell(r['phase4_mse'])} | {cell(r['phase5_mse'])} | {percent(r['mse_improvement_vs_phase4_percent'])} | {cell(r['phase4_mae'])} | {cell(r['phase5_mae'])} | {percent(r['mae_improvement_vs_phase4_percent'])} |")
    lines += ['', 'This comparison measures the complete new training/model recipe. It does not isolate the causal effect of any single architectural change.','',
        '## Validation-selected configurations','', '| Dataset | History | Context | Reference | Ridge | Feature width | Loss | Selected steps by seed |','|---|---:|---|---|---:|---:|---|---|']
    for ds in plan['datasets']:
        selection=read(study/'selection'/f'own_{ds}.json');cfg=selection['config'];ref=cfg['reference']
        steps=', '.join(str(r['summary']['best_step']) for r in selection['selected'])
        lines.append(f"| {LABEL[ds]} | {cfg['lookback']} | {cfg['context']['mode']} | {ref['coupling']} / {ref['loss']} | {ref['ridge']:g} | {cfg['feature_dim']} | {cfg['training_loss']} | {steps} |")
    lines += ['', 'The model is selected once per task using first-seed validation, then repeated with seeds 20261201 and 20261202. Checkpoints within each seed also use validation. Identity context means local normalization was not used for that task. References are fitted on training only. The 81 missing Weather training values remain excluded as labels.','',
        '## What the ablations show','', '| Dataset | Full vs reference: MSE reduction | Full vs reference: MAE reduction | Full vs reset-state: MSE reduction | Full vs reset-state: MAE reduction |','|---|---:|---:|---:|---:|']
    for ds in plan['datasets']:
        ours=lookup[ds,'full'];values=[100*(1-ours[m]/lookup[ds,ablation][m]) for ablation in ['reference','stateless'] for m in ['mse','mae']]
        lines.append('| '+LABEL[ds]+' | '+' | '.join(percent(v) for v in values)+' |')
    lines += ['', 'The reference-only ablation removes the entire learned correction, including its direct feature readout. Resetting the state at each origin tests recurrent-state use with the same learned weights; it still sees the complete input window. It is not a separately retrained memoryless model, and these ablations do not by themselves prove that recurrence is universally beneficial.','',
        '![Same-checkpoint ablations](assets/phase5/09_memory_ablation.png)','',
        'The [boundary diagnostic](../reports/context_results/boundary_diagnostics.csv) separates padded initial windows from later origins without changing primary scores or selecting a favorable subset.','',
        '## Reproduction and limits','',
        '- The official baseline source remains pinned to `4e938a1767106324dd753b2a44832bf870a0252e`. All five receive the same selected history, input cap, data split and target definition. Their four-rate search and our reference/neural search have different budgets, disclosed in the protocol.',
        '- This round uses full memory retention. It is not an adaptive-controller cost experiment. Channelwise restoration changes directional loss geometry, so the old additive controller theorem is not inherited unchanged. The contracting state bound remains valid for equal transformed features.',
        '- Local normalization is established prior work; see [RevIN](https://openreview.net/pdf?id=cGDAkQo1C0p). It is not presented as our new core contribution.',
        '- Training runs concurrently on the server; their wall times are not isolated hardware efficiency measurements. [Windows/server validation](../reports/phase5_portability.json) and [test reload checks](../reports/phase5_test_portability.json) separately verify portability.',
        '- The [independent verification receipt](../reports/context_results/independent_verification.json) checks original CSV labels/dates, training-only scalers, all checkpoint hashes/logs and all 96 prediction records. Raw checkpoints, prediction arrays and logs are retained in the experiment artifacts.',
        '', 'The [540 validation replay checks](../reports/context_results/recovery/complete.json) also test the restored-coordinate prediction-difference bound using the actual selected weights. They confirm finite numerical examples, not a new controller theorem or an accuracy advantage over baselines.',
        '', '## Thirteen figure families','']
    for item in figure_manifest['figures']:
        if item['path'].endswith('.png'):
            stem=Path(item['path']).stem
            lines.append(f"- {item['caption']}: [PNG](assets/phase5/{stem}.png) / [PDF](assets/phase5/{stem}.pdf)")
    report=project/'docs/CONTEXT_RESULTS.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save_json(destination/'publication_copies.json',{'copies':copies,'report_sha256':sha256(report),
        'generator_sha256':sha256(__file__),'evaluation_plan_sha256':sha256(evaluation/'plan.json')})
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--project',required=True);parser.add_argument('--phase-root',required=True)
    parser.add_argument('--figures',required=True);parser.add_argument('--verification',required=True);a=parser.parse_args()
    print(publish(a.project,a.phase_root,a.figures,a.verification))
