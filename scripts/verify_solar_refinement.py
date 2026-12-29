"""Recompute all Solar refinement evidence and reload every selected test variant."""
import argparse
import copy
from pathlib import Path
import numpy as np
from rememtree.context import scores
from rememtree.solar_refinement import load, forecast, nonnegative
from rememtree.utils import sha256, save_json, environment, seed_everything
from audit_exchange_readout import local_path
from audit_solar_refinement import audit
from evaluate_solar_refinement import frame_for, compare, VARIANTS
from evaluate_exchange_pooling import rows
from run_solar_study import read, SEEDS, MODELS


def verify(project, data_root, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    if output.exists(): raise FileExistsError(output)
    seed_everything(17, True, 1)
    root = project/'results/phase14'; evaluation = root/'evaluation'
    result, selected = audit(project, root/'study', data_root)
    test = read(evaluation/'plan.json')
    if not test['selected_before_test'] or test['training_plan_sha256'] != sha256(root/'study/plan.json'):
        raise ValueError('Selection was not frozen before tests')
    for name, expected in test['files_sha256'].items():
        if sha256(local_path(project, name)) != expected: raise ValueError('Frozen input changed: '+name)
    if len(test['entries']) != 12 or {(e['variant'], e['seed']) for e in test['entries']} != {(v,s) for v in VARIANTS for s in SEEDS}:
        raise ValueError('New test coverage differs')
    if len(test['derived']) != 36 or {(e['model'],e['variant'],e['seed']) for e in test['derived']} != {(m,v,s) for m in ('Spectrum-parent',*MODELS) for v in ('raw','nonnegative') for s in SEEDS}:
        raise ValueError('Comparator coverage differs')
    calculated = []; maximum = 0.; vectors = 0; prefix_checked = False
    for entry in test['entries']:
        chosen = next(r for r in selected if r['seed'] == entry['seed'])
        checkpoint = root/'study/training'/chosen['key']/'checkpoint.pt'
        if checkpoint != local_path(project,entry['checkpoint']) or sha256(checkpoint) != entry['checkpoint_sha256'] or entry['config'] != chosen['config']:
            raise ValueError('Test checkpoint was not selected on validation')
        model, payload = load(checkpoint, double=True); frame, scaler, segment = frame_for(payload,data_root)
        variant = 'full' if entry['variant'] == 'unprojected_full' else entry['variant']
        projected = False if entry['variant'] == 'unprojected_full' else None
        predicted = forecast(model,payload,frame,scaler,variant,projected)
        directory = evaluation/entry['output_key']; record = read(directory/'metrics.json')
        if record['entry'] != entry or record['reload_max_abs_difference'] != 0. or record['predictions_sha256'] != sha256(directory/'predictions.npz'):
            raise ValueError('Prediction identity/reload differs')
        with np.load(directory/'predictions.npz') as a:
            if a['prediction'].shape != (10508,137): raise ValueError('Test vector coverage differs')
            np.testing.assert_allclose(a['truth'],frame.truth,rtol=1e-12,atol=1e-14)
            for name,wanted in [('label_mask',frame.label_mask),('origin_dates',segment.dates[:-4].astype(str)),('target_dates',segment.dates[4:].astype(str))]:
                np.testing.assert_array_equal(a[name],wanted)
            metric = scores(a['prediction'],a['truth'])
            if metric != record['metrics']: raise ValueError('Metric arithmetic differs')
            np.testing.assert_allclose(predicted,a['prediction'],rtol=1e-6,atol=1e-7)
            maximum = max(maximum,float(np.max(np.abs(predicted-a['prediction']))))
            if payload['training_config']['nonnegative_output'] and entry['variant'] != 'unprojected_full' and np.any(a['prediction'] < -scaler.mean/scaler.std-1e-12):
                raise ValueError('Output has negative physical power')
            calculated.append(dict(model=entry['model'],variant=entry['variant'],seed=entry['seed'],**metric)); vectors += len(predicted)
        if entry['variant'] == 'full' and not prefix_checked:
            changed = copy.deepcopy(frame); changed.truth[:] = 1e8; changed.target[:] = -1e8
            np.testing.assert_array_equal(forecast(model,payload,changed,scaler),predicted)
            cut = len(predicted)//2; changed.x[cut:] += 100.
            np.testing.assert_array_equal(forecast(model,payload,changed,scaler)[:cut],predicted[:cut])
            prefix_checked = True
    derived_records = []
    prior = read(project/'results/phase9/evaluation/plan.json')
    for entry in test['derived']:
        original_model = 'Spectrum' if entry['model'] == 'Spectrum-parent' else entry['model']
        origin = next(r for r in prior['entries'] if r['model'] == original_model and r['seed'] == entry['seed'] and (original_model != 'Spectrum' or r['variant'] == 'full'))
        if origin['checkpoint'] != entry['checkpoint'] or origin['checkpoint_sha256'] != entry['checkpoint_sha256']:
            raise ValueError('Comparator checkpoint provenance differs')
        source = local_path(project,entry['source'])
        if source != project/'results/phase9/evaluation'/origin['output_key']/'predictions.npz' or sha256(source) != entry['source_sha256']:
            raise ValueError('Comparator source differs')
        with np.load(source) as a:
            own = entry['model'] == 'Spectrum-parent'
            predicted, truth = (a['prediction'],a['truth']) if own else (a['y_pred'],a['y_true'])
            np.testing.assert_allclose(truth,frame.truth,rtol=1e-12,atol=1e-14)
            np.testing.assert_array_equal(a['target_dates' if own else 'target_date'],segment.dates[4:].astype(str))
            if predicted.shape != (10508,137): raise ValueError('Comparator test is incomplete')
            if entry['variant'] == 'nonnegative': predicted = nonnegative(predicted,scaler.mean,scaler.std)
            metric = scores(predicted,truth)
        calculated.append(dict(model=entry['model'],variant=entry['variant'],seed=entry['seed'],**metric))
        derived_records.append(dict(entry=entry,metrics=metric))
    if read(evaluation/'derived_comparators.json')['rows'] != derived_records: raise ValueError('Derived arithmetic differs')
    if rows(evaluation/'per_seed.csv') != [{k:str(v) for k,v in r.items()} for r in calculated]: raise ValueError('Seed table differs')
    aggregate = rows(evaluation/'aggregate.csv')
    if len(aggregate) != 16: raise ValueError('Aggregate coverage differs')
    for row in aggregate:
        group = [r for r in calculated if (r['model'],r['variant']) == (row['model'],row['variant'])]
        if len(group) != 3: raise ValueError('Three-seed aggregation required')
        for k in ('mse','mae'):
            if float(row[k]) != float(np.mean([r[k] for r in group])) or float(row[k+'_sd']) != float(np.std([r[k] for r in group],ddof=1)):
                raise ValueError('Aggregate arithmetic differs')
    compared = compare(aggregate)
    if rows(evaluation/'comparisons.csv') != [{k:str(v) for k,v in r.items()} for r in compared]: raise ValueError('Comparisons differ')
    if read(evaluation/'complete.json') != dict(passed=True,new_checkpoint_evaluations=12,derived_comparator_records=36,plan_sha256=sha256(evaluation/'plan.json'),aggregate_sha256=sha256(evaluation/'aggregate.csv'),comparisons=compared):
        raise ValueError('Completion identity differs')
    result.update(new_checkpoint_evaluations=12,derived_comparator_records=36,forecast_vectors=vectors,channels=137,
        fresh_prediction_max_abs_difference=maximum,real_test_prefix_invariance_passed=prefix_checked,
        evaluation_plan_sha256=sha256(evaluation/'plan.json'),verifier_sha256=sha256(__file__),environment=environment())
    save_json(output,result); print(result)


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--project',default='.'); p.add_argument('--data-root',required=True); p.add_argument('--output',required=True)
    a=p.parse_args(); verify(a.project,a.data_root,a.output)
