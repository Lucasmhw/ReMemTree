"""Matched contrast-basis ablation of validation-selected FullBasis settings.

Only the first preregistered seed of each dataset/horizon is used. The selected
FullBasis training configuration is copied exactly except basis and the
administrative suite_role. No source test metric is read or used for selection.
This is a structural ablation, not separately optimized contrast-model tuning.
"""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
import sys

from rememtree.evaluate import evaluate
from rememtree.train import checkpoint_load, train
from rememtree.utils import save_json, sha256

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_suite import completed_job, read_json, validate_registry, validate_training
from verify_artifacts import verify_evaluation


VARIANTS = ('full_retain', 'adaptive')


def _save_immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f'Existing ablation evidence changed; use a new output root: {path}')
    else:
        save_json(path, value)


def _save_immutable_csv(path, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    content = stream.getvalue().encode('utf-8')
    path = Path(path)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f'Existing ablation summary disagrees with verified artifacts: {path}')
    else:
        path.write_bytes(content)


def build_design(suite):
    """Validate complete source training and materialize the immutable pairing."""
    suite = Path(suite).resolve()
    spec = read_json(suite/'suite_config.json')
    registry_file = suite/'checkpoint_registry.json'
    registry = read_json(registry_file)
    marker = read_json(suite/'training_complete.json')
    if (marker.get('status') != 'complete'
            or marker.get('selected_checkpoints') != len(registry)
            or marker.get('registry_sha256') != sha256(registry_file)):
        raise ValueError('FullBasis source training is incomplete or registry hash changed')
    validate_registry(spec, registry, suite)
    first_seed = spec['seeds'][0]
    selected = [row for row in registry if row['model'] == 'ReMemTree' and row['seed'] == first_seed]
    expected = {(dataset, horizon) for dataset in spec['datasets'] for horizon in spec['horizons']}
    if {(row['dataset'], row['horizon']) for row in selected} != expected:
        raise ValueError('Source has no unique first-seed ReMemTree checkpoint for every task')
    tasks = []
    for entry in sorted(selected, key=lambda row: (row['dataset'], row['horizon'])):
        checkpoint = Path(entry['checkpoint']).resolve()
        evidence = validate_training(checkpoint.parent, model='ReMemTree')
        source_config = evidence['config']
        source_model, _ = checkpoint_load(checkpoint)
        if source_config.get('basis') != 'complete' or source_model.cfg.basis != 'complete':
            raise ValueError('Matched-basis source must be an explicitly trained complete-basis checkpoint')
        if source_config.get('selection_metric') != 'standardized_unclipped_mse':
            raise ValueError('Matched-basis source must use standardized_unclipped_mse validation selection')
        p = source_model.cfg.p
        del source_model
        source_csv = Path(source_config.get('data_root', 'data'))/f"{entry['dataset']}.csv"
        if not source_csv.is_file() or sha256(source_csv) != evidence['data_manifest']['sha256']:
            raise ValueError('Source training CSV is unavailable or its bytes changed')
        selection = suite/'training'/f"{entry['dataset']}_D{entry['horizon']}"/'ReMemTree'/'selection.json'
        choice = read_json(selection)
        if Path(choice['winner']['checkpoint']).resolve() != checkpoint:
            raise ValueError('First-seed source is not the validation-selected FullBasis checkpoint')
        matched_config = dict(source_config)
        matched_config.update(basis='contrast', suite_role='ablation')
        tasks.append({
            'dataset': entry['dataset'], 'horizon': entry['horizon'], 'seed': first_seed,
            'source_checkpoint': str(checkpoint), 'source_checkpoint_sha256': entry['checkpoint_sha256'],
            'source_selection': str(selection), 'source_selection_sha256': sha256(selection),
            'source_training_summary_sha256': sha256(checkpoint.parent/'training_summary.json'),
            'source_config_sha256': sha256(checkpoint.parent/'config.json'),
            'source_training_config': source_config, 'matched_training_config': matched_config,
            'data_manifest': evidence['data_manifest'],
            'source_predictor_name': 'ReMemTree-FullBasis',
            'source_node_count': p, 'matched_node_count': p-1,
            'source_amplitude': source_config.get('r_c',6.0)/(p**.5),
            'matched_amplitude': source_config.get('r_c',6.0)/((p-1)**.5),
            'source_method_prefix': spec.get('method_prefix',''),
        })
    root = Path(__file__).resolve().parents[1]
    source_files = ('scripts/run_matched_basis.py','src/rememtree/train.py','src/rememtree/model.py',
                    'src/rememtree/tree.py','src/rememtree/executor.py','src/rememtree/controller.py',
                    'src/rememtree/evaluate.py')
    return {
        'format_version': 1, 'source_suite': str(suite),
        'source_suite_config_sha256': sha256(suite/'suite_config.json'),
        'source_registry_sha256': sha256(registry_file),
        'source_training_complete_sha256': sha256(suite/'training_complete.json'),
        'code_sha256': {name: sha256(root/name) for name in source_files},
        'source_controller_overrides': spec.get('controller', {}),
        'tasks': tasks, 'variants': list(VARIANTS), 'suite_role': 'ablation',
        'model_label_prefix': 'ContrastMatched/',
        'source_test_metrics_read': False, 'contrast_independently_hyperparameter_tuned': False,
        'selection_rule': 'Use FullBasis first-seed selected hyperparameters; select contrast checkpoint only on the same unclipped validation metric.',
        'training_changes': {'basis': 'complete -> contrast', 'suite_role': 'administrative label -> ablation'},
        'structural_consequences': ['N changes from p to p-1', 'B=R_c/sqrt(N) changes',
            'mean root removed; depths, normalized position codes and effective capacity change',
            'separate training means separate weights; this is not a same-checkpoint execution ablation'],
    }


def _validate_matched_training(folder, task, allow_running=False):
    evidence = validate_training(folder, task['matched_training_config'], 'ReMemTree', allow_running)
    if evidence['data_manifest'] != task['data_manifest']:
        raise ValueError('Matched training did not use the exact source data/preprocessing protocol')
    model, _ = checkpoint_load(Path(folder)/'checkpoint.pt')
    if model.cfg.basis != 'contrast' or model.tree.N != task['matched_node_count']:
        raise ValueError('Matched checkpoint is not the required contrast-basis model')
    del model
    if evidence['checkpoint_sha256'] == task['source_checkpoint_sha256']:
        raise ValueError('Matched ablation must be independently trained, not the source checkpoint')
    return evidence


def run(suite, output):
    suite, output = Path(suite).resolve(), Path(output).resolve()
    if output == suite or output.is_relative_to(suite) or suite.is_relative_to(output):
        raise ValueError('Matched-basis output must be separate from, and not contain, the source suite')
    design = build_design(suite)
    design_path = output/'matched_basis_design.json'
    if output.exists() and any(output.iterdir()) and not design_path.exists():
        raise ValueError('Nonempty output has no matched-basis design; use a new output directory')
    _save_immutable_json(design_path, design)
    design_hash = sha256(design_path)
    completed_path = output/'matched_basis_complete.json'
    if completed_path.exists():
        previous = read_json(completed_path)
        if previous.get('status') != 'complete' or previous.get('design_sha256') != design_hash:
            raise ValueError('Ablation completion marker conflicts with its design')
    training_records, evaluations, rows = [], [], []
    for task in design['tasks']:
        group = output/f"{task['dataset']}_D{task['horizon']}_s{task['seed']}"
        folder = group/'training'
        _save_immutable_json(group/'source_pair.json', {
            'design_sha256': design_hash, 'source_checkpoint': task['source_checkpoint'],
            'source_checkpoint_sha256': task['source_checkpoint_sha256'],
            'source_selection': task['source_selection'],
            'source_selection_sha256': task['source_selection_sha256'],
            'training_changes': design['training_changes'],
        })
        if completed_path.exists() and not (folder/'training_summary.json').exists():
            raise ValueError('Previously completed matched training is missing; do not silently retrain')
        completed_job(folder,'training_summary.json',lambda:train(task['matched_training_config'],folder),
                      validator=lambda:_validate_matched_training(folder,task,allow_running=True))
        training = _validate_matched_training(folder,task)
        checkpoint = folder/'checkpoint.pt'
        training_records.append({'path':str(folder),'checkpoint_sha256':training['checkpoint_sha256'],
            'source_checkpoint_sha256':task['source_checkpoint_sha256'],
            'source_selection_sha256':task['source_selection_sha256'],
            'summary_sha256':sha256(folder/'training_summary.json')})
        for variant in VARIANTS:
            evaluation_dir = group/'evaluations'/variant
            if completed_path.exists() and not (evaluation_dir/'metrics.json').exists():
                raise ValueError('Previously completed matched evaluation is missing; do not silently rerun')
            runtime = {**design['source_controller_overrides'],
                       'suite_role':'ablation','model_label':f'ContrastMatched/{variant}',
                       'matched_basis_design_sha256':design_hash,
                       'source_fullbasis_checkpoint_sha256':task['source_checkpoint_sha256'],
                       'source_fullbasis_selection_sha256':task['source_selection_sha256']}
            expected = {key:task[key] for key in ('dataset','horizon','seed')}
            expected.update(model=runtime['model_label'],execution_variant=variant,basis='contrast',
                split='test',suite_role='ablation',checkpoint_sha256=training['checkpoint_sha256'],config=runtime)
            provenance = {'matched_basis_design_sha256':design_hash,
                'source_fullbasis_checkpoint':task['source_checkpoint'],
                'source_fullbasis_checkpoint_sha256':task['source_checkpoint_sha256'],
                'source_fullbasis_selection':task['source_selection'],
                'source_fullbasis_selection_sha256':task['source_selection_sha256'],
                'ablation_type':'matched_basis_structure',
                'same_checkpoint_execution_ablation':False}
            expected.update(provenance)
            def evaluate_matched():
                metric = evaluate(checkpoint,evaluation_dir,variant,'test',runtime)
                metric.update(provenance)
                save_json(evaluation_dir/'metrics.json',metric)
            validator = lambda:verify_evaluation(evaluation_dir,expected,checkpoint,allow_running=True)
            completed_job(evaluation_dir,'metrics.json',
                          evaluate_matched,validator=validator)
            audit = verify_evaluation(evaluation_dir,expected,checkpoint)
            evaluations.append(audit)
            metric = read_json(evaluation_dir/'metrics.json')
            row = {key:metric[key] for key in ('dataset','horizon','seed','model','suite_role','basis',
                'execution_variant','mse','mae','raw_mse','model_mse','resource_cost','total_objective','n_origins')}
            cfg = task['matched_training_config']
            row.update(selection_metric=training['summary']['selection_metric'],
                best_step=training['summary']['best_step'],
                best_val_selection_mse=training['summary']['best_val_selection_mse'],
                train_steps=training['summary']['total_steps'],zero_readout_init=cfg.get('zero_readout_init',False),
                lookback=cfg.get('lookback',32),clip=cfg.get('clip',3.0),
                feature_dim=cfg.get('feature_dim',8),state_dim=cfg.get('state_dim',32),
                r_b=cfg.get('r_b',3.0),r_c=cfg.get('r_c',6.0),ridge=cfg.get('ridge',.001),lr=cfg.get('lr',.001),
                node_count=metric['basis_node_count'],amplitude=metric['amplitude'],
                source_node_count=task['source_node_count'],source_amplitude=task['source_amplitude'],
                requested_K=cfg.get('K'),effective_K=metric['config']['K'],
                source_model_label=task['source_method_prefix']+variant,
                artifact_path=str(evaluation_dir),checkpoint_sha256=training['checkpoint_sha256'],
                source_checkpoint=task['source_checkpoint'],source_checkpoint_sha256=task['source_checkpoint_sha256'],
                source_selection_sha256=task['source_selection_sha256'],design_sha256=design_hash)
            rows.append(row)
    summary_path = output/'matched_basis_summary.csv'
    _save_immutable_csv(summary_path,rows)
    report = {'status':'complete','suite_role':'ablation','design_sha256':design_hash,
        'training_count':len(training_records),'evaluation_count':len(evaluations),
        'heldout_predictions_checked':sum(item['predictions_checked'] for item in evaluations),
        'summary_csv':str(summary_path),'summary_sha256':sha256(summary_path),
        'training':training_records,'evaluations':evaluations,
        'source_test_metrics_read':False,'contrast_independently_hyperparameter_tuned':False,
        'comparison_scope':'Different independently trained checkpoints with matched selected settings. N, amplitude and position codes change by basis definition; do not treat as same-checkpoint F43 execution ablation.'}
    _save_immutable_json(completed_path,report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',default='results/full_basis')
    parser.add_argument('--output',default='results/matched_basis')
    args = parser.parse_args()
    run(args.suite,args.output)
