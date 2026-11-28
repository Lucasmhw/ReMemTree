"""Additional validation-only selection of control hyperparameters.

The fixed-controller benchmark is retained. This separately named method uses
the same trained network; E and eta are chosen using the first seed's validation
objective, then reused for every seed. No test result enters the selection rule.
"""
import argparse
from pathlib import Path

from rememtree.evaluate import evaluate
from rememtree.utils import save_json, sha256
from run_suite import completed_job, read_json, validate_registry, evaluation_scope, save_scope_design
from verify_artifacts import verify_evaluation


CANDIDATES = [{'epoch_blocks':epoch, 'eta':eta, 'epsilon':.1}
              for epoch in (8,128) for eta in (.01,.05)]


def run(suite, output, exclude_datasets=()):
    suite, output = Path(suite), Path(output)
    spec = read_json(suite/'suite_config.json')
    method_name=spec.get('method_prefix','')+'adaptive_tuned'
    registry = validate_registry(spec, read_json(suite/'checkpoint_registry.json'), suite)
    original_selected = [entry for entry in registry if entry['model']=='ReMemTree']
    if not original_selected:
        raise ValueError('No preregistered ReMemTree checkpoints for controller selection')
    scope=evaluation_scope(spec,exclude_datasets,models=['ReMemTree'])
    selected=original_selected if scope is None else [entry for entry in original_selected if entry['dataset'] in scope['included_datasets']]
    design = {
        'format_version':1, 'candidates':CANDIDATES, 'base_controller':spec.get('controller',{}),
        'checkpoints':original_selected, 'suite_config_sha256':sha256(suite/'suite_config.json'),
        'registry_sha256':sha256(suite/'checkpoint_registry.json'),
        'metric':'validation bounded sum-squared loss plus declared complete numeric-payload/work proxy cost',
        'seed_policy':'select using first preregistered seed; apply identical chosen controls to every seed',
        'original_benchmark_preserved':True, 'test_method_name':method_name,
        'additional_validation_candidates_per_task':len(CANDIDATES),
    }
    design_path = output/'controller_selection_design.json'
    if design_path.exists() and read_json(design_path) != design:
        raise ValueError('Controller-selection design changed; use a new output directory')
    if not design_path.exists(): save_json(design_path,design)
    scope_fields={}
    completion_path=output/'controller_selection_complete.json'
    if scope is not None:
        scope_path,scope_id=save_scope_design(output,'controller_selection_design',scope,
            {'original_design_sha256':sha256(design_path),'included_checkpoints':selected,
             'full_validated_training_checkpoint_count':len(registry)})
        scope_fields={**scope,'scope_design_sha256':sha256(scope_path)}
        completion_path=output/f'controller_selection_complete_scope_{scope_id}.json'
    tasks = sorted({(entry['dataset'],entry['horizon']) for entry in selected})
    validations, tests = [], []
    for dataset, horizon in tasks:
        runs = [entry for entry in selected if (entry['dataset'],entry['horizon'])==(dataset,horizon)]
        first = next(entry for entry in runs if entry['seed']==spec['seeds'][0])
        group = output/f'{dataset}_D{horizon}'
        selection = group/'validation_selection.json'
        scores = []
        for index, patch in enumerate(CANDIDATES):
            folder = group/'validation'/f'candidate{index}'
            if selection.exists() and not (folder/'metrics.json').exists():
                raise ValueError('Previously selected validation evidence is missing; do not recompute after selection')
            runtime = {**spec.get('controller',{}), **patch, 'suite_role':'tuning'}
            expected = {key:first[key] for key in ('dataset','horizon','seed','checkpoint_sha256')}
            expected.update(model='adaptive',split='val',suite_role='tuning',config=runtime)
            validator = lambda:verify_evaluation(folder,expected,first['checkpoint'],allow_running=True)
            completed_job(folder,'metrics.json',
                          lambda:evaluate(first['checkpoint'],folder,'adaptive','val',runtime),validator=validator)
            audit = validator()
            metric = read_json(folder/'metrics.json')
            scores.append({'candidate':index,'patch':patch,'val_objective':metric['total_objective'],
                           'val_mse':metric['mse'],'checkpoint_sha256':first['checkpoint_sha256'],
                           'metric_sha256':audit['metrics_sha256'],
                           'predictions_sha256':audit['predictions_sha256'],'reload_sha256':audit['reload_sha256']})
            validations.append(audit)
        choice = min(scores,key=lambda row:(row['val_objective'],row['candidate']))
        selected_evidence = {'dataset':dataset,'horizon':horizon,'selection_seed':spec['seeds'][0],
            'checkpoint_sha256':first['checkpoint_sha256'],'candidates':scores,'winner':choice,
            'design_sha256':sha256(design_path),'no_test_data_used':True,
            'selection_metric':'validation total_objective; ties use smaller candidate index'}
        if selection.exists() and read_json(selection)!=selected_evidence:
            raise ValueError('Saved controller selection differs from its validated original evidence')
        if not selection.exists(): save_json(selection,selected_evidence)
        selection_hash = sha256(selection)
        for entry in runs:
            folder = group/'test'/f"seed{entry['seed']}"
            patch = {**spec.get('controller',{}), **choice['patch'],
                     'suite_role':'benchmark','controller_validation_selected':True}
            expected = {key:entry[key] for key in ('dataset','horizon','seed','checkpoint_sha256')}
            expected.update(model=method_name,split='test',suite_role='benchmark',config=patch,
                            controller_selection_sha256=selection_hash,
                            controller_selection_path=str(selection),execution_variant='adaptive')
            def evaluate_selected():
                metric = evaluate(entry['checkpoint'],folder,'adaptive','test',patch)
                # Name the additional validation-selected method BEFORE the job
                # validator or completion marker can observe a successful run.
                metric.update(model=method_name, execution_variant='adaptive',
                              controller_selection_path=str(selection),
                              controller_selection_sha256=selection_hash)
                save_json(folder/'metrics.json',metric)
            validator = lambda:verify_evaluation(folder,expected,entry['checkpoint'],allow_running=True)
            completed_job(folder,'metrics.json',evaluate_selected,validator=validator)
            tests.append(validator())
    report = {'status':'complete' if scope is None else 'complete_requested_scope','design_sha256':sha256(design_path),
              'validation_evaluation_count':len(validations),'test_evaluation_count':len(tests),
              'heldout_predictions_checked':sum(row['predictions_checked'] for row in [*validations,*tests]),
              'validation_evaluations':validations,'test_evaluations':tests,**scope_fields}
    save_json(completion_path,report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',default='results/main')
    parser.add_argument('--output',default='results/controller_selection')
    parser.add_argument('--exclude-datasets',nargs='+',default=[],help='Explicit evaluation-only dataset exclusions')
    args = parser.parse_args()
    run(args.suite,args.output,args.exclude_datasets)
