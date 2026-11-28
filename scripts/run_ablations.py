"""Predeclared execution ablations on identical saved predictors, no retraining."""
import argparse
from pathlib import Path

from rememtree.evaluate import evaluate
from rememtree.utils import save_json, sha256
from run_suite import completed_job, read_json, validate_registry, evaluation_scope, save_scope_design
from verify_artifacts import verify_evaluation


VARIANTS = {
    'adaptive': 'Full structural controller',
    'fixed_subtree': 'Fixed BFS-prefix ancestor-closed resident subtree; same K',
    'full_retain': 'All nodes resident; no controller',
    'uniform_16': 'All nodes replay fixed suffix 16',
    'base': 'Reference only; no memory correction',
}


def run(root, output, exclude_datasets=()):
    root, output = Path(root), Path(output)
    spec = read_json(root/'suite_config.json')
    registry = validate_registry(spec, read_json(root/'checkpoint_registry.json'), root)
    original_selected = [entry for entry in registry if entry['model']=='ReMemTree' and entry['seed']==spec['seeds'][0]]
    if not original_selected:
        raise ValueError('No preregistered ReMemTree checkpoints for execution ablations')
    scope=evaluation_scope(spec,exclude_datasets,models=['ReMemTree'],seeds=[spec['seeds'][0]])
    selected=original_selected if scope is None else [entry for entry in original_selected if entry['dataset'] in scope['included_datasets']]
    design = {
        'format_version': 1, 'variants': VARIANTS, 'checkpoints': original_selected,
        'suite_config_sha256': sha256(root/'suite_config.json'),
        'registry_sha256': sha256(root/'checkpoint_registry.json'),
        'base_controller': spec.get('controller', {}),
        'selection': 'First preregistered seed for every task; never selected by test performance',
        'interpretation': 'Execution mechanisms differ while trained weights remain identical; not a retraining ablation. Fixed subtree uses the first K BFS nodes and inherits the original variable order.',
    }
    design_path = output/'ablation_design.json'
    if design_path.exists() and read_json(design_path) != design:
        raise ValueError('Ablation design/registry changed; use a new output directory')
    if not design_path.exists(): save_json(design_path, design)
    scope_fields={}
    completion_path=output/'ablation_complete.json'
    if scope is not None:
        scope_path,scope_id=save_scope_design(output,'ablation_design',scope,
            {'original_design_sha256':sha256(design_path),'included_checkpoints':selected,
             'full_validated_training_checkpoint_count':len(registry)})
        scope_fields={**scope,'scope_design_sha256':sha256(scope_path)}
        completion_path=output/f'ablation_complete_scope_{scope_id}.json'
    evaluations = []
    for entry in selected:
        checkpoint = entry['checkpoint']
        prefix = f"{entry['dataset']}_D{entry['horizon']}_s{entry['seed']}"
        for variant, label in VARIANTS.items():
            folder = output/prefix/variant
            overrides = {**spec.get('controller', {}), 'suite_role':'ablation', 'ablation':label}
            expected = {key:entry[key] for key in ('dataset','horizon','seed','checkpoint_sha256')}
            expected.update(model=variant, split='test', suite_role='ablation', config=overrides)
            validator = lambda:verify_evaluation(folder, expected, checkpoint, allow_running=True)
            completed_job(folder, 'metrics.json',
                          lambda:evaluate(checkpoint,folder,variant,'test',overrides), validator=validator)
            evaluations.append(validator())
    report = {'status':'complete' if scope is None else 'complete_requested_scope', 'design_sha256':sha256(design_path),
              'evaluation_count':len(evaluations),
              'heldout_predictions_checked':sum(row['predictions_checked'] for row in evaluations),
              'evaluations':evaluations,**scope_fields}
    save_json(completion_path, report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', default='results/main')
    parser.add_argument('--output', default='results/ablations')
    parser.add_argument('--exclude-datasets',nargs='+',default=[],help='Explicit evaluation-only dataset exclusions')
    args = parser.parse_args()
    run(args.suite, args.output,args.exclude_datasets)
