"""Predeclared execution ablations on identical saved predictors, no retraining."""
import argparse
from pathlib import Path

from rememtree.evaluate import evaluate
from rememtree.utils import save_json, sha256
from run_suite import completed_job, read_json, validate_registry
from verify_artifacts import verify_evaluation


VARIANTS = {
    'adaptive': 'Full structural controller',
    'fixed_subtree': 'Fixed BFS-prefix ancestor-closed resident subtree; same K',
    'full_retain': 'All nodes resident; no controller',
    'uniform_16': 'All nodes replay fixed suffix 16',
    'base': 'Reference only; no memory correction',
}


def run(root, output):
    root, output = Path(root), Path(output)
    spec = read_json(root/'suite_config.json')
    registry = validate_registry(spec, read_json(root/'checkpoint_registry.json'), root)
    selected = [entry for entry in registry if entry['model']=='ReMemTree' and entry['seed']==spec['seeds'][0]]
    if not selected:
        raise ValueError('No preregistered ReMemTree checkpoints for execution ablations')
    design = {
        'format_version': 1, 'variants': VARIANTS, 'checkpoints': selected,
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
    report = {'status':'complete', 'design_sha256':sha256(design_path),
              'evaluation_count':len(evaluations),
              'heldout_predictions_checked':sum(row['predictions_checked'] for row in evaluations),
              'evaluations':evaluations}
    save_json(output/'ablation_complete.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', default='results/main')
    parser.add_argument('--output', default='results/ablations')
    args = parser.parse_args()
    run(args.suite, args.output)
