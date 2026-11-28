"""Generate the Refined confirmation configuration from verified validation evidence.

No training or test evaluation is performed. Existing configurations are reused
only when their complete parsed content agrees; different files are preserved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import select_representation as selection
from rememtree.utils import sha256


CRITERION = 'Prespecified equal mean of five validation MSE ratios; no test selection'


def run(studies='results/representation_study', output='configs/confirmation_refined.yaml'):
    project = selection.study.assert_next_import()
    studies, output = Path(studies).resolve(), Path(output).resolve()
    # This invokes report-only revalidation of all twenty candidate artifacts,
    # original source identities, and the immutable global selection itself.
    selected = selection.run(studies)
    if selected['winner']['candidate_index'] == 0 or selected['duplicate_of_legacy_shared_control']:
        raise ValueError('Legacy/shared won: reuse the control; do not create a duplicate Refined configuration')
    if (selected.get('status') != 'complete' or selected.get('training_jobs_verified') != 20
            or selected.get('test_predictions_performed') is not False):
        raise ValueError('Complete validation-only evidence for all twenty candidates is required')
    template_path = project/'configs/confirmation_rememtree_template.yaml'
    template = yaml.safe_load(template_path.read_text(encoding='utf-8'))
    if template.get('template_only') is not True or template.get('method_prefix') != 'Refined/':
        raise ValueError('Expected the explicit frozen Refined template')
    template.pop('template_only')
    template['name'] = 'etth2_confirmation_refined_v1'
    for key in ('encoder_init', 'readout_mode'):
        template['defaults'][key] = selected['winner'][key]
    global_path = studies/'global_selection.json'
    reference = (global_path.relative_to(project).as_posix() if global_path.is_relative_to(project)
                 else global_path.as_posix())
    template['mechanism_selection'] = {
        'global_selection_file': reference,
        'global_selection_sha256': sha256(global_path),
        'template_sha256': sha256(template_path),
        'criterion': CRITERION,
    }
    if output.exists():
        existing = yaml.safe_load(output.read_text(encoding='utf-8'))
        if existing != template:
            raise ValueError('Existing confirmation configuration differs; refusing to overwrite or relabel its evidence')
        status = 'reused'
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation also prevents a concurrent writer from being lost.
        with output.open('x', encoding='utf-8', newline='\n') as stream:
            yaml.safe_dump(template, stream, sort_keys=False, allow_unicode=True)
        status = 'created'
    return {'status': status, 'output': str(output), 'config_sha256': sha256(output),
            'winner': selected['winner'], 'mechanism_selection': template['mechanism_selection'],
            'training_launched': False, 'test_predictions_performed': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studies', default='results/representation_study')
    parser.add_argument('--output', default='configs/confirmation_refined.yaml')
    args = parser.parse_args()
    print(json.dumps(run(args.studies, args.output), ensure_ascii=False))
