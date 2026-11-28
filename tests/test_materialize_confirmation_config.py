"""Materialization must use actual verified evidence, never hand-entered scores."""
from pathlib import Path
import sys

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import materialize_confirmation_config as materialize
from test_representation_study import phase1
from test_select_representation import completed
from rememtree.utils import sha256


def test_verified_twenty_candidates_materialize_template_and_reuse_without_changes(completed, tmp_path):
    studies, _, calls = completed
    output = tmp_path/'generated/refined.yaml'
    result = materialize.run(studies, output)
    assert result['status'] == 'created' and len(calls) == 20
    cfg = yaml.safe_load(output.read_text(encoding='utf-8'))
    project = Path(materialize.__file__).resolve().parents[1]
    template_path = project/'configs/confirmation_rememtree_template.yaml'
    expected = yaml.safe_load(template_path.read_text(encoding='utf-8'))
    expected.pop('template_only'); expected['name'] = 'etth2_confirmation_refined_v1'
    expected['defaults'].update(encoder_init='unit_norm', readout_mode='shared')
    expected['mechanism_selection'] = {
        'global_selection_file': (studies/'global_selection.json').as_posix(),
        'global_selection_sha256': sha256(studies/'global_selection.json'),
        'template_sha256': sha256(template_path), 'criterion': materialize.CRITERION}
    assert cfg == expected
    before = output.read_bytes()
    assert materialize.run(studies, output)['status'] == 'reused'
    assert output.read_bytes() == before and len(calls) == 20
    assert not result['training_launched'] and not result['test_predictions_performed']


def test_different_existing_config_is_never_overwritten(completed, tmp_path):
    studies, _, _ = completed
    output = tmp_path/'existing.yaml'; output.write_text('name: preserve_this\n')
    before = output.read_bytes()
    with pytest.raises(ValueError, match='refusing to overwrite'):
        materialize.run(studies, output)
    assert output.read_bytes() == before


@pytest.mark.parametrize('completed', ['control'], indirect=True)
def test_legacy_winner_cannot_generate_duplicate_refinement(completed, tmp_path):
    studies, _, _ = completed
    output = tmp_path/'refined.yaml'
    with pytest.raises(ValueError, match='do not create a duplicate'):
        materialize.run(studies, output)
    assert not output.exists()


def test_missing_candidate_evidence_cannot_create_config(completed, tmp_path):
    studies, _, _ = completed
    (studies/'illness/study_complete.json').unlink()
    output = tmp_path/'refined.yaml'
    with pytest.raises(FileNotFoundError): materialize.run(studies, output)
    assert not output.exists()
