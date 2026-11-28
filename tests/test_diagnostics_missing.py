"""Filled input history is allowed, but filled targets cannot support loss evidence."""
import numpy as np
import pytest
import torch

from rememtree.data import Segment
from rememtree.diagnostics import generate_theory_checks
from rememtree.model import ModelConfig, ReMemTree


def fixture(tmp_path):
    torch.manual_seed(23)
    cfg = ModelConfig(p=3, lookback=2, feature_dim=2, state_dim=3)
    model = ReMemTree(cfg)
    checkpoint = tmp_path/'fixture.pt'
    torch.save({'model_config': cfg.to_dict(), 'state_dict': model.state_dict(),
                'training_config': {'W': 2}, 'data_manifest': {}}, checkpoint)
    values = np.random.default_rng(7).uniform(-.3, .3, size=(12, 3))
    return checkpoint, Segment('test_fixture', values, values.copy(), np.arange(12), 0, 2, 3)


def test_missing_supervised_target_rejects_diagnostics_even_when_filled_value_is_finite(tmp_path):
    checkpoint, segment = fixture(tmp_path)
    segment.observed_mask[3, 1] = False
    with pytest.raises(ValueError, match='missing held-out labels'):
        generate_theory_checks(checkpoint, segment, tmp_path/'rejected', sample_origins=2)
    assert not (tmp_path/'rejected'/'theory_checks.csv').exists()


def test_missing_input_only_history_does_not_change_valid_state_and_loss_diagnostics(tmp_path):
    checkpoint, segment = fixture(tmp_path)
    reference = generate_theory_checks(checkpoint, segment, tmp_path/'complete', sample_origins=2)
    segment.observed_mask[:segment.horizon] = False
    allowed = generate_theory_checks(checkpoint, segment, tmp_path/'input_only', sample_origins=2)
    for category in ['state', 'coefficient', 'loss', 'contraction', 'basis']:
        assert allowed[category] == reference[category]
