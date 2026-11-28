"""Diagnostic calculations tested on explicit unit-test fixture data only."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from rememtree.data import Segment
from rememtree.diagnostics import generate_theory_checks
from rememtree.model import ModelConfig, ReMemTree
from rememtree.train import checkpoint_load


def fixture_checkpoint(tmp_path):
    torch.manual_seed(10)
    cfg = ModelConfig(p=4, lookback=3, feature_dim=3, state_dim=5)
    model = ReMemTree(cfg)
    checkpoint = tmp_path / "unit_test_fixture.pt"
    torch.save({"model_config": cfg.to_dict(), "state_dict": model.state_dict(),
                "training_config": {"W": 4}, "data_manifest": {"sha256": "unit-test-fixture"}}, checkpoint)
    y = np.random.default_rng(10).uniform(-.5, .5, size=(19, 4))
    segment = Segment("unit_test_fixture", y, y.copy(), np.arange(len(y)).astype(str), 0, 3, 2)
    return checkpoint, segment


def test_diagnostics_check_all_nodes_and_grid_and_identify_offline_cost(tmp_path):
    checkpoint, segment = fixture_checkpoint(tmp_path)
    output = tmp_path / "checks"
    summary = generate_theory_checks(checkpoint, segment, output, sample_origins=4)
    table = pd.read_csv(output / "theory_checks.csv")
    assert set(table.node) == {0, 1, 2}
    assert set(table.w) == {1, 2, 4}
    assert len(table) == 4 * 3 * 3
    assert summary["cost_excluded_from_production"] is True
    assert summary["status"] == "finite_sample_numerical_checks_not_a_proof"
    for kind in ("state", "coefficient", "loss", "contraction"):
        assert summary[kind]["violations"] == 0
    assert summary["basis"]["orthogonality_max_abs_error"] < 1e-14
    assert summary["diagnostic_cost"]["counterfactual_replay_update_calls"] > 0
    assert (output / "contraction_checks.csv").exists()
    reread = json.loads((output / "diagnostics_summary.json").read_text(encoding="utf-8"))
    assert reread["checkpoint_sha256"] == summary["checkpoint_sha256"]


def test_loss_difference_is_single_component_full_vector_difference(tmp_path):
    checkpoint, segment = fixture_checkpoint(tmp_path)
    output = tmp_path / "checks"
    generate_theory_checks(checkpoint, segment, output, sample_origins=2)
    rows = pd.read_csv(output / "theory_checks.csv")
    model, _ = checkpoint_load(checkpoint)
    core = model.export_numpy()
    inputs = segment.inputs()[:segment.n_origins]
    features = core.encode(inputs)
    state = np.zeros((core.tree.N, core.cfg.state_dim))
    for feature in features:
        state = core.update(state, feature)
    coeffs = core.readout(state, features[-1])
    original = core.tree.reconstruct(coeffs)
    base = core.base(inputs[-1])
    target = segment.y[-1]
    recovered = core.update(np.zeros_like(state), features[-1])
    recovered_coeffs = core.readout(recovered, features[-1])
    last_rows = rows[(rows.origin == len(features) - 1) & (rows.w == 1)]
    for _, row in last_rows.iterrows():
        node = int(row.node)
        changed = coeffs.copy()
        changed[node] = recovered_coeffs[node]
        alternative = core.tree.reconstruct(changed)
        explicit = abs(np.sum((base + alternative - target)**2) - np.sum((base + original - target)**2))
        assert explicit == pytest.approx(row.loss_difference, abs=1e-13)


def test_diagnostics_reject_unbounded_or_misaligned_input(tmp_path):
    checkpoint, segment = fixture_checkpoint(tmp_path)
    segment.y *= 100
    with pytest.raises(ValueError, match="bounded"):
        generate_theory_checks(checkpoint, segment, tmp_path / "checks")
    with pytest.raises(ValueError, match="positive integer"):
        generate_theory_checks(checkpoint, segment, tmp_path / "checks", sample_origins=0)
