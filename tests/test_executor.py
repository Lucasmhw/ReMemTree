"""Actual deletion/replay, certificate, and accounting protocol checks."""
import numpy as np
import pytest
import torch

from rememtree.executor import FrozenExecutor
from rememtree.model import ModelConfig, ReMemTree
from rememtree.tree import replay_lengths


def frozen_core():
    torch.manual_seed(2026)
    model = ReMemTree(ModelConfig(p=4, lookback=2, feature_dim=3, state_dim=5)).double()
    return model.export_numpy()


def test_mode_grid_and_config_rejection():
    assert replay_lengths(6) == (1, 2, 4, 6)
    core = frozen_core()
    executor = FrozenExecutor(core, W=8, budget=2)
    with pytest.raises(ValueError, match="ancestor"):
        executor.prepare_block({1: ("R", 1)}, 1)
    with pytest.raises(ValueError, match="grid"):
        executor.prepare_block({0: ("P", 3)}, 1)
    with pytest.raises(ValueError, match="budget"):
        executor.prepare_block({i: ("R", 1) for i in range(3)}, 1)
    with pytest.raises(ValueError, match="consecutive"):
        executor.step(2, np.zeros(3))


def test_resident_full_prefix_equals_dense_forever_even_after_buffer_eviction():
    core = frozen_core()
    executor = FrozenExecutor(core, W=4)
    config = {i: ("R", 1) for i in range(core.tree.N)}
    rng = np.random.default_rng(2)
    full = np.zeros((core.tree.N, core.cfg.state_dim))
    for t in range(1, 22):
        feature = rng.uniform(-1, 1, core.cfg.feature_dim)
        full = core.update(full, feature)
        result = executor.step(t, feature, config)
        expected = core.tree.reconstruct(core.readout(full, feature))
        np.testing.assert_allclose(result.repair, expected, atol=1e-14)
        assert result.totals["update_calls"] == core.tree.N
        assert all(item["exact_prefix"] for item in result.node_stats.values())
    assert executor.total_update_calls == 21 * core.tree.N
    assert executor.statesbytes == core.tree.N * core.cfg.state_dim * 8


def test_actual_delete_then_recover_only_latest_suffix_and_never_double_current():
    core = frozen_core()
    executor = FrozenExecutor(core, W=8)
    rng = np.random.default_rng(3)
    features = rng.uniform(-1, 1, (12, core.cfg.feature_dim))
    for t in range(1, 5):
        executor.step(t, features[t-1], {0: ("R", 1), 1: ("R", 1)})
    deleted = executor.prepare_block({0: ("R", 1)}, 5)
    assert deleted == [1]
    assert 1 not in executor.states
    for t in range(5, 10):
        result = executor.step(t, features[t-1])
        assert 1 not in result.coefficients
        assert 1 not in executor.states
    executor.prepare_block({0: ("R", 1), 1: ("R", 4)}, 10)
    result = executor.step(10, features[9])
    expected = np.zeros((1, core.cfg.state_dim))
    for feature in features[6:10]:
        expected = core.update(expected, feature, [1])
    np.testing.assert_allclose(executor.states[1].value, expected[0], atol=0)
    assert result.node_stats[1]["update_calls"] == 4
    assert result.node_stats[1]["age"] == 4
    assert not result.node_stats[1]["exact_prefix"]
    result = executor.step(11, features[10])
    assert result.node_stats[1]["carry"]
    assert result.node_stats[1]["update_calls"] == 1


def test_temporary_replay_never_borrows_resident_state():
    core = frozen_core()
    executor = FrozenExecutor(core, W=8)
    rng = np.random.default_rng(4)
    features = rng.uniform(-1, 1, (10, core.cfg.feature_dim))
    for t in range(1, 6):
        executor.step(t, features[t-1], {0: ("R", 1)})
    executor.prepare_block({0: ("P", 2)}, 6)
    assert executor.states == {}
    for t in range(6, 11):
        result = executor.step(t, features[t-1])
        expected = np.zeros((1, core.cfg.state_dim))
        for feature in features[t-2:t]:
            expected = core.update(expected, feature, [0])
        readout = float(core.readout(expected, features[t-1], [0])[0])
        assert result.coefficients[0] == pytest.approx(readout, abs=1e-14)
        assert result.node_stats[0]["update_calls"] == 2
        assert result.node_stats[0]["rebuild"]
        assert result.totals["resident_words"] == 0
        assert executor.states == {}


def test_replay_real_arithmetic_certificate_and_age_upgrade():
    core = frozen_core()
    executor = FrozenExecutor(core, W=16)
    rng = np.random.default_rng(5)
    full = np.zeros((core.tree.N, core.cfg.state_dim))
    features = rng.uniform(-1, 1, (25, core.cfg.feature_dim))
    for t, feature in enumerate(features, 1):
        full = core.update(full, feature)
        if t < 17:
            config = {}
        elif t < 20:
            config = {0: ("R", 2)}
        else:
            config = {0: ("R", 8)}
        result = executor.step(t, feature, config)
        if config:
            difference = np.linalg.norm(executor.states[0].value-full[0])
            assert difference <= result.node_stats[0]["state_error_bound_real_arithmetic"] + 1e-12
        if t == 20:
            # old age is four; one new input cannot satisfy requested age eight.
            assert result.node_stats[0]["rebuild"]
            assert result.node_stats[0]["update_calls"] == 8


def test_off_nodes_have_no_hidden_updates_and_buffer_still_advances():
    core = frozen_core()
    executor = FrozenExecutor(core, W=4)
    for t in range(1, 8):
        result = executor.step(t, np.array([0.1, 0.2, 0.3]))
        assert result.totals["update_calls"] == 0
        assert result.totals["readout_calls"] == 0
        assert executor.states == {}
        np.testing.assert_array_equal(result.repair, np.zeros(4))
    assert set(executor.buffer_times) == {4, 5, 6, 7}


@pytest.mark.parametrize("mode,expected", [("R", 23), ("P", 128)])
def test_whole_block_update_counts_after_recovery(mode, expected):
    core = frozen_core()
    executor = FrozenExecutor(core, W=32)
    for t in range(1, 33):
        executor.step(t, np.zeros(3))
    executor.prepare_block({0: (mode, 8)}, 33)
    count = 0
    for t in range(33, 49):
        result = executor.step(t, np.zeros(3))
        count += result.totals["update_calls"]
    assert count == expected
    assert executor.total_readout_calls == 16
