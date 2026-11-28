"""Causal preprocessing/splits and the explicitly unprojected ridge objective."""
import json

import numpy as np
import pandas as pd
import pytest

from rememtree.data import download, load_dataset, Scaler
from rememtree.train import fit_ridge
from rememtree.utils import sha256


def write_fixture(tmp_path, values, name="fixture"):
    frame = pd.DataFrame(values, columns=[f"variable_{i}" for i in range(values.shape[1])])
    frame.insert(0, "date", pd.date_range("2020-01-01", periods=len(frame), freq="h").astype(str))
    path = tmp_path / f"{name}.csv"
    frame.to_csv(path, index=False)
    return path


def test_scaler_is_train_only_and_inputs_cannot_read_future(tmp_path):
    values = np.column_stack((np.arange(100, dtype=float), 2 * np.arange(100, dtype=float) + 3))
    write_fixture(tmp_path, values)
    segments, scaler, info = load_dataset("fixture", tmp_path, 4, 3)
    np.testing.assert_allclose(scaler.mean, values[:70].mean(0), rtol=0, atol=1e-14)
    np.testing.assert_allclose(scaler.std, values[:70].std(0), rtol=0, atol=1e-14)
    modified = values.copy()
    modified[80:] += 10000
    write_fixture(tmp_path, modified)
    again, scaler_again, _ = load_dataset("fixture", tmp_path, 4, 3)
    np.testing.assert_array_equal(scaler.mean, scaler_again.mean)
    np.testing.assert_array_equal(scaler.std, scaler_again.std)
    np.testing.assert_array_equal(segments["train"].inputs(), again["train"].inputs())
    np.testing.assert_array_equal(segments["val"].inputs(), again["val"].inputs())
    assert info["boundaries"] == [0, 70, 80, 100]


def test_each_split_resets_padding_and_labels_stay_in_split(tmp_path):
    values = np.random.default_rng(1).normal(size=(100, 3))
    write_fixture(tmp_path, values)
    segments, _, _ = load_dataset("fixture", tmp_path, lookback=5, horizon=3)
    for segment in segments.values():
        inputs = segment.inputs()
        np.testing.assert_allclose(inputs[0, :3], segment.y[0] / np.sqrt(5), rtol=0, atol=0)
        np.testing.assert_array_equal(inputs[0, 3:], np.zeros(12))
        np.testing.assert_allclose(inputs[2, :9], np.concatenate([segment.y[2], segment.y[1], segment.y[0]]) / np.sqrt(5))
        np.testing.assert_array_equal(inputs[2, 9:], np.zeros(6))
        assert segment.n_origins + segment.horizon == len(segment.y)
        assert segment.n_origins - 1 + segment.horizon == len(segment.y) - 1
        assert len(segment.y[segment.horizon:]) == segment.n_origins


def test_missing_values_forward_fill_without_future_backfill(tmp_path):
    values = np.column_stack((np.arange(70, dtype=float), 10*np.arange(70, dtype=float)))
    values[:2, 0] = np.nan
    values[20, 0] = np.nan
    values[40, 1] = np.nan
    write_fixture(tmp_path, values)
    segments, _, info = load_dataset("fixture", tmp_path, lookback=3, horizon=1)
    cleaned = np.concatenate([segments[key].raw for key in ("train", "val", "test")])
    expected = pd.DataFrame(values).ffill().dropna().to_numpy()
    np.testing.assert_array_equal(cleaned, expected)
    np.testing.assert_array_equal(cleaned[0], [2, 20])
    assert cleaned[18, 0] == 19  # Original row20 is filled from19, not from21.
    assert cleaned[38, 1] == 390
    assert info["missing_policy"].startswith("causal forward fill")


def test_data_hash_prevents_silent_cache_changes(tmp_path):
    path = write_fixture(tmp_path, np.arange(200, dtype=float).reshape(100, 2))
    expected_hash = sha256(path)
    path.with_suffix(".source.json").write_text(json.dumps({"sha256": expected_hash}), encoding="utf-8")
    assert download("fixture", tmp_path) == path
    _, _, manifest = load_dataset("fixture", tmp_path, lookback=2, horizon=1)
    assert manifest["sha256"] == expected_hash
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash changed"):
        download("fixture", tmp_path)


def test_scaler_roundtrip_and_radius():
    scaler = Scaler(np.array([1., 2., 3.]), np.array([2., 3., 4.]), clip=3.)
    raw = np.array([[1., 2., 3.], [1000., -1000., 1000.]])
    scaled = scaler.transform(raw)
    assert np.max(np.linalg.norm(scaled, axis=-1)) <= 3 + 1e-14
    restored = Scaler.from_dict(scaler.to_dict())
    np.testing.assert_array_equal(restored.transform(raw), scaled)
    np.testing.assert_array_equal(scaler.inverse(scaled)[0], raw[0])
    assert not np.array_equal(scaler.inverse(scaled)[1], raw[1])  # Clipping is not reversible.


def test_ridge_solves_unprojected_sum_loss_with_penalized_intercept():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(18, 4))
    y = 10 + rng.normal(size=(18, 3))
    regularization = .7
    weights = fit_ridge(x, y, regularization)
    design = np.column_stack((x, np.ones(len(x))))
    gradient = 2 * (design.T @ (design @ weights.T - y) + regularization * weights.T)
    np.testing.assert_allclose(gradient, 0, atol=1e-12)
    # This objective fits unprojected predictions; clipping/projecting afterward
    # is a separate deterministic model operation, not part of ridge's optimum.
    assert np.linalg.norm(design[0] @ weights.T) > 3
