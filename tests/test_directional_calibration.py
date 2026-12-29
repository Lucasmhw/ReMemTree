"""Deployment arithmetic, fixed-budget guards and immutable calibration artifacts."""
import copy
import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from rememtree import calibration as cal
from rememtree.data import load_dataset
from rememtree.evaluate import _readout_accounting, evaluate
from rememtree.model import ModelConfig, ReMemTree
from rememtree.tree import make_tree
from rememtree.utils import sha256


def paired(mode="directional", dtype=torch.float64):
    cfg = ModelConfig(p=5, lookback=2, feature_dim=3, state_dim=4, basis="complete", readout_mode=mode)
    torch.manual_seed(77)
    original = ReMemTree(cfg).to(dtype=dtype)
    gained = ReMemTree(ModelConfig(**{**cfg.to_dict(), "readout_gain_mode": "directional"})).to(dtype=dtype)
    gained.load_state_dict({**original.state_dict(), "readout_gain": torch.ones(original.tree.N, dtype=dtype)})
    return original, gained


def test_legacy_default_rng_and_state_dict_are_unchanged():
    torch.manual_seed(48)
    a = ReMemTree(ModelConfig(p=4))
    state = torch.get_rng_state()
    torch.manual_seed(48)
    b = ReMemTree(ModelConfig(p=4, readout_gain_mode="none"))
    assert torch.equal(state, torch.get_rng_state())
    assert "readout_gain" not in a.state_dict()
    assert set(a.state_dict()) == set(b.state_dict())
    for key in a.state_dict():
        assert torch.equal(a.state_dict()[key], b.state_dict()[key])
    torch.manual_seed(48)
    c = ReMemTree(ModelConfig(p=4, readout_gain_mode="directional"))
    assert torch.equal(state, torch.get_rng_state())
    for key in a.state_dict():
        assert torch.equal(a.state_dict()[key], c.state_dict()[key])
    assert "readout_gain" not in dict(c.named_parameters())


@pytest.mark.parametrize("mode", ["shared", "directional"])
def test_post_tanh_gain_torch_frozen_subsets_and_bounds(mode):
    a, b = paired(mode)
    x = torch.randn(2, 7, a.cfg.input_dim, dtype=torch.float64)
    torch.testing.assert_close(a(x), b(x), rtol=0, atol=0)
    ids = [0, 2, 4]
    feature = torch.randn(a.cfg.feature_dim, dtype=torch.float64)
    state = torch.randn(len(ids), a.cfg.state_dim, dtype=torch.float64)
    gain = np.array([.1, 0., .6, .8, 1.])
    b.set_readout_gain(gain)
    expected = a.readout(state, feature, ids) * torch.tensor(gain[ids])
    torch.testing.assert_close(b.readout(state, feature, ids), expected, rtol=0, atol=0)
    frozen = b.export_numpy()
    np.testing.assert_allclose(frozen.readout(state.numpy(), feature.numpy(), ids), expected.detach().numpy(), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(frozen.readout_lipschitz_by_node, a.export_numpy().readout_lipschitz_by_node * gain, rtol=0, atol=0)
    assert frozen.readout_lipschitz == max(frozen.readout_lipschitz_by_node)
    assert frozen.readout_lipschitz <= a.export_numpy().readout_lipschitz + 1e-15
    perturbed = state.numpy() + .0001
    error = abs(frozen.readout(perturbed, feature.numpy(), ids) - frozen.readout(state.numpy(), feature.numpy(), ids))
    bound = frozen.readout_lipschitz_by_node[ids] * np.linalg.norm(perturbed - state.numpy(), axis=-1)
    assert np.all(error <= bound + 1e-14)
    b.set_readout_gain(np.zeros(b.tree.N))
    torch.testing.assert_close(b(x), b.base(x), rtol=0, atol=0)


@pytest.mark.parametrize("bad", [[1., 1.], [0., 0., 0., 0., float("nan")], [0., 0., 0., 0., 1.1], [-.1, 0., 0., 0., 0.]])
def test_invalid_gains_rejected(bad):
    a, b = paired()
    with pytest.raises(ValueError):
        b.set_readout_gain(bad)
    with pytest.raises(ValueError):
        a.set_readout_gain(np.ones(a.tree.N))


def test_gain_costs_include_parameters_arithmetic_gathers_and_initialization():
    a, b = paired()
    ca, cb = a.export_numpy().cost_model(), b.export_numpy().cost_model()
    assert cb["shared_weight_bytes"] - ca["shared_weight_bytes"] == 8 * a.tree.N
    assert cb["readout_parameter_bytes"] - ca["readout_parameter_bytes"] == 8 * a.tree.N
    assert cb["readout_units"] - ca["readout_units"] == 1
    assert cb["gain_initialization_units"] == 12 * a.tree.N + 4
    assert "gain_initialization_units" not in ca
    assert _readout_accounting(b.cfg)["billed_readout_gather_units"] - _readout_accounting(a.cfg)["billed_readout_gather_units"] == 1


def solved(x, success=True):
    return SimpleNamespace(x=x, success=success, status=0 if success else 9, message="fixture",
                           nit=1, nfev=1, njev=1)


def test_solver_fits_known_convex_problem_and_records_fixed_budget():
    tree = make_tree(3, "complete")
    rng = np.random.default_rng(2)
    base = rng.normal(size=(13, 3)) * .1
    coeff = rng.normal(size=(13, 3))
    target_g = np.array([.25, .5, .75])
    truth = cal._prediction(tree, base, coeff, target_g)
    gain, record = cal._fit_gains(tree, base, coeff, truth, torch.float32)
    assert record["calibration_cost"]["solver_calls"] == 2
    assert len(record["solver_candidates"]) == 2
    assert len(record["global_candidates"]) == 5
    assert cal._metrics(cal._prediction(tree, base, coeff, gain), truth)["mse"] < 1e-9
    assert np.array_equal(gain, gain.astype(np.float32).astype(np.float64))


def test_failed_solver_points_are_never_accepted(monkeypatch):
    calls = []
    def failure(fun, start, **kwargs):
        calls.append(kwargs)
        return solved(np.r_[np.zeros(2), 0.], False)
    monkeypatch.setattr(cal, "minimize", failure)
    tree = make_tree(2, "complete")
    gain, record = cal._fit_gains(tree, np.zeros((4, 2)), np.ones((4, 2)), np.zeros((4, 2)), torch.float32)
    np.testing.assert_array_equal(gain, np.ones(2))
    assert len(calls) == 2 and all(c["options"] == cal.SOLVER_OPTIONS for c in calls)
    assert record["guard"]["used_full_fallback"]
    assert not any(c["eligible"] for c in record["solver_candidates"])


def test_quantization_guard_never_relaxes_metric_tolerance(monkeypatch):
    tree = make_tree(2, "contrast")
    base, coeff = np.zeros((7, 2)), np.ones((7, 1))
    truth = cal._prediction(tree, base, coeff, np.array([.85]))
    # Just above the other equal-loss root .7 in float64, but float32 rounds
    # below .7: this tiny degradation MUST fail, not be hidden by a tolerance.
    monkeypatch.setattr(cal, "minimize", lambda *a, **k: solved(np.array([.700000001, 1.])))
    gain, record = cal._fit_gains(tree, base, coeff, truth, torch.float32)
    np.testing.assert_array_equal(gain, [1.])
    assert all(not c["both_metrics_exact_nonworse"] for c in record["solver_candidates"])


def parent_fixture(tmp_path, seed=7, name="parent", base_bias=0.):
    csv = tmp_path / "fixture.csv"
    if not csv.exists():
        values = np.random.default_rng(43).normal(size=(180, 3))
        frame = pd.DataFrame(values, columns=["a", "b", "c"])
        frame.insert(0, "date", np.arange(len(frame)))
        frame.to_csv(csv, index=False)
    cfg = {"dataset": "fixture", "data_root": str(tmp_path), "lookback": 2,
           "horizon": 1, "feature_dim": 2, "state_dim": 3, "seed": seed,
           "base_mode": "persistence_prior", "reference_prior_strength": .5,
           "basis": "complete", "readout_mode": "directional"}
    _, _, manifest = load_dataset("fixture", tmp_path, 2, 1)
    torch.manual_seed(seed)
    model = ReMemTree(ModelConfig(p=3, lookback=2, feature_dim=2, state_dim=3,
        basis="complete", readout_mode="directional", base_mode="persistence_prior"))
    with torch.no_grad():
        model.base_weight[:, -1].fill_(base_bias)
    payload = {"format_version": 1, "model_config": model.cfg.to_dict(),
               "state_dict": model.state_dict(), "training_config": cfg, "data_manifest": manifest,
               "reference_prior_strength": .5, "best_step": 1, "val_mse": 1.}
    path = tmp_path / name / "checkpoint.pt"
    path.parent.mkdir()
    torch.save(payload, path)
    return path


def test_artifact_reload_identity_transfer_and_readonly_verify(tmp_path, monkeypatch):
    parent = parent_fixture(tmp_path)
    original = parent.read_bytes()
    output = tmp_path / "child1"
    checkpoint = cal.calibrate_checkpoint(parent, output)
    record = cal.verify_calibration_artifact(output)
    assert checkpoint == output / "checkpoint.pt"
    assert parent.read_bytes() == original
    parent_data, child_data = cal._load_payload(parent), cal._load_payload(checkpoint)
    assert child_data["training_config"] == parent_data["training_config"]
    for name, tensor in parent_data["state_dict"].items():
        assert torch.equal(tensor, child_data["state_dict"][name])
    assert child_data["deployment_calibration"]["optimizer_training_performed"] is False
    assert record["fitted"] is True and record["gain_source"] is None
    assert record["validation_mse"] <= record["full_validation_mse"]
    assert record["validation_mae"] <= record["full_validation_mae"]
    with pytest.raises(FileExistsError):
        cal.calibrate_checkpoint(parent, output)
    with pytest.raises(ValueError, match="uncalibrated"):
        cal.calibrate_checkpoint(checkpoint, tmp_path / "illegal_parent")

    def forbidden(*a, **k):
        raise AssertionError("No inference or fitting in verification")
    monkeypatch.setattr(cal, "minimize", forbidden)
    second = parent_fixture(tmp_path, seed=8, name="parent2", base_bias=1.)
    # A different seed's parent can have genuinely useful memory. Construct
    # a constant mean-direction correction that cancels its biased base.
    # Transferring the first seed's small gains must NOT choose a new fallback.
    second_payload = cal._load_payload(second)
    for field in ("bar_v", "a_f", "a_xi", "beta_h"):
        second_payload["state_dict"][field].zero_()
    second_payload["state_dict"]["beta_h"][0] = math.atanh(-.5)
    torch.save(second_payload, second)
    cal.calibrate_checkpoint(second, tmp_path / "child2", fixed_gains=record["gains"], gain_source=output / "calibration.json")
    transferred = cal.verify_calibration_artifact(tmp_path / "child2")
    assert transferred["gains"] == record["gains"]
    assert transferred["fitted"] is False and transferred["calibration_cost"]["solver_calls"] == 0
    assert transferred["validation_mse"] > transferred["full_validation_mse"]
    assert transferred["validation_mae"] > transferred["full_validation_mae"]
    assert transferred["gain_source"]["sha256"] == sha256(output / "calibration.json")
    with pytest.raises(ValueError, match="verified source vector"):
        cal.calibrate_checkpoint(second, tmp_path / "invalid_gains", fixed_gains=np.zeros(3), gain_source=output / "calibration.json")
    monkeypatch.setattr(cal, "dense_predict", forbidden)
    monkeypatch.setattr(cal, "_load_model", forbidden)
    assert cal.verify_calibration_artifact(output) == record
    assert cal.verify_calibration_artifact(tmp_path / "child2") == transferred


def test_artifact_tamper_source_data_and_training_arm_rejected(tmp_path):
    parent = parent_fixture(tmp_path)
    out = tmp_path / "child"
    cal.calibrate_checkpoint(parent, out)
    record = cal.verify_calibration_artifact(out)
    payload = cal._load_payload(parent)
    payload["training_config"]["reference_prior_strength"] = 1.
    other = tmp_path / "other.pt"
    torch.save(payload, other)
    with pytest.raises(ValueError, match="different training/data arms"):
        cal.calibrate_checkpoint(other, tmp_path / "other_child", fixed_gains=record["gains"], gain_source=out / "calibration.json")
    with pytest.raises(ValueError, match="requires a verified"):
        cal.calibrate_checkpoint(parent, tmp_path / "missing_source", fixed_gains=record["gains"])
    with pytest.raises(ValueError, match="hash mismatch"):
        cal.calibrate_checkpoint(parent, tmp_path / "wrong_hash", fixed_gains=record["gains"],
                                 gain_source={"path": str(out / "calibration.json"), "sha256": "0" * 64})
    array_path = out / "validation_predictions.npz"
    saved = array_path.read_bytes()
    array_path.write_bytes(saved + b"tamper")
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        cal.verify_calibration_artifact(out)
    array_path.write_bytes(saved)
    frame = pd.read_csv(tmp_path / "fixture.csv")
    frame.loc[130, "a"] += 1
    frame.to_csv(tmp_path / "fixture.csv", index=False)
    with pytest.raises(ValueError, match="data provenance mismatch"):
        cal.verify_calibration_artifact(out)


def test_gain_evaluation_uses_identical_predictions_and_bills_more(tmp_path, monkeypatch):
    parent = parent_fixture(tmp_path)
    monkeypatch.setattr(cal, "minimize", lambda fun, start, **kw: solved(start, False))
    child = cal.calibrate_checkpoint(parent, tmp_path / "child")
    ordinary = evaluate(parent, tmp_path / "ordinary", variant="full_retain", split_name="val")
    gained = evaluate(child, tmp_path / "gained", variant="full_retain", split_name="val")
    assert ordinary["mse"] == gained["mse"] and ordinary["mae"] == gained["mae"]
    assert gained["shared_initialization_operation_units"] > ordinary["shared_initialization_operation_units"]
    assert gained["total_operation_units"] > ordinary["total_operation_units"]
    assert gained["config"]["readout_gain_mode"] == "directional"
    assert gained["config"]["deployment_calibration"]["optimizer_training_performed"] is False
