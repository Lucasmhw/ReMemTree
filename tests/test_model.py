"""Mathematical invariants and reload equivalence for the specified core."""
import io

import numpy as np
import pytest
import torch

from rememtree.model import ModelConfig, ReMemTree
from rememtree.tree import HaarTree


@pytest.mark.parametrize("p", [2, 3, 4, 5, 7, 8, 13, 16])
def test_tree_is_zero_mean_orthonormal_and_transforms_are_adjoint(p):
    tree = HaarTree(p)
    directions = tree.directions
    np.testing.assert_allclose(directions @ directions.T, np.eye(p - 1), atol=1e-14)
    np.testing.assert_allclose(directions.sum(axis=1), 0, atol=1e-14)
    rng = np.random.default_rng(42)
    values = rng.normal(size=(3, 2, p))
    coefficients = tree.project(values)
    np.testing.assert_allclose(coefficients, values @ directions.T, atol=1e-14)
    np.testing.assert_allclose(tree.reconstruct(coefficients),
                               values - values.mean(axis=-1, keepdims=True), atol=1e-14)
    # Only the property request allocates a dense basis; no persistent p*N table.
    assert not any(isinstance(v, np.ndarray) and v.shape == (p - 1, p)
                   for key, v in vars(tree).items() if key != "position_codes" and p > 3)


def small_model(p=5):
    torch.manual_seed(83)
    return ReMemTree(ModelConfig(p=p, lookback=3, feature_dim=4, state_dim=6)).double()


def test_shared_parameter_constraints_and_contraction():
    model = small_model()
    a_s, v, alpha = model.effective_parameters()
    eig = torch.linalg.eigvalsh(a_s)
    assert eig.min().item() >= -1e-13
    assert eig.max().item() < model.cfg.kappa
    assert torch.linalg.vector_norm(v).item() < model.cfg.v_max
    assert torch.all((alpha > model.cfg.alpha_min) & (alpha < model.cfg.alpha_max))
    rng = np.random.default_rng(19)
    states = torch.tensor(rng.uniform(-1, 1, (9, model.tree.N, model.cfg.state_dim)))
    other = torch.tensor(rng.uniform(-1, 1, states.shape))
    features = torch.tensor(rng.normal(size=(9, model.cfg.feature_dim)))
    updated, updated_other = model.update(states, features), model.update(other, features)
    rho = 1 - alpha[model.node_depths] * (1 - model.cfg.kappa)
    distances = torch.linalg.vector_norm(updated - updated_other, dim=-1)
    bounds = rho * torch.linalg.vector_norm(states - other, dim=-1)
    assert torch.all(distances <= bounds + 1e-12)
    assert updated.abs().max().item() <= 1


def test_torch_numpy_equivalence_and_sparse_reconstruction():
    model = small_model()
    rng = np.random.default_rng(18)
    base_weight = rng.normal(size=model.base_weight.shape)
    model.set_base(base_weight)
    frozen = model.export_numpy()
    x = rng.normal(size=(4, model.cfg.input_dim))
    features = model.encode(torch.tensor(x))
    np.testing.assert_allclose(features.detach().numpy(), frozen.encode(x), atol=1e-14)
    np.testing.assert_allclose(model.base(torch.tensor(x)).numpy(), frozen.base(x), atol=1e-14)
    ids = np.array([0, 2])
    states = rng.uniform(-1, 1, size=(4, len(ids), model.cfg.state_dim))
    new = model.update(torch.tensor(states), features, ids)
    new_np = frozen.update(states, features.detach().numpy(), ids)
    np.testing.assert_allclose(new.detach().numpy(), new_np, atol=1e-14)
    readout = model.readout(new, features, ids)
    np.testing.assert_allclose(readout.detach().numpy(), frozen.readout(new_np, frozen.encode(x), ids), atol=1e-14)
    coeffs = rng.normal(size=(3, 4, model.tree.N))
    actual = model.reconstruct(torch.tensor(coeffs)).numpy()
    np.testing.assert_allclose(actual, model.tree.reconstruct(coeffs), atol=1e-14)


def test_dense_window_matches_sequential_zero_state_and_burn_in():
    model = small_model(4)
    x = torch.randn(2, 13, model.cfg.input_dim, dtype=torch.float64)
    full = model.forward_window(x)
    after_burn = model.forward_window(x, burn_in=5)
    torch.testing.assert_close(full[:, 5:], after_burn, rtol=0, atol=0)
    frozen = model.export_numpy()
    states = np.zeros((2, model.tree.N, model.cfg.state_dim))
    predictions = []
    for t in range(x.shape[1]):
        features = frozen.encode(x[:, t].numpy())
        states = frozen.update(states, features)
        coefficients = frozen.readout(states, features)
        predictions.append(frozen.base(x[:, t].numpy()) + frozen.tree.reconstruct(coefficients))
    np.testing.assert_allclose(full.detach().numpy(), np.stack(predictions, axis=1), atol=1e-13)
    # Burn-in affects later predictions and receives a gradient through its state.
    x_grad = x.clone().requires_grad_(True)
    model.forward_window(x_grad, burn_in=5).square().sum().backward()
    assert x_grad.grad[:, :5].abs().sum().item() > 0


def test_saved_model_reloads_for_identical_test_predictions():
    model = small_model(4)
    model.set_base(torch.randn_like(model.base_weight))
    model.eval()
    x = torch.randn(2, 7, model.cfg.input_dim, dtype=torch.float64)
    with torch.no_grad():
        before = model(x)
    stream = io.BytesIO()
    torch.save({"config": model.cfg.to_dict(), "state_dict": model.state_dict()}, stream)
    stream.seek(0)
    checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    reloaded = ReMemTree(ModelConfig(**checkpoint["config"])).double()
    reloaded.load_state_dict(checkpoint["state_dict"], strict=True)
    reloaded.eval()
    with torch.no_grad():
        after = reloaded(x)
    torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_training_gradient_reaches_free_parameters_but_not_base():
    model = small_model(4)
    x = torch.randn(2, 5, model.cfg.input_dim, dtype=torch.float64)
    targets = torch.randn(2, 3, 4, dtype=torch.float64)
    loss = (model.forward_window(x, burn_in=2) - targets).square().sum(-1).mean()
    loss = loss + 1e-5 * model.free_parameter_penalty()
    loss.backward()
    assert model.base_weight.grad is None
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
    assert model.U.grad.abs().sum().item() > 0


def test_node_loss_increment_exactly_decomposes_vector_squared_error():
    tree = HaarTree(7)
    rng = np.random.default_rng(101)
    z = rng.normal(size=7)
    coefficients = {0: 0.2, 1: -0.1, 2: 0.7}
    correction = tree.reconstruct_sparse(coefficients)
    z_projected = tree.project(z)
    increments = sum(value**2 - 2 * value * z_projected[node]
                     for node, value in coefficients.items())
    np.testing.assert_allclose(np.sum((correction-z)**2), np.sum(z*z) + increments, atol=1e-13)


def test_no_common_mean_memory_head():
    model = small_model(4)
    predictions = model(torch.randn(2, 4, model.cfg.input_dim, dtype=torch.float64))
    np.testing.assert_allclose(predictions.detach().numpy().sum(axis=-1), 0, atol=1e-14)
    assert model.tree.N == 3
