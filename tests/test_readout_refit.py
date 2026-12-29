"""Physical Jacobian and convex surrogate checks for readout refitting."""
import numpy as np
import torch
import pytest
from rememtree.context import ContextFrame
from rememtree.spectrum import SpectrumTree, SpectrumConfig
from rememtree.readout_refit import physical_design, install, prediction, ridge_system, solve


@pytest.mark.parametrize('structure', ['shared', 'directional'])
def test_physical_design_matches_deployed_head_derivative(structure):
    torch.manual_seed(9); rng = np.random.default_rng(9); n, p, length, width = 5, 3, 2, 4
    model = SpectrumTree(SpectrumConfig(p, length, width=width, dropout=0.)).double().eval()
    f = ContextFrame(rng.normal(size=(n, p*length)), rng.normal(size=(n, p)), np.exp(rng.normal(size=(n, p))),
                     np.zeros((n, p)), np.zeros((n, p)), np.ones((n, p), bool), length, 4)
    features = torch.tensor(rng.normal(size=(n, p, width)), dtype=torch.float64)
    design = physical_design(model, f, features, structure); theta = rng.normal(size=design.shape[1])
    baseline = prediction(model, f, features); epsilon = 1e-5
    installed = install(model, theta, structure, epsilon)
    actual = (prediction(model, f, features)-baseline).reshape(-1)
    # Installation rounds to checkpoint float32 before float64 deployment.
    rounded = installed[0] if structure == 'shared' else installed.reshape(-1)
    np.testing.assert_allclose(actual, design@rounded, rtol=1e-7, atol=1e-10)


def test_ridge_solution_matches_direct_normal_equation():
    rng = np.random.default_rng(18); a = rng.normal(size=(60, 7)); b = rng.normal(size=(20, 3))
    system = ridge_system(a, b, 7., 3); actual, residual = solve(system, .01)
    expected = np.linalg.solve(system['gram']+.01*np.eye(7), system['rhs'])/system['scale']
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    assert residual < 1e-12
