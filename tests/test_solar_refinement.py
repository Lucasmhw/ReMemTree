"""Projection must respect physical units and cannot increase error for valid power."""
import numpy as np
import torch
from rememtree.solar_refinement import nonnegative


def test_nonnegative_physical_projection_and_loss_dominance():
    rng = np.random.default_rng(49); mean = np.array([3., .2, 15.]); std = np.array([2., .1, 7.])
    truth = rng.uniform(0, 20, (40, 3)); prediction = rng.normal(0, 10, (40, 3))
    y = (truth-mean)/std; z = (prediction-mean)/std; projected = nonnegative(z, mean, std)
    np.testing.assert_allclose(projected*std+mean, np.maximum(prediction, 0), atol=1e-13)
    assert np.all(np.abs(projected-y) <= np.abs(z-y)+1e-13)
    np.testing.assert_array_equal(nonnegative(projected, mean, std), projected)
    tensor = torch.tensor(z, requires_grad=True); actual = nonnegative(tensor, mean, std)
    np.testing.assert_array_equal(actual.detach().numpy(), projected)
    actual.sum().backward(); np.testing.assert_array_equal(tensor.grad.numpy(), (prediction>0).astype(float))
