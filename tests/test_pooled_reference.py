"""Check physical-loss equations, parameter sharing and true temporal weights."""
import math
import numpy as np
import pytest
from rememtree.context import ContextFrame
from rememtree.pooled_reference import fit_reference


def frame():
    rng = np.random.default_rng(71); n, p, length = 9, 3, 4
    return ContextFrame(rng.normal(size=(n, p*length)), np.zeros((n, p)),
        np.exp(rng.normal(size=(n, p))), rng.normal(size=(n, p)), np.zeros((n, p)),
        np.ones((n, p), dtype=bool), length, 4)


@pytest.mark.parametrize('intercept', [False, True])
def test_shared_fit_matches_direct_physical_normal_equation(intercept):
    f = frame(); n, p = f.target.shape; length = f.lookback; ridge = .27
    weight = fit_reference(f, ridge, intercept=intercept)
    design = f.x.reshape(n, length, p).transpose(0, 2, 1).reshape(-1, length)
    if intercept: design = np.column_stack([design, np.ones(n*p)])
    scale = f.scale.ravel(); target = (f.target-f.x[:, :p]*math.sqrt(length)).ravel()
    # sqrt(p)*scale converts local residuals into physical standardized errors;
    # divide the physical normal equation by p to match the documented ridge.
    a = design*scale[:, None]; b = target*scale
    expected = np.linalg.solve(a.T@a+ridge*np.eye(a.shape[1]), a.T@b)
    for j in range(p):
        actual = weight[j, np.arange(j, p*length, p)].copy(); actual[0] -= math.sqrt(length)
        np.testing.assert_allclose(actual, expected[:length], rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(weight[j, -1], expected[-1] if intercept else 0., rtol=1e-11, atol=1e-12)
        other = [k for k in range(p*length) if k % p != j]
        assert not weight[j, other].any()


def test_recency_uses_original_timeline_after_subsampling():
    f = frame(); ids = np.array([0, 1, 9, 10, 11, 40, 50, 51, 100])
    first = fit_reference(f, .1, recency_half_life=5, origin_ids=ids)
    translated = fit_reference(f, .1, recency_half_life=5, origin_ids=ids+700)
    dense_wrong_clock = fit_reference(f, .1, recency_half_life=5)
    np.testing.assert_array_equal(first, translated)
    assert np.max(np.abs(first-dense_wrong_clock)) > 1e-4


def test_diagonal_channel_uses_only_its_own_targets():
    f = frame(); original = fit_reference(f, .1, coupling='diagonal')
    f.target[:, 1] += 100
    changed = fit_reference(f, .1, coupling='diagonal')
    np.testing.assert_array_equal(original[[0, 2]], changed[[0, 2]])
    assert not np.array_equal(original[1], changed[1])
