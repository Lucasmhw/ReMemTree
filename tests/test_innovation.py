"""Delayed labels must not influence predictions before their arrival."""
import numpy as np
import torch
from rememtree.context import ContextFrame
from rememtree.innovation import drivers, features, prediction
from rememtree.spectrum import SpectrumTree, SpectrumConfig, ema_states


def test_exact_feedback_arrival_and_suffix_invariance():
    observed = np.arange(36, dtype=float).reshape(12, 3)/20
    reference = observed+.2; result = drivers(observed, reference, 4, 4.)
    np.testing.assert_array_equal(result[:4], 0.)
    np.testing.assert_allclose(result[4:], observed[4:]-reference[:-4])
    changed = reference.copy(); changed[5:] += 100
    np.testing.assert_array_equal(drivers(observed, changed, 4)[:9], result[:9])
    states = ema_states(result, (1., 4., 16.))
    modified = observed.copy(); modified[7:] += 100
    np.testing.assert_array_equal(ema_states(drivers(modified, reference, 4), (1., 4., 16.))[:7], states[:7])


def test_future_truth_and_future_observations_do_not_change_earlier_forecasts():
    rng = np.random.default_rng(32); torch.manual_seed(32); n, p, length = 18, 3, 4
    model = SpectrumTree(SpectrumConfig(p, length, width=5, dropout=0.)).double().eval()
    frame = ContextFrame(rng.normal(size=(n, p*length)), np.zeros((n, p)), np.ones((n, p)),
        rng.normal(size=(n, p)), rng.normal(size=(n, p)), np.ones((n, p), bool), length, 4)
    observations = rng.normal(size=(n, p)); h, _ = features(model, frame, observations, (1., 4.))
    weights = rng.normal(size=(p, 8)); original = prediction(model, frame, h, weights)
    frame.truth[:] = 1e8; frame.target[:] = -1e8
    same, _ = features(model, frame, observations, (1., 4.))
    np.testing.assert_array_equal(prediction(model, frame, same, weights), original)
    observations[10:] += 500; frame.x[10:] += 500
    changed, _ = features(model, frame, observations, (1., 4.))
    np.testing.assert_array_equal(prediction(model, frame, changed, weights)[:10], original[:10])
