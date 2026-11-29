"""Delayed updates, bounded corrections and temporal causality."""
import numpy as np
from rememtree.feedback_gate import gate


def test_signed_gate_uses_only_mature_feedback_and_stays_bounded():
    reference = np.zeros((20, 3)); correction = np.ones_like(reference)*.2; observed = np.ones_like(reference)*.2
    config = dict(learning_rate=1., half_life=16., mse_weight=.5, scope='channel')
    normalizers = dict(mse=.1, mae=.2)
    predicted, trace = gate(reference, correction, observed, 4, config, normalizers)
    np.testing.assert_array_equal(predicted[:4], reference[:4])
    assert np.all(predicted[4:] > 0) and np.all(np.abs(trace['multiplier']) <= 1.)
    assert np.all(np.abs(predicted-reference) <= np.abs(correction)+1e-15)
    future = observed.copy(); future[9:] = -100
    changed, _ = gate(reference, correction, future, 4, config, normalizers)
    np.testing.assert_array_equal(changed[:9], predicted[:9])
    changed_correction = correction.copy(); changed_correction[7:] *= -50
    _, altered = gate(reference, changed_correction, observed, 4, config, normalizers)
    np.testing.assert_array_equal(altered['weights'][:11], trace['weights'][:11])
