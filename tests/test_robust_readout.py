"""Check the surrogate gradient and its convergence certificate independently."""
import numpy as np
from rememtree.robust_readout import prepare, objective_gradient, solve


def test_robust_objective_gradient_and_certificate():
    rng = np.random.default_rng(27)
    x = rng.normal(size=(120, 9)); target = rng.normal(size=(40, 3)); target[0] = 20.
    system = prepare(x, target, 17., 3); beta = rng.normal(size=9)*.03
    value, gradient, _ = objective_gradient(system, beta, .3, .7, .2)
    finite = []
    for i in range(9):
        d = np.zeros(9); d[i] = 1e-6
        high = objective_gradient(system, beta+d, .3, .7, .2)[0]
        low = objective_gradient(system, beta-d, .3, .7, .2)[0]
        finite.append((high-low)/2e-6)
    np.testing.assert_allclose(gradient, finite, rtol=1e-6, atol=1e-8)
    theta, report = solve(system, .3, .7, .2)
    optimum = objective_gradient(system, theta*system['scale'], .3, .7, .2)[0]
    assert optimum <= value and report['gradient_norm'] < 2e-8
    assert report['objective_gap_upper_bound'] < 1e-14
    assert np.max(np.diff([r['objective'] for r in report['trajectory']])) <= 1e-12


def test_zero_absolute_weight_recovers_weighted_ridge():
    rng = np.random.default_rng(8); x = rng.normal(size=(90, 5)); y = rng.normal(size=(30, 3))
    system = prepare(x, y, None, 3); actual, _ = solve(system, .4, 0., .1)
    z = system['x']; expected = np.linalg.solve(z.T@z/90+.4*np.eye(5), z.T@y.reshape(-1)/90)/system['scale']
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
