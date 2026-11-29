"""Smooth absolute-error / squared-error convex readout surrogate."""
import numpy as np


def prepare(design, target, half_life, channels):
    y = np.asarray(target).reshape(-1)
    if len(design) != len(y) or len(y) % channels: raise ValueError('Incompatible design/target')
    time = np.ones(len(y)//channels)
    if half_life is not None:
        if half_life <= 0: raise ValueError('Positive half-life required')
        time = np.exp2((np.arange(len(time))-(len(time)-1))/half_life); time /= time.mean()
    weights = np.repeat(time, channels)
    scale = np.maximum(np.sqrt(np.mean(weights[:, None]*design**2, axis=0)), 1e-8)
    return dict(x=np.ascontiguousarray(design/scale), y=y, weights=weights, scale=scale,
                residual_scale=max(float(np.mean(weights*np.abs(y))), 1e-8))


def objective_gradient(system, beta, ridge, absolute_weight, smooth_fraction):
    x, y, w = (system[k] for k in ('x', 'y', 'weights'))
    tau = system['residual_scale']; delta = tau*smooth_fraction; residual = x@beta-y
    smooth = np.sqrt(residual**2+delta**2)
    loss = np.mean(w*((1-absolute_weight)*.5*residual**2+absolute_weight*tau*(smooth-delta)))+.5*ridge*(beta@beta)
    weight = w*((1-absolute_weight)+absolute_weight*tau/smooth)
    gradient = x.T@(weight*residual)/len(y)+ridge*beta
    return float(loss), gradient, weight


def solve(system, ridge, absolute_weight, smooth_fraction, max_iterations=100, tolerance=1e-8):
    if ridge <= 0 or not 0 <= absolute_weight <= 1 or smooth_fraction <= 0:
        raise ValueError('Positive ridge/smoothing and mixture in [0, 1] required')
    x, y = system['x'], system['y']; beta = np.zeros(x.shape[1]); trajectory = []
    for iteration in range(max_iterations+1):
        value, gradient, weight = objective_gradient(system, beta, ridge, absolute_weight, smooth_fraction)
        norm = float(np.linalg.norm(gradient))
        trajectory.append(dict(iteration=iteration, objective=value, gradient_norm=norm,
                               objective_gap_upper_bound=norm**2/(2*ridge)))
        if norm <= tolerance*(1+np.linalg.norm(beta)): break
        if iteration == max_iterations: raise ArithmeticError('Robust refit did not converge')
        matrix = x.T@(weight[:, None]*x)/len(y)+ridge*np.eye(x.shape[1])
        beta = np.linalg.solve(matrix, x.T@(weight*y)/len(y))
        if len(trajectory) > 1 and trajectory[-1]['objective'] > trajectory[-2]['objective']+1e-12:
            raise ArithmeticError('IRLS majorization was not monotone')
    # lambda-strong convexity bounds the remaining objective gap by ||gradient||^2/(2 lambda).
    return beta/system['scale'], dict(trajectory=trajectory, iterations=iteration,
        gradient_norm=norm, objective_gap_upper_bound=norm**2/(2*ridge), residual_scale=system['residual_scale'])
