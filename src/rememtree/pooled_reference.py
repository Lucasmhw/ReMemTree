"""Physical-error ridge with shared lag weights, preserving the Spectrum predictor."""
import math
import numpy as np


def fit_reference(frame, ridge, coupling='pooled', intercept=False, recency_half_life=None, origin_ids=None):
    """Minimize sum(w_t * scale_tj^2 * local_residual_tj^2) + ridge*||theta||^2.

    local_residual is in the existing 1/sqrt(p) coordinates. Thus unit temporal
    weights yield N times mean squared standardized physical error. Shared lag
    weights reduce parameter count; diagonal fits allow separate channel weights.
    All coefficients, including an optional intercept, are penalized. Recency
    weights have mean one over origins; only training origins determine them.
    """
    if coupling not in ('pooled', 'diagonal') or not isinstance(intercept, bool):
        raise ValueError('Unknown reference structure')
    if not math.isfinite(ridge) or ridge <= 0: raise ValueError('Positive ridge required')
    n, p = frame.target.shape; length = frame.lookback
    if frame.x.shape != (n, length*p) or frame.scale.shape != (n, p): raise ValueError('Reference shapes differ')
    if not frame.label_mask.all(): raise ValueError('This extension requires complete training labels')
    if not np.isfinite(frame.x).all() or not np.isfinite(frame.target).all() or not np.isfinite(frame.scale).all():
        raise ValueError('Finite reference values required')
    weights = np.ones(n)
    ids = np.arange(n) if origin_ids is None else np.asarray(origin_ids)
    if ids.shape != (n,) or not np.issubdtype(ids.dtype, np.integer) or np.any(np.diff(ids) <= 0):
        raise ValueError('Original increasing integer origin IDs required')
    if recency_half_life is not None:
        if not math.isfinite(recency_half_life) or recency_half_life <= 0: raise ValueError('Positive finite recency half life required')
        weights = np.exp2((ids-ids[-1])/recency_half_life)
        weights /= weights.mean()
    x = frame.x.reshape(n, length, p).transpose(0, 2, 1)
    if intercept: x = np.concatenate([x, np.ones((n, p, 1))], axis=-1)
    y = frame.target-frame.x[:, :p]*math.sqrt(length)
    physical_weight = weights[:, None]*frame.scale**2
    theta = np.empty((p, x.shape[-1]))
    groups = [np.arange(p)] if coupling == 'pooled' else [np.array([j]) for j in range(p)]
    for group in groups:
        design = x[:, group].reshape(-1, x.shape[-1]); target = y[:, group].reshape(-1)
        weight = physical_weight[:, group].reshape(-1)
        gram = design.T@(weight[:, None]*design)+ridge*np.eye(design.shape[1])
        theta[group] = np.linalg.solve(gram, design.T@(weight*target))
    result = np.zeros((p, length*p+1))
    for j in range(p):
        result[j, np.arange(j, length*p, p)] = theta[j, :length]
        if intercept: result[j, -1] = theta[j, -1]
        result[j, j] += math.sqrt(length)
    return result
