"""Causal discounted exponential weighting of signed, bounded corrections."""
import math
import numpy as np
import torch
from .spectrum import SpectrumTree, SpectrumConfig, predict_spectrum


def gate(reference, correction, observed, horizon, config, normalizers):
    reference, correction, observed = (np.asarray(x, dtype=np.float64) for x in (reference, correction, observed))
    if reference.ndim != 2 or any(x.shape != reference.shape or not np.isfinite(x).all() for x in (reference, correction, observed)):
        raise ValueError('Matching finite [time,channel] arrays required')
    eta, half, alpha, scope = (config[k] for k in ('learning_rate', 'half_life', 'mse_weight', 'scope'))
    if eta <= 0 or not math.isfinite(eta) or (half is not None and (not math.isfinite(half) or half <= 0)):
        raise ValueError('Positive finite rate/half-life required')
    if scope not in ('global', 'channel') or not 0 <= alpha <= 1 or horizon < 1: raise ValueError('Invalid gate settings')
    if any(not math.isfinite(normalizers[k]) or normalizers[k] <= 0 for k in ('mse', 'mae')): raise ValueError('Positive normalizers required')
    n, p = reference.shape; signs = np.array([-1., 0., 1.]); log_prior = np.log([.1, .8, .1])
    state = np.zeros((1 if scope=='global' else p, 3)); rho = 1. if half is None else 2**(-1/half)
    result = np.empty_like(reference); multiplier = np.empty_like(reference); weights = np.empty((n, len(state), 3))
    for t in range(n):
        state *= rho
        if t >= horizon:
            origin = t-horizon
            error = reference[origin, :, None]+correction[origin, :, None]*signs-observed[t, :, None]
            losses = alpha*error**2/normalizers['mse']+(1-alpha)*np.abs(error)/normalizers['mae']
            excess = np.clip(losses-losses[:, 1:2], -5., 5.)
            state += excess.mean(axis=0, keepdims=True) if scope=='global' else excess
        logits = log_prior-eta*state; logits -= logits.max(axis=1, keepdims=True)
        probability = np.exp(logits); probability /= probability.sum(axis=1, keepdims=True)
        value = probability@signs
        multiplier[t] = value; weights[t] = probability
        result[t] = reference[t]+value*correction[t]
    return result, dict(multiplier=multiplier, weights=weights, feedback_origin=np.arange(n)-horizon)


def load(path):
    p = torch.load(path, map_location='cpu', weights_only=True)
    if p.get('format_version') != 6 or p.get('model_type') != 'rememtree_spectrum_signed_feedback_gate': raise ValueError('Not a feedback-gate checkpoint')
    parent = p['parent_model']; model = SpectrumTree(SpectrumConfig(**parent['model_config']))
    model.load_state_dict(parent['state_dict'], strict=True); model.double().eval()
    return model, p


def forecast(model, payload, frame, observed, variant='full'):
    reference = predict_spectrum(model, frame, 'reference')
    if variant == 'reference': return reference, None
    full = predict_spectrum(model, frame, 'full')
    if variant == 'static_parent': return full, None
    if variant != 'full': raise ValueError('Unknown gate intervention')
    config = payload['gate_config']
    if config['kind']=='reference': return reference, dict(multiplier=np.zeros_like(reference), weights=np.broadcast_to([.1,.8,.1], (len(reference),1,3)), feedback_origin=np.arange(len(reference))-frame.horizon)
    return gate(reference, full-reference, observed, frame.horizon, config, payload['gate_normalizers'])
