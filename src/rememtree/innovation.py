"""Causal delayed-reference-error memory for a separately identified extension."""
import math
import numpy as np
import torch
from .spectrum import SpectrumTree, SpectrumConfig, ema_states, predict_spectrum
from .readout_refit import encoded


def drivers(observed, reference, horizon, bound=4.):
    """At origin t, only the reference issued at t-horizon has matured."""
    observed, reference = np.asarray(observed), np.asarray(reference)
    if observed.shape != reference.shape or observed.ndim != 2: raise ValueError('Matching [time, channel] arrays required')
    if not isinstance(horizon, int) or horizon < 1 or not math.isfinite(bound) or bound <= 0:
        raise ValueError('Positive delay and bound required')
    if not np.isfinite(observed).all() or not np.isfinite(reference).all(): raise ValueError('Finite observations/predictions required')
    result = np.zeros_like(reference, dtype=np.float64)
    if len(result) > horizon: result[horizon:] = np.clip(observed[horizon:]-reference[:-horizon], -bound, bound)
    return result


def features(model, frame, observed, half_lives, variant='full', bound=4.):
    if variant not in ('full', 'no_feedback', 'instant_feedback'): raise ValueError('Unknown innovation intervention')
    legacy = encoded(model, frame)
    reference = predict_spectrum(model, frame, 'reference')
    update = drivers(observed, reference, frame.horizon, bound)
    if variant == 'full': memory = ema_states(update, half_lives)
    elif variant == 'instant_feedback': memory = np.broadcast_to(update[:, :, None], (*update.shape, len(half_lives))).copy()
    else: memory = np.zeros((*update.shape, len(half_lives)))
    local = np.clip(memory/frame.scale[:, :, None], -6., 6.)
    with torch.no_grad():
        directional = model.project(torch.as_tensor(local, dtype=model.head.dtype))/model.l1[None, :, None]
    return torch.cat((legacy, directional), dim=-1), reference


def prediction(model, frame, cached_features, weights):
    weights = torch.as_tensor(weights, dtype=model.head.dtype)
    if weights.shape != (model.cfg.p, cached_features.shape[2]+1): raise ValueError('Readout shape differs')
    parts = []
    with torch.no_grad():
        for start in range(0, len(frame.x), 512):
            h = cached_features[start:start+512]
            coeff = model.cfg.correction_radius/math.sqrt(model.cfg.p)*torch.tanh((h*weights[:, :-1]).sum(-1)+weights[:, -1])
            x = torch.as_tensor(frame.x[start:start+512], dtype=model.head.dtype)
            parts.append((model.base(x)+model.reconstruct(coeff)).numpy())
    return frame.restore(np.concatenate(parts))


def load(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format_version') != 4 or payload.get('model_type') != 'rememtree_spectrum_delayed_innovation':
        raise ValueError('Not a delayed-innovation checkpoint')
    parent = payload['parent_model']; model = SpectrumTree(SpectrumConfig(**parent['model_config']))
    model.load_state_dict(parent['state_dict'], strict=True); model.double().eval()
    if parent['training_config']['context'] != parent['context_config']: raise ValueError('Context metadata differs')
    return model, payload


def forecast(model, payload, frame, observed, variant='full'):
    if variant == 'reference': return predict_spectrum(model, frame, 'reference')
    h, _ = features(model, frame, observed, payload['innovation_config']['half_lives'], variant,
                    payload['innovation_config']['driver_bound'])
    return prediction(model, frame, h, payload['readout_weight'])
