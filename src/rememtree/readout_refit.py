"""Physical-space linearization and ridge refitting of the existing Spectrum head."""
import math
import numpy as np
import torch
from .spectrum import prepare_features


def encoded(model, frame):
    features = prepare_features(frame, model.cfg); values = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(features), 512):
            value = model.encoder(torch.as_tensor(features[start:start+512], dtype=model.head.dtype))
            if model.cfg.view == 'channel': value = model.project(value)/model.l1[None, :, None]
            values.append(value)
    return torch.cat(values)


def physical_design(model, frame, features, structure):
    """Exact Jacobian at zero head, including physical scaling and Haar synthesis."""
    if structure not in ('shared', 'directional'): raise ValueError('Unknown head structure')
    values = features.detach().cpu().numpy()
    values = np.concatenate([values, np.ones((*values.shape[:2], 1))], axis=-1)
    q = model.tree.project(np.eye(model.cfg.p)).T
    design = model.cfg.correction_radius*np.einsum('tj,ij,tid->tjid', frame.scale, q, values)
    if structure == 'shared': design = design.sum(axis=2)
    return np.ascontiguousarray(design.reshape(len(frame.x)*model.cfg.p, -1))


def ridge_system(design, target, half_life, channels):
    if len(design) != target.size or len(design) % channels: raise ValueError('Design/target shapes differ')
    weights = np.ones(len(design)//channels)
    if half_life is not None:
        if not math.isfinite(half_life) or half_life <= 0: raise ValueError('Positive half-life required')
        weights = np.exp2((np.arange(len(weights))-(len(weights)-1))/half_life); weights /= weights.mean()
    weights = np.repeat(weights, channels)
    scale = np.maximum(np.sqrt(np.mean(weights[:, None]*design**2, axis=0)), 1e-8)
    normalized = design/scale
    gram = normalized.T@(weights[:, None]*normalized)/len(design)
    rhs = normalized.T@(weights*target.reshape(-1))/len(design)
    eigenvalues, vectors = np.linalg.eigh(gram)
    return dict(scale=scale, gram=gram, rhs=rhs, eigenvalues=eigenvalues, vectors=vectors)


def solve(system, ridge):
    if not math.isfinite(ridge) or ridge <= 0: raise ValueError('Positive ridge required')
    beta = system['vectors']@((system['vectors'].T@system['rhs'])/(system['eigenvalues']+ridge))
    error = np.linalg.norm(system['gram']@beta+ridge*beta-system['rhs'])/(1+np.linalg.norm(system['rhs']))
    if error > 1e-9: raise ArithmeticError('Ridge stationarity failed')
    return beta/system['scale'], float(error)


def install(model, theta, structure, gain):
    value = np.asarray(theta).reshape(-1, model.cfg.width+1)
    if structure == 'shared': value = np.repeat(value, model.cfg.p, axis=0)
    if value.shape != (model.cfg.p, model.cfg.width+1): raise ValueError('Head shape differs')
    value = np.asarray(value*gain, dtype=np.float32)
    with torch.no_grad():
        model.head.copy_(torch.as_tensor(value[:, :-1], dtype=model.head.dtype))
        model.bias.copy_(torch.as_tensor(value[:, -1], dtype=model.bias.dtype))
    return value


def prediction(model, frame, features):
    # Keep the deployed nonlinear tanh head and interval reconstruction exactly.
    parts = []
    with torch.no_grad():
        for start in range(0, len(frame.x), 512):
            h = features[start:start+512]
            coefficients = model.cfg.correction_radius/math.sqrt(model.cfg.p)*torch.tanh((h*model.head).sum(-1)+model.bias)
            x = torch.as_tensor(frame.x[start:start+512], dtype=model.head.dtype)
            parts.append((model.base(x)+model.reconstruct(coefficients)).numpy())
    return frame.restore(np.concatenate(parts))
