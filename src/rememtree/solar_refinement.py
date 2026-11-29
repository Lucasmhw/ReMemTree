"""Optional nonnegative physical-output projection for Solar fine-tuning."""
import numpy as np
import torch
from .context import ContextConfig
from .spectrum import SpectrumTree, SpectrumConfig, predict_spectrum


def nonnegative(prediction, mean, std):
    """Zero physical power is -mean/std in standardized coordinates, not zero."""
    lower = -np.asarray(mean)/np.asarray(std)
    if torch.is_tensor(prediction): return torch.maximum(prediction, torch.as_tensor(lower, dtype=prediction.dtype, device=prediction.device))
    return np.maximum(prediction, lower)


def load(path, device='cpu', double=False):
    p = torch.load(path, map_location='cpu', weights_only=True)
    if p.get('format_version') != 5 or p.get('model_type') != 'rememtree_spectrum_solar_finetune': raise ValueError('Not a Solar refinement checkpoint')
    cfg = SpectrumConfig(**p['model_config']); context = ContextConfig(**p['context_config'])
    if p['training_config']['context'] != context.to_dict() or cfg.base_radius != context.base_radius: raise ValueError('Checkpoint context differs')
    model = SpectrumTree(cfg); model.load_state_dict(p['state_dict'], strict=True)
    if double: model.double()
    return model.to(device).eval(), p


def forecast(model, payload, frame, scaler, variant='full', projected=None):
    predicted = predict_spectrum(model, frame, variant)
    enabled = payload['training_config']['nonnegative_output'] if projected is None else projected
    return nonnegative(predicted, scaler.mean, scaler.std) if enabled else predicted
