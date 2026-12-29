"""Validation-only finite checks of exact memory decay and forecast sensitivity.

Features are float64 for this mathematical diagnostic. Production feature caches
are float32, whose rounding is separately covered by checkpoint portability tests.
"""
import argparse
import math
from pathlib import Path
import numpy as np
import torch
from rememtree.context import ContextConfig, make_context_frame
from rememtree.data import load_dataset
from rememtree.spectrum import ema_states, direction_l1
from rememtree.train_spectrum import load_spectrum
from rememtree.utils import save_json, sha256, seed_everything
import run_spectrum_study as study


def node_features(window, memory, offset, scale, model):
    current = window[0]
    difference = np.clip((memory-offset[:, None])/scale[:, None], -6, 6)-current[:, None]
    if model.cfg.view == 'tree':
        norm = direction_l1(model.tree)
        window = model.tree.project(window)/norm
        difference = (model.tree.project(difference.T)/norm).T
    return np.concatenate([window.T, difference], axis=-1)


def run(root, output, verify_fn=None):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(output)
    plan = (study.verify if verify_fn is None else verify_fn)(root)
    seed_everything(17, True, 1)
    rows, models = [], []
    for ds in plan['datasets']:
        selection = study.read(root/'selections'/f'{ds}.json')
        cfg = selection['config']
        segments, scaler, _ = load_dataset(ds, cfg['data_root'], cfg['lookback'], 4, cfg['context']['input_clip'])
        frame = make_context_frame(segments['val'], scaler, ContextConfig(**cfg['context']))
        window = frame.x.reshape(-1, cfg['lookback'], frame.truth.shape[1])*math.sqrt(frame.truth.shape[1]*cfg['lookback'])
        drivers = np.clip(frame.offset+frame.scale*window[:, 0], -1000, 1000)
        states = ema_states(drivers, cfg['half_lives'])
        rho = np.exp2(-1/np.asarray(cfg['half_lives']))
        origins = np.unique(np.linspace(0, len(frame.x)-1, 9, dtype=int))
        for selected in selection['selected']:
            path = root/'training'/selected['key']/'checkpoint.pt'
            model, _ = load_spectrum(path, double=True)
            W1, W2 = model.encoder[0].weight.detach().numpy(), model.encoder[3].weight.detach().numpy()
            head_norm = np.linalg.norm(model.head.detach().numpy(), axis=-1).max()
            factor = model.cfg.correction_radius*head_norm*1.25**2*np.linalg.norm(W1, 2)*np.linalg.norm(W2, 2)
            models.append({'dataset': ds, 'seed': selected['seed'], 'checkpoint_sha256': sha256(path),
                           'forecast_factor_without_context_condition': float(factor)})
            for t in origins:
                x = torch.as_tensor(frame.x[t:t+1], dtype=torch.float64)
                full_f = node_features(window[t], states[t], frame.offset[t], frame.scale[t], model)
                with torch.no_grad():
                    full = model(x, torch.tensor(full_f[None])).numpy()[0]
                for length in (1, 4, 16, 64, 256):
                    start = max(0, t+1-length)
                    memory = ema_states(drivers[start:t+1], cfg['half_lives'])[-1]
                    difference = states[t]-memory
                    exact = np.zeros_like(memory) if start == 0 else states[start-1]*rho**(t-start+1)
                    identity_error = float(np.max(np.abs(difference-exact)))
                    if identity_error > 1e-11:
                        raise AssertionError('Exact exponential replay identity failed')
                    features = node_features(window[t], memory, frame.offset[t], frame.scale[t], model)
                    with torch.no_grad():
                        replay = model(x, torch.tensor(features[None])).numpy()[0]
                    physical_error = float(np.linalg.norm(frame.scale[t]*math.sqrt(model.cfg.p)*(full-replay)))
                    bound = float(factor*np.max(frame.scale[t])/np.min(frame.scale[t])*np.linalg.norm(exact))
                    if physical_error > bound+1e-10:
                        raise AssertionError('Forecast Lipschitz bound failed')
                    rows.append({'dataset': ds, 'seed': selected['seed'], 'origin': int(t), 'suffix': length,
                                 'memory_identity_error': identity_error, 'forecast_difference_norm': physical_error,
                                 'forecast_bound': bound})
    save_json(output, {'passed': True, 'test_predictions': False, 'checks': len(rows), 'rows': rows, 'models': models,
                       'source_sha256': sha256(__file__), 'scope': 'Float64 numerical examples, not interval certificates or an accuracy superiority theorem'})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--study-kind', choices=['spectrum', 'fidelity'], default='spectrum')
    a = p.parse_args()
    if a.study_kind == 'fidelity':
        from run_fidelity_search import verify as fidelity_verify
        run(a.root, a.output, fidelity_verify)
    else:
        run(a.root, a.output)
