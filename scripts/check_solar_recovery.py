"""Validation-only exact-decay and forecast-bound examples for Solar winners."""
import argparse
import math
from pathlib import Path
import numpy as np
import torch
from rememtree.context import ContextConfig, make_context_frame
from rememtree.data import load_dataset, Scaler
from rememtree.spectrum import ema_states
from rememtree.train_spectrum import load_spectrum
from rememtree.utils import save_json, sha256, seed_everything
from check_spectrum_recovery import node_features
from run_solar_study import read, verify


def run(root, output):
    root, output = Path(root), Path(output)
    if output.exists(): raise FileExistsError(output)
    verify(root); selected = read(root/'selections/own.json')['selected']; rows = []
    seed_everything(17, True, 1)
    for chosen in selected:
        checkpoint = root/'training'/chosen['key']/'checkpoint.pt'
        model, payload = load_spectrum(checkpoint, double=True)
        cfg = payload['training_config']; scaler = Scaler.from_dict(payload['data_manifest']['scaler'])
        segments, _, info = load_dataset('solar_energy', cfg['data_root'], cfg['lookback'], 4, 1000., scaler=scaler)
        if info['sha256'] != payload['data_manifest']['sha256']: raise ValueError('Data changed')
        frame = make_context_frame(segments['val'], scaler, ContextConfig(**cfg['context']))
        window = frame.x.reshape(-1, model.cfg.lookback, model.cfg.p)*math.sqrt(model.cfg.p*model.cfg.lookback)
        drivers = np.clip(frame.offset+frame.scale*window[:, 0], -1000, 1000)
        states = ema_states(drivers, model.cfg.half_lives); rho = np.exp2(-1/np.asarray(model.cfg.half_lives))
        first = model.encoder[0].weight.detach().numpy(); second = model.encoder[3].weight.detach().numpy()
        factor = model.cfg.correction_radius*np.linalg.norm(model.head.detach().numpy(), axis=-1).max()*1.25**2
        factor *= np.linalg.norm(first, 2)*np.linalg.norm(second, 2)
        for t in np.linspace(0, len(frame.x)-1, 9, dtype=int):
            x = torch.tensor(frame.x[t:t+1])
            full_features = node_features(window[t], states[t], frame.offset[t], frame.scale[t], model)
            with torch.no_grad(): full = model(x, torch.tensor(full_features[None])).numpy()[0]
            for length in (1, 4, 16, 64, 256):
                start = max(0, t+1-length)
                replayed = ema_states(drivers[start:t+1], model.cfg.half_lives)[-1]
                exact = np.zeros_like(replayed) if start == 0 else states[start-1]*rho**(t-start+1)
                identity_error = float(np.max(np.abs(states[t]-replayed-exact)))
                features = node_features(window[t], replayed, frame.offset[t], frame.scale[t], model)
                with torch.no_grad(): replay = model(x, torch.tensor(features[None])).numpy()[0]
                error = float(np.linalg.norm(frame.scale[t]*math.sqrt(model.cfg.p)*(full-replay)))
                bound = float(factor*np.max(frame.scale[t])/np.min(frame.scale[t])*np.linalg.norm(exact))
                if identity_error > 1e-11 or error > bound+1e-10: raise AssertionError('Recovery check failed')
                rows.append(dict(seed=chosen['seed'], origin=int(t), suffix=length, memory_identity_error=identity_error,
                                 forecast_difference_norm=error, forecast_bound=bound, checkpoint_sha256=sha256(checkpoint)))
    if len(rows) != 135: raise ValueError('Recovery coverage differs')
    save_json(output, {'passed': True, 'checks': len(rows), 'rows': rows, 'test_predictions': False,
                       'source_sha256': sha256(__file__), 'helper_sha256': sha256(Path(__file__).with_name('check_spectrum_recovery.py')),
                       'scope': 'Float64 mathematical examples on validation inputs; not a new system theorem or accuracy guarantee'})
    print({'passed': True, 'checks': len(rows)})


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', required=True); p.add_argument('--output', required=True)
    a = p.parse_args(); run(a.root, a.output)
