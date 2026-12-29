"""Reload a saved spectrum/fidelity checkpoint for a complete held-out split."""
import argparse
from pathlib import Path
import numpy as np
from rememtree.context import ContextConfig, make_context_frame, scores
from rememtree.data import load_dataset, Scaler
from rememtree.spectrum import predict_spectrum
from rememtree.train_spectrum import load_spectrum
from rememtree.utils import seed_everything, save_json, sha256


def run(checkpoint, data_root, split, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    seed_everything(17, True, 1)
    model, payload = load_spectrum(checkpoint, double=True)
    cfg = payload['training_config']
    scaler = Scaler.from_dict(payload['data_manifest']['scaler'])
    segments, _, manifest = load_dataset(cfg['dataset'], data_root, cfg['lookback'], cfg['horizon'],
                                          cfg['context']['input_clip'], split=cfg['split'], scaler=scaler)
    for key in ('sha256', 'columns', 'boundaries', 'lookback', 'horizon', 'scaler'):
        if manifest[key] != payload['data_manifest'][key]:
            raise ValueError('Dataset differs from saved checkpoint: '+key)
    frame = make_context_frame(segments[split], scaler, ContextConfig(**payload['context_config']))
    prediction = predict_spectrum(model, frame)
    fresh, _ = load_spectrum(checkpoint, double=True)
    again = predict_spectrum(fresh, frame)
    if not np.array_equal(prediction, again):
        raise AssertionError('Fresh reload differs')
    output.mkdir(parents=True)
    np.savez_compressed(output/'predictions.npz', prediction=prediction, truth=frame.truth,
                        raw_prediction=prediction*scaler.std+scaler.mean, label_mask=frame.label_mask,
                        origin_dates=segments[split].dates[:-cfg['horizon']].astype(str),
                        target_dates=segments[split].dates[cfg['horizon']:].astype(str))
    result = {'metrics': scores(prediction, frame.truth, frame.label_mask), 'checkpoint_sha256': sha256(checkpoint),
              'predictions_sha256': sha256(output/'predictions.npz'), 'reload_max_abs_diff': 0., 'split': split}
    save_json(output/'metrics.json', result)
    print(result)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--split', choices=['val', 'test'], default='test')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    run(a.checkpoint, a.data_root, a.split, a.output)
