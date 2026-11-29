"""Fresh local inference for the first selected Exchange seed, using saved weights."""
import argparse
from pathlib import Path
import numpy as np
from rememtree.utils import save_json, sha256, environment
from run_exchange_pooling import read
from predict_spectrum import run


def check(project, data_root, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    if output.exists(): raise FileExistsError(output)
    phase = project/'results/phase10'; first = read(phase/'study/selections/own.json')['selected'][0]
    if first['seed'] != 20261130: raise ValueError('First prespecified seed required')
    checkpoint = phase/'study/training'/first['key']/'checkpoint.pt'
    server = phase/'evaluation/Spectrum-pooled/full/20261130/predictions.npz'
    destination = phase/'local_prediction_seed_20261130'; run(checkpoint, data_root, 'test', destination)
    with np.load(server) as a, np.load(destination/'predictions.npz') as b:
        if a['prediction'].shape != (1514, 8): raise ValueError('Complete Exchange test required')
        np.testing.assert_allclose(a['truth'], b['truth'], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(a['prediction'], b['prediction'], rtol=1e-6, atol=1e-7)
        for key in ('origin_dates', 'target_dates', 'label_mask'): np.testing.assert_array_equal(a[key], b[key])
        result = dict(passed=True, dataset='exchange_rate', seed=20261130, forecast_vectors=1514, channels=8,
            max_abs_difference=float(np.max(np.abs(a['prediction']-b['prediction']))), tolerance=dict(rtol=1e-6, atol=1e-7),
            checkpoint_sha256=sha256(checkpoint), server_predictions_sha256=sha256(server),
            local_predictions_sha256=sha256(destination/'predictions.npz'), environment=environment(), source_sha256=sha256(__file__))
    save_json(output, result); print(result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); p.add_argument('--data-root', required=True)
    p.add_argument('--output', required=True); a = p.parse_args(); check(a.project, a.data_root, a.output)
