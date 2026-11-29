"""Reload the first prespecified own seed locally and compare every test prediction."""
import argparse
from pathlib import Path
import numpy as np
from rememtree.utils import save_json, sha256, environment
from predict_spectrum import run


def check(project, data_root, output):
    project, data_root, output = map(lambda p: Path(p).resolve(), (project, data_root, output))
    if output.exists(): raise FileExistsError(output)
    phase = project/'results/phase9'
    checkpoint = phase/'study/training/own/stage3/seed_20261130/checkpoint.pt'
    server = phase/'evaluation/own/full/20261130/predictions.npz'
    destination = phase/'local_prediction_seed_20261130'
    run(checkpoint, data_root, 'test', destination)
    with np.load(server) as a, np.load(destination/'predictions.npz') as b:
        if a['prediction'].shape != (10508, 137): raise ValueError('Complete Solar test required')
        np.testing.assert_allclose(a['truth'], b['truth'], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(a['prediction'], b['prediction'], rtol=1e-6, atol=1e-7)
        for key in ('origin_dates', 'target_dates', 'label_mask'):
            np.testing.assert_array_equal(a[key], b[key])
        result = dict(passed=True, dataset='solar_energy', seed=20261130, forecast_vectors=10508, channels=137,
            max_abs_difference=float(np.max(np.abs(a['prediction']-b['prediction']))),
            tolerance=dict(rtol=1e-6, atol=1e-7), checkpoint_sha256=sha256(checkpoint),
            server_predictions_sha256=sha256(server), local_predictions_sha256=sha256(destination/'predictions.npz'),
            environment=environment(), source_sha256=sha256(__file__),
            scope='First prespecified own seed, complete fresh local test inference; not a new training run')
    save_json(output, result); print(result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); p.add_argument('--data-root', required=True)
    p.add_argument('--output', required=True); a = p.parse_args(); check(a.project, a.data_root, a.output)
