"""Fixed-rule persistence and memory diagnostics after the primary test is sealed."""
import argparse
from pathlib import Path
import numpy as np
from rememtree.context import scores
from rememtree.data import load_dataset
from rememtree.utils import save_json, sha256
from run_exchange_pooling import read


def run(project, data_root):
    project = Path(project); phase = project/'results/phase10'; output = phase/'reference_diagnostics.json'
    if output.exists(): raise FileExistsError(output)
    if not read(phase/'independent_verification.json')['passed']: raise ValueError('Verified primary results required')
    segments, scaler, info = load_dataset('exchange_rate', data_root, 64, 4, 1000.)
    actual = (segments['test'].raw[4:]-scaler.mean)/scaler.std
    prediction = (segments['test'].raw[:-4]-scaler.mean)/scaler.std
    path = phase/'persistence_raw.npz'
    np.savez_compressed(path, prediction=prediction, truth=actual,
        origin_dates=segments['test'].dates[:-4].astype(str), target_dates=segments['test'].dates[4:].astype(str))
    with np.load(phase/'evaluation/Spectrum-pooled/reference/20261130/predictions.npz') as a:
        np.testing.assert_allclose(a['truth'], actual, rtol=1e-12, atol=1e-14)
        difference = float(np.max(np.abs(a['prediction']-prediction)))
    save_json(output, dict(passed=True, fixed_rule='Repeat the last unclipped observed vector; no fitting or seed selection',
        role='Supplementary fixed-rule diagnostic; does not alter the frozen primary test or checkpoint choices',
        persistence_metrics=scores(prediction, actual), prediction_sha256=sha256(path),
        reference_vs_persistence_max_abs_difference=difference, data_sha256=info['sha256'],
        origin_count=len(actual), channels=actual.shape[1], source_sha256=sha256(__file__)))
    print(read(output))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--project', default='.'); p.add_argument('--data-root', required=True)
    a = p.parse_args(); run(a.project, a.data_root)
