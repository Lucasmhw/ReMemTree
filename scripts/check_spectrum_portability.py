"""Fresh local test inference against the sealed server spectrum predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
from rememtree.utils import save_json, sha256, environment
from predict_spectrum import run


def check(project, output):
    project, output = Path(project).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    root = project/'results/phase8'
    rows = []
    for ds in ('illness', 'weather_clean', 'etth1', 'exchange_rate', 'ecb_fx8', 'etth2'):
        checkpoint = root/'study/training'/ds/'stage3/seed_20261130/checkpoint.pt'
        server = root/'evaluation'/ds/'full/20261130/predictions.npz'
        destination = root/'local_predictions'/ds
        run(checkpoint, project/'snapshot_data', 'test', destination)
        with np.load(server) as a, np.load(destination/'predictions.npz') as b:
            np.testing.assert_allclose(a['truth'], b['truth'], rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(a['prediction'], b['prediction'], rtol=1e-6, atol=1e-7)
            for key in ('origin_dates', 'target_dates', 'label_mask'):
                if not np.array_equal(a[key], b[key]):
                    raise ValueError('Portability metadata differs: '+key)
            rows.append({'dataset': ds, 'forecast_vectors': len(a['prediction']),
                         'max_abs_difference': float(np.max(np.abs(a['prediction']-b['prediction']))),
                         'checkpoint_sha256': sha256(checkpoint), 'server_predictions_sha256': sha256(server),
                         'local_predictions_sha256': sha256(destination/'predictions.npz')})
    receipt = {'passed': True, 'scope': 'First predeclared seed; fresh Windows CPU test inference against sealed server results',
               'prediction_tolerance': {'rtol': 1e-6, 'atol': 1e-7}, 'checks': rows,
               'environment': environment(), 'source_sha256': sha256(__file__)}
    save_json(output, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--project', default='.')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    check(a.project, a.output)
