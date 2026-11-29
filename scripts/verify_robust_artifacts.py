"""Portable independent checks of source, all logs, pools, labels and metrics."""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from rememtree.context import scores
from rememtree.data import load_dataset, Scaler
from rememtree.sampling import temporal_pool
from rememtree.utils import save_json, sha256
from run_spectrum_study import read
from evaluate_spectrum_study import validate_run


def verify(project, data_root, output):
    project, data_root, output = Path(project).resolve(), Path(data_root), Path(output)
    if output.exists():
        raise FileExistsError(output)
    counts = {'training_runs': 0, 'evaluations': 0, 'forecast_vectors': 0, 'sample_pools': 0}
    identities = {}
    for phase, expected in ((6, 60), (7, 84)):
        directory = project/f'results/phase{phase}'
        plan = read(directory/'study/plan.json')
        identities[str(phase)] = {'training': sha256(directory/'study/plan.json'), 'evaluation': sha256(directory/'evaluation/plan.json')}
        for path, digest in plan['source_sha256'].items():
            if sha256(project/path) != digest:
                raise ValueError('Training source differs: '+path)
        completed = list((directory/'study/training').rglob('training_summary.json'))
        if len(completed) != expected:
            raise ValueError('Training coverage differs')
        for summary in completed:
            cfg = read(summary.parent/'config.json')
            result = validate_run(summary.parent, cfg)
            for path, digest in result['source_sha256'].items():
                if sha256(project/path) != digest:
                    raise ValueError('Run source differs')
            if phase == 7:
                pool = np.load(summary.parent/'training_origin_ids.npy')
                coverage = read(summary.parent/'sample_coverage.json')
                expected_pool = temporal_pool(coverage['origins'], cfg['sample_fraction'], cfg['sample_seed'])
                if not np.array_equal(pool, expected_pool) or sha256(summary.parent/'training_origin_ids.npy') != result['pool_sha256']:
                    raise ValueError('Sample pool differs')
                counts['sample_pools'] += 1
            counts['training_runs'] += 1
        evaluation = read(directory/'evaluation/plan.json')
        for entry in evaluation['entries']:
            checkpoint_key = entry['checkpoint'].split('/training/', 1)[1]
            checkpoint = directory/'study/training'/checkpoint_key
            if sha256(checkpoint) != entry['checkpoint_sha256']:
                raise ValueError('Selected checkpoint differs')
            payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
            cfg = payload['training_config']
            scaler = Scaler.from_dict(payload['data_manifest']['scaler'])
            segments, _, manifest = load_dataset(entry['dataset'], data_root, cfg['lookback'], cfg['horizon'],
                                                  cfg['context']['input_clip'], split=cfg['split'], scaler=scaler)
            if manifest['sha256'] != payload['data_manifest']['sha256']:
                raise ValueError('Dataset bytes differ')
            segment = segments['test']
            path = directory/'evaluation'/entry['output_key']
            record = read(path/'metrics.json')
            if record['entry'] != entry or record['predictions_sha256'] != sha256(path/'predictions.npz'):
                raise ValueError('Prediction identity differs')
            with np.load(path/'predictions.npz') as a:
                expected_truth = (segment.raw[cfg['horizon']:]-scaler.mean)/scaler.std
                np.testing.assert_allclose(a['truth'], expected_truth, rtol=0, atol=1e-12)
                np.testing.assert_array_equal(a['target_dates'], segment.dates[cfg['horizon']:].astype(str))
                np.testing.assert_array_equal(a['origin_dates'], segment.dates[:-cfg['horizon']].astype(str))
                np.testing.assert_array_equal(a['label_mask'], segment.label_mask[cfg['horizon']:])
                if scores(a['prediction'], a['truth']) != record['metrics'] or record['reload_max_abs_diff'] != 0.:
                    raise ValueError('Recomputed metric or reload differs')
                counts['forecast_vectors'] += len(a['prediction'])
            counts['evaluations'] += 1
    result = {'passed': True, **counts, 'plans': identities, 'scope': 'Independent read-only artifact arithmetic, source/pool checks and dataset-derived target/date checks'}
    save_json(output, result)
    print(result)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--project', default='.')
    p.add_argument('--data-root', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    verify(a.project, a.data_root, a.output)
