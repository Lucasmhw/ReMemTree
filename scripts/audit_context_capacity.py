"""Read-only phase-five train/validation diagnosis; never predicts a test split."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from rememtree.context import ContextConfig, make_context_frame, scores
from rememtree.data import load_dataset
from rememtree.train_context import checkpoint_load_context, predict_context
from rememtree.utils import save_json, sha256


def run(previous, data, output):
    previous, output = Path(previous), Path(output)
    if output.exists():
        raise FileExistsError(output)
    rows = []
    for ds in ('illness', 'weather_clean', 'etth1', 'exchange_rate'):
        selection = json.loads((previous / 'results/phase5/study/selection' / f'own_{ds}.json').read_text())
        chosen = selection['selected'][0]
        checkpoint = previous / 'results/phase5/study/training' / chosen['key'] / 'checkpoint.pt'
        model, payload = checkpoint_load_context(checkpoint)
        frozen = model.export_numpy()
        cfg = payload['training_config']
        context = ContextConfig(**cfg['context'])
        segments, scaler, info = load_dataset(ds, data, cfg['lookback'], cfg['horizon'], cfg['clip'])
        opnorm = float(np.linalg.norm(frozen.A_s, 2))
        alpha = frozen.alpha
        rho = 1 - alpha * (1 - opnorm)
        row = {'dataset': ds, 'checkpoint_sha256': sha256(checkpoint), 'lookback': cfg['lookback'],
               'state_matrix_spectral_norm': opnorm, 'alpha': alpha.tolist(),
               'actual_matrix_contraction_upper': rho.tolist(),
               'state_difference_half_life_upper': (np.log(.5) / np.log(rho)).tolist(),
               'splits': {}}
        for name in ('train', 'val'):
            frame = make_context_frame(segments[name], scaler, context)
            f = frozen.encode(frame.x)
            raw_base = frame.x @ frozen.base_weight[:, :-1].T + frozen.base_weight[:, -1]
            details = {'origins': len(frame.x), 'feature_clip_fraction': float(np.mean(np.abs(frame.x) >= (6-1e-8)/math.sqrt(model.cfg.input_dim))),
                       'base_projection_fraction': float(np.mean(np.linalg.norm(raw_base, axis=1) > context.base_radius)),
                       'encoder_saturation_fraction': float(np.mean(np.abs(f) > .95)),
                       'encoder_std': float(np.std(f, axis=0).mean())}
            if name == 'val':
                predictions = {variant: predict_context(frozen, frame, variant) for variant in ('full', 'reference', 'stateless')}
                details['metrics'] = {v: scores(a, frame.truth) for v, a in predictions.items()}
                state = np.zeros((frozen.tree.N, frozen.cfg.state_dim))
                states = []
                for ft in f:
                    state = frozen.update(state, ft)
                    states.append(state.copy())
                states = np.asarray(states)
                centered = states - states.mean(axis=0, keepdims=True)
                # Compare node dynamics, removing each node's static bias.
                flat = centered.transpose(1, 0, 2).reshape(frozen.tree.N, -1)
                norms = np.linalg.norm(flat, axis=1)
                correlation = (flat @ flat.T) / np.maximum(norms[:, None]*norms[None, :], 1e-20)
                details['centered_node_dynamics_cosine_mean'] = float(correlation[np.triu_indices(frozen.tree.N, 1)].mean())
                details['blocks'] = []
                for ids in np.array_split(np.arange(len(frame.x)), 4):
                    details['blocks'].append({v: scores(a[ids], frame.truth[ids]) for v, a in predictions.items()})
            row['splits'][name] = details
        rows.append(row)
    save_json(output, {'scope': 'train and validation only; historical test outcomes did motivate this development round', 'rows': rows})
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--previous', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    run(a.previous, a.data_root, a.output)
