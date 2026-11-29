"""Separate pooled-reference trainer; unchanged Spectrum architecture and checkpoint format."""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from .context import ContextConfig, make_context_frame, scores
from .pooled_reference import fit_reference as fit_context_reference
from .data import load_dataset
from .spectrum import SpectrumConfig, SpectrumTree, prepare_features, predict_spectrum
from .train_context import physical_loss
from .train import validation_minimax_score, require_observed_heldout
from .utils import seed_everything, save_json, sha256, environment, CSVLogger
from .sampling import temporal_pool, sample_frame, coverage

SOURCE = ('src/rememtree/train_pooled_spectrum.py', 'src/rememtree/pooled_reference.py', 'src/rememtree/spectrum.py', 'src/rememtree/train_fidelity.py', 'src/rememtree/sampling.py', 'src/rememtree/context.py',
          'src/rememtree/train_context.py', 'src/rememtree/data.py', 'src/rememtree/tree.py',
          'src/rememtree/train.py', 'src/rememtree/utils.py')


def load_spectrum(path, device='cpu', double=False):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format_version') != 3 or payload.get('model_type') != 'rememtree_spectrum_full_retention':
        raise ValueError('Not a spectrum checkpoint')
    cfg = SpectrumConfig(**payload['model_config'])
    context = ContextConfig(**payload['context_config'])
    if payload['training_config']['context'] != context.to_dict() or cfg.base_radius != context.base_radius:
        raise ValueError('Checkpoint metadata differs')
    model = SpectrumTree(cfg)
    model.load_state_dict(payload['state_dict'], strict=True)
    if double:
        model.double()
    return model.to(device).eval(), payload


def train(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(output)
    save_json(output/'config.json', config)
    rngs = seed_everything(config['seed'], config.get('debug', True), config.get('threads', 1))
    context = ContextConfig(**config['context'])
    segments, scaler, data = load_dataset(config['dataset'], config['data_root'], config['lookback'], config['horizon'], context.input_clip)
    require_observed_heldout(segments['val'])
    frames = {s: make_context_frame(segments[s], scaler, context) for s in ('train', 'val')}
    pool = temporal_pool(len(frames['train'].x), config['sample_fraction'], config['sample_seed'])
    np.save(output/'training_origin_ids.npy', pool)
    save_json(output/'sample_coverage.json', {**coverage(frames['train'], pool),
              'sample_seed': config['sample_seed'], 'policy': 'one continuous block in each of eight temporal strata',
              'input_history': 'complete chronological prefix; only supervised training origins are sampled',
              'pool_sha256': sha256(output/'training_origin_ids.npy')})
    cfg = SpectrumConfig(data['p'], config['lookback'], width=config['width'], view=config['view'],
                         half_lives=config['half_lives'], dropout=config['dropout'], correction_radius=config['correction_radius'], base_radius=context.base_radius)
    device = config['device']
    model = SpectrumTree(cfg).to(device)
    spec = config['reference']
    before = time.perf_counter()
    # The original ridge objective is a sum over observations. Scaling lambda by
    # sampled/full origins preserves its approximate per-observation strength.
    sampled_spec = {**spec, 'ridge': spec['ridge']*len(pool)/len(frames['train'].x)}
    weight = fit_context_reference(sample_frame(frames['train'], pool), origin_ids=pool, **sampled_spec)
    with torch.no_grad():
        model.base_weight.copy_(torch.as_tensor(weight, dtype=torch.float32, device=device))
    reference_seconds = time.perf_counter() - before
    before = time.perf_counter()
    features = {s: prepare_features(f, cfg) for s, f in frames.items()}
    feature_seconds = time.perf_counter() - before
    cache_bytes = sum(a.nbytes for a in features.values())
    tensors = {s: {k: torch.as_tensor(v, device=device, dtype=torch.bool if k == 'mask' else torch.float32)
                        for k, v in {'x': f.x, 'features': features[s], 'offset': f.offset, 'scale': f.scale,
                                     'truth': f.truth, 'mask': f.label_mask}.items()} for s, f in frames.items()}
    train_data, val_data = tensors['train'], tensors['val']
    train_persistence = (segments['train'].raw[:-config['horizon']] - scaler.mean) / scaler.std
    normalizers = {k: max(v, 1e-12) for k, v in scores(train_persistence, frames['train'].truth, frames['train'].label_mask).items()}
    validation_minimax_score(0., 0., config['selection_normalizers'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    logger = CSVLogger(output/'train_log.csv', ['step', 'train_loss', 'train_mse', 'grad_norm', 'val_mse', 'val_mae', 'selection_score', 'seconds'])
    project = Path(__file__).resolve().parents[2]
    hashes = {f: sha256(project/f) for f in SOURCE}
    save_json(output/'environment.json', environment())
    save_json(output/'data_manifest.json', data)
    best, best_step, missing = math.inf, None, 0
    start = time.perf_counter()
    try:
        for step in range(config['steps'] + 1):
            row = {'step': step}
            if step:
                model.train()
                ids = torch.as_tensor(pool[rngs[1].integers(0, len(pool), size=config['batch_size'])], device=device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autograd.set_detect_anomaly(config.get('debug', True)):
                    local = model(train_data['x'][ids], train_data['features'][ids])
                    prediction = train_data['offset'][ids] + train_data['scale'][ids] * math.sqrt(cfg.p) * local
                    loss, mse = physical_loss(prediction, train_data['truth'][ids], train_data['mask'][ids], config['training_loss'], normalizers)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite loss')
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                    optimizer.step()
                row.update(train_loss=float(loss.detach().cpu()), train_mse=float(mse.detach().cpu()), grad_norm=float(norm.cpu()))
                missing += int((~train_data['mask'][ids]).sum().item())
            if step in (0, 1, config['steps']) or step % config['validate_every'] == 0:
                model.eval()
                values = []
                with torch.no_grad():
                    for a in range(0, len(frames['val'].x), 512):
                        local = model(val_data['x'][a:a+512], val_data['features'][a:a+512])
                        values.append(local.cpu().numpy())
                prediction = frames['val'].restore(np.concatenate(values).astype(np.float64))
                metrics = scores(prediction, frames['val'].truth)
                selection = validation_minimax_score(metrics['mse'], metrics['mae'], config['selection_normalizers'])
                row.update(val_mse=metrics['mse'], val_mae=metrics['mae'], selection_score=selection)
                if selection < best:
                    best, best_step = selection, step
                    payload = {'format_version': 3, 'model_type': 'rememtree_spectrum_full_retention',
                               'model_config': cfg.to_dict(), 'context_config': context.to_dict(),
                               'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                               'training_config': config, 'data_manifest': data, 'best_step': step,
                               'validation': metrics, 'best_val_selection_score': best,
                               'loss_normalizers': normalizers, 'source_sha256': hashes,
                               'optimizer_state_dict': optimizer.state_dict(), 'rng_torch': torch.random.get_rng_state(),
                               'rng_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                               'rng_numpy_json': json.dumps(rngs[1].bit_generator.state),
                               'environment': environment()}
                    payload['sampling'] = {'pool_sha256': sha256(output/'training_origin_ids.npy'),
                                           'reference_spec_used': sampled_spec, 'sample_count': len(pool)}
                    torch.save(payload, output/'checkpoint.pt.tmp')
                    (output/'checkpoint.pt.tmp').replace(output/'checkpoint.pt')
                print(json.dumps(row), flush=True)
            row['seconds'] = time.perf_counter() - start
            logger.write(row)
    finally:
        logger.close()
    first, payload = load_spectrum(output/'checkpoint.pt', double=True)
    second, _ = load_spectrum(output/'checkpoint.pt', double=True)
    a = predict_spectrum(first, frames['val'])
    b = predict_spectrum(second, frames['val'])
    if not np.array_equal(a, b):
        raise AssertionError('Fresh checkpoint reload mismatch')
    reproduced = scores(a, frames['val'].truth)
    # Selection uses the predeclared GPU/float32 implementation; deployment is CPU/float64.
    for metric in ('mse', 'mae'):
        if not np.isclose(reproduced[metric], payload['validation'][metric], rtol=2e-5, atol=2e-7):
            raise AssertionError('Saved validation metrics differ beyond precision tolerance')
    np.savez_compressed(output/'validation_predictions.npz', prediction=a, truth=frames['val'].truth,
                        reference=predict_spectrum(first, frames['val'], 'reference'))
    save_json(output/'reload_check.json', {'passed': True, 'max_abs_diff': 0., 'checkpoint_sha256': sha256(output/'checkpoint.pt'),
                                         'verified_on': 'validation; two fresh CPU float64 instances', 'reproduced_metrics': reproduced})
    save_json(output/'training_summary.json', {'best_step': best_step, 'best_val_selection_score': best,
              'validation': payload['validation'], 'deployment_validation': reproduced, 'total_steps': config['steps'],
              'training_seconds': time.perf_counter()-start, 'reference_fit_seconds': reference_seconds,
              'feature_cache_seconds': feature_seconds, 'feature_cache_bytes': cache_bytes,
              'parameters': sum(v.numel() for v in model.parameters()), 'sampled_missing_targets': missing,
              'checkpoint_sha256': sha256(output/'checkpoint.pt'), 'source_sha256': hashes, 'test_predictions': False,
              'sample_count': len(pool), 'sample_fraction': config['sample_fraction'], 'reference_spec_used': sampled_spec,
              'pool_sha256': sha256(output/'training_origin_ids.npy')})
    return output/'checkpoint.pt'


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    train(json.loads(Path(a.config).read_text()), a.output)
