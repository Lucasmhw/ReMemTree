"""Keep references/encoders fixed; select refitted heads using validation only."""
import argparse
import copy
import hashlib
import itertools
from pathlib import Path
import numpy as np
import torch
from rememtree.context import ContextConfig, make_context_frame, scores
from rememtree.data import load_dataset, Scaler
from rememtree.readout_refit import encoded, physical_design, install, prediction
from rememtree.robust_readout import prepare, solve
from rememtree.spectrum import predict_spectrum
from rememtree.train_spectrum import load_spectrum
from rememtree.train_fidelity import SOURCE
from rememtree.utils import save_json, sha256, seed_everything, environment
from run_solar_study import read, immutable

PROJECT = Path(__file__).resolve().parents[1]
SEEDS = (20261130, 20261201, 20261202)
CODE = (*SOURCE, 'src/rememtree/train_spectrum.py', 'src/rememtree/readout_refit.py',
        'src/rememtree/robust_readout.py', 'scripts/refit_exchange_robust.py', 'docs/EXCHANGE_ROBUST_READOUT_PROTOCOL.md')


def plan(root, parent):
    root, parent = Path(root).resolve(), Path(parent).resolve()
    if root.exists(): raise FileExistsError(root)
    selected = read(parent/'selections/own.json')['selected']
    if [r['seed'] for r in selected] != list(SEEDS): raise ValueError('All three parent seeds required')
    parents = []
    for row in selected:
        path = parent/'training'/row['key']/'checkpoint.pt'
        if sha256(path) != row['summary']['checkpoint_sha256']: raise ValueError('Parent changed')
        control = PROJECT/'results/phase11/study/selected'/f"seed_{row['seed']}"/'checkpoint.pt'
        parents.append(dict(seed=row['seed'], checkpoint=str(path), checkpoint_sha256=sha256(path), control_checkpoint=str(control), control_sha256=sha256(control)))
    candidates = [dict(kind='reference_control'), dict(kind='unchanged_parent'), dict(kind='squared_readout_control')]
    candidates += [dict(kind='robust_refit', structure=structure, recency_half_life=half,
        absolute_weight=absolute, smooth_fraction=smooth, ridge=ridge, gain=gain)
        for structure, half, absolute, smooth, ridge, gain in itertools.product(('shared', 'directional'), (None, 512.),
            (.5, 1.), (.1, .5), (.1, 1., 10.), (.1, .3, 1.))]
    value = dict(study='fixed_reference_encoder_robust_readout_v1', parents=parents, candidates=candidates,
        source_sha256={p: sha256(PROJECT/p) for p in CODE}, expected_candidates=147, seeds=list(SEEDS), test_predictions=False,
        fixed='All reference, encoder, normalization, memory-update and tree parameters; only head/bias can change',
        selection='Candidates must improve both three-seed mean validation metrics against fixed reference. Minimize overall minimax ratio plus 0.5*positive excess of the worse validation-half ratio over one, plus 0.1*sample SD of two chronological validation-half minimax ratios; ties by candidate ID. Zero correction remains fallback.',
        scope='Continued development on an already-observed historical test; no independent confirmation claim')
    immutable(root/'plan.json', value); print({'candidates': len(candidates), 'plan_sha256': sha256(root/'plan.json')})


def verify(root):
    p = read(Path(root)/'plan.json')
    for name, expected in p['source_sha256'].items():
        if sha256(PROJECT/name) != expected: raise ValueError('Frozen source changed: '+name)
    for parent in p['parents']:
        if sha256(parent['checkpoint']) != parent['checkpoint_sha256']: raise ValueError('Parent changed')
        if sha256(parent['control_checkpoint']) != parent['control_sha256']: raise ValueError('Control changed')
    return p


def run(root):
    root = Path(root).resolve(); plan = verify(root)
    if (root/'candidate_rows.json').exists(): raise FileExistsError('Prior fitting preserved')
    seed_everything(17, True, 1); per_seed = []; reference_fingerprint = None; frames_by_seed = {}
    for parent in plan['parents']:
        seed = parent['seed']; model, payload = load_spectrum(parent['checkpoint'], double=True)
        cfg = payload['training_config']; scaler = Scaler.from_dict(payload['data_manifest']['scaler'])
        segments, _, info = load_dataset('exchange_rate', cfg['data_root'], cfg['lookback'], 4, cfg['context']['input_clip'], scaler=scaler)
        if info['sha256'] != payload['data_manifest']['sha256']: raise ValueError('Data changed')
        frames = {name: make_context_frame(segments[name], scaler, ContextConfig(**cfg['context'])) for name in ('train', 'val')}
        features = {name: encoded(model, frame) for name, frame in frames.items()}
        reference = {name: predict_spectrum(model, frame, 'reference') for name, frame in frames.items()}
        fingerprint = hashlib.sha256(model.base_weight.detach().numpy().tobytes()).hexdigest()
        if reference_fingerprint is None: reference_fingerprint = fingerprint
        elif reference_fingerprint != fingerprint: raise ValueError('The reference must be identical across seeds')
        original = np.column_stack([model.head.detach().numpy(), model.bias.detach().numpy()])
        control = torch.load(parent['control_checkpoint'], map_location='cpu', weights_only=True)['state_dict']
        control = np.column_stack([control['head'].numpy(), control['bias'].numpy()])
        reference_metric = scores(reference['val'], frames['val'].truth)
        split = len(reference['val'])//2; intervals = [(0, split), (split, len(reference['val']))]
        ref_blocks = [scores(reference['val'][a:b], frames['val'].truth[a:b]) for a, b in intervals]
        systems = {}; fits = {}; seed_rows = []
        for candidate, spec in enumerate(plan['candidates']):
            certificate = None
            if spec['kind'] == 'reference_control': installed = install(model, np.zeros_like(original), 'directional', 1.); residual = 0.
            elif spec['kind'] == 'unchanged_parent': installed = install(model, original, 'directional', 1.); residual = 0.
            elif spec['kind'] == 'squared_readout_control': installed = install(model, control, 'directional', 1.); residual = 0.
            else:
                key = spec['structure'], spec['recency_half_life']
                if key not in systems:
                    design = physical_design(model, frames['train'], features['train'], spec['structure'])
                    systems[key] = prepare(design, frames['train'].truth-reference['train'], spec['recency_half_life'], model.cfg.p)
                fit_key = (*key, spec['absolute_weight'], spec['smooth_fraction'], spec['ridge'])
                if fit_key not in fits:
                    fits[fit_key] = solve(systems[key], spec['ridge'], spec['absolute_weight'], spec['smooth_fraction'])
                    print({'seed': seed, 'solved_surrogates': len(fits), 'iterations': fits[fit_key][1]['iterations']}, flush=True)
                theta, certificate = fits[fit_key]; residual = certificate['gradient_norm']
                installed = install(model, theta, spec['structure'], spec['gain'])
            predicted = prediction(model, frames['val'], features['val'])
            metric = scores(predicted, frames['val'].truth)
            blocks = [scores(predicted[a:b], frames['val'].truth[a:b]) for a, b in intervals]
            destination = root/'fits'/f'seed_{seed}'/f'candidate_{candidate:03d}.npz'; destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists(): raise FileExistsError(destination)
            np.savez_compressed(destination, fitted_theta=theta if certificate else np.empty(0), head=installed[:, :-1], bias=installed[:, -1], prediction=predicted, truth=frames['val'].truth)
            seed_rows.append(dict(candidate=candidate, seed=seed, metrics=metric, blocks=blocks,
                reference_metrics=reference_metric, reference_blocks=ref_blocks, surrogate_certificate=certificate, ridge_stationarity_error=residual,
                artifact_sha256=sha256(destination)))
        per_seed.extend(seed_rows); immutable(root/f'seed_{seed}_summary.json', dict(rows=seed_rows, environment=environment()))
        frames_by_seed[seed] = frames['val']
        print({'completed_seed': seed, 'candidates': len(seed_rows)}, flush=True)
    rows = []
    for candidate, spec in enumerate(plan['candidates']):
        selected = [r for r in per_seed if r['candidate'] == candidate]
        mean = {key: float(np.mean([r['metrics'][key] for r in selected])) for key in ('mse', 'mae')}
        ref = selected[0]['reference_metrics']; ratio = max(mean[k]/ref[k] for k in mean)
        block_ratios = [max(np.mean([r['blocks'][i][k] for r in selected])/selected[0]['reference_blocks'][i][k] for k in mean) for i in range(2)]
        value = float(ratio+.5*max(0., max(block_ratios)-1.)+.1*np.std(block_ratios, ddof=1))
        rows.append(dict(candidate=candidate, config=spec, mean_validation=mean, reference_validation=ref,
            validation_half_ratios=block_ratios, score=value, both_validation_lower=all(mean[k] < ref[k]-1e-12 for k in mean)))
    eligible = [r for r in rows if r['candidate'] == 0 or r['both_validation_lower']]
    best = min(eligible, key=lambda r: (r['score'], r['candidate']))
    immutable(root/'candidate_rows.json', dict(rows=rows, selected=best, test_predictions=False))
    saved = []
    for parent in plan['parents']:
        seed = parent['seed']; payload = torch.load(parent['checkpoint'], map_location='cpu', weights_only=True)
        with np.load(root/'fits'/f'seed_{seed}'/f"candidate_{best['candidate']:03d}.npz") as a:
            wanted = a['prediction'].copy(); head, bias = a['head'].copy(), a['bias'].copy()
        payload = copy.deepcopy(payload)
        payload['state_dict']['head'] = torch.as_tensor(head); payload['state_dict']['bias'] = torch.as_tensor(bias)
        payload['parent_training_config'] = payload['training_config'].copy()
        payload['training_config'] = {**payload['training_config'], 'readout_refit': best['config'], 'parent_checkpoint_sha256': parent['checkpoint_sha256']}
        payload['parent_best_step'] = payload.pop('best_step'); payload.pop('optimizer_state_dict', None)
        payload['readout_refit'] = dict(candidate=best['candidate'], config=best['config'], parent_checkpoint_sha256=parent['checkpoint_sha256'], source_sha256=plan['source_sha256'])
        destination = root/'selected'/f'seed_{seed}'; destination.mkdir(parents=True)
        checkpoint = destination/'checkpoint.pt'; torch.save(payload, checkpoint)
        first, _ = load_spectrum(checkpoint, double=True); fresh, _ = load_spectrum(checkpoint, double=True)
        a = predict_spectrum(first, frames_by_seed[seed]); b = predict_spectrum(fresh, frames_by_seed[seed])
        if not np.array_equal(a, b): raise ValueError('Fresh selected reload differs')
        np.testing.assert_allclose(a, wanted, rtol=1e-12, atol=1e-14)
        save_json(destination/'reload_check.json', dict(passed=True, max_abs_diff=0., cached_validation_max_abs_difference=float(np.max(np.abs(a-wanted))), checkpoint_sha256=sha256(checkpoint)))
        saved.append(dict(seed=seed, checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint), config=payload['training_config'], validation=scores(a, frames_by_seed[seed].truth)))
    immutable(root/'complete.json', dict(passed=True, candidate_count=147, seed_candidate_fits=len(per_seed), winner=best,
        selected=saved, reference_weight_sha256=reference_fingerprint, plan_sha256=sha256(root/'plan.json'), test_predictions=False))
    print({'winner': best, 'seed_candidates': len(per_seed)}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['plan', 'run', 'verify']); p.add_argument('--root', required=True)
    p.add_argument('--parent'); a = p.parse_args()
    if a.action == 'plan': plan(a.root, a.parent)
    elif a.action == 'run': run(a.root)
    else: verify(a.root)
