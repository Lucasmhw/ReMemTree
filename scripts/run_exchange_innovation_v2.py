"""Frozen-reference delayed-feedback search, with all choices retained."""
import argparse
import copy
import itertools
from pathlib import Path
import numpy as np
import torch
from rememtree.context import ContextConfig, make_context_frame, scores
from rememtree.data import load_dataset, Scaler
from rememtree.innovation import features, prediction, load, forecast
from rememtree.readout_refit import physical_design
from rememtree.robust_readout import prepare, solve
from rememtree.train_spectrum import load_spectrum
from rememtree.utils import sha256, environment, seed_everything
from run_solar_study import read, immutable

PROJECT = Path(__file__).resolve().parents[1]
SEEDS = (20261130, 20261201, 20261202)
HALVES = ([1., 4., 16., 64.], [4., 16., 64., 256.])


def plan(root):
    root = Path(root).resolve()
    if root.exists(): raise FileExistsError(root)
    previous = read(PROJECT/'results/phase12/study/plan.json')
    parents = []
    for parent in previous['parents']:
        controls = [dict(checkpoint=parent['checkpoint'], checkpoint_sha256=parent['checkpoint_sha256'])]
        for phase in (11, 12):
            path = PROJECT/f'results/phase{phase}/study/selected'/f"seed_{parent['seed']}"/'checkpoint.pt'
            controls.append(dict(checkpoint=str(path), checkpoint_sha256=sha256(path)))
        parents.append(dict(seed=parent['seed'], controls=controls))
    candidates = [dict(kind=kind, half_lives=HALVES[0]) for kind in ('reference', 'phase10', 'phase11', 'phase12')]
    candidates += [dict(kind='innovation_refit', half_lives=halves, recency_half_life=half,
        absolute_weight=absolute, smooth_fraction=.5, ridge=ridge, gain=gain)
        for halves, half, absolute, ridge, gain in itertools.product(HALVES, (None, 512.), (0., 1.), (.1, 1., 10.), (.1, .3, 1.))]
    if len(candidates) != 76 or [p['seed'] for p in parents] != list(SEEDS): raise ValueError('Grid/seed coverage differs')
    sources = previous['source_sha256'].copy()
    for name in ('src/rememtree/innovation.py', 'scripts/run_exchange_innovation_v2.py', 'docs/EXCHANGE_INNOVATION_PROTOCOL.md'):
        sources[name] = sha256(PROJECT/name)
    immutable(root/'plan.json', dict(study='frozen_reference_delayed_innovation_v2_safe_metadata', parents=parents, candidates=candidates,
        source_sha256=sources, seeds=list(SEEDS), driver_bound=4., expected_candidates=76,
        selection='Both validation means below fixed reference; minimize overall minimax +0.5*positive worst-half excess +0.1*half-ratio SD; tie by ID; zero fallback',
        test_predictions=False, scope='Continued development on the previously observed historical test'))
    print(dict(candidates=len(candidates), plan_sha256=sha256(root/'plan.json')))


def verify(root):
    plan = read(Path(root)/'plan.json')
    for name, expected in plan['source_sha256'].items():
        if sha256(PROJECT/name) != expected: raise ValueError('Frozen source changed: '+name)
    for parent in plan['parents']:
        for control in parent['controls']:
            if sha256(control['checkpoint']) != control['checkpoint_sha256']: raise ValueError('Parent/control changed')
    return plan


def aggregate(plan, per_seed):
    rows = []
    for candidate, spec in enumerate(plan['candidates']):
        group = [r for r in per_seed if r['candidate'] == candidate]
        if len(group) != 3: raise ValueError('All seeds required')
        mean = {k: float(np.mean([r['metrics'][k] for r in group])) for k in ('mse', 'mae')}
        ref = group[0]['reference_metrics']
        ratios = [max(np.mean([r['blocks'][i][k] for r in group])/group[0]['reference_blocks'][i][k] for k in mean) for i in range(2)]
        score = float(max(mean[k]/ref[k] for k in mean)+.5*max(0., max(ratios)-1.)+.1*np.std(ratios, ddof=1))
        rows.append(dict(candidate=candidate, config=spec, mean_validation=mean, reference_validation=ref,
            validation_half_ratios=[float(v) for v in ratios], score=score, both_validation_lower=all(mean[k]<ref[k]-1e-12 for k in mean)))
    winner = min((r for r in rows if r['candidate']==0 or r['both_validation_lower']), key=lambda r: (r['score'], r['candidate']))
    return rows, winner


def run(root):
    root = Path(root).resolve(); plan = verify(root); seed_everything(17, True, 1)
    if (root/'candidate_rows.json').exists(): raise FileExistsError('Prior results preserved')
    all_rows = []
    for parent in plan['parents']:
        seed = parent['seed']; model, payload = load_spectrum(parent['controls'][0]['checkpoint'], double=True)
        cfg = payload['training_config']; scaler = Scaler.from_dict(payload['data_manifest']['scaler'])
        segments, _, info = load_dataset('exchange_rate', cfg['data_root'], 64, 4, 1000., scaler=scaler)
        if info['sha256'] != payload['data_manifest']['sha256']: raise ValueError('Data changed')
        frames = {s: make_context_frame(segments[s], scaler, ContextConfig(**cfg['context'])) for s in ('train', 'val')}
        observed = {s: (segments[s].raw[:len(frames[s].x)]-scaler.mean)/scaler.std for s in frames}
        cache, references = {}, {}
        for halves in HALVES:
            for split in frames:
                h, reference = features(model, frames[split], observed[split], halves)
                cache[tuple(halves), split] = h; references[split] = reference
        middle = len(frames['val'].x)//2; intervals = ((0, middle), (middle, len(frames['val'].x)))
        ref_metric = scores(references['val'], frames['val'].truth)
        ref_blocks = [scores(references['val'][a:b], frames['val'].truth[a:b]) for a, b in intervals]
        controls = []
        for control in parent['controls']:
            p = torch.load(control['checkpoint'], map_location='cpu', weights_only=True)
            controls.append(np.column_stack((p['state_dict']['head'].numpy(), np.zeros((model.cfg.p, 4)), p['state_dict']['bias'].numpy())).astype(np.float32))
        systems, fits, seed_rows = {}, {}, []
        for candidate, spec in enumerate(plan['candidates']):
            h = tuple(spec['half_lives']); certificate = None; theta = np.empty(0)
            if candidate == 0: weight = np.zeros_like(controls[0])
            elif candidate < 4: weight = controls[candidate-1]
            else:
                key = h, spec['recency_half_life']
                if key not in systems:
                    design = physical_design(model, frames['train'], cache[h, 'train'], 'directional')
                    systems[key] = prepare(design, frames['train'].truth-references['train'], spec['recency_half_life'], model.cfg.p)
                fit_key = (*key, spec['absolute_weight'], spec['ridge'])
                if fit_key not in fits:
                    fits[fit_key] = solve(systems[key], spec['ridge'], spec['absolute_weight'], spec['smooth_fraction'])
                    print(dict(seed=seed, completed_surrogates=len(fits)), flush=True)
                theta, certificate = fits[fit_key]
                weight = np.asarray(theta.reshape(model.cfg.p, -1)*spec['gain'], dtype=np.float32)
            predicted = prediction(model, frames['val'], cache[h, 'val'], weight)
            path = root/'fits'/f'seed_{seed}'/f'candidate_{candidate:03d}.npz'; path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists(): raise FileExistsError(path)
            np.savez_compressed(path, weight=weight, fitted_theta=theta, prediction=predicted, truth=frames['val'].truth)
            seed_rows.append(dict(candidate=candidate, seed=seed, metrics=scores(predicted, frames['val'].truth),
                blocks=[scores(predicted[a:b], frames['val'].truth[a:b]) for a, b in intervals], reference_metrics=ref_metric,
                reference_blocks=ref_blocks, surrogate_certificate=certificate, artifact_sha256=sha256(path)))
        immutable(root/f'seed_{seed}_summary.json', dict(rows=seed_rows, environment=environment()))
        all_rows.extend(seed_rows)
    rows, winner = aggregate(plan, all_rows)
    immutable(root/'candidate_rows.json', dict(rows=rows, selected=winner, test_predictions=False))
    selected = []
    for parent in plan['parents']:
        seed = parent['seed']; raw = torch.load(parent['controls'][0]['checkpoint'], map_location='cpu', weights_only=True)
        with np.load(root/'fits'/f'seed_{seed}'/f"candidate_{winner['candidate']:03d}.npz") as a:
            weight, wanted, wanted_truth = a['weight'].copy(), a['prediction'].copy(), a['truth'].copy()
        raw = copy.deepcopy(raw); raw.pop('optimizer_state_dict', None)
        payload = dict(format_version=4, model_type='rememtree_spectrum_delayed_innovation', parent_model=raw,
            parent_checkpoint_sha256=parent['controls'][0]['checkpoint_sha256'], readout_weight=torch.as_tensor(weight),
            innovation_config=dict(half_lives=winner['config']['half_lives'], driver_bound=4.),
            validation=scores(wanted, wanted_truth),
            validation_selection=winner, source_sha256=plan['source_sha256'], seed=seed, environment=environment(),
            fit_algorithm='Frozen-encoder, delayed-reference-error features; convex surrogate and deployed nonlinear validation')
        path = root/'selected'/f'seed_{seed}'/'checkpoint.pt'; path.parent.mkdir(parents=True)
        torch.save(payload, path)
        model, saved = load(path); cfg = saved['parent_model']['training_config']
        scaler = Scaler.from_dict(saved['parent_model']['data_manifest']['scaler'])
        segments, _, _ = load_dataset('exchange_rate', cfg['data_root'], 64, 4, 1000., scaler=scaler)
        frame = make_context_frame(segments['val'], scaler, ContextConfig(**cfg['context']))
        observed = (segments['val'].raw[:len(frame.x)]-scaler.mean)/scaler.std
        actual = forecast(model, saved, frame, observed)
        fresh, p = load(path); again = forecast(fresh, p, frame, observed)
        np.testing.assert_array_equal(actual, again); np.testing.assert_allclose(actual, wanted, rtol=1e-12, atol=1e-14)
        immutable(path.parent/'reload_check.json', dict(passed=True, max_abs_difference=0., cached_max_abs_difference=float(np.max(np.abs(actual-wanted))), checkpoint_sha256=sha256(path)))
        selected.append(dict(seed=seed, checkpoint=str(path), checkpoint_sha256=sha256(path), validation=saved['validation']))
    immutable(root/'complete.json', dict(passed=True, candidates=76, seed_candidate_artifacts=228, winner=winner, selected=selected,
        plan_sha256=sha256(root/'plan.json'), test_predictions=False))
    print(dict(winner=winner), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('action', choices=('plan', 'run', 'verify')); p.add_argument('--root', required=True)
    a = p.parse_args()
    if a.action == 'plan': plan(a.root)
    elif a.action == 'run': run(a.root)
    else: verify(a.root)
