"""Recompute every readout choice from real training/validation data, portably."""
import copy
from pathlib import Path
import numpy as np
import torch
from rememtree.context import ContextConfig, make_context_frame, scores
from rememtree.data import load_dataset, Scaler
from rememtree.readout_refit import encoded, physical_design, install, prediction
from rememtree.robust_readout import prepare, objective_gradient
from rememtree.train_spectrum import load_spectrum
from rememtree.utils import sha256, seed_everything
from run_solar_study import read

SEEDS = (20261130, 20261201, 20261202)


def local_path(project, saved):
    normalized = str(saved).replace('\\', '/')
    marker = '/ReMemTree-robust/'
    if marker in normalized: return Path(project)/normalized.split(marker, 1)[1]
    path = Path(saved)
    if path.exists(): return path
    raise ValueError('Unmapped artifact path: '+str(saved))


def audit(project, root, data_root):
    project, root = Path(project), Path(root)
    seed_everything(17, True, 1)
    plan, complete = read(root/'plan.json'), read(root/'complete.json')
    if complete['plan_sha256'] != sha256(root/'plan.json') or complete['test_predictions']:
        raise ValueError('Refit completion identity differs')
    if plan['seeds'] != list(SEEDS) or len(plan['candidates']) != 147:
        raise ValueError('Candidate/seed coverage differs')
    for name, expected in plan['source_sha256'].items():
        if sha256(project/name) != expected: raise ValueError('Frozen source changed: '+name)
    per_seed = []; references = []; max_prediction_difference = 0.; verified_heads = 0
    for parent in plan['parents']:
        checkpoint = local_path(project, parent['checkpoint'])
        if sha256(checkpoint) != parent['checkpoint_sha256']: raise ValueError('Parent changed')
        control_path = local_path(project, parent['control_checkpoint'])
        if sha256(control_path) != parent['control_sha256']: raise ValueError('Control changed')
        control = torch.load(control_path, map_location='cpu', weights_only=True)['state_dict']
        control = np.column_stack((control['head'].numpy(), control['bias'].numpy()))
        model, payload = load_spectrum(checkpoint, double=True)
        cfg = payload['training_config']; scaler = Scaler.from_dict(payload['data_manifest']['scaler'])
        segments, _, info = load_dataset('exchange_rate', data_root, 64, 4, cfg['context']['input_clip'], scaler=scaler)
        if info['sha256'] != payload['data_manifest']['sha256']: raise ValueError('Data changed')
        frames = {s: make_context_frame(segments[s], scaler, ContextConfig(**cfg['context'])) for s in ('train', 'val')}
        features = {s: encoded(model, frames[s]) for s in frames}
        original = np.column_stack((model.head.detach().numpy(), model.bias.detach().numpy())).copy()
        install(model, np.zeros_like(original), 'directional', 1.)
        reference = {s: prediction(model, frames[s], features[s]) for s in frames}
        references.append(reference['val'])
        ref_metric = scores(reference['val'], frames['val'].truth)
        middle = len(reference['val'])//2; intervals = [(0, middle), (middle, len(reference['val']))]
        ref_blocks = [scores(reference['val'][a:b], frames['val'].truth[a:b]) for a, b in intervals]
        saved_rows = read(root/f"seed_{parent['seed']}_summary.json")['rows']
        if [r['candidate'] for r in saved_rows] != list(range(147)): raise ValueError('Missing fit')
        systems, solved = {}, {}
        for candidate, spec in enumerate(plan['candidates']):
            path = root/'fits'/f"seed_{parent['seed']}"/f'candidate_{candidate:03d}.npz'
            row = saved_rows[candidate]
            if sha256(path) != row['artifact_sha256']: raise ValueError('Fit artifact changed')
            with np.load(path) as a:
                head = np.column_stack((a['head'], a['bias'])); cached = a['prediction'].copy(); theta = a['fitted_theta'].copy()
                np.testing.assert_array_equal(a['truth'], frames['val'].truth)
            if candidate == 0: wanted = np.zeros_like(original)
            elif candidate == 1: wanted = original
            elif candidate == 2: wanted = control
            else:
                key = spec['structure'], spec['recency_half_life']
                if key not in systems:
                    design = physical_design(model, frames['train'], features['train'], spec['structure'])
                    systems[key] = prepare(design, frames['train'].truth-reference['train'], spec['recency_half_life'], model.cfg.p)
                system = systems[key]; beta = theta*system['scale']
                objective, gradient, _ = objective_gradient(system, beta, spec['ridge'], spec['absolute_weight'], spec['smooth_fraction'])
                certificate = row['surrogate_certificate']; norm = float(np.linalg.norm(gradient))
                np.testing.assert_allclose(norm, certificate['gradient_norm'], rtol=1e-3, atol=2e-12)
                if norm > 1e-8*(1+np.linalg.norm(beta))+2e-12: raise ValueError('Surrogate not converged')
                np.testing.assert_allclose(objective, certificate['trajectory'][-1]['objective'], rtol=1e-10, atol=1e-12)
                if np.max(np.diff([r['objective'] for r in certificate['trajectory']])) > 1e-12:
                    raise ValueError('Surrogate objective was not monotone')
                if abs(certificate['objective_gap_upper_bound']-certificate['gradient_norm']**2/(2*spec['ridge'])) > 1e-20:
                    raise ValueError('Strong-convexity certificate differs')
                wanted = install(model, theta, spec['structure'], spec['gain'])
            np.testing.assert_allclose(head, wanted, rtol=3e-5, atol=3e-7)
            install(model, head, 'directional', 1.)
            actual = prediction(model, frames['val'], features['val'])
            np.testing.assert_allclose(actual, cached, rtol=1e-11, atol=1e-13)
            max_prediction_difference = max(max_prediction_difference, float(np.max(np.abs(actual-cached))))
            metrics = scores(cached, frames['val'].truth)
            blocks = [scores(cached[a:b], frames['val'].truth[a:b]) for a, b in intervals]
            if metrics != row['metrics'] or blocks != row['blocks']:
                raise ValueError('Cached validation metrics differ')
            np.testing.assert_allclose(list(ref_metric.values()), list(row['reference_metrics'].values()), rtol=1e-12)
            if row['seed'] != parent['seed'] or not np.isfinite(row['ridge_stationarity_error']):
                raise ValueError('Seed or stationarity differs')
            per_seed.append(row); verified_heads += 1
        selected = next(r for r in complete['selected'] if r['seed'] == parent['seed'])
        raw = local_path(project, selected['checkpoint'])
        if sha256(raw) != selected['checkpoint_sha256']: raise ValueError('Selected weights changed')
        saved = torch.load(raw, map_location='cpu', weights_only=True)
        if set(saved['state_dict']) != set(payload['state_dict']): raise ValueError('State keys differ')
        for name in payload['state_dict']:
            if name not in ('head', 'bias') and not torch.equal(payload['state_dict'][name], saved['state_dict'][name]):
                raise ValueError('A fixed parameter changed: '+name)
        if any(saved[k] != payload[k] for k in ('model_config', 'context_config', 'data_manifest')):
            raise ValueError('Fixed architecture/preprocessing changed')
        with np.load(root/'fits'/f"seed_{parent['seed']}"/f"candidate_{complete['winner']['candidate']:03d}.npz") as a:
            for name in ('head', 'bias'): np.testing.assert_array_equal(saved['state_dict'][name].numpy(), a[name])
            np.testing.assert_allclose(list(scores(a['prediction'], a['truth']).values()), list(selected['validation'].values()), rtol=1e-12)
    for ref in references[1:]: np.testing.assert_array_equal(ref, references[0])
    recomputed = []
    for candidate, spec in enumerate(plan['candidates']):
        group = [r for r in per_seed if r['candidate'] == candidate]
        mean = {k: float(np.mean([r['metrics'][k] for r in group])) for k in ('mse', 'mae')}
        ref = group[0]['reference_metrics']
        ratios = [max(np.mean([r['blocks'][i][k] for r in group])/group[0]['reference_blocks'][i][k] for k in mean) for i in range(2)]
        score = float(max(mean[k]/ref[k] for k in mean)+.5*max(0., max(ratios)-1.)+.1*np.std(ratios, ddof=1))
        recomputed.append(dict(candidate=candidate, config=spec, mean_validation=mean, reference_validation=ref,
            validation_half_ratios=ratios, score=score, both_validation_lower=all(mean[k] < ref[k]-1e-12 for k in mean)))
    saved = read(root/'candidate_rows.json')
    if recomputed != saved['rows']: raise ValueError('Aggregate selection arithmetic differs')
    winner = min((r for r in recomputed if r['candidate'] == 0 or r['both_validation_lower']), key=lambda r: (r['score'], r['candidate']))
    if winner != saved['selected'] or winner != complete['winner']: raise ValueError('Validation winner differs')
    return dict(passed=True, candidates=147, seed_candidate_artifacts=verified_heads, winner=winner,
        fixed_parameters_unchanged=True, fixed_references_identical=True,
        validation_prediction_max_abs_difference=max_prediction_difference, training_plan_sha256=sha256(root/'plan.json'))


def seal_payload(raw, validation, winner, raw_sha256, audit_sha256, environment, sources):
    """Preserve parent optimizer metadata as provenance, never as new fit metrics."""
    payload = copy.deepcopy(raw)
    names = ('validation', 'best_val_selection_score', 'loss_normalizers', 'source_sha256',
             'environment', 'sampling', 'rng_torch', 'rng_cuda', 'rng_numpy_json', 'parent_best_step')
    payload['parent_fit_metadata'] = {k: payload.pop(k) for k in names if k in payload}
    payload['validation'] = validation
    payload['validation_selection'] = winner
    payload['fit_algorithm'] = 'Frozen-encoder weighted ridge linear surrogate; deployed tanh validation selection'
    payload['environment'] = environment
    payload['source_sha256'] = sources
    payload['seal'] = dict(raw_checkpoint_sha256=raw_sha256, validation_audit_sha256=audit_sha256,
                           weights_unchanged=True, optimizer_state_available=False)
    return payload
