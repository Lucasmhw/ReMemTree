"""Authenticate every delayed-innovation fit using actual causal data."""
from pathlib import Path
import numpy as np
import torch
from rememtree.context import ContextConfig, make_context_frame, scores
from rememtree.data import load_dataset, Scaler
from rememtree.innovation import features, prediction, load, forecast
from rememtree.readout_refit import physical_design
from rememtree.robust_readout import prepare, objective_gradient
from rememtree.train_spectrum import load_spectrum
from rememtree.utils import sha256, seed_everything
from audit_exchange_readout import local_path
from run_exchange_innovation import HALVES, SEEDS, aggregate
from run_solar_study import read


def data(payload, data_root, splits):
    parent = payload.get('parent_model', payload); cfg = parent['training_config']
    scaler = Scaler.from_dict(parent['data_manifest']['scaler'])
    segments, _, info = load_dataset('exchange_rate', data_root, 64, 4, 1000., scaler=scaler)
    if any(info[k] != parent['data_manifest'][k] for k in ('sha256', 'scaler', 'columns', 'boundaries')):
        raise ValueError('Data or scaler changed')
    frames = {s: make_context_frame(segments[s], scaler, ContextConfig(**cfg['context'])) for s in splits}
    observed = {s: (segments[s].raw[:len(frames[s].x)]-scaler.mean)/scaler.std for s in splits}
    return frames, observed, segments


def audit(project, root, data_root):
    project, root = Path(project), Path(root); seed_everything(17, True, 1)
    plan, complete = read(root/'plan.json'), read(root/'complete.json')
    if complete['plan_sha256'] != sha256(root/'plan.json') or complete['test_predictions']: raise ValueError('Completion identity differs')
    if len(plan['candidates']) != 76 or plan['seeds'] != list(SEEDS) or [p['seed'] for p in plan['parents']] != list(SEEDS):
        raise ValueError('Coverage differs')
    for name, expected in plan['source_sha256'].items():
        if sha256(project/name) != expected: raise ValueError('Frozen source changed: '+name)
    all_rows = []; maximum = 0.; references = []
    for parent in plan['parents']:
        control_paths = [local_path(project, r['checkpoint']) for r in parent['controls']]
        for path, row in zip(control_paths, parent['controls']):
            if sha256(path) != row['checkpoint_sha256']: raise ValueError('Parent/control changed')
        model, payload = load_spectrum(control_paths[0], double=True)
        frames, observed, _ = data(payload, data_root, ('train', 'val'))
        cache, ref = {}, {}
        for halves in HALVES:
            for split in frames:
                cache[tuple(halves), split], ref[split] = features(model, frames[split], observed[split], halves)
        references.append(ref['val']); controls = []
        for path in control_paths:
            p = torch.load(path, map_location='cpu', weights_only=True)
            controls.append(np.column_stack((p['state_dict']['head'].numpy(), np.zeros((8, 4)), p['state_dict']['bias'].numpy())).astype(np.float32))
        saved = read(root/f"seed_{parent['seed']}_summary.json")['rows']
        if [r['candidate'] for r in saved] != list(range(76)): raise ValueError('Missing candidates')
        systems = {}; middle = len(frames['val'].x)//2; blocks = ((0, middle), (middle, len(frames['val'].x)))
        for candidate, spec in enumerate(plan['candidates']):
            row = saved[candidate]; path = root/'fits'/f"seed_{parent['seed']}"/f'candidate_{candidate:03d}.npz'
            if sha256(path) != row['artifact_sha256']: raise ValueError('Fit artifact changed')
            with np.load(path) as a:
                weight, theta, predicted, truth = (a[k].copy() for k in ('weight', 'fitted_theta', 'prediction', 'truth'))
            np.testing.assert_array_equal(truth, frames['val'].truth)
            h = tuple(spec['half_lives'])
            if candidate == 0: wanted = np.zeros_like(controls[0])
            elif candidate < 4: wanted = controls[candidate-1]
            else:
                key = h, spec['recency_half_life']
                if key not in systems:
                    design = physical_design(model, frames['train'], cache[h, 'train'], 'directional')
                    systems[key] = prepare(design, frames['train'].truth-ref['train'], spec['recency_half_life'], 8)
                system = systems[key]; beta = theta*system['scale']
                objective, gradient, _ = objective_gradient(system, beta, spec['ridge'], spec['absolute_weight'], spec['smooth_fraction'])
                cert = row['surrogate_certificate']; norm = float(np.linalg.norm(gradient))
                if norm > 1e-8*(1+np.linalg.norm(beta))+3e-12: raise ValueError('Surrogate not converged')
                np.testing.assert_allclose(objective, cert['trajectory'][-1]['objective'], rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(norm, cert['gradient_norm'], rtol=1e-3, atol=3e-12)
                if cert['objective_gap_upper_bound'] != cert['gradient_norm']**2/(2*spec['ridge']): raise ValueError('Gap certificate differs')
                if np.max(np.diff([r['objective'] for r in cert['trajectory']])) > 1e-12: raise ValueError('Nonmonotone objective')
                wanted = np.asarray(theta.reshape(8, -1)*spec['gain'], dtype=np.float32)
            np.testing.assert_array_equal(weight, wanted)
            actual = prediction(model, frames['val'], cache[h, 'val'], weight)
            np.testing.assert_allclose(actual, predicted, rtol=1e-11, atol=1e-13)
            maximum = max(maximum, float(np.max(np.abs(actual-predicted))))
            if row['metrics'] != scores(predicted, truth) or row['blocks'] != [scores(predicted[a:b], truth[a:b]) for a, b in blocks]:
                raise ValueError('Validation metric arithmetic differs')
            np.testing.assert_allclose(list(row['reference_metrics'].values()), list(scores(ref['val'], truth).values()), rtol=1e-12)
            all_rows.append(row)
        selected = next(r for r in complete['selected'] if r['seed'] == parent['seed'])
        path = local_path(project, selected['checkpoint'])
        if sha256(path) != selected['checkpoint_sha256']: raise ValueError('Selected checkpoint changed')
        selected_model, p = load(path)
        for name, value in payload['state_dict'].items():
            if not torch.equal(value, p['parent_model']['state_dict'][name]): raise ValueError('Fixed parent parameter changed')
        if any(p['parent_model'][k] != payload[k] for k in ('training_config', 'model_config', 'context_config', 'data_manifest')):
            raise ValueError('Fixed parent metadata changed')
        if p['validation_selection'] != complete['winner'] or p['seed'] != parent['seed']: raise ValueError('Selection metadata differs')
        with np.load(root/'fits'/f"seed_{parent['seed']}"/f"candidate_{complete['winner']['candidate']:03d}.npz") as a:
            np.testing.assert_array_equal(p['readout_weight'].numpy(), a['weight'])
            np.testing.assert_allclose(forecast(selected_model, p, frames['val'], observed['val']), a['prediction'], rtol=1e-11, atol=1e-13)
            if p['validation'] != scores(a['prediction'], a['truth']) or selected['validation'] != p['validation']: raise ValueError('Selected validation differs')
    for ref in references[1:]: np.testing.assert_array_equal(ref, references[0])
    rows, winner = aggregate(plan, all_rows); saved = read(root/'candidate_rows.json')
    if rows != saved['rows'] or winner != saved['selected'] or winner != complete['winner']: raise ValueError('Validation choice differs')
    return dict(passed=True, candidates=76, seed_candidate_artifacts=len(all_rows), winner=winner,
        validation_prediction_max_abs_difference=maximum, fixed_parent_weights_unchanged=True,
        training_plan_sha256=sha256(root/'plan.json'), test_predictions=False)
