"""Export completed v1 fits using JSON-native metadata; preserve the failed export."""
import argparse
import copy
from pathlib import Path
import numpy as np
import torch
from rememtree.innovation import load, forecast
from rememtree.context import scores
from rememtree.utils import sha256, environment, seed_everything
from audit_exchange_innovation import data
from run_exchange_innovation import verify, aggregate
from run_solar_study import read, immutable


def run(root):
    root = Path(root).resolve(); plan = verify(root); seed_everything(17, True, 1)
    if (root/'complete.json').exists(): raise FileExistsError('Completion already exists')
    all_rows = [row for seed in plan['seeds'] for row in read(root/f'seed_{seed}_summary.json')['rows']]
    rows, winner = aggregate(plan, all_rows); choices = read(root/'candidate_rows.json')
    if rows != choices['rows'] or winner != choices['selected']: raise ValueError('Original selection differs')
    # JSON round-trip has already replaced NumPy scalar metadata by Python floats.
    winner = choices['selected']; selected = []
    for parent in plan['parents']:
        seed = parent['seed']; source = root/'fits'/f'seed_{seed}'/f"candidate_{winner['candidate']:03d}.npz"
        row = next(r for r in all_rows if r['seed']==seed and r['candidate']==winner['candidate'])
        if sha256(source) != row['artifact_sha256']: raise ValueError('Chosen fit changed')
        with np.load(source) as a: weight, predicted, truth = (a[k].copy() for k in ('weight', 'prediction', 'truth'))
        raw = copy.deepcopy(torch.load(parent['controls'][0]['checkpoint'], map_location='cpu', weights_only=True)); raw.pop('optimizer_state_dict', None)
        payload = dict(format_version=4, model_type='rememtree_spectrum_delayed_innovation', parent_model=raw,
            parent_checkpoint_sha256=parent['controls'][0]['checkpoint_sha256'], readout_weight=torch.as_tensor(weight),
            innovation_config=dict(half_lives=winner['config']['half_lives'], driver_bound=4.), validation=scores(predicted, truth),
            validation_selection=winner, source_sha256=plan['source_sha256'], seed=seed, environment=environment(),
            fit_algorithm='Frozen-encoder, delayed-reference-error features; convex surrogate and deployed nonlinear validation',
            checkpoint_export=dict(metadata='JSON-native scalar types', producer_sha256=sha256(__file__), unchanged_fit_sha256=sha256(source)))
        path = root/'selected_safe'/f'seed_{seed}'/'checkpoint.pt'; path.parent.mkdir(parents=True)
        torch.save(payload, path); model, saved = load(path)
        frames, observed, _ = data(saved, raw['training_config']['data_root'], ('val',))
        first = forecast(model, saved, frames['val'], observed['val']); fresh, p = load(path)
        np.testing.assert_array_equal(first, forecast(fresh, p, frames['val'], observed['val']))
        np.testing.assert_allclose(first, predicted, rtol=1e-12, atol=1e-14)
        immutable(path.parent/'reload_check.json', dict(passed=True, max_abs_difference=0., checkpoint_sha256=sha256(path)))
        selected.append(dict(seed=seed, checkpoint=str(path), checkpoint_sha256=sha256(path), validation=saved['validation']))
    failed = root/'selected/seed_20261130/checkpoint.pt'
    immutable(root/'export_repair.json', dict(passed=True, fitting_and_selection_unchanged=True,
        issue='NumPy scalar selection metadata rejected by weights_only=True in initial v1 export',
        preserved_failed_checkpoint_sha256=sha256(failed), producer_sha256=sha256(__file__), test_predictions=False))
    immutable(root/'complete.json', dict(passed=True, candidates=76, seed_candidate_artifacts=228, winner=winner, selected=selected,
        plan_sha256=sha256(root/'plan.json'), test_predictions=False, export_repair_sha256=sha256(root/'export_repair.json')))
    print(dict(passed=True, selected_checkpoints=len(selected), unchanged_winner=winner))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', required=True); a = p.parse_args(); run(a.root)
