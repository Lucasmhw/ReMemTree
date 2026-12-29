"""Rolling train/validation reference search; never construct test predictions."""
import argparse
import itertools
import json
from pathlib import Path
import time
import numpy as np
from rememtree.context import ContextConfig, make_context_frame, reference_predict, scores, fit_context_reference
from rememtree.data import load_dataset, Scaler, Segment
from rememtree.pooled_reference import fit_reference
from rememtree.utils import save_json, sha256, seed_everything

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = ('scripts/probe_exchange_pooling.py', 'src/rememtree/pooled_reference.py', 'src/rememtree/context.py', 'src/rememtree/data.py')


def run(data_root, output):
    output = Path(output).resolve()
    if output.exists(): raise FileExistsError(output)
    output.mkdir(parents=True); seed_everything(20261207, True, 1)
    segments, _, info = load_dataset('exchange_rate', data_root, 32, 4, 1000.)
    train_end, validation_end = info['boundaries'][1:3]
    raw = np.concatenate([segments['train'].raw, segments['val'].raw]); dates = np.concatenate([segments['train'].dates, segments['val'].dates])
    cuts = [int(train_end*f) for f in (.4, .6, .8, 1.)]+[validation_end]
    folds = [(a, b) for a, b in zip(cuts[:-1], cuts[1:])]
    candidates = [dict(lookback=length, mode=mode, coupling=coupling, intercept=intercept,
        ridge_per_origin=ridge, recency_half_life=half)
        for length, mode, coupling, intercept, ridge, half in itertools.product(
            [16, 32, 64, 128], ['last', 'revin'], ['pooled', 'diagonal'], [False, True], [1e-5, 1e-3, .1, 10.], [None, 512.])]
    plan = dict(dataset='exchange_rate', horizon=4, folds=folds, candidates=candidates, data_manifest=info,
        source_sha256={name: sha256(PROJECT/name) for name in SOURCE},
        selection='mean of four fold max(MSE/persistence_MSE,MAE/persistence_MAE) + 0.25*sample SD; then candidate ID',
        scaler='fit on each fold training prefix only; input/memory state resets at each split',
        note='All folds precede the historical test; this is continued development, not independent confirmation', test_predictions=False)
    save_json(output/'plan.json', plan); rows = []; cache = {}
    for candidate, cfg in enumerate(candidates):
        started = time.perf_counter(); results = []
        for fold, (start, stop) in enumerate(folds):
            key = (fold, cfg['lookback'], cfg['mode'])
            if key not in cache:
                scaler = Scaler(raw[:start].mean(0), np.maximum(raw[:start].std(0), 1e-6), 1000.)
                def frame(a, b):
                    segment = Segment('rolling', scaler.transform(raw[a:b]), raw[a:b], dates[a:b], a, cfg['lookback'], 4)
                    return make_context_frame(segment, scaler, ContextConfig(mode=cfg['mode']))
                training, validation = frame(0, start), frame(start, stop)
                normalizers = scores((raw[start:stop-4]-scaler.mean)/scaler.std, validation.truth)
                cache[key] = training, validation, normalizers
            training, validation, normalizers = cache[key]
            spec = {k: cfg[k] for k in ('coupling', 'intercept', 'recency_half_life')}
            weight = fit_reference(training, cfg['ridge_per_origin']*len(training.x), **spec)
            predicted = reference_predict(validation, weight, ContextConfig(mode=cfg['mode']))
            metric = scores(predicted, validation.truth)
            results.append(dict(fold=fold, train_rows=start, validation_stop=stop, **metric,
                score=max(metric[k]/normalizers[k] for k in ('mse', 'mae'))))
            if fold == len(folds)-1:
                np.savez_compressed(output/f'candidate_{candidate:03d}.npz', weight=weight,
                                    prediction=predicted, truth=validation.truth)
        values = [r['score'] for r in results]
        row = dict(candidate=candidate, config=cfg, folds=results,
            score=float(np.mean(values)+.25*np.std(values, ddof=1)), seconds=time.perf_counter()-started,
            artifact_sha256=sha256(output/f'candidate_{candidate:03d}.npz'))
        rows.append(row); save_json(output/'progress.json', dict(completed=len(rows), candidates=rows))
        if (candidate+1) % 16 == 0: print(json.dumps(dict(completed=candidate+1, best=min(r['score'] for r in rows))), flush=True)
    # Keep an unchanged reference control on the same folds.
    control = []
    for fold, (start, stop) in enumerate(folds):
        training, validation, normalizers = cache[fold, 32, 'revin']
        weight = fit_context_reference(training, 10.*len(training.x)/(train_end-4), 'full', 'mse')
        metric = scores(reference_predict(validation, weight, ContextConfig(mode='revin')), validation.truth)
        control.append(dict(fold=fold, **metric, score=max(metric[k]/normalizers[k] for k in ('mse', 'mae'))))
    chosen = []; seen = set()
    for row in sorted(rows, key=lambda r: (r['score'], r['candidate'])):
        c = row['config']; key = (c['lookback'], c['mode'], c['coupling'], c['recency_half_life'])
        if key in seen: continue
        chosen.append(row); seen.add(key)
        if len(chosen) == 3: break
    report = dict(passed=True, candidates=rows, selected=chosen, reference_control=control, test_predictions=False,
                  plan_sha256=sha256(output/'plan.json'))
    save_json(output/'complete.json', report)
    print(json.dumps(dict(selected=[(r['candidate'], r['score'], r['config']) for r in chosen], control=control)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--data-root', required=True); p.add_argument('--output', required=True)
    a = p.parse_args(); run(a.data_root, a.output)
