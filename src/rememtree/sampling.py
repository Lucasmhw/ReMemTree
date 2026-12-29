"""Temporal block sampling selects labels, never deletes the input timeline."""
from dataclasses import replace
import math
import numpy as np


def temporal_pool(n, fraction, seed, strata=8):
    if isinstance(n, bool) or not isinstance(n, int) or n < strata or strata < 1:
        raise ValueError('Need at least one origin per stratum')
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError('Fraction must be in (0,1]')
    if fraction == 1:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    result = []
    for ids in np.array_split(np.arange(n), strata):
        length = max(1, int(math.ceil(len(ids)*fraction)))
        start = int(rng.integers(0, len(ids)-length+1))
        result.extend(ids[start:start+length].tolist())
    return np.asarray(result, dtype=np.int64)


def sample_frame(frame, indices):
    """Subset completed origins; all origin-specific context was computed first."""
    return replace(frame, **{k: getattr(frame, k)[indices] for k in
                             ('x', 'offset', 'scale', 'target', 'truth', 'label_mask')})


def coverage(frame, indices):
    observed = frame.truth[frame.label_mask]
    sampled = frame.truth[indices][frame.label_mask[indices]]
    thresholds = np.quantile(np.abs(observed), [.5, .9, .99])
    result = {'origins': len(frame.x), 'sampled_origins': len(indices),
              'actual_fraction': len(indices)/len(frame.x),
              'full_label_quantiles': np.quantile(observed, [.01, .1, .5, .9, .99]).tolist(),
              'sample_label_quantiles': np.quantile(sampled, [.01, .1, .5, .9, .99]).tolist(),
              'thresholds_absolute_standardized_truth': thresholds.tolist(),
              'full_tail_fractions': [float(np.mean(np.abs(observed) >= q)) for q in thresholds],
              'sample_tail_fractions': [float(np.mean(np.abs(sampled) >= q)) for q in thresholds]}
    return result
