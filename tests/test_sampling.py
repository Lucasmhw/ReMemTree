import numpy as np
import pytest
from rememtree.sampling import temporal_pool, sample_frame, coverage
from rememtree.context import ContextConfig, make_context_frame
from rememtree.data import Segment, Scaler
from rememtree.spectrum import SpectrumConfig, prepare_features


def test_temporal_pool_is_repeatable_unique_and_contiguous_within_every_stratum():
    ids = temporal_pool(1031, .125, 31)
    np.testing.assert_array_equal(ids, temporal_pool(1031, .125, 31))
    assert not np.array_equal(ids, temporal_pool(1031, .125, 32))
    assert len(ids) == len(np.unique(ids))
    for stratum in np.array_split(np.arange(1031), 8):
        subset = ids[np.isin(ids, stratum)]
        assert len(subset) == int(np.ceil(len(stratum)*.125))
        assert np.all(np.diff(subset) == 1)
    np.testing.assert_array_equal(temporal_pool(1031, 1., 8), np.arange(1031))


def test_sampling_keeps_origin_context_and_targets_instead_of_compressing_time():
    z = np.random.default_rng(2).normal(size=(128, 3))
    s = Segment('train', z/np.sqrt(3), z, np.arange(128), 0, 8, 4)
    f = make_context_frame(s, Scaler(np.zeros(3), np.ones(3)), ContextConfig(mode='last'))
    ids = temporal_pool(len(f.x), .125, 2)
    sampled = sample_frame(f, ids)
    np.testing.assert_array_equal(sampled.truth, z[ids+4])
    np.testing.assert_array_equal(sampled.offset, z[ids])
    np.testing.assert_array_equal(sampled.x, f.x[ids])
    cfg = SpectrumConfig(3, 8)
    complete = prepare_features(f, cfg)[ids]
    compressed = prepare_features(sampled, cfg)
    # Demonstrate why a compressed timeline must never be used for memory.
    assert not np.allclose(complete[:, :, -4:], compressed[:, :, -4:])
    assert coverage(f, ids)['sampled_origins'] == len(ids)


@pytest.mark.parametrize('fraction', [0, -1, 1.01, float('nan')])
def test_invalid_sampling_fractions_fail(fraction):
    with pytest.raises(ValueError):
        temporal_pool(100, fraction, 4)


def test_real_small_sample_training_and_reload(tmp_path, monkeypatch):
    import rememtree.train_fidelity as module
    rng = np.random.default_rng(14)
    segments = {}
    for name in ('train', 'val', 'test'):
        z = rng.normal(size=(48, 3))
        segments[name] = Segment(name, z/np.sqrt(3), z, np.arange(48), 0, 5, 2)
    monkeypatch.setattr(module, 'load_dataset', lambda *a, **k: (segments, Scaler(np.zeros(3), np.ones(3)), {'p': 3}))
    cfg = dict(dataset='synthetic', data_root='unused', lookback=5, horizon=2, context=ContextConfig().to_dict(),
               width=8, view='channel', half_lives=[1., 4.], dropout=.1, correction_radius=2., device='cpu',
               reference={'ridge': .1, 'coupling': 'diagonal', 'loss': 'mse'}, seed=7, debug=True, threads=1,
               steps=2, validate_every=1, batch_size=8, training_loss='balanced', selection_normalizers={'mse': 1., 'mae': 1.},
               lr=.001, weight_decay=.0001, sample_fraction=.125, sample_seed=41)
    path = module.train(cfg, tmp_path/'run')
    _, payload = module.load_spectrum(path, double=True)
    ids = np.load(tmp_path/'run/training_origin_ids.npy')
    assert payload['sampling']['sample_count'] == len(ids)
    assert payload['sampling']['reference_spec_used']['ridge'] == pytest.approx(.1*len(ids)/46)
