import math
import numpy as np
import pytest
import torch
from rememtree.context import ContextConfig, make_context_frame
from rememtree.data import Segment, Scaler
from rememtree.spectrum import SpectrumConfig, SpectrumTree, ema_states, prepare_features, predict_spectrum, direction_l1
from rememtree.train_spectrum import train, load_spectrum
from rememtree.train_context import checkpoint_load_context


def frame(z, mode='revin'):
    return make_context_frame(Segment('val', z/math.sqrt(z.shape[1]), z, np.arange(len(z)), 0, 5, 2),
                              Scaler(np.zeros(z.shape[1]), np.ones(z.shape[1])), ContextConfig(mode=mode))


def test_ema_matches_closed_form_and_exact_replay_decay():
    rng = np.random.default_rng(1)
    x = rng.uniform(-6, 6, (87, 3))
    halves = [1., 4., 16., 64.]
    rho = np.exp2(-1/np.array(halves))
    states = ema_states(x, halves)
    for t in (0, 17, 86):
        direct = np.sum((1-rho)[None, None, :] * rho[None, None, :]**np.arange(t, -1, -1)[:, None, None] * x[:t+1, :, None], axis=0)
        np.testing.assert_allclose(states[t], direct, atol=2e-15)
    replay = ema_states(x[-11:], halves)[-1]
    np.testing.assert_allclose(states[-1]-replay, states[-12]*rho**11, atol=2e-15)
    assert np.max(np.abs(states)) <= 6


def test_last_coordinates_preserve_nontrivial_memory_and_tree_equivalence():
    z = np.arange(120, dtype=float).reshape(40, 3) / 30
    f = frame(z, 'last')
    cfg = SpectrumConfig(3, 5)
    features = prepare_features(f, cfg, dtype=np.float64)
    assert np.max(np.abs(features[:, :, 5:])) > .1
    tree_cfg = SpectrumConfig(3, 5, view='tree')
    other = prepare_features(f, tree_cfg, dtype=np.float64)
    tree = SpectrumTree(cfg).tree
    expected = (tree.project(features.transpose(0, 2, 1)) / direction_l1(tree)).transpose(0, 2, 1)
    np.testing.assert_allclose(other, expected, atol=2e-15)


@pytest.mark.parametrize('view', ['channel', 'tree'])
@pytest.mark.parametrize('mode', ['identity', 'last', 'revin'])
def test_features_and_forecast_are_causal(view, mode):
    rng = np.random.default_rng(3)
    z = rng.normal(size=(45, 5))
    a = frame(z, mode)
    cfg = SpectrumConfig(5, 5, view=view)
    model = SpectrumTree(cfg).double().eval()
    with torch.no_grad():
        model.head.normal_(0, .1)
    prediction = predict_spectrum(model, a)
    changed = z.copy()
    changed[29:] += 123
    b = frame(changed, mode)
    np.testing.assert_array_equal(prepare_features(a, cfg)[:29], prepare_features(b, cfg)[:29])
    np.testing.assert_array_equal(prediction[:29], predict_spectrum(model, b)[:29])
    # Arbitrary mini-batches use the same complete-prefix states as deployment.
    ids = np.array([17, 31, 4, 0])
    with torch.no_grad():
        result = model(torch.tensor(a.x[ids]), torch.tensor(prepare_features(a, cfg)[ids], dtype=torch.float64)).numpy()
    np.testing.assert_allclose(prediction[ids], a.offset[ids] + a.scale[ids]*math.sqrt(cfg.p)*result, atol=2e-15)


def test_tree_transforms_gradients_and_correction_bound():
    torch.manual_seed(4)
    m = SpectrumTree(SpectrumConfig(7, 5)).double()
    x = torch.randn(2, 7, 4, dtype=torch.float64, requires_grad=True)
    np.testing.assert_allclose(m.project(x).detach().numpy(), np.einsum('np,bpf->bnf', m.tree.directions, x.detach().numpy()), atol=2e-15)
    np.testing.assert_allclose(direction_l1(m.tree), np.abs(m.tree.directions).sum(-1))
    c = torch.randn(2, 7, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(m.reconstruct, (c,))
    np.testing.assert_allclose(m.reconstruct(c).detach().numpy(), m.tree.reconstruct(c.detach().numpy()), atol=2e-15)
    with torch.no_grad():
        m.head.fill_(100)
    result = m(torch.randn(40, 35, dtype=torch.float64), torch.randn(40, 7, 9, dtype=torch.float64))
    assert torch.linalg.vector_norm(result, dim=-1).max() <= 2 + 1e-12


def test_train_reload_and_checkpoint_format(tmp_path, monkeypatch):
    import rememtree.train_spectrum as module
    rng = np.random.default_rng(12)
    segments = {}
    for s in ('train', 'val', 'test'):
        z = rng.normal(size=(35, 3))
        segments[s] = Segment(s, z/math.sqrt(3), z, np.arange(35), 0, 5, 2)
    monkeypatch.setattr(module, 'load_dataset', lambda *a, **k: (segments, Scaler(np.zeros(3), np.ones(3)), {'p': 3}))
    cfg = dict(dataset='synthetic', data_root='unused', lookback=5, horizon=2, context=ContextConfig().to_dict(),
               width=8, view='channel', half_lives=[1., 4.], dropout=.1, correction_radius=2., device='cpu',
               reference={'ridge': .1, 'coupling': 'diagonal', 'loss': 'mse'}, seed=7, debug=True, threads=1,
               steps=2, validate_every=1, batch_size=8, training_loss='balanced', selection_normalizers={'mse': 1., 'mae': 1.},
               lr=.001, weight_decay=.0001)
    path = train(cfg, tmp_path/'run')
    m, payload = load_spectrum(path, double=True)
    assert payload['training_config'] == cfg
    with pytest.raises(FileExistsError):
        train(cfg, tmp_path/'run')
    with pytest.raises(ValueError):
        checkpoint_load_context(path)
